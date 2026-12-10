# -*- coding: utf-8 -*-
# @Time : 2022/4/28 19:18
# @Author : Yumo
# @File : load_data.py
# @Project: GOODKT
# @Comment :
import numpy as np
import scipy.sparse as sp
from KnowledgeTracing.Constant import Constants as C
import tqdm
import itertools
import torch


def get_adj(train_path=None):
    """构建有向转移图（DTG）的出入邻接矩阵。

    Args:
        train_path: 用于统计交互转移的训练集 CSV。默认取 ``C.TRAIN_PATH``，
            即 block 级切分后的训练集；**绝不能传入完整训练集**，否则验证集
            的交互会泄漏进图结构中。
    """
    q = C.NUM_OF_QUESTIONS
    # Identity entries provide the original one self-loop per node and also
    # make rows for unobserved interactions well defined.
    sources = [np.arange(2 * q)]
    targets = [sources[0]]
    path = train_path or C.TRAIN_PATH

    with open(path, 'r', encoding='UTF-8-sig') as train:
        for length, ques, _, ans in tqdm.tqdm(itertools.zip_longest(*[train] * 4), desc='Generate adjacency matrix',
                                              mininterval=2):
            if ans is None:
                raise ValueError('Incomplete four-line student record in ' + str(path))
            length = int(length.strip().strip(','))
            questions = np.array(ques.strip().strip(',').split(','), dtype=np.int64)
            answers = np.array(ans.strip().strip(',').split(','), dtype=np.int64)
            if (len(questions) != length or len(answers) != length or
                    (questions < 1).any() or (questions > q).any() or
                    ((answers != 0) & (answers != 1)).any()):
                raise ValueError('Invalid question, answer, or sequence length in ' + str(path))
            nodes = questions - 1 + (answers == 0) * q
            sources.append(nodes[:-1])
            targets.append(nodes[1:])
    rows, cols = np.concatenate(sources), np.concatenate(targets)
    transitions = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * q, 2 * q)).tocsr()
    return (sparse_mx_to_torch_sparse_tensor(normalize(transitions)),
            sparse_mx_to_torch_sparse_tensor(normalize(transitions.T)))


def get_disentangled_adj(train_path=None, return_stats=False):
    """构建去重做自环污染、按极性解耦的跨题有向转移图（S1: RD-DGEKT）。

    核心步骤（严格仅统计训练集，零验证/测试泄漏）：
    1. 将每名学生连续作答同一道题的局部重做串压缩为单个题目级宏观事件，取该次
       作答串的**首次作答结果** ``(q, a_first)`` 作为节点，既彻底剥离同题自环与
       同题翻转边，又消除"错后重做直至答对再换题"引发的伪异质转移偏差；
    2. 对剩余严格跨题转移 ``(q_i, a_i) -> (q_{i+1}, a_{i+1})``（恒有 ``q_i != q_{i+1}``）
       按极性一致性拆分为：
       - **同质跨题图** ``M_homo``（``a_i == a_{i+1}``）：加单位自环后行归一化，
         供低通 GCN 聚合持续掌握/共同薄弱邻域；
       - **异质跨题图** ``M_het``（``a_i != a_{i+1}``）：严格二部图、不加自环直接
         行归一化，供高通 GCN ``(I - gamma * P_het) / (1 + gamma)`` 锐化极性翻转对比。
    """
    q = C.NUM_OF_QUESTIONS
    path = train_path or C.TRAIN_PATH

    homo_src, homo_dst = [], []
    het_src, het_dst = [], []
    raw_transitions = 0
    stripped_same_q = 0

    with open(path, 'r', encoding='UTF-8-sig') as train:
        for length, ques, _, ans in tqdm.tqdm(itertools.zip_longest(*[train] * 4),
                                              desc='Generate disentangled adjacency',
                                              mininterval=2):
            if ans is None:
                raise ValueError('Incomplete four-line student record in ' + str(path))
            length = int(length.strip().strip(','))
            questions = np.array(ques.strip().strip(',').split(','), dtype=np.int64)
            answers = np.array(ans.strip().strip(',').split(','), dtype=np.int64)
            if (len(questions) != length or len(answers) != length or
                    (questions < 1).any() or (questions > q).any() or
                    ((answers != 0) & (answers != 1)).any()):
                raise ValueError('Invalid question, answer, or sequence length in ' + str(path))
            if length < 2:
                continue
            raw_transitions += length - 1
            same_q_mask = questions[1:] == questions[:-1]
            stripped_same_q += int(same_q_mask.sum())

            # Collapse consecutive immediate retries on the same question to the
            # episode's first-attempt outcome; spaced revisits stay intact.
            run_starts = np.empty(length, dtype=bool)
            run_starts[0] = True
            run_starts[1:] = ~same_q_mask
            ep_q = questions[run_starts]
            ep_a = answers[run_starts]
            if len(ep_q) < 2:
                continue
            ep_nodes = ep_q - 1 + (ep_a == 0) * q
            src, dst = ep_nodes[:-1], ep_nodes[1:]
            same_polarity = ep_a[:-1] == ep_a[1:]
            if same_polarity.any():
                homo_src.append(src[same_polarity])
                homo_dst.append(dst[same_polarity])
            if (~same_polarity).any():
                het_src.append(src[~same_polarity])
                het_dst.append(dst[~same_polarity])

    def _to_csr(src_list, dst_list):
        if not src_list:
            return sp.csr_matrix((2 * q, 2 * q), dtype=np.float32)
        rows = np.concatenate(src_list)
        cols = np.concatenate(dst_list)
        return sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(2 * q, 2 * q)).tocsr()

    homo_counts = _to_csr(homo_src, homo_dst)
    het_counts = _to_csr(het_src, het_dst)
    eye = sp.eye(2 * q, dtype=np.float32, format='csr')

    adjs = {
        'homo_out': sparse_mx_to_torch_sparse_tensor(normalize(homo_counts + eye)),
        'homo_in': sparse_mx_to_torch_sparse_tensor(normalize(homo_counts.T + eye)),
        'het_out': sparse_mx_to_torch_sparse_tensor(normalize(het_counts)),
        'het_in': sparse_mx_to_torch_sparse_tensor(normalize(het_counts.T)),
    }
    if not return_stats:
        return adjs
    stats = {
        'raw_transitions': raw_transitions,
        'stripped_same_q': stripped_same_q,
        'homo_edges': int(homo_counts.sum()),
        'homo_nnz': int(homo_counts.nnz),
        'het_edges': int(het_counts.sum()),
        'het_nnz': int(het_counts.nnz),
    }
    return adjs, stats


def normalize(mx):
    """Row-normalize sparse matrix."""
    rowsum = np.asarray(mx.sum(1), dtype=np.float64).ravel()
    r_inv = np.zeros_like(rowsum)
    np.divide(1.0, rowsum, out=r_inv, where=rowsum != 0)
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)

    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()
