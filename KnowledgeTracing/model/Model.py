# -*- coding: utf-8 -*-
# @Time : 2021/12/23 13:43
# @Author : Yumo
# @File : Model.py
# @Project: GOODKT
# @Comment :

import math

from KnowledgeTracing.hgnn_models import HGNN
from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.target_history import HistoryType
import torch.nn as nn
import torch
from KnowledgeTracing.DirectedGCN.GCN import GCN, HighPassGCN


class DKT(nn.Module):

    def __init__(self, hidden_dim, layer_dim, G, adj_in, adj_out, personal_alpha=None,
                 history_mode='none', warmup_steps=0, dtg_mode='original', dtg_adjs=None):
        super(DKT, self).__init__()
        if personal_alpha is not None and (not math.isfinite(personal_alpha) or personal_alpha <= 0):
            raise ValueError('personal_alpha must be a finite positive number')
        self.personal_alpha = personal_alpha
        if history_mode not in C.HISTORY_MODES:
            raise ValueError(f'Unknown target history mode: {history_mode}')
        self.history_mode = history_mode
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
            raise ValueError('warmup_steps must be a non-negative integer')
        self.warmup_steps = warmup_steps
        if dtg_mode not in C.DTG_MODES:
            raise ValueError(f'Unknown DTG mode: {dtg_mode}')
        if dtg_mode != 'original' and personal_alpha is not None:
            raise ValueError('Disentangled DTG does not support personal transition graphs')
        self.dtg_mode = dtg_mode
        if history_mode != 'none':
            # Element 0 is same-question history, element 1 is related-question history.
            self.history_bias = nn.Parameter(torch.zeros(2))
        if history_mode in ('shared', 'separate'):
            self.history_weight = nn.Parameter(torch.zeros(1 if history_mode == 'shared' else 2))
        '''initial feature'''
        emb_dim = C.EMB
        emb = nn.Embedding(2 * C.NUM_OF_QUESTIONS, emb_dim)
        # 原实现用普通 tensor 持有题目初始特征，导致它既不在 parameters 里
        # （训练中从不更新），也不在 state_dict 里（从 checkpoint 恢复时会按当时的
        # RNG 重新随机初始化，与训练时的模型不一致）。注册为 buffer 后数值不变，
        # 但能随 state_dict 一起保存/恢复。
        self.register_buffer('ques', emb.weight.detach())
        '''generate two graphs'''
        self.G = G
        if dtg_mode == 'disentangled':
            required = ('homo_out', 'homo_in', 'het_out', 'het_in')
            if not isinstance(dtg_adjs, dict) or any(key not in dtg_adjs for key in required):
                raise ValueError(f'dtg_mode="disentangled" requires dtg_adjs dict with keys {required}')
            if C.EMB < 4 or C.EMB % 4 != 0:
                raise ValueError(f'dtg_mode="disentangled" requires C.EMB divisible by 4, got {C.EMB}')
            self.adj_out = None
            self.adj_in = None
            self.adj_homo_out = dtg_adjs['homo_out']
            self.adj_homo_in = dtg_adjs['homo_in']
            self.adj_het_out = dtg_adjs['het_out']
            self.adj_het_in = dtg_adjs['het_in']
            '''Disentangled DGCN (Low-Pass Homophilic + High-Pass Heterophilic)'''
            hid = C.EMB // 2
            out_ch = C.EMB // 4
            self.net_homo_out = GCN(nfeat=C.EMB, nhid=hid, nclass=out_ch)
            self.net_homo_in = GCN(nfeat=C.EMB, nhid=hid, nclass=out_ch)
            self.net_het_out = HighPassGCN(nfeat=C.EMB, nhid=hid, nclass=out_ch)
            self.net_het_in = HighPassGCN(nfeat=C.EMB, nhid=hid, nclass=out_ch)
        else:
            self.adj_out = adj_out
            self.adj_in = adj_in
            '''DGCN'''
            self.net1 = GCN(nfeat=C.EMB, nhid=C.EMB, nclass=int(C.EMB / 2))
            self.net2 = GCN(nfeat=C.EMB, nhid=C.EMB, nclass=int(C.EMB / 2))

        '''HGCN'''
        self.net = HGNN(in_ch=C.EMB,
                        n_hid=C.EMB,
                        n_class=C.EMB)
        '''GRU'''
        self.rnn1 = nn.GRU(C.EMB, hidden_dim, layer_dim, batch_first=True)
        self.rnn2 = nn.GRU(C.EMB, hidden_dim, layer_dim, batch_first=True)
        '''kd'''
        self.fc_c = nn.Linear(hidden_dim, C.NUM_OF_QUESTIONS)
        self.fc_t = nn.Linear(hidden_dim, C.NUM_OF_QUESTIONS)
        self.fc_ensemble = nn.Linear(2 * hidden_dim, C.NUM_OF_QUESTIONS)
        self.w1 = nn.Linear(hidden_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, hidden_dim)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        '''SkillGraph: HGCN'''
        ques_h = self.net(self.ques, self.G)
        # Historical checkpoints call DKT(G, outgoing, incoming), reversing the
        # argument names. net2 uses successor rows and net1 uses predecessor rows.
        alpha = getattr(self, 'personal_alpha', None)
        if isinstance(x, dict):
            nodes = x['nodes']
            pad = nodes.unsqueeze(-1) < 0
            indices = nodes.clamp_min(0)
            x_h = ques_h[indices].masked_fill(pad, 0)
            if alpha is None:
                x_d = self._population_embeddings()[indices].masked_fill(pad, 0)
            else:
                outgoing = self.net2.forward_personal(
                    self.ques, self.adj_in, nodes, x['out_rows'], x['out_neighbors'], x['out_counts'], alpha)
                incoming = self.net1.forward_personal(
                    self.ques, self.adj_out, nodes, x['in_rows'], x['in_neighbors'], x['in_counts'], alpha)
                x_d = torch.cat((outgoing, incoming), dim=-1)
        else:
            if alpha is not None:
                raise ValueError('personal transitions require prefix counts and indexed interaction nodes')
            x_h = x.matmul(ques_h)
            x_d = x.matmul(self._population_embeddings())

        '''gru'''
        out_h, _ = self.rnn1(x_h)
        out_d, _ = self.rnn2(x_d)

        warmup_cap = getattr(self, 'warmup_steps', 0)
        if isinstance(x, dict) and 'warmup_len' in x:
            warmup_len = x['warmup_len']
            if (warmup_len < 0).any() or (warmup_len > warmup_cap).any():
                raise ValueError(f'warmup_len outside valid range 0..{warmup_cap}')
            target_len = x['nodes'].size(1) - warmup_cap
            if target_len < 1:
                raise ValueError('Input sequence shorter than configured warmup_steps')
            offsets = warmup_len.unsqueeze(1) + torch.arange(target_len, device=out_h.device).unsqueeze(0)
            gather_idx = offsets.unsqueeze(-1).expand(-1, -1, out_h.size(-1))
            out_h = out_h.gather(1, gather_idx)
            out_d = out_d.gather(1, gather_idx)
        elif warmup_cap > 0:
            raise ValueError('warmup_steps > 0 requires warmup_len in batch')

        '''logits'''
        logit_c = self.fc_c(out_h)
        logit_t = self.fc_t(out_d)

        '''kd'''
        theta = self.sigmoid(self.w1(out_h) + self.w2(out_d))
        out_d = theta * out_d
        out_h = (1 - theta) * out_h
        emseble_logit = self.fc_ensemble(torch.cat([out_d, out_h], -1))

        heads = logit_c, logit_t, emseble_logit
        if getattr(self, 'history_mode', 'none') == 'none':
            return heads
        return (*heads, self._history_correction(x))

    def _history_correction(self, batch):
        """One correction per next-question target. Full-question KD uses the raw heads."""
        if not isinstance(batch, dict) or 'history_type' not in batch or 'previous_correct' not in batch:
            raise ValueError('Target history modes require indexed, annotated interactions.')
        kind = batch['history_type'][:, 1:]
        repeat = (kind == HistoryType.IMMEDIATE_REPEAT) | (kind == HistoryType.SPACED_REPEAT)
        related = kind == HistoryType.NEW_RELATED
        delta = repeat * self.history_bias[0] + related * self.history_bias[1]
        if self.history_mode != 'route':
            sign = batch['previous_correct'][:, 1:].to(delta.dtype) * 2 - 1
            # For shared weights both indices refer to the same scalar.
            slope = repeat * self.history_weight[0] + related * self.history_weight[-1]
            delta = delta + slope * sign
        return delta

    def _population_embeddings(self):
        if getattr(self, 'dtg_mode', 'original') == 'disentangled':
            homo_out = self.net_homo_out(self.ques, self.adj_homo_out)
            het_out = self.net_het_out(self.ques, self.adj_het_out)
            homo_in = self.net_homo_in(self.ques, self.adj_homo_in)
            het_in = self.net_het_in(self.ques, self.adj_het_in)
            return torch.cat((homo_out, het_out, homo_in, het_in), dim=-1)
        outgoing = self.net2(self.ques, self.adj_in)
        incoming = self.net1(self.ques, self.adj_out)
        return torch.cat((outgoing, incoming), dim=-1)
