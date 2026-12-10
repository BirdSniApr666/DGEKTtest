# --------------------------------------------------------
# Utility functions for Hypergraph
#
# Author: Yifan Feng
# Date: November 2018
# --------------------------------------------------------
import math
import numpy as np
import torch
import torch.nn.functional as F
import scipy.sparse as sp


class FactorizedHypergraph(torch.nn.Module):
    """Multiply by D_v(W)^(-1/2) H W D_e^(-1) H^T D_v(W)^(-1/2) in O(nnz).

    When ``learnable_weights=False`` (default), uses fixed unit weights W = I
    and keeps zero trainable parameters for exact backward compatibility.
    When ``learnable_weights=True``, registers learnable positive diagonal
    hyperedge weights ``w = softplus(raw_edge_weight)`` initialized to ``1.0``
    and dynamically renormalizes vertex degrees ``d_v(w) = H w`` so the
    spectral radius stays strictly bounded by 1.0 (HGNN Eq. 10).
    """

    def __init__(self, incidence, learnable_weights=False, raw_incidence=None, incidence_de=None):
        super().__init__()
        self.learnable_weights = bool(learnable_weights)
        if not self.learnable_weights:
            self.register_buffer('incidence', incidence, persistent=False)
            self.register_buffer('incidence_t', incidence.transpose(0, 1).coalesce(), persistent=False)
        else:
            if raw_incidence is None or incidence_de is None:
                raise ValueError('learnable_weights=True requires raw_incidence and incidence_de')
            n_edges = int(raw_incidence.size(1))
            init_raw = math.log(math.expm1(1.0))
            self.raw_edge_weight = torch.nn.Parameter(
                torch.full((n_edges,), init_raw, dtype=torch.float32)
            )
            self.register_buffer('raw_incidence', raw_incidence, persistent=False)
            self.register_buffer('incidence_de', incidence_de, persistent=False)
            self.register_buffer('incidence_de_t', incidence_de.transpose(0, 1).coalesce(), persistent=False)

    @property
    def edge_weights(self):
        if not self.learnable_weights:
            return None
        return F.softplus(self.raw_edge_weight).clamp_min(1e-6)

    def matmul(self, features):
        if not self.learnable_weights:
            return torch.sparse.mm(self.incidence, torch.sparse.mm(self.incidence_t, features))
        w = self.edge_weights.to(dtype=features.dtype, device=features.device)
        dv = torch.sparse.mm(self.raw_incidence, w.unsqueeze(-1)).squeeze(-1)
        # Clamp inside the masked branch so autograd never encounters 0 * (-inf) on isolated nodes.
        inv_sqrt_dv = torch.where(dv > 0, dv.clamp_min(1e-12).rsqrt(), torch.zeros_like(dv))
        x = features * inv_sqrt_dv.unsqueeze(-1)
        edge_msg = torch.sparse.mm(self.incidence_de_t, x)
        edge_msg = edge_msg * w.unsqueeze(-1)
        out = torch.sparse.mm(self.incidence_de, edge_msg)
        return out * inv_sqrt_dv.unsqueeze(-1)


def generate_factorized_G_from_H(H, learnable_weights=False):
    """Build an O(nnz) factorized hypergraph operator from incidence matrix H."""
    incidence = sp.coo_matrix(H, dtype=np.float64, copy=True)
    if not np.isfinite(incidence.data).all() or (incidence.data < 0).any():
        raise ValueError('Hypergraph incidence weights must be finite and non-negative')
    vertex_degree = np.asarray(incidence.sum(axis=1)).ravel()
    edge_degree = np.asarray(incidence.sum(axis=0)).ravel()
    incidence.eliminate_zeros()
    if not learnable_weights:
        # Every stored incidence has strictly positive vertex and edge degrees.
        incidence.data /= np.sqrt(vertex_degree[incidence.row] * edge_degree[incidence.col])
        return FactorizedHypergraph(sparse_mx_to_torch_sparse_tensor(incidence))
    raw_tensor = sparse_mx_to_torch_sparse_tensor(incidence)
    de_scaled = incidence.copy()
    de_scaled.data = de_scaled.data / np.sqrt(edge_degree[de_scaled.col])
    de_tensor = sparse_mx_to_torch_sparse_tensor(de_scaled)
    return FactorizedHypergraph(
        None,
        learnable_weights=True,
        raw_incidence=raw_tensor,
        incidence_de=de_tensor,
    )


def generate_G_from_H(H, variable_weight=False):
    """
    calculate G from hypgraph incidence matrix H
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    H = np.array(H)
    n_edge = H.shape[1] # Number of columns of matrix = number of hyperedge
    # the weight of the hyperedge
    W = np.ones(n_edge)
    # the degree of the node
    DV = np.sum(H *W, axis=1)
    # the degree of the hyperedge
    DE = np.sum(H, axis=0)
    # np.mat 在 numpy>=2.0 已移除，np.asmatrix 是数值等价的替代（返回同一 np.matrix 视图）
    invDE = np.asmatrix(np.diag(np.power(DE, float(-1))))
    DV2 = np.asmatrix(np.diag(np.power(DV, -0.5)))
    W = np.asmatrix(np.diag(W))
    H = np.asmatrix(H)
    HT = H.T

    if variable_weight:
        DV2_H = DV2 * H
        invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        G = DV2 * H * W * invDE * HT * DV2
        G = sparse_mx_to_torch_sparse_tensor(sp.coo_matrix(G))
        # G = torch.Tensor(G)
        return G


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor.把一个sparse matrix转为torch中的稀疏张量"""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()
