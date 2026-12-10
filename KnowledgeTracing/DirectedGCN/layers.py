import math

import torch

from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class GraphConvolution(Module):

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class HighPassGraphConvolution(Module):
    """Normalized directed high-pass graph convolution for heterophilic edges.

    Computes ``((I - gamma * P) X W) / (1 + gamma) + b`` where ``P`` is a
    row-normalized bipartite heterophilic transition matrix without self-loops
    and ``gamma = sigmoid(raw_gamma) in (0, 1)`` is a learnable sharpening
    strength (initialized to 0.5). The ``1 / (1 + gamma)`` factor bounds the
    spectral radius and infinity-norm at 1.0, matching the low-pass channel and
    keeping isolated nodes (zero rows in ``P``) finite and well-scaled.
    """

    def __init__(self, in_features, out_features, bias=True, init_gamma=0.5):
        super(HighPassGraphConvolution, self).__init__()
        if not (0.0 < init_gamma < 1.0):
            raise ValueError('init_gamma must lie strictly in (0, 1)')
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        raw_gamma = math.log(init_gamma / (1.0 - init_gamma))
        self.raw_gamma = Parameter(torch.tensor(raw_gamma, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    @property
    def gamma(self):
        return torch.sigmoid(self.raw_gamma)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        neigh = torch.spmm(adj, support)
        gamma = self.gamma.to(dtype=support.dtype, device=support.device)
        output = (support - gamma * neigh) / (1.0 + gamma)
        if self.bias is not None:
            return output + self.bias
        return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'
