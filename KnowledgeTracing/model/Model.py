# -*- coding: utf-8 -*-
# @Time : 2021/12/23 13:43
# @Author : Yumo
# @File : Model.py
# @Project: GOODKT
# @Comment :

import math

from KnowledgeTracing.hgnn_models import HGNN
from KnowledgeTracing.Constant import Constants as C
from KnowledgeTracing.data.target_history import (
    HistoryType, NUM_FAIL_STREAK_BUCKETS, bucketize_consec_fails,
)
import torch.nn as nn
import torch
from KnowledgeTracing.DirectedGCN.GCN import GCN, HighPassGCN


class SeqDiffEncoder(nn.Module):
    """LPKT-inspired gated consecutive-step difference residual encoder.

    For each valid step t >= 1 with a valid predecessor t - 1, encodes the
    non-degenerate transition triplet [x_t, x_t - x_{t-1}, |x_t - x_{t-1}|]
    into a bounded gated residual (sigmoid(gate) * tanh(gain)). Zero-initializing
    the output projection guarantees exact identity parity with the base encoder
    at step 0 of training while preserving immediate gradient flow.
    """

    def __init__(self, emb_dim, bottleneck_dim=None):
        super().__init__()
        if emb_dim < 1:
            raise ValueError('emb_dim must be positive')
        hidden = max(1, emb_dim // 4) if bottleneck_dim is None else bottleneck_dim
        if hidden < 1:
            raise ValueError('bottleneck_dim must be positive')
        self.bottleneck_dim = hidden
        self.in_proj = nn.Linear(3 * emb_dim, 2 * hidden)
        self.out_proj = nn.Linear(hidden, emb_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x, valid):
        # x: [B, T, D], valid: [B, T, 1] bool
        if x.size(1) <= 1:
            return x.masked_fill(~valid, 0)
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]
        has_prev = torch.zeros_like(valid)
        has_prev[:, 1:, :] = valid[:, :-1, :]
        active = valid & has_prev

        diff = (x - x_prev).masked_fill(~active, 0)
        features = torch.cat((x.masked_fill(~active, 0), diff, diff.abs()), dim=-1)
        gain, gate = self.in_proj(features).chunk(2, dim=-1)
        delta = self.out_proj(torch.sigmoid(gate) * torch.tanh(gain))
        return (x + delta.masked_fill(~active, 0)).masked_fill(~valid, 0)


class FailStreakCalibrator(nn.Module):
    """S5a target-conditioned causal consecutive-failure bucket calibrator.

    Strictly operates on causal `consec_fails` (count of consecutive immediately
    preceding failures on target question q_{t+1}, computed *before* answers[t+1])
    and student hidden states [out_h_t; out_d_t]. Bucket 0 (consec_fails == 0)
    is anchored to exact 0.0 so non-fail-streak targets (NAUC, spaced/outside
    repeats) remain untouched and bucket biases have no gauge collinearity with
    the output heads.

    - mode='bias' (S5a-bias): 10 zero-initialized per-bucket calibration offsets.
    - mode='interact' (S5a-interact): adds a bounded, scaled low-rank bilinear
      interaction between the bucket embedding and student hidden state [out_h; out_d]
      to improve within-bucket ranking AUC while starting identically at 0.0.
    """

    def __init__(self, mode, hidden_dim, emb_dim=32):
        super().__init__()
        if mode not in ('bias', 'interact'):
            raise ValueError(f'Unsupported FailStreakCalibrator mode: {mode}')
        if hidden_dim < 1 or emb_dim < 1:
            raise ValueError('hidden_dim and emb_dim must be positive')
        self.mode = mode
        self.emb_dim = emb_dim
        self.bucket_bias = nn.Embedding(NUM_FAIL_STREAK_BUCKETS, 1, padding_idx=0)
        nn.init.zeros_(self.bucket_bias.weight)
        if mode == 'interact':
            self.state_proj = nn.Linear(2 * hidden_dim, emb_dim)
            self.state_norm = nn.LayerNorm(emb_dim)
            self.bucket_emb = nn.Embedding(NUM_FAIL_STREAK_BUCKETS, emb_dim, padding_idx=0)
            nn.init.zeros_(self.bucket_emb.weight)
            self.scale = emb_dim ** -0.5

    def forward(self, consec_fails, out_h, out_d):
        # consec_fails: [B, T-1] integer >= 0; out_h, out_d: [B, T-1, H]
        buckets = bucketize_consec_fails(consec_fails).long()
        active = (buckets > 0).to(out_h.dtype)
        delta = self.bucket_bias(buckets).squeeze(-1)
        if self.mode == 'interact':
            state = torch.cat((out_h, out_d), dim=-1)
            z = torch.tanh(self.state_norm(self.state_proj(state)))
            inter = (z * self.bucket_emb(buckets)).sum(dim=-1) * self.scale
            delta = delta + inter
        return delta * active


class DKT(nn.Module):

    def __init__(self, hidden_dim, layer_dim, G, adj_in, adj_out, personal_alpha=None,
                 history_mode='none', warmup_steps=0, dtg_mode='original', dtg_adjs=None,
                 seq_diff=False, seq_diff_branch='both',
                 fail_streak_mode='none', fail_streak_dim=None):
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
        if not isinstance(seq_diff, bool):
            raise ValueError('seq_diff must be a boolean')
        if seq_diff_branch not in C.SEQ_DIFF_BRANCHES:
            raise ValueError(f'Unknown seq_diff_branch: {seq_diff_branch}')
        if not seq_diff and seq_diff_branch != 'both':
            raise ValueError('seq_diff_branch requires seq_diff=True')
        self.seq_diff = seq_diff
        self.seq_diff_branch = seq_diff_branch
        if fail_streak_mode not in C.FAIL_STREAK_MODES:
            raise ValueError(f'Unknown fail_streak_mode: {fail_streak_mode}')
        fs_dim = C.FAIL_STREAK_DIM if fail_streak_dim is None else fail_streak_dim
        if not isinstance(fs_dim, int) or isinstance(fs_dim, bool) or fs_dim < 1:
            raise ValueError('fail_streak_dim must be a positive integer')
        self.fail_streak_mode = fail_streak_mode
        self.fail_streak_dim = fs_dim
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
        if seq_diff:
            # Allocated after backbone modules so RNG initialization of shared layers
            # remains identical to the seq_diff=False anchor under the same seed.
            if seq_diff_branch in ('both', 'cahg'):
                self.seq_diff_h = SeqDiffEncoder(C.EMB)
            if seq_diff_branch in ('both', 'dtg'):
                self.seq_diff_d = SeqDiffEncoder(C.EMB)
        if fail_streak_mode != 'none':
            # Allocated last so backbone + SeqDiff RNG initialization matches the
            # fail_streak_mode='none' anchor bit-for-bit under identical seeds.
            self.fail_streak_calibrator = FailStreakCalibrator(
                fail_streak_mode, hidden_dim, emb_dim=fs_dim,
            )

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

        if getattr(self, 'seq_diff', False):
            valid = ~pad if isinstance(x, dict) else (x.abs().sum(dim=-1, keepdim=True) > 0)
            branch = getattr(self, 'seq_diff_branch', 'both')
            if branch in ('both', 'cahg'):
                x_h = self.seq_diff_h(x_h, valid)
            if branch in ('both', 'dtg'):
                x_d = self.seq_diff_d(x_d, valid)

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

        raw_h, raw_d = out_h, out_d

        '''logits'''
        logit_c = self.fc_c(out_h)
        logit_t = self.fc_t(out_d)

        '''kd'''
        theta = self.sigmoid(self.w1(out_h) + self.w2(out_d))
        out_d = theta * out_d
        out_h = (1 - theta) * out_h
        emseble_logit = self.fc_ensemble(torch.cat([out_d, out_h], -1))

        heads = logit_c, logit_t, emseble_logit
        delta = None
        if getattr(self, 'history_mode', 'none') != 'none':
            delta = self._history_correction(x)
        if getattr(self, 'fail_streak_mode', 'none') != 'none':
            fs_delta = self._fail_streak_correction(x, raw_h, raw_d)
            delta = fs_delta if delta is None else (delta + fs_delta)
        if delta is None:
            return heads
        return (*heads, delta)

    def _fail_streak_correction(self, batch, raw_h, raw_d):
        """Causal per-target correction using consec_fails[:, 1:] and states at step <= t."""
        if not isinstance(batch, dict) or 'consec_fails' not in batch:
            raise ValueError('Fail-streak calibration requires indexed batches with consec_fails metadata.')
        counts = batch['consec_fails'][:, 1:]
        return self.fail_streak_calibrator(counts, raw_h[:, :-1, :], raw_d[:, :-1, :])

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
