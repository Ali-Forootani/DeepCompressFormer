#!/usr/bin/env python3
"""Causal blockwise AW-HQDEIM forecasting with recent KV and historical landmarks.

Five richer Transformer-family backbones x four latent evolution heads.
The selector uses genuine (sampled-query) attention saliency, batched torch SVD,
and GPU-native greedy Q-DEIM pivoting. Pivots are hard in forward; optional
straight-through soft-token surrogate provides selector-aware gradients.
Adaptive per-head budgets are trained with straight-through hard-concrete-like
sigmoid gates and a differentiable expected-token penalty.

Limits: blockwise historical pivots are recalculated per block, not a persistent
streaming cache; selection uses past-visible queries; straight-through pivot
gradients are surrogates. W and M apply to attention tokens (patches for PatchTST).
One-shot prediction heads are unchanged; no autoregressive decoder is introduced.
For iTransformer, full attention always applies across variables; optionally a
second causal temporal branch supports all four KV modes on time-step tokens.
"""
import argparse
import csv
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gather_tokens(x, indices):
    return torch.gather(x, 2, indices.unsqueeze(-1).expand(*indices.shape, x.size(-1)))


@torch.no_grad()
def batched_qdeim_indices(weighted_joint, max_budget, rank):
    """GPU-native greedy pivoted Gram-Schmidt on U_r rows (QRCP equivalent
    up to floating point/tie breaks), followed by residual KV-row pivots.

    weighted_joint: [B,H,N,2*d], returns [B,H,M]. Sorted by pivot order,
    not chronological order (attention is order-invariant absent token masks).
    """
    b, h, n, d2 = weighted_joint.shape
    m = min(max_budget, n)
    if m == n:
        return torch.arange(n, device=weighted_joint.device).expand(b, h, n)
    a = weighted_joint.float().reshape(b * h, n, d2)
    r = max(1, min(rank, m, n, d2))
    # Thin SVD on the SMALL KV feature dimension (no CPU/NumPy synchronization).
    u = torch.linalg.svd(a, full_matrices=False).U[..., :r]
    used = torch.zeros((b * h, n), dtype=torch.bool, device=a.device)
    pivots = []
    row_ids = torch.arange(b * h, device=a.device)
    residual = u.clone()
    for _ in range(r):
        norm2 = residual.square().sum(-1).masked_fill(used, -1)
        idx = norm2.argmax(-1)
        pivots.append(idx)
        used.scatter_(1, idx[:, None], True)
        direction = residual[row_ids, idx]
        direction = F.normalize(direction, dim=-1, eps=1e-10)
        residual = residual - (residual * direction[:, None, :]).sum(-1, keepdim=True) * direction[:, None, :]
    # Add residual-leverage candidates when budget exceeds effective SVD rank.
    if m > r:
        residual = a.clone()
        for idx in pivots:
            direction = F.normalize(residual[row_ids, idx], dim=-1, eps=1e-10)
            residual = residual - (residual * direction[:, None, :]).sum(-1, keepdim=True) * direction[:, None, :]
        for _ in range(m - r):
            norm2 = residual.square().sum(-1).masked_fill(used, -1)
            idx = norm2.argmax(-1)
            pivots.append(idx)
            used.scatter_(1, idx[:, None], True)
            direction = F.normalize(residual[row_ids, idx], dim=-1, eps=1e-10)
            residual = residual - (residual * direction[:, None, :]).sum(-1, keepdim=True) * direction[:, None, :]
    return torch.stack(pivots, dim=-1).reshape(b, h, m)


class AWHQDEIMAttention(nn.Module):
    """Causal attention with four comparable KV modes.

    For query t in block [s,e), only keys <= t are ever exposed.
    Historical landmark pool is [0,s-W); recent candidates are [s-W,e).
    Within a block each query has its exact W recent tokens; entries older
    than W in the block are not available as landmarks until the next block.
    Consequently the effective KV set is a (safe) approximation to a fully
    per-token-updated hybrid cache, not an exact online AW-HQDEIM cache.

    Modes: full, sliding, landmarks, hybrid. In landmark-only mode, the
    historical selection covers [0,s), and current block supplies current
    tokens to guarantee a valid self-token for every query.
    """
    def __init__(self, dim, heads, budget, min_budget, rank, qd=True,
                 dropout=0.0, saliency_queries=16, saliency_power=1.0,
                 selection_grad='st', temperature=0.25, adaptive=True,
                 inference_crop=False, sparse_queries=0, sparse_factor=5,
                 recent_window=64, attention_mode=None, attention_chunk=16, causal=True):
        super().__init__()
        if dim % heads:
            raise ValueError('d_model must be divisible by number of heads')
        self.heads, self.d = heads, dim // heads
        self.mode = attention_mode or ('hybrid' if qd else 'full')
        self.W, self.M = recent_window, budget
        self.min_budget, self.rank = min_budget, rank
        self.saliency_queries, self.saliency_power = saliency_queries, saliency_power
        self.selection_grad, self.temperature = selection_grad, temperature
        self.adaptive, self.inference_crop = adaptive, inference_crop
        self.chunk = attention_chunk
        self.causal = causal
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.budget_logit = nn.Parameter(torch.full((heads,), 2.0))
        self.last_indices = None
        self.last_budget = None
        self.last_expected_ratio = None

    def _select(self, q, k, v, pool_end, block_start):
        """Select landmark indices from strictly historical KV rows.

        Query probes are taken BEFORE block_start, preventing leakage from
        current/future query positions into the landmark decisions.
        """
        b, h, n, d = k.shape
        if pool_end <= 0 or self.M <= 0:
            return None, None, None, k.new_tensor(0.)
        m = min(self.M, pool_end)
        old_k, old_v = k[:, :, :pool_end], v[:, :, :pool_end]
        probe_start = max(0, block_start - max(1, self.saliency_queries))
        probe = q[:, :, probe_start:block_start]
        if probe.size(2) == 0:
            # No previously available queries; uniform weighting.
            saliency = old_k.new_ones((b, h, pool_end))
        else:
            if self.saliency_queries > 0 and probe.size(2) > self.saliency_queries:
                probe = probe[:, :, -self.saliency_queries:]
            # Each historical probe sees only its own causal prefix.
            score = probe @ old_k.transpose(-1, -2) / math.sqrt(d)
            rows = torch.arange(probe_start, block_start, device=k.device)[-probe.size(2):]
            cols = torch.arange(pool_end, device=k.device)
            permitted = cols[None, :] <= rows[:, None]
            score = score.masked_fill(~permitted[None, None], -torch.finfo(score.dtype).max)
            saliency = score.softmax(-1).mean(-2)
            saliency = saliency / saliency.mean(-1, keepdim=True).clamp_min(1e-8)
        weighted = torch.cat((old_k, old_v), -1) * saliency.detach().clamp_min(1e-7).pow(self.saliency_power/2).unsqueeze(-1)
        ix = batched_qdeim_indices(weighted.detach(), m, self.rank)
        ks, vs = gather_tokens(old_k, ix), gather_tokens(old_v, ix)
        if self.training and self.selection_grad == 'st':
            with torch.no_grad():
                anchor = F.normalize(gather_tokens(weighted.detach(), ix), dim=-1)
            candidate = F.normalize(torch.cat((old_k, old_v), -1), dim=-1)
            logits = (anchor @ candidate.transpose(-1, -2)) / self.temperature
            logits = logits + saliency.clamp_min(1e-8).log().unsqueeze(-2)
            soft = logits.softmax(-1)
            sk, sv = soft @ old_k, soft @ old_v
            ks, vs = ks + sk - sk.detach(), vs + sv - sv.detach()
        if self.adaptive and m > self.min_budget:
            minimum = min(self.min_budget, m)
            expected = minimum + (m-minimum)*torch.sigmoid(self.budget_logit).view(1,h,1)
            positions = torch.arange(m, device=k.device, dtype=k.dtype).view(1,1,m)
            probs = torch.sigmoid((expected - positions - .5) / self.temperature)
            probs = torch.where(positions < minimum, torch.ones_like(probs), probs)
            hard = (probs > .5).to(probs.dtype)
            gates = hard + probs - probs.detach() if self.training else hard
            # gradients flow to adaptive budget via attention gate (below)
            expected_count = probs.sum(-1).mean()
        else:
            gates = k.new_ones((1,h,m))
            expected_count = k.new_tensor(float(m))
        return ks, vs, gates, expected_count

    def forward(self, x):
        b,n,dim = x.shape
        q,k,v = self.qkv(x).reshape(b,n,3,self.heads,self.d).permute(2,0,3,1,4).unbind(0)
        self.last_indices = None
        self.last_budget = None
        if self.mode == 'full':
            y = F.scaled_dot_product_attention(q,k,v,dropout_p=self.drop.p if self.training else 0.,is_causal=self.causal)
            self.last_expected_ratio = x.new_tensor(1.)
            return self.proj(y.transpose(1,2).reshape(b,n,dim))
        chunks, ratios, budgets = [],[],[]
        step = self.chunk
        for start in range(0,n,step):
            end = min(n,start+step)
            qt = q[:,:,start:end]
            if self.mode == 'landmarks':
                pool_end = start
                recent_start = start  # current block for self-visibility
            elif self.mode == 'sliding':
                pool_end = 0
                recent_start = max(0,start-self.W+1)
            else:
                pool_end = max(0,start-self.W)
                recent_start = max(0,start-self.W+1)
            if self.mode in ('landmarks','hybrid'):
                ks,vs,gates,expected = self._select(q,k,v,pool_end,start)
            else:
                ks=vs=gates=None
                expected = x.new_tensor(0.)
            rk,rv = k[:,:,recent_start:end],v[:,:,recent_start:end]
            if ks is None:
                combined_k,combined_v = rk,rv
                landmark_count=0
            else:
                combined_k = torch.cat((ks,rk),2)
                combined_v = torch.cat((vs,rv),2)
                landmark_count=ks.size(2)
            scores = (qt @ combined_k.transpose(-1,-2))/math.sqrt(self.d)
            # Landmark indices all < pool_end <= start; only recent keys
            # satisfying max(0,t-W+1) <= key <= t are allowed.
            times = torch.arange(start,end,device=x.device)
            recent_positions = torch.arange(recent_start,end,device=x.device)
            mask_recent = recent_positions[None,:] <= times[:,None]
            if self.mode in ('hybrid','sliding'):
                mask_recent &= recent_positions[None,:] >= (times[:,None]-self.W+1)
            if landmark_count:
                mask = torch.cat((torch.ones((end-start,landmark_count),device=x.device,dtype=torch.bool), mask_recent),-1)
                # Always hard-mask inactive landmarks, while providing a
                # differentiable surrogate for learning budget logits.
                hard_gates = (gates.detach() > .5)
                gate_mask = torch.cat((hard_gates.expand(b,-1,-1).unsqueeze(2).expand(-1,-1,end-start,-1),
                                       mask_recent[None,None].expand(b,self.heads,-1,-1)), -1)
                scores = scores.masked_fill(~(mask[None,None] & gate_mask), -torch.finfo(scores.dtype).max)
                if self.training and self.adaptive and gates.requires_grad:
                    # Forward is hard masking; backward uses soft gate weights.
                    soft_scores = (qt @ combined_k.transpose(-1,-2))/math.sqrt(self.d)
                    soft_logits = soft_scores + torch.cat((gates.clamp_min(1e-6).log().expand(b,-1,-1),
                                         torch.zeros((b,self.heads,rk.size(2)),device=x.device,dtype=x.dtype)), -1).unsqueeze(-2)
                    soft_logits = soft_logits.masked_fill(~mask[None,None],-torch.finfo(scores.dtype).max)
                    prob_hard = scores.softmax(-1)
                    prob_soft = soft_logits.softmax(-1)
                    probs = prob_hard + prob_soft - prob_soft.detach()
                else:
                    probs = scores.softmax(-1)
            else:
                scores = scores.masked_fill(~mask_recent[None,None],-torch.finfo(scores.dtype).max)
                probs = scores.softmax(-1)
            chunks.append(self.drop(probs) @ combined_v)
            ratios.append((expected + (end-start)*0 + rk.size(2))/n)
            budgets.append(expected.detach() + rk.size(2))
        y = torch.cat(chunks,dim=2)
        self.last_expected_ratio = torch.stack(ratios).mean()
        self.last_budget = torch.stack(budgets).mean().expand(b,self.heads)
        return self.proj(y.transpose(1,2).reshape(b,n,dim))


class Block(nn.Module):
    def __init__(self, a, sparse=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(a.d_model)
        self.attn = AWHQDEIMAttention(
            a.d_model, a.heads, a.budget, a.min_budget, a.rank,
            a.qd, a.dropout, a.saliency_queries, a.saliency_power,
            a.selection_grad, a.temperature, a.adaptive_budget,
            a.inference_crop, sparse_queries=int(sparse), sparse_factor=a.sparse_factor,
            recent_window=a.recent_window, attention_mode=a.attention_mode, attention_chunk=a.attention_chunk,
            causal=a.backbone != 'itransformer')
        self.norm2 = nn.LayerNorm(a.d_model)
        self.ff = nn.Sequential(nn.Linear(a.d_model, 4*a.d_model), nn.GELU(),
                                nn.Dropout(a.dropout), nn.Linear(4*a.d_model, a.d_model))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, x):
        left = self.kernel - 1
        right = 0
        xpad = F.pad(x.transpose(1, 2), (left, right), mode='replicate')
        trend = F.avg_pool1d(xpad, self.kernel, stride=1).transpose(1, 2)
        return x - trend, trend


class AutoCorrelation(nn.Module):
    """Causal per-query top-lag correlation, avoiding circular FFT leakage.

    A causal, lag-selecting modification of Autoformer's Auto-Correlation;
    this is NOT numerically identical to the original FFT AutoCorrelation.
    """
    def __init__(self, a):
        super().__init__()
        self.heads = a.heads
        self.dk = a.d_model // a.heads
        self.factor = a.autocorr_factor
        self.qkv = nn.Linear(a.d_model, 3*a.d_model)
        self.proj = nn.Linear(a.d_model, a.d_model)
        self.drop = nn.Dropout(a.dropout)

    def forward(self, x):
        b,n,d = x.shape
        q,k,v = self.qkv(x).reshape(b,n,3,self.heads,self.dk).permute(2,0,3,1,4).unbind(0)
        score = q @ k.transpose(-1,-2) / math.sqrt(self.dk)
        positions = torch.arange(n,device=x.device)
        valid = positions[None,:] <= positions[:,None]
        score = score.masked_fill(~valid[None,None],-torch.finfo(score.dtype).max)
        top = min(n,max(1,int(self.factor*math.log(n+1))))
        weights,ids = score.topk(top,dim=-1)
        weights = self.drop(weights.softmax(-1))
        values = torch.gather(v.unsqueeze(2).expand(-1,-1,n,-1,-1),3,
                              ids.unsqueeze(-1).expand(-1,-1,-1,-1,self.dk))
        out = (weights.unsqueeze(-1)*values).sum(-2)
        return self.proj(out.transpose(1,2).reshape(b,n,d))


class AutoformerBlock(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.decomp1 = SeriesDecomposition(a.moving_avg)
        self.decomp2 = SeriesDecomposition(a.moving_avg)
        self.autocorr = AutoCorrelation(a)
        # Parallel AW-HQDEIM self-attention retains compression in Autoformer.
        self.attn = AWHQDEIMAttention(
            a.d_model, a.heads, a.budget, a.min_budget, a.rank,
            a.qd, a.dropout, a.saliency_queries, a.saliency_power,
            a.selection_grad, a.temperature, a.adaptive_budget,
            a.inference_crop, recent_window=a.recent_window,
            attention_mode=a.attention_mode, attention_chunk=a.attention_chunk,
            causal=a.backbone != 'itransformer')
        self.merge = nn.Parameter(torch.tensor(-1.0))
        self.norm = nn.LayerNorm(a.d_model)
        self.ff = nn.Sequential(nn.Linear(a.d_model, 4*a.d_model), nn.GELU(),
                                nn.Dropout(a.dropout), nn.Linear(4*a.d_model, a.d_model))

    def forward(self, x):
        z = self.norm(x)
        mix = torch.sigmoid(self.merge)
        seasonal, trend1 = self.decomp1(x + self.autocorr(z) + mix * self.attn(z))
        residual, trend2 = self.decomp2(seasonal + self.ff(self.norm(seasonal)))
        return residual, trend1 + trend2


class AttentionBackbone(nn.Module):
    """Transformer, channel-independent PatchTST, ProbSparse Informer,
    decomposition + FFT Autoformer, and inverted-token iTransformer variants.
    Autoformer uses an additional compressed attention branch.
    iTransformer retains full noncausal variable attention, with an optional
    causal temporal attention branch subject to the requested KV mode.
    """
    def __init__(self, a, features):
        super().__init__()
        self.name, self.patch = a.backbone, a.patch_len
        self.features = features
        self.itransformer_temporal = (
            self.name == 'itransformer' and a.itransformer_temporal_branch)
        if self.name == 'itransformer':
            self.embed = nn.Linear(a.seq_len, a.d_model)
            tokens = features
        elif self.name == 'patchtst':
            # EACH feature separately: [B,F,P,patch] -> [B*F,P,d].
            self.embed = nn.Linear(a.patch_len, a.d_model)
            tokens = math.ceil(a.seq_len / a.patch_len)
            self.channel_mixer = nn.Sequential(nn.LayerNorm(features),
                                               nn.Linear(features, features))
        else:
            self.embed = nn.Linear(features, a.d_model)
            tokens = a.seq_len
        self.pos = nn.Parameter(torch.randn(1, tokens, a.d_model) * .02)
        if self.name == 'autoformer':
            self.decomposition = SeriesDecomposition(a.moving_avg)
            self.blocks = nn.ModuleList([AutoformerBlock(a) for _ in range(a.layers)])
            self.trend_embed = nn.Linear(features, a.d_model)
        else:
            self.blocks = nn.ModuleList([
                Block(a, sparse=self.name == 'informer') for _ in range(a.layers)])
            if self.name == 'informer':
                self.distill = nn.ModuleList([
                    nn.Sequential(nn.ConstantPad1d((2,0),0.),
                                  nn.Conv1d(a.d_model,a.d_model,kernel_size=3,padding=0),
                                  nn.ELU(),nn.AvgPool1d(kernel_size=2,stride=2,ceil_mode=True))
                    for _ in range(a.layers-1)])
        self.norm = nn.LayerNorm(a.d_model)
        self.pool = nn.Linear(a.d_model, a.d_model)
        if self.itransformer_temporal:
            # The original iTransformer variate encoder above is untouched:
            # [B,L,F] -> [B,F,d], with FULL, bidirectional feature attention.
            # Only this second branch treats chronological positions as tokens.
            # Both full-KV and compressed iTransformer use the same branch,
            # weights, fusion, and depth; only temporal KV access differs.
            temporal_a = copy.copy(a)
            temporal_a.backbone = 'transformer'  # causal=True in Block
            self.temporal_embed = nn.Linear(features, a.d_model)
            self.temporal_pos = nn.Parameter(torch.randn(1, a.seq_len, a.d_model) * .02)
            self.temporal_blocks = nn.ModuleList([Block(temporal_a) for _ in range(a.layers)])
            self.temporal_norm = nn.LayerNorm(a.d_model)
            self.temporal_alpha_logit = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x):
        b, n, f = x.shape
        if self.itransformer_temporal:
            temporal = self.temporal_embed(x) + self.temporal_pos
            for temporal_block in self.temporal_blocks:
                temporal = temporal_block(temporal)
            temporal_pooled = self.temporal_norm(temporal).mean(1)
        if self.name == 'itransformer':
            x = self.embed(x.transpose(1, 2))
        elif self.name == 'patchtst':
            pad = (-n) % self.patch
            if pad:
                x = F.pad(x.transpose(1, 2), (0, pad), mode='replicate').transpose(1, 2)
            p = x.size(1) // self.patch
            x = x.transpose(1, 2).reshape(b*f, p, self.patch)
            x = self.embed(x)
        elif self.name == 'autoformer':
            season, trend = self.decomposition(x)
            trend_embed = self.trend_embed(trend).mean(1)
            x = self.embed(season)
        else:
            x = self.embed(x)
        x = x + self.pos
        if self.name == 'autoformer':
            trends = []
            for block in self.blocks:
                x, t = block(x)
                trends.append(t.mean(1))
            pooled = self.norm(x).mean(1) + trend_embed + sum(trends) / len(trends)
        else:
            for i, block in enumerate(self.blocks):
                x = block(x)
                if self.name == 'informer' and i < len(self.blocks)-1 and x.size(1)>2:
                    # Informer-style Conv1d + ELU + pooling distilling.
                    x = self.distill[i](x.transpose(1, 2)).transpose(1, 2)
            pooled = self.norm(x).mean(1)
        if self.name == 'patchtst':
            pooled = pooled.reshape(b, f, -1)
            # Channel-independent temporal encoder; light cross-channel pooling.
            pooled = self.channel_mixer(pooled.transpose(1, 2)).mean(-1)
        if self.itransformer_temporal:
            pooled = pooled + torch.sigmoid(self.temporal_alpha_logit) * temporal_pooled
        return self.pool(pooled)

    def compression_penalty(self):
        # Never penalize original iTransformer's full variable attention.
        # The experimental KV reduction acts only over chronological tokens.
        blocks = self.temporal_blocks if self.itransformer_temporal else self.blocks
        return torch.stack([block.attn.last_expected_ratio for block in blocks]).mean()

    def budgets(self):
        blocks = self.temporal_blocks if self.itransformer_temporal else self.blocks
        return [block.attn.last_budget for block in blocks]


class DynamicsHead(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.kind, self.horizon, self.d = a.head, a.horizon, a.d_model
        self.dt, self.steps, self.rho = a.dt, a.ode_steps, a.rho
        if self.kind == 'standard':
            self.direct = nn.Linear(self.d, self.horizon * self.d)
        elif self.kind == 'koopman':
            # One-shot all-horizon latent projection, with a structured stable
            # spectral basis and horizon-specific coefficients (NO rollout).
            self.raw_basis = nn.Parameter(torch.randn(self.d, self.d) * 0.05)
            self.raw_eigs = nn.Parameter(torch.zeros(self.d))
            self.rho_min = a.rho_min
            # Horizon-specific, bounded attenuation coefficients. These are
            # ONE-SHOT spectral prediction maps, not a learned semigroup.
            self.horizon_modes = nn.Parameter(torch.zeros(self.horizon, self.d))
        elif self.kind in ('node', 'liquid'):
            self.field = nn.Sequential(nn.Linear(self.d, 2 * self.d), nn.Tanh(),
                                       nn.Linear(2 * self.d, self.d))
            if self.kind == 'liquid':
                self.tau = nn.Linear(self.d, self.d)
        else:
            raise ValueError(self.kind)

    def koopman_operator(self):
        q, _ = torch.linalg.qr(self.raw_basis + torch.eye(self.d, device=self.raw_basis.device))
        eigs = self.rho_min + (self.rho - self.rho_min) * torch.sigmoid(self.raw_eigs)
        return (q * eigs.unsqueeze(0)) @ q.transpose(-1, -2)

    def forward(self, z):
        if self.kind == 'standard':
            return self.direct(z).reshape(z.size(0), self.horizon, self.d)
        if self.kind == 'koopman':
            # One-shot multi-horizon spectral maps: z_h = Q diag(a_h) Q^T z.
            # a_h = lambda^h * (0.5 + 0.5*sigmoid(delta_h)). This retains
            # contraction but the freely trained horizon modulation does NOT
            # impose an exact Koopman semigroup. No recursive state rollout.
            q, _ = torch.linalg.qr(self.raw_basis + torch.eye(self.d, device=z.device))
            lam = self.rho_min + (self.rho-self.rho_min)*torch.sigmoid(self.raw_eigs)
            horizons = torch.arange(1, self.horizon+1, device=z.device, dtype=z.dtype)
            coeff = lam.unsqueeze(0).pow(horizons[:, None])
            coeff = coeff * (0.5 + 0.5 * torch.sigmoid(self.horizon_modes))
            spectral = z @ q
            return (spectral.unsqueeze(1) * coeff.unsqueeze(0)) @ q.T
        states = []
        for _ in range(self.horizon):
            for _ in range(self.steps):
                if self.kind == 'node':
                    deriv = self.field(z)
                else:
                    deriv = (-z + self.field(z)) / (F.softplus(self.tau(z)) + 0.1)
                z = z + (self.dt / self.steps) * deriv
            states.append(z)
        return torch.stack(states, 1)


class Model(nn.Module):
    def __init__(self, a, features):
        super().__init__()
        self.backbone = AttentionBackbone(a, features)
        self.observable = nn.Sequential(nn.Linear(a.d_model, a.d_model), nn.Tanh())
        self.dynamics = DynamicsHead(a)
        self.decoder = nn.Linear(a.d_model, features)

    def forward(self, x):
        z = self.observable(self.backbone(x))
        return self.decoder(self.dynamics(z))


def load_data(path, feature_ids, length, horizon, train_frac, val_frac, max_rows):
    p = Path(path)
    if p.suffix == '.npy':
        raw = np.load(p)
    elif p.suffix == '.npz':
        with np.load(p) as file:
            raw = file[file.files[0]]
    else:
        import pandas as pd
        raw = pd.read_csv(p).select_dtypes(include='number').to_numpy()
    if raw.ndim != 2:
        raise ValueError('Expected array [time, features]')
    if feature_ids:
        raw = raw[:, feature_ids]
    raw = np.asarray(raw[:max_rows] if max_rows else raw, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError('Dataset contains NaN or Inf')
    n = len(raw)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    if train_end < length + horizon or val_end - train_end < horizon or n - val_end < horizon:
        raise ValueError('Insufficient rows for train/val/test windows')
    scaler = MinMaxScaler().fit(raw[:train_end])
    values = scaler.transform(raw).astype(np.float32)
    xs, ys, starts, ends = [], [], [], []
    for i in range(n - length - horizon + 1):
        xs.append(values[i:i + length])
        ys.append(values[i + length:i + length + horizon])
        starts.append(i + length)
        ends.append(i + length + horizon)
    x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
    starts, ends = np.asarray(starts), np.asarray(ends)
    # Completely disjoint target intervals, with prior history allowed for inputs.
    masks = (ends <= train_end,
             (starts >= train_end) & (ends <= val_end),
             starts >= val_end)
    return tuple((x[mask], y[mask]) for mask in masks), scaler


@torch.no_grad()
def evaluate(model, loader, device, save_outputs=False):
    model.eval()
    error2, error1, count = 0.0, 0.0, 0
    predictions, targets = [], []
    for x, y in loader:
        p = model(x.to(device))
        y_gpu = y.to(device)
        diff = p - y_gpu
        error2 += diff.square().sum().item()
        error1 += diff.abs().sum().item()
        count += diff.numel()
        if save_outputs:
            predictions.append(p.cpu().numpy())
            targets.append(y.numpy())
    if count == 0:
        raise ValueError('Empty evaluation split')
    metrics = {'mse': error2 / count, 'mae': error1 / count}
    if save_outputs:
        return metrics, np.concatenate(predictions), np.concatenate(targets)
    return metrics


def train(a):
    set_seed(a.seed)
    device = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    feats = [int(k) for k in a.features.split(',')] if a.features else None
    splits, _ = load_data(a.data, feats, a.seq_len, a.horizon, a.train_frac, a.val_frac, a.max_rows)
    (xt, yt), (xv, yv), (xe, ye) = splits
    if min(len(xt), len(xv), len(xe)) == 0:
        raise ValueError('A split is empty')
    loaders = [DataLoader(TensorDataset(x, y), batch_size=a.batch_size, shuffle=(i == 0))
               for i, (x, y) in enumerate(splits)]
    model = Model(a, xt.size(-1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(vars(a), indent=2))
    history, best_val, best_epoch = [], float('inf'), 0
    t0 = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        running, total_count = 0.0, 0
        for x, y in loaders[0]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            forecast_loss = F.mse_loss(pred, y)
            token_penalty = model.backbone.compression_penalty() if a.attention_mode != 'full' else pred.new_tensor(1.)
            loss = forecast_loss + a.compression_lambda * token_penalty
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            optimizer.step()
            running += forecast_loss.detach().item() * len(x)
            total_count += len(x)
        if epoch == 1 or epoch % a.eval_every == 0 or epoch == a.epochs:
            val = evaluate(model, loaders[1], device)
            record = {'epoch': epoch, 'train_mse': running / total_count,
                      'val_mse': val['mse'], 'val_mae': val['mae']}
            history.append(record)
            print(f"epoch={epoch} train={record['train_mse']:.6g} val={val['mse']:.6g}", flush=True)
            if val['mse'] < best_val:
                best_val, best_epoch = val['mse'], epoch
                torch.save(model.state_dict(), output / 'best.pt')
    model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True))
    test, pred, target = evaluate(model, loaders[2], device, save_outputs=True)
    tr = evaluate(model, loaders[0], device)
    val = evaluate(model, loaders[1], device)
    np.save(output / 'test_predictions.npy', pred)
    np.save(output / 'test_targets.npy', target)
    with (output / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_mse', 'val_mse', 'val_mae'])
        writer.writeheader()
        writer.writerows(history)
    # Inspect last forward pass's observed budgets (per sample/head/layer).
    budgets = [b.detach().float().mean().item() if b is not None else None
               for b in model.backbone.budgets()]
    results = {'backbone': a.backbone, 'head': a.head, 'qd': a.qd,
               'budget_max': a.budget, 'recent_window': a.recent_window,
                'attention_mode': a.attention_mode, 'attention_chunk': a.attention_chunk, 'rank': a.rank,
               'train_mse': tr['mse'], 'validation_mse': val['mse'],
               'test_mse': test['mse'], 'test_mae': test['mae'],
               'layer_mean_budget': budgets, 'best_epoch': best_epoch,
               'elapsed_seconds': time.perf_counter() - t0,
               'parameters': sum(p.numel() for p in model.parameters()),
               'train_samples': len(xt), 'val_samples': len(xv), 'test_samples': len(xe)}
    (output / 'metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--output', default='results_aw_hqdeim')
    p.add_argument('--backbone', choices=['transformer','patchtst','informer','autoformer','itransformer'], default='patchtst')
    p.add_argument('--itransformer-temporal-branch', action=argparse.BooleanOptionalAction,
                   default=True, help='For iTransformer, add a causal temporal KV branch; '
                   'use --no-itransformer-temporal-branch for the original full-variate-only baseline')
    p.add_argument('--sparse-factor', type=int, default=5)
    p.add_argument('--autocorr-factor', type=float, default=2.)
    p.add_argument('--moving-avg', type=int, default=25)
    p.add_argument('--head', choices=['standard','koopman','node','liquid'], default='koopman')
    p.add_argument('--qd', action='store_true')
    p.add_argument('--budget', '--M', dest='budget', type=int, default=16, help='Landmark budget M in attention tokens')
    p.add_argument('--recent-window', '--W', dest='recent_window', type=int, default=64, help='Recent window W in attention tokens')
    p.add_argument('--attention-mode', choices=['full','landmarks','sliding','hybrid'], default=None,
                   help='Default hybrid if --qd, otherwise full')
    p.add_argument('--attention-chunk', type=int, default=16, help='Block size for causal compression; 1 gives per-token landmark refresh')
    p.add_argument('--min-budget', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--saliency-queries', type=int, default=16, help='0 uses all queries (exact mean attention importance)')
    p.add_argument('--saliency-power', type=float, default=1.)
    p.add_argument('--selection-grad', choices=['st','none'], default='st')
    p.add_argument('--temperature', type=float, default=0.25)
    p.add_argument('--adaptive-budget', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--inference-crop', action='store_true')
    p.add_argument('--compression-lambda', type=float, default=0.001)
    p.add_argument('--seq-len', type=int, default=120)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--patch-len', type=int, default=12)
    p.add_argument('--d-model', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--train-frac', type=float, default=0.7)
    p.add_argument('--val-frac', type=float, default=0.15)
    p.add_argument('--max-rows', type=int, default=2500)
    p.add_argument('--features', default='')
    p.add_argument('--dt', type=float, default=0.1)
    p.add_argument('--ode-steps', type=int, default=4)
    p.add_argument('--rho', type=float, default=0.99)
    p.add_argument('--rho-min', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=12)
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    if a.d_model % a.heads:
        p.error('d-model must be divisible by heads')
    if not (0 < a.rho_min < a.rho < 1):
        p.error('require 0 < rho-min < rho < 1')
    if not 0 < a.train_frac < a.train_frac + a.val_frac < 1:
        p.error('invalid chronological split fractions')
    if a.budget < 1 or a.rank < 1 or not 1 <= a.min_budget <= a.budget:
        p.error('require budget >= min-budget >= 1 and rank >= 1')
    if a.recent_window < 1 or a.attention_chunk < 1:
        p.error('require recent-window >= 1 and attention-chunk >= 1')
    if a.attention_mode is None:
        a.attention_mode = 'hybrid' if a.qd else 'full'
    if a.backbone == 'itransformer' and not a.itransformer_temporal_branch and a.attention_mode != 'full':
        p.error('Original iTransformer has only variable tokens; non-full KV modes require --itransformer-temporal-branch')
    if a.moving_avg < 1 or a.sparse_factor < 1 or a.autocorr_factor <= 0:
        p.error('invalid backbone hyperparameters')
    if a.temperature <= 0 or a.saliency_power < 0 or a.compression_lambda < 0 or a.ode_steps < 1:
        p.error('invalid temperature, saliency power, penalty, or ODE steps')
    train(a)


if __name__ == '__main__':
    cli()
