#!/usr/bin/env python3
"""Attention-weighted headwise joint-KV Q-DEIM forecasting.

Five richer Transformer-family backbones x four latent evolution heads.
The selector uses genuine (sampled-query) attention saliency, batched torch SVD,
and GPU-native greedy Q-DEIM pivoting. Pivots are hard in forward; optional
straight-through soft-token surrogate provides selector-aware gradients.
Adaptive per-head budgets are trained with straight-through hard-concrete-like
sigmoid gates and a differentiable expected-token penalty.

Limits: sampled-query saliency approximates full attention; pivot gradients are
surrogates; padding to the maximum budget limits actual FLOP savings of adaptive
budgets during training. At inference a shared (layer-wide) budget may crop
KV tensors when --inference-crop is set.
"""
import argparse
import csv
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
    def __init__(self, dim, heads, budget, min_budget, rank, qd=True,
                 dropout=0.0, saliency_queries=16, saliency_power=1.0,
                 selection_grad='st', temperature=0.25, adaptive=True,
                 inference_crop=False, sparse_queries=0, sparse_factor=5):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.d = heads, dim // heads
        self.qd, self.budget, self.min_budget = qd, budget, min_budget
        self.rank, self.saliency_queries = rank, saliency_queries
        self.saliency_power = saliency_power
        self.selection_grad, self.temperature = selection_grad, temperature
        self.adaptive, self.inference_crop = adaptive, inference_crop
        self.sparse_queries, self.sparse_factor = sparse_queries, sparse_factor
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        # Per-head trainable budget; initial near max budget.
        self.budget_logit = nn.Parameter(torch.full((heads,), 2.0))
        self.last_indices = None
        self.last_budget = None
        self.last_expected_ratio = None

    def forward(self, x):
        b, n, dim = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.d).permute(2, 0, 3, 1, 4).unbind(0)
        self.last_expected_ratio = x.new_tensor(1.)
        self.last_indices = None
        self.last_budget = None
        # Informer-style ProbSparse: sampled keys rank queries via max-minus-mean
        # score sparsity. Only the top O(log N) queries perform attention.
        sparse_ix = None
        if self.sparse_queries:
            sample_k = min(n, max(1, self.sparse_factor * math.ceil(math.log(n + 1))))
            n_top = min(n, max(1, self.sparse_factor * math.ceil(math.log(n + 1))))
            # Random key sampling during training, deterministic grid in eval.
            key_ix = (torch.randperm(n, device=x.device)[:sample_k]
                      if self.training else torch.linspace(0, n-1, sample_k, device=x.device).long())
            scores_probe = q @ k.index_select(2, key_ix).transpose(-1, -2) / math.sqrt(self.d)
            sparsity = scores_probe.max(-1).values - scores_probe.mean(-1)
            sparse_ix = sparsity.topk(n_top, dim=-1).indices
            active_q = torch.gather(q, 2, sparse_ix.unsqueeze(-1).expand(-1, -1, -1, self.d))
        else:
            active_q = q
        if self.qd:
            m = min(self.budget, n)
            minimum = min(self.min_budget, m)
            # Actual attention-derived token importance; sample evenly spread
            # queries to avoid constructing a full N x N matrix.
            nq = min(n, self.saliency_queries) if self.saliency_queries > 0 else n
            iq = torch.linspace(0, n - 1, nq, device=x.device).round().long()
            probe = q.index_select(2, iq)
            saliency = (probe @ k.transpose(-1, -2) / math.sqrt(self.d)).softmax(-1).mean(-2)
            saliency = saliency / saliency.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            weighted = torch.cat((k, v), -1) * saliency.detach().clamp_min(1e-7).pow(self.saliency_power / 2).unsqueeze(-1)
            ix = batched_qdeim_indices(weighted.detach(), m, self.rank)
            self.last_indices = ix.detach()
            ks, vs = gather_tokens(k, ix), gather_tokens(v, ix)
            if self.training and self.selection_grad == 'st':
                # Straight-through soft surrogate: hard pivot values in forward;
                # soft attention over all candidate KV rows in backward. This
                # propagates gradients into Q/K/V via attention saliency.
                with torch.no_grad():
                    anchors = F.normalize(gather_tokens(weighted.detach(), ix), dim=-1)
                candidates = F.normalize(torch.cat((k, v), -1), dim=-1)
                logits = anchors @ candidates.transpose(-1, -2)
                logits = logits / self.temperature + saliency.clamp_min(1e-8).log().unsqueeze(-2)
                soft = logits.softmax(-1)
                soft_k = soft @ k
                soft_v = soft @ v
                ks = ks + soft_k - soft_k.detach()
                vs = vs + soft_v - soft_v.detach()
            if self.adaptive and m > minimum:
                # Prefix gate respects Q-DEIM pivot ranking; each head has a
                # differentiable expected budget, rounded with STE in training.
                frac = torch.sigmoid(self.budget_logit).view(1, self.heads, 1)
                expected = minimum + (m - minimum) * frac
                positions = torch.arange(m, device=x.device, dtype=x.dtype).view(1, 1, m)
                probs = torch.sigmoid((expected - (positions + 0.5)) / self.temperature)
                hard = (probs > 0.5).to(probs.dtype)
                gates = hard
                # Always ensure the minimum number of pivots is retained.
                gates = torch.where(positions < minimum, torch.ones_like(gates), gates)
                probs = torch.where(positions < minimum, torch.ones_like(probs), probs)
                self.last_expected_ratio = probs.sum(-1).mean() / n
                self.last_budget = hard.sum(-1).detach().expand(b, -1)
                if not self.training and self.inference_crop:
                    # Common layer-wide cap allows physical tensor cropping.
                    # Individual head budgets remain enforced through mask.
                    crop = int(hard.sum(-1).max().item())
                    ks, vs, gates = ks[:, :, :crop], vs[:, :, :crop], gates[:, :, :crop]
            else:
                gates = ks.new_ones((1, self.heads, m))
                self.last_expected_ratio = x.new_tensor(float(m) / n)
                self.last_budget = torch.full((b, self.heads), m, device=x.device)
            scores = (active_q @ ks.transpose(-1, -2)) / math.sqrt(self.d)
            # Exact hard budget masking in the forward pass, and a smooth
            # softmax surrogate in the backward pass so *inactive* slots can
            # also receive gradients and be reactivated.
            masked = scores.masked_fill(gates.unsqueeze(-2) < 0.5, -1e4)
            hard_attention = masked.softmax(-1)
            if self.training and self.adaptive and m > minimum:
                soft_attention = (scores + probs.clamp_min(1e-8).log().unsqueeze(-2)).softmax(-1)
                attention = hard_attention + soft_attention - soft_attention.detach()
            else:
                attention = hard_attention
            attention = self.drop(attention)
            y = attention @ vs
        else:
            scores = (active_q @ k.transpose(-1, -2)) / math.sqrt(self.d)
            y = self.drop(scores.softmax(-1)) @ v
        if sparse_ix is not None:
            # Unselected queries use the mean-value context (noncausal encoder).
            context = v.mean(dim=2, keepdim=True).expand(b, self.heads, n, self.d).clone()
            context.scatter_(2, sparse_ix.unsqueeze(-1).expand(-1, -1, -1, self.d), y)
            y = context
        return self.proj(y.transpose(1, 2).reshape(b, n, dim))


class Block(nn.Module):
    def __init__(self, a, sparse=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(a.d_model)
        self.attn = AWHQDEIMAttention(
            a.d_model, a.heads, a.budget, a.min_budget, a.rank,
            a.qd, a.dropout, a.saliency_queries, a.saliency_power,
            a.selection_grad, a.temperature, a.adaptive_budget,
            a.inference_crop, sparse_queries=int(sparse), sparse_factor=a.sparse_factor)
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
        left = (self.kernel - 1) // 2
        right = self.kernel - 1 - left
        xpad = F.pad(x.transpose(1, 2), (left, right), mode='replicate')
        trend = F.avg_pool1d(xpad, self.kernel, stride=1).transpose(1, 2)
        return x - trend, trend


class AutoCorrelation(nn.Module):
    """FFT autocorrelation and top-k lag aggregation, as in Autoformer.

    We use circular lag aggregation of V (encoder context), with FFT correlations
    of Q and K. This is a compact, differentiable Auto-Correlation mechanism.
    """
    def __init__(self, a):
        super().__init__()
        self.heads = a.heads
        self.dk = a.d_model // a.heads
        self.factor = a.autocorr_factor
        self.qkv = nn.Linear(a.d_model, 3 * a.d_model)
        self.proj = nn.Linear(a.d_model, a.d_model)
        self.drop = nn.Dropout(a.dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4).unbind(0)
        qfft = torch.fft.rfft(q.float(), dim=2)
        kfft = torch.fft.rfft(k.float(), dim=2)
        corr = torch.fft.irfft(qfft * torch.conj(kfft), n=n, dim=2).mean(-1)
        top = min(n, max(1, int(self.factor * math.log(n + 1))))
        weights, delays = corr.topk(top, dim=-1)
        weights = self.drop(weights.softmax(-1)).to(v.dtype)
        # Gather positions (time + delay) mod N. No batch Python loops.
        time = torch.arange(n, device=x.device).view(1, 1, 1, n)
        positions = (time + delays.unsqueeze(-1)) % n
        expanded = v.unsqueeze(2).expand(b, self.heads, top, n, self.dk)
        shifted = expanded.gather(3, positions.unsqueeze(-1).expand(-1, -1, -1, -1, self.dk))
        out = (shifted * weights.unsqueeze(-1).unsqueeze(-1)).sum(2)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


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
            a.inference_crop)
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
    """
    def __init__(self, a, features):
        super().__init__()
        self.name, self.patch = a.backbone, a.patch_len
        self.features = features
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
                    nn.Sequential(nn.Conv1d(a.d_model, a.d_model, kernel_size=3, padding=1,
                                            padding_mode='circular'),
                                  nn.ELU(), nn.MaxPool1d(kernel_size=3, stride=2, padding=1))
                    for _ in range(a.layers-1)])
        self.norm = nn.LayerNorm(a.d_model)
        self.pool = nn.Linear(a.d_model, a.d_model)

    def forward(self, x):
        b, n, f = x.shape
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
        return self.pool(pooled)

    def compression_penalty(self):
        return torch.stack([block.attn.last_expected_ratio for block in self.blocks]).mean()

    def budgets(self):
        return [block.attn.last_budget for block in self.blocks]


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
            token_penalty = model.backbone.compression_penalty() if a.qd else pred.new_tensor(1.)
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
               'budget_max': a.budget, 'rank': a.rank,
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
    p.add_argument('--sparse-factor', type=int, default=5)
    p.add_argument('--autocorr-factor', type=float, default=2.)
    p.add_argument('--moving-avg', type=int, default=25)
    p.add_argument('--head', choices=['standard','koopman','node','liquid'], default='koopman')
    p.add_argument('--qd', action='store_true')
    p.add_argument('--budget', type=int, default=16)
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
    if a.moving_avg < 1 or a.sparse_factor < 1 or a.autocorr_factor <= 0:
        p.error('invalid backbone hyperparameters')
    if a.temperature <= 0 or a.saliency_power < 0 or a.compression_lambda < 0 or a.ode_steps < 1:
        p.error('invalid temperature, saliency power, penalty, or ODE steps')
    train(a)


if __name__ == '__main__':
    cli()
