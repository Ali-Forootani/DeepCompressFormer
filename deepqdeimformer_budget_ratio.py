#!/usr/bin/env python3
"""Encoder KV token-selection forecasting benchmark.

Methods: full, aw_hqdeim, random_kv, attention_topk, qdeim,
encoder_snapkv, encoder_h2o. The latter two are encoder adaptations,
NOT reproductions of their original autoregressive caching algorithms.

Use --method to choose a selector. Legacy --qd selects aw_hqdeim.
Optional --budget-ratio sets each attention layer's max KV budget to
max(1, ceil(ratio * number_of_tokens_entering_that_layer)); otherwise the
legacy absolute --budget is used. Ratio mode overrides --budget.
By default non-AW baselines use a FIXED token budget, so comparisons
should specify --no-adaptive-budget for AW as well.


Five lightweight attention backbones x four latent evolution heads.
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
    """Shared projection/attention implementation for all selection baselines.

    Index selection is hard and non-differentiable. When selection_grad='st',
    a soft KV surrogate is used in the backward pass (not the exact gradient
    of the discrete selector). Random selection intentionally uses ordinary
    gather gradients and no saliency-based selection surrogate.
    """
    METHODS = ('full', 'aw_hqdeim', 'random_kv', 'attention_topk',
               'qdeim', 'encoder_snapkv', 'encoder_h2o')

    def __init__(self, dim, heads, budget, min_budget, rank, qd=True,
                 dropout=0.0, saliency_queries=16, saliency_power=1.0,
                 selection_grad='st', temperature=0.25, adaptive=True,
                 inference_crop=False, method=None, snap_window=5,
                 h2o_recent_fraction=0.25, budget_ratio=None):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.d = heads, dim // heads
        self.method = method or ('aw_hqdeim' if qd else 'full')
        if self.method not in self.METHODS:
            raise ValueError(self.method)
        self.qd = self.method != 'full'
        self.budget, self.min_budget = budget, min_budget
        self.budget_ratio = budget_ratio
        self.rank, self.saliency_queries = rank, saliency_queries
        self.saliency_power = saliency_power
        self.selection_grad, self.temperature = selection_grad, temperature
        self.adaptive, self.inference_crop = adaptive, inference_crop
        self.snap_window = snap_window
        self.h2o_recent_fraction = h2o_recent_fraction
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.budget_logit = nn.Parameter(torch.full((heads,), 2.0))
        self.last_indices = None
        self.last_budget = None
        self.last_expected_ratio = None
        self.last_token_count = None
        self.last_max_budget = None

    def _max_budget(self, n):
        """Select the budget from actual layer input tokens, not raw series length."""
        if self.budget_ratio is not None:
            return min(n, max(1, math.ceil(self.budget_ratio * n)))
        return min(n, self.budget)

    def _importance(self, q, k):
        """Per-head importance [B,H,N] from evenly sampled encoder queries."""
        n = q.size(-2)
        nq = min(n, self.saliency_queries) if self.saliency_queries > 0 else n
        iq = torch.linspace(0, n - 1, nq, device=q.device).round().long()
        probe = q.index_select(2, iq)
        importance = (probe @ k.transpose(-1, -2) / math.sqrt(self.d)).softmax(-1).mean(-2)
        return importance / importance.mean(dim=-1, keepdim=True).clamp_min(1e-8)

    def _select(self, q, k, v, m):
        """Return [B,H,M] index tensor and optional continuous saliency."""
        b, h, n, _ = k.shape
        method = self.method
        if m == n:
            ix = torch.arange(n, device=k.device).view(1, 1, n).expand(b, h, n)
            return ix, None, None
        if method == 'random_kv':
            # Distinct positions in each sample and attention head.
            # Random order is independent of feature magnitudes.
            ix = torch.rand((b, h, n), device=k.device).argsort(-1)[..., :m]
            return ix, None, None
        if method == 'qdeim':
            joint = torch.cat((k, v), dim=-1)
            return batched_qdeim_indices(joint.detach(), m, self.rank), None, joint

        saliency = self._importance(q, k)
        if method == 'attention_topk':
            return saliency.detach().topk(m, dim=-1).indices, saliency, None
        if method == 'encoder_snapkv':
            # Bidirectional encoder adaptation: pooled sampled-query attention,
            # followed by top-M per head. NOT original SnapKV clustering/decoding.
            w = min(self.snap_window, n)
            left, right = (w - 1) // 2, w // 2
            padded = F.pad(saliency.reshape(b * h, 1, n), (left, right), mode='replicate')
            smooth = F.avg_pool1d(padded, kernel_size=w, stride=1).reshape(b, h, n)
            return smooth.detach().topk(m, dim=-1).indices, saliency, None
        if method == 'encoder_h2o':
            # Encoder-side heavy hitters + last temporal positions, with
            # recent positions excluded from heavy ranking (no duplicates).
            n_recent = min(m, max(0, round(m * self.h2o_recent_fraction)))
            n_heavy = m - n_recent
            if n_recent == 0:
                return saliency.detach().topk(m, -1).indices, saliency, None
            recent = torch.arange(n - n_recent, n, device=k.device).view(1, 1, n_recent).expand(b, h, -1)
            if n_heavy == 0:
                return recent, saliency, None
            heavy = saliency.detach().clone()
            heavy[..., n - n_recent:] = -float('inf')
            heavy_ix = heavy.topk(n_heavy, dim=-1).indices
            return torch.cat((heavy_ix, recent), -1), saliency, None
        if method == 'aw_hqdeim':
            joint = torch.cat((k, v), dim=-1)
            weighted = joint * saliency.detach().clamp_min(1e-7).pow(
                self.saliency_power / 2).unsqueeze(-1)
            return batched_qdeim_indices(weighted.detach(), m, self.rank), saliency, weighted
        raise ValueError(method)

    def forward(self, x):
        b, n, dim = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.d).permute(2, 0, 3, 1, 4).unbind(0)
        self.last_expected_ratio = x.new_tensor(1.)
        self.last_token_count = n
        self.last_max_budget = n if not self.qd else self._max_budget(n)
        self.last_indices = None
        self.last_budget = torch.full((b, self.heads), n, device=x.device)
        if self.qd:
            m = self.last_max_budget
            minimum = min(self.min_budget, m)
            ix, saliency, joint = self._select(q, k, v, m)
            self.last_indices = ix.detach()
            ks, vs = gather_tokens(k, ix), gather_tokens(v, ix)
            if (self.training and self.selection_grad == 'st' and m < n
                    and self.method != 'random_kv'):
                # Forward equals exactly selected tokens; backward uses a
                # differentiable soft candidate distribution. For unweighted
                # Q-DEIM no saliency weighting is introduced here.
                if joint is None:
                    joint = torch.cat((k, v), -1)
                with torch.no_grad():
                    anchors = F.normalize(gather_tokens(joint.detach(), ix), dim=-1)
                candidates = F.normalize(torch.cat((k, v), -1), dim=-1)
                logits = anchors @ candidates.transpose(-1, -2)
                logits = logits / self.temperature
                if saliency is not None:
                    logits = logits + saliency.clamp_min(1e-8).log().unsqueeze(-2)
                soft = logits.softmax(-1)
                soft_k, soft_v = soft @ k, soft @ v
                ks = ks + soft_k - soft_k.detach()
                vs = vs + soft_v - soft_v.detach()
            if self.adaptive and m > minimum:
                # Optional common adaptive gating for all methods; baseline
                # studies should normally disable it for exact equal budgets.
                frac = torch.sigmoid(self.budget_logit).view(1, self.heads, 1)
                expected = minimum + (m - minimum) * frac
                positions = torch.arange(m, device=x.device, dtype=x.dtype).view(1, 1, m)
                probs = torch.sigmoid((expected - (positions + 0.5)) / self.temperature)
                hard = (probs > 0.5).to(probs.dtype)
                gates = torch.where(positions < minimum, torch.ones_like(hard), hard)
                probs = torch.where(positions < minimum, torch.ones_like(probs), probs)
                self.last_expected_ratio = probs.sum(-1).mean() / n
                self.last_budget = gates.sum(-1).detach().expand(b, -1)
                if not self.training and self.inference_crop:
                    crop = int(gates.sum(-1).max().item())
                    ks, vs, gates = ks[:, :, :crop], vs[:, :, :crop], gates[:, :, :crop]
            else:
                gates = ks.new_ones((1, self.heads, m))
                self.last_expected_ratio = x.new_tensor(float(m) / n)
                self.last_budget = torch.full((b, self.heads), m, device=x.device)
            scores = (q @ ks.transpose(-1, -2)) / math.sqrt(self.d)
            masked = scores.masked_fill(gates.unsqueeze(-2) < 0.5, -1e4)
            hard_attention = masked.softmax(-1)
            if self.training and self.adaptive and m > minimum:
                soft_attention = (scores + probs.clamp_min(1e-8).log().unsqueeze(-2)).softmax(-1)
                attention = hard_attention + soft_attention - soft_attention.detach()
            else:
                attention = hard_attention
            y = self.drop(attention) @ vs
        else:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d)
            y = self.drop(scores.softmax(-1)) @ v
        return self.proj(y.transpose(1, 2).reshape(b, n, dim))


class Block(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.norm1 = nn.LayerNorm(a.d_model)
        self.attn = AWHQDEIMAttention(a.d_model, a.heads, a.budget, a.min_budget,
            a.rank, a.qd, a.dropout, a.saliency_queries, a.saliency_power,
            a.selection_grad, a.temperature, a.adaptive_budget, a.inference_crop,
            a.method, a.snap_window, a.h2o_recent_fraction, a.budget_ratio)
        self.norm2 = nn.LayerNorm(a.d_model)
        self.ff = nn.Sequential(nn.Linear(a.d_model, 4 * a.d_model), nn.GELU(),
                                nn.Dropout(a.dropout), nn.Linear(4 * a.d_model, a.d_model))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class AttentionBackbone(nn.Module):
    """Original lightweight backbone family, not canonical Informer/Autoformer/etc."""
    def __init__(self, a, features):
        super().__init__()
        self.name, self.patch = a.backbone, a.patch_len
        if a.backbone == 'itransformer':
            self.embed = nn.Linear(a.seq_len, a.d_model)
            tokens = features
        elif a.backbone == 'patchtst':
            self.embed = nn.Linear(a.patch_len * features, a.d_model)
            tokens = math.ceil(a.seq_len / a.patch_len)
        else:
            self.embed = nn.Linear(features, a.d_model)
            tokens = a.seq_len
        self.pos = nn.Parameter(torch.randn(1, tokens, a.d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(a) for _ in range(a.layers)])
        self.norm = nn.LayerNorm(a.d_model)
        self.pool = nn.Linear(a.d_model, a.d_model)

    def forward(self, x):
        b, n, f = x.shape
        if self.name == 'itransformer':
            x = self.embed(x.transpose(1, 2))
        elif self.name == 'patchtst':
            pad = (-n) % self.patch
            if pad:
                x = F.pad(x, (0, 0, 0, pad))
            x = self.embed(x.reshape(b, -1, self.patch * f))
        else:
            if self.name == 'autoformer':
                trend = F.avg_pool1d(F.pad(x.transpose(1, 2), (2, 2), mode='replicate'), 5, 1).transpose(1, 2)
                x = x - trend
            x = self.embed(x)
        x = x + self.pos
        for i, block in enumerate(self.blocks):
            x = block(x)
            if self.name == 'informer' and i < len(self.blocks) - 1 and x.size(1) > 2:
                x = F.avg_pool1d(x.transpose(1, 2), 2, 2, ceil_mode=True).transpose(1, 2)
        return self.pool(self.norm(x).mean(1))

    def compression_penalty(self):
        return torch.stack([block.attn.last_expected_ratio for block in self.blocks]).mean()

    def budgets(self):
        return [block.attn.last_budget for block in self.blocks]

    def budget_details(self):
        return [{'input_tokens': block.attn.last_token_count,
                 'max_kv_budget': block.attn.last_max_budget,
                 'mean_selected_kv': (block.attn.last_budget.float().mean().item()
                                      if block.attn.last_budget is not None else None)}
                for block in self.blocks]


class DynamicsHead(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.kind, self.horizon, self.d = a.head, a.horizon, a.d_model
        self.dt, self.steps, self.rho = a.dt, a.ode_steps, a.rho
        if self.kind == 'standard':
            self.direct = nn.Linear(self.d, self.horizon * self.d)
        elif self.kind == 'koopman':
            # Structured stable square operator K = Q diag(lambda) Q^T.
            # Eigenvalues lie in [rho_min,rho], giving bounded contraction.
            self.raw_basis = nn.Parameter(torch.randn(self.d, self.d) * 0.05)
            self.raw_eigs = nn.Parameter(torch.zeros(self.d))
            self.rho_min = a.rho_min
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
            k = self.koopman_operator()
            states = []
            for _ in range(self.horizon):
                z = F.linear(z, k)
                states.append(z)
            return torch.stack(states, 1)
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
            token_penalty = model.backbone.compression_penalty() if a.method != 'full' else pred.new_tensor(1.)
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
    budget_details = model.backbone.budget_details()
    results = {'backbone': a.backbone, 'head': a.head, 'qd': a.method != 'full', 'method': a.method,
               'budget_max': a.budget if a.budget_ratio is None else None,
               'budget_ratio': a.budget_ratio, 'rank': a.rank,
               'train_mse': tr['mse'], 'validation_mse': val['mse'],
               'test_mse': test['mse'], 'test_mae': test['mae'],
               'layer_mean_budget': budgets, 'layer_budget_details': budget_details,
               'best_epoch': best_epoch,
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
    p.add_argument('--head', choices=['standard','koopman','node','liquid'], default='koopman')
    p.add_argument('--qd', action='store_true', help='Legacy alias for --method aw_hqdeim')
    p.add_argument('--method', choices=AWHQDEIMAttention.METHODS, default=None)
    p.add_argument('--snap-window', type=int, default=5, help='Odd/even local smoothing window for encoder SnapKV')
    p.add_argument('--h2o-recent-fraction', type=float, default=0.25, help='Fraction of budget reserved for final temporal positions')
    p.add_argument('--budget', type=int, default=16, help='Absolute max KV tokens per layer when --budget-ratio is absent')
    p.add_argument('--budget-ratio', type=float, default=None,
                   help='Optional per-layer fraction of available KV tokens to retain (0 < r <= 1); overrides --budget')
    p.add_argument('--min-budget', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--saliency-queries', type=int, default=16, help='0 uses all queries (exact mean attention importance)')
    p.add_argument('--saliency-power', type=float, default=1.)
    p.add_argument('--selection-grad', choices=['st','none'], default='st')
    p.add_argument('--temperature', type=float, default=0.25)
    p.add_argument('--adaptive-budget', action=argparse.BooleanOptionalAction, default=None)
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
    if a.method is None:
        a.method = 'aw_hqdeim' if a.qd else 'full'
    elif a.qd and a.method != 'aw_hqdeim':
        p.error('--qd cannot be combined with --method other than aw_hqdeim')
    a.qd = a.method != 'full'
    if a.adaptive_budget is None:
        a.adaptive_budget = a.method == 'aw_hqdeim'
    if a.method == 'encoder_h2o' and a.backbone == 'itransformer':
        p.error('encoder_h2o recency requires temporal tokens; itransformer tokens are variables')
    if a.snap_window < 1 or not 0 <= a.h2o_recent_fraction <= 1:
        p.error('require snap-window >= 1 and h2o-recent-fraction in [0,1]')
    if a.d_model % a.heads:
        p.error('d-model must be divisible by heads')
    if not (0 < a.rho_min < a.rho < 1):
        p.error('require 0 < rho-min < rho < 1')
    if not 0 < a.train_frac < a.train_frac + a.val_frac < 1:
        p.error('invalid chronological split fractions')
    if a.budget_ratio is not None and (not math.isfinite(a.budget_ratio) or not 0 < a.budget_ratio <= 1):
        p.error('budget-ratio must satisfy 0 < budget-ratio <= 1')
    if a.budget < 1 or a.rank < 1 or not 1 <= a.min_budget <= a.budget:
        p.error('require budget >= min-budget >= 1 and rank >= 1')
    if a.temperature <= 0 or a.saliency_power < 0 or a.compression_lambda < 0 or a.ode_steps < 1:
        p.error('invalid temperature, saliency power, penalty, or ODE steps')
    train(a)


if __name__ == '__main__':
    cli()