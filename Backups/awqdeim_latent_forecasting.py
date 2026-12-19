#!/usr/bin/env python3
"""AW-QDEIM latent landmark forecasting, five backbones x four dynamics heads.

AW-QDEIM is applied ONCE after temporal representation learning (not to each
Transformer KV cache). Selection choices: baseline, uniform, random, topk,
qdeim, awqdeim. Hard Q-DEIM indices are nondifferentiable; a straight-through
soft-selection approximation is optionally provided. All encoder attentions
remain uncompressed. Outputs are direct multi-horizon forecasts.

For PatchTST, temporal features are obtained by averaging channel-independent
patch embeddings AFTER the shared temporal encoder; the baseline additionally
pools channels. For iTransformer, selection runs on a separate chronological
encoder and NEVER on variable-attention tokens. This branch is instantiated
for *all* methods so paired comparisons preserve the same trainable structure.

The data split is chronological with no overlapping target timestamps.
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


class FullAttention(nn.Module):
    """Standard full dot-product attention, causal for temporal encoders."""
    def __init__(self, dim, heads, dropout=0., causal=True):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.dk, self.causal = heads, dim // heads, causal
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v,
                   dropout_p=self.dropout if self.training else 0., is_causal=self.causal)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class TransformerBlock(nn.Module):
    def __init__(self, a, causal=True):
        super().__init__()
        d = a.d_model
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = FullAttention(d, a.heads, a.dropout, causal)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(a.dropout), nn.Linear(4*d, d))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, x):
        xp = F.pad(x.transpose(1, 2), (self.kernel-1, 0), mode='replicate')
        trend = F.avg_pool1d(xp, self.kernel, stride=1).transpose(1, 2)
        return x - trend, trend


class CausalAutoCorrelation(nn.Module):
    """Causal top-lag approximation, NOT the exact original FFT Autoformer."""
    def __init__(self, a):
        super().__init__()
        self.heads, self.dk, self.factor = a.heads, a.d_model//a.heads, a.autocorr_factor
        self.qkv = nn.Linear(a.d_model, 3*a.d_model)
        self.out = nn.Linear(a.d_model, a.d_model)
        self.drop = nn.Dropout(a.dropout)

    def forward(self, x):
        b, n, d = x.shape
        q,k,v = self.qkv(x).reshape(b,n,3,self.heads,self.dk).permute(2,0,3,1,4).unbind(0)
        s = q @ k.transpose(-1,-2) / math.sqrt(self.dk)
        p = torch.arange(n,device=x.device)
        s = s.masked_fill(p[None,:] > p[:,None],torch.finfo(s.dtype).min)
        count = min(n,max(1,int(self.factor*math.log(n+1))))
        weights, ids = s.topk(count,dim=-1)
        vals = torch.gather(v.unsqueeze(2).expand(-1,-1,n,-1,-1), 3,
                            ids.unsqueeze(-1).expand(-1,-1,-1,-1,self.dk))
        out = (self.drop(weights.softmax(-1)).unsqueeze(-1)*vals).sum(-2)
        return self.out(out.transpose(1,2).reshape(b,n,d))


class AutoformerBlock(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.d1, self.d2 = SeriesDecomposition(a.moving_avg), SeriesDecomposition(a.moving_avg)
        self.norm = nn.LayerNorm(a.d_model)
        self.ac = CausalAutoCorrelation(a)
        self.ff = nn.Sequential(nn.Linear(a.d_model,4*a.d_model),nn.GELU(),
                                nn.Dropout(a.dropout),nn.Linear(4*a.d_model,a.d_model))

    def forward(self, x):
        season, trend1 = self.d1(x + self.ac(self.norm(x)))
        resid, trend2 = self.d2(season + self.ff(self.norm(season)))
        return resid, trend1+trend2


class AttentionBackbone(nn.Module):
    """Returns (pooled baseline, chronological embeddings [B,N,d])."""
    def __init__(self, a, features):
        super().__init__()
        self.name, self.features, self.patch = a.backbone, features, a.patch_len
        d = a.d_model
        if self.name == 'itransformer':
            self.embed = nn.Linear(a.seq_len,d)
            self.pos = nn.Parameter(torch.randn(1,features,d)*.02)
            self.blocks = nn.ModuleList([TransformerBlock(a,causal=False) for _ in range(a.layers)])
            # Same temporal branch in baseline and all selection variants.
            self.temporal_embed = nn.Linear(features,d)
            self.temporal_pos = nn.Parameter(torch.randn(1,a.seq_len,d)*.02)
            self.temporal_blocks = nn.ModuleList([TransformerBlock(a) for _ in range(a.layers)])
            self.temporal_norm = nn.LayerNorm(d)
            self.fusion = nn.Parameter(torch.tensor(-1.))
        elif self.name == 'patchtst':
            self.embed = nn.Linear(a.patch_len,d)
            self.pos = nn.Parameter(torch.randn(1,math.ceil(a.seq_len/a.patch_len),d)*.02)
            self.blocks = nn.ModuleList([TransformerBlock(a) for _ in range(a.layers)])
            self.channel_mixer = nn.Sequential(nn.LayerNorm(features),nn.Linear(features,features))
        else:
            self.embed = nn.Linear(features,d)
            self.pos = nn.Parameter(torch.randn(1,a.seq_len,d)*.02)
            if self.name == 'autoformer':
                self.decomp = SeriesDecomposition(a.moving_avg)
                self.trend_embed = nn.Linear(features,d)
                self.blocks = nn.ModuleList([AutoformerBlock(a) for _ in range(a.layers)])
            else:
                self.blocks = nn.ModuleList([TransformerBlock(a) for _ in range(a.layers)])
                if self.name == 'informer':
                    # Distillation after each block except the final one.
                    self.distill = nn.ModuleList([
                        nn.Sequential(nn.ConstantPad1d((2,0),0.),nn.Conv1d(d,d,3),
                                      nn.ELU(),nn.AvgPool1d(2,2,ceil_mode=True))
                        for _ in range(a.layers-1)])
        self.norm, self.pool = nn.LayerNorm(d), nn.Linear(d,d)

    def forward(self, inputs):
        b, n, f = inputs.shape
        if self.name == 'itransformer':
            z = self.embed(inputs.transpose(1,2)) + self.pos
            for block in self.blocks:
                z = block(z)
            variate_pool = self.norm(z).mean(1)
            t = self.temporal_embed(inputs) + self.temporal_pos
            for block in self.temporal_blocks:
                t = block(t)
            temporal = self.temporal_norm(t)
            pooled = variate_pool + torch.sigmoid(self.fusion)*temporal.mean(1)
        elif self.name == 'patchtst':
            pad = (-n) % self.patch
            if pad:
                inputs = F.pad(inputs.transpose(1,2),(0,pad),mode='replicate').transpose(1,2)
            p = inputs.shape[1]//self.patch
            z = inputs.transpose(1,2).reshape(b*f,p,self.patch)
            z = self.embed(z) + self.pos
            for block in self.blocks:
                z = block(z)
            z = self.norm(z).reshape(b,f,p,-1)  # independent channels
            temporal = z.mean(1)               # [B,patches,d]
            channel_pool = z.mean(2)            # [B,F,d]
            pooled = self.channel_mixer(channel_pool.transpose(1,2)).mean(-1)
        else:
            if self.name == 'autoformer':
                seasonal, trend = self.decomp(inputs)
                trend_summary = self.trend_embed(trend).mean(1)
                z = self.embed(seasonal)+self.pos
                trends=[]
                for block in self.blocks:
                    z,t = block(z)
                    trends.append(t.mean(1))
                temporal = self.norm(z)
                pooled = temporal.mean(1)+trend_summary+torch.stack(trends).mean(0)
            else:
                z = self.embed(inputs)+self.pos
                for i, block in enumerate(self.blocks):
                    z = block(z)
                    if self.name == 'informer' and i < len(self.distill) and z.shape[1]>2:
                        z = self.distill[i](z.transpose(1,2)).transpose(1,2)
                temporal = self.norm(z)
                pooled = temporal.mean(1)
        return self.pool(pooled), temporal


@torch.no_grad()
def qdeim_pivots(weighted, budget, rank):
    """Batched GPU greedy QRCP-like row pivoting on left singular vectors.

    This is a greedy modified-Gram-Schmidt approximation to QR with column
    pivoting, not an exact LAPACK QRCP implementation. For M>r, extra pivots
    are chosen using residual row diversity in the weighted latent matrix.
    """
    b,n,d=weighted.shape
    m=min(n,budget)
    if m==n:
        return torch.arange(n,device=weighted.device).expand(b,n)
    a=weighted.float()
    u=torch.linalg.svd(a,full_matrices=False).U
    r=min(rank,m,n,d)
    residual=u[:,:,:r].clone()
    used=torch.zeros((b,n),dtype=torch.bool,device=a.device)
    row=torch.arange(b,device=a.device)
    chosen=[]
    for _ in range(r):
        indices=residual.square().sum(-1).masked_fill(used,-1).argmax(-1)
        chosen.append(indices)
        used.scatter_(1,indices[:,None],True)
        direction=F.normalize(residual[row,indices],dim=-1,eps=1e-8)
        residual=residual-(residual*direction[:,None]).sum(-1,keepdim=True)*direction[:,None]
    if m>r:
        residual=a.clone()
        for idx in chosen:
            vec=F.normalize(residual[row,idx],dim=-1,eps=1e-8)
            residual=residual-(residual*vec[:,None]).sum(-1,keepdim=True)*vec[:,None]
        for _ in range(m-r):
            indices=residual.square().sum(-1).masked_fill(used,-1).argmax(-1)
            chosen.append(indices)
            used.scatter_(1,indices[:,None],True)
            vec=F.normalize(residual[row,indices],dim=-1,eps=1e-8)
            residual=residual-(residual*vec[:,None]).sum(-1,keepdim=True)*vec[:,None]
    return torch.stack(chosen,1)


class LandmarkAggregator(nn.Module):
    """Latest-query attention pooling plus zero-initialized gated residual."""
    def __init__(self, d):
        super().__init__()
        self.query=nn.Linear(d,d)
        self.key=nn.Linear(d,d)
        self.gate=nn.Linear(2*d,d)
        self.delta=nn.Linear(d,d)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, base, temporal, landmarks):
        q=self.query(temporal[:,-1:])
        k=self.key(landmarks)
        a=(q @ k.transpose(1,2)/math.sqrt(k.size(-1))).softmax(-1)
        aw=(a @ landmarks).squeeze(1)
        g=torch.sigmoid(self.gate(torch.cat((base,aw),-1)))
        initial=base+g*self.delta(aw)
        return initial,aw


class LatentLandmarkSelector(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.method=a.selection_method
        self.budget,self.rank=a.budget,a.rank
        self.gamma,self.R=a.saliency_power,a.saliency_queries
        self.temperature,self.gradient=a.temperature,a.selection_grad
        self.scorer=FullAttentionScorer(a.d_model,a.heads)
        self.aggregator=LandmarkAggregator(a.d_model)
        self.last_indices=None
        self.last_scores=None

    def forward(self, base,temporal):
        b,n,d=temporal.shape
        if self.method=='baseline':
            self.last_indices=None
            self.last_scores=None
            return base,base.new_zeros(()),0
        m=min(self.budget,n)
        saliency=self.scorer(temporal,self.R)
        self.last_scores=saliency.detach()
        if self.method=='uniform':
            ids=torch.linspace(0,n-1,m,device=temporal.device).round().long().expand(b,-1)
        elif self.method=='random':
            # torch RNG seeded per run, but selection varies between batches.
            ids=torch.rand(b,n,device=temporal.device).argsort(-1)[:,:m]
        elif self.method=='topk':
            ids=saliency.topk(m,dim=-1).indices
        elif self.method in ('qdeim','awqdeim'):
            if self.method=='awqdeim':
                norm_sal=(saliency+1e-8)/(saliency.mean(-1,keepdim=True)+1e-8)
                weighted=temporal*norm_sal.clamp_min(1e-8).pow(self.gamma/2).unsqueeze(-1)
            else:
                weighted=temporal
            ids=qdeim_pivots(weighted.detach(),m,self.rank)
        else:
            raise ValueError(self.method)
        self.last_indices=ids.detach()
        hard=torch.gather(temporal,1,ids.unsqueeze(-1).expand(-1,-1,d))
        if self.training and self.gradient=='st' and self.method in ('qdeim','awqdeim','topk'):
            # Forward exactly hard indexed; backward receives approximate
            # soft selector gradient, not a true derivative through QR pivots.
            anchors=F.normalize(hard.detach(),dim=-1)
            candidates=F.normalize(temporal,dim=-1)
            logits=(anchors@candidates.transpose(1,2))/self.temperature
            if self.method=='awqdeim' or self.method=='topk':
                logits=logits+saliency.clamp_min(1e-8).log().unsqueeze(1)
            soft=logits.softmax(-1)@temporal
            landmarks=hard+soft-soft.detach()
        else:
            landmarks=hard
        initial,aw=self.aggregator(base,temporal,landmarks)
        consistency=F.mse_loss(aw,base.detach())
        return initial,consistency,m


class FullAttentionScorer(nn.Module):
    """Learned multi-head saliency from last R queries; no future visibility."""
    def __init__(self,d,heads):
        super().__init__()
        self.heads,self.dk=heads,d//heads
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(d,d)

    def forward(self,z,latest_queries):
        b,n,d=z.shape
        r=n if latest_queries<=0 else min(n,latest_queries)
        q=self.q(z[:,-r:]).reshape(b,r,self.heads,self.dk).transpose(1,2)
        k=self.k(z).reshape(b,n,self.heads,self.dk).transpose(1,2)
        logits=(q.float()@k.float().transpose(-1,-2))/math.sqrt(self.dk)
        # Causality in the encoder and scorer: each probe sees only its prefix.
        rows=torch.arange(n-r,n,device=z.device)
        cols=torch.arange(n,device=z.device)
        logits=logits.masked_fill(cols[None,:]>rows[:,None],torch.finfo(logits.dtype).min)
        return logits.softmax(-1).mean(dim=(1,2)).to(z.dtype)


class DynamicsHead(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.kind,self.horizon,self.d=a.head,a.horizon,a.d_model
        self.dt,self.steps,self.rho=a.dt,a.ode_steps,a.rho
        if self.kind=='standard':
            self.direct=nn.Linear(self.d,self.horizon*self.d)
        elif self.kind=='koopman':
            self.raw_basis=nn.Parameter(torch.randn(self.d,self.d)*.05)
            self.raw_eigs=nn.Parameter(torch.zeros(self.d))
            self.horizon_modes=nn.Parameter(torch.zeros(self.horizon,self.d))
            self.rho_min=a.rho_min
        elif self.kind in ('node','liquid'):
            self.field=nn.Sequential(nn.Linear(self.d,2*self.d),nn.Tanh(),nn.Linear(2*self.d,self.d))
            if self.kind=='liquid':
                self.tau=nn.Linear(self.d,self.d)
        else: raise ValueError(self.kind)

    def forward(self,z):
        if self.kind=='standard':
            return self.direct(z).reshape(z.shape[0],self.horizon,self.d)
        if self.kind=='koopman':
            q,_=torch.linalg.qr(self.raw_basis+torch.eye(self.d,device=z.device))
            lam=self.rho_min+(self.rho-self.rho_min)*torch.sigmoid(self.raw_eigs)
            times=torch.arange(1,self.horizon+1,device=z.device,dtype=z.dtype)
            coeff=lam.unsqueeze(0).pow(times[:,None])*(.5+.5*torch.sigmoid(self.horizon_modes))
            # One-shot, NO recurrent application, c_h makes it non-semigroup.
            return ( (z@q).unsqueeze(1)*coeff.unsqueeze(0))@q.T
        states=[]
        for _ in range(self.horizon):
            for _ in range(self.steps):
                if self.kind=='node': deriv=self.field(z)
                else: deriv=(-z+self.field(z))/(F.softplus(self.tau(z))+.1)
                z=z+(self.dt/self.steps)*deriv
            states.append(z)
        return torch.stack(states,1)


class Model(nn.Module):
    def __init__(self,a,features):
        super().__init__()
        self.backbone=AttentionBackbone(a,features)
        self.selection=LatentLandmarkSelector(a)
        self.observable=nn.Sequential(nn.Linear(a.d_model,a.d_model),nn.Tanh())
        self.dynamics=DynamicsHead(a)
        self.decoder=nn.Linear(a.d_model,features)
        self.last_consistency=None
        self.last_landmark_count=0

    def forward(self,x):
        pooled,temporal=self.backbone(x)
        initial,consistency,m=self.selection(pooled,temporal)
        self.last_consistency=consistency
        self.last_landmark_count=m
        return self.decoder(self.dynamics(self.observable(initial)))


def load_data(path,feature_ids,length,horizon,train_frac,val_frac,max_rows):
    p=Path(path)
    if p.suffix=='.npy': raw=np.load(p)
    elif p.suffix=='.npz':
        with np.load(p) as file: raw=file[file.files[0]]
    else:
        import pandas as pd
        raw=pd.read_csv(p).select_dtypes(include='number').to_numpy()
    if raw.ndim!=2: raise ValueError('Expected [time,features] array')
    if feature_ids: raw=raw[:,feature_ids]
    raw=np.asarray(raw[:max_rows] if max_rows else raw,dtype=np.float32)
    if not np.isfinite(raw).all(): raise ValueError('Dataset contains NaN or Inf')
    n=len(raw); tr=int(n*train_frac); va=int(n*(train_frac+val_frac))
    if tr<length+horizon or va-tr<horizon or n-va<horizon:
        raise ValueError('Insufficient rows for chronological train/val/test')
    scaler=MinMaxScaler().fit(raw[:tr]); values=scaler.transform(raw).astype(np.float32)
    xs,ys,starts,ends=[],[],[],[]
    for i in range(n-length-horizon+1):
        xs.append(values[i:i+length]); ys.append(values[i+length:i+length+horizon])
        starts.append(i+length); ends.append(i+length+horizon)
    x,y=torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ys))
    starts,ends=np.asarray(starts),np.asarray(ends)
    masks=(ends<=tr,(starts>=tr)&(ends<=va),starts>=va)
    return tuple((x[mask],y[mask]) for mask in masks),scaler


@torch.no_grad()
def evaluate(model,loader,device,save_outputs=False):
    model.eval(); e2=e1=count=0; ps=[]; ys=[]
    for x,y in loader:
        pred=model(x.to(device)); delta=pred-y.to(device)
        e2+=delta.square().sum().item(); e1+=delta.abs().sum().item();count+=delta.numel()
        if save_outputs: ps.append(pred.cpu().numpy());ys.append(y.numpy())
    if not count: raise ValueError('Empty evaluation split')
    metrics={'mse':e2/count,'mae':e1/count}
    return (metrics,np.concatenate(ps),np.concatenate(ys)) if save_outputs else metrics


def train(a):
    set_seed(a.seed)
    device=torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    feats=[int(k) for k in a.features.split(',')] if a.features else None
    splits,scaler=load_data(a.data,feats,a.seq_len,a.horizon,a.train_frac,a.val_frac,a.max_rows)
    (xt,yt),(xv,yv),(xe,ye)=splits
    if min(len(xt),len(xv),len(xe))==0: raise ValueError('A split is empty')
    loaders=[DataLoader(TensorDataset(x,y),batch_size=a.batch_size,shuffle=i==0)
             for i,(x,y) in enumerate(splits)]
    model=Model(a,xt.shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    (output/'config.json').write_text(json.dumps(vars(a),indent=2))
    history=[];best_val=float('inf');best_epoch=0;start=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        model.train(); running=0.; count=0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            pred=model(x)
            forecast_loss=F.mse_loss(pred,y)
            loss=forecast_loss+a.consistency_lambda*model.last_consistency
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),a.clip)
            opt.step()
            running+=forecast_loss.detach().item()*len(x);count+=len(x)
        if epoch==1 or epoch%a.eval_every==0 or epoch==a.epochs:
            val=evaluate(model,loaders[1],device)
            row={'epoch':epoch,'train_mse':running/count,'val_mse':val['mse'],'val_mae':val['mae']}
            history.append(row)
            print(f"epoch={epoch} train={row['train_mse']:.6g} val={val['mse']:.6g}",flush=True)
            if val['mse']<best_val:
                best_val,best_epoch=val['mse'],epoch
                torch.save(model.state_dict(),output/'best.pt')
    model.load_state_dict(torch.load(output/'best.pt',map_location=device,weights_only=True))
    test,pred,target=evaluate(model,loaders[2],device,True)
    tr=evaluate(model,loaders[0],device);val=evaluate(model,loaders[1],device)
    np.save(output/'test_predictions.npy',pred);np.save(output/'test_targets.npy',target)
    with (output/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','train_mse','val_mse','val_mae'])
        writer.writeheader();writer.writerows(history)
    result={'backbone':a.backbone,'head':a.head,'selection_method':a.selection_method,
            'budget_max':a.budget,'rank':a.rank,'landmark_count':model.last_landmark_count,
            'train_mse':tr['mse'],'validation_mse':val['mse'],'test_mse':test['mse'],
            'test_mae':test['mae'],'best_epoch':best_epoch,
            'elapsed_seconds':time.perf_counter()-start,
            'parameters':sum(p.numel() for p in model.parameters()),
            'train_samples':len(xt),'val_samples':len(xv),'test_samples':len(xe)}
    (output/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--output',default='results_awqdeim_latent')
    p.add_argument('--backbone',choices=['transformer','patchtst','informer','autoformer','itransformer'],default='patchtst')
    p.add_argument('--head',choices=['standard','koopman','node','liquid'],default='koopman')
    p.add_argument('--selection-method',choices=['baseline','uniform','random','topk','qdeim','awqdeim'],default=None)
    p.add_argument('--qd',action='store_true',help='Legacy flag: choose awqdeim if no selection-method')
    p.add_argument('--budget','--M',dest='budget',type=int,default=16)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--saliency-queries',type=int,default=16)
    p.add_argument('--saliency-power',type=float,default=1.)
    p.add_argument('--selection-grad',choices=['st','none'],default='st')
    p.add_argument('--temperature',type=float,default=.25)
    p.add_argument('--consistency-lambda',type=float,default=0.)
    p.add_argument('--seq-len',type=int,default=120)
    p.add_argument('--horizon',type=int,default=24)
    p.add_argument('--patch-len',type=int,default=12)
    p.add_argument('--d-model',type=int,default=64)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--dropout',type=float,default=0.)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--clip',type=float,default=1.)
    p.add_argument('--eval-every',type=int,default=5)
    p.add_argument('--train-frac',type=float,default=.7)
    p.add_argument('--val-frac',type=float,default=.15)
    p.add_argument('--max-rows',type=int,default=2500)
    p.add_argument('--features',default='')
    p.add_argument('--autocorr-factor',type=float,default=2.)
    p.add_argument('--moving-avg',type=int,default=25)
    p.add_argument('--dt',type=float,default=.1)
    p.add_argument('--ode-steps',type=int,default=4)
    p.add_argument('--rho',type=float,default=.99)
    p.add_argument('--rho-min',type=float,default=.05)
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    if a.selection_method is None: a.selection_method='awqdeim' if a.qd else 'baseline'
    if a.d_model%a.heads or min(a.heads,a.layers,a.patch_len,a.seq_len,a.horizon)<1:
        p.error('invalid attention / architecture dimensions')
    if not 0<a.rho_min<a.rho<1: p.error('require 0 < rho-min < rho < 1')
    if not 0<a.train_frac<a.train_frac+a.val_frac<1: p.error('invalid chronological fractions')
    if a.budget<1 or a.rank<1 or a.temperature<=0 or a.saliency_power<0:
        p.error('invalid selection parameters')
    if a.consistency_lambda<0 or a.ode_steps<1 or a.eval_every<1 or a.moving_avg<1:
        p.error('invalid training parameters')
    train(a)


if __name__=='__main__':
    cli()
