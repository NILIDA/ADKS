# -*- coding: utf-8 -*-
"""Обучение на EuRoC + UZH + PX4. Источники берутся поровну, метрика — по каждому отдельно.
   python train_multi.py --seed 1"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import core
from model import LSTMVelocity
from train_velocity_lstm import WindowDS

VAL = ['V1_03_difficult', 'uzh_indoor_forward_7', 'uzh_outdoor_forward_3', 'px4_9fa337d2']
TEST = ['MH_05_difficult', 'V2_03_difficult', 'uzh_indoor_forward_9', 'uzh_outdoor_forward_5', 'px4_2d1573c5']
src = lambda n: 'uzh' if n.startswith('uzh') else 'px4' if n.startswith('px4') else 'euroc'

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--epochs', type=int, default=60)
ap.add_argument('--windows-per-epoch', type=int, default=30000)
ap.add_argument('--hidden', type=int, default=128)
ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--tag', default='multi', help='префикс имени чекпоинта')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
W, POOL = 300, 10
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

names = [p.name for p in Path('euroc').iterdir() if p.is_dir()]
tr_names = [n for n in names if n not in VAL + TEST]
print('train:', sorted(tr_names))
train = [core.load_sequence('euroc', n, b, 'raw') for n in tr_names for b in (0.0, 2000.0)]
feats = np.concatenate([s['feats'] for s in train])
mean, std = feats.mean(0), feats.std(0) + 1e-6
ds = WindowDS(train, mean, std, window=W, stride=4, noise=0.15)
sources = [src(train[i]['name']) for i, _ in ds.idx]
count = {k: sources.count(k) for k in set(sources)}
print('окон по источникам:', count)
sampler = WeightedRandomSampler([1 / count[k] for k in sources], a.windows_per_epoch)
dl = DataLoader(ds, 256, sampler=sampler, drop_last=True)
val = {}
for k in ('euroc', 'uzh', 'px4'):
    seqs = [core.load_sequence('euroc', n, 0.0, 'raw') for n in VAL if src(n) == k and n in names]
    if seqs:
        val[k] = DataLoader(WindowDS(seqs, mean, std, window=W, stride=10), 512)

model = LSTMVelocity(core.FEAT_DIM, a.hidden, a.layers, 0.3 if a.layers > 1 else 0.0, POOL, 0.3).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
loss_fn = nn.SmoothL1Loss(beta=0.3)
cfg = dict(hidden=a.hidden, layers=a.layers, window=W, pool=POOL, fs=core.FS, acc_mode='raw')
Path('runs').mkdir(exist_ok=True)
out = f'runs/{a.tag}_s{a.seed}.pt'
best, bad = 1e9, 0
for ep in range(1, a.epochs + 1):
    model.train(); total = 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item()
    model.eval(); res = {}
    with torch.no_grad():
        for k, v in val.items():
            se = m = 0
            for x, y in v:
                se += ((model(x.to(dev)) - y.to(dev)) ** 2).sum().item(); m += y.numel()
            res[k] = (se / m) ** 0.5
    score = float(np.mean(list(res.values())))
    sch.step(score)
    print(f'эпоха {ep:2d} loss {total/len(dl):.4f} | ' + ' '.join(f'{k} {v:.3f}' for k, v in res.items()), flush=True)
    if score < best:
        best, bad = score, 0
        torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, config=cfg, val_rmse=score), out)
    else:
        bad += 1
        if bad >= 10:
            break
print('сохранено:', out, 'средний val RMSE', round(best, 3))
