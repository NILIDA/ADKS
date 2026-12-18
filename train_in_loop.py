# -*- coding: utf-8 -*-
"""Дообучение LSTM ВНУТРИ замкнутого контура.

Проблема: сеть училась на признаках от обычного Махони, а в контуре получает признаки от «исправленного»
Махони (наклон точнее). Здесь признаки для обучения считаются тем же контуром, что и при работе:
  раунд: прогнать обучающие полёты через контур (текущая сеть) -> пересчитать признаки -> дообучить сеть.

  python train_in_loop.py --base runs\\D_reg_s2.pt --seed 1            # только EuRoC (как в основной части диплома)
  python train_in_loop.py --base runs\\D_reg_s2.pt --seed 1 --multi    # EuRoC + UZH + PX4
Результат: runs\\loop_s<seed>_r1.pt, _r2.pt (по раундам) и runs\\loop_s<seed>.pt (последний).
Исходная модель --base НЕ меняется. Тестовые полёты в обучении не участвуют.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler
import core
import closed_loop as CL
from model import LSTMVelocity, load_checkpoint
from train_velocity_lstm import WindowDS

TEST = ['MH_05_difficult', 'V2_03_difficult', 'uzh_indoor_forward_9', 'uzh_outdoor_forward_5', 'px4_2d1573c5']
VAL_EU = ['V1_03_difficult']
VAL_MULTI = VAL_EU + ['uzh_indoor_forward_7', 'uzh_outdoor_forward_3', 'px4_9fa337d2']
src = lambda n: 'uzh' if n.startswith('uzh') else 'px4' if n.startswith('px4') else 'euroc'

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--data-root', default='euroc')
ap.add_argument('--multi', action='store_true')
ap.add_argument('--rounds', type=int, default=2)
ap.add_argument('--epochs', type=int, default=12)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--mode', default='lstm_gate', choices=['lstm', 'lstm_gate'])
ap.add_argument('--tau', type=float, default=0.5)
ap.add_argument('--sigma', type=float, default=1.0)
ap.add_argument('--stride', type=int, default=6)
ap.add_argument('--windows-per-epoch', type=int, default=20000)
ap.add_argument('--name', default='loop')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

names = sorted(p.name for p in Path(a.data_root).iterdir() if p.is_dir())
val_names = VAL_MULTI if a.multi else VAL_EU
pool = names if a.multi else [n for n in names if src(n) == 'euroc']
tr_names = [n for n in pool if n not in val_names + TEST]
val_names = [n for n in val_names if n in names]
print('обучение:', tr_names)
print('проверка:', val_names, flush=True)

# исходные (разомкнутые) данные грузим один раз; как в D_reg: смещение гироскопа 0 и 2000 °/ч, акселерометр raw и clean
train0 = [core.load_sequence(a.data_root, n, b, m) for n in tr_names for b in (0.0, 2000.0) for m in ('raw', 'clean')]
val0 = [core.load_sequence(a.data_root, n, 0.0, 'raw') for n in val_names]

base, mean, std, cfg = load_checkpoint(a.base)
W = cfg['window']
model = LSTMVelocity(core.FEAT_DIM, cfg['hidden'], cfg['layers'], 0.3, cfg.get('pool', 1), 0.3)
model.load_state_dict(base.state_dict())
loss_fn = nn.SmoothL1Loss(beta=0.3)


def make_predict(m):
    m = m.cpu().eval()

    @torch.no_grad()
    def predict(f):
        return m(torch.from_numpy(((f - mean) / std).astype(np.float32)[None]))[0].numpy()
    return predict


def to_loop(seqs, predict, tag):
    out = []
    for i, s in enumerate(seqs):
        Rs, _ = CL.run(s, a.mode, predict, W, a.tau, a.sigma)
        s2 = dict(s)
        s2['feats'] = core.build_features(s['gyro'], s['acc'], Rs)     # признаки от Махони внутри контура
        out.append(s2)
        if (i + 1) % 8 == 0 or i + 1 == len(seqs):
            print(f'  контур ({tag}): {i + 1}/{len(seqs)}', flush=True)
    return out


def val_rmse(m, loaders):
    m = m.to(dev).eval(); res = {}
    with torch.no_grad():
        for k, v in loaders.items():
            se = cnt = 0
            for x, y in v:
                se += ((m(x.to(dev)) - y.to(dev)) ** 2).sum().item(); cnt += y.numel()
            res[k] = (se / cnt) ** 0.5
    return res


Path('runs').mkdir(exist_ok=True)
for rnd in range(1, a.rounds + 1):
    print(f'\n=== раунд {rnd}: считаю признаки внутри контура текущей сетью ===', flush=True)
    predict = make_predict(model)
    train = to_loop(train0, predict, 'обучение')
    val = to_loop(val0, predict, 'проверка')
    ds = WindowDS(train, mean, std, window=W, stride=a.stride, noise=0.15)
    dl = DataLoader(ds, 256, sampler=RandomSampler(ds, replacement=True, num_samples=a.windows_per_epoch), drop_last=True)
    loaders = {}
    for k in sorted({src(s['name']) for s in val}):
        loaders[k] = DataLoader(WindowDS([s for s in val if src(s['name']) == k], mean, std, window=W, stride=10), 512)
    r0 = val_rmse(model, loaders)
    score0 = float(np.mean(list(r0.values())))
    print('ошибка скорости на проверке ДО дообучения (признаки из контура):',
          ' '.join(f'{k} {v:.3f}' for k, v in r0.items()), flush=True)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    best, best_state, bad = score0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        res = val_rmse(model, loaders)
        score = float(np.mean(list(res.values())))
        print(f'эпоха {ep:2d} loss {tot / len(dl):.4f} | ' + ' '.join(f'{k} {v:.3f}' for k, v in res.items()), flush=True)
        if score < best - 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    model = model.cpu()
    print(f'раунд {rnd}: проверка {score0:.3f} -> {best:.3f} м/с', flush=True)
    c2 = dict(cfg); c2['trained_in_loop'] = a.mode
    for path in (f'runs/{a.name}_s{a.seed}_r{rnd}.pt', f'runs/{a.name}_s{a.seed}.pt'):
        torch.save(dict(state_dict=best_state, mean=mean, std=std, config=c2, val_rmse=best), path)
    print('сохранено: runs/%s_s%d.pt' % (a.name, a.seed), flush=True)
