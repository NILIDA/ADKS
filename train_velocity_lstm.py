#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Обучение LSTM-оценщика скорости для гибрида «Махони + LSTM» (EuRoC MAV).

Запуск (из папки проекта):
    python train_velocity_lstm.py --data-root euroc
Обучение: MH_01, MH_02, MH_03 (+ аугментация смещением гироскопа), валидация: MH_04, тест: MH_05
(тест не используется при обучении). Деление «по последовательностям», а не «по времени».
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import core
from model import LSTMVelocity


class WindowDS(Dataset):
    def __init__(self, seqs, mean, std, window=core.WINDOW, stride=2, noise=0.0):
        self.window, self.noise = window, noise
        self.f = [((s['feats'] - mean) / std).astype(np.float32) for s in seqs]
        self.y = [s['v_local'].astype(np.float32) for s in seqs]
        self.idx = [(i, e) for i, s in enumerate(seqs) for e in range(window - 1, s['N'], stride)]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i, e = self.idx[k]
        x = self.f[i][e - self.window + 1:e + 1]
        if self.noise > 0:
            x = x + self.noise * np.random.randn(*x.shape).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(self.y[i][e])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--train-seqs', nargs='+', default=core.SEQ_TRAIN)
    ap.add_argument('--val-seqs', nargs='*', default=core.SEQ_VAL,
                    help='пусто (--val-seqs без значений) = без валидации: фиксированное число эпох, сохраняется последняя')
    ap.add_argument('--acc-modes', nargs='+', default=['raw', 'clean'], choices=['raw', 'clean'],
                    help='обучаться и на данных с смещением акселерометра EuRoC, и без него')
    ap.add_argument('--acc-bias-aug', type=float, default=0.1, help='σ случайного смещения акселерометра, м/с²')
    ap.add_argument('--biases', type=float, nargs='+', default=[0.0, 500.0, 2000.0],
                    help='смещения гироскопа (°/ч) для аугментации обучающей выборки')
    ap.add_argument('--acc-mode', default='raw', choices=['raw', 'clean'])
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=1e-4, help='weight decay')
    ap.add_argument('--noise', type=float, default=0.05, help='гауссов шум на вход (в σ признаков)')
    ap.add_argument('--window', type=int, default=core.WINDOW, help='длина окна, отсчётов при 100 Гц (100 = 1 с, 300 = 3 с)')
    ap.add_argument('--pool', type=int, default=1, help='усреднение входа блоками по pool отсчётов (window=300, pool=5: 60 шагов LSTM по 3 с)')
    ap.add_argument('--head-dropout', type=float, default=0.0, help='dropout перед выходным слоем (доп. регуляризация)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ema', type=float, default=0.0, help='усреднение весов (EMA), например 0.9995; 0 = выключено. Валидация и сохранение идут по усреднённым весам')
    ap.add_argument('--cosine', action='store_true', help='плавное снижение lr по косинусу до конца --epochs (вместо ReduceLROnPlateau)')
    ap.add_argument('--save-last', action='store_true', help='сохранять веса ПОСЛЕДНЕЙ эпохи, а не лучшей по val (устойчивее, val не используется для выбора)')
    ap.add_argument('--init', default=None, help='стартовать с весов готового чекпойнта (дообучение), например runs\\D_reg_s2.pt')
    ap.add_argument('--output', default='vel_lstm.pt')
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Устройство: {dev}')

    t0 = time.time()
    variants = [(m, 0.0) for m in a.acc_modes] + ([(m, a.acc_bias_aug) for m in a.acc_modes] if a.acc_bias_aug > 0 else [])
    train = [core.load_sequence(a.data_root, n, b, m, seed=a.seed + 7 * i, acc_bias_std=sd)
             for n in a.train_seqs for b in a.biases for i, (m, sd) in enumerate(variants)]
    val = [core.load_sequence(a.data_root, n, b, m) for n in a.val_seqs for b in (0.0, 500.0) for m in a.acc_modes]
    print(f'Данные подготовлены за {time.time()-t0:.0f} с: train-последовательностей {len(train)}, val {len(val)}')

    allf = np.concatenate([s['feats'] for s in train])
    mean, std = allf.mean(0), allf.std(0) + 1e-6
    tr_ds = WindowDS(train, mean, std, window=a.window, stride=a.stride, noise=a.noise)
    tr = DataLoader(tr_ds, a.batch_size, shuffle=True, drop_last=True)
    va = None
    if val:
        va_ds = WindowDS(val, mean, std, window=a.window, stride=5)
        va = DataLoader(va_ds, 1024)
        yv = np.concatenate([s['v_local'][a.window - 1::5] for s in val])
        print(f'Окон: train {len(tr_ds)}, val {len(va_ds)}')
        print(f'Контроль на val: RMSE при прогнозе «скорость = 0»: {np.sqrt((yv**2).mean()):.3f} м/с')
    else:
        print(f'Окон: train {len(tr_ds)}; валидации нет — {a.epochs} эпох, сохраняется последняя')

    model = LSTMVelocity(core.FEAT_DIM, a.hidden, a.layers, a.dropout, a.pool, a.head_dropout).to(dev)
    if a.init:
        ck0 = torch.load(a.init, map_location='cpu', weights_only=False)
        model.load_state_dict(ck0['state_dict'])
        print(f'Старт с весов {a.init}')
    ema_model = None
    if a.ema > 0:
        import copy
        ema_model = copy.deepcopy(model)
        for p_ in ema_model.parameters(): p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    use_cos = a.cosine or va is None
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr * 0.01) if use_cos
             else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4))
    loss_fn = nn.SmoothL1Loss(beta=0.3)
    best, bad = 1e9, 0
    cfg = dict(hidden=a.hidden, layers=a.layers, window=a.window, pool=a.pool, fs=core.FS, acc_mode='+'.join(a.acc_modes))

    for ep in range(1, a.epochs + 1):
        model.train(); tl = 0.0; n = 0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema_model is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            tl += loss.item() * len(x); n += len(x)
        if va is None:
            sched.step()
            print(f'Эпоха {ep:3d} | loss {tl/n:.4f} | lr {opt.param_groups[0]["lr"]:.1e}', flush=True)
            torch.save(dict(state_dict=(ema_model if ema_model is not None else model).state_dict(), mean=mean, std=std, config=cfg, val_rmse=float('nan')), a.output)
            continue
        em = ema_model if ema_model is not None else model
        em.eval(); se = 0.0; m = 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                se += ((em(x) - y) ** 2).sum().item(); m += y.numel()
        rmse = (se / m) ** 0.5
        if use_cos: sched.step()
        else: sched.step(rmse)
        flag = ''
        if a.save_last:
            best = rmse; flag = '  (последняя эпоха)'
            torch.save(dict(state_dict=em.state_dict(), mean=mean, std=std, config=cfg, val_rmse=rmse), a.output)
        elif rmse < best:
            best, bad, flag = rmse, 0, '  ✓ сохранено'
            torch.save(dict(state_dict=em.state_dict(), mean=mean, std=std, config=cfg, val_rmse=rmse), a.output)
        else:
            bad += 1
        print(f'Эпоха {ep:3d} | loss {tl/n:.4f} | val RMSE {rmse:.3f} м/с | lr {opt.param_groups[0]["lr"]:.1e}{flag}', flush=True)
        if (not a.save_last) and bad >= a.patience:
            print('Ранняя остановка'); break
    print((f'Последняя эпоха, val RMSE скорости: {best:.3f} м/с → {a.output}' if a.save_last else f'Лучший val RMSE скорости: {best:.3f} м/с → {a.output}') if va is not None else f'Модель → {a.output}')


if __name__ == '__main__':
    main()
