# -*- coding: utf-8 -*-
r"""Страховка от провала: ослабляем скорость от сети, когда ансамбль сетей не уверен.

  python confidence_shrink.py --ckpt runs\multi_s1.pt runs\multi_s2.pt runs\multi_s3.pt ^
      --seqs MH_05_difficult V2_03_difficult px4_2d1573c5 uzh_indoor_forward_9 uzh_outdoor_forward_5

Основной метод (Махони + LSTM, сеть 2 раза/с) считается как обычно. Дальше скорость V умножается на вес w:
  raw        w = 1                       (как сейчас)
  const@a    w = a                       (просто ослабляем всегда, a = 0.8, 0.6)
  unc@s0     w = exp(-(sigma/s0)^2)      (sigma = разброс скоростей между сетями ансамбля, м/с)
  zero       w = 0                       («стоим на месте» - контроль)
Ошибка положения за T секунд по эталонному старту (как «путь 10 с» в прошлых таблицах).
Нужны core.py и model.py. Для unc нужно >= 2 чекпойнта. Ничего в проекте не меняет.
"""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
import core

def rot(q):
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

def load_predictor(ckpts):
    import torch
    from model import load_checkpoint
    ms = [load_checkpoint(c) for c in ckpts]

    @torch.no_grad()
    def predict(f):
        P = np.array([m(torch.from_numpy(((f - mu) / sd).astype(np.float32)[None]))[0].numpy()
                      for m, mu, sd, _ in ms])
        return P.mean(0), (P.std(0) if len(ms) > 1 else np.zeros(3))
    return predict, ms[0][3]['window'], len(ms)

def run_plain(seq, predict, window=300, rate=2, kp=0.5):
    """Обычный Махони + LSTM (без замыкания). Возвращает Rs, V (локально), S (разброс сетей, м/с)."""
    mf = core.Mahony(core.DT, kp, 0.01)
    mf.init(seq['acc'][0], yaw0=float(seq['yaw_gt'][0]))
    n, every = seq['N'], core.FS // rate
    Rs, V, S = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros(n)
    feats = []
    v, s = np.zeros(3), 0.0
    for k in range(n):
        mf.update(seq['gyro'][k], seq['acc'][k])
        Rm = rot(mf.q)
        Rs[k] = Rm
        feats.append(core.features_step(seq['gyro'][k], seq['acc'][k], Rm))
        if len(feats) > window:
            feats.pop(0)
        if len(feats) == window and k % every == 0:
            v, sd = predict(np.asarray(feats))
            s = float(np.linalg.norm(sd))
        V[k], S[k] = v, s
    return Rs, V, S

def rmse(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float('nan')

def evaluate(seq, Rs, V, S, window, variants, Ts):
    sq = dict(seq, R_mah=Rs, yaw_mah=core.yaw_of(Rs))
    out = {}
    for name, wfun in variants:
        w = wfun(S)
        row = {}
        for T in Ts:
            e = core.segment_errors(sq, V * w[:, None], T, first=window)
            row[T] = e['hybrid']
            if name == 'raw':
                out.setdefault('stay', {})[T] = e['zero_velocity']
        row['w'] = float(np.mean(w[window:]))
        out[name] = row
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--seqs', nargs='+', default=['MH_05_difficult', 'V2_03_difficult'])
    ap.add_argument('--bias', type=float, default=1000.0, help='смещение гироскопа, °/ч')
    ap.add_argument('--T', type=float, nargs='+', default=[10, 30, 60])
    ap.add_argument('--rate', type=int, default=2, help='запусков сети в секунду')
    ap.add_argument('--alpha', type=float, nargs='+', default=[0.8, 0.6])
    ap.add_argument('--s0', type=float, nargs='+', default=[0.15, 0.3, 0.6])
    a = ap.parse_args()
    predict, window, nnet = load_predictor(a.ckpt)
    variants = [('raw', lambda S: np.ones_like(S))]
    variants += [(f'const@{x:g}', (lambda S, x=x: np.full_like(S, x))) for x in a.alpha]
    if nnet > 1:
        variants += [(f'unc@{x:g}', (lambda S, x=x: np.exp(-(S / x) ** 2))) for x in a.s0]
    else:
        print('(один чекпойнт: разброс сетей недоступен, считаются только raw и const)')
    pool = {}
    head = ' | '.join(f'{int(T)} с' for T in a.T)
    print(f'| полёт | вариант | {head} | средний вес |\n|---|---|' + '---|' * len(a.T) + '---|')
    for name in a.seqs:
        seq = core.load_sequence(a.data_root, name, a.bias, 'raw')
        Rs, V, S = run_plain(seq, predict, window, a.rate)
        print(f'| {name} | (разброс сетей, медиана) | ' + ' | '.join('' for _ in a.T) +
              f' | {np.median(S[window:]):.2f} м/с |', flush=True)
        res = evaluate(seq, Rs, V, S, window, variants, a.T)
        for vn in [v[0] for v in variants] + ['stay']:
            cells = []
            for T in a.T:
                x = res[vn][T] if vn != 'stay' else res['stay'][T]
                cells.append(f'{rmse(x):.2f}')
                pool.setdefault(vn, {}).setdefault(T, []).append(x)
            lab = 'стоим на месте' if vn == 'stay' else vn
            wv = '' if vn == 'stay' else f"{res[vn]['w']:.2f}"
            print(f'| {name} | {lab} | ' + ' | '.join(cells) + f' | {wv} |', flush=True)
    print('\nВсе полёты вместе (RMSE по всем сегментам):')
    print(f'| вариант | {head} |\n|---|' + '---|' * len(a.T))
    for vn in [v[0] for v in variants] + ['stay']:
        cells = [f"{rmse(np.concatenate(pool[vn][T])):.2f}" for T in a.T]
        print(f"| {'стоим на месте' if vn == 'stay' else vn} | " + ' | '.join(cells) + ' |')
