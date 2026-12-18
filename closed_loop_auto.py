# -*- coding: utf-8 -*-
"""Автоматическое переключение режимов: компенсация ускорения по LSTM включается ТОЛЬКО при манёврах.

  python closed_loop_auto.py --ckpt runs\\D_reg_s2.pt --seqs MH_05_difficult V2_03_difficult --bias 0
  python closed_loop_auto.py --ckpt runs\\multi_s1.pt runs\\multi_s2.pt runs\\multi_s3.pt --seqs uzh_outdoor_forward_5 uzh_indoor_forward_9 px4_2d1573c5

Режимы в таблице:
  mahony     - обычный Махони
  gate       - + адаптивный Kp (по длине вектора акселерометра), LSTM для коррекции не нужна
  lstm_gate  - + компенсация ускорения по LSTM ВСЕГДА (замкнутый фильтр)
  auto@A     - то же, но компенсация включается, только если оценка ускорения аппарата по LSTM > A м/с²,
               иначе работает режим gate (спокойный полёт). Колонка «доля» - как часто компенсация была включена.
Самостоятельный файл: использует только core.py и model.py, closed_loop.py не меняет и не нужен.
"""
import argparse
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation as R
import core


def rot(q):
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def tilt_deg(Rs, R_gt):
    c = np.clip(np.sum(Rs[:, 2, :] * R_gt[:, 2, :], axis=1), -1, 1)
    return np.degrees(np.arccos(c))


def load_predictor(ckpts):
    import torch
    from model import load_checkpoint
    ms = [load_checkpoint(c) for c in ckpts]

    @torch.no_grad()
    def predict(f):
        return np.mean([m(torch.from_numpy(((f - mu) / sd).astype(np.float32)[None]))[0].numpy()
                        for m, mu, sd, _ in ms], axis=0)
    return predict, ms[0][3]['window']


def run(seq, mode, predict, window=300, tau=0.5, sigma=1.0, athr=1.0, kp=0.5, rate=10):
    """mode: 'mahony' | 'gate' | 'lstm_gate' | 'auto'. Возвращает R_wb (N,3,3), v_local (N,3), доля времени с компенсацией."""
    mf = core.Mahony(core.DT, kp, 0.01)
    mf.init(seq['acc'][0], yaw0=float(seq['yaw_gt'][0]))
    n, L, every = seq['N'], int(tau * core.FS), core.FS // rate
    Rs, V = np.zeros((n, 3, 3)), np.zeros((n, 3))
    feats = deque(maxlen=window)
    f_w, vel = deque(maxlen=L), deque(maxlen=L + 1)
    v = np.zeros(3)
    Rm = rot(mf.q)
    on = tot = 0
    for k in range(n):
        gyro, acc = seq['gyro'][k], seq['acc'][k]
        f_w.append(Rm @ acc)
        meas = acc
        if mode != 'mahony' and len(vel) == L + 1:
            a_lin = (vel[-1] - vel[0]) / tau
            use = mode == 'lstm_gate' or (mode == 'auto' and np.linalg.norm(a_lin) > athr)
            tot += 1
            if use:
                meas = Rm.T @ (np.mean(f_w, axis=0) - a_lin)
                on += 1
        gain = 1.0 if mode == 'mahony' else np.exp(-((np.linalg.norm(meas) - core.G) / sigma) ** 2)
        mf.kp, mf.ki = kp * gain, 0.01 * gain
        mf.update(gyro, meas)
        Rm = rot(mf.q)
        Rs[k] = Rm
        feats.append(core.features_step(gyro, acc, Rm))
        if len(feats) == window and k % every == 0:
            v = predict(np.asarray(feats))
        V[k] = v
        if len(feats) == window:
            vel.append(core.rot_z(np.array([core.yaw_of(Rm[None])[0]]))[0] @ v)
    return Rs, V, (on / tot if tot else 0.0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--seqs', nargs='+', default=['MH_05_difficult', 'V2_03_difficult'])
    ap.add_argument('--bias', type=float, default=0.0, help='смещение гироскопа, °/ч')
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--athr', type=float, nargs='+', default=[0.5, 1.0, 2.0], help='пороги ускорения для auto, м/с²')
    a = ap.parse_args()
    predict, window = load_predictor(a.ckpt)
    variants = [('mahony', None), ('gate', None), ('lstm_gate', None)] + [('auto', t) for t in a.athr]
    print('| полёт | режим | наклон, град | скорость, м/с | путь 5 с, м | путь 10 с, м | доля с компенсацией |\n|---|---|---|---|---|---|---|')
    for name in a.seqs:
        seq = core.load_sequence(a.data_root, name, a.bias, 'raw')
        for mode, thr in variants:
            Rs, V, frac = run(seq, mode, predict, window, a.tau, a.sigma, athr=thr or 1.0)
            tilt = np.sqrt(np.mean(tilt_deg(Rs, seq['R_gt'])[window:] ** 2))
            vr = np.sqrt(np.mean((V[window:] - seq['v_local'][window:]) ** 2))
            sq = dict(seq, R_mah=Rs, yaw_mah=core.yaw_of(Rs))
            pos = [np.sqrt(np.mean(core.segment_errors(sq, V, T, first=window)['hybrid'] ** 2)) for T in (5, 10)]
            label = mode if thr is None else f'auto@{thr:g}'
            fr = '' if mode in ('mahony', 'gate') else f'{100 * frac:.0f} %'
            print(f'| {name} | {label} | {tilt:.2f} | {vr:.3f} | {pos[0]:.2f} | {pos[1]:.2f} | {fr} |', flush=True)
