# -*- coding: utf-8 -*-
"""Замкнутый адаптивный Махони + LSTM и честное сравнение 4 вариантов.

  python closed_loop.py --ckpt runs\\multi_s1.pt --seqs MH_05_difficult V2_03_difficult
  python closed_loop.py --demo          # проверка на синтетике, без torch и без данных

Идея: g_оценка = среднее(R·a) за tau − (v_LSTM(t) − v_LSTM(t−tau)) / tau   (в мировых осях).
Обе части относятся к одному интервалу, поэтому нет сдвига по времени, а шум LSTM
не дифференцируется на шаге 0.01 с. Kp падает, если |g_оценка| далека от 9.81.
"""
import argparse
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation as R
import core

MODES = ['mahony', 'gate', 'lstm', 'lstm_gate']


def rot(q):
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def run(seq, mode, predict=None, window=300, tau=0.5, sigma=1.0, kp=0.5, rate=10, keep_ki=False):
    """predict(feats[window,15]) -> v_local[3]. Возвращает R_wb (N,3,3) и v_local (N,3)."""
    mf = core.Mahony(core.DT, kp, 0.01)
    mf.init(seq['acc'][0], yaw0=float(seq['yaw_gt'][0]))
    n, L, every = seq['N'], int(tau * core.FS), core.FS // rate
    Rs, V = np.zeros((n, 3, 3)), np.zeros((n, 3))
    feats = deque(maxlen=window)
    f_w, vel = deque(maxlen=L), deque(maxlen=L + 1)
    v = np.zeros(3)
    have_v = False
    Rm = rot(mf.q)
    for k in range(n):
        gyro, acc = seq['gyro'][k], seq['acc'][k]
        f_w.append(Rm @ acc)
        meas, gain = acc, 1.0
        if mode.startswith('lstm') and len(vel) == L + 1:
            g_w = np.mean(f_w, axis=0) - (vel[-1] - vel[0]) / tau
            meas = Rm.T @ g_w
        if mode.endswith('gate'):
            gain = np.exp(-((np.linalg.norm(meas) - core.G) / sigma) ** 2)
        mf.kp, mf.ki = kp * gain, 0.01 * (1.0 if keep_ki else gain)
        mf.update(gyro, meas)
        Rm = rot(mf.q)
        Rs[k] = Rm
        if predict is not None:
            feats.append(core.features_step(gyro, acc, Rm))
            if len(feats) == window and k % every == 0:
                v = predict(np.asarray(feats))
                have_v = True
            V[k] = v
            if have_v:
                vel.append(core.rot_z(np.array([core.yaw_of(Rm[None])[0]]))[0] @ v)
    return Rs, V


def tilt_deg(Rs, R_gt):
    """Угол между оценённым и истинным направлением «вверх», градусы."""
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


def demo():
    """Синтетика: вираж по кругу. Скорость берётся из эталона + шум (вместо LSTM)."""
    n, dt, w, r = 6000, core.DT, 0.8, 8.0
    t = np.arange(n) * dt
    ramp = np.clip((t - 5) / 3, 0, 1)
    yaw = np.cumsum(w * ramp) * dt
    v_w = np.stack([w * r * ramp * np.cos(yaw), w * r * ramp * np.sin(yaw), 0 * t], 1)
    a_w = np.gradient(v_w, dt, axis=0)
    Rg = core.rot_z(yaw)
    rng = np.random.default_rng(0)
    acc = np.einsum('nji,nj->ni', Rg, a_w + [0, 0, core.G]) + rng.normal(0, 0.3, (n, 3))
    gyro = np.stack([0 * t, 0 * t, w * ramp], 1) + rng.normal(0, 0.005, (n, 3))
    seq = dict(N=n, gyro=gyro, acc=acc, yaw_gt=yaw, R_gt=Rg)
    v_body = np.einsum('nij,nj->ni', core.rot_z(-yaw), v_w)
    for noise in (0.0, 0.3, 1.0):
        line = f'шум скорости {noise:.1f} м/с: '
        for mode in MODES:
            i = iter(range(10 ** 9))
            err = np.random.default_rng(1)
            # predict вызывается каждые 10 отсчётов начиная с k = 300
            pred = lambda f: v_body[min(300 + 10 * next(i), n - 1)] + err.normal(0, noise, 3)
            Rs, _ = run(seq, mode, pred)
            line += f'{mode} {np.sqrt(np.mean(tilt_deg(Rs, Rg)[1000:] ** 2)):.2f}°  '
        print(line)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--ckpt', nargs='+')
    ap.add_argument('--seqs', nargs='+', default=['MH_05_difficult', 'V2_03_difficult'])
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--bias', type=float, default=0.0, help='смещение гироскопа, °/ч')
    ap.add_argument('--keep-ki', action='store_true', help='не ослаблять Ki вместе с Kp')
    ap.add_argument('--demo', action='store_true')
    a = ap.parse_args()
    if a.demo:
        demo()
        raise SystemExit
    if not a.ckpt:
        ap.error('нужен --ckpt')
    predict, window = load_predictor(a.ckpt)
    print('| полёт | вариант | наклон, град | скорость, м/с | путь 5 с, м | путь 10 с, м |\n|---|---|---|---|---|---|')
    for name in a.seqs:
        seq = core.load_sequence(a.data_root, name, a.bias, 'raw')
        for mode in MODES:
            Rs, V = run(seq, mode, predict, window, a.tau, a.sigma, keep_ki=a.keep_ki)
            tilt = np.sqrt(np.mean(tilt_deg(Rs, seq['R_gt'])[window:] ** 2))
            vr = np.sqrt(np.mean((V[window:] - seq['v_local'][window:]) ** 2))
            # положение: старт каждого отрезка по эталону (одинаково для всех вариантов)
            sq = dict(seq, R_mah=Rs, yaw_mah=core.yaw_of(Rs))
            pos = [np.sqrt(np.mean(core.segment_errors(sq, V, T, first=window)['hybrid'] ** 2))
                   for T in (5, 10)]
            print(f'| {name} | {mode} | {tilt:.2f} | {vr:.3f} | {pos[0]:.2f} | {pos[1]:.2f} |', flush=True)
