# -*- coding: utf-8 -*-
"""Экономная компенсация: можно ли сохранить выигрыш по наклону, сильно снизив нагрузку на LSTM?

Режимы (все с адаптивным Kp, кроме mahony):
  mahony       обычный Махони
  gate         + адаптивный Kp (LSTM 2 раза/с, нужна только для положения)
  fixed@R      компенсация ВСЕГДА, LSTM R раз/с (идея 1: реже запускать сеть)
  trig2Гц@A    то же, но сеть ВСЕГДА 2 раза/с (нагрузка как у основного режима), компенсация по триггеру
  speed2Гц@V   сеть ВСЕГДА 2 раза/с; компенсация включается, когда скорость по сети выше V м/с (быстрый полёт)
  trig@A       LSTM обычно 2 раза/с без компенсации; если по ДАТЧИКАМ видно манёвр
               (акселерометр расходится с наклоном фильтра больше A градусов), сеть на время манёвра
               запускается 10 раз/с и включается компенсация (идея 2: включать по триггеру из IMU)

python closed_loop_eff.py --ckpt runs\\D_reg_s2.pt --seqs MH_05_difficult V2_03_difficult
python closed_loop_eff.py --ckpt runs\\multi_s1.pt runs\\multi_s2.pt runs\\multi_s3.pt --seqs uzh_outdoor_forward_5 uzh_indoor_forward_9 px4_2d1573c5
"""
import argparse
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation as R
import core
from closed_loop import rot, tilt_deg


def run_eff(seq, predict, window, mode, rate_fast=10, rate_base=2, tau=0.5, sigma=1.0, thr=6.0,
            hold_s=1.0, smooth_s=0.3, kp=0.5, vthr=4.0):
    mf = core.Mahony(core.DT, kp, 0.01)
    mf.init(seq['acc'][0], yaw0=float(seq['yaw_gt'][0]))
    n, L = seq['N'], int(tau * core.FS)
    every_fast, every_base = core.FS // rate_fast, core.FS // rate_base
    Rs, V = np.zeros((n, 3, 3)), np.zeros((n, 3))
    feats = deque(maxlen=window)
    f_w, vel, dis = deque(maxlen=L), deque(maxlen=L + 1), deque(maxlen=max(1, int(smooth_s * core.FS)))
    v, have_v, Rm = np.zeros(3), False, rot(mf.q)
    fast_until, fast_age, n_fast, calls = -1, 0, 0, 0
    for k in range(n):
        gyro, acc = seq['gyro'][k], seq['acc'][k]
        f_w.append(Rm @ acc)
        # расхождение направления акселерометра и «гравитации» фильтра, град (только датчики + состояние фильтра)
        na = np.linalg.norm(acc)
        dis.append(np.degrees(np.arccos(np.clip(acc @ Rm[2] / na, -1, 1))) if na > 1e-6 else 0.0)
        if mode == 'fixed':
            fast = True
        elif mode == 'trig':
            if np.mean(dis) > thr:
                fast_until = k + int(hold_s * core.FS)
            fast = k <= fast_until
        elif mode == 'speed':          # быстрый полёт: скорость по сети (она и так считается) выше порога
            if have_v and np.linalg.norm(v) > vthr:
                fast_until = k + int(hold_s * core.FS)
            fast = k <= fast_until
        else:
            fast = False
        fast_age = fast_age + 1 if fast else 0
        n_fast += fast
        meas = acc
        if mode in ('fixed', 'trig', 'speed') and len(vel) == L + 1 and (mode == 'fixed' or fast_age >= L):
            meas = Rm.T @ (np.mean(f_w, axis=0) - (vel[-1] - vel[0]) / tau)
        gain = 1.0 if mode == 'mahony' else np.exp(-((np.linalg.norm(meas) - core.G) / sigma) ** 2)
        mf.kp, mf.ki = kp * gain, 0.01 * gain
        mf.update(gyro, meas)
        Rm = rot(mf.q)
        Rs[k] = Rm
        feats.append(core.features_step(gyro, acc, Rm))
        if len(feats) == window and k % (every_fast if fast else every_base) == 0:
            v, have_v = predict(np.asarray(feats)), True
            calls += 1
        V[k] = v
        if have_v:
            vel.append(core.rot_z(np.array([core.yaw_of(Rm[None])[0]]))[0] @ v)
    secs = (n - window) / core.FS
    return Rs, V, dict(calls_per_s=calls / secs, frac_fast=n_fast / n)


def load_any(ckpts):
    """torch, если есть, иначе numpy. Возвращает predict(feats), window, МФЛОП на один запуск всех моделей."""
    try:
        import torch
        from model import load_checkpoint
        ms = [load_checkpoint(c) for c in ckpts]

        @torch.no_grad()
        def predict(f):
            return np.mean([m(torch.from_numpy(((f - mu) / sd).astype(np.float32)[None]))[0].numpy() for m, mu, sd, _ in ms], axis=0)
        cfgs = [m[3] for m in ms]
    except ImportError:
        import lstm_numpy as L
        cks = [L.load_checkpoint_np(c) for c in ckpts]

        def predict(f):
            return np.mean([L.forward(c, ((f - c['mean']) / c['std'])[None].astype(np.float32))[0] for c in cks], axis=0)
        cfgs = [c['cfg'] for c in cks]
    mflop = 0.0
    for c in cfgs:
        H, nl, steps = c.get('hidden', 32), c.get('layers', 1), c['window'] // c['pool']
        per_step = 2 * 4 * H * (15 + H) + (nl - 1) * 2 * 4 * H * (2 * H)
        mflop += steps * per_step / 1e6
    return predict, cfgs[0]['window'], mflop


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc'); ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--seqs', nargs='+', default=['MH_05_difficult', 'V2_03_difficult'])
    ap.add_argument('--bias', type=float, default=0.0, help='смещение гироскопа, °/ч')
    ap.add_argument('--rates', type=int, nargs='+', default=[10, 5, 2], help='частоты сети для fixed, раз/с')
    ap.add_argument('--thr', type=float, nargs='+', default=[3.0, 6.0, 10.0], help='пороги триггера, град')
    ap.add_argument('--vthr', type=float, nargs='+', default=[3.0, 4.0, 5.0], help='пороги скорости для speed2Гц, м/с')
    a = ap.parse_args()
    predict, window, mflop = load_any(a.ckpt)
    variants = [('mahony', {}), ('gate', {})] + \
               [(f'fixed@{r}Гц', dict(mode='fixed', rate_fast=r, tau=0.5 if r >= 5 else 1.0)) for r in a.rates] + \
               [(f'trig@{t:g}°', dict(mode='trig', thr=t)) for t in a.thr] + \
               [(f'trig2Гц@{t:g}°', dict(mode='trig', thr=t, rate_fast=2, tau=1.0)) for t in a.thr] + \
               [(f'speed2Гц@{t:g}м/с', dict(mode='speed', vthr=t, rate_fast=2, tau=1.0)) for t in a.vthr]
    print(f'Нагрузка = запусков сети в секунду × {mflop:.3f} МФЛОП + 0,02 (Махони). Критерий проекта: до 1 МФЛОП/с.\n')
    print('| полёт | режим | наклон, град | скорость, м/с | путь 5 с, м | путь 10 с, м | сеть, раз/с | нагрузка, МФЛОП/с | доля быстрого режима |')
    print('|---|---|---|---|---|---|---|---|---|')
    for name in a.seqs:
        seq = core.load_sequence(a.data_root, name, a.bias, 'raw')
        for label, kw in variants:
            Rs, V, st = run_eff(seq, predict, window, kw.pop('mode', label.split('@')[0]), **kw)
            tilt = np.sqrt(np.mean(tilt_deg(Rs, seq['R_gt'])[window:] ** 2))
            vr = np.sqrt(np.mean((V[window:] - seq['v_local'][window:]) ** 2))
            sq = dict(seq, R_mah=Rs, yaw_mah=core.yaw_of(Rs))
            pos = [np.sqrt(np.mean(core.segment_errors(sq, V, T, first=window)['hybrid'] ** 2)) for T in (5, 10)]
            fr = '' if not label.startswith(('fixed', 'trig', 'speed')) else f"{100 * st['frac_fast']:.0f} %"
            print(f"| {name} | {label} | {tilt:.2f} | {vr:.3f} | {pos[0]:.2f} | {pos[1]:.2f} | {st['calls_per_s']:.1f} | "
                  f"{st['calls_per_s'] * mflop + 0.02:.2f} | {fr} |", flush=True)
