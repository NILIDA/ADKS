# -*- coding: utf-8 -*-
"""Сверка C-библиотеки с эталонной Python-реализацией (closed_loop.py + lstm_numpy.py).
   python verify.py                       — синтетический полёт, без данных
   python verify.py --seq MH_05_difficult — настоящий полёт из euroc\\
Сравниваются кватернион, скорость и положение по всем 4 режимам (0..3)."""
import argparse, subprocess, sys, os
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, '..')
import core, closed_loop as CL, lstm_numpy as L

MODES = {0: 'mahony', 1: 'lstm', 2: 'gate', 3: 'lstm_gate'}


def synthetic(n=6000, seed=0):
    """Гладкий случайный манёвр: наклоны, вращение по курсу, ускорения до ~4 м/с^2."""
    rng = np.random.default_rng(seed); t = np.arange(n) / core.FS
    def smooth(amp, k=6):
        return sum(rng.uniform(.3, 1) * amp / k * np.sin(2 * np.pi * rng.uniform(.05, .6) * t + rng.uniform(0, 6.3)) for _ in range(k))
    roll, pitch, yaw = smooth(.5), smooth(.5), np.cumsum(smooth(1.0)) / core.FS
    Rg = R.from_euler('ZYX', np.stack([yaw, pitch, roll], 1)).as_matrix()
    w_b = np.stack([np.gradient(np.unwrap(a), t) for a in (roll, pitch, yaw)], 1) * 0   # заменим ниже точным
    q = R.from_matrix(Rg); gyro = (q[:-1].inv() * q[1:]).as_rotvec() * core.FS
    gyro = np.vstack([gyro, gyro[-1]]) + rng.normal(0, .01, (n, 3))
    a_w = np.stack([smooth(4), smooth(4), smooth(1.5)], 1)
    acc = np.einsum('nji,nj->ni', Rg, a_w + [0, 0, core.G]) + rng.normal(0, .1, (n, 3))
    return dict(N=n, gyro=gyro, acc=acc, yaw_gt=yaw)


def numpy_predictor(ck):
    def predict(feats):
        return L.forward(ck, ((np.asarray(feats) - ck['mean']) / ck['std'])[None].astype(np.float32))[0]
    return predict


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='../runs/D_reg_s2.pt'); ap.add_argument('--seq'); ap.add_argument('--data-root', default='../euroc')
    a = ap.parse_args()
    ck = L.load_checkpoint_np(a.ckpt)
    seq = core.load_sequence(a.data_root, a.seq, 0.0, 'raw') if a.seq else synthetic()
    np.savetxt('in.csv', np.hstack([seq['gyro'], seq['acc']]), delimiter=',', fmt='%.9g')
    exe = './insnn_cli' + ('.exe' if os.name == 'nt' else '')
    print(f'сверка по {seq["N"]} отсчётам ({seq["N"] / core.FS:.0f} с); эталон: closed_loop.py + lstm_numpy.py\n')
    print(f'{"режим":10s} {"наклон макс,°":>14s} {"курс макс,°":>12s} {"скорость макс,м/с":>18s} {"положение макс,м":>17s}')
    ok = True
    for m, name in MODES.items():
        yaw0 = float(seq['yaw_gt'][0])
        subprocess.run([exe, 'in.csv', 'out.csv', str(m), repr(yaw0)], check=True)
        c = np.loadtxt('out.csv', delimiter=',', skiprows=1)
        Rs, V = CL.run(seq, name, numpy_predictor(ck), ck['cfg']['window'])
        Rc = R.from_quat(c[:, [2, 3, 4, 1]]).as_matrix()
        tilt = np.degrees(np.arccos(np.clip(np.sum(Rs[:, 2] * Rc[:, 2], 1), -1, 1))).max()
        yaw = np.degrees(np.abs(np.angle(np.exp(1j * (core.yaw_of(Rs) - core.yaw_of(Rc)))))).max()
        w = ck['cfg']['window']
        dv = np.abs(c[w:, 5:8] - V[w:]).max()
        vw = np.einsum('nij,nj->ni', core.rot_z(core.yaw_of(Rs)), V)
        P = np.cumsum(vw[w:], 0) / core.FS
        dp = np.abs((c[w:, 8:11] - c[w - 1, 8:11]) - P).max()
        good = tilt < 0.05 and yaw < 0.05 and dv < 5e-3 and dp < 5e-2
        ok &= good
        print(f'{name:10s} {tilt:14.5f} {yaw:12.5f} {dv:18.6f} {dp:17.5f}  {"OK" if good else "РАСХОЖДЕНИЕ"}')
    print('\nИТОГ:', 'C-реализация совпадает с Python' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    sys.exit(0 if ok else 1)
