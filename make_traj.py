# -*- coding: utf-8 -*-
r"""
make_traj.py — траектории на плоскости при пропадании ГНСС (эталон и методы) + ошибка во времени.
Участок НЕ выбирается «красивым»: по умолчанию берётся пропадание, где ошибка Махони+LSTM ближе всего к её медиане.

  python make_traj.py --ckpt runs\D_reg_s1.pt runs\D_reg_s2.pt runs\D_reg_s3.pt runs\D_reg_s4.pt runs\D_reg_s5.pt --seq MH_05_difficult --bias 1000 --T 30 --out figs
  (можно задать --start-s 100 — конкретный момент начала пропадания, с)
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import core, ekf as E
import compare_methods as cm
from make_figures import C, NAME, INK, MUTED, GRID, MAIN

plt.rcParams['axes.unicode_minus'] = False


def latch_path(seq, pred, s, e, zp, zv, fk, W_s=3, yaw_win_s=20):
    """Путь Махони + LSTM БЕЗ EKF (та же логика, что cm.mahony_lstm_latch, но с траекторией)."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c, sn = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax, ay = c * pred[ks, 0] - sn * pred[ks, 1], sn * pred[ks, 0] + c * pred[ks, 1]
    bx, by = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx, by) > 0.2
    off = np.arctan2(np.sum((ax * by - ay * bx)[mv]), np.sum((ax * bx + ay * by)[mv])) if mv.any() else 0.0
    yaw = seq['yaw_mah'][k0:e + 1] + off
    cc, ss = np.cos(yaw), np.sin(yaw)
    vw = np.stack([cc * pred[k0:e + 1, 0] - ss * pred[k0:e + 1, 1], ss * pred[k0:e + 1, 0] + cc * pred[k0:e + 1, 1],
                   pred[k0:e + 1, 2]], 1)
    S = np.cumsum(vw * core.DT, axis=0)
    kw = fk[(fk >= s - int(W_s * core.FS)) & (fk <= s)]
    p0 = np.mean([zp[k] + (S[s - k0] - S[k - k0]) for k in kw], axis=0)
    return p0 + S[s - k0:e - k0 + 1] - S[s - k0]


def paths(seq, pred, s, e, snap, yoff, p0, v0, zp, zv, fk):
    """Пути (N×3) всех методов на отрезке [s, e]."""
    out = {}
    Rw = core.rot_z(np.full(e - s + 1, yoff)) @ seq['R_mah'][s:e + 1]
    a_w = np.einsum('nij,nj->ni', Rw, seq['acc'][s:e + 1]) - np.array([0, 0, core.G])
    v = v0 + np.cumsum(a_w[1:], axis=0) * core.DT
    out['mahony'] = np.vstack([p0, p0 + np.cumsum(v, axis=0) * core.DT])
    yaw = seq['yaw_mah'][s:e + 1] + yoff
    vw = np.einsum('nij,nj->ni', core.rot_z(yaw), pred[s:e + 1])
    out['mahony_lstm'] = latch_path(seq, pred, s, e, zp, zv, fk)
    f = snap.copy(); pe = [f.p.copy()]
    every = int(round(core.FS / 1.0))
    for k in range(s + 1, e + 1):
        f.predict(seq['gyro'][k], seq['acc'][k], cov=True)
        if (k - s) % every == 0:
            f.velocity_update(core.rot_z(np.array([f.yaw]))[0] @ pred[k], 0.5)
        pe.append(f.p.copy())
    out['ekf_lstm'] = np.array(pe)
    f = snap.copy(); pe = [f.p.copy()]
    for k in range(s + 1, e + 1):
        f.predict(seq['gyro'][k], seq['acc'][k], cov=False); pe.append(f.p.copy())
    out['ekf'] = np.array(pe)
    out['stay'] = np.tile(p0, (e - s + 1, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc'); ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--seq', default='MH_05_difficult'); ap.add_argument('--bias', type=float, default=1000.0)
    ap.add_argument('--T', type=int, default=30); ap.add_argument('--start-s', type=float)
    ap.add_argument('--out', default='figs')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pr = cm.Predictor(a.ckpt)
    seq = core.load_sequence(a.data_root, a.seq, a.bias, 'raw')
    pred = pr(seq)
    N, gt = seq['N'], seq['p_gt']
    rng = np.random.default_rng(1000)
    pn = rng.normal(0, cm.SIG_P, (N, 3)); vn = rng.normal(0, cm.SIG_V, (N, 3))
    gn = core.FS // cm.GNSS_HZ
    L = int(a.T * core.FS)
    starts = list(range(int(cm.WARMUP_S * core.FS), N - L, int(cm.STEP_S * core.FS)))
    f = E.ESKF(seq['R_mah'][0], gt[0] + pn[0], seq['v_gt'][0] + vn[0], core.DT, None)
    snaps, errs = {}, {}
    for k in range(N):
        f.predict(seq['gyro'][k], seq['acc'][k])
        if k % gn == 0: f.gnss_update(gt[k] + pn[k], seq['v_gt'][k] + vn[k], cm.SIG_P, cm.SIG_V)
        if k in starts: snaps[k] = f.copy()
    for s in starts:
        sn = snaps[s]; yoff = core.wrap(sn.yaw - seq['yaw_mah'][s])
        errs[s] = np.linalg.norm(cm.mahony_lstm_latch(seq, pred, s, s + L, gt + pn, seq['v_gt'] + vn, np.arange(0, N, gn)) - gt[s + L])
    if a.start_s is not None:
        s = min(starts, key=lambda k: abs(k / core.FS - a.start_s))
    else:
        med = np.median(list(errs.values()))
        s = min(starts, key=lambda k: abs(errs[k] - med))
    e = s + L; sn = snaps[s]
    yoff = core.wrap(sn.yaw - seq['yaw_mah'][s])
    P = paths(seq, pred, s, e, sn, yoff, sn.p.copy(), sn.v.copy(), gt + pn, seq['v_gt'] + vn, np.arange(0, N, gn))
    G = gt[s:e + 1]
    t = np.arange(e - s + 1) / core.FS
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={'width_ratios': [1.1, 1]})
    a0 = ax[0]
    a0.plot(G[:, 0], G[:, 1], color=INK, lw=3.2, label='Эталон (Vicon)', zorder=5)
    for m in ('mahony', 'ekf', 'stay', 'ekf_lstm', 'mahony_lstm'):
        if m == 'stay': a0.plot(*P[m][0, :2], 's', color=C[m], ms=11, label=NAME[m], mec=MUTED); continue
        a0.plot(P[m][:, 0], P[m][:, 1], color=C[m if m != 'mahony_lstm' else MAIN], lw=3 if m == 'mahony_lstm' else 2, label=NAME[m if m != 'mahony_lstm' else MAIN])
    a0.plot(G[0, 0], G[0, 1], 'o', color='white', mec=INK, ms=11, zorder=6); a0.text(G[0, 0], G[0, 1], '  старт (ГНСС пропал)', fontsize=10, va='bottom')
    a0.plot(G[-1, 0], G[-1, 1], '*', color=INK, ms=15, zorder=6)
    a0.set_aspect('equal', adjustable='datalim'); a0.set_xlabel('x, м'); a0.set_ylabel('y, м')
    a0.set_title(f'{a.seq.replace("_difficult","")}: пропадание ГНСС на {a.T} с (начало {s/core.FS:.0f} с)', loc='left', fontweight='bold', fontsize=13)
    a0.legend(frameon=False, fontsize=10, loc='best'); a0.grid(True, color=GRID)
    a1 = ax[1]
    for m in ('mahony', 'ekf', 'stay', 'ekf_lstm', 'mahony_lstm'):
        d = np.linalg.norm(P[m] - G, axis=1)
        mm = MAIN if m == 'mahony_lstm' else m
        a1.plot(t, d, color=C[mm], lw=3 if m == 'mahony_lstm' else 2, ls='--' if m == 'stay' else '-', label=f'{NAME[mm]}: {d[-1]:.1f} м')
    a1.set_yscale('log'); a1.set_xlabel('Время с момента пропадания, с'); a1.set_ylabel('Ошибка положения, м (лог.)')
    a1.set_title('Ошибка во времени', loc='left', fontweight='bold', fontsize=13)
    a1.legend(frameon=False, fontsize=10, loc='lower right'); a1.grid(True, color=GRID)
    for x in ax: x.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    name = f'12_траектория_{a.seq.split("_")[0]}_{a.T}с.png'
    fig.savefig(os.path.join(a.out, name), dpi=200); print('  ', name, '| участок: старт', s / core.FS, 'с')


if __name__ == '__main__':
    main()
