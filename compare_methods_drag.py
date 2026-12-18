#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_methods.py — сравнение методов навигации при ПРОПАДАНИИ ГНСС (таблица для главы 3).

Сценарий (как в реальном полёте при подавлении ГНСС):
  1. До момента t_s ГНСС работает (имитация: эталон EuRoC + шум; положение σ=1.5/1.5/2.5 м, скорость σ=0.1 м/с, 5 Гц).
     Решение по ГНСС ведёт 15-состоянный EKF (он же оценивает смещения гироскопа и акселерометра).
  2. С момента t_s ГНСС пропадает на T секунд (T = 10, 30, 60). Стартовое состояние (положение, скорость,
     курс) у ВСЕХ методов одинаково — «последнее решение» EKF. Эталон для старта НЕ используется.
  3. Ошибка положения измеряется в конце пропадания. Сегменты берутся с шагом 5 с, ГНСС-шум — несколько зёрен.

Методы:
  GNSS (сырые отсчёты)        — ошибка самого ГНСС-приёмника (то, что получается, пока ГНСС есть)
  EKF + ГНСС (ГНСС не пропадал) — потолок: фильтр с непрерывными ГНСС-поправками
  Чистая БИНС                 — интегрирование гироскопа + двойное интегрирование (без коррекции)
  Махони                      — Махони (гравитационная коррекция) + двойное интегрирование
  EKF (свободный ход)         — EKF с оценёнными смещениями, без ГНСС
  Махони + LSTM               — гибрид главы 3: положение = ∫ Rz(курс)·v_LSTM dt
  EKF + LSTM                  — EKF, в котором скорость LSTM используется как псевдо-измерение
  Контроль: «стоим на месте»  — удерживаем последнее решение (нулевая скорость)

Запуск:
    python compare_methods.py --ckpt f1.pt --out res_compare
Если установлен torch — LSTM считается через PyTorch, иначе через lstm_numpy.py (результат тот же).
"""
import argparse, csv, itertools, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import core
import ekf as E

HORIZONS = (10, 30, 60)
WARMUP_S = 20.0          # минимум ГНСС-работы до пропадания (сходимость смещений EKF)
STEP_S = 5.0
GNSS_HZ = 5
SIG_P = np.array([1.5, 1.5, 2.5])
SIG_V = 0.1

METHODS = [
    ('gnss_raw', 'GNSS (сырые отсчёты приёмника)'),
    ('ekf_gnss', 'EKF + GNSS (ГНСС доступен)'),
    ('pure_ins', 'Чистая БИНС'),
    ('mahony', 'Махони + двойное интегрирование'),
    ('ekf', 'EKF (без ГНСС)'),
    ('mahony_lstm', 'Махони + LSTM'),
    ('mahony_lstm_gnss', 'Махони + LSTM (старт только по ГНСС, без EKF)'),
    ('ekf_lstm', 'EKF + LSTM'),
    ('stay', 'Контроль: «стоим на месте»'),
]


# ------------------------------------------------------------------ LSTM
class Predictor:
    def __init__(self, ckpts):
        self.ckpts = ckpts
        try:
            import torch  # noqa
            from model import load_checkpoint, predict_sequence
            self.models = [load_checkpoint(c, 'cpu') for c in ckpts]
            self.fn = lambda seq: sum(predict_sequence(m, mu, sd, seq, cfg['window']) for m, mu, sd, cfg in self.models) / len(self.models)
            self.backend = 'torch'
        except Exception:
            import lstm_numpy as L
            self.models = [L.load_checkpoint_np(c) for c in ckpts]
            self.fn = lambda seq: sum(L.predict_sequence_np(m, seq) for m in self.models) / len(self.models)
            self.backend = 'numpy'

    def __call__(self, seq):
        return self.fn(seq)


# ------------------------------------------------------------------ ядро эксперимента
def propagate_inertial(seq, s, e, R0, p0, v0, gyro_only):
    """Чистая БИНС: гироскоп (без коррекции) -> ориентация, затем двойное интегрирование ускорения."""
    q = E.R_to_q(R0)
    p, v = p0.copy(), v0.copy()
    for k in range(s + 1, e + 1):
        q = E.q_mul(q, E.q_exp(seq['gyro'][k] * core.DT))
        q /= np.linalg.norm(q)
        a = E.q_to_R(q) @ seq['acc'][k] - E.GRAV
        v = v + a * core.DT
        p = p + v * core.DT
    return p


def mahony_double(seq, s, e, yaw_off, p0, v0):
    Rw = core.rot_z(np.full(e - s + 1, yaw_off)) @ seq['R_mah'][s:e + 1]
    a_w = np.einsum('nij,nj->ni', Rw, seq['acc'][s:e + 1]) - np.array([0, 0, core.G])
    v = v0 + np.cumsum(a_w[1:], axis=0) * core.DT
    p = p0 + np.cumsum(v, axis=0) * core.DT
    return p[-1]


def mahony_lstm(seq, pred, s, e, yaw_off, p0):
    yaw = seq['yaw_mah'][s:e + 1] + yaw_off
    v_w = np.einsum('nij,nj->ni', core.rot_z(yaw), pred[s:e + 1])
    return p0 + np.sum(v_w[1:], axis=0) * core.DT


def mahony_lstm_latch(seq, pred, s, e, zp, zv, fk, W_s=3, yaw_win_s=20):
    """Махони + LSTM БЕЗ EKF: «запоминание» состояния в момент пропадания ГНСС (s).
    Курс: сдвиг курса Махони находится по скорости ГНСС за последние yaw_win_s секунд (метод наименьших квадратов, 2D).
    Положение: среднее последних W_s секунд отсчётов ГНСС, каждый отсчёт сносится к моменту s по скорости LSTM."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c, sn = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax, ay = c * pred[ks, 0] - sn * pred[ks, 1], sn * pred[ks, 0] + c * pred[ks, 1]
    bx, by = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx, by) > 0.2
    off = np.arctan2(np.sum((ax * by - ay * bx)[mv]), np.sum((ax * bx + ay * by)[mv])) if mv.any() else 0.0
    yaw = seq['yaw_mah'][k0:e + 1] + off
    cc, ss = np.cos(yaw), np.sin(yaw)
    vw = np.stack([cc * pred[k0:e + 1, 0] - ss * pred[k0:e + 1, 1],
                   ss * pred[k0:e + 1, 0] + cc * pred[k0:e + 1, 1], pred[k0:e + 1, 2]], 1)
    S = np.cumsum(vw * core.DT, axis=0)
    kw = fk[(fk >= s - int(W_s * core.FS)) & (fk <= s)]
    p0 = np.mean([zp[k] + (S[s - k0] - S[k - k0]) for k in kw], axis=0)
    return p0 + S[e - k0] - S[s - k0]



def mahony_lstm_drag(seq, pred, s, e, zp, zv, fk, W_cal=20.0, infl=1.5, n_sm=50, kmin=0.05, W_s=3, yaw_win_s=20):
    """Скорость в осях тела по оси x,y: v_d = -(a_b - c)/k  (a_b: акселерометр, сглаженный за n_sm отсчётов, причинно).
    c, k подгоняются МНК за последние W_cal с ГНСС (скорость ГНСС переведена в оси тела).
    Слияние с LSTM по каждой оси: w = s_L^2 / (s_L^2 + (infl*s_D)^2), где s_L, s_D - ошибки LSTM и физ. оценки
    относительно ГНСС в окне калибровки. Ось z остаётся от LSTM."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c_, sn_ = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax_, ay_ = c_ * pred[ks, 0] - sn_ * pred[ks, 1], sn_ * pred[ks, 0] + c_ * pred[ks, 1]
    bx_, by_ = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx_, by_) > 0.2
    off = np.arctan2(np.sum((ax_ * by_ - ay_ * bx_)[mv]), np.sum((ax_ * bx_ + ay_ * by_)[mv])) if mv.any() else 0.0
    p0 = mahony_lstm_latch(seq, pred, s, s, zp, zv, fk)
    i0 = max(0, s - int(W_cal * core.FS) - n_sm)
    acc = seq['acc'][i0:e + 1]
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(acc, axis=0)])
    a_s = np.empty_like(acc)
    for j in range(len(acc)):
        lo = max(0, j + 1 - n_sm)
        a_s[j] = (cs[j + 1] - cs[lo]) / (j + 1 - lo)
    Rz = core.rot_z(np.full(e - i0 + 1, off))
    Rbw = Rz @ seq['R_mah'][i0:e + 1]
    yaw = seq['yaw_mah'][i0:e + 1] + off
    cc, ss = np.cos(yaw), np.sin(yaw)
    pl = pred[i0:e + 1]
    vw_l = np.stack([cc * pl[:, 0] - ss * pl[:, 1], ss * pl[:, 0] + cc * pl[:, 1], pl[:, 2]], 1)
    vb_l = np.einsum('nji,nj->ni', Rbw, vw_l)                      # LSTM в осях тела
    kc = fk[(fk >= s - int(W_cal * core.FS)) & (fk <= s)] - i0
    kc = kc[kc >= 0]
    vb_g = np.einsum('nji,nj->ni', Rbw[kc], zv[kc + i0])           # ГНСС в осях тела
    wts = np.zeros(2); cc_, kk_ = np.zeros(2), np.ones(2)
    if len(kc) >= 20:
        for ax in (0, 1):
            A = np.column_stack([np.ones(len(kc)), vb_g[:, ax]])
            coef, *_ = np.linalg.lstsq(A, a_s[kc, ax], rcond=None)
            k_ = -coef[1]
            if k_ < kmin:
                continue
            vd = -(a_s[kc, ax] - coef[0]) / k_
            sD = np.sqrt(np.mean((vd - vb_g[:, ax]) ** 2)) * infl
            sL = np.sqrt(np.mean((vb_l[kc, ax] - vb_g[:, ax]) ** 2))
            wts[ax] = sL ** 2 / (sL ** 2 + sD ** 2 + 1e-9)
            cc_[ax], kk_[ax] = coef[0], k_
    o = s - i0 + 1
    vb = vb_l[o:].copy()
    for ax in (0, 1):
        if wts[ax] > 0:
            vd = -(a_s[o:, ax] - cc_[ax]) / kk_[ax]
            vb[:, ax] = wts[ax] * vd + (1 - wts[ax]) * vb[:, ax]
    vw = np.einsum('nij,nj->ni', Rbw[o:], vb)
    return p0 + vw.sum(axis=0) * core.DT


def ekf_outage(seq, pred, s, e, snap, use_lstm, upd_hz, sig_lstm):
    f = snap.copy()
    every = int(round(core.FS / upd_hz))
    for k in range(s + 1, e + 1):
        f.predict(seq['gyro'][k], seq['acc'][k], cov=use_lstm)
        if use_lstm and (k - s) % every == 0:
            z = core.rot_z(np.array([f.yaw]))[0] @ pred[k]
            f.velocity_update(z, sig_lstm)
    return f.p


def run_case(args):
    (data_root, name, bias, acc_mode, ckpts, seeds, lstm_cfgs, ekf_params, holds) = args
    pr = Predictor(ckpts)
    print(f'[{name}, {bias:g} °/ч, {acc_mode}] LSTM считается через: {pr.backend}', flush=True)
    seq = core.load_sequence(data_root, name, bias, acc_mode)
    pred = pr(seq)
    # LSTM запускается реже: скорость держится постоянной между запусками (причинно: берётся последний запуск)
    pred_hold = {}
    for hz in holds:
        ev = max(1, int(round(core.FS / hz)))
        pred_hold[hz] = pred[(np.arange(seq['N']) // ev) * ev]
    ends = np.arange(core.WINDOW - 1, seq['N'])
    vrmse = float(np.sqrt(((pred[ends] - seq['v_local'][ends]) ** 2).mean()))
    N = seq['N']
    gt = seq['p_gt']
    s0 = int(WARMUP_S * core.FS)
    starts_by_T = {T: list(range(s0, N - int(T * core.FS), int(STEP_S * core.FS))) for T in HORIZONS}
    need = sorted({s for v in starts_by_T.values() for s in v})
    rows = []
    gn_every = core.FS // GNSS_HZ
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        pn = rng.normal(0, SIG_P, (N, 3))      # шум ГНСС для каждого отсчёта (используются кратные gn_every)
        vn = rng.normal(0, SIG_V, (N, 3))
        f = E.ESKF(seq['R_mah'][0], gt[0] + pn[0], seq['v_gt'][0] + vn[0], core.DT, ekf_params)
        snaps, yaw_ekf, p_aided = {}, {}, {}
        fk_all = np.arange(0, N, gn_every)
        for k in range(N):
            f.predict(seq['gyro'][k], seq['acc'][k])
            if k % gn_every == 0:
                f.gnss_update(gt[k] + pn[k], seq['v_gt'][k] + vn[k], SIG_P, SIG_V)
            if k in need:
                snaps[k] = f.copy()
            p_aided[k] = f.p.copy()
        for T in HORIZONS:
            L = int(T * core.FS)
            for s in starts_by_T[T]:
                e = s + L
                sn = snaps[s]
                R0, p0, v0, yaw0 = sn.R, sn.p.copy(), sn.v.copy(), sn.yaw
                yoff = core.wrap(yaw0 - seq['yaw_mah'][s])
                err = lambda p: float(np.linalg.norm(p - gt[e]))
                res = {
                    'gnss_raw': float(np.linalg.norm(pn[e - e % gn_every])),
                    'ekf_gnss': err(p_aided[e]),
                    'pure_ins': err(propagate_inertial(seq, s, e, R0, p0, v0, True)),
                    'mahony': err(mahony_double(seq, s, e, yoff, p0, v0)),
                    'ekf': err(ekf_outage(seq, pred, s, e, sn, False, 1, 1)),
                    'mahony_lstm_gnss': err(mahony_lstm_latch(seq, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all)),
                    'mahony_lstm': err(mahony_lstm(seq, pred, s, e, yoff, p0)),
                    'stay': err(p0),
                }
                for wc in (20.0, 40.0):
                    res['drag|%g' % wc] = err(mahony_lstm_drag(seq, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all, W_cal=wc))
                for hz in holds:
                    res['mahony_lstm_hold|%g' % hz] = err(mahony_lstm_latch(seq, pred_hold[hz], s, e, gt + pn, seq['v_gt'] + vn, fk_all))
                for (hz, sg) in lstm_cfgs:
                    res['ekf_lstm|%g|%g' % (hz, sg)] = err(ekf_outage(seq, pred, s, e, sn, True, hz, sg))
                for m, v in res.items():
                    rows.append(dict(seq=name, bias_dph=bias, acc_mode=acc_mode, seed=seed, horizon_s=T,
                                     start_s=round(s / core.FS, 1), method=m, err_m=v, vel_rmse=vrmse))
    return rows


# ------------------------------------------------------------------ отчёт
def rms(x):
    x = np.asarray(x)
    return float(np.sqrt((x ** 2).mean()))


def build_tables(rows, main_cfg, bias_list, acc_mode):
    names = dict(METHODS)
    key_main = 'ekf_lstm|%g|%g' % main_cfg
    sel = [r for r in rows if r['acc_mode'] == acc_mode]

    def cell(method, bias, T, stat=rms):
        k = key_main if method == 'ekf_lstm' else method
        v = [r['err_m'] for r in sel if r['method'] == k and r['bias_dph'] == bias and r['horizon_s'] == T]
        return stat(v) if v else float('nan')

    md = []
    for bias in bias_list:
        md.append(f'\n**Смещение гироскопа {bias:g} °/ч, акселерометр: {acc_mode}** — RMSE ошибки положения (м) в конце пропадания ГНСС\n')
        md.append('| Метод | 10 с | 30 с | 60 с |')
        md.append('|---|---|---|---|')
        for k, lab in METHODS:
            md.append(f'| {lab} | ' + ' | '.join(f'{cell(k, bias, T):.2f}' for T in HORIZONS) + ' |')
    return '\n'.join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--ckpt', nargs='+', default=['vel_lstm.pt'])
    ap.add_argument('--out', default='res_compare')
    ap.add_argument('--seqs', nargs='+', default=core.SEQ_TEST, help='полёты, на которых LSTM НЕ обучалась')
    ap.add_argument('--biases', type=float, nargs='+', default=[0.0, 500.0, 1000.0, 2000.0, 3000.0])
    ap.add_argument('--acc-modes', nargs='+', default=['raw', 'clean'])
    ap.add_argument('--seeds', type=int, default=5, help='число зёрен ГНСС-шума (Монте-Карло)')
    ap.add_argument('--sig-lstm', type=float, default=0.5, help='σ скорости LSTM как измерения EKF, м/с')
    ap.add_argument('--lstm-rate', type=float, default=1.0, help='частота коррекций от LSTM, Гц')
    ap.add_argument('--hold-hz', type=float, nargs='*', default=[10.0, 2.0, 1.0],
                    help='частоты запуска LSTM (Гц) для варианта Махони+LSTM «LSTM считается редко»')
    ap.add_argument('--sweep', action='store_true', help='чувствительность EKF+LSTM к (частота, σ)')
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args()

    main_cfg = (a.lstm_rate, a.sig_lstm)
    cfgs = [main_cfg]
    if a.sweep:
        cfgs = sorted(set(cfgs) | set(itertools.product([1.0, 2.0, 5.0], [0.3, 0.5, 1.0, 2.0])))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.data_root, n, b, m, a.ckpt, list(range(a.seeds)), cfgs, None, a.hold_hz)
            for n in a.seqs for m in a.acc_modes for b in a.biases]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(run_case, jobs), 1):
            rows += r
            print(f'[{i}/{len(jobs)}] готово, {time.time()-t0:.0f} с', flush=True)
    with open(out / 'results_raw.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    md = [f'# Сравнение методов при пропадании ГНСС\n\nПолёты: {", ".join(a.seqs)}; зёрен ГНСС-шума: {a.seeds}; '
          f'LSTM как измерение EKF: {main_cfg[0]:g} Гц, σ={main_cfg[1]:g} м/с.']
    for m in a.acc_modes:
        md.append(build_tables(rows, main_cfg, a.biases, m))
    (out / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
