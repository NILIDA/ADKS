# -*- coding: utf-8 -*-
"""Проверка идеи: у мультикоптера горизонтальная часть показаний акселерометра (в осях тела)
пропорциональна горизонтальной скорости в осях тела:  a_b,xy ≈ c − k · v_b,xy  (сопротивление винтов).
Если это так, скорость можно получать физически и калибровать k прямо в полёте, пока есть ГНСС.

  python drag_check.py                      # полёты по умолчанию
  python drag_check.py --seqs MH_05_difficult V2_03_difficult px4_2d1573c5
Для каждого полёта: k и R² (подгонка по всему полёту), и ошибка оценки скорости, если k и смещение c
подогнаны ТОЛЬКО по первым --calib секундам (как перед потерей ГНСС), а применены ко всему остальному.
Сравнивать с «ноль»: RMSE при прогнозе v=0 (т.е. разброс скорости) и с ошибкой LSTM ≈ 0.3–0.4 м/с.
"""
import argparse
import numpy as np
import core

ap = argparse.ArgumentParser()
ap.add_argument('--data-root', default='euroc')
ap.add_argument('--seqs', nargs='+', default=['MH_01_easy', 'MH_04_difficult', 'V1_02_medium', 'V2_02_medium',
                                              'MH_05_difficult', 'V2_03_difficult', 'px4_9fa337d2', 'px4_2d1573c5',
                                              'uzh_indoor_forward_9'])
ap.add_argument('--calib', type=float, default=30.0, help='секунд для калибровки (начало полёта)')
ap.add_argument('--smooth', type=float, default=0.5, help='окно сглаживания, с')
a = ap.parse_args()


def smooth(x, n):
    if n <= 1:
        return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    y = (c[n:] - c[:-n]) / n
    return np.vstack([np.repeat(y[:1], n - 1, axis=0), y])


print(f'{"полёт":24s} {"k_x":>6s} {"k_y":>6s} {"R²x":>5s} {"R²y":>5s} | {"разброс v_x,v_y":>16s} | {"ошибка по калибровке за "+str(int(a.calib))+" с":>26s}')
for name in a.seqs:
    try:
        seq = core.load_sequence(a.data_root, name, 0.0, 'raw')
    except Exception as ex:
        print(f'{name:24s} не загрузился: {ex}'); continue
    n = max(1, int(a.smooth * core.FS))
    vb = np.einsum('nji,nj->ni', seq['R_gt'], seq['v_gt'])          # скорость в осях тела (по эталону)
    ab = seq['acc']
    vb_s, ab_s = smooth(vb, n), smooth(ab, n)
    out = []
    res = []
    for ax in (0, 1):
        A = np.column_stack([np.ones(len(vb_s)), vb_s[:, ax]])
        coef, *_ = np.linalg.lstsq(A, ab_s[:, ax], rcond=None)
        pred = A @ coef
        r2 = 1 - np.sum((ab_s[:, ax] - pred) ** 2) / np.sum((ab_s[:, ax] - ab_s[:, ax].mean()) ** 2)
        out.append((-coef[1], r2))
        m = int(a.calib * core.FS)
        coef_c, *_ = np.linalg.lstsq(A[:m], ab_s[:m, ax], rcond=None)
        c0, kk = coef_c[0], -coef_c[1]
        v_est = -(ab_s[m:, ax] - c0) / kk if abs(kk) > 1e-3 else np.zeros(len(ab_s) - m)
        res.append((np.sqrt(np.mean((v_est - vb_s[m:, ax]) ** 2)), np.sqrt(np.mean(vb_s[m:, ax] ** 2))))
    print(f'{name:24s} {out[0][0]:6.3f} {out[1][0]:6.3f} {out[0][1]:5.2f} {out[1][1]:5.2f} | '
          f'{np.std(vb_s[:,0]):7.2f} {np.std(vb_s[:,1]):7.2f}  | '
          f'x: {res[0][0]:5.2f} (ноль {res[0][1]:4.2f})  y: {res[1][0]:5.2f} (ноль {res[1][1]:4.2f})')
