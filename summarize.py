#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize.py — разбор результатов compare_methods.py (читает <папка>\\results_raw.csv).

    python summarize.py res_final_reg --bias 1000          # таблицы по каждому полёту отдельно + «доля побед над стоянкой»
    python summarize.py res_val_sweep --sweep              # перебор частоты и σ коррекции EKF+LSTM; печатает лучшую пару
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = {'gnss_raw': 'GNSS (сырые отсчёты)', 'ekf_gnss': 'EKF + GNSS', 'pure_ins': 'Чистая БИНС',
         'mahony': 'Махони + дв. интегр.', 'ekf': 'EKF (без ГНСС)', 'mahony_lstm': 'Махони + LSTM',
         'mahony_lstm_gnss': 'Махони + LSTM (старт по ГНСС)', 'stay': 'Стоим на месте'}
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))

ap = argparse.ArgumentParser()
ap.add_argument('folder')
ap.add_argument('--bias', type=float, default=1000.0)
ap.add_argument('--acc-mode', default='raw')
ap.add_argument('--sweep', action='store_true')
a = ap.parse_args()
d = pd.read_csv(Path(a.folder) / 'results_raw.csv')
d = d[(d.acc_mode == a.acc_mode) & (d.bias_dph == a.bias)]
H = sorted(d.horizon_s.unique())

if a.sweep:
    s = d[d.method.str.startswith('ekf_lstm')]
    t = s.groupby(['method', 'horizon_s']).err_m.apply(rms).unstack()
    t['среднее'] = t.mean(1)
    t = t.sort_values('среднее')
    t.index = [m.replace('ekf_lstm|', '').replace('|', ' Гц, σ=') for m in t.index]
    print(f'EKF + LSTM, RMSE положения (м), смещение гироскопа {a.bias:g} °/ч, полёты: {", ".join(sorted(d.seq.unique()))}')
    print((t.round(2)).to_string())
    hz, sg = t.index[0].split(' Гц, σ=')
    print(f'\nЛучшая пара по среднему RMSE: частота {hz} Гц, σ={sg} м/с')
    print(f'Добавьте к итоговой команде compare_methods.py:  --lstm-rate {hz} --sig-lstm {sg}')
else:
    main_ekf = [m for m in d.method.unique() if m.startswith('ekf_lstm')][0]
    d = d.assign(method=d.method.replace({main_ekf: 'ekf_lstm'}))
    order = ['gnss_raw', 'ekf_gnss', 'pure_ins', 'mahony', 'ekf', 'mahony_lstm', 'mahony_lstm_gnss', 'ekf_lstm', 'stay']
    NAMES['ekf_lstm'] = 'EKF + LSTM'
    for seq in sorted(d.seq.unique()) + ['ВСЕ ПОЛЁТЫ']:
        x = d if seq == 'ВСЕ ПОЛЁТЫ' else d[d.seq == seq]
        print(f'\n=== {seq} (смещение гироскопа {a.bias:g} °/ч): RMSE положения, м ===')
        print(f'{"метод":34s}' + ''.join(f'{h:>8d} с' for h in H))
        for m in order:
            if (x.method == m).any():
                print(f'{NAMES[m]:34s}' + ''.join(f'{rms(x[(x.method == m) & (x.horizon_s == h)].err_m):10.2f}' for h in H))
    print('\n=== Доля сегментов (%), где метод лучше «стоим на месте» — по всем полётам ===')
    print(f'{"метод":34s}' + ''.join(f'{h:>8d} с' for h in H))
    for m in ['mahony_lstm', 'mahony_lstm_gnss', 'ekf_lstm', 'ekf']:
        row = []
        for h in H:
            p = d[d.horizon_s == h].pivot_table(index=['seq', 'seed', 'start_s'], columns='method', values='err_m')
            row.append(100 * float((p[m] < p['stay']).mean()))
        print(f'{NAMES[m]:34s}' + ''.join(f'{v:10.0f}' for v in row))
