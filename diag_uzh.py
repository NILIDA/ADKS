# -*- coding: utf-8 -*-
"""Почему в UZH гравитация < 9.81: постоянное смещение, перегруз датчика или что-то другое.
   python diag_uzh.py"""
from pathlib import Path
import numpy as np
import core

print(f'{"полёт":24s} {"смещение x,y,z (оси тела)":>28s} {"ошибка до":>9s} {"после":>6s} {"max|a|":>7s} {"спокойн.|a|":>11s}')
for d in sorted(Path('euroc').glob('uzh*')):
    s = core.load_sequence('euroc', d.name, 0.0, 'raw')
    L = core.FS  # окна по 1 с
    A, y = [], []
    for i in range(0, s['N'] - L, L):
        R = s['R_gt'][i:i + L]
        fw = np.einsum('nij,nj->ni', R, s['acc'][i:i + L]).mean(0)
        y.append(fw - [0, 0, core.G] - (s['v_gt'][i + L] - s['v_gt'][i]))
        A.append(R.mean(0))
    A, y = np.concatenate(A), np.concatenate(y)
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    norm = np.linalg.norm(s['acc'], axis=1)
    quiet = min((norm[i:i + L].std(), norm[i:i + L].mean()) for i in range(0, s['N'] - L, L // 2))[1]
    rms = lambda e: np.sqrt(np.mean(e ** 2))
    print(f'{d.name:24s} {b[0]:9.2f}{b[1]:9.2f}{b[2]:9.2f} {rms(y):9.2f} {rms(y - A @ b):6.2f} {np.abs(s["acc"]).max():7.1f} {quiet:11.2f}')
