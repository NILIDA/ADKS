# -*- coding: utf-8 -*-
"""Проверка новых датасетов ДО обучения: системы координат, гравитация, скорость, частота.
   python check_new.py"""
from pathlib import Path
import numpy as np
import core

print(f'{"полёт":26s} {"Гц":>5s} {"сек":>5s} {"g в мире x,y,z":>22s} {"v~dp/dt":>8s} {"vmax":>5s}  итог')
for d in sorted(p for p in Path('euroc').iterdir() if p.is_dir()):
    try:
        s = core.load_sequence('euroc', d.name, 0.0, 'raw')
        hz = 1 / np.median(np.diff(s['t']))
        g = np.einsum('nij,nj->ni', s['R_gt'], s['acc']).mean(0) - (s['v_gt'][-1] - s['v_gt'][0]) / (s['t'][-1] - s['t'][0])  # минус разгон за весь отрезок
        dv = np.gradient(s['p_gt'], s['t'], axis=0)
        verr = np.sqrt(np.mean((dv - s['v_gt']) ** 2))
        vmax = np.linalg.norm(s['v_gt'], axis=1).max()
        ok = abs(hz - core.FS) < 2 and abs(g[2] - core.G) < 0.6 and np.hypot(g[0], g[1]) < 0.6 and verr < 0.5
        print(f'{d.name:26s} {hz:5.0f} {s["N"]/core.FS:5.0f} {g[0]:7.2f}{g[1]:7.2f}{g[2]:7.2f} {verr:8.2f} {vmax:5.1f}  {"OK" if ok else "ПРОВЕРИТЬ"}')
    except Exception as e:
        print(f'{d.name:26s} ОШИБКА: {e}')
