#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_data.py — проверка, что все полёты EuRoC читаются; печатает длительность и «сложность» (RMS скорости).
    python check_data.py                 # папка euroc
    python check_data.py --data-root D:\\data\\euroc
"""
import argparse, sys
import numpy as np
import core

ALL = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'MH_05_difficult',
       'V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'V2_01_easy', 'V2_02_medium', 'V2_03_difficult']

ap = argparse.ArgumentParser(); ap.add_argument('--data-root', default='euroc'); a = ap.parse_args()
bad = 0
print(f'{"полёт":18s} {"длит., с":>9s} {"отсчётов":>9s} {"RMS скорости, м/с":>18s} {"размах X/Y/Z, м":>20s}')
for n in ALL:
    try:
        s = core.load_sequence(a.data_root, n, 0.0, 'raw')
        sp = s['p_gt'].max(0) - s['p_gt'].min(0)
        print(f'{n:18s} {s["t"][-1]-s["t"][0]:9.0f} {s["N"]:9d} {np.sqrt((s["v_gt"]**2).sum(1).mean()):18.2f} {sp[0]:6.1f}/{sp[1]:.1f}/{sp[2]:.1f}')
    except Exception as e:
        bad += 1; print(f'{n:18s} ОШИБКА: {e}')
print('\nВсё читается, можно продолжать.' if not bad else f'\nНе прочитано полётов: {bad}. Проверьте имена папок и пути (euroc/<полёт>/mav0/imu0/...).')
sys.exit(1 if bad else 0)
