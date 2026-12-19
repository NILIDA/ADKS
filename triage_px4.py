# -*- coding: utf-8 -*-
r"""Отбор сконвертированных логов PX4: что годится для обучения, что выбросить.

  python triage_px4.py --root D:\euroc_extra --copy-to euroc
Для каждой папки px4_* считает: длительность, максимальную и среднюю скорость, долю времени в движении,
невязку акселерометра (как check_frames.py) и наклон «GT против акселерометра».
Метка KEEP, если: длительность >= 90 с, vmax >= 2.5 м/с, доля движения (v>0.5 м/с) >= 30 %,
невязка <= 0.40 м/с², наклон (медиана) <= 2.5°. Пороги можно менять ключами.
С --copy-to копирует KEEP-папки (которых там ещё нет) в указанную папку (например, euroc).
"""
import argparse, glob, os, shutil
import numpy as np
from scipy.signal import savgol_filter
import check_frames as C

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--copy-to', default=None)
    ap.add_argument('--min-dur', type=float, default=90)
    ap.add_argument('--min-vmax', type=float, default=2.5)
    ap.add_argument('--min-moving', type=float, default=0.30)
    ap.add_argument('--max-resid', type=float, default=0.40)
    ap.add_argument('--max-tilt', type=float, default=2.5)
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.root, 'px4_*'))
                  if os.path.exists(os.path.join(d, 'mav0', 'imu0', 'data.csv')))
    print(f'найдено {len(dirs)} папок px4_*\n')
    print('| лог | с | vmax, м/с | vсред, м/с | в движении | невязка, м/с² | наклон мед., ° | вердикт |')
    print('|---|---|---|---|---|---|---|---|')
    kept = 0
    for d in dirs:
        name = os.path.basename(d)
        try:
            t, acc, p, rot = C.load(d)
            v = np.column_stack([savgol_filter(p[:, k], 81, 3, deriv=1, delta=0.005) for k in range(3)])
            sp = np.linalg.norm(v, axis=1)
            o = C.analyse(d)
            dur = t[-1] - t[0]
            vmax, vmean, mov = np.percentile(sp, 99), sp.mean(), (sp > 0.5).mean()
            res = o['base'] if o else float('nan')
            tilt = o['tilt_med'] if o else float('nan')
            why = []
            if dur < a.min_dur: why.append('короткий')
            if vmax < a.min_vmax: why.append('медленный')
            if mov < a.min_moving: why.append('мало движения')
            if not (res <= a.max_resid): why.append('невязка')
            if not (np.isnan(tilt) or tilt <= a.max_tilt): why.append('наклон')
            ok = not why
            kept += ok
            print(f'| {name} | {dur:.0f} | {vmax:.1f} | {vmean:.1f} | {100*mov:.0f} % | {res:.2f} | {tilt:.1f} | '
                  f'{"KEEP" if ok else "выбросить: " + ", ".join(why)} |')
            if ok and a.copy_to:
                dst = os.path.join(a.copy_to, name)
                if not os.path.exists(dst):
                    shutil.copytree(d, dst)
        except Exception as e:
            print(f'| {name} | ошибка: {e} |')
    print(f'\nKEEP: {kept} из {len(dirs)}' + (f' (скопированы в {a.copy_to})' if a.copy_to else ''))
