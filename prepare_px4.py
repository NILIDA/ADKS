# -*- coding: utf-8 -*-
r"""Всё одним запуском: .ulg -> CSV -> формат EuRoC -> отбор годных -> копирование в euroc.

  python prepare_px4.py --ulg-dir D:\px4_ulg

Шаги (каждый можно перезапускать, готовое пропускается):
  1. каждый .ulg превращается в 3 CSV (sensor_combined, vehicle_local_position, vehicle_attitude) в --csv-dir;
  2. твой convert_px4.py переводит их в папки px4_<id> в формате EuRoC в --out-base;
  3. triage_px4.py отбирает годные (KEEP) и копирует их в --euroc (например, euroc).
Нужны рядом: convert_px4.py, check_frames.py, triage_px4.py. Пакеты: pip install pyulog
"""
import argparse, glob, os, shutil, subprocess, sys

TOPICS = 'sensor_combined,vehicle_local_position,vehicle_attitude'

def ulg_to_csv(ulg, csv_dir):
    base = os.path.splitext(os.path.basename(ulg))[0]
    if os.path.exists(os.path.join(csv_dir, f'{base}_sensor_combined_0.csv')):
        return 'есть'
    exe = shutil.which('ulog2csv') or os.path.join(os.path.dirname(sys.executable), 'Scripts', 'ulog2csv.exe')
    try:
        if os.path.exists(exe):
            subprocess.run([exe, ulg, '-m', TOPICS, '-o', csv_dir], check=True, capture_output=True)
        else:
            from pyulog.ulog2csv import convert_ulog2csv
            convert_ulog2csv(ulg, TOPICS, csv_dir, ',', 0, 0)
        return 'ок'
    except Exception as e:
        return f'ошибка: {e}'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ulg-dir', required=True, help='папка, где лежат скачанные .ulg')
    ap.add_argument('--csv-dir', default=r'D:\px4_logs')
    ap.add_argument('--out-base', default=r'D:\euroc_extra')
    ap.add_argument('--euroc', default='euroc', help='куда копировать годные (папка с EuRoC-полётами проекта)')
    ap.add_argument('--skip-ulog', action='store_true', help='шаг 1 уже сделан')
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    os.makedirs(a.csv_dir, exist_ok=True)
    os.makedirs(a.out_base, exist_ok=True)

    if not a.skip_ulog:
        ulgs = sorted(glob.glob(os.path.join(a.ulg_dir, '*.ulg')))
        print(f'=== Шаг 1: {len(ulgs)} файлов .ulg в {a.ulg_dir} ===')
        if not ulgs:
            sys.exit('В папке нет .ulg. Найди их: Get-ChildItem D:\\ -Recurse -Filter *.ulg | Select -First 5 FullName')
        for i, u in enumerate(ulgs, 1):
            print(f'[{i}/{len(ulgs)}] {os.path.basename(u)}: {ulg_to_csv(u, a.csv_dir)}', flush=True)

    print('\n=== Шаг 2: перевод в формат EuRoC ===')
    import convert_px4 as C
    C.PX4_DIR, C.OUT_BASE = a.csv_dir, a.out_base
    ids = sorted(os.path.basename(f).replace('_sensor_combined_0.csv', '')
                 for f in glob.glob(os.path.join(a.csv_dir, '*_sensor_combined_0.csv')))
    for lid in ids:
        seq = os.path.join(a.out_base, f'px4_{lid[:8]}', 'mav0', 'imu0', 'data.csv')
        if os.path.exists(seq):
            continue
        try:
            C.convert_flight(lid)
        except Exception as e:
            print(f'[ОШИБКА] {lid}: {e}')

    print('\n=== Шаг 3: отбор годных и копирование ===')
    subprocess.run([sys.executable, os.path.join(here, 'triage_px4.py'), '--root', a.out_base, '--copy-to', a.euroc])
    print('\nГотово. Дальше: python split_px4.py --data-root', a.euroc)
