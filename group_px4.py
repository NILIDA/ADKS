# -*- coding: utf-8 -*-
r"""Группирует папки euroc\px4_* по типу рамы / железу / аппарату (по dbinfo.json).
  python group_px4.py --dbinfo dbinfo.json --root euroc
Печатает таблицу логов и сколько логов в каждой группе (рама). Данные не трогает."""
import argparse, glob, json, os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('--dbinfo', default='dbinfo.json')
ap.add_argument('--root', default='euroc')
a = ap.parse_args()
db = json.load(open(a.dbinfo, encoding='utf-8'))
by = {}
for e in db:
    by[str(e.get('log_id', ''))[:8]] = e
names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.root, 'px4_*')))
groups = defaultdict(list)
print('| лог | рама | железо | аппарат | длит., с |\n|---|---|---|---|---|')
for n in names:
    e = by.get(n[4:12])
    if not e:
        print(f'| {n} | нет в dbinfo | | | |'); groups['?'].append(n); continue
    af = str(e.get('airframe_name')); hw = str(e.get('sys_hw'))
    veh = str(e.get('vehicle_uuid') or e.get('vehicle_name') or '')[:8]
    print(f'| {n} | {af} | {hw} | {veh} | {e.get("duration_s")} |')
    groups[af].append(n)
print('\nГруппы по раме (больше логов — выше шанс обучить модель под один тип):')
for af, l in sorted(groups.items(), key=lambda x: -len(x[1])):
    print(f'{len(l):3d}  {af}: {" ".join(l)}')
