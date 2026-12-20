# -*- coding: utf-8 -*-
r"""Чистое разбиение PX4: только реальные мультироторы. Данные НЕ трогает, только печатает списки и команды.

  python split_px4_v2.py --data-root euroc --dbinfo flight_review\app\dbinfo.json

1) берёт годные (KEEP) логи по критериям triage_px4.py (или из файла --triage-output);
2) по dbinfo.json исключает симуляцию (SITL/HIL/SIH), VTOL и самолёты, не-EKF2;
3) исключает дубликаты (одинаковый IMU-файл);
4) VAL и TEST берёт фиксированные (как заявлено), остальное идёт в обучение;
5) не больше --per-airframe логов одной рамы в обучении (чтобы одна рама не доминировала);
6) печатает команды обучения и проверки.
"""
import argparse, glob, hashlib, json, os, random, re, subprocess, sys
from collections import defaultdict

SIM = ('sitl', 'hil', 'sih', 'simul', 'gazebo', 'jmavsim')
NOTQUAD = ('vtol', 'tailsitter', 'plane', 'wing', 'rover', 'boat', 'tiltrotor', 'fixed', 'airship', 'glider')
VAL = ['px4_9fa337d2', 'px4_d1327304', 'px4_3ddc66bb']
TEST = ['px4_2d1573c5', 'px4_cbf1c616', 'px4_2a886a00', 'px4_038867b9']

def keep_from_text(text):
    return sorted(set(re.findall(r'\|\s*(px4_[0-9a-f]{8})\s*\|[^\n]*\|\s*KEEP\s*\|', text)))

def md5_head(d):
    p = os.path.join(d, 'mav0', 'imu0', 'data.csv')
    h = hashlib.md5()
    with open(p, 'rb') as f:
        h.update(f.read(2_000_000))
    return h.hexdigest()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--dbinfo', required=True)
    ap.add_argument('--triage-output', default=None, help='файл с сохранённым выводом triage_px4.py (иначе запускается сам)')
    ap.add_argument('--per-airframe', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quad-only', action='store_true', help='только квадрокоптеры (mav_type Quadrotor), без гекса- и октокоптеров')
    ap.add_argument('--no-shared-airframe', action='store_true',
                    help='строгий вариант: из обучения убрать рамы, которые есть в VAL/TEST')
    a = ap.parse_args()

    if a.triage_output:
        text = open(a.triage_output, encoding='utf-8', errors='ignore').read()
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        r = subprocess.run([sys.executable, os.path.join(here, 'triage_px4.py'), '--root', os.path.abspath(a.data_root)],
                           capture_output=True, text=True, encoding='utf-8', errors='ignore', env=env, cwd=here)
        text = r.stdout
        if not keep_from_text(text):
            print('triage ничего не вернул. stdout (начало):', text[:500])
            print('stderr (конец):', r.stderr[-1500:])
    keep = keep_from_text(text)
    if not keep:
        sys.exit('Нет годных логов: проверь вывод выше или передай --triage-output файл')
    print(f'годных по движению/невязке: {len(keep)}')
    db = {str(e.get('log_id', ''))[:8]: e for e in json.load(open(a.dbinfo, encoding='utf-8'))}

    info, drop = {}, defaultdict(list)
    for n in keep:
        e = db.get(n[4:12])
        if not e:
            drop['нет в dbinfo'].append(n); continue
        af = str(e.get('airframe_name') or '').lower(); hw = str(e.get('sys_hw') or '').lower()
        if any(k in af for k in SIM) or any(k in hw for k in SIM):
            drop['симуляция'].append(n); continue
        if any(k in af for k in NOTQUAD) or 'vtol' in str(e.get('mav_type', '')).lower():
            drop['VTOL/не мультиротор'].append(n); continue
        if a.quad_only and 'quad' not in str(e.get('mav_type', '')).lower():
            drop['не квадрокоптер'].append(n); continue
        est = e.get('estimator')
        if est and 'ekf2' not in str(est).lower():
            drop['не EKF2'].append(n); continue
        info[n] = (str(e.get('airframe_name') or '?'), str(e.get('sys_hw') or '?'))
    seen, dups = {}, []
    for n in sorted(info):
        d = os.path.join(a.data_root, n)
        if not os.path.exists(os.path.join(d, 'mav0', 'imu0', 'data.csv')):
            drop['нет папки'].append(n); continue
        h = md5_head(d)
        if h in seen:
            dups.append((n, seen[h])); drop['дубликат'].append(n)
        else:
            seen[h] = n
    for n, _ in dups:
        info.pop(n, None)
    for n in drop['нет папки']:
        info.pop(n, None)
    for why, l in drop.items():
        print(f'исключено ({why}): {len(l)}')
    for n, o in dups:
        print(f'  дубликат {n} == {o}')

    val = [n for n in VAL if n in info]; test = [n for n in TEST if n in info]
    for n in VAL + TEST:
        if n not in info:
            print(f'ВНИМАНИЕ: {n} (VAL/TEST) не прошёл отбор, он будет пропущен')
    rest = [n for n in sorted(info) if n not in val and n not in test]
    if a.no_shared_airframe:
        bad = {info[n][0] for n in val + test}
        rest = [n for n in rest if info[n][0] not in bad]
    rnd = random.Random(a.seed); rnd.shuffle(rest)
    cnt, train = defaultdict(int), []
    for n in rest:
        af = info[n][0]
        if cnt[af] >= a.per_airframe:
            continue
        cnt[af] += 1; train.append(n)
    train.sort()
    shared = sum(1 for n in train if info[n][0] in {info[m][0] for m in val + test})
    print(f'\nобучение {len(train)}, валидация {len(val)}, тест {len(test)}')
    print(f'рам в обучении: {len(cnt)}; логов обучения с рамой как у VAL/TEST: {shared}')
    print('\nрамы в обучении:', ', '.join(f'{k} x{v}' for k, v in sorted(cnt.items(), key=lambda x: -x[1])))
    json.dump({'train': train, 'val': val, 'test': test}, open('split_px4_v2.json', 'w'), indent=1)
    print('\nсписки сохранены в split_px4_v2.json\n')
    print('ОБУЧЕНИЕ (одной строкой):\n')
    print('python train_velocity_lstm.py --data-root %s --hidden 32 --layers 1 --window 300 --pool 10 --dropout 0.3 '
          '--head-dropout 0.3 --wd 0.01 --noise 0.15 --biases 0 2000 --acc-bias-aug 0 --stride 16 --epochs 40 --patience 6 '
          '--output runs\\px4_real2.pt --train-seqs %s --val-seqs %s' % (a.data_root, ' '.join(train), ' '.join(val)))
    print('\nПРОВЕРКА НА ВАЛИДАЦИИ:\n')
    print('python confidence_shrink.py --ckpt runs\\px4_real2.pt --seqs %s --bias 1000 --T 10 30 60' % ' '.join(val))
    print('\nТЕСТ (один раз, в самом конце):\n')
    print('python confidence_shrink.py --ckpt runs\\px4_real2.pt --seqs %s --bias 1000 --T 10 30 60' % ' '.join(test))
