# -*- coding: utf-8 -*-
r"""Выбирает НОВЫЕ логи PX4 из общей базы review.px4.io и печатает готовую команду скачивания.
Фильтры в download_logs.py у тебя не сработали, поэтому отбираем сами, а качаем по --log-id (это у тебя работает).

  python pick_px4_logs.py --n 30 --out D:\px4_ulg
  (затем скопируй напечатанную команду и запусти её; в начале выполни:  $env:PYTHONPATH="flight_review\app")

Что делает:
  1. скачивает список всех публичных логов (dbinfo, может занять до минуты);
  2. убирает уже скачанные (--known), оставляет квадрокоптеры (mav_type содержит quad);
  3. не берёт больше --per-vehicle логов с одного аппарата (чтобы были разные дроны);
  4. печатает, какие поля есть в базе, и команду на N логов.
Скорость и длину полёта база не хранит, поэтому часть логов потом отсеется конвертером (<60 с, мало Гц).
"""
import re, os, argparse, json, random, sys
from collections import Counter, defaultdict

KNOWN = ['60f0a65f', '2d1573c5', '0fe4a36e', '9fa337d2', 'a0f7ad42']

def download_resumable(url, dest, tries=30):
    """Скачивает файл кусками с докачкой: при обрыве связи продолжает с того же места."""
    import os, time, requests
    for t in range(tries):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        try:
            h = {'Range': f'bytes={have}-'} if have else {}
            with requests.get(url, headers=h, stream=True, timeout=(30, 60)) as r:
                if r.status_code == 416:          # уже скачано целиком
                    return
                if r.status_code == 200 and have:  # сервер не умеет докачку: начинаем заново
                    have = 0
                r.raise_for_status()
                r.raw.enforce_content_length = False   # частичные данные при обрыве не теряем
                want = have + int(r.headers.get('Content-Length', 0) or 0) if r.headers.get('Content-Length') else None
                with open(dest, 'ab' if have else 'wb') as f:
                    for ch in r.iter_content(1024):
                        f.write(ch)
                        have += len(ch)
                print(f'  скачано {have/1e6:.1f} МБ')
                if want is not None and have < want:
                    raise ConnectionError('обрыв соединения')
            return
        except Exception as e:
            print(f'  обрыв ({type(e).__name__}), попытка {t + 1}/{tries}, уже {have/1e6:.1f} МБ, продолжаю...')
            time.sleep(5)
    raise SystemExit('не удалось скачать список, см. подсказку в сообщении')

def load(path):
    if not path:
        path = 'dbinfo.json'
        try:
            d = json.load(open(path, encoding='utf-8'))
            print('беру готовый список из', path)
            return d
        except Exception:
            print('качаю список логов (с докачкой при обрывах), файл', path)
            download_resumable('https://review.px4.io/dbinfo', path)
    return json.load(open(path, encoding='utf-8'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--out', default=r'D:\px4_ulg')
    ap.add_argument('--per-vehicle', type=int, default=3)
    ap.add_argument('--mav', default='quad|hexa|octo', help='подстроки mav_type через | (без регистра)')
    ap.add_argument('--known', nargs='*', default=KNOWN, help='начала id уже скачанных логов')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dbinfo-file', default=None, help='для проверки без интернета')
    ap.add_argument('--delay', type=float, default=6.0)
    ap.add_argument('--min-dur', type=float, default=300, help='минимальная длительность полёта, с')
    ap.add_argument('--max-dur', type=float, default=1500, help='максимальная длительность, с')
    ap.add_argument('--modes', nargs='*', default=['Mission', 'Position', 'Altitude', 'Offboard'],
                    help='нужен хотя бы один из этих режимов полёта (движение)')
    ap.add_argument('--allow-errors', action='store_true', help='не отбрасывать логи с пометками об ошибках')
    ap.add_argument('--per-airframe', type=int, default=8, help='не больше логов одного типа рамы')
    ap.add_argument('--have', nargs='*', default=[], help='папки, где уже есть логи (euroc, папки с .ulg): их id пропускаются')
    ap.add_argument('--airframes', nargs='*', default=[], help='брать только рамы, в названии которых есть эта подстрока (например HoverGames IFO X500)')
    ap.add_argument('--skip-airframes', nargs='*', default=[], help='дополнительно исключить рамы по подстроке')
    ap.add_argument('--keep-sim', action='store_true', help='не исключать симуляцию (SITL/HIL/SIH)')
    ap.add_argument('--keep-vtol', action='store_true', help='не исключать VTOL/самолёты')
    a = ap.parse_args()

    db = load(a.dbinfo_file)
    print(f'в базе {len(db)} логов; поля одной записи: {sorted(db[0].keys())}')
    print('mav_type:', Counter(str(e.get("mav_type")) for e in db).most_common(6))
    try:
        from plot_app.config_tables import flight_modes_table
        names = {i: v[0] for i, v in flight_modes_table.items()}
    except Exception:
        names = {}
        print('(plot_app не найден: фильтр по режимам полёта отключён; запусти с $env:PYTHONPATH="flight_review\\app")')
    want = {i for i, n in names.items() if n in a.modes}
    print('режимы полёта в базе (id: имя):', dict(sorted(names.items())) if names else '-')
    print('пример записи:', {k: db[0].get(k) for k in ('airframe_name', 'sys_hw', 'duration_s', 'flight_modes', 'estimator', 'error_labels', 'rating', 'ver_sw_release')})
    SIM = ('sitl', 'hil', 'sih', 'simul', 'gazebo', 'jmavsim')
    NOTQUAD = ('vtol', 'tailsitter', 'plane', 'wing', 'rover', 'boat', 'tiltrotor', 'fixed', 'airship', 'glider')
    have = set()
    for h in a.have:
        for root, dirs, files in os.walk(h):
            for n in dirs + files:
                m = re.match(r'(?:px4_)?([0-9a-f]{8})', n)
                if m: have.add(m.group(1))
    print(f'уже есть у тебя: {len(have)} логов (будут пропущены)')
    why = Counter()
    def ok(e):
        r = reject(e)
        if r: why[r] += 1
        return not r
    def reject(e):
        af = str(e.get('airframe_name') or '').lower()
        hw = str(e.get('sys_hw') or '').lower()
        if not a.keep_sim and (any(k in af for k in SIM) or any(k in hw for k in SIM)):
            return 'симуляция'
        if not a.keep_vtol and (any(k in af for k in NOTQUAD) or 'vtol' in str(e.get('mav_type', '')).lower()):
            return 'VTOL/не мультиротор'
        if a.airframes and not any(k.lower() in af for k in a.airframes):
            return 'рама не из списка'
        if any(k.lower() in af for k in a.skip_airframes):
            return 'рама исключена'
        if str(e.get('log_id', ''))[:8] in have:
            return 'уже есть'
        est = e.get('estimator')
        if est and 'ekf2' not in str(est).lower():
            return 'не EKF2'
        return other_ok(e)
    def other_ok(e):
        if not any(m.strip() in str(e.get('mav_type', '')).lower() for m in a.mav.lower().split('|')):
            return 'тип аппарата'
        if any(str(e.get('log_id', '')).startswith(k) for k in a.known):
            return 'уже скачан'
        d = e.get('duration_s')
        if d is not None and not (a.min_dur <= d <= a.max_dur):
            return 'длительность'
        if not a.allow_errors and e.get('error_labels'):
            return 'ошибки в логе'
        if want and not (want & set(e.get('flight_modes') or [])):
            return 'нет режимов движения'
        return None
    cand = [e for e in db if ok(e)]
    print('отброшено по причинам:', dict(why.most_common()))
    print(f'подходящих (не скачанных): {len(cand)}')
    print('типы рам среди подходящих:', Counter(str(e.get('airframe_name')) for e in cand).most_common(8))
    print('аппаратура:', Counter(str(e.get('sys_hw')) for e in cand).most_common(6))
    random.Random(a.seed).shuffle(cand)
    per, pick, perf = defaultdict(int), [], defaultdict(int)
    for e in cand:
        v = e.get('vehicle_uuid') or e.get('vehicle_name') or e['log_id']
        af = str(e.get('airframe_name'))
        if per[v] >= a.per_vehicle or perf[af] >= a.per_airframe:
            continue
        per[v] += 1
        perf[af] += 1
        pick.append(e['log_id'])
        if len(pick) >= a.n:
            break
    print(f'выбрано {len(pick)} логов от {len(per)} аппаратов, типов рам {len(perf)}\n')
    print('Команда (PowerShell, из D:\\123\\lstm-blackbird):\n')
    print('$env:PYTHONPATH = "flight_review\\app"')
    print(f'python download_logs.py -n {len(pick)} --delay {a.delay:g} -d {a.out} --log-id ' + ' '.join(pick))
