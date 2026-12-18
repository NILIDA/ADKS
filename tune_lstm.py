#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tune_lstm.py — перебор конфигураций LSTM (окно / усреднение входа) и зёрен с выбором по валидационному полёту.
Запускает train_velocity_lstm.py как обычную команду, печатает ход обучения и итоговую таблицу.

    python tune_lstm.py --stage select                      # 4 конфигурации × 1 зерно -> таблица, выбрать лучшую по val RMSE
    python tune_lstm.py --stage ensemble --config C_3s_20Hz --seeds 1 2 3     # ансамбль из лучшей конфигурации
    python tune_lstm.py --stage select --epochs 2           # быстрая проверка, что всё запускается

Конфигурации (окно, pool): все с 100 Гц -> усреднение входа блоками.
"""
import argparse, os, re, subprocess, sys, time
from pathlib import Path

TRAIN = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'V1_01_easy', 'V1_02_medium', 'V2_01_easy', 'V2_02_medium']
VAL = ['V1_03_difficult']
CONFIGS = {
    'A_1s_100Hz': (100, 1),    # как было
    'B_2s_25Hz': (200, 4),
    'C_3s_20Hz': (300, 5),
    'D_3s_10Hz': (300, 10),    # ближе всего к MLP-заменителю (10 Гц)
}


def run(name, seed, a):
    win, pool = CONFIGS[name]
    out = Path(a.out_dir) / f'{name}_s{seed}.pt'
    cmd = [sys.executable, 'train_velocity_lstm.py', '--data-root', a.data_root, '--train-seqs', *TRAIN, '--val-seqs', *VAL,
           '--hidden', str(a.hidden), '--dropout', '0.3', '--head-dropout', str(a.head_dropout), '--wd', str(a.wd),
           '--noise', '0.15', '--biases', '0', '2000', '--acc-bias-aug', '0', '--window', str(win), '--pool', str(pool),
           '--epochs', str(a.epochs), '--patience', '8', '--seed', str(seed), '--output', str(out)]
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    t0 = time.time(); best = None
    print(f'\n=== {name}, зерно {seed} ===', flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env)
    for line in p.stdout:
        print(line, end='', flush=True)
        m = re.search(r'Лучший val RMSE скорости: ([0-9.]+)', line)
        if m:
            best = float(m.group(1))
    p.wait()
    return best, time.time() - t0, str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['select', 'ensemble'], default='select')
    ap.add_argument('--config', default=None, help='для ensemble: имя конфигурации')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--head-dropout', type=float, default=0.3)
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--out-dir', default='runs')
    a = ap.parse_args()
    Path(a.out_dir).mkdir(exist_ok=True)
    jobs = [(n, s) for n in CONFIGS for s in a.seeds] if a.stage == 'select' else [(a.config, s) for s in a.seeds]
    if a.stage == 'ensemble' and a.config not in CONFIGS:
        sys.exit(f'--config должен быть одним из {list(CONFIGS)}')
    res = [(n, s) + run(n, s, a) for n, s in jobs]
    print('\n================ ИТОГ ================')
    print(f'{"конфигурация":14s} {"зерно":>5s} {"val RMSE, м/с":>14s} {"время, мин":>10s}  чекпоинт')
    for n, s, best, sec, path in sorted(res, key=lambda r: (r[2] is None, r[2] or 0)):
        print(f'{n:14s} {s:5d} {best if best is not None else float("nan"):14.3f} {sec/60:10.1f}  {path}')
    if a.stage == 'select':
        print('\nВыберите конфигурацию с минимальным val RMSE, затем: python tune_lstm.py --stage ensemble --config <имя> --seeds 1 2 3')
    else:
        ck = ' '.join(r[4] for r in res)
        print(f'\nИтоговая таблица: python compare_methods.py --ckpt {ck} --seqs MH_05_difficult V2_03_difficult --biases 0 1000 3000 --acc-modes raw --out res_final')


if __name__ == '__main__':
    main()
