# -*- coding: utf-8 -*-
r"""
complexity.py — вычислительная сложность методов (число операций, память, время шага).

Операции считаются АНАЛИТИЧЕСКИ (MAC = умножение+сложение, FLOP = 2·MAC); это оценка, а не замер на микроконтроллере.
Время шага на ПК (Python/numpy) — только для сравнения методов между собой.

Запуск:   python complexity.py                      (параметры LSTM по умолчанию: hidden 32, 1 слой, окно 300/pool 10)
          python complexity.py --ckpt runs\D_reg_s1.pt   (параметры берутся из чекпоинта)
Результат: complexity.json, complexity.md (таблица)
"""
import argparse, json, time
import numpy as np
import core, ekf as E


def lstm_cost(in_dim, hidden, layers, window, pool, head=64):
    T = window // pool
    mac = 0
    params = 0
    for l in range(layers):
        i = in_dim if l == 0 else hidden
        mac += 4 * hidden * (i + hidden) * T
        params += 4 * hidden * (i + hidden) + 8 * hidden
    mac += hidden * head + head * 3
    params += hidden * head + head + head * 3 + 3
    act = layers * T * 5 * hidden            # sigmoid/tanh: i,f,o,g,tanh(c)
    pool_ops = window * in_dim               # усреднение входа (сложения)
    return dict(T=T, mac=mac, flop=2 * mac + pool_ops, act=act, params=params)


def eskf_cost():
    n = 15
    pred = 2 * n ** 3 + 3 * 15 * 3 + 150                   # F P Fᵀ (плотно, MAC) + построение F + номинальное состояние
    upd = (6 * n * n + 6 * 6 * n + 6 ** 3 // 3 + 6 * 6 * n       # S = HPHᵀ+R, решение 6×6, K
           + n * 6 * n + 2 * n ** 3 + n * 6 * 6 + n * n * 2)    # (I-KH), форма Джозефа
    vel = (3 * n * n + 3 * 3 * n + 27 + 3 * 3 * n + n * 3 * n + 2 * n ** 3 + n * 3 * 3 + n * n * 2)
    return dict(pred_mac=pred, gnss_upd_mac=upd, vel_upd_mac=vel,
                state_floats=16 + n * n + 2 * n * n, )      # номинальное (16) + P + F,Q


MAHONY_FLOP = 120        # один шаг Махони (норма, вектор гравитации, ошибка, интеграл, кватернион, нормировка)
POS_FLOP = 80            # курс из кватерниона, поворот скорости, накопление положения, признаки


def bench():
    g = np.array([0.01, -0.02, 0.03]); a = np.array([0.1, 0.2, 9.8])
    m = core.Mahony(); m.init(a)
    n = 20000
    t = time.perf_counter()
    for _ in range(n): m.update(g, a)
    t_m = (time.perf_counter() - t) / n
    f = E.ESKF(np.eye(3), np.zeros(3), np.zeros(3), core.DT)
    t = time.perf_counter()
    for _ in range(n): f.predict(g, a)
    t_e = (time.perf_counter() - t) / n
    return t_m * 1e6, t_e * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='*', default=[])
    ap.add_argument('--hidden', type=int, default=32); ap.add_argument('--layers', type=int, default=1)
    ap.add_argument('--window', type=int, default=300); ap.add_argument('--pool', type=int, default=10)
    ap.add_argument('--members', type=int, default=5, help='размер ансамбля')
    ap.add_argument('--hold-hz', type=float, default=1.0, help='как часто запускается LSTM в Махони+LSTM (Гц)')
    ap.add_argument('--ekf-lstm-hz', type=float, default=1.0, help='как часто запускается LSTM в EKF+LSTM (Гц)')
    a = ap.parse_args()
    h, l, w, p = a.hidden, a.layers, a.window, a.pool
    if a.ckpt:
        import lstm_numpy as L
        cfg = L.load_checkpoint_np(a.ckpt[0])['cfg']
        h, l, w, p = cfg['hidden'], cfg['layers'], cfg['window'], cfg.get('pool', 1)
    L1 = lstm_cost(core.FEAT_DIM, h, l, w, p)
    ek = eskf_cost()
    fs = core.FS
    mah_step = MAHONY_FLOP + POS_FLOP
    ekf_step = 2 * ek['pred_mac'] + 300                       # + номинальное состояние
    res = {}
    res['lstm_single'] = dict(L1, hidden=h, layers=l, window=w, pool=p, mem_bytes_f32=L1['params'] * 4)
    res['lstm_ens'] = dict(flop=L1['flop'] * a.members, params=L1['params'] * a.members, mem_bytes_f32=L1['params'] * a.members * 4)
    res['mahony_step_flop'] = mah_step
    res['eskf_step_flop'] = ekf_step
    res['eskf_gnss_update_flop'] = 2 * ek['gnss_upd_mac']
    res['eskf_vel_update_flop'] = 2 * ek['vel_upd_mac']
    res['eskf_state_floats'] = ek['state_floats']
    # нагрузка в КФЛОП/с при IMU 100 Гц
    def mah_lstm(n_models, hz):
        return (mah_step * fs + n_models * L1['flop'] * hz) / 1e3
    def ekf_lstm(n_models, hz):
        return (ekf_step * fs + n_models * L1['flop'] * hz + 2 * ek['vel_upd_mac'] * hz) / 1e3
    res['load_kflops'] = {
        'Махони (только фильтр, 100 Гц)': mah_step * fs / 1e3,
        'EKF (только фильтр, 100 Гц)': ekf_step * fs / 1e3,
        f'Махони + LSTM×1, LSTM {a.hold_hz:g} Гц': mah_lstm(1, a.hold_hz),
        f'Махони + LSTM×{a.members}, LSTM {a.hold_hz:g} Гц': mah_lstm(a.members, a.hold_hz),
        f'EKF + LSTM×1, LSTM {a.ekf_lstm_hz:g} Гц': ekf_lstm(1, a.ekf_lstm_hz),
        f'EKF + LSTM×{a.members}, LSTM {a.ekf_lstm_hz:g} Гц': ekf_lstm(a.members, a.ekf_lstm_hz),
        'Махони + LSTM×1, LSTM 100 Гц (как в первой версии)': mah_lstm(1, 100),
    }
    res['ratio_filter_only'] = ekf_step / mah_step
    k_m = res['load_kflops'][f'Махони + LSTM×1, LSTM {a.hold_hz:g} Гц']
    k_e = res['load_kflops'][f'EKF + LSTM×1, LSTM {a.ekf_lstm_hz:g} Гц']
    res['ratio_total_single'] = k_e / k_m
    res['mem_mahony_bytes'] = (4 + 3 + 3) * 4
    res['mem_eskf_bytes'] = ek['state_floats'] * 4
    res['bench_us'] = dict(zip(['mahony', 'eskf_predict'], bench()))
    json.dump(res, open('complexity.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    md = ['# Вычислительная сложность (оценка)\n',
          f'LSTM: вход {core.FEAT_DIM}, hidden {h}, слоёв {l}, окно {w} отсчётов, усреднение ×{p} → {L1["T"]} шагов; '
          f'**{L1["flop"]/1e3:.0f} кФЛОП на один запуск**, {L1["params"]} параметров ({L1["params"]*4/1024:.1f} КБ в float32).\n',
          f'Шаг фильтра на 100 Гц: Махони ≈ {mah_step} ФЛОП; EKF (15 состояний, ковариации) ≈ {ekf_step/1e3:.1f} кФЛОП '
          f'(в {ekf_step/mah_step:.0f} раз больше).\n',
          '| Схема | Нагрузка, кФЛОП/с |', '|---|---|']
    md += [f'| {k} | {v:,.0f} |' for k, v in res['load_kflops'].items()]
    md.append(f'\nПамять состояния: Махони {res["mem_mahony_bytes"]} Б; EKF ≈ {res["mem_eskf_bytes"]/1024:.1f} КБ (P, F, Q); '
              f'веса LSTM {L1["params"]*4/1024:.1f} КБ (×{a.members} в ансамбле).')
    md.append(f'\nВремя шага на ПК (Python, только для сравнения): Махони {res["bench_us"]["mahony"]:.1f} мкс, '
              f'EKF predict {res["bench_us"]["eskf_predict"]:.1f} мкс.')
    open('complexity.md', 'w', encoding='utf-8').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
