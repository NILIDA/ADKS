# -*- coding: utf-8 -*-
r"""
make_figures.py — графики и таблицы для презентации (без GUI, только файлы PNG/CSV/MD).

Запуск (из D:\lstm):
  python make_figures.py --ens res_final_5\results_raw.csv --single res_single\results_raw.csv --complexity complexity.json --out figs
Обязателен только --ens. --single (одиночная модель) и --complexity необязательны.
Метрика везде: RMSE положения (м) в конце пропадания ГНСС, оба тестовых полёта вместе (MH_05, V2_03).
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, MUTED, GRID, BG = '#1A1A1A', '#6B6B6B', '#E3E3E3', '#FFFFFF'
C = {'pure_ins': '#8C8C8C', 'mahony': '#E08A00', 'ekf': '#7B4FA3', 'mahony_lstm': '#9CC9A4',
     'ekf_lstm': '#2B6CB0', 'stay': '#B5B5B5', 'mahony_lstm_gnss': '#1B8A3A', 'gnss_raw': '#B5B5B5', 'ekf_gnss': '#2B6CB0'}
NAME = {'pure_ins': 'Чистая БИНС', 'mahony': 'Махони', 'ekf': 'EKF (без ГНСС)',
        'mahony_lstm': 'Махони + LSTM (старт из EKF)', 'ekf_lstm': 'EKF + LSTM', 'stay': 'Контроль «стоим на месте»',
        'mahony_lstm_gnss': 'Махони + LSTM (наш, без EKF)', 'gnss_raw': 'ГНСС (сырой)', 'ekf_gnss': 'EKF + ГНСС'}
H = (10, 30, 60)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': GRID, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.facecolor': BG,
                     'figure.facecolor': BG, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})


MAIN = 'mahony_lstm_gnss'


def load(path):
    d = pd.read_csv(path)
    d['m'] = d['method'].str.replace(r'\|.*', '', regex=True).where(~d['method'].str.startswith('mahony_lstm_hold'), d['method'])
    d.loc[d['method'].str.startswith('ekf_lstm'), 'm'] = 'ekf_lstm'
    return d


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def tab(d, bias=1000.0):
    s = d[d.bias_dph == bias]
    return s.groupby(['m', 'horizon_s']).err_m.apply(rms).unstack()


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  ', name)


def fmt(v):
    return f'{v:.1f}' if v < 100 else f'{v:.0f}'


def fig_bars(t, out, title_suffix, name, methods=('pure_ins', 'mahony', 'ekf', MAIN, 'ekf_lstm', 'stay')):
    fig, ax = plt.subplots(figsize=(11, 5.8))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        x = np.arange(3) + (i - (len(methods) - 1) / 2) * w
        v = [t.loc[m, h] for h in H]
        b = ax.bar(x, v, w * 0.92, color=C[m], label=NAME[m], hatch='///' if m == 'stay' else None,
                   edgecolor='white' if m != 'stay' else '#8C8C8C', linewidth=0.8)
        for xi, vi in zip(x, v):
            ax.text(xi, vi * 1.08, fmt(vi), ha='center', va='bottom', fontsize=9.5, color=INK)
    ax.set_yscale('log'); ax.set_ylim(1, 6000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{h} с без ГНСС' for h in H])
    ax.set_ylabel('Ошибка положения, м (лог. шкала)')
    ax.set_title(f'Дрейф после пропадания ГНСС{title_suffix}', loc='left', fontsize=15, fontweight='bold')
    ax.legend(ncol=3, loc='upper left', frameon=False, fontsize=10.5)
    ax.grid(axis='x', visible=False)
    save(fig, out, name)


def fig_growth(t, out, name):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for m in ('pure_ins', 'ekf', 'mahony', 'ekf_lstm', MAIN):
        v = [t.loc[m, h] for h in H]
        lw = 3.2 if m == MAIN else 2.2
        ax.plot(H, v, '-o', color=C[m], lw=lw, ms=7, label=NAME[m], zorder=3 if m == MAIN else 2)
        dy = {MAIN: 1.13, 'ekf_lstm': 1 / 1.13}.get(m, 1.0)
        ax.text(61.5, v[-1] * dy, f'{NAME[m]}  {fmt(v[-1])} м', va='center', fontsize=10.5, color=C[m] if m != 'pure_ins' else MUTED)
    ax.set_yscale('log'); ax.set_xlim(8, 100); ax.set_xticks(H)
    ax.set_xlabel('Длительность пропадания ГНСС, с'); ax.set_ylabel('Ошибка положения, м (лог.)')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_title('Рост ошибки со временем без ГНСС', loc='left',
                 fontsize=13.5, fontweight='bold')
    save(fig, out, name)


def fig_ratio(t, out, name):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    base = {m: t.loc['pure_ins'] for m in t.index}
    ms = ('mahony', 'ekf', MAIN, 'ekf_lstm')
    w = 0.2
    for i, m in enumerate(ms):
        x = np.arange(3) + (i - 1.5) * w
        v = [t.loc['pure_ins', h] / t.loc[m, h] for h in H]
        ax.bar(x, v, w * 0.92, color=C[m], label=NAME[m])
        for xi, vi in zip(x, v):
            ax.text(xi, vi * 1.06, f'×{vi:.0f}' if vi >= 10 else f'×{vi:.1f}', ha='center', fontsize=10.5)
    ax.set_yscale('log'); ax.set_xticks(range(3)); ax.set_xticklabels([f'{h} с' for h in H])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_ylabel('Во сколько раз меньше ошибка, чем у чистой БИНС')
    ax.set_title('Выигрыш относительно чистой БИНС', loc='left', fontsize=15, fontweight='bold')
    ax.legend(frameon=False, ncol=2, loc='upper left'); ax.grid(axis='x', visible=False)
    ax.set_ylim(1, 2500)
    save(fig, out, name)


def fig_bias(d, out, name):
    s = d[d.horizon_s == 60]
    g = s.groupby(['m', 'bias_dph']).err_m.apply(rms).unstack()
    biases = sorted(g.columns)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for m in ('mahony', 'ekf', MAIN, 'ekf_lstm'):
        v = [g.loc[m, b] for b in biases]
        ax.plot(biases, v, '-o', color=C[m], lw=3 if m == MAIN else 2.2, ms=7, label=NAME[m])
        ax.text(biases[-1] + 60, v[-1], fmt(v[-1]), va='center', color=C[m], fontsize=11)
    ax.set_yscale('log'); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xticks(biases); ax.set_xlim(-100, biases[-1] + 450)
    ax.set_xlabel('Смещение нуля гироскопа, °/ч (добавленное)'); ax.set_ylabel('Ошибка через 60 с, м (лог.)')
    ax.set_title('Устойчивость к росту дрейфа гироскопа', loc='left', fontsize=15, fontweight='bold')
    ax.legend(frameon=False, loc='upper left')
    save(fig, out, name)


def fig_cdf(d, out, name, bias=1000.0, T=30):
    s = d[(d.bias_dph == bias) & (d.horizon_s == T)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for m in ('mahony', 'ekf', 'stay', 'ekf_lstm', MAIN):
        v = np.sort(s[s.m == m].err_m.values)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=C[m], lw=3 if m == MAIN else 2,
                label=f'{NAME[m]} (медиана {np.median(v):.1f} м)', ls='--' if m == 'stay' else '-')
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlim(0.3, 300)
    ax.set_xlabel('Ошибка положения через 30 с, м (лог.)'); ax.set_ylabel('Доля пропаданий с ошибкой не больше, %')
    ax.set_title(f'Распределение ошибки по всем {len(v)} пропаданиям (30 с)', loc='left', fontsize=15, fontweight='bold')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10.5)
    save(fig, out, name)


def fig_winrate(d, out, name, bias=1000.0):
    s = d[d.bias_dph == bias]
    seqs = sorted(s.seq.unique())
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.8 / (len(seqs) + 1)
    for i, q in enumerate(list(seqs) + ['все']):
        sq = s if q == 'все' else s[s.seq == q]
        v = []
        for h in H:
            a = sq[(sq.horizon_s == h) & (sq.m == MAIN)].sort_values(['seed', 'start_s']).err_m.values
            b = sq[(sq.horizon_s == h) & (sq.m == 'stay')].sort_values(['seed', 'start_s']).err_m.values
            v.append((a < b).mean() * 100)
        x = np.arange(3) + (i - len(seqs) / 2) * w
        ax.bar(x, v, w * 0.92, color=['#1B8A3A', '#6FBF73', '#2B6CB0'][i % 3] if q != 'все' else INK, label=q.replace('_difficult', ''))
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 1.5, f'{vi:.0f}%', ha='center', fontsize=10)
    ax.axhline(50, color=MUTED, lw=1, ls=':')
    ax.set_ylim(0, 110); ax.set_xticks(range(3)); ax.set_xticklabels([f'{h} с' for h in H])
    ax.set_ylabel('% пропаданий, где метод точнее контроля')
    ax.set_title('Честная проверка: когда Махони + LSTM лучше «стоим на месте»', loc='left', fontsize=14, fontweight='bold')
    ax.legend(frameon=False, ncol=3, loc='upper right'); ax.grid(axis='x', visible=False)
    save(fig, out, name)


def fig_ens_single(te, ts, out, name):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, m in zip(axs, (MAIN, 'ekf_lstm')):
        x = np.arange(3); w = 0.36
        a = [ts.loc[m, h] for h in H]; b = [te.loc[m, h] for h in H]
        ax.bar(x - w / 2, a, w * 0.92, color='#9CC9A4' if m == MAIN else '#9DBCE0', label='одна модель')
        ax.bar(x + w / 2, b, w * 0.92, color=C[m], label='ансамбль из 5')
        for xi, vi in zip(x - w / 2, a): ax.text(xi, vi + .15, f'{vi:.1f}', ha='center', fontsize=10.5)
        for xi, vi in zip(x + w / 2, b): ax.text(xi, vi + .15, f'{vi:.1f}', ha='center', fontsize=10.5)
        ax.set_xticks(x); ax.set_xticklabels([f'{h} с' for h in H]); ax.set_title(NAME[m], loc='left', fontweight='bold')
        ax.legend(frameon=False, loc='upper left'); ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('Ошибка положения, м')
    fig.suptitle('Одиночная модель и ансамбль', x=0.07, ha='left', fontsize=15, fontweight='bold')
    save(fig, out, name)


def fig_hold(d, out, name, bias=1000.0):
    ks = [k for k in sorted(d.m.unique()) if k.startswith('mahony_lstm_hold')]
    if not ks: return
    t = tab(d, bias)
    labs = ['каждый отсчёт (100 Гц)'] + [f'{k.split("|")[1]} Гц' for k in sorted(ks, key=lambda k: -float(k.split('|')[1]))]
    rows = [MAIN] + sorted(ks, key=lambda k: -float(k.split('|')[1]))
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.8 / len(rows)
    cols = ['#1B8A3A', '#4FA862', '#86C492', '#BADFC1']
    for i, (r, l) in enumerate(zip(rows, labs)):
        x = np.arange(3) + (i - (len(rows) - 1) / 2) * w
        v = [t.loc[r, h] for h in H]
        ax.bar(x, v, w * 0.92, color=cols[i % 4], label='LSTM: ' + l)
        for xi, vi in zip(x, v): ax.text(xi, vi + .1, f'{vi:.1f}', ha='center', fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{h} с' for h in H]); ax.set_ylabel('Ошибка положения, м')
    ax.set_title('LSTM можно запускать редко — точность почти не меняется', loc='left', fontsize=14, fontweight='bold')
    ax.legend(frameon=False, loc='upper left'); ax.grid(axis='x', visible=False)
    save(fig, out, name)


def fig_complexity(cx, out, name):
    L = cx['load_kflops']
    items = [(k, v) for k, v in L.items() if 'как в первой' not in k]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ks = [k for k, _ in items][::-1]; vs = [v for _, v in items][::-1]
    col = ['#1B8A3A' if k.startswith('Махони') else '#2B6CB0' for k in ks]
    ax.barh(ks, vs, color=col, height=0.62)
    for i, v in enumerate(vs): ax.text(v * 1.02, i, f'{v:,.0f}'.replace(',', ' '), va='center', fontsize=11)
    ax.set_xlabel('Вычислительная нагрузка, тыс. операций с плавающей точкой в секунду (оценка)')
    ax.set_xlim(0, max(vs) * 1.15); ax.grid(axis='y', visible=False)
    ax.set_title('Сколько вычислений нужно: Махони-схемы против EKF-схем', loc='left', fontsize=14, fontweight='bold')
    save(fig, out, name)


def table_png(rows, cols, out, name, hl_row=None, title=None, colw=None):
    fig, ax = plt.subplots(figsize=(11, 0.62 * (len(rows) + 1) + 0.9))
    ax.axis('off')
    tb = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center', colWidths=colw)
    tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(INK); cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#E9F7EC' if (hl_row is not None and r - 1 in hl_row) else BG)
            if c == 0: cell.set_text_props(ha='left'); cell._loc = 'left'
            if hl_row is not None and r - 1 in hl_row: cell.set_text_props(fontweight='bold')
    if title: ax.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=4)
    save(fig, out, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ens', required=True); ap.add_argument('--single'); ap.add_argument('--complexity')
    ap.add_argument('--out', default='figs'); ap.add_argument('--bias', type=float, default=1000.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    de = load(a.ens); te = tab(de, a.bias)
    suf = f' (смещение гироскопа {a.bias:g} °/ч, ансамбль)'
    print('Графики:')
    fig_bars(te, a.out, suf, '01_ошибка_по_методам.png')
    fig_growth(te, a.out, '02_рост_ошибки.png')
    fig_ratio(te, a.out, '03_выигрыш_vs_БИНС.png')
    fig_bias(de, a.out, '04_устойчивость_к_смещению.png')
    fig_cdf(de, a.out, '05_распределение_ошибок_30с.png', a.bias)
    fig_winrate(de, a.out, '06_честный_контроль_stay.png', a.bias)
    fig_hold(de, a.out, '07_редкий_запуск_LSTM.png', a.bias)
    ds = None
    if a.single:
        ds = load(a.single); ts = tab(ds, a.bias)
        fig_ens_single(te, ts, a.out, '08_одиночная_vs_ансамбль.png')
    if a.complexity and os.path.exists(a.complexity):
        fig_complexity(json.load(open(a.complexity, encoding='utf-8')), a.out, '09_сложность.png')
    # таблицы
    order = ['gnss_raw', 'ekf_gnss', 'pure_ins', 'mahony', 'ekf', 'stay', MAIN, 'ekf_lstm']
    rows, hl = [], []
    for m in order:
        if m in te.index:
            if m == MAIN: hl.append(len(rows))
            rows.append([NAME[m]] + [f'{te.loc[m, h]:.2f}' for h in H])
    table_png(rows, ['Метод (ансамбль из 5 LSTM)', '10 с', '30 с', '60 с'], a.out, '10_таблица_итог.png', hl,
              f'RMSE положения, м (смещение гироскопа {a.bias:g} °/ч)', [0.46, 0.18, 0.18, 0.18])
    if ds is not None:
        rows = []
        for m in (MAIN, 'ekf_lstm'):
            rows.append([NAME[m] + ' — одна модель'] + [f'{ts.loc[m, h]:.2f}' for h in H])
            rows.append([NAME[m] + ' — ансамбль из 5'] + [f'{te.loc[m, h]:.2f}' for h in H])
        table_png(rows, ['Вариант', '10 с', '30 с', '60 с'], a.out, '11_таблица_одиночная_vs_ансамбль.png', [0, 1],
                  'Одиночная модель и ансамбль', [0.5, 0.16, 0.16, 0.16])
    # таблица по трём смещениям (CSV + MD)
    md = []
    for b in sorted(de.bias_dph.unique()):
        t = tab(de, b)
        md.append(f'\n**Смещение {b:g} °/ч**\n\n| Метод | 10 с | 30 с | 60 с |\n|---|---|---|---|')
        for m in order:
            if m in t.index: md.append(f'| {NAME[m]} | ' + ' | '.join(f'{t.loc[m, h]:.2f}' for h in H) + ' |')
    open(os.path.join(a.out, 'таблицы.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print('Готово →', a.out)


if __name__ == '__main__':
    main()
