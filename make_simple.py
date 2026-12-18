# -*- coding: utf-8 -*-
r"""
make_simple.py — упрощённые графики и таблицы для презентации.
Цифры взяты из res_final_5\results.md (ансамбль из 5), res_single\results.md (одна модель D_reg_s2) и complexity.py.
Метод Махони + LSTM везде = вариант БЕЗ EKF (старт по ГНСС). Запуск: python make_simple.py
"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

INK, GRID = '#1A1A1A', '#E3E3E3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': GRID, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})
H = ['10 с', '30 с', '60 с']
# RMSE положения, м; смещение гироскопа -> метод -> (10, 30, 60 с)
D = {
 0:    {'Чистая БИНС': (6.56, 42.65, 152.42), 'Махони': (8.94, 36.39, 73.71), 'EKF': (3.25, 33.29, 179.60),
        'Махони + LSTM (одиночная)': (3.63, 4.67, 6.57), 'Махони + LSTM (ансамбль)': (3.79, 5.43, 8.50),
        'EKF + LSTM (одиночная)': (2.48, 4.63, 5.48), 'EKF + LSTM (ансамбль)': (2.43, 5.34, 7.14)},
 1000: {'Чистая БИНС': (15.08, 252.77, 1610.19), 'Махони': (8.70, 34.88, 86.24), 'EKF': (3.26, 33.32, 181.09),
        'Махони + LSTM (одиночная)': (3.65, 4.28, 6.34), 'Махони + LSTM (ансамбль)': (3.68, 4.97, 7.89),
        'EKF + LSTM (одиночная)': (2.50, 4.54, 5.37), 'EKF + LSTM (ансамбль)': (2.45, 5.20, 7.04)},
 3000: {'Чистая БИНС': (37.24, 722.57, 4665.82), 'Махони': (10.41, 53.70, 182.49), 'EKF': (3.27, 33.19, 182.51),
        'Махони + LSTM (одиночная)': (3.84, 4.07, 6.63), 'Махони + LSTM (ансамбль)': (3.64, 4.50, 7.18),
        'EKF + LSTM (одиночная)': (2.54, 4.47, 5.46), 'EKF + LSTM (ансамбль)': (2.50, 5.03, 6.99)},
}
COL = {'Чистая БИНС': '#8C8C8C', 'Махони': '#E08A00', 'EKF': '#7B4FA3',
       'Махони + LSTM (одиночная)': '#7CC08A', 'Махони + LSTM (ансамбль)': '#1B8A3A',
       'EKF + LSTM (одиночная)': '#8DB4E2', 'EKF + LSTM (ансамбль)': '#2B6CB0'}
OUT = 'simple'; os.makedirs(OUT, exist_ok=True)
fm = lambda v: f'{v:.1f}' if v < 100 else f'{v:.0f}'
logfmt = FuncFormatter(lambda v, _: f'{v:g}')


def save(fig, n):
    fig.savefig(os.path.join(OUT, n), dpi=200, bbox_inches='tight'); plt.close(fig); print(n)


# 1. столбцы
def bars(b, name):
    fig, ax = plt.subplots(figsize=(13, 6))
    ms = list(D[b]); w = 0.84 / len(ms)
    for i, m in enumerate(ms):
        x = np.arange(3) + (i - (len(ms) - 1) / 2) * w
        ax.bar(x, D[b][m], w * 0.92, color=COL[m], label=m, edgecolor='white')
        for xi, v in zip(x, D[b][m]): ax.text(xi, v * 1.07, fm(v), ha='center', fontsize=9)
    ax.set_yscale('log'); ax.set_ylim(1, 8000); ax.yaxis.set_major_formatter(logfmt)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{h} без ГНСС' for h in H]); ax.grid(axis='x', visible=False)
    ax.set_ylabel('Ошибка положения, м (лог. шкала)')
    ax.set_title(f'Ошибка положения после пропадания ГНСС (смещение гироскопа {b} °/ч)', loc='left', fontsize=15, fontweight='bold')
    ax.legend(ncol=4, loc='upper left', frameon=False, fontsize=10.5)
    save(fig, name)


# 2. таблица
def table(b, name):
    ms = list(D[b]); rows = [[m] + [f'{v:.2f}' for v in D[b][m]] for m in ms]
    fig, ax = plt.subplots(figsize=(10.5, 0.62 * (len(rows) + 1) + 0.9)); ax.axis('off')
    tb = ax.table(cellText=rows, colLabels=['Метод', '10 с', '30 с', '60 с'], loc='center', cellLoc='center', colWidths=[0.52, 0.16, 0.16, 0.16])
    tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0: cell.set_facecolor(INK); cell.set_text_props(color='white', fontweight='bold')
        else:
            green = ms[r - 1].startswith('Махони + LSTM')
            cell.set_facecolor('#E9F7EC' if green else 'white')
            if c == 0: cell.set_text_props(ha='left'); cell._loc = 'left'
    ax.set_title(f'RMSE положения, м (смещение гироскопа {b} °/ч)', loc='left', fontsize=14, fontweight='bold', pad=4)
    save(fig, name)


# 3. устойчивость к смещению (60 с)
def robust(name):
    fig, ax = plt.subplots(figsize=(10.5, 5.8)); bs = sorted(D)
    for m in ['Чистая БИНС', 'Махони', 'EKF', 'Махони + LSTM (одиночная)', 'Махони + LSTM (ансамбль)', 'EKF + LSTM (одиночная)', 'EKF + LSTM (ансамбль)']:
        v = [D[b][m][2] for b in bs]
        ax.plot(bs, v, '-o', color=COL[m], lw=2.6, ms=7, label=m)
    ax.set_yscale('log'); ax.yaxis.set_major_formatter(logfmt); ax.set_xticks(bs)
    ax.set_xlabel('Смещение нуля гироскопа, °/ч'); ax.set_ylabel('Ошибка через 60 с, м (лог.)')
    ax.set_title('Рост дрейфа гироскопа: LSTM-схемы почти не реагируют', loc='left', fontsize=14, fontweight='bold')
    ax.legend(frameon=False, fontsize=10, loc='upper left'); save(fig, name)


# 4. сложность
def complexity(name):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1, 1.4]})
    a = axs[0]; v = [20, 1437]
    a.bar(['Махони', 'EKF'], v, color=['#1B8A3A', '#2B6CB0'], width=0.55)
    for i, x in enumerate(v): a.text(i, x * 1.02, f'{x:,}'.replace(',', ' '), ha='center', fontsize=12)
    a.text(0.5, 900, 'EKF тяжелее\nв 72 раза', ha='center', fontsize=13, fontweight='bold')
    a.set_ylabel('кФЛОП в секунду (IMU 100 Гц)'); a.set_title('Только фильтр', loc='left', fontweight='bold', fontsize=12.5); a.grid(axis='x', visible=False)
    b = axs[1]; groups = ['одна модель LSTM', 'ансамбль из 5']; M = [390, 1870]; K = [1825, 3305]; x = np.arange(2); w = 0.36
    b.bar(x - w / 2, M, w * 0.92, color='#1B8A3A', label='Махони + LSTM'); b.bar(x + w / 2, K, w * 0.92, color='#2B6CB0', label='EKF + LSTM')
    for xi, t in zip(x - w / 2, M): b.text(xi, t + 40, f'{t:,}'.replace(',', ' '), ha='center', fontsize=12)
    for xi, t in zip(x + w / 2, K): b.text(xi, t + 40, f'{t:,}'.replace(',', ' '), ha='center', fontsize=12)
    b.text(0, 2250, 'EKF + LSTM\nтяжелее на 368 %', ha='center', fontsize=11.5); b.text(1, 3700, 'EKF + LSTM\nтяжелее на 77 %', ha='center', fontsize=11.5)
    b.set_xticks(x); b.set_xticklabels(groups); b.set_ylim(0, 4300); b.legend(frameon=False, loc='upper left'); b.grid(axis='x', visible=False)
    b.set_title('Вся схема целиком (LSTM запускается 1 раз в секунду)', loc='left', fontweight='bold', fontsize=12.5)
    fig.suptitle('Вычислительная нагрузка (оценка по числу операций)', x=0.07, y=1.02, ha='left', fontsize=15, fontweight='bold')
    save(fig, name)


if __name__ == '__main__':
    bars(1000, '01_сравнение_методов.png'); table(1000, '02_таблица_1000.png')
    table(0, '03_таблица_0.png'); table(3000, '04_таблица_3000.png')
    robust('05_рост_дрейфа_гироскопа.png'); complexity('06_число_операций.png')
