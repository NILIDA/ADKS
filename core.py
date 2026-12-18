#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core.py — общее ядро гибридного алгоритма «Махони + LSTM-скорость» (только numpy/scipy, без torch).

Схема (см. глава 3):
  1. Фильтр Махони по (ω, a) даёт ориентацию q_mah (крен/тангаж держатся по гравитации).
  2. Данные переводятся в систему, выровненную по гравитации и «обезличенную» по курсу
     (gravity-aligned, heading-free): из R_wb убирается рыскание, остаются только крен и тангаж.
  3. LSTM по окну (1 с) предсказывает вектор скорости в этой же системе  v_local.
  4. Положение получается ОДНИМ интегрированием: p_k = p_{k-1} + Rz(yaw_k) · v_local_k · dt.

Система координат: мировая — z вверх (как в EuRoC/Vicon), акселерометр в покое измеряет +g по «вверх».
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp

G = 9.80665
FS = 100                       # рабочая частота, Гц (EuRoC 200 Гц → усреднение пар отсчётов)
DT = 1.0 / FS
WINDOW = 100                   # 1 секунда
FEAT_DIM = 15
SEQ_TRAIN = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium']
SEQ_VAL = ['MH_04_difficult']
SEQ_TEST = ['MH_05_difficult']
ALL_SEQ = SEQ_TRAIN + SEQ_VAL + SEQ_TEST

IMU_COLS = ['t', 'wx', 'wy', 'wz', 'ax', 'ay', 'az']
GT_COLS = ['t', 'px', 'py', 'pz', 'qw', 'qx', 'qy', 'qz', 'vx', 'vy', 'vz',
           'bwx', 'bwy', 'bwz', 'bax', 'bay', 'baz']


# ------------------------------------------------------------------ Махони
class Mahony:
    """Нелинейный комплементарный фильтр Махони (z вверх, a ≈ +g при покое).

    ВАЖНО: пропорциональная и интегральная добавки входят в скорректированную угловую
    скорость с ОДНИМ знаком:  ω_c = ω + Kp·e + b,  b' = Ki·e.  (В старом коде интеграл
    вычитался — положительная обратная связь, смещение «убегало» до ~5 °/с.)
    """

    def __init__(self, dt=DT, kp=0.5, ki=0.01):
        self.dt, self.kp, self.ki = dt, kp, ki
        self.q = [1.0, 0.0, 0.0, 0.0]
        self.b = [0.0, 0.0, 0.0]

    def init(self, acc, yaw0=0.0):
        n = math.sqrt(sum(a * a for a in acc)) or 1.0
        ax, ay, az = (a / n for a in acc)
        roll = math.atan2(ay, az)
        pitch = math.atan2(-ax, math.hypot(ay, az))
        x, y, z, w = R.from_euler('ZYX', [yaw0, pitch, roll]).as_quat()
        self.q = [w, x, y, z]

    def update(self, gyro, acc):
        q0, q1, q2, q3 = self.q
        n = math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2)
        ex = ey = ez = 0.0
        if n > 1e-6:
            ax, ay, az = acc[0] / n, acc[1] / n, acc[2] / n
            vx = 2.0 * (q1 * q3 - q0 * q2)
            vy = 2.0 * (q0 * q1 + q2 * q3)
            vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
            ex, ey, ez = ay * vz - az * vy, az * vx - ax * vz, ax * vy - ay * vx
        dt = self.dt
        b = self.b
        b[0] += self.ki * ex * dt; b[1] += self.ki * ey * dt; b[2] += self.ki * ez * dt
        for i in range(3):
            b[i] = min(0.5, max(-0.5, b[i]))
        gx = gyro[0] + self.kp * ex + b[0]
        gy = gyro[1] + self.kp * ey + b[1]
        gz = gyro[2] + self.kp * ez + b[2]
        h = 0.5 * dt
        nq0 = q0 + h * (-q1 * gx - q2 * gy - q3 * gz)
        nq1 = q1 + h * (q0 * gx + q2 * gz - q3 * gy)
        nq2 = q2 + h * (q0 * gy - q1 * gz + q3 * gx)
        nq3 = q3 + h * (q0 * gz + q1 * gy - q2 * gx)
        s = 1.0 / math.sqrt(nq0 ** 2 + nq1 ** 2 + nq2 ** 2 + nq3 ** 2)
        self.q = [nq0 * s, nq1 * s, nq2 * s, nq3 * s]
        return self.q


# ------------------------------------------------------------------ данные
# Постоянная ошибка акселерометра UZH (оси тела, м/с²). Оценена ТОЛЬКО по обучающим полётам
# (diag_uzh.py): indoor 3/5/6, outdoor_forward_1, outdoor_45_1. Для val/test берётся та же поправка.
UZH_ACC_BIAS = {'uzh_indoor_forward': (1.25, -0.51, 0.00),
                'uzh_outdoor_forward': (2.65, -0.70, -0.05),
                'uzh_outdoor_45': (0.83, -0.62, -0.87)}

def _find_csv(folder: Path) -> Path:
    p = folder / 'data.csv'
    if p.exists():
        return p
    c = sorted(x for x in folder.glob('*.csv') if not x.name.startswith('.#'))
    if not c:
        raise FileNotFoundError(f'нет *.csv в {folder}')
    return c[0]


def yaw_of(Rm: np.ndarray) -> np.ndarray:
    """Рыскание (ZYX) из матриц поворота (N,3,3)."""
    return np.arctan2(Rm[:, 1, 0], Rm[:, 0, 0])


def rot_z(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.zeros((len(yaw), 3, 3))
    Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c; Rz[:, 2, 2] = 1.0
    return Rz


def build_features(gyro: np.ndarray, acc: np.ndarray, R_wb: np.ndarray) -> np.ndarray:
    """15 признаков: a_g, ω_g (gravity-aligned, без курса), a_b, ω_b (тело), g_b (вектор «вверх» в теле)."""
    Rz_inv = rot_z(-yaw_of(R_wb))
    R_gb = Rz_inv @ R_wb                       # только крен/тангаж
    a_g = np.einsum('nij,nj->ni', R_gb, acc)
    w_g = np.einsum('nij,nj->ni', R_gb, gyro)
    g_b = R_wb[:, 2, :]                        # R_wb^T · e_z
    return np.concatenate([a_g, w_g, acc, gyro, g_b], axis=1).astype(np.float32)


def features_step(gyro, acc, R_wb):
    """Признаки одного отсчёта (для потокового режима) — совпадают с build_features."""
    return build_features(np.asarray(gyro, float)[None], np.asarray(acc, float)[None],
                          np.asarray(R_wb, float)[None])[0]


def load_sequence(data_root, name, gyro_bias_dph=500.0, acc_mode='raw', seed=0,
                  kp=0.5, ki=0.01, acc_bias_std=0.0):
    """Загрузка последовательности EuRoC, подготовка данных на 100 Гц.

    gyro_bias_dph — смещение гироскопа (°/ч), которое добавляется ПОСЛЕ удаления истинного
                    смещения EuRoC (как в главе 2: контролируемый сценарий дрейфа).
    acc_mode      — 'raw' (оставить смещение акселерометра EuRoC) | 'clean' (убрать истинное).
    """
    root = Path(data_root) / name / 'mav0' / 'imu0'
    imu = pd.read_csv(_find_csv(root), comment='#', header=None, names=IMU_COLS)
    gt_dir = root / 'state_groundtruth_estimate0'
    if not gt_dir.exists():                      # оригинальная раскладка EuRoC (V1_*, V2_*): mav0/state_groundtruth_estimate0
        gt_dir = Path(data_root) / name / 'mav0' / 'state_groundtruth_estimate0'
    gt = pd.read_csv(_find_csv(gt_dir), comment='#', header=None, names=GT_COLS)
    t_imu = imu['t'].values / 1e9
    t_gt = gt['t'].values / 1e9
    m = (t_imu >= t_gt[0] + 0.01) & (t_imu <= t_gt[-1] - 0.01)
    imu = imu.loc[m].reset_index(drop=True)
    t_imu = t_imu[m]

    interp = lambda c: np.interp(t_imu, t_gt, gt[c].values)
    gyro = imu[['wx', 'wy', 'wz']].values - np.column_stack([interp('bwx'), interp('bwy'), interp('bwz')])
    acc = imu[['ax', 'ay', 'az']].values
    if acc_mode == 'clean':
        acc = acc - np.column_stack([interp('bax'), interp('bay'), interp('baz')])
    for prefix, bias in UZH_ACC_BIAS.items():
        if name.startswith(prefix):
            acc = acc - np.array(bias)
    gyro = gyro + np.deg2rad(gyro_bias_dph) / 3600.0
    if acc_bias_std > 0:      # аугментация: случайное постоянное смещение акселерометра, м/с²
        acc = acc + np.random.default_rng(seed + 12345).normal(0.0, acc_bias_std, 3)

    # 200 Гц -> 100 Гц усреднением пар отсчётов
    n2 = (len(t_imu) // 2) * 2
    avg = lambda x: 0.5 * (x[0:n2:2] + x[1:n2:2])
    t, gyro, acc = avg(t_imu), avg(gyro), avg(acc)

    rot_gt = R.from_quat(gt[['qx', 'qy', 'qz', 'qw']].values)
    R_gt = Slerp(t_gt, rot_gt)(t).as_matrix()
    p_gt = np.column_stack([np.interp(t, t_gt, gt[c]) for c in ('px', 'py', 'pz')])
    v_gt = np.column_stack([np.interp(t, t_gt, gt[c]) for c in ('vx', 'vy', 'vz')])
    yaw_gt = yaw_of(R_gt)

    # Махони; начальный курс известен (как «начальная выставка» в главе 2)
    rng = np.random.default_rng(seed)
    mf = Mahony(DT, kp, ki)
    mf.init(acc[0], yaw0=float(yaw_gt[0]))
    N = len(t)
    q = np.zeros((N, 4))
    for i in range(N):
        q[i] = mf.update(gyro[i], acc[i])
    R_mah = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    yaw_mah = yaw_of(R_mah)

    feats = build_features(gyro, acc, R_mah)
    v_local = np.einsum('nij,nj->ni', rot_z(-yaw_gt), v_gt).astype(np.float32)   # цель обучения
    return dict(name=name, t=t, gyro=gyro, acc=acc, R_mah=R_mah, yaw_mah=yaw_mah,
                feats=feats, v_local=v_local, p_gt=p_gt, v_gt=v_gt, R_gt=R_gt, yaw_gt=yaw_gt, N=N)


def make_windows(seq, window=WINDOW, stride=2):
    """Индексы концов окон -> (X [n,window,15], y [n,3])."""
    ends = np.arange(window - 1, seq['N'], stride)
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]
    return seq['feats'][idx], seq['v_local'][ends], ends


# ------------------------------------------------------------------ навигация
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def integrate_baseline(seq, s, e, offset_yaw):
    """Классика: Махони + двойное интегрирование ускорения. Старт: p, v из эталона (щедрый базис)."""
    Rw = rot_z(np.full(e - s + 1, offset_yaw)) @ seq['R_mah'][s:e + 1]
    a_w = np.einsum('nij,nj->ni', Rw, seq['acc'][s:e + 1]) - np.array([0, 0, G])
    v = seq['v_gt'][s].copy(); p = seq['p_gt'][s].copy()
    P = np.zeros((e - s + 1, 3)); P[0] = p
    for k in range(1, e - s + 1):
        v = v + a_w[k] * DT
        p = p + v * DT
        P[k] = p
    return P


def integrate_hybrid(seq, v_local_pred, s, e, offset_yaw, yaw_mode='mahony'):
    """Гибрид: p_k = p_{k-1} + Rz(yaw_k)·v_local_k·dt (одно интегрирование).
    yaw_mode: 'mahony' (реальный режим: курс по Махони, с выравниванием в начале сегмента)
              'oracle' (курс эталона — изолирует ошибку самой сети)."""
    yaw = seq['yaw_mah'][s:e + 1] + offset_yaw if yaw_mode == 'mahony' else seq['yaw_gt'][s:e + 1]
    v_w = np.einsum('nij,nj->ni', rot_z(yaw), v_local_pred[s:e + 1])
    P = np.zeros((e - s + 1, 3)); p = seq['p_gt'][s].copy(); P[0] = p
    for k in range(1, e - s + 1):
        p = p + v_w[k] * DT
        P[k] = p
    return P


def segment_errors(seq, v_pred, T_sec, step_sec=None, first=WINDOW - 1):
    """Ошибка положения на конце сегментов длины T для базиса и гибрида (старт сегмента — по эталону)."""
    L = int(T_sec * FS)
    step = int((step_sec or T_sec / 2) * FS)
    res = {'baseline': [], 'hybrid': [], 'hybrid_oracle_yaw': [], 'zero_velocity': [], 'start': []}
    for s in range(first, seq['N'] - L, step):
        e = s + L
        off = wrap(seq['yaw_gt'][s] - seq['yaw_mah'][s])
        gt_end = seq['p_gt'][e]
        res['baseline'].append(np.linalg.norm(integrate_baseline(seq, s, e, off)[-1] - gt_end))
        res['hybrid'].append(np.linalg.norm(integrate_hybrid(seq, v_pred, s, e, off, 'mahony')[-1] - gt_end))
        res['hybrid_oracle_yaw'].append(np.linalg.norm(integrate_hybrid(seq, v_pred, s, e, off, 'oracle')[-1] - gt_end))
        res['zero_velocity'].append(np.linalg.norm(seq['p_gt'][s] - gt_end))   # «стоим на месте»: контроль
        res['start'].append(s)
    return {k: np.array(v) for k, v in res.items()}


def summarize(vals):
    vals = np.asarray(vals)
    return dict(mean=float(vals.mean()), rmse=float(np.sqrt((vals ** 2).mean())),
                median=float(np.median(vals)), max=float(vals.max()), n=int(len(vals)))
