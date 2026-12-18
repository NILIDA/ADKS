# -*- coding: utf-8 -*-
"""
ekf.py — 15-состоянный EKF для БИНС (error-state, слабосвязанная схема INS/GNSS), только numpy.

Система координат как в core.py: мир — z вверх, акселерометр в покое измеряет +g по «вверх».
Номинальное состояние: q (тело→мир), v, p, b_g, b_a.  Вектор ошибки (15): δθ (в осях тела), δv, δp, δb_g, δb_a.

Измерения:
  * gnss_update(...)      — положение и скорость от ГНСС (в экспериментах имитируются по эталону + шум);
  * velocity_update(...)  — «псевдо-измерение» скорости от LSTM (режим EKF + LSTM при пропадании ГНСС).
"""
import math
import numpy as np

G = 9.80665
GRAV = np.array([0.0, 0.0, G])
I3 = np.eye(3)


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_exp(phi):
    """Кватернион поворота на вектор phi (рад), phi — в осях тела."""
    n = math.sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2])
    if n < 1e-12:
        q = np.array([1.0, 0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2]])
    else:
        s = math.sin(0.5 * n) / n
        q = np.array([math.cos(0.5 * n), s * phi[0], s * phi[1], s * phi[2]])
    return q / np.linalg.norm(q)


def q_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_q(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def yaw_of_q(q):
    w, x, y, z = q
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


# Параметры шума по умолчанию: паспорт ADIS16448 из EuRoC (sensor.yaml) с запасом на нестабильность
# и вибрации; НЕ подгонялись под тестовый полёт.
DEFAULT_PARAMS = dict(
    gyro_noise=1.7e-4 * 5,      # рад/с/√Гц
    acc_noise=2.0e-3 * 5,       # м/с²/√Гц
    gyro_rw=1.9e-5 * 5,         # рад/с²/√Гц
    acc_rw=3.0e-3 * 5,          # м/с³/√Гц
    P0_att=math.radians(2.0), P0_vel=0.2, P0_pos=2.0, P0_bg=0.01, P0_ba=0.2,
)


class ESKF:
    def __init__(self, R0, p0, v0, dt, params=None, bg0=None, ba0=None):
        self.prm = dict(DEFAULT_PARAMS, **(params or {}))
        self.dt = dt
        self.q = R_to_q(R0)
        self.p = np.array(p0, float)
        self.v = np.array(v0, float)
        self.bg = np.zeros(3) if bg0 is None else np.array(bg0, float)
        self.ba = np.zeros(3) if ba0 is None else np.array(ba0, float)
        P = self.prm
        self.P = np.diag(np.r_[[P['P0_att'] ** 2] * 3, [P['P0_vel'] ** 2] * 3, [P['P0_pos'] ** 2] * 3,
                               [P['P0_bg'] ** 2] * 3, [P['P0_ba'] ** 2] * 3])
        self.Q = np.diag(np.r_[[P['gyro_noise'] ** 2 * dt] * 3, [P['acc_noise'] ** 2 * dt] * 3, [0.0] * 3,
                               [P['gyro_rw'] ** 2 * dt] * 3, [P['acc_rw'] ** 2 * dt] * 3])
        self.F = np.eye(15)
        self.F[6:9, 3:6] = I3 * dt
        self.F[0:3, 9:12] = -I3 * dt

    # ---- копирование состояния (для ветвления сценариев пропадания ГНСС)
    def copy(self):
        c = ESKF.__new__(ESKF)
        c.prm, c.dt, c.Q = self.prm, self.dt, self.Q
        c.q, c.p, c.v, c.bg, c.ba, c.P = (self.q.copy(), self.p.copy(), self.v.copy(),
                                          self.bg.copy(), self.ba.copy(), self.P.copy())
        c.F = self.F.copy()
        return c

    @property
    def R(self):
        return q_to_R(self.q)

    @property
    def yaw(self):
        return yaw_of_q(self.q)

    def predict(self, gyro, acc, cov=True):
        dt = self.dt
        w = gyro - self.bg
        f = acc - self.ba
        R = q_to_R(self.q)
        a_w = R @ f - GRAV
        if cov:
            F = self.F
            F[0:3, 0:3] = I3 - skew(w) * dt
            F[3:6, 0:3] = -(R @ skew(f)) * dt
            F[3:6, 12:15] = -R * dt
            self.P = F @ self.P @ F.T + self.Q
        self.p = self.p + self.v * dt + 0.5 * a_w * dt * dt
        self.v = self.v + a_w * dt
        q = q_mul(self.q, q_exp(w * dt))
        self.q = q / np.linalg.norm(q)

    def _update(self, H, z_minus_h, Rm):
        P = self.P
        S = H @ P @ H.T + Rm
        K = np.linalg.solve(S, H @ P).T          # P Hᵀ S⁻¹ (S симметрична)
        dx = K @ z_minus_h
        IKH = np.eye(15) - K @ H
        self.P = IKH @ P @ IKH.T + K @ Rm @ K.T   # форма Джозефа
        self.P = 0.5 * (self.P + self.P.T)
        q = q_mul(self.q, q_exp(dx[0:3]))
        self.q = q / np.linalg.norm(q)
        self.v = self.v + dx[3:6]
        self.p = self.p + dx[6:9]
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]

    def gnss_update(self, p_meas, v_meas, sig_p, sig_v):
        H = np.zeros((6, 15)); H[0:3, 6:9] = I3; H[3:6, 3:6] = I3
        z = np.r_[p_meas - self.p, v_meas - self.v]
        Rm = np.diag(np.r_[np.asarray(sig_p) ** 2, [sig_v ** 2] * 3])
        self._update(H, z, Rm)

    def velocity_update(self, v_world_meas, sig_v):
        """Псевдо-измерение скорости (мировая система), например от LSTM: z = Rz(yaw_ekf)·v_lstm."""
        H = np.zeros((3, 15)); H[:, 3:6] = I3
        self._update(H, v_world_meas - self.v, np.eye(3) * sig_v ** 2)
