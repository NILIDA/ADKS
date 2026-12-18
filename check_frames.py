r"""Проверка сконвертированных полётов (формат EuRoC): согласуются ли
акселерометр, ориентация (GT) и положение (GT) между собой?
Ничего не меняет, только читает.

Запуск:
  python check_frames.py --roots D:\euroc_extra D:\path\to\euroc
  (roots - папки, внутри которых лежат папки полётов с mav0\...)
  необязательно: --names uzh_indoor_forward_9 px4_2d1573c5 MH_05_difficult
"""
import argparse, glob, os
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R, Slerp

G = 9.81

def load(seq_dir):
    imu = pd.read_csv(os.path.join(seq_dir, "mav0", "imu0", "data.csv"))
    gt = pd.read_csv(os.path.join(seq_dir, "mav0", "state_groundtruth_estimate0", "data.csv"))
    imu.columns = [c.strip() for c in imu.columns]
    gt.columns = [c.strip() for c in gt.columns]
    ti = imu.iloc[:, 0].values * 1e-9
    tg = gt.iloc[:, 0].values * 1e-9
    acc = imu[[c for c in imu.columns if c.startswith("a_RS")]].values
    p = gt[[c for c in gt.columns if c.startswith("p_RS")]].values
    q = gt[["q_RS_x []", "q_RS_y []", "q_RS_z []", "q_RS_w []"]].values
    ba = gt[[c for c in gt.columns if c.startswith("b_a_RS")]].values
    t0, t1 = max(ti[0], tg[0]), min(ti[-1], tg[-1])
    t = np.arange(t0, t1, 0.005)
    ii = lambda x, tt: np.column_stack([np.interp(t, tt, x[:, k]) for k in range(x.shape[1])])
    acc = ii(acc, ti) - ii(ba, tg)
    p = ii(p, tg)
    _, u = np.unique(tg, return_index=True)
    rot = Slerp(tg[u], R.from_quat(q[u]))(t)
    return t, acc, p, rot

def skew(v):
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1),
                     np.stack([v[:, 2], z, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], z], 1)], 1)

def analyse(seq_dir):
    t, acc, p, rot = load(seq_dir)
    if len(t) < 2000:
        return None
    Rm = rot.as_matrix()
    win = 81  # 0.4 с
    acc_w = np.einsum("nij,nj->ni", Rm, acc)
    a_meas = np.column_stack([savgol_filter(acc_w[:, k], win, 3) for k in range(3)])
    a_gt = np.column_stack([savgol_filter(p[:, k], win, 3, deriv=2, delta=0.005) for k in range(3)])
    f = a_gt + np.array([0, 0, G])          # что должен мерить акселерометр (в мире)
    w = a_meas - f                          # невязка в мире
    s = slice(100, -100, 20)                # 10 Гц, без краёв
    w, f, Rm_s, am, ag = w[s], f[s], Rm[s], a_meas[s], a_gt[s]
    n = len(w)
    # 1) наклон: угол между "вверх" по GT и по акселерометру в спокойных местах
    quiet = np.linalg.norm(ag, axis=1) < 0.5
    up_gt = np.tile([0, 0, 1.0], (n, 1))
    up_m = am / np.linalg.norm(am, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((up_gt * up_m).sum(1), -1, 1)))
    # 2) модели невязки
    def fit(A):   # A: (n,3,k)
        M = A.reshape(3 * n, -1); y = w.reshape(-1)
        x, *_ = np.linalg.lstsq(M, y, rcond=None)
        res = y - M @ x
        return x, np.sqrt(np.mean(res ** 2))
    I3 = np.tile(np.eye(3), (n, 1, 1))
    A_b = Rm_s                                       # смещение в корпусе
    A_c = I3                                         # смещение в мире (наклон мира)
    A_d = -np.einsum("nij,njk->nik", skew(f), Rm_s)  # поворот датчика относительно GT
    base = np.sqrt(np.mean(w ** 2))
    out = dict(
        name=os.path.basename(seq_dir), dur=t[-1] - t[0], base=base,
        tilt_med=np.median(ang[quiet]) if quiet.sum() > 5 else np.nan,
        tilt_p90=np.percentile(ang[quiet], 90) if quiet.sum() > 5 else np.nan,
        nq=int(quiet.sum()),
        mean_w=w.mean(0),
    )
    xb, out["r_b"] = fit(A_b); out["b"] = xb
    xc, out["r_c"] = fit(A_c); out["c"] = xc
    xd, out["r_d"] = fit(A_d); out["d_deg"] = np.degrees(xd)
    xbd, out["r_bd"] = fit(np.concatenate([A_b, A_d], 2))
    out["bd_d"] = np.degrees(xbd[3:])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    a = ap.parse_args()
    dirs = []
    for r in a.roots:
        for d in sorted(glob.glob(os.path.join(r, "*"))):
            if os.path.exists(os.path.join(d, "mav0", "imu0", "data.csv")):
                if a.names is None or os.path.basename(d) in a.names:
                    dirs.append(d)
    print("| полёт | с | невязка, м/с² | наклон GT vs акс. (спокойно), ° медиана / p90 | после смещения в корпусе | после наклона мира | после поворота датчика | смещение b (корпус), м/с² | поворот δx, δy, ° |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in dirs:
        try:
            o = analyse(d)
        except Exception as e:
            print(f"| {os.path.basename(d)} | ошибка: {e} |"); continue
        if o is None: continue
        print(f"| {o['name']} | {o['dur']:.0f} | {o['base']:.2f} | {o['tilt_med']:.1f} / {o['tilt_p90']:.1f} (n={o['nq']}) | "
              f"{o['r_b']:.2f} | {o['r_c']:.2f} | {o['r_d']:.2f} | "
              f"({o['b'][0]:+.2f}, {o['b'][1]:+.2f}, {o['b'][2]:+.2f}) | "
              f"({o['d_deg'][0]:+.1f}, {o['d_deg'][1]:+.1f}) |")
