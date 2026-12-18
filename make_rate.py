# Делает compare_methods_rate.py = compare_methods.py + метод «Махони+LSTM с оценкой скорости дрейфа курса».
# Исходный compare_methods.py НЕ меняется.
import re, sys
src = open('compare_methods.py', encoding='utf-8').read()

func = '''
def mahony_lstm_rate(seq, pred, s, e, zp, zv, fk, lam=1.0, W_s=3, yaw_win_s=20, rate_max_dps=1.0):
    """Как mahony_lstm_latch, но курс = сдвиг + скорость дрейфа * время (прямая по последним 20 с ГНСС).
    lam - доля доверия к найденной скорости (0 = старый метод), rate_max_dps - предел скорости дрейфа, град/с."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c, sn = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax, ay = c * pred[ks, 0] - sn * pred[ks, 1], sn * pred[ks, 0] + c * pred[ks, 1]
    bx, by = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx, by) > 0.2
    if mv.any():
        off0 = np.arctan2(np.sum((ax * by - ay * bx)[mv]), np.sum((ax * bx + ay * by)[mv]))
    else:
        off0 = 0.0
    r = 0.0
    off_s = off0
    if mv.sum() >= 10:
        ph = core.wrap(np.arctan2((ax * by - ay * bx)[mv], (ax * bx + ay * by)[mv]) - off0)
        w = (np.hypot(ax, ay) * np.hypot(bx, by))[mv]
        t = (ks[mv] - s) / core.FS
        sw = w.sum()
        tb, pb = (w * t).sum() / sw, (w * ph).sum() / sw
        var = (w * (t - tb) ** 2).sum() / sw
        if var > 1e-6:
            slope = (w * (t - tb) * (ph - pb)).sum() / sw / var
            lim = np.deg2rad(rate_max_dps)
            r = float(np.clip(lam * slope, -lim, lim))
            off_s = off0 + pb - r * tb
    idx = np.arange(k0, e + 1)
    yaw = seq['yaw_mah'][k0:e + 1] + off_s + r * (idx - s) / core.FS
    cc, ss = np.cos(yaw), np.sin(yaw)
    vw = np.stack([cc * pred[k0:e + 1, 0] - ss * pred[k0:e + 1, 1],
                   ss * pred[k0:e + 1, 0] + cc * pred[k0:e + 1, 1], pred[k0:e + 1, 2]], 1)
    S = np.cumsum(vw * core.DT, axis=0)
    kw = fk[(fk >= s - int(W_s * core.FS)) & (fk <= s)]
    p0 = np.mean([zp[k] + (S[s - k0] - S[k - k0]) for k in kw], axis=0)
    return p0 + S[e - k0] - S[s - k0]

'''
a = "def ekf_outage("
assert a in src
src = src.replace(a, func + "\n" + a, 1)

b = "                for hz in holds:\n"
assert b in src
add = ("                for lam in (0.5, 1.0):\n"
       "                    res['rate|%g' % lam] = err(mahony_lstm_rate(seq, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all, lam=lam))\n")
src = src.replace(b, add + b, 1)
open('compare_methods_rate.py', 'w', encoding='utf-8').write(src)
print('ok -> compare_methods_rate.py')
