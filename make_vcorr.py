# Делает compare_methods_vc.py: Махони+LSTM с поправкой скорости по последней скорости ГНСС (затухающей).
# Исходные файлы НЕ меняются.
src = open('compare_methods.py', encoding='utf-8').read()
func = '''
def mahony_lstm_vcorr(seq, pred, s, e, zp, zv, fk, tau=15.0, W_s=3, yaw_win_s=20):
    """Как mahony_lstm_latch, но в момент потери ГНСС меряем ошибку LSTM относительно скорости ГНСС (последние W_s с)
    и вычитаем её с затуханием exp(-t/tau). tau<=0 -> без затухания (постоянная поправка)."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c, sn = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax, ay = c * pred[ks, 0] - sn * pred[ks, 1], sn * pred[ks, 0] + c * pred[ks, 1]
    bx, by = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx, by) > 0.2
    off = np.arctan2(np.sum((ax * by - ay * bx)[mv]), np.sum((ax * bx + ay * by)[mv])) if mv.any() else 0.0
    kw = fk[(fk >= s - int(W_s * core.FS)) & (fk <= s)]
    yk = seq['yaw_mah'][kw] + off
    ck, sk = np.cos(yk), np.sin(yk)
    v_loc = np.stack([ck * zv[kw, 0] + sk * zv[kw, 1], -sk * zv[kw, 0] + ck * zv[kw, 1], zv[kw, 2]], 1)
    delta = np.mean(v_loc - pred[kw], axis=0)
    idx = np.arange(k0, e + 1)
    dec = np.where(idx > s, np.exp(-(idx - s) / (tau * core.FS)) if tau > 0 else 1.0, 0.0)
    pc = pred[k0:e + 1] + dec[:, None] * delta
    yaw = seq['yaw_mah'][k0:e + 1] + off
    cc, ss = np.cos(yaw), np.sin(yaw)
    vw = np.stack([cc * pc[:, 0] - ss * pc[:, 1], ss * pc[:, 0] + cc * pc[:, 1], pc[:, 2]], 1)
    S = np.cumsum(vw * core.DT, axis=0)
    p0 = np.mean([zp[k] + (S[s - k0] - S[k - k0]) for k in kw], axis=0)
    return p0 + S[e - k0] - S[s - k0]

'''
a = "def ekf_outage("
assert a in src
src = src.replace(a, func + "\n" + a, 1)
b = "                for hz in holds:\n"
assert b in src, 'не найден якорь for hz in holds'
inj = ("                for tv in (5.0, 15.0, 40.0):\n"
       "                    res['vc|%g' % tv] = err(mahony_lstm_vcorr(seq, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all, tau=tv))\n")
src = src.replace(b, inj + b, 1)
open('compare_methods_vc.py', 'w', encoding='utf-8').write(src)
print('ok -> compare_methods_vc.py')
