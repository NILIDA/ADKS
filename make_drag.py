# Делает compare_methods_drag.py: Махони + LSTM + физическая оценка скорости по сопротивлению винтов
# с КАЛИБРОВКОЙ В ПОЛЁТЕ по последним секундам ГНСС и слиянием по надёжности (без EKF).
# Исходные файлы НЕ меняются.
src = open('compare_methods.py', encoding='utf-8').read()
func = '''
def mahony_lstm_drag(seq, pred, s, e, zp, zv, fk, W_cal=20.0, infl=1.5, n_sm=50, kmin=0.05, W_s=3, yaw_win_s=20):
    """Скорость в осях тела по оси x,y: v_d = -(a_b - c)/k  (a_b: акселерометр, сглаженный за n_sm отсчётов, причинно).
    c, k подгоняются МНК за последние W_cal с ГНСС (скорость ГНСС переведена в оси тела).
    Слияние с LSTM по каждой оси: w = s_L^2 / (s_L^2 + (infl*s_D)^2), где s_L, s_D - ошибки LSTM и физ. оценки
    относительно ГНСС в окне калибровки. Ось z остаётся от LSTM."""
    k0 = max(0, s - int(yaw_win_s * core.FS))
    ks = fk[(fk >= k0) & (fk <= s)]
    c_, sn_ = np.cos(seq['yaw_mah'][ks]), np.sin(seq['yaw_mah'][ks])
    ax_, ay_ = c_ * pred[ks, 0] - sn_ * pred[ks, 1], sn_ * pred[ks, 0] + c_ * pred[ks, 1]
    bx_, by_ = zv[ks, 0], zv[ks, 1]
    mv = np.hypot(bx_, by_) > 0.2
    off = np.arctan2(np.sum((ax_ * by_ - ay_ * bx_)[mv]), np.sum((ax_ * bx_ + ay_ * by_)[mv])) if mv.any() else 0.0
    p0 = mahony_lstm_latch(seq, pred, s, s, zp, zv, fk)
    i0 = max(0, s - int(W_cal * core.FS) - n_sm)
    acc = seq['acc'][i0:e + 1]
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(acc, axis=0)])
    a_s = np.empty_like(acc)
    for j in range(len(acc)):
        lo = max(0, j + 1 - n_sm)
        a_s[j] = (cs[j + 1] - cs[lo]) / (j + 1 - lo)
    Rz = core.rot_z(np.full(e - i0 + 1, off))
    Rbw = Rz @ seq['R_mah'][i0:e + 1]
    yaw = seq['yaw_mah'][i0:e + 1] + off
    cc, ss = np.cos(yaw), np.sin(yaw)
    pl = pred[i0:e + 1]
    vw_l = np.stack([cc * pl[:, 0] - ss * pl[:, 1], ss * pl[:, 0] + cc * pl[:, 1], pl[:, 2]], 1)
    vb_l = np.einsum('nji,nj->ni', Rbw, vw_l)                      # LSTM в осях тела
    kc = fk[(fk >= s - int(W_cal * core.FS)) & (fk <= s)] - i0
    kc = kc[kc >= 0]
    vb_g = np.einsum('nji,nj->ni', Rbw[kc], zv[kc + i0])           # ГНСС в осях тела
    wts = np.zeros(2); cc_, kk_ = np.zeros(2), np.ones(2)
    if len(kc) >= 20:
        for ax in (0, 1):
            A = np.column_stack([np.ones(len(kc)), vb_g[:, ax]])
            coef, *_ = np.linalg.lstsq(A, a_s[kc, ax], rcond=None)
            k_ = -coef[1]
            if k_ < kmin:
                continue
            vd = -(a_s[kc, ax] - coef[0]) / k_
            sD = np.sqrt(np.mean((vd - vb_g[:, ax]) ** 2)) * infl
            sL = np.sqrt(np.mean((vb_l[kc, ax] - vb_g[:, ax]) ** 2))
            wts[ax] = sL ** 2 / (sL ** 2 + sD ** 2 + 1e-9)
            cc_[ax], kk_[ax] = coef[0], k_
    o = s - i0 + 1
    vb = vb_l[o:].copy()
    for ax in (0, 1):
        if wts[ax] > 0:
            vd = -(a_s[o:, ax] - cc_[ax]) / kk_[ax]
            vb[:, ax] = wts[ax] * vd + (1 - wts[ax]) * vb[:, ax]
    vw = np.einsum('nij,nj->ni', Rbw[o:], vb)
    return p0 + vw.sum(axis=0) * core.DT

'''
a = "def ekf_outage("
assert a in src
src = src.replace(a, func + "\n" + a, 1)
b = "                for hz in holds:\n"
assert b in src, 'не найден якорь for hz in holds'
inj = ("                for wc in (20.0, 40.0):\n"
       "                    res['drag|%g' % wc] = err(mahony_lstm_drag(seq, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all, W_cal=wc))\n")
src = src.replace(b, inj + b, 1)
open('compare_methods_drag.py', 'w', encoding='utf-8').write(src)
print('ok -> compare_methods_drag.py')
