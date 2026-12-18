# Делает compare_methods_cl.py = compare_methods.py + замкнутый контур Махони+LSTM в нашем протоколе (потеря ГНСС 10/30/60 с).
# Исходные compare_methods.py и closed_loop.py НЕ меняются.
src = open('compare_methods.py', encoding='utf-8').read()

a1 = "    pred = pr(seq)\n"
assert a1 in src, 'не найден якорь pred = pr(seq)'
inj1 = (a1 +
"""    import closed_loop as CL
    cl_predict, cl_win = CL.load_predictor(ckpts)
    cl = {}
    for m in CL_MODES:           # замкнутый контур прогоняется по ВСЕМУ полёту, как на борту
        Rs, V = CL.run(seq, m, cl_predict, cl_win)
        cl[m] = (dict(seq, R_mah=Rs, yaw_mah=core.yaw_of(Rs)), V)
""")
src = src.replace(a1, inj1, 1)

a2 = "                for hz in holds:\n"
assert a2 in src, 'не найден якорь for hz in holds'
inj2 = ("                for m in CL_MODES:\n"
        "                    res['cl_' + m] = err(mahony_lstm_latch(cl[m][0], cl[m][1], s, e, gt + pn, seq['v_gt'] + vn, fk_all))\n")
src = src.replace(a2, inj2 + a2, 1)

a3 = "WARMUP_S = "
assert a3 in src
src = src.replace(a3, "CL_MODES = ['mahony', 'gate', 'lstm', 'lstm_gate']   # mahony = контроль: LSTM на 10 Гц без обратной связи\n" + a3, 1)
open('compare_methods_cl.py', 'w', encoding='utf-8').write(src)
print('ok -> compare_methods_cl.py')
