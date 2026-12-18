# Делает compare_methods_bud.py: «бюджет ошибки» — что именно ограничивает точность Махони+LSTM.
# В тех же сегментах подменяются по очереди: курс -> эталонный, скорость -> эталонная, оба -> эталонные.
src = open('compare_methods.py', encoding='utf-8').read()
a = "                for hz in holds:\n"
assert a in src, 'не найден якорь for hz in holds'
inj = ("                sq_b = dict(seq, yaw_mah=seq['yaw_gt'])\n"
       "                res['bud_yaw_gt'] = err(mahony_lstm_latch(sq_b, pred, s, e, gt + pn, seq['v_gt'] + vn, fk_all))\n"
       "                res['bud_vel_gt'] = err(mahony_lstm_latch(seq, seq['v_local'], s, e, gt + pn, seq['v_gt'] + vn, fk_all))\n"
       "                res['bud_both_gt'] = err(mahony_lstm_latch(sq_b, seq['v_local'], s, e, gt + pn, seq['v_gt'] + vn, fk_all))\n")
src = src.replace(a, inj + a, 1)
open('compare_methods_bud.py', 'w', encoding='utf-8').write(src)
print('ok -> compare_methods_bud.py')
