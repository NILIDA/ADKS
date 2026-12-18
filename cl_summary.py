import csv, sys, numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else 'res_cl'
rows = list(csv.DictReader(open(d + '/results_raw.csv', encoding='utf-8')))
M = [('mahony_lstm_gnss', 'Махони+LSTM (как в дипломе)'), ('cl_mahony', 'то же, LSTM 10 Гц (контроль)'),
     ('cl_gate', 'только адаптивный Kp'), ('cl_lstm', 'контур: компенсация по LSTM'), ('cl_lstm_gate', 'контур + адаптивный Kp'),
     ('ekf_lstm|1|0.5', 'EKF+LSTM')]
def table(seqs, title):
    print('\n' + title)
    for b in sorted({float(r['bias_dph']) for r in rows}):
        print(f'  смещение гироскопа {b:g} °/ч                  10 с     30 с     60 с')
        for m, nm in M:
            out = []
            for T in (10, 30, 60):
                x = [float(r['err_m']) for r in rows if r['method'] == m and float(r['bias_dph']) == b
                     and int(float(r['horizon_s'])) == T and (seqs is None or r['seq'] in seqs)]
                out.append(np.sqrt(np.mean(np.square(x))) if x else float('nan'))
            print(f'    {nm:34s} {out[0]:7.2f}  {out[1]:7.2f}  {out[2]:7.2f}')
table(None, 'ВСЕ ПОЛЁТЫ, RMSE, м')
for s in sorted({r['seq'] for r in rows}):
    table({s}, 'Полёт ' + s)
