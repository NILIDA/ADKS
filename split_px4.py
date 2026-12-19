# -*- coding: utf-8 -*-
r"""Делит логи PX4 на обучение / валидацию / тест и печатает готовую команду обучения.

  python split_px4.py --data-root euroc
Тест: px4_2d1573c5 (как раньше) + 4 новых лога. Валидация: px4_9fa337d2 + 3 новых. Остальные идут в обучение.
Делит ПО ЛОГАМ (не по времени), зерно фиксировано, поэтому разбиение воспроизводимо.
Тестовые логи в обучении и подборе не участвуют, оценивай по ним один раз в конце.
"""
import argparse, os, random

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='euroc')
    ap.add_argument('--n-test', type=int, default=4)
    ap.add_argument('--n-val', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=r'runs\px4_new.pt')
    a = ap.parse_args()
    names = sorted(d for d in os.listdir(a.data_root)
                   if d.startswith('px4_') and os.path.exists(os.path.join(a.data_root, d, 'mav0', 'imu0', 'data.csv')))
    old_test, old_val = 'px4_2d1573c5', 'px4_9fa337d2'
    slow = ('px4_a0f7ad42', 'px4_60f0a65f')   # старые почти неподвижные/медленные: только в обучение
    rest = [n for n in names if n not in (old_test, old_val) + slow]
    random.Random(a.seed).shuffle(rest)
    test = ([old_test] if old_test in names else []) + rest[:a.n_test]
    val = ([old_val] if old_val in names else []) + rest[a.n_test:a.n_test + a.n_val]
    train = [n for n in names if n not in test and n not in val]
    print(f'всего {len(names)}: обучение {len(train)}, валидация {len(val)}, тест {len(test)}\n')
    print('ТЕСТ (трогать только в конце):', ' '.join(test))
    print('ВАЛИДАЦИЯ:', ' '.join(val), '\n')
    print('Команда обучения (рецепт как у D_reg_s2: 1 слой, h=32, окно 3 с):\n')
    print('python train_velocity_lstm.py --data-root %s --hidden 32 --layers 1 --window 300 --pool 10 '
          '--dropout 0.3 --head-dropout 0.3 --wd 0.01 --noise 0.15 --biases 0 2000 --acc-bias-aug 0 '
          '--stride 16 --epochs 40 --patience 6 --output %s '
          '--train-seqs %s --val-seqs %s\n' % (a.data_root, a.out, ' '.join(train), ' '.join(val)))
    print('Оценка по тесту (один раз, после обучения):\n')
    print('python confidence_shrink.py --ckpt %s --seqs %s --bias 1000 --T 10 30 60' % (a.out, ' '.join(test)))
