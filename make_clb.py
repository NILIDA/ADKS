# Делает closed_loop_b.py = closed_loop.py + параметр --bias (смещение гироскопа, °/ч). Исходный файл не меняется.
s = open('closed_loop.py', encoding='utf-8').read()
a1 = "    ap.add_argument('--sigma', type=float, default=1.0)\n"
a2 = "core.load_sequence(a.data_root, name, 0.0, 'raw')"
assert a1 in s and a2 in s, 'якоря не найдены'
s = s.replace(a1, a1 + "    ap.add_argument('--bias', type=float, default=0.0, help='смещение гироскопа, °/ч')\n", 1)
s = s.replace(a2, "core.load_sequence(a.data_root, name, a.bias, 'raw')", 1)
open('closed_loop_b.py', 'w', encoding='utf-8').write(s)
print('ok -> closed_loop_b.py')
