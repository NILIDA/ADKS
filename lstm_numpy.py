# -*- coding: utf-8 -*-
"""
lstm_numpy.py — запуск обученной LSTM (чекпоинт .pt из train_velocity_lstm.py) БЕЗ PyTorch.

Нужен только numpy: файл .pt — это zip с pickle и сырыми массивами весов, они читаются вручную,
а прямой проход LSTM(2 слоя) + head считается на numpy. Результат совпадает с PyTorch до ~1e-6.
Используется в compare_methods.py, если torch не установлен.
"""
import io, pickle, zipfile
import numpy as np
import core


class _Storage:
    def __init__(self, arr):
        self.arr = arr


def _rebuild_tensor_v2(storage, offset, size, stride, *a, **k):
    out =np.lib.stride_tricks.as_strided(
        storage.arr[offset:], shape=size, strides=[s * storage.arr.itemsize for s in stride])
    return np.array(out)


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return _rebuild_tensor_v2
        if module == 'torch' and name.endswith('Storage'):
            return np.dtype({'FloatStorage': 'float32', 'DoubleStorage': 'float64',
                             'LongStorage': 'int64'}[name])
        if module == 'collections' and name == 'OrderedDict':
            import collections
            return collections.OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid):
        # ('storage', storage_type(dtype), key, location, numel)
        _, dt, key, _, numel = pid
        raw = self.zf.read(f'{self.prefix}/data/{key}')
        return _Storage(np.frombuffer(raw, dtype=dt, count=numel))


def load_checkpoint_np(path):
    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split('/')[0]
    ck = _Unpickler(io.BytesIO(zf.read(f'{prefix}/data.pkl')), zf, prefix).load()
    sd = {k: np.asarray(v, np.float64) for k, v in ck['state_dict'].items()}
    return dict(sd=sd, mean=np.asarray(ck['mean'], np.float32), std=np.asarray(ck['std'], np.float32),
                cfg=ck['config'])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm_layer(x, w_ih, w_hh, b_ih, b_hh):
    """x: [B,T,I] -> [B,T,H]; порядок гейтов PyTorch: i, f, g, o."""
    B, T, _ = x.shape
    H = w_hh.shape[1]
    h = np.zeros((B, H)); c = np.zeros((B, H))
    xi = x @ w_ih.T + (b_ih + b_hh)
    out = np.empty((B, T, H))
    for t in range(T):
        g = xi[:, t] + h @ w_hh.T
        i, f, gg, o = _sigmoid(g[:, :H]), _sigmoid(g[:, H:2 * H]), np.tanh(g[:, 2 * H:3 * H]), _sigmoid(g[:, 3 * H:])
        c = f * c + i * gg
        h = o * np.tanh(c)
        out[:, t] = h
    return out


def forward(ck, x):
    sd, h = ck['sd'], x.astype(np.float64)
    p = ck['cfg'].get('pool', 1)
    if p > 1:
        B, T, F = h.shape
        n = T // p
        h = h[:, T - n * p:].reshape(B, n, p, F).mean(2)
    for l in range(ck['cfg']['layers']):
        h = _lstm_layer(h, sd[f'lstm.weight_ih_l{l}'], sd[f'lstm.weight_hh_l{l}'],
                        sd[f'lstm.bias_ih_l{l}'], sd[f'lstm.bias_hh_l{l}'])
    z = h[:, -1]
    z = np.maximum(z @ sd['head.0.weight'].T + sd['head.0.bias'], 0.0)
    return z @ sd['head.2.weight'].T + sd['head.2.bias']


def predict_sequence_np(ck, seq, window=None, batch=2048):
    """Аналог model.predict_sequence: скорость v_local для каждого отсчёта."""
    window = window or ck['cfg']['window']
    feats = (seq['feats'] - ck['mean']) / ck['std']
    ends = np.arange(window - 1, seq['N'])
    ar = np.arange(window - 1, -1, -1)
    pred = np.zeros((seq['N'], 3), np.float32)
    for i in range(0, len(ends), batch):
        e = ends[i:i + batch]
        pred[e] = forward(ck, feats[e[:, None] - ar[None, :]])
    pred[:window - 1] = pred[window - 1]
    return pred
