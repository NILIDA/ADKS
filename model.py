# -*- coding: utf-8 -*-
"""Нейросеть LSTM-оценщик скорости и потоковый предиктор (требуется PyTorch)."""
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import core


class LSTMVelocity(nn.Module):
    """Окно признаков [B, W, 15] -> скорость в gravity-aligned системе [B, 3], м/с."""

    def __init__(self, in_dim=core.FEAT_DIM, hidden=128, layers=2, dropout=0.1, pool=1, head_dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(head_dropout)     # без параметров: старые чекпоинты (f1.pt) загружаются как раньше
        self.pool = pool                         # pool>1: вход усредняется блоками по pool отсчётов (100 Гц -> 100/pool Гц)
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x):
        if self.pool > 1:
            B, T, F = x.shape
            n = T // self.pool
            x = x[:, T - n * self.pool:].reshape(B, n, self.pool, F).mean(2)
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1]))


def load_checkpoint(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck['config']
    model = LSTMVelocity(core.FEAT_DIM, cfg['hidden'], cfg['layers'], 0.0, cfg.get('pool', 1)).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, ck['mean'].astype(np.float32), ck['std'].astype(np.float32), cfg


@torch.no_grad()
def predict_sequence(model, mean, std, seq, window=core.WINDOW, batch=512, device='cpu'):
    """Скорость v_local для каждого отсчёта последовательности (первые window-1 — копия первого прогноза)."""
    feats = (seq['feats'] - mean) / std
    ends = np.arange(window - 1, seq['N'])
    pred = np.zeros((seq['N'], 3), np.float32)
    ar = np.arange(window - 1, -1, -1)
    for i in range(0, len(ends), batch):
        e = ends[i:i + batch]
        x = torch.from_numpy(feats[e[:, None] - ar[None, :]]).to(device)
        pred[e] = model(x).cpu().numpy()
    pred[:window - 1] = pred[window - 1]
    return pred


class StreamingVelocity:
    """Потоковый режим (для полётного контроллера/симулятора): update(gyro, acc, R_wb) -> v_local или None."""

    def __init__(self, ckpt_path, device='cpu'):
        self.model, self.mean, self.std, cfg = load_checkpoint(ckpt_path, device)
        self.window, self.device = cfg['window'], device
        self.buf = deque(maxlen=self.window)

    def reset(self):
        self.buf.clear()

    @torch.no_grad()
    def update(self, gyro, acc, R_wb):
        self.buf.append((core.features_step(gyro, acc, R_wb) - self.mean) / self.std)
        if len(self.buf) < self.window:
            return None
        x = torch.from_numpy(np.asarray(self.buf, np.float32)[None]).to(self.device)
        return self.model(x)[0].cpu().numpy()
