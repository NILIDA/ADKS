#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_slides_figs.py — только 4 метода: Mahony, EKF, Mahony+LSTM, EKF+LSTM.
Ground Truth используется как эталон для ошибки, в таблицу RMSE не входит.

Пример:
python make_slides_figs.py --csv res_final_5/results_raw.csv --bias 1000 --acc-mode raw --out slides_figs

С ансамблем:
python make_slides_figs.py --csv res_final_5/results_raw.csv ^
  --single-csv res_f1/results_raw.csv ^
  --ensemble-csv res_final_5/results_raw.csv ^
  --bias 1000 --acc-mode raw --out slides_figs
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
})


def load_df(path):
    df = pd.read_csv(path)
    df["method"] = df["method"].astype(str)
    return df


def pick_ekf_key(df, rate=1.0, sig=0.5):
    keys = [m for m in df["method"].unique() if m.startswith("ekf_lstm|")]
    if not keys:
        return "ekf_lstm"
    def score(k):
        p = k.split("|")
        try:
            return abs(float(p[1]) - rate) + abs(float(p[2]) - sig)
        except Exception:
            return 1e9
    return min(keys, key=score)


def rmse(df, method, bias, acc_mode, horizon):
    d = df[
        (df["method"] == method)
        & np.isclose(df["bias_dph"].astype(float), bias)
        & (df["acc_mode"] == acc_mode)
        & (df["horizon_s"] == horizon)
    ]
    if d.empty:
        return np.nan
    return float(np.sqrt(np.mean(d["err_m"].values ** 2)))


def methods_main(ekf_key):
    return [
        ("mahony", "Mahony"),
        ("ekf", "EKF"),
        ("mahony_lstm", "Mahony+LSTM"),
        (ekf_key, "EKF+LSTM"),
    ]


def plot_main(df, ekf_key, bias, acc_mode, out):
    horizons = [10, 30, 60]
    methods = methods_main(ekf_key)
    labels = [lab for _, lab in methods]
    vals = np.array([[rmse(df, m, bias, acc_mode, T) for T in horizons] for m, _ in methods])

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    x = np.arange(len(horizons))
    w = 0.8 / len(methods)
    for i, (m, lab) in enumerate(methods):
        y = vals[i]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, y, w, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{T} с" for T in horizons])
    ax.set_ylabel("RMSE положения, м (log)")
    ax.set_title(f"Ошибка в конце пропадания ГНСС, bias={bias:g} °/ч, acc={acc_mode}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out) / "fig_main_rmse.png", bbox_inches="tight")
    plt.close(fig)


def plot_bias(df, ekf_key, acc_mode, out):
    biases = sorted(df["bias_dph"].astype(float).unique())
    methods = methods_main(ekf_key)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for m, lab in methods:
        y = [rmse(df, m, b, acc_mode, 60) for b in biases]
        ax.semilogy(biases, y, "o-", label=lab)
    ax.set_xlabel("Смещение гироскопа, °/ч")
    ax.set_ylabel("RMSE на 60 с, м (log)")
    ax.set_title(f"Устойчивость к смещению гироскопа, acc={acc_mode}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out) / "fig_bias_sweep.png", bbox_inches="tight")
    plt.close(fig)


def plot_single_vs_ensemble(single, ens, bias, acc_mode, out):
    s_ekf = pick_ekf_key(single)
    e_ekf = pick_ekf_key(ens)
    groups = [
        ("Mahony+LSTM", "mahony_lstm", "mahony_lstm"),
        ("EKF+LSTM", s_ekf, e_ekf),
    ]
    single_vals, ens_vals = [], []
    for _, sm, em in groups:
        single_vals.append(rmse(single, sm, bias, acc_mode, 60))
        ens_vals.append(rmse(ens, em, bias, acc_mode, 60))

    x = np.arange(len(groups))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    b1 = ax.bar(x - w / 2, single_vals, w, label="Одиночная f1.pt")
    b2 = ax.bar(x + w / 2, ens_vals, w, label="Ансамбль")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("RMSE на 60 с, м")
    ax.set_title(f"Одиночная модель vs ансамбль, bias={bias:g} °/ч")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            if np.isfinite(h):
                ax.text(r.get_x() + r.get_width() / 2, h, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(out) / "fig_single_vs_ensemble.png", bbox_inches="tight")
    plt.close(fig)


def make_table(df, ekf_key, bias, acc_mode, out):
    horizons = [10, 30, 60]
    methods = methods_main(ekf_key)
    labels = [lab for _, lab in methods]
    vals = np.array([[rmse(df, m, bias, acc_mode, T) for T in horizons] for m, _ in methods])

    pd.DataFrame(vals, index=labels, columns=[f"{T} s" for T in horizons]).to_csv(
        Path(out) / "table_main.csv", float_format="%.3f"
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.axis("off")
    cell_text = [[f"{v:.2f}" if np.isfinite(v) else "—" for v in row] for row in vals]
    table = ax.table(
        cellText=cell_text,
        rowLabels=labels,
        colLabels=[f"{T} с" for T in horizons],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax.set_title(f"RMSE положения, м; bias={bias:g} °/ч, acc={acc_mode}", pad=18)
    fig.tight_layout()
    fig.savefig(Path(out) / "table_main.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="основной results_raw.csv")
    ap.add_argument("--single-csv", default=None)
    ap.add_argument("--ensemble-csv", default=None)
    ap.add_argument("--bias", type=float, default=1000.0)
    ap.add_argument("--acc-mode", default="raw", choices=["raw", "clean"])
    ap.add_argument("--out", default="slides_figs")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_df(a.csv)
    ekf_key = pick_ekf_key(df)
    print("EKF key:", ekf_key)

    plot_main(df, ekf_key, a.bias, a.acc_mode, out)
    plot_bias(df, ekf_key, a.acc_mode, out)
    make_table(df, ekf_key, a.bias, a.acc_mode, out)

    if a.single_csv and a.ensemble_csv:
        single = load_df(a.single_csv)
        ens = load_df(a.ensemble_csv)
        plot_single_vs_ensemble(single, ens, a.bias, a.acc_mode, out)

    print("Готово:", out.resolve())
    print("Файлы: fig_main_rmse.png, fig_bias_sweep.png, table_main.png, table_main.csv")
    if a.single_csv and a.ensemble_csv:
        print("Плюс: fig_single_vs_ensemble.png")


if __name__ == "__main__":
    main()