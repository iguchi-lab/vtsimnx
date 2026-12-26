"""数値解法の数学（docs/math/）の図を作るスクリプト。

使い方: python docs/figures/make_math_figures.py
出力: docs/figures/math/*.png
図の値はすべて本文の計算例の式から求める。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "math"
for font in font_manager.findSystemFonts():
    if "NotoSansCJK" in font or "NotoSansJP" in font:
        font_manager.fontManager.addfont(font)

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "sans-serif"], "font.size": 10,
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#b5b5b5",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "figure.facecolor": "white",
})


def note(ax, text, xy, xytext, **kw):
    ax.annotate(text, xy, xytext, fontsize=9.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 4}, **kw)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def newton():
    k1, k2 = 0.02 * np.sqrt(2 / 1.2) * 1e3, 0.01 * np.sqrt(2 / 1.2) * 1e3
    r = lambda p: k1 * np.sqrt(2 - p) - k2 * np.sqrt(p + 1)
    d = lambda p: -k1 / 2 / np.sqrt(2 - p) - k2 / 2 / np.sqrt(p + 1)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), gridspec_kw={"wspace": 0.3})
    x = np.linspace(-0.6, 1.95, 400)
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.plot(x, r(x), color=BLUE)
        ax.grid(color=GRID, lw=0.7)
        ax.set_xlabel("室圧 $p$ [Pa]")
    ax = axes[0]
    p0 = 0.0
    p1 = p0 - r(p0) / d(p0)
    ax.plot([p0, p1], [r(p0), 0], color=ORANGE)
    ax.plot([p1, p1], [0, r(p1)], color=MUTED, lw=1, ls=":")
    ax.plot([p0], [r(p0)], "o", color=ORANGE, ms=8, mec="white", mew=1.5)
    ax.plot([p1], [0], "o", color=ORANGE, ms=8, mec="white", mew=1.5)
    ax.set(xlim=(-0.6, 2), ylim=(-15, 40), ylabel="残差 $r$ [L/s]", title="1 回目：接線が 0 になる点へ進む")
    note(ax, "出発点 $p=0$", (p0, r(p0)), (0.25, 31))
    note(ax, "接線の根 1.515", (p1, 0), (1.2, 10))
    note(ax, "元の式 $r(p)$", (-0.4, r(-0.4)), (-0.5, 17))
    ax = axes[1]
    p2 = p1 - r(p1) / d(p1)
    ax.plot([p1, p2], [r(p1), 0], color=ORANGE)
    ax.plot([p1, p1], [0, r(p1)], color=MUTED, lw=1, ls=":")
    ax.plot([p1, p2], [r(p1), 0], "o", color=ORANGE, ms=8, mec="white", mew=1.5, ls="none")
    ax.plot([1.4], [0], "o", color=BLUE, ms=8, mec="white", mew=1.5)
    ax.set(xlim=(1.36, 1.54), ylim=(-3.2, 1.3), title="2 回目：解の近くを拡大（曲線はほぼ直線）")
    note(ax, "解 1.4", (1.4, 0), (1.375, 0.6))
    note(ax, "2 回目の根 1.4047", (p2, 0), (1.43, 0.7))
    note(ax, "1.515 での残差", (p1, r(p1)), (1.455, -2.9))
    save(fig, "newton_steps.png")


def flow_curve():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"wspace": 0.3})
    z = np.linspace(-2, 2, 2001)
    ax = axes[0]
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.plot(z, np.sign(z) * np.sqrt(abs(z)), color=BLUE)
    ax.set(xlabel="圧力差 $z$ [Pa]", ylabel="流量 $q$（$K=1$）", title="流量：0 の付近で急に立ち上がる")
    ax = axes[1]
    z = np.linspace(0.004, 2, 1000)
    ax.plot(z, 0.5 / np.sqrt(z), color=BLUE)
    ax.plot(-z, 0.5 / np.sqrt(z), color=BLUE)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set(xlabel="圧力差 $z$ [Pa]", ylabel="傾き $\\partial q/\\partial z$", ylim=(0, 5),
           title="傾き：0 に近づくと限りなく大きくなる")
    for ax in axes:
        ax.grid(color=GRID, lw=0.7)
    save(fig, "flow_curve.png")


def duty():
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    q = [-1500, -1500, 0, 0, 1500, 1500]
    t = [33, 27, 27, 20, 20, 12]
    ax.plot(q, t, color=BLUE, lw=2.6, label="空調の決まり")
    x = np.array([-2100, 2100])
    for t0, col, ls, lab in ((10, ORANGE, "-", "室の応答（空調なしで 10 ℃）"),
                             (0, AQUA, "--", "室の応答（空調なしで 0 ℃）")):
        ax.plot(x, t0 + x / 100, color=col, ls=ls, lw=1.8, label=lab)
    for a, b, col in ((1000, 20, ORANGE), (1500, 15, AQUA)):
        ax.plot([a], [b], "o", color=col, ms=9, mec="white", mew=1.5)
    note(ax, "1000 W で 20 ℃を維持", (1000, 20), (290, 22.4))
    note(ax, "上限 1500 W\n15 ℃止まり", (1500, 15), (500, 11.6))
    for a, b, s in ((-1480, 31.3, " 冷房が上限"), (-1250, 27.6, "冷房で維持"), (40, 23.2, "停止"),
                    (130, 18.4, "暖房で維持"), (1540, 12.6, "暖房が上限")):
        ax.text(a, b, s, fontsize=9.5, color=MUTED)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
    ax.set(xlim=(-2100, 2250), ylim=(8, 34), xlabel="処理熱量 $q$ [W]（暖房が正、冷房が負）", ylabel="室温 $T$ [℃]")
    ax.grid(color=GRID, lw=0.7)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, "duty_staircase.png")


def fixed_point():
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, mu, title in zip(axes, (0.6, -0.6, -1.3),
                             ("倍率 0.6：片側から近づく", "倍率 −0.6：往復しながら近づく", "倍率 −1.3：往復して離れる")):
        k = np.arange(7)
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.plot(k, mu ** k, "-o", color=BLUE, ms=6.5, mec="white", mew=1)
        ax.set(xlabel="反復の回数", title=title, ylim=(-4, 5.2))
        ax.grid(color=GRID, lw=0.7)
    axes[0].set_ylabel("解からの誤差（初めを 1 とする）")
    save(fig, "fixed_point_error.png")


def euler():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, a, title in zip(axes, (0.5, 2.5), ("刻みが細かい（$a=0.5$）", "刻みが粗い（$a=2.5$）")):
        n = np.arange(int(5 / a) + 1)
        s = np.linspace(0, 5, 300)
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.plot(s, np.exp(-s), color=INK, lw=1.6, label="厳密解")
        ax.plot(n * a, (1 / (1 + a)) ** n, "-o", color=BLUE, ms=6.5, mec="white", mew=1, label="後退 Euler 法")
        ax.plot(n * a, (1 - a) ** n, "--s", color=ORANGE, ms=6, mec="white", mew=1, label="前進 Euler 法")
        ax.set(xlabel="経過時間（時定数 $C/H$ の何倍か）", title=title)
        ax.grid(color=GRID, lw=0.7)
    axes[0].set_ylabel("定常値からのずれ（初めを 1 とする）")
    axes[0].legend(frameon=False, fontsize=9.5)
    save(fig, "euler_comparison.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (newton, flow_curve, duty, fixed_point, euler):
        draw()
