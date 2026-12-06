"""技術解説書 v3.4 の図を作るスクリプト。

使い方: python docs/figures/make_v34_figures.py
出力: docs/figures/fig1-2_methods_map.png, docs/figures/fig1-1_underfloor_ac.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSansJP" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "sans-serif"]

INK = "#1f2933"
MUTED = "#52606d"
LINE = "#9aa5b1"
FILL = "#f5f7fa"
ACCENT = "#17365d"
ACCENT_FILL = "#e8eef6"


def box(ax, x, y, w, h, text, fc=FILL, ec=LINE, lw=1.0, size=9, color=INK, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, weight=weight, linespacing=1.3)


def fig_methods_map():
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    cols = [
        ("換気回路網", ["VentSim", "CONTAM", "NETS\n（熱・換気回路網）"]),
        ("動的熱負荷・\n建物と設備", ["HASP →\nBEST・BEST-H", "SMASH・SimHeat", "EESLISM"]),
        ("熱・空気・湿気", ["THERB for HAM", "EnergyPlus"]),
        ("潜熱・空調機", ["潜熱委員会の\nSimHeat 改修", "電中研モデル"]),
        ("省エネルギー基準", ["WEB プログラム\n（エアコン電力式）", "E7・E17\n（熱負荷計算法）"]),
    ]
    cw, gap, x0 = 1.82, 0.13, 0.12
    top = 6.25
    for i, (head, items) in enumerate(cols):
        x = x0 + i * (cw + gap)
        ax.text(x + cw / 2, top - 0.22, head, ha="center", va="center", fontsize=9,
                color=ACCENT, weight="bold", linespacing=1.2)
        ax.plot([x + 0.05, x + cw - 0.05], [top - 0.6, top - 0.6], color=ACCENT, lw=0.8)
        for j, it in enumerate(items):
            y = top - 1.35 - j * 0.86
            box(ax, x + 0.05, y, cw - 0.1, 0.68, it, size=8.2)

    # vtsimnx: modest box at bottom; arrows show what was borrowed
    vx, vy, vw, vh = 0.6, 0.2, 8.8, 0.85
    box(ax, vx, vy, vw, vh,
        "vtsimnx：全館空調の検討のため、換気・熱・湿気・空調機を同じ時刻に解く試み",
        fc=ACCENT_FILL, ec=ACCENT, lw=1.0, size=8.8, color=INK)
    borrowed = [
        (0, "回路網の考え方"),
        (1, "応答係数法・気象データ・\n住宅モデル"),
        (3, "コイル面積法・\n電中研モデル"),
        (4, "エアコン電力式"),
    ]
    for i, lab in borrowed:
        cx = x0 + i * (cw + gap) + cw / 2
        ystart = top - 1.35 - (2 if i in (0, 1) else 1) * 0.86 - 0.05
        ax.add_patch(FancyArrowPatch((cx, ystart), (cx, vy + vh + 0.03), arrowstyle="-|>",
                                     mutation_scale=8, color=LINE, lw=0.9))
        ax.text(cx, (ystart + vy + vh) / 2, lab, ha="center", va="center", fontsize=7.4,
                color=MUTED, linespacing=1.2, bbox=dict(fc="white", ec="none", pad=1.0))
    fig.savefig(OUT / "fig1-2_methods_map.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_underfloor():
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # ground
    ax.add_patch(Rectangle((0.3, 0.2), 9.4, 0.25, fc="#e4e7eb", ec="none"))
    # underfloor space
    ax.add_patch(Rectangle((0.8, 0.45), 8.4, 0.75, fc="#eef2f7", ec=LINE, lw=1))
    ax.text(1.0, 0.82, "床下空間（吹出口）", ha="left", va="center", fontsize=8.5, color=INK)
    # floor 1 rooms
    ax.add_patch(Rectangle((0.8, 1.2), 5.6, 1.9, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((6.4, 1.2), 2.8, 1.9, fc="white", ec=LINE, lw=1))
    ax.text(3.6, 2.85, "居間（温度を制御する室）", ha="center", va="center", fontsize=9, color=INK)
    ax.text(7.8, 2.85, "和室・水回りなど", ha="center", va="center", fontsize=8.5, color=MUTED)
    # floor 2
    ax.add_patch(Rectangle((0.8, 3.1), 4.2, 1.7, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((5.0, 3.1), 4.2, 1.7, fc="white", ec=LINE, lw=1))
    ax.text(2.9, 4.55, "寝室", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(7.1, 4.55, "子供室", ha="center", va="center", fontsize=8.5, color=MUTED)
    # roof
    ax.add_patch(Polygon([[0.6, 4.8], [5.0, 5.5], [9.4, 4.8]], closed=True, fc="none", ec=LINE, lw=1))

    # air conditioner in living room near floor
    box(ax, 4.6, 1.45, 1.4, 0.55, "空調機", fc=ACCENT_FILL, ec=ACCENT, size=8.5)
    # suction arrow
    ax.add_patch(FancyArrowPatch((3.9, 1.72), (4.58, 1.72), arrowstyle="-|>", mutation_scale=9,
                                 color=ACCENT, lw=1.2))
    ax.text(3.85, 1.72, "吸込", ha="right", va="center", fontsize=8, color=ACCENT)
    # supply down to underfloor
    ax.add_patch(FancyArrowPatch((5.3, 1.43), (5.3, 0.9), arrowstyle="-|>", mutation_scale=9,
                                 color=ACCENT, lw=1.2))
    ax.text(5.45, 1.05, "吹出", ha="left", va="center", fontsize=8, color=ACCENT)
    # underfloor air flows along and up through grilles
    ax.add_patch(FancyArrowPatch((5.5, 0.7), (8.6, 0.7), arrowstyle="-|>", mutation_scale=8,
                                 color=LINE, lw=1))
    ax.add_patch(FancyArrowPatch((5.1, 0.7), (1.6, 0.7), arrowstyle="-|>", mutation_scale=8,
                                 color=LINE, lw=1))
    for gx in (1.8, 3.0, 7.0, 8.4):
        ax.add_patch(FancyArrowPatch((gx, 1.0), (gx, 1.6), arrowstyle="-|>", mutation_scale=7,
                                     color=LINE, lw=1))
    # sensor
    ax.plot([1.3], [2.4], marker="o", ms=6, mfc="white", mec=ACCENT, mew=1.4)
    ax.text(1.45, 2.4, "室温を設定温度に保つ", ha="left", va="center", fontsize=8, color=ACCENT)
    # stair / opening to 2F
    ax.add_patch(FancyArrowPatch((6.2, 2.4), (6.2, 3.5), arrowstyle="-|>", mutation_scale=7,
                                 color=LINE, lw=1, connectionstyle="arc3,rad=0"))
    ax.text(6.3, 3.35, "階段・吹抜けを通る流れ", ha="left", va="center", fontsize=7.5, color=MUTED)
    fig.savefig(OUT / "fig1-1_underfloor_ac.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_methods_map()
    fig_underfloor()
