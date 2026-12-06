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
        ("熱・空気・湿気", ["THERB for HAM", "ESP-r", "EnergyPlus", "TRNSYS"]),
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
        ax.text(cx, (ystart + vy + vh) / 2 - (0.45 if i == 1 else 0), lab, ha="center", va="center", fontsize=7.4,
                color=MUTED, linespacing=1.2, bbox=dict(fc="white", ec="none", pad=1.0))
    fig.savefig(OUT / "fig1-2_methods_map.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def arrow(ax, p0, p1, color=LINE, lw=1.0, ms=8, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color,
                                 lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def fig_underfloor():
    """空調室方式（YUCACO システムなどを参考）の断面模式図。"""
    fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=200)
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    DUCT = "#c9d6e6"

    # ground and underfloor chamber
    ax.add_patch(Rectangle((0.3, 0.15), 9.8, 0.22, fc="#e4e7eb", ec="none"))
    ax.add_patch(Rectangle((0.8, 0.37), 8.8, 0.7, fc="#eef2f7", ec=LINE, lw=1))
    ax.text(1.0, 0.72, "床下空間", ha="left", va="center", fontsize=8.5, color=INK)
    # 1F rooms
    ax.add_patch(Rectangle((0.8, 1.07), 4.6, 2.0, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((5.4, 1.07), 1.6, 2.0, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((7.0, 1.07), 2.6, 2.0, fc="white", ec=LINE, lw=1))
    ax.text(3.1, 2.8, "居間", ha="center", va="center", fontsize=9, color=INK)
    ax.text(6.2, 2.8, "階段", ha="center", va="center", fontsize=8, color=MUTED)
    ax.text(8.3, 2.8, "水回りなど", ha="center", va="center", fontsize=8.5, color=MUTED)
    # 2F rooms
    ax.add_patch(Rectangle((0.8, 3.07), 3.4, 1.9, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((4.2, 3.07), 1.4, 1.9, fc=ACCENT_FILL, ec=ACCENT, lw=1.1))
    ax.add_patch(Rectangle((5.6, 3.07), 1.4, 1.9, fc="white", ec=LINE, lw=1))
    ax.add_patch(Rectangle((7.0, 3.07), 2.6, 1.9, fc="white", ec=LINE, lw=1))
    ax.text(2.5, 4.4, "寝室", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(4.85, 4.64, "空調室", ha="center", va="center", fontsize=8.8, color=ACCENT, weight="bold")
    ax.text(6.3, 4.4, "ホール", ha="center", va="center", fontsize=8, color=MUTED)
    ax.text(8.9, 4.4, "子供室", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.add_patch(Polygon([[0.6, 4.97], [5.2, 5.75], [9.8, 4.97]], closed=True, fc="none", ec=LINE, lw=1))

    # equipment in 空調室
    box(ax, 4.27, 4.0, 1.2, 0.42, "エアコン", fc="white", ec=ACCENT, size=7.6)
    box(ax, 4.3, 3.2, 0.9, 0.38, "送風機", fc="white", ec=ACCENT, size=7.6)
    arrow(ax, (4.75, 4.0), (4.75, 3.62), color=ACCENT, lw=1.1)

    # outdoor air via heat recovery ventilator into 空調室
    arrow(ax, (10.25, 5.12), (4.95, 5.12), color=LINE, lw=1.0, ls="--")
    arrow(ax, (4.95, 5.12), (4.95, 4.47), color=LINE, lw=1.0, ls="--")
    ax.text(9.9, 5.25, "外気（熱交換換気）", ha="right", va="bottom", fontsize=7.6, color=MUTED)

    # supply duct: down a shaft to underfloor
    ax.add_patch(Rectangle((4.32, 0.62), 0.16, 2.6, fc=DUCT, ec="none"))
    arrow(ax, (4.4, 3.2), (4.4, 0.75), color=ACCENT, lw=1.3)
    ax.text(4.25, 1.9, "ダクト", ha="right", va="center", fontsize=7.6, color=ACCENT)
    # underfloor spread and floor outlets
    arrow(ax, (4.2, 0.6), (1.4, 0.6), color=ACCENT, lw=1.0, ms=7)
    arrow(ax, (4.6, 0.6), (9.2, 0.6), color=ACCENT, lw=1.0, ms=7)
    for gx in (1.6, 2.9, 7.6, 8.9):
        arrow(ax, (gx, 0.95), (gx, 1.55), color=ACCENT, lw=1.0, ms=7)
    ax.text(1.75, 1.35, "床の吹出口", ha="left", va="center", fontsize=7.4, color=ACCENT)
    # 2F supply ducts to bedroom and child room (ceiling)
    ax.add_patch(Rectangle((0.95, 4.82), 8.5, 0.1, fc=DUCT, ec="none"))
    ax.add_patch(Rectangle((5.38, 3.4), 0.12, 1.44, fc=DUCT, ec="none"))
    ax.plot([5.22, 5.44], [3.4, 3.4], color=ACCENT, lw=1.0)
    arrow(ax, (5.44, 3.4), (5.44, 4.8), color=ACCENT, lw=1.0, ms=7)
    arrow(ax, (4.3, 4.87), (1.9, 4.87), color=ACCENT, lw=1.0, ms=7)
    arrow(ax, (5.6, 4.87), (8.0, 4.87), color=ACCENT, lw=1.0, ms=7)
    arrow(ax, (1.7, 4.8), (1.7, 4.35), color=ACCENT, lw=1.0, ms=7)
    arrow(ax, (8.2, 4.8), (8.2, 4.35), color=ACCENT, lw=1.0, ms=7)

    # return paths to 空調室
    arrow(ax, (3.6, 2.2), (5.9, 2.2), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    arrow(ax, (6.2, 2.25), (6.2, 3.6), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    arrow(ax, (6.0, 3.75), (5.62, 3.75), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    arrow(ax, (3.6, 3.75), (4.18, 3.75), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    arrow(ax, (7.6, 3.75), (7.02, 3.75), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    ax.text(6.35, 2.05, "還気", ha="left", va="center", fontsize=7.6, color=MUTED)

    # control point example
    ax.plot([1.3], [2.3], marker="o", ms=6, mfc="white", mec=ACCENT, mew=1.4)
    ax.text(1.45, 2.3, "温度を保つ室の例", ha="left", va="center", fontsize=7.8, color=ACCENT)

    # legend
    ly = 5.95
    arrow(ax, (0.8, ly), (1.4, ly), color=ACCENT, lw=1.2, ms=7)
    ax.text(1.5, ly, "給気", ha="left", va="center", fontsize=7.6, color=INK)
    arrow(ax, (2.3, ly), (2.9, ly), color=MUTED, lw=0.9, ms=7, ls=(0, (3, 2)))
    ax.text(3.0, ly, "還気", ha="left", va="center", fontsize=7.6, color=INK)
    arrow(ax, (3.8, ly), (4.4, ly), color=LINE, lw=1.0, ms=7, ls="--")
    ax.text(4.5, ly, "外気", ha="left", va="center", fontsize=7.6, color=INK)
    fig.savefig(OUT / "fig1-1_underfloor_ac.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_methods_map()
    fig_underfloor()
