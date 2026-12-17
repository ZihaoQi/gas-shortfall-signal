"""Static figures for the README and the two-page brief (SVG for the PDF, PNG for GitHub).

Run after the analysis scripts: .venv/bin/python brief/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_SVG, OUT_PNG = ROOT / "brief", ROOT / "docs" / "img"
INK, MUT, LN, S1, S2 = "#101418", "#5d6873", "#e3e7ea", "#257de0", "#f47230"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": INK,
                     "axes.edgecolor": LN, "svg.fonttype": "none"})
M = json.loads((ROOT / "markets_results.json").read_text())


def save(fig, name):
    fig.savefig(OUT_SVG / f"{name}.svg", bbox_inches="tight", transparent=True)
    fig.savefig(OUT_PNG / f"{name}.png", bbox_inches="tight", dpi=200, facecolor="white")
    plt.close(fig)


def gas_share():
    cs = sorted([c for c in M if not c.startswith("_")], key=lambda c: M[c]["gas_share"])
    names = [M[c]["name"].replace("United Kingdom", "UK") for c in cs]
    v = [M[c]["gas_share"] * 100 for c in cs]
    fig, ax = plt.subplots(figsize=(3.6, 2.95))
    ax.barh(names, v, color=S1, height=0.62)
    for i, (x, c) in enumerate(zip(v, cs)):
        ax.text(x + 1.5, i, f"{x:.0f}%", va="center", fontsize=8.5, fontweight="bold", color=INK)
        ax.text(101, i, f"±{M[c]['extra_gas_sd_gwh']:.0f}", va="center", ha="left", fontsize=8, color=MUT)
    ax.text(101, len(cs) - 0.2, "GWh/day", fontsize=7.5, color=MUT, va="bottom")
    ax.set_xlim(0, 100); ax.set_xticks([])
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "gas_share")


def uk_quintiles():
    Q = M["uk"]["market"]["by_quintile"]
    lab = ["Biggest\nsurplus", "Surplus", "Neutral", "Shortfall", "Biggest\nshortfall"]
    x = range(len(Q)); w = 0.38
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    b = [q["p_buy"] * 100 for q in Q]; s = [q["p_sell"] * 100 for q in Q]
    ax.bar([i - w / 2 - .01 for i in x], b, w, color=S1, label="National Gas bought gas")
    ax.bar([i + w / 2 + .01 for i in x], s, w, color=S2, label="National Gas sold gas")
    for i in (0, 4):
        ax.text(i - w / 2, b[i] + 0.8, f"{b[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(i + w / 2, s[i] + 0.8, f"{s[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(lab, fontsize=7.5, color=INK)
    ax.set_ylabel("Share of gas days", fontsize=7.5); ax.set_ylim(0, 45)
    ax.set_yticks([0, 20, 40]); ax.set_yticklabels(["0%", "20%", "40%"], fontsize=7.5, color=MUT)
    ax.yaxis.grid(True, color=LN, lw=0.6); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.13), handlelength=1, columnspacing=1)
    save(fig, "uk_quintiles")


if __name__ == "__main__":
    gas_share()
    uk_quintiles()
    print("figures written to", OUT_SVG, "and", OUT_PNG)
