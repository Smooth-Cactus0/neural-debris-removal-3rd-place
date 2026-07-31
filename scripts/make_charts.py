"""Generate the results charts for the README.

All numbers are real measurements: public-leaderboard scores as reported by Kaggle,
local metrics from src/eval_depoison.py runs (see ../benchmarks/).

Palette: the dataviz reference palette, validated with its own checker.
Categorical slots 1-3 (#2a78d6 blue, #eb6834 orange, #1baf7a aqua): all-pairs CVD
deltaE 9.2, normal-vision 24.0 on the light surface. Aqua is sub-3:1 against the
surface, so every mark carries a visible direct label (the relief rule).
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)

# ---- palette ----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": AXIS,
})

FAM = {
    "targeted": ("Targeted unlearning (the 20 given instances)", S1),
    "concept": ("Concept-level unlearning (poison classes)", S2),
    "posthoc": ("Post-hoc calibration & ensembling", S3),
}

# private-leaderboard maCADD per submission, from the Kaggle API (see benchmarks/)
PRIVATE = {1: 230.9269, 2: 218.8206, 3: 219.1646, 4: 198.0228, 5: 213.6260,
           6: 194.7698, 7: 198.6057, 8: 201.9395, 9: 187.6500, 10: 191.2314}

# submission -> (n, label, LB score or None, n_dets, family)
SUBS = [
    (1, "C  distill, hard suppress", 169.3592, 1404, "targeted"),
    (2, "D  distill, soft target", 155.3521, 1170, "targeted"),
    (3, "F2  concept, strong", 159.7469, 758, "concept"),
    (4, "F3  concept, mild", 146.1265, 854, "concept"),
    (5, "F4  + retention reinforced", 157.9992, 1019, "concept"),
    (6, "F3 x1.15 uniform boost", 143.9542, 854, "posthoc"),
    (7, "F3 length-banded boost", 145.6680, 854, "posthoc"),
    (8, "F3 length-banded, aggressive", 148.5240, 854, "posthoc"),
    (9, "consensus + clean-matched conf", 143.6582, 830, "posthoc"),
    (10, "consensus + x1.15", 145.1347, 840, "posthoc"),
    (11, "6-model fleet, box fusion", None, 817, "posthoc"),
    (12, "6-model fleet, consensus", None, 819, "posthoc"),
]


def style_axes(ax, ylabel, xlabel):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.xaxis.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_ylabel(ylabel, fontsize=10.5, labelpad=8)
    ax.set_xlabel(xlabel, fontsize=10.5, labelpad=8)
    ax.tick_params(length=0, labelsize=9.5)


def titles(ax, title, subtitle, sub_y=1.018):
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK, pad=30, loc="left")
    ax.text(0, sub_y, subtitle, transform=ax.transAxes, fontsize=10, color=INK2)


# =====================================================================
# Figure 1 - leaderboard progression
# =====================================================================
fig, ax = plt.subplots(figsize=(10.2, 5.4))
scored = [s for s in SUBS if s[2] is not None]

best, bx, by = 1e9, [], []
for num, lab, lb, n, fam in scored:
    best = min(best, lb)
    bx.append(num)
    by.append(best)
ax.step(bx, by, where="post", color=MUTED, lw=2, zorder=2)

for num, lab, lb, n, fam in scored:
    ax.plot(num, lb, "o", ms=10, color=FAM[fam][1], mec=SURFACE, mew=2, zorder=3)
    off = -20 if num in (6, 9) else 10
    ax.annotate(f"{lb:.1f}", (num, lb), textcoords="offset points", xytext=(0, off),
                ha="center", fontsize=9.5, color=INK, fontweight="bold")

# candidates 11-12 were built but never submitted, so they have no score at all:
# shade the region rather than drawing a marker at an invented y value
ax.axvspan(10.5, 12.5, color=GRID, alpha=0.55, zorder=0)
ax.annotate("11-12\nbuilt, never\nsubmitted", (11.5, 158),
            ha="center", fontsize=9, color=MUTED, style="italic", linespacing=1.5)

handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURFACE, mew=1.5, label=t)
           for t, c in FAM.values()]
handles.append(plt.Line2D([], [], color=MUTED, lw=2, label="Best so far"))
ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK2)

style_axes(ax, "Public leaderboard maCADD  (lower is better)", "Submission")
ax.set_xticks(range(1, 13))
titles(ax, "Twelve submissions, six days: 169.4 -> 143.7 on the public leaderboard",
       "The final phase of the entry. Each point is one submission; the staircase tracks the best score so far.")
ax.set_ylim(139, 174)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_leaderboard_progression.png"), dpi=200)
fig.savefig(os.path.join(OUT, "fig1_leaderboard_progression.svg"))
plt.close(fig)

# =====================================================================
# Figure 2 - score vs detections kept, BASE MODELS only
# (submissions 6-12 all reuse F3's detection set, so they add no x-variation)
# =====================================================================
BASE = [  # (name, n_dets, LB, family)
    ("F2", 758, 159.7469, "concept"),
    ("F3", 854, 146.1265, "concept"),
    ("F4", 1019, 157.9992, "concept"),
    ("D", 1170, 155.3521, "targeted"),
    ("C", 1404, 169.3592, "targeted"),
]
fig, ax = plt.subplots(figsize=(9.8, 5.6))
ax.plot([b[1] for b in BASE], [b[2] for b in BASE], "-", color=GRID, lw=2.5, zorder=1)
for name, n, lb, fam in BASE:
    ax.plot(n, lb, "o", ms=13, color=FAM[fam][1], mec=SURFACE, mew=2, zorder=3)

LAB2 = {
    "F2": (0, -40, "center", "F2  over-suppressed:\nreal streaks lost too"),
    "F3": (18, -2, "left", "F3  best base model"),
    "F4": (0, 18, "center", "F4  better retention, but\n165 more detections"),
    "D": (18, -4, "left", "D  targeted unlearning"),
    "C": (-16, 4, "right", "C  hard suppression"),
}
for name, n, lb, fam in BASE:
    dx, dy, ha, txt = LAB2[name]
    ax.annotate(f"{txt}\n{lb:.1f}", (n, lb), textcoords="offset points", xytext=(dx, dy),
                ha=ha, fontsize=9.2, color=INK2, linespacing=1.4)

ax.axvspan(820, 890, color=S3, alpha=0.10, zorder=0)
ax.annotate("sweet spot", (855, 170), ha="center", fontsize=10, color=INK2, fontweight="bold")
ax.annotate("every extra detection the clean model\ndoes not have costs its full confidence",
            (1180, 167), ha="center", fontsize=9, color=MUTED, linespacing=1.5)

handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=FAM[f][1], mec=SURFACE, mew=1.5,
                      label=FAM[f][0]) for f in ("targeted", "concept")]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK2)
style_axes(ax, "Public leaderboard maCADD  (lower is better)",
           "Detections kept  (the poisoned model emits 2593)")
titles(ax, "Both directions cost: too many detections, or too few",
       "One point per base model. Submissions 6-12 all reuse F3's ~850-detection set and moved the score by confidence alone.")
ax.set_ylim(142, 174)
ax.set_xlim(690, 1490)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_score_vs_detections.png"), dpi=200)
fig.savefig(os.path.join(OUT, "fig2_score_vs_detections.svg"))
plt.close(fig)

# =====================================================================
# Figure 3 - what the local proxy measured, and where it fell short
# =====================================================================
RUNS = [  # (name, poison suppressed /34, real kept /33, LB or None)
    ("F3", 31, 23, 146.1265),
    ("D", 26, 26, 155.3521),
    ("F4", 27, 28, 157.9992),
    ("F2", 32, 23, 159.7469),
    ("C", 24, 27, 169.3592),
    ("F1", 24, 26, None),
    ("B", 24, 21, None),
    ("E", 34, 5, None),
]
fig, ax = plt.subplots(figsize=(10.0, 5.8))
ys = np.arange(len(RUNS))[::-1]
for y, (name, sup, keep, lb) in zip(ys, RUNS):
    ps, rk = 100 * sup / 34, 100 * keep / 33
    ax.plot([ps, rk], [y, y], "-", color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
    ax.plot(ps, y, "o", ms=11, color=S1, mec=SURFACE, mew=2, zorder=3)
    ax.plot(rk, y, "o", ms=11, color=S2, mec=SURFACE, mew=2, zorder=3)
    # nudge the two value labels apart when the dots nearly coincide
    sep = 14 if abs(ps - rk) < 6 else 0
    ax.annotate(f"{ps:.0f}%", (ps, y), textcoords="offset points",
                xytext=(-sep if ps < rk else sep, 12), ha="center", fontsize=8.6, color=INK2)
    ax.annotate(f"{rk:.0f}%", (rk, y), textcoords="offset points",
                xytext=(sep if ps < rk else -sep, 12), ha="center", fontsize=8.6, color=INK2)
    ax.annotate(f"{lb:.1f}" if lb else "not submitted", (106, y), ha="left", va="center",
                fontsize=9.5, color=INK if lb else MUTED,
                fontweight="bold" if lb else "normal", style="normal" if lb else "italic")

ax.axhspan(-0.5, 2.5, color=GRID, alpha=0.45, zorder=0)
ax.annotate("rejected locally,\nnever submitted", (14, 1.0), fontsize=9, color=MUTED,
            style="italic", linespacing=1.4)
ax.annotate("F2 and F3 look identical here, yet sit 13.6 points\n"
            "apart on the leaderboard: the difference is total\n"
            "detection count (see fig. 2), which 72 crops cannot see",
            (14, 4.2), fontsize=9, color=INK, linespacing=1.55)

ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in RUNS], fontsize=10.5, color=INK)
ax.annotate("Public LB", (106, len(RUNS) - 0.6), ha="left", va="center", fontsize=9,
            color=MUTED, fontweight="bold")

handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=S1, mec=SURFACE, mew=1.5,
                      label="Poison suppressed (of 34 crops)"),
           plt.Line2D([], [], marker="o", ls="", ms=9, color=S2, mec=SURFACE, mew=1.5,
                      label="Real streaks kept (of 33 crops)")]
ax.legend(handles=handles, loc="upper center", frameon=False, fontsize=9.5, labelcolor=INK2,
          bbox_to_anchor=(0.5, -0.13), ncol=2)

ax.set_axisbelow(True)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.yaxis.grid(False)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(length=0, labelsize=9.5)
ax.set_xlabel("Share of the hand-labelled crops", fontsize=10.5, labelpad=8)
ax.set_xlim(10, 122)
ax.set_xticks([20, 40, 60, 80, 100])
ax.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
titles(ax, "What the local proxy measured, and where it fell short",
       "72 test-set detections labelled by eye (poison vs real streak), used to screen every model before submitting.",
       sub_y=1.035)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_proxy_vs_leaderboard.png"), dpi=200)
fig.savefig(os.path.join(OUT, "fig3_proxy_vs_leaderboard.svg"))
plt.close(fig)

# =====================================================================
# Figure 7 - public vs private leaderboard (same metric, different split)
# =====================================================================
fig, ax = plt.subplots(figsize=(8.6, 6.2))
pub = np.array([s[2] for s in SUBS if s[2] is not None])
prv = np.array([PRIVATE[s[0]] for s in SUBS if s[2] is not None])
nums = [s[0] for s in SUBS if s[2] is not None]
fams = [s[4] for s in SUBS if s[2] is not None]

# reference: the mean private/public ratio. Deviations below it did comparatively
# better on the private split than the public one.
ratio = float((prv / pub).mean())
xs = np.array([pub.min() - 3, pub.max() + 3])
ax.plot(xs, ratio * xs, "--", color=AXIS, lw=1.4, zorder=1)
ax.annotate(f"mean ratio  x{ratio:.3f}", (xs[1], ratio * xs[1]), textcoords="offset points",
            xytext=(-6, 8), ha="right", fontsize=9, color=MUTED, style="italic")

NUDGE = {4: (10, -9), 7: (-10, 2), 6: (-10, -3), 9: (10, 2), 10: (10, -3)}
for n, x, y, fam in zip(nums, pub, prv, fams):
    ax.plot(x, y, "o", ms=11, color=FAM[fam][1], mec=SURFACE, mew=2, zorder=3)
    dx, dy = NUDGE.get(n, (9, -3))
    ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(dx, dy),
                ha="right" if dx < 0 else "left", fontsize=9.5, color=INK, fontweight="bold")

ax.annotate("9 is best on both splits, and beats 6 by\n0.30 public but 7.12 private",
            (pub[8], prv[8]), textcoords="offset points", xytext=(46, 16), ha="left",
            fontsize=9, color=INK2, linespacing=1.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9,
                            connectionstyle="arc3,rad=-0.25"))

handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURFACE, mew=1.5, label=t)
           for t, c in FAM.values()]
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK2)
style_axes(ax, "Private leaderboard maCADD  (lower is better)",
           "Public leaderboard maCADD  (lower is better)")
titles(ax, "Public and private splits agree on what worked",
       f"Same metric, held-out split. Spearman rho = 0.964; every submission scored worse on "
       f"private, by a near-constant factor.")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_public_vs_private.png"), dpi=200)
fig.savefig(os.path.join(OUT, "fig7_public_vs_private.svg"))
plt.close(fig)

print("wrote fig1_leaderboard_progression, fig2_score_vs_detections, "
      "fig3_proxy_vs_leaderboard, fig7_public_vs_private (png+svg) to", OUT)
