"""Matplotlib figures that work in notebooks, Streamlit, and offline reports."""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"ink": "#173042", "teal": "#00867b", "orange": "#e68a37", "muted": "#637887"}


def effect_plot(results, truth=None, reference_label="Simulation sample reference"):
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.7*len(results))))
    for i, result in enumerate(results):
        # Percentile bootstrap CIs need not contain the point estimate.
        ax.plot([result.ci_low, result.ci_high], [i, i], color=COLORS["teal"], lw=3)
        ax.scatter([result.estimate], [i], color=COLORS["ink"], zorder=3, s=45)
    ax.set_yticks(range(len(results)), [r.method for r in results])
    ax.invert_yaxis()
    ax.axvline(0, ls=":", color=COLORS["muted"])
    if truth is not None:
        ax.axvline(truth, ls="--", color=COLORS["orange"], label=f"{reference_label}: {truth:.2f}")
        ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("Effect per eligible unit (outcome units); intervals at stated confidence level")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    return fig


def overlap_plot(a, e):
    fig, ax = plt.subplots(figsize=(7, 3))
    a, e = np.asarray(a), np.asarray(e)
    bins = np.linspace(0, 1, 26)
    for group, label, color in [(0, "Control", COLORS["ink"]), (1, "Treated", COLORS["orange"])]:
        ax.hist(e[a == group], bins=bins, density=True, alpha=0.5, label=label, color=color)
    ax.set(xlabel="Assignment probability before clipping", ylabel="Density", xlim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def balance_plot(table):
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35*len(table))))
    finite = table[["smd_before", "smd_after"]].replace([np.inf, -np.inf], np.nan).abs().max().max()
    edge = max(0.15, finite if np.isfinite(finite) else 0)*1.12
    for column, label, color in [("smd_before", "Before", COLORS["orange"]), ("smd_after", "Weighted", COLORS["teal"])]:
        values = table[column].abs().to_numpy()
        valid = np.isfinite(values)
        ax.scatter(values[valid], np.flatnonzero(valid), label=label, color=color)
        if (~valid).any():
            ax.scatter(np.full(sum(~valid), edge), np.flatnonzero(~valid), marker=">", color=color,
                       label=f"{label} (infinite SMD)")
    ax.set_yticks(range(len(table)), table.feature)
    ax.axvline(0.1, ls=":", color=COLORS["muted"], label="0.1 reference")
    ax.set_xlabel("Absolute standardized mean difference")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
