"""Draw the figures from the result tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthpriv.paths import FIGURES, RESULTS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = {"acs_main": "Census (ACS)", "uci_main": "Credit card (UCI)"}
LABEL = {"marginals": "Independent marginals", "copula": "Gaussian copula", "tree": "Chow-Liu tree",
         "cart": "Sequential CART"}
FAMILY = {"private_marginals": ("Private marginals", ORANGE, "s"), "private_tree": ("Private tree", AQUA, "^")}
EPS = [0.5, 1, 2, 4, 8]

plt.rcParams.update({
    "font.size": 10, "figure.constrained_layout.use": True, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100,
})


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def family(t, name):
    return t[(t["generator"] == name) & t["epsilon"].isin(EPS)].sort_values("epsilon")


def scatter(ax, t, x, y, offsets=None):
    plain = t[t["setting"].isin(LABEL)]
    ax.scatter(plain[x], plain[y], s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Non-private")
    for _, r in plain.iterrows():
        dx, dy, ha = (offsets or {}).get(r["setting"], (8, 5, "left"))
        ax.annotate(LABEL[r["setting"]], (r[x], r[y]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha)
    for g, (label, color, marker) in FAMILY.items():
        f = family(t, g)
        ax.plot(f[x], f[y], color=color, lw=1, alpha=0.6, zorder=2)
        ax.scatter(f[x], f[y], s=50, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=3,
                   label=f"{label}, epsilon 0.5 to 8")


def legend_above(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, fontsize=9)


def pair_of_axes(**kw):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), **kw)
    return fig, dict(zip(MAIN, axes))


def frontier(t):
    fig, axes = pair_of_axes(sharey=True)
    for c, ax in axes.items():
        s = t[t["configuration"] == c]
        scatter(ax, s, "boosting__pr_auc", "advantage",
                {"cart": (-9, 3, "right"), "tree": (-9, -3, "right") if c == "acs_main" else (-9, 6, "right"),
                 "copula": (0, 9, "center")})
        real = s[s["setting"] == "real"]["boosting__pr_auc"].iloc[0]
        ax.axvline(real, color=MUTED, lw=1, ls="--")
        ax.annotate("real data", (real, ax.get_ylim()[1]), xytext=(4, -10), textcoords="offset points", fontsize=8.5, color=MUTED)
        ax.set(title=MAIN[c], xlabel="PR AUC on real test rows (more useful to the right)")
    axes["acs_main"].set_ylabel("Attack advantage (0 = no leak)")
    legend_above(fig, axes["uci_main"], 3)
    save(fig, "utility_against_leakage")


def distance_against_attack(t):
    fig, axes = pair_of_axes(sharey=True)
    for c, ax in axes.items():
        s = t[t["configuration"] == c]
        scatter(ax, s, "dcr", "advantage",
                {"copula": (-4, 9, "right") if c == "acs_main" else (0, 9, "center"),
                 "marginals": (12, 10, "right") if c == "uci_main" else (-4, 22, "center"),
                 "cart": (-6, -17, "left") if c == "acs_main" else (9, 3, "left")})
        real = s[s["setting"] == "real"]["dcr"].iloc[0]
        ax.axvline(real, color=MUTED, lw=1, ls="--")
        ax.annotate("real against real", (real, ax.get_ylim()[1]), xytext=(4, -10), textcoords="offset points", fontsize=8.5, color=MUTED)
        ax.set(title=MAIN[c], xlabel="Median distance to closest record (larger is read as safer)")
    axes["acs_main"].set_ylabel("Attack advantage (0 = no leak)")
    legend_above(fig, axes["uci_main"], 3)
    save(fig, "distance_against_attack")


def epsilon_curves(t):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, c in enumerate(MAIN):
        s = t[t["configuration"] == c]
        for g, (label, color, marker) in FAMILY.items():
            f = family(s, g)
            twin = s[s["setting"] == f"{g}_no_noise"].iloc[0]
            for ax, y, lo, hi in ((axes[0, col], "boosting__pr_auc", "pr_auc_low", "pr_auc_high"),
                                  (axes[1, col], "advantage", "advantage_low", "advantage_high")):
                ax.plot(f["epsilon"], f[y], color=color, marker=marker, lw=2, ms=7, mec="white", label=label)
                ax.fill_between(f["epsilon"], f[lo], f[hi], color=color, alpha=0.18, lw=0)
                ax.axhline(twin[y], color=color, lw=1, ls=":", label=f"{label}, same bins without noise")
        axes[0, col].set_title(MAIN[c])
        axes[1, col].axhline(0, color=MUTED, lw=1)
        axes[1, col].set_xlabel("Epsilon (log scale)")
        axes[1, col].set_xscale("log")
        axes[1, col].set_xticks(EPS, [f"{e:g}" for e in EPS])
        axes[1, col].minorticks_off()
    axes[0, 0].set_ylabel("PR AUC on real test rows")
    axes[1, 0].set_ylabel("Attack advantage")
    legend_above(fig, axes[0, 0], 2)
    save(fig, "epsilon_curves")


def rare(t):
    fig, axes = pair_of_axes(sharex=True, sharey=True)
    order = ["marginals", "copula", "tree", "cart", "private_tree_no_noise", "private_tree_eps8", "private_tree_eps1"]
    names = LABEL | {"private_tree_no_noise": "Private tree, no noise", "private_tree_eps8": "Private tree, epsilon 8",
                     "private_tree_eps1": "Private tree, epsilon 1"}
    for c, ax in axes.items():
        s = t[t["configuration"] == c].set_index("setting").loc[order[::-1]]
        y = np.arange(len(s))
        ax.hlines(y, s["rare_share_rest_advantage"], s["rare_share_advantage"], color=GRID, lw=3, zorder=1)
        ax.hlines(y, s["rare_share_low"], s["rare_share_high"], color=ORANGE, lw=1.2, zorder=2)
        ax.scatter(s["rare_share_rest_advantage"], y, s=55, color=BLUE, edgecolor="white", zorder=3, label="All other records")
        ax.scatter(s["rare_share_advantage"], y, s=55, color=ORANGE, marker="D", edgecolor="white", zorder=3,
                   label="Holds a rare category (95% interval)")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [names[i] for i in s.index])
        ax.set(title=f"{MAIN[c]}: {int(s['rare_share_records'].iloc[0]):,} rare records", xlabel="Attack advantage (0 = no leak)")
        ax.grid(axis="y", visible=False)
    axes["uci_main"].legend(loc="lower right", fontsize=8.5)
    save(fig, "rare_records")


def subgroups(b):
    fig, axes = pair_of_axes(sharex=True)
    for c, ax in axes.items():
        for band, color, marker, label in (("large", BLUE, "o", "Largest group"), ("small", ORANGE, "D", "Smallest groups")):
            s = b[(b["configuration"] == c) & (b["band"] == band)].set_index("setting").loc[[f"private_tree_eps{e:g}" for e in EPS]]
            ax.plot(EPS, s["brier_loss"], color=color, marker=marker, lw=2, ms=7, mec="white",
                    label=f"{label} ({int(s['test_rows'].iloc[0]):,} test rows)")
            ax.fill_between(EPS, s["low"], s["high"], color=color, alpha=0.18, lw=0)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xscale("log")
        ax.set_xticks(EPS, [f"{e:g}" for e in EPS])
        ax.minorticks_off()
        ax.set(title=MAIN[c], xlabel="Epsilon of the private tree (log scale)")
        ax.legend(fontsize=8.5)
    axes["acs_main"].set_ylabel("Extra Brier score against real training data")
    save(fig, "subgroup_loss")


def size(t):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    fitted = {"acs_small": 2000, "acs_main": 10000, "acs_large": 40000, "uci_small": 2000, "uci_main": 10000}
    for ax, prefix, title in zip(axes, ("acs", "uci"), MAIN.values()):
        s = t[t["configuration"].str.startswith(prefix) & t["setting"].isin(LABEL)].assign(rows=lambda d: d["configuration"].map(fitted))
        for (g, label), color, marker in zip(LABEL.items(), (BLUE, ORANGE, AQUA, "#f2a600"), "osD^"):
            f = s[s["setting"] == g].sort_values("rows")
            ax.plot(f["rows"], f["advantage"], color=color, marker=marker, lw=2, ms=7, mec="white", label=label)
            ax.fill_between(f["rows"], f["advantage_low"], f["advantage_high"], color=color, alpha=0.18, lw=0)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xscale("log")
        ticks = sorted(s["rows"].unique())
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
        ax.minorticks_off()
        ax.set(title=title, xlabel="Rows the generator was fitted on (log scale)")
    axes[0].set_ylabel("Attack advantage (0 = no leak)")
    axes[1].legend(fontsize=8.5)
    save(fig, "leakage_by_table_size")


def main():
    FIGURES.mkdir(exist_ok=True)
    t = pd.read_csv(RESULTS / "settings.csv")
    b = pd.read_csv(RESULTS / "subgroups.csv")
    frontier(t)
    distance_against_attack(t)
    epsilon_curves(t)
    rare(t)
    subgroups(b)
    size(t)


if __name__ == "__main__":
    main()
