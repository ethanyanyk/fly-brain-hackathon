import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(sys.argv[1])))
style = {"fly": ("Fly wiring", "#2a78d6", "-"),
         "shuffled": ("Shuffled wiring (re-tuned, mean of 10)", "#eb6834", "-"),
         "simple": ("Simple rule", "#1b1b1a", "--")}
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor="white")
for ax, (cond, xl) in zip(axes, [("noise", "Random camera noise (deg)"),
                                 ("shake", "Camera shake / jitter (deg)"),
                                 ("dropped", "Frames lost (%)")]):
    for key, (label, colour, ls) in style.items():
        r = [x for x in rows if x["condition"] == cond and x["controller"] == key]
        x = [float(v["level"]) for v in r]
        ax.plot(x, [float(v["mae_deg"]) for v in r], ls, color=colour, marker="o", ms=4, lw=2, label=label)
        if key == "shuffled":
            ax.fill_between(x, [float(v["mae_min"]) for v in r], [float(v["mae_max"]) for v in r],
                            color=colour, alpha=0.15, lw=0, label="Range of the 10 shuffles")
    ax.set_xlabel(xl); ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Average aiming error (deg), lower is better"); axes[0].set_ylim(0, None)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(sys.argv[2], dpi=170)
