"""Generate the held-out raw log-odds distributions."""
import numpy as np

from calibration import PROMPTS


def plot_log_odds(directory, truth, scores, thresholds):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    correct, buggy = "#13628a", "#a33b28"
    raw, calibrated = "#333333", "#66528a"
    lower = 5 * np.floor(scores.min() / 5)
    upper = 5 * np.ceil(scores.max() / 5)
    with plt.rc_context({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42}):
        fig, panels = plt.subplots(2, 2, figsize=(5.5, 2.66), sharex=True, sharey=True, layout="constrained")
        for j, (ax, prompt, cutoff) in enumerate(zip(panels.flat, PROMPTS, thresholds, strict=True)):
            ax.axvspan(0, cutoff, color="#ece8f3", linewidth=0, zorder=0)
            ax.axvline(0, color=raw, linestyle=":", linewidth=1)
            ax.axvline(cutoff, color=calibrated, linestyle="-.", linewidth=1)
            for label, color, style in ((False, correct, "-"), (True, buggy, "--")):
                values = np.sort(scores[truth == label, j])
                ranks = np.arange(1, len(values) + 1) / len(values)
                ax.step(np.r_[lower, values, upper], np.r_[0, ranks, 1], where="post",
                        color=color, linestyle=style, linewidth=1.13)
                if not label:
                    flipped = (values > 0) & (values <= cutoff)
                    ax.plot(values[flipped], ranks[flipped], "o", color=color, markersize=3.5,
                            markeredgecolor="white", markeredgewidth=0.45)
            ax.set_title(f"{prompt}   CC threshold {cutoff:.3f}", loc="left", fontsize=9, pad=3)
            ax.set(xlim=(lower, upper), ylim=(-0.035, 1.055), yticks=(0, 0.5, 1),
                   xticks=np.arange(lower, upper + 1, 10))
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=2.5, pad=2)
        fig.supxlabel("Raw log odds $d$", fontsize=9)
        fig.supylabel("Empirical CDF", fontsize=9)
        fig.legend(handles=[
            Line2D([], [], color=correct, label="Correct"),
            Line2D([], [], color=buggy, linestyle="--", label="Buggy"),
            Line2D([], [], color=raw, linestyle=":", label="Raw cutoff ($d=0$)"),
            Line2D([], [], color=calibrated, linestyle="-.", label="CC cutoff"),
        ], loc="outside upper center", ncols=4, frameon=False, fontsize=8.5, handlelength=1.7,
           columnspacing=1.2)
        fig.savefig(directory / "log_odds_thresholds.pdf", metadata={"CreationDate": None})
        plt.close(fig)
