"""Turn results/results.json into results/RESULTS.md and results/convergence.png."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results/results.json"))
n = len(R["seeds"])


def ms(v, d=2):
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"


rows = ["| Method | Train PESQ | Test PESQ | Test SNR (dB) |", "|---|---|---|---|"]
for name, r in R["fixed"].items():
    rows.append(f"| {name} | {r['train_pesq']:.2f} | {r['test_pesq']:.2f} | {r['test_snr']:.1f} |")
for name, runs in R["methods"].items():
    rows.append(f"| {name} | {ms([x['train_pesq'] for x in runs])} | {ms([x['test_pesq'] for x in runs])} | "
                f"{ms([x['test_snr'] for x in runs], 1)} |")

# chosen on training PESQ only, so the test set is never used to pick anything
best_name, best_runs = max(R["methods"].items(), key=lambda kv: np.mean([x["train_pesq"] for x in kv[1]]))
best_run = max(best_runs, key=lambda x: x["train_pesq"])

md = [f"# Results\n",
      f"{R['bits']} bits per sample at 16 kHz ({R['bits'] * 16} kbit/s), pre-filter order {R['order']}, "
      f"{R['budget']} evaluations per run, {n} seeds per method (mean ± standard deviation).\n",
      f"Optimised on {len(R['train_files'])} recordings from 4 speakers; tested on {len(R['test_files'])} recordings "
      f"from 4 other speakers saying different sentences.\n",
      *rows, "",
      f"Best filter of the method with the highest mean training PESQ ({best_name}, seed {best_run['seed']}, "
      f"test PESQ {best_run['test_pesq']:.2f}): "
      f"`B(z) = {' '.join(f'{c:+.3f}z^-{i}' if i else f'{c:.3f}' for i, c in enumerate(best_run['fir']))}`\n",
      "![Best training PESQ against the number of evaluations](convergence.png)\n"]
open("results/RESULTS.md", "w").write("\n".join(md))

fig, ax = plt.subplots(figsize=(7, 4))
for name, runs in R["methods"].items():
    curves = np.array([np.pad(c["curve"], (0, R["budget"] - len(c["curve"])), mode="edge") for c in runs])
    m, s = curves.mean(0), curves.std(0)
    x = np.arange(1, R["budget"] + 1)
    ax.plot(x, m, label=name)
    ax.fill_between(x, m - s, m + s, alpha=0.15)
ax.axhline(R["fixed"]["No pre-filter (PCM)"]["train_pesq"], color="grey", ls="--", lw=1, label="No pre-filter (PCM)")
ax.axhline(R["fixed"]["Pre-emphasis 1 - 0.7 z^-1"]["train_pesq"], color="grey", ls=":", lw=1,
           label="Pre-emphasis 1 - 0.7 z^-1")
ax.set_xlabel("Objective evaluations")
ax.set_ylabel("Best training PESQ so far")
ax.set_title(f"Mean of {n} seeds, band = ± 1 standard deviation")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/convergence.png", dpi=150)
print("\n".join(md))
