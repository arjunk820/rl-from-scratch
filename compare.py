"""Compare the three baselines from the runs saved in results/. Run: python compare.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASELINES = ["none", "normalize", "value"]
SEEDS = range(5)
WINDOW = 20

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, baseline in zip(axes, BASELINES):
    smoothed = []
    print(f"\n{baseline}\nseed  last 100  biggest drop  whole run")
    for seed in SEEDS:
        history = np.load(Path("results") / f"{baseline}-seed{seed}.npy")
        smooth = np.convolve(history, np.ones(WINDOW) / WINDOW, mode="valid")
        drop = (np.maximum.accumulate(smooth) - smooth).max()
        print(f"{seed:4d}  {history[-100:].mean():8.1f}  {drop:12.1f}  {history.mean():9.1f}")
        smoothed.append(smooth)
        ax.plot(range(WINDOW - 1, len(history)), smooth, color="C0", alpha=0.3)
    ax.plot(range(WINDOW - 1, len(history)), np.mean(smoothed, axis=0), color="C1", linewidth=2.5)
    ax.axhline(475, color="gray", linestyle="--", linewidth=1)
    ax.set_title(baseline)
    ax.set_xlabel("episode")
axes[0].set_ylabel(f"return ({WINDOW}-episode average)")
fig.suptitle("REINFORCE on CartPole-v1: each seed (blue), average of 5 seeds (orange), 475 bar (dashed)")
fig.tight_layout()
fig.savefig("results/baseline-comparison.png", dpi=120)
print("\nsaved results/baseline-comparison.png")
