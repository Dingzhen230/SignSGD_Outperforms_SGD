from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


STEPS = 3_000
RATES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def deterministic(sign):
    generator = torch.Generator().manual_seed(42)
    curvature = torch.ones(5_000)
    curvature[0] = 1_000
    start = torch.randn(5_000, generator=generator)
    start[0] /= curvature[0]
    best = None
    for lr in RATES:
        x = start.clone()
        losses = np.empty(STEPS)
        for t in range(STEPS):
            losses[t] = 0.5 * (curvature * x.square()).sum().item()
            g = curvature * x
            x -= lr * (g.sign() if sign else g)
        if np.isfinite(losses[-1]) and losses[-1] <= losses[0]:
            if best is None or losses[-1] < best[1][-1]:
                best = lr, losses
    return best


def stochastic(sign):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(42, 100, generator=generator)
    lr = 1e-2 if sign else 1e-3
    losses = np.empty((42, STEPS))
    for t in range(STEPS):
        losses[:, t] = (0.5 * x.square().sum(1)).numpy()
        g = x.clone()
        g[:, 0] += 100 * torch.randn(42, generator=generator)
        x -= lr * (g.sign() if sign else g)
    return losses


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for sign, label, color in [(False, "SGD", "blue"), (True, "SignSGD", "green")]:
        lr, curve = deterministic(sign)
        print(f"{label}: lr={lr:g}, final loss={curve[-1]:.6f}")
        axes[0].plot(curve, color=color, label=label)
        losses = stochastic(sign)
        low, high = np.percentile(losses, [10, 90], axis=0)
        axes[1].plot(losses.mean(0), color=color, label=label)
        axes[1].fill_between(np.arange(STEPS), low, high, color=color, alpha=0.3)
    axes[1].set_ylim(-2, 60)
    for ax in axes:
        ax.set(xlabel="Iteration", ylabel="Loss")
        ax.legend()
        ax.grid(linestyle="--", alpha=0.5)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/figure1.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
