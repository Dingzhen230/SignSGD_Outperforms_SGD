import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import train
from noise import POOL_SEEDS, SAMPLES
from train import MODELS, OPTIMIZERS, SEEDS, checkpoints, run_dir


OUT = Path("figures")
NAMES = {"resnet20": "ResNet-20", "nanogpt": "nanoGPT", "llama": "LLaMA"}
LABELS = {"sgd": "SGD", "signsgd": "SignSGD", "muon": "Muon"}
COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")
STYLES = ("-", "--", "-.")


def save(fig, number, legend=False):
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=3)
    fig.savefig(OUT / f"figure{number}.pdf", bbox_inches="tight")
    plt.close(fig)


def aggregate(name, optimizer):
    runs = []
    for seed in SEEDS:
        path = run_dir(name, optimizer, seed) / "history.csv"
        runs.append(np.genfromtxt(path, delimiter=",", names=True, ndmin=1))
    cnn = name == "resnet20"
    keys = ["train_loss", "eval_loss", "eval_acc"]
    if cnn:
        keys.append("train_acc")
    result = {}
    for key in keys:
        if cnn:
            steps = np.arange(1, train.EPOCHS + 1)
        elif key == "train_loss":
            steps = np.arange(train.LOG_EVERY, train.STEPS + 1, train.LOG_EVERY)
        else:
            steps = np.arange(0, train.STEPS + 1, train.EVAL_EVERY)
        values = []
        for seed, run in zip(SEEDS, runs):
            valid = np.isfinite(run[key])
            if not np.array_equal(run["step"][valid], steps):
                raise ValueError(f"Incomplete {key}: {run_dir(name, optimizer, seed)}")
            values.append(run[key][valid])
        data = np.stack(values)
        if key.endswith("_acc"):
            data *= 100
        result[key] = steps, data.mean(axis=0), data.std(axis=0, ddof=1)
    return result


def table(curves):
    with (OUT / "table1.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "optimizer", "train_loss", "train_loss_sd",
                         "eval_loss", "eval_loss_sd", "accuracy_pct", "accuracy_sd_pct"])
        for (name, opt), metrics in curves.items():
            row = [NAMES[name], LABELS[opt]]
            for key, digits in [("train_loss", 4 if name == "resnet20" else 3),
                                ("eval_loss", 3), ("eval_acc", 2)]:
                _, mean, std = metrics[key]
                row.extend([f"{mean[-1]:.{digits}f}", f"{std[-1]:.{digits}f}"])
            writer.writerow(row)


def panel(ax, curves, name, key, overview=False):
    cnn = name == "resnet20"
    end = checkpoints(name)[-1]
    for i, opt in enumerate(OPTIMIZERS):
        x, y, sd = curves[name, opt][key]
        period = end // (4 if cnn else 5)
        marks = np.flatnonzero((x % max(period, 1) == 0) & (x > 0)).tolist()
        ax.plot(x, y, color=COLORS[i], label=LABELS[opt], marker=MARKERS[i],
                markersize=3.5, markevery=marks)
        if not overview:
            ax.fill_between(x, y - sd, y + sd, color=COLORS[i], alpha=0.17, linewidth=0)
    ax.set_xticks(np.linspace(0, end, 5 if cnn or overview else 6))
    ax.set_xlim(0, end)
    if not cnn and end >= 1_000:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))


def training():
    curves = {(m, o): aggregate(m, o) for m in MODELS for o in OPTIMIZERS}
    table(curves)
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.9), layout="constrained")
    for ax, name in zip(axes, MODELS):
        panel(ax, curves, name, "train_loss", overview=True)
        ax.set(title=NAMES[name], ylabel="Training loss",
               xlabel="Epoch" if name == "resnet20" else "Iteration")
        ax.legend(loc="upper right", fontsize=8)
    save(fig, 2)

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for row, (split, title) in enumerate([("train", "Training"), ("eval", "Test")]):
        for col, (metric, label) in enumerate([("loss", "Loss"), ("acc", "Accuracy (%)")]):
            ax = axes[row, col]
            panel(ax, curves, "resnet20", f"{split}_{metric}")
            ax.set(title=f"{title} {label.split()[0].lower()}", ylabel=label)
            if row == 1:
                ax.set_xlabel("Epoch")
    save(fig, 4, legend=True)

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.9), layout="constrained")
    metrics = [("train_loss", "Training loss"), ("eval_loss", "Validation loss"),
               ("eval_acc", "Validation token acc. (%)")]
    for row, name in enumerate(MODELS[1:]):
        axes[row, 0].set_ylabel(NAMES[name])
        for ax, (key, title) in zip(axes[row], metrics):
            panel(ax, curves, name, key)
            if row == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Iteration")
    save(fig, 5, legend=True)


def noise():
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    for i, name in enumerate(MODELS):
        path = run_dir(name, "sgd", SEEDS[0]) / "density.csv"
        z, pdf = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)
        x = 10**z
        label = "CNN" if name == "resnet20" else NAMES[name]
        ax.plot(x, pdf, color=COLORS[i], linestyle=STYLES[i], label=label)
        ax.fill_between(x, pdf, color=COLORS[i], alpha=0.15)
    ax.axvline(1, color="0.6", linestyle=":", linewidth=0.8)
    ax.set(xscale="log", xlim=(1e-3, 1e2), ylim=(0, None),
           xlabel=r"Normalized std $x_i=\hat{\sigma}_i/\overline{\hat{\sigma}}$",
           ylabel=r"$\hat{p}_h(z),\ z=\log_{10}x$")
    ax.legend()
    save(fig, 3)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True, layout="constrained")
    for ax, name in zip(axes, MODELS[1:]):
        for i, opt in enumerate(OPTIMIZERS):
            path = run_dir(name, opt, SEEDS[0]) / "noise.csv"
            data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
            if (not np.array_equal(data["step"], checkpoints(name))
                    or not np.all(data["samples"] == len(POOL_SEEDS) * SAMPLES)
                    or not np.isfinite(data["chi"]).all()):
                raise ValueError(f"Incomplete measurements: {path}")
            progress = 100 * data["step"] / data["step"][-1]
            ax.plot(progress, data["chi"], color=COLORS[i], label=LABELS[opt],
                    marker=MARKERS[i], linestyle=STYLES[i])
        ax.set(title=NAMES[name], xticks=[0, 25, 50, 75, 100])
    axes[0].set_ylabel(r"$\widehat{\chi}$")
    fig.supxlabel("Training progress (%)", fontsize=10)
    save(fig, 6, legend=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("training", "noise"))
    args = parser.parse_args()
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": "0.92", "legend.frameon": False, "pdf.fonttype": 42,
    })
    OUT.mkdir(exist_ok=True)
    if args.group == "training":
        training()
    else:
        noise()
