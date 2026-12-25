import argparse
import csv
from itertools import islice

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import c4
import cifar
from train import MODELS, OPTIMIZERS, SEEDS, checkpoints, initialize, run_dir, to_device


POOL_SEEDS = (400_042, 500_042, 600_042, 700_042)
SAMPLES = 2_500


def batches(dataset, seed):
    if dataset is None:
        reader = c4.Reader("train", seed, replacement=True)
        for step in range(SAMPLES):
            yield reader.batch(step)
    else:
        loader = cifar.loader(dataset, seed, probe=True)
        if not len(loader):
            raise ValueError("No full mini-batch available")
        while True:
            yield from loader


class Moments:
    def __init__(self, parameters, device):
        size = sum(p.numel() for p in parameters)
        self.count = 0
        self.mean = torch.zeros(size, device=device, dtype=torch.float32)
        self.m2 = torch.zeros_like(self.mean)

    @torch.no_grad()
    def update(self, parameters):
        self.count += 1
        n = self.count
        offset = 0
        for p in parameters:
            if p.grad is None:
                raise RuntimeError("Missing gradient for a trainable parameter")
            segment = slice(offset, offset + p.numel())
            delta = p.grad.flatten().float() - self.mean[segment]
            self.mean[segment].add_(delta, alpha=1 / n)
            if n > 1:
                self.m2[segment].addcmul_(delta, delta, value=(n - 1) / n)
            offset += p.numel()

    def merge(self, other):
        n, m = self.count, other.count
        delta = other.mean - self.mean
        self.mean += delta * (m / (n + m))
        self.m2 = self.m2 + other.m2 + delta.square() * (n * m / (n + m))
        self.count += m

    def std(self):
        if self.count < 2:
            raise ValueError("At least two gradients are required")
        return (self.m2 / (self.count - 1)).sqrt()


def measure(model, forward, dataset, device):
    params = [p for p in model.parameters() if p.requires_grad]
    buffers = [(b, b.clone()) for b in model.buffers()]
    merged = None
    model.train()
    try:
        for seed in POOL_SEEDS:
            torch.manual_seed(seed)
            pool = Moments(params, device)
            for batch in islice(batches(dataset, seed), SAMPLES):
                for buf, initial in buffers:
                    buf.copy_(initial)
                model.zero_grad(set_to_none=True)
                loss = forward(*to_device(batch, device))
                loss.backward()
                pool.update(params)
            if pool.count != SAMPLES or not torch.isfinite(pool.m2).all():
                raise RuntimeError(f"Invalid gradient pool for seed {seed}")
            if merged is None:
                merged = pool
            else:
                merged.merge(pool)
            print(f"{merged.count} gradients", flush=True)
    finally:
        for buf, initial in buffers:
            buf.copy_(initial)
        model.zero_grad(set_to_none=True)
    return merged.std().cpu().numpy()


def concentration(sigma):
    total = sigma.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Expected finite, nonzero total noise")
    squared = np.einsum("i,i->", sigma, sigma, dtype=np.float64)
    return sigma.size * squared / total**2


def density(sigma):
    mean = sigma.mean(dtype=np.float64)
    edges = np.linspace(-3.5, 2.5, 1201)
    width = edges[1] - edges[0]
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for start in range(0, sigma.size, 1_048_576):
        block = sigma[start:start + 1_048_576]
        z = np.log10(block[block > 0].astype(np.float64) / mean)
        counts += np.histogram(z, bins=edges)[0]
    pdf = gaussian_filter1d(counts / (sigma.size * width), 0.055 / width, mode="constant")
    return np.column_stack(((edges[1:] + edges[:-1]) / 2, pdf))


def probe(name, optimizer, device):
    directory = run_dir(name, optimizer, SEEDS[0])
    points = checkpoints(name)
    for step in points:
        path = directory / f"step-{step}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    dataset = cifar.dataset(True) if name == "resnet20" else None
    model, forward = initialize(name, SEEDS[0], device)
    with (directory / "noise.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "samples", "chi"])
        for step in points:
            print(directory, step, flush=True)
            state = torch.load(directory / f"step-{step}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            del state
            sigma = measure(model, forward, dataset, device)
            chi = concentration(sigma)
            if optimizer == "sgd" and step == points[2]:
                np.savetxt(directory / "density.csv", density(sigma), delimiter=",",
                           header="log10_x,density", comments="")
            writer.writerow([step, SAMPLES * len(POOL_SEEDS), chi])
            file.flush()
            print(f"chi = {chi:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--optimizer", choices=OPTIMIZERS)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for optimizer in ([args.optimizer] if args.optimizer else OPTIMIZERS):
        probe(args.model, optimizer, device)
