import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import MultiStepLR, OneCycleLR

import c4
import cifar
import language
from optimizers import make_optimizer


MODELS = ("resnet20", "nanogpt", "llama")
OPTIMIZERS = ("sgd", "signsgd", "muon")
SEEDS = (42, 43, 44)
CNN_LR = {"sgd": 0.1, "signsgd": 0.001, "muon": 0.01}
LM_LR = {"sgd": 0.01, "signsgd": 0.0001, "muon": 0.001}
EPOCHS = 160
STEPS = 20_000
WARMUP = 1_000
LOG_EVERY = 50
EVAL_EVERY = 100
EVAL_BATCHES = 64


def run_dir(name, optimizer, seed):
    return Path("runs") / name / optimizer / f"seed-{seed}"


def checkpoints(name):
    total = EPOCHS if name == "resnet20" else STEPS
    return tuple(total * k // 4 for k in range(5))


def initialize(name, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if name == "resnet20":
        model = cifar.ResNet20().to(device)
        return model, lambda x, y: F.cross_entropy(model(x), y)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = language.make_model(name).to(device)

    def forward(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1)
            if model.training:
                return loss
            return loss, logits

    return model, torch.compile(forward) if device.type == "cuda" else forward


def to_device(batch, device):
    x, y = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def cifar_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            x, y = to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if training:
                loss = F.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * y.size(0)
            else:
                total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            count += y.size(0)
    return total_loss / count, correct / count


@torch.no_grad()
def evaluate_lm(model, forward, reader, device):
    model.eval()
    losses, accuracies = [], []
    for i in range(EVAL_BATCHES):
        x, y = to_device(reader.batch(i), device)
        loss, logits = forward(x, y)
        losses.append(loss)
        accuracies.append((logits.argmax(-1) == y).float().mean())
        del logits
    model.train()
    return torch.stack(losses).mean().item(), torch.stack(accuracies).mean().item()


def train(name, optimizer, seed, device, grid_lr=None):
    cnn = name == "resnet20"
    lr = (CNN_LR if cnn else LM_LR)[optimizer] if grid_lr is None else grid_lr
    directory = run_dir(name, optimizer, seed)
    if grid_lr is not None:
        directory = directory.parent / f"grid-{lr:g}" / directory.name
    if directory.exists():
        raise FileExistsError(f"Run already exists: {directory}")
    if cnn:
        train_data = cifar.loader(cifar.dataset(True), seed)
        eval_data = cifar.loader(cifar.dataset(False))
    else:
        train_data = c4.Reader("train", 300_000 + seed)
        eval_data = c4.Reader("val", 300_000 + seed)

    model, forward = initialize(name, seed, device)
    opt = make_optimizer(optimizer, model.parameters(), lr, cnn)
    if cnn:
        schedule = MultiStepLR(opt, milestones=[80, 120], gamma=0.1)
    else:
        schedule = OneCycleLR(
            opt, max_lr=lr, total_steps=STEPS, pct_start=WARMUP / STEPS,
            anneal_strategy="cos", cycle_momentum=False, div_factor=100, final_div_factor=1,
        )

    directory.mkdir(parents=True)
    points = checkpoints(name)
    save = seed == SEEDS[0] and grid_lr is None
    with (directory / "history.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "train_acc", "eval_loss", "eval_acc"])
        for step in range(points[-1] + 1):
            train_loss = train_acc = eval_loss = eval_acc = None
            if cnn:
                if step > 0:
                    train_loss, train_acc = cifar_epoch(model, train_data, device, opt)
                    schedule.step()
                    eval_loss, eval_acc = cifar_epoch(model, eval_data, device)
            else:
                if step > 0:
                    loss = forward(*to_device(train_data.batch(step - 1), device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    schedule.step()
                    opt.zero_grad(set_to_none=True)
                    if step % LOG_EVERY == 0:
                        train_loss = loss.item()
                if step % EVAL_EVERY == 0:
                    eval_loss, eval_acc = evaluate_lm(model, forward, eval_data, device)

            if save and step in points:
                torch.save(model.state_dict(), directory / f"step-{step}.pt")
            if train_loss is not None or eval_loss is not None:
                values = (train_loss, train_acc, eval_loss, eval_acc)
                row = [step, *("" if v is None else f"{v:.6f}" for v in values)]
                writer.writerow(row)
                file.flush()
                print(directory, *row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--optimizer", choices=OPTIMIZERS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--lr", type=float, choices=(1e-2, 1e-3, 1e-4))
    args = parser.parse_args()
    if args.lr is not None and (args.model == "resnet20" or args.optimizer not in ("sgd", "signsgd")):
        parser.error("--lr requires nanogpt or llama and --optimizer sgd or signsgd")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for optimizer in ([args.optimizer] if args.optimizer else OPTIMIZERS):
        for seed in ([args.seed] if args.seed is not None else SEEDS):
            train(args.model, optimizer, seed, device, args.lr)
