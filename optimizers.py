import math

import torch


class SignSGD(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                p.add_(p.grad.sign(), alpha=-lr)


def newton_schulz(g):
    # Keller Jordan, Muon: five quintic Newton-Schulz steps.
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transpose = x.size(0) > x.size(1)
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        gram = x @ x.mT
        poly = b * gram + c * gram @ gram
        x = a * x + poly @ x
    return x.mT if transpose else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.ndim >= 2 and g.size(0) < 10_000:
                    matrix = g.flatten(1)
                    update = newton_schulz(matrix).reshape_as(p)
                    scale = 0.2 * math.sqrt(max(matrix.shape))
                    p.add_(update.to(p.dtype), alpha=-lr * scale)
                else:
                    state = self.state[p]
                    if not state:
                        state.update(step=0, m=torch.zeros_like(g), v=torch.zeros_like(g))
                    state["step"] += 1
                    t = state["step"]
                    b1, b2 = 0.9, 0.95
                    m = state["m"].lerp_(g, 1 - b1)
                    v = state["v"].lerp_(g.square(), 1 - b2)
                    correction = (1 - b1**t) / math.sqrt(1 - b2**t)
                    p.add_(m / (v.sqrt() + 1e-8), alpha=-lr / correction)


def make_optimizer(name, params, lr, cnn):
    decay = 1e-4 if cnn else 0.0
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=decay)
    if name == "signsgd":
        return SignSGD(params, lr=lr, weight_decay=decay)
    if name == "muon":
        return Muon(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")
