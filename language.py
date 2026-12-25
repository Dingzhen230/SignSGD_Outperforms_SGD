# Model definitions adapted from epfml/llm-optimizer-benchmark.
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    n_layer: int
    n_embd: int = 768
    n_head: int = 12
    vocab_size: int = 50304
    sequence_length: int = 512
    multiple_of: int = 256
    init_std: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)
        return z.type_as(x) * self.weight


def norm(dim, llama):
    return RMSNorm(dim) if llama else nn.LayerNorm(dim, bias=False)


def rotary_table(dim, length):
    freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(length, device=freq.device), freq).float()
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def rotate(x, table):
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    cos, sin = table[None, :, None, :, 0], table[None, :, None, :, 1]
    real = pairs[..., 0] * cos - pairs[..., 1] * sin
    imag = pairs[..., 0] * sin + pairs[..., 1] * cos
    return torch.stack((real, imag), dim=-1).flatten(3)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.n_embd
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(dim, 3 * dim, bias=False)
        self.c_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, table):
        b, t, d = x.shape
        shape = (b, t, self.n_head, d // self.n_head)
        q, k, v = self.c_attn(x).split(d, dim=2)
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        if table is not None:
            q, k = rotate(q, table), rotate(k, table)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.c_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg, llama):
        super().__init__()
        self.llama = llama
        d = cfg.n_embd
        if llama:
            m = cfg.multiple_of
            hidden = ((8 * d // 3 + m - 1) // m) * m
            self.w1 = nn.Linear(d, hidden, bias=False)
            self.w2 = nn.Linear(d, hidden, bias=False)
        else:
            hidden = 4 * d
            self.c_fc = nn.Linear(d, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        if self.llama:
            return self.c_proj(F.silu(self.w1(x)) * self.w2(x))
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg, llama):
        super().__init__()
        self.ln_1 = norm(cfg.n_embd, llama)
        self.attn = Attention(cfg)
        self.ln_2 = norm(cfg.n_embd, llama)
        self.mlp = MLP(cfg, llama)

    def forward(self, x, table):
        x = x + self.attn(self.ln_1(x), table)
        return x + self.mlp(self.ln_2(x))


class GPTBase(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.register_buffer("freqs_cis", None, persistent=False)
        self._build(llama=False)

    def _build(self, llama):
        cfg = self.config
        d = cfg.n_embd
        layers = nn.ModuleDict(dict(wte=nn.Embedding(cfg.vocab_size, d)))
        if not llama:
            layers.wpe = nn.Embedding(cfg.sequence_length, d)
        layers.h = nn.ModuleList(Block(cfg, llama) for _ in range(cfg.n_layer))
        layers.ln_f = norm(d, llama)
        self.transformer = layers
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=cfg.init_std)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, std=cfg.init_std / math.sqrt(2 * cfg.n_layer))

    def forward(self, x):
        t = x.size(1)
        assert t <= self.config.sequence_length
        h = self.transformer.wte(x)
        table = self.freqs_cis
        if table is None:
            pos = torch.arange(t, device=x.device).unsqueeze(0)
            h = h + self.transformer.wpe(pos)
        else:
            table = table[:t]
        for block in self.transformer.h:
            h = block(h, table)
        return self.lm_head(self.transformer.ln_f(h))


class Llama(GPTBase):
    def __init__(self, cfg):
        # Initializing the GPT layers first preserves the experiment's RNG sequence.
        super().__init__(cfg)
        self.freqs_cis = rotary_table(cfg.n_embd // cfg.n_head, cfg.sequence_length)
        self._build(llama=True)


def make_model(name):
    if name == "nanogpt":
        return GPTBase(Config(n_layer=12))
    if name == "llama":
        return Llama(Config(n_layer=13))
    raise ValueError(f"Unknown model: {name}")
