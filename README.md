# When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds

**Hongyi Tao, Dingzhi Yu, and Lijun Zhang** · NeurIPS 2026 · [Paper](https://openreview.net/pdf?id=Up1I1hhYE6)

This repository contains the official PyTorch code for Section 6 and Appendix E of our paper. We study how curvature and coordinate-wise gradient noise affect the relative performance of SignSGD and SGD. We compare both methods with Muon on image classification and language model pretraining.

## Repository Structure

| File | Purpose |
| --- | --- |
| [`toy.py`](toy.py) | Run the deterministic and stochastic quadratic examples. |
| [`cifar.py`](cifar.py) | Define ResNet-20 and load CIFAR-10. |
| [`c4.py`](c4.py), [`language.py`](language.py) | Prepare C4 and define nanoGPT and LLaMA. |
| [`train.py`](train.py), [`optimizers.py`](optimizers.py) | Train and evaluate each model with SGD, SignSGD, or Muon. |
| [`noise.py`](noise.py) | Estimate coordinate-wise gradient noise at frozen checkpoints. |
| [`plot.py`](plot.py) | Generate Figures 2–6 and Table 1 from the results in `runs/`. |

## 1. Environment Setup

We ran the training experiments on a single 96 GB GPU with PyTorch 2.11 and CUDA 13.0. Run the following commands from the repository root:

```bash
conda create -n signsgd python=3.10 -y
conda activate signsgd
python -m pip install -r requirements.txt
```

## 2. Toy Models (Figure 1)

The two quadratic examples isolate different effects. In Figure 1a, the curvature along the first coordinate is 1,000 times that along each other coordinate. In Figure 1b, only the first gradient coordinate receives Gaussian noise.

```bash
python toy.py
```

The script saves both panels in `figures/figure1.pdf`.

## 3. ResNet-20 and Language Model Experiments

By default, `train.py` runs each optimizer with seeds 42, 43, and 44 (nine runs per model). Each run writes its metrics to `runs/<model>/<optimizer>/seed-<seed>/history.csv`.

### ResNet-20 on CIFAR-10

We follow the CIFAR-10 setup of [Bernstein et al. (2018)](https://github.com/jxbz/signSGD). The script downloads CIFAR-10 to `data/cifar10/` and trains ResNet-20 for 160 epochs with a batch size of 128. The learning rate drops by a factor of 10 after epochs 80 and 120.

```bash
python train.py resnet20
```

### nanoGPT and LLaMA on C4

The language models build on the [LLM Optimizer Benchmark](https://github.com/epfml/llm-optimizer-benchmark). Prepare the English [C4](https://huggingface.co/datasets/allenai/c4) subset once for both models with the GPT-2 tokenizer:

```bash
python c4.py
```

If you already have the tokenized data, place the `uint16` files in `data/c4/train.bin` (4,298,215,483 tokens) and `data/c4/val.bin` (27,424,234 tokens) and skip this step.

Each model trains for 20,000 updates with 256 sequences of 512 tokens per batch. The cosine schedule uses 1,000 warmup steps. The peak learning rates are 0.01 for SGD, 0.0001 for SignSGD, and 0.001 for Muon.

```bash
python train.py nanogpt
python train.py llama
```

### Selecting a single run

For a single run, choose an optimizer (`sgd`, `signsgd`, or `muon`) and a seed. For example:

```bash
python train.py nanogpt --optimizer signsgd --seed 42
```

For the C4 learning-rate search in Appendix E.1, add `--lr 1e-2`, `--lr 1e-3`, or `--lr 1e-4` to an SGD or SignSGD command. These runs use separate `grid-<lr>/` directories.

### Training curves and final metrics (Figures 2, 4, 5 and Table 1)

After training all three models with the default settings, run:

```bash
python plot.py training
```

The script writes the following files to `figures/`:

- `figure2.pdf`: training loss for each optimizer on all three models.
- `figure4.pdf` and `figure5.pdf`: training and test curves for ResNet-20, and training and validation curves for nanoGPT and LLaMA.
- `table1.csv`: final training loss, held-out loss, and held-out accuracy, with means and sample standard deviations across the three seeds.

## 4. Coordinate-Wise Gradient Noise (Figures 3 and 6)

The default runs with seed 42 save checkpoints at 0%, 25%, 50%, 75%, and 100% of training. At each checkpoint, `noise.py` freezes the parameters and uses 10,000 raw mini-batch gradients to estimate the noise standard deviation of each coordinate (Appendix E.2).

```bash
python noise.py resnet20
python noise.py nanogpt
python noise.py llama
python plot.py noise
```

Figure 3 compares the distributions of normalized noise standard deviations halfway through SGD training. Figure 6 tracks the noise concentration coefficient $\widehat{\chi}$ across all five checkpoints for each optimizer on nanoGPT and LLaMA.

## Citation

```bibtex
@inproceedings{tao2026when,
  title     = {When and Why {SignSGD} Outperforms {SGD}: A Theoretical Study Based on $\ell_1$-norm Lower Bounds},
  author    = {Tao, Hongyi and Yu, Dingzhi and Zhang, Lijun},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/pdf?id=Up1I1hhYE6}
}
```
