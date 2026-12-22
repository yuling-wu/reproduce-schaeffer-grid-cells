# Reproducing the 128-unit spatial RNN of Schaeffer et al.

An independent, single-seed reproduction of the small recurrent network in [Schaeffer et al., *Self-Supervised Learning of Representations for Space Generates Multi-Modular Grid Cells*, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/4846257e355f6923fc2a1fbe35099e91-Paper-Conference.pdf). The training configuration follows Appendix A, Table 1. This repository contains our own implementation, trained parameters and measurements.

**What emerged?** After 2 million optimizer updates, 47 of 128 units showed repeatable square-like spatial geometry across two independent sets of trajectories. No unit with a valid primary hexagonal score exceeded 0.6. This run did not establish the emergence of multiple hexagonal grid modules. It covers one initialization and one network size. The two evaluation samples test repeatability within a single trained network.

[2M weights](data/weights.npz) · [Map arrays](data/maps.npz) · [Per-unit data](data/units.csv) · [Loss history](data/loss.csv)

## Training and checkpoint results

![Training loss and counts at archived checkpoints](figures/training.png)

## All 128 units at 2M updates

![Rate maps for every unit at the final checkpoint](figures/ratemaps.png)

Maps show mean hidden activity in each visited bin. Colors span each unit's own range. Consult the mean rates in [units.csv](data/units.csv) before comparing amplitudes. The original paper shows maps in a 2 m box in Appendix B. Our evaluation window is 2.2 m wide, with 50 × 50 bins.

## Reproduce the report

Run from the repository root with Python 3.11. The figure and data checks require only NumPy, SciPy and Matplotlib.

```bash
python -m pip install -r requirements.txt
python report.py
```

The script verifies file checksums, recomputes square scores and geometry from the two sets of maps, checks the archived hexagonal scores and renders both figures. Expected output is `Square geometry reproduced on both samples: 47`.

## Run the model

Install PyTorch separately for your platform. We tested the parameter replay on CPU with PyTorch 2.5.1.

```bash
python -m pip install torch==2.5.1
python model.py smoke --output smoke.npz
python model.py evaluate --output replay.npz
python -c "import numpy as np; a=np.load('data/maps.npz'); b=np.load('replay.npz'); [np.testing.assert_allclose(a[k],b[k],atol=1e-5) for k in a.files]"
```

The CPU replay reproduced all archived activity maps and occupancy counts exactly on the test machine. Numerical results can vary across devices and library versions. The smoke command checks execution using two batches per sample.

For a fresh run, use a GPU with enough memory for pairwise losses over 7,800 states per microbatch. The portable script writes its output at the end and refuses to overwrite an existing file.

```bash
python model.py train --device cuda --steps 2000000 --output trained.npz
python model.py evaluate --weights trained.npz --output new_maps.npz
python analyze.py new_maps.npz --output results
```

The archived training run used GPU acceleration, including fused losses and later two-device gradient accumulation. The portable trainer uses standard PyTorch on one device. We tested one optimizer update with it. The full 2M-step result comes from the archived run. Exact agreement after retraining is unverified.

## Training choices

* Seed 2. A three-layer velocity MLP with two 128-unit ReLU hidden layers produces a 128 × 128 recurrent matrix at every step. The shared initial vector is learned. Rectification and L2 normalization follow each recurrent update.
* A microbatch consists of 130 permutations of the same 60 displacements. Each displacement component is uniform on [−0.15, 0.15] m. Two microbatch gradients are averaged per update.
* The objective is separation + 0.1 × invariance + 0.5 × capacity. On normalized states, let D be squared Euclidean distance. Separation averages exp(−D/0.32) over pairs farther than 0.05 m apart. Invariance averages D over distinct sample indices within 0.05 m. Each term divides by its own pair count. Capacity is one minus the squared norm of the mean normalized state. No additional isometry penalty was included.
* AdamW starts at 0.00002 with zero weight decay. The gradient norm limit is 0.1. The plateau scheduler receives mean loss every 1,000 updates, with factor 0.5, patience 10 and floor 0.0000002.

These choices specify how we interpreted the paper where implementation details were open. They do not identify the exact run behind any particular published panel.

## Evaluation and limits

For each sample, independent 60-step paths start at the origin. We omit the first five steps and accumulate in-window visits without reflecting the paths. The primary sample uses 61,440 paths (seed 20261021) and the holdout uses 30,720 (seed 20261221).

| Final measurement | Units |
|---|---:|
| Mean primary activity above 0.0001 | 123 |
| Valid primary G60 | 117 |
| Primary G60 above 0.6 | 0 |
| Primary G90 above 0.6 | 50 |
| Same IDs above 0.6 on both G90 evaluations | 50 |
| Also matched in spacing and orientation | 47 |

G60 and G90 are independent screening metrics used in this reproduction. The archived G60 measure compares the weaker of the 60° and 120° rotations with the strongest of 30°, 90° and 150° across radial windows. Six active units lacked a valid primary G60. Missing scores are left blank. The original G60 extractor is outside this release, so the report verifies its saved output only.

For G90, the script computes overlap-normalized spatial autocorrelation, then compares the 90° rotation with the mean at 45° and 135° over ten annuli. For units with G90 above 0.6, we check for a pair of autocorrelation peaks within 15° of orthogonality with a distance ratio at most 1.2. The peak search uses radii 4–45 bins and correlation at least 0.2. The strongest pair by its weaker peak defines the geometry. Repeatability requires a spacing ratio at most 1.1 and orientation agreement within 10° modulo 90°. These are descriptive checks. A count of repeatable square units cannot establish independent modules.

## Data

| File | Contents |
|---|---|
| [weights.npz](data/weights.npz) | Seven FP32 arrays from the final model, without optimizer state |
| [maps.npz](data/maps.npz) | `iid` and `hold` arrays indexed by unit, y, x, and their 50 × 50 occupancy counts |
| [units.csv](data/units.csv) | Per-unit scores and flags, indexed from 0 to 127 |
| [checkpoints.csv](data/checkpoints.csv) | Eight evaluations from 25k to 2M updates |
| [loss.csv](data/loss.csv) | Loss components and learning rate at the first step and every 100 updates |
| [SHA256SUMS](data/SHA256SUMS) | Integrity checks for the five data files |

## Reference

Rylan Schaeffer, Mikail Khona, Tzuhsuan Ma, Cristóbal Eyzaguirre, Sanmi Koyejo and Ila Rani Fiete. [Self-Supervised Learning of Representations for Space Generates Multi-Modular Grid Cells](https://papers.nips.cc/paper_files/paper/2023/file/4846257e355f6923fc2a1fbe35099e91-Paper-Conference.pdf). Advances in Neural Information Processing Systems 36, 2023.
