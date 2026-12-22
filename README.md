# Reproducing the 128-unit spatial RNN of Schaeffer et al.

An independent, single-seed reproduction of the small recurrent network in [Schaeffer et al., *Self-Supervised Learning of Representations for Space Generates Multi-Modular Grid Cells*, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/4846257e355f6923fc2a1fbe35099e91-Paper-Conference.pdf). The training configuration follows Appendix A, Table 1. This repository contains an independent implementation and instructions to train and evaluate the model.

**Outcome.** The trained network displayed repeating square-like fields. In this run we did not recover the multiple hexagonal grid modules of interest. This observation is limited to one network, one seed and the evaluation protocol below.

## Run the reproduction

This source-only release uses Python 3.11. Install PyTorch for your platform, then run from the repository root. A short CPU check is available before committing to a full run.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1
python model.py train --steps 1 --output trial.npz
python model.py smoke --weights trial.npz --output smoke.npz
```

For the full experiment, use a GPU with room for pairwise losses over 7,800 states per microbatch.

```bash
python model.py train --device cuda --steps 2000000 --output trained.npz
python model.py evaluate --weights trained.npz --output maps.npz
python analyze.py maps.npz --output results
```

The scripts create model parameters, two sets of evaluation maps, a PNG atlas of all 128 units and a table of square scores. Use fresh output paths. The trainer saves at the end. The original training run used fused GPU operations and later two-device gradient accumulation. The portable reference uses one device, so trajectories through parameter space can differ. The evaluation code was checked against the archived baseline on CPU. The full two-million-step optimization was not repeated with this portable version.

## Training choices

* Seed 2. A three-layer velocity MLP with two 128-unit ReLU hidden layers produces a 128 × 128 recurrent matrix at every step. The shared initial vector is learned. Rectification and L2 normalization follow each recurrent update.
* A microbatch consists of 130 permutations of the same 60 displacements. Each displacement component is uniform on [−0.15, 0.15] m. Two microbatch gradients are averaged per update.
* The objective is separation + 0.1 × invariance + 0.5 × capacity. On normalized states, let D be squared Euclidean distance. Separation averages exp(−D/0.32) over pairs farther than 0.05 m apart. Invariance averages D over distinct sample indices within 0.05 m. Each term divides by its own pair count. Capacity is one minus the squared norm of the mean normalized state. No additional isometry penalty was included.
* AdamW starts at 0.00002 with zero weight decay. The gradient norm limit is 0.1. The plateau scheduler receives mean loss every 1,000 updates, with factor 0.5, patience 10 and floor 0.0000002.

These choices specify how we interpreted the paper where implementation details were open. They do not identify the exact run behind any particular published panel.

## Evaluation and limits

For each sample, independent 60-step paths start at the origin. We omit the first five steps and accumulate in-window visits without reflecting the paths. The primary sample uses 61,440 paths (seed 20261021) and the holdout uses 30,720 (seed 20261221).

The map window spans 2.2 m with 50 × 50 bins. The paper shows a 2 m box in Appendix B. The atlas rescales colors separately for each neuron. Screening uses units with mean activity above 0.0001. The included analysis tests square symmetry. It does not perform the paper's module discovery procedure or compute hexagonal scores.

For G90, the script computes overlap-normalized spatial autocorrelation, then compares the 90° rotation with the mean at 45° and 135° over ten annuli. Units with G90 above 0.6 are screened for peaks. A square candidate must have a pair of autocorrelation peaks within 15° of orthogonality with a distance ratio at most 1.2. The peak search uses radii 4–45 bins and correlation at least 0.2. The strongest pair by its weaker peak defines the geometry. Repeatability requires a spacing ratio at most 1.1 and orientation agreement within 10° modulo 90°. These are descriptive checks. A count of repeatable square units cannot establish independent modules.

## Reference

Rylan Schaeffer, Mikail Khona, Tzuhsuan Ma, Cristóbal Eyzaguirre, Sanmi Koyejo and Ila Rani Fiete. [Self-Supervised Learning of Representations for Space Generates Multi-Modular Grid Cells](https://papers.nips.cc/paper_files/paper/2023/file/4846257e355f6923fc2a1fbe35099e91-Paper-Conference.pdf). Advances in Neural Information Processing Systems 36, 2023.
