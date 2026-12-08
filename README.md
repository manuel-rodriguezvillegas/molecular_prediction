# How much 3D geometry does a GNN need? Message passing with geometry on QM9

<p align="center">
  <img src="assets/molecule.png" width="300">
  <br>
  <em>Image source: <a href="https://www.researchgate.net/publication/377508996_Mode_Collapse_Alleviation_of_Reinforcement_Learning-based_GANs_in_Drug_Design">ResearchGate</a></em>
</p>

This project measures how much each kind of 3D geometric information helps graph
neural networks to predict quantum chemical properties of small molecules (QM9). Five
models form a ladder in which **each step adds one ingredient**. All of them follow the
same training protocol and have about 200k parameters:

| Model | Sees | Symmetry of the prediction | What the step measures |
|---|---|---|---|
| **GIN** | atom features + bond graph | invariant (ignores coordinates) | baseline without geometry |
| **GINEdge** | + bond types | invariant (ignores coordinates) | value of bond types |
| **GINDist** | + bond lengths | invariant to E(3) | value of distances |
| **EGNNStatic** | same as GINDist, with EGNN layers | invariant to E(3) | architecture, with the same information |
| **EGNN** | + equivariant coordinate updates | invariant output, equivariant coordinates | value of equivariance (information about angles) |

**Full report: [`report/report.pdf`](report/report.pdf)** (methods, results, discussion
and limitations).

Two further analyses look at *why* geometry helps:

1. **Coordinate noise**: the coordinates are perturbed at test time, without
   retraining. GIN and GINEdge never read coordinates, so their curves must be flat,
   which serves as a sanity check.
2. **Over-squashing**: the Ollivier-Ricci curvature of every bond identifies
   topological bottlenecks. Does the improvement over GIN grow where bottlenecks are
   stronger, *once the size of the molecule is taken into account*?

## Targets

Four QM9 properties that depend on different physics, predicted jointly by one model:

| Property | Symbol | Unit | Extensive / intensive |
|---|---|---|---|
| Dipole moment | `mu` | D | neither (norm of a vector sum) |
| Isotropic polarisability | `alpha` | a0^3 | extensive |
| HOMO-LUMO gap | `gap` | eV | intensive |
| Heat capacity (298 K) | `Cv` | cal/mol/K | extensive |

## Methodology

- **Random split** 110k / 10k / ~10.8k with a fixed seed. QM9 is stored in the order in
  which the molecules were enumerated, so consecutive blocks contain different kinds of
  molecules. Every model and seed is evaluated on the same molecules.
- Targets are standardised with **statistics of the training set only**. The loss and
  the model selection use normalised units, so the four targets weigh the same. Results
  are reported in both normalised and physical units.
- **Shared network with one head for each target**: the readout combines a sum and a
  mean over the atoms (the sum suits extensive properties, the mean intensive ones),
  followed by a small MLP for each property.
- **Same protocol for all models**: Adam (lr 5e-4), cosine schedule, 300 epochs,
  batch 96, L1 loss, gradient clipping, early stopping (patience 50). The **checkpoint
  with the best validation error** is restored before testing.
- **3 seeds for each model**, reported as mean ± std.
- **Tests** check the properties the design relies on: invariance of every model to
  E(3) (including reflections) and to permutations of the atoms, equivariance of the
  EGNN coordinates, independence of GIN and GINEdge from the coordinates, curvature on
  graphs computed by hand, integrity of the split, and restoration of checkpoints.

## Project structure

```
molecular_prediction/
├── main.py                         # CLI entry point (python main.py <command>)
├── Dockerfile                      # GPU training image
├── scripts/dgx_train.sh            # launcher for several GPUs: models x seeds, then analyses
├── src/molecular_prediction/
│   ├── config.py                   # configuration
│   ├── cli.py                      # commands: params, data, train, compare, noise, curvature, all
│   ├── data/                       # QM9 loading, random split, normalisation, coordinate noise
│   ├── models/                     # GIN family, EGNN / EGNNStatic, distance features and readout
│   ├── training/                   # trainer, early stopping, metrics, checkpoints
│   └── experiments/                # comparison, noise experiments, curvature analysis, plots
├── tests/                          # pytest tests (run on CPU in seconds)
├── results/                        # committed: JSON summaries, metrics of every run, figures
└── outputs/                        # ignored by git: checkpoints, TensorBoard logs, caches
```

## Usage

```bash
uv sync                                   # install (Python 3.11, locked dependencies)
uv run pytest                             # tests
uv run python main.py params              # parameter count of every model
uv run python main.py all --smoke --device cpu   # quick run of the whole pipeline in ~30 s
```

Full pipeline on a single machine:

```bash
uv run python main.py train --device cuda          # 5 models x 3 seeds
uv run python main.py compare                      # results/comparison.json + figures
uv run python main.py noise --device cuda          # results/noise_ablation.json
uv run python main.py curvature --device cuda      # results/curvature_analysis.json
```

To train a model with coordinate noise, add the noise level to the name of the run. The
coordinates of every training batch then receive Gaussian noise of that sigma (in
Angstrom), while validation and test stay clean. The analyses include every finished run
by default:

```bash
uv run python main.py train --models GINDist+noise0.05 EGNN+noise0.05 --device cuda
```

`train` skips the runs whose results already exist, so it can be resumed after an
interruption (`--overwrite` forces retraining). TensorBoard: `tensorboard --logdir outputs/runs`.

### On a server with several GPUs (e.g. NVIDIA DGX) with Docker

Requirements on the host: NVIDIA driver (>= 570 recommended for CUDA 12.8) and the
NVIDIA Container Toolkit.

```bash
git clone <repository-url> && cd molecular_prediction
scripts/dgx_train.sh                                  # detects the GPU partitions (MIG) by itself
GPUS="0 1 2 3" JOBS_PER_GPU=2 scripts/dgx_train.sh    # or choose full GPUs explicitly
```

The script builds the image, downloads QM9 once, trains every pair of model and seed in
parallel across the available devices, and then runs the three analyses. The training
state is saved every epoch, so if the job or the session is killed, running the same
command again skips the finished runs and resumes the interrupted one from its last
epoch. Containers run as your user, and `data/`, `outputs/` and `results/` are
directories of the host, so everything persists. Afterwards, commit `results/` to bring
the numbers and figures back:

```bash
git add results && git commit -m "Add DGX results" && git push
```

## Results

5 architectures x 3 seeds, plus two variants trained with noise x 3 seeds, 300 epochs
each, on a partition of an NVIDIA H200 GPU with 18 GB (about 1 h per run). Test MAE on
clean geometries, mean ± std over seeds (combined score in normalised units, targets in
physical units):

| Model | Params | Combined | mu [D] | alpha [a0^3] | gap [eV] | Cv [cal/mol/K] |
|---|---|---|---|---|---|---|
| GIN | 200.7k | 0.1094 ± 0.0002 | 0.397 ± 0.002 | 0.314 ± 0.001 | 0.125 ± 0.001 | 0.154 ± 0.001 |
| GINEdge | 198.1k | 0.1036 ± 0.0003 | 0.379 ± 0.001 | 0.302 ± 0.004 | 0.117 ± 0.000 | 0.142 ± 0.001 |
| GINDist | 202.0k | 0.0756 ± 0.0011 | 0.285 ± 0.005 | 0.224 ± 0.002 | 0.086 ± 0.001 | 0.074 ± 0.001 |
| GINDist+noise0.05 | 202.0k | 0.1027 ± 0.0005 | 0.375 ± 0.003 | 0.296 ± 0.002 | 0.116 ± 0.000 | 0.141 ± 0.001 |
| EGNNStatic | 202.7k | 0.0825 ± 0.0011 | 0.314 ± 0.004 | 0.236 ± 0.005 | 0.093 ± 0.001 | 0.083 ± 0.002 |
| **EGNN** | 198.8k | 0.0559 ± 0.0021 | 0.184 ± 0.011 | **0.194 ± 0.004** | **0.079 ± 0.000** | **0.065 ± 0.001** |
| **EGNN+noise0.05** | 198.8k | **0.0553 ± 0.0032** | **0.162 ± 0.016** | 0.216 ± 0.005 | 0.085 ± 0.003 | 0.085 ± 0.003 |

`+noise0.05`: trained with Gaussian noise of 0.05 A added to the coordinates of every
training batch. Validation and test use clean geometries.

![Test MAE](results/figures/test_mae.png)

### 1. Each step of the ladder

All differences are far larger than the variation between seeds.

- **Bond types help a little** (GIN → GINEdge: −5% combined).
- **Bond lengths help a lot** (GINEdge → GINDist: −27%), most of all for the heat
  capacity (−48%).
- **With the same information, the architecture matters**: EGNNStatic is *worse* than
  GINDist (+9%). GINDist passes the distances through an encoder of their own, which
  uses them better than EGNN does when it concatenates them with the atom embeddings.
- **Equivariant coordinate updates give the largest improvement** (EGNNStatic → EGNN:
  −32%). Its size follows the order that the physics suggests: dipole moment −41%
  (normalised), heat capacity −22%, polarisability −18%, HOMO-LUMO gap −15%. On a bond
  graph, moving the coordinates is the only way for the model to use bond angles and
  dihedral angles, and the dipole is the property that depends most on directions.

### 2. Robustness to coordinate noise, and what it reveals

![Noise ablation](results/figures/noise_ablation.png)

- **Sanity check**: GIN and GINEdge are exactly flat.
- **Models trained on exact geometries are fragile.** At sigma = 0.05 A, less than the
  amplitude of thermal vibrations, every geometric model becomes *worse than GIN*, which
  does not use geometry (GINDist: ×210 error, EGNN: ×7).
- **Training with noise makes both models robust, and it separates them.**
  - **GINDist+noise0.05 loses its whole advantage on clean data** (0.0756 → 0.1027) and
    falls back to the level of GINEdge (0.1036). What GINDist gained from the distances
    was a precision below 0.05 A, a signature of the exact DFT geometry that is of no
    use when the geometry is approximate.
  - **EGNN+noise0.05 keeps it** (0.0559 → 0.0553, within the variation between seeds),
    and its error at sigma = 0.05 A is about 7 times smaller (0.058 vs 0.396). It stays
    better than GIN up to sigma ≈ 0.2 A. What EGNN learns from the geometry (directions
    and angles) survives perturbations that destroy precise bond lengths.
  - The cost depends on the target. The dipole moment even improves with noise (−12%),
    so the noise acts as a regulariser for the property that depends most on
    directions. The heat capacity, which depends on precise bond stiffness, gets worse
    by the largest amount (+32%).

### 3. Over-squashing (Ollivier-Ricci curvature)

- **Graph with all atoms (what the models see).** With explicit hydrogens, every single
  bond between two atoms with four neighbours each has a curvature of exactly −0.5, so
  61% of the molecules share the same minimum value: the curvature mostly measures
  saturation. The relative improvement over GIN rises slightly where bottlenecks are
  stronger (EGNN 47% → 51%), but the absolute improvement on each molecule shows no
  effect of curvature once size is taken into account (EGNN: −0.0033 ± 0.0006 without
  size, −0.0007 ± 0.0008 with size).
- **Skeleton of heavy atoms** (`curvature --heavy-atoms`; the dependence on size is much
  weaker, r = −0.22). The error of every model grows with the bottleneck score (GIN +11%
  from Q0 to Q3). The absolute improvement of EGNN over GIN grows by a small but
  significant amount (+0.0022 ± 0.0006 for each std of the score, with size taken into
  account), but its relative improvement stays flat between 47% and 51%.
- **Conclusion**: the evidence of over-squashing is weak. QM9 molecules are too small
  (any two atoms are a few bonds apart, and the models have 4 layers) for bottlenecks to
  matter much. The question needs larger molecules.

![Relative improvement by quantile, heavy-atom graph](results/figures/relative_improvement_by_quantile_heavy.png)

All numbers: `results/comparison.json`, `results/noise_ablation.json`,
`results/curvature_analysis.json`, `results/curvature_analysis_heavy.json`, and the
metrics and curves of every run in `results/runs/`.

## References

- Satorras, Hoogeboom & Welling (2021). *E(n) Equivariant Graph Neural Networks.* ICML.
- Xu, Hu, Leskovec & Jegelka (2019). *How Powerful are Graph Neural Networks?* ICLR.
- Hu et al. (2020). *Strategies for Pre-training Graph Neural Networks.* ICLR (GINE).
- Schütt et al. (2017). *SchNet: A continuous-filter convolutional neural network for modeling quantum interactions.* NeurIPS (distance features).
- Ramakrishnan, Dral, Rupp & von Lilienfeld (2014). *Quantum chemistry structures and properties of 134 kilo molecules.* Scientific Data.
- Alon & Yahav (2021). *On the Bottleneck of Graph Neural Networks and its Practical Implications.* ICLR.
- Topping et al. (2022). *Understanding Over-Squashing and Bottlenecks on Graphs via Curvature.* ICLR.
- Ollivier (2009). *Ricci curvature of Markov chains on metric spaces.* Journal of Functional Analysis.

## Authorship

- Manuel Rodríguez Villegas (manuelrodriguez@alu.comillas.edu)
