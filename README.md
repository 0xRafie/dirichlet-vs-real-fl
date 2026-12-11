# Dirichlet Benchmarks Are Unreliable for Choosing Post-Hoc Adaptation Strategies at Unseen Institutions in Federated Medical Imaging

**Danish Rafie Ekaputra, Fadhel Iqbal Hidayatullah, Regina Avril Putri P., Keira Myeisharinna Putri P.**<br>
*Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia*

Code, results and paper source for our group paper in the Cloud Computing course (topic: federated learning on
non-IID data).

![Design of one leave-one-institution-out fold](assets/design.svg)

*Fig. 1 of the paper: design of one leave-one-institution-out fold. The benchmark path cuts the source institutions
into Dirichlet clients and scores every strategy there; the real path scores the same strategies at the unseen target
institution. Regret is what the benchmark's choice costs at the target.*

## Overview

A hospital that joins a federation after training must choose, with few local labels, how to adapt the global model:
keep it (**Global**), **Fine-tune** it, mix it with a **kNN** over its own labels, or train a local classifier
(**Local NCM**, **Local Head**). We test whether a Dirichlet benchmark built from the source institutions picks the
strategy that is best at a real unseen institution.

On Fed-ISIC2019 (four institutions, frozen DINOv2 features, FedAvg linear head), the Dirichlet benchmark always picks
Global. At New York, Global stays at 42.1% balanced accuracy while a local head trained on 512 labels reaches 62.6%.
Changing α does not fix this, and from 64 labels on, the fixed rule "always fine-tune" has lower regret.

## Repository structure

```
configs/       fedisic.yaml (paper run), smoke.yaml (quick check)
src/
  extract_features.py   frozen DINOv2 ViT-S/14 features -> cache/features.npz
  engine.py             Dirichlet partition, FedAvg head, five strategies, metrics
  run_experiment.py     one target institution (fold): real path + Dirichlet benchmark -> CSVs
  analyze.py            scores, regret, selection error, top-1, Kendall tau, crossover -> summary.md
  make_tables.py        paper Tables III-V and Fig. 3
scripts/reproduce.sh    the whole pipeline, four folds in parallel
scripts/kaggle/         make_kernel.py: the same pipeline as one Kaggle script kernel (how the paper run was made)
notebooks/              the same experiment as one readable notebook (runs on Kaggle as is)
results/fedisic/        CSVs of the paper run, summary.md, decisions.csv, paper/ (tables.tex, Fig. 3)
assets/                 README figure (design.tex is its TikZ source)
paper/                  IEEE LaTeX source and PDF
```

## Setup

```bash
git clone https://github.com/0xRafie/dirichlet-vs-real-fl.git
cd dirichlet-vs-real-fl
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Fed-ISIC2019 from [FLamby](https://github.com/owkin/FLamby) (NeurIPS 2022 Datasets and Benchmarks): 23,247
dermoscopy images, 8 classes, 6 clients that come from 4 institutions (Vienna contributes 3 clients). We load the
Hugging Face copy [`flwrlabs/fed-isic2019`](https://huggingface.co/datasets/flwrlabs/fed-isic2019), which keeps
FLamby's clients and official train/test split. License: CC BY-NC 4.0 (ISIC 2019 challenge and HAM10000).

Replication datasets (paper Sec. IV-D, run by Fadhel on Kaggle): Camelyon17-WILDS, loaded from the WILDS release (https://huggingface.co/datasets/pangwei/wilds-camelyon17), public domain under CC0 1.0 (https://wilds.stanford.edu/datasets/#camelyon17). GDRBench (Che et al., MICCAI 2023) collects eight public fundus datasets, of which the paper uses seven (APTOS, DDR, DeepDR, FGADR, IDRiD, Messidor, RLDR); each keeps its own terms of use and is obtained through the guide at https://github.com/chehx/DGDR/blob/main/GDRBench/README.md.

Features are extracted once and reused by every run:

```bash
python src/extract_features.py      # downloads the dataset, writes cache/features.npz (33 MB); a GPU helps
```

## Reproduce every table and figure

The CSVs of the paper run are in `results/fedisic/`, so the tables and the figure can be rebuilt without training:

| Paper output | Command | Output |
|---|---|---|
| Decisions, regret, crossover (Sec. IV-B, IV-C) | `python src/analyze.py results/fedisic` | `results/fedisic/summary.md`, `decisions.csv` |
| Table III (main results), Table IV (crossover), Table V (sensitivity to α and δ), Fig. 3 (scatter) | `python src/make_tables.py results/fedisic results/fedisic/paper` | `results/fedisic/paper/tables.tex`, `scatter_sb_r.pdf` |
| FedAvg head check: not underfit, close to a centralized probe (Sec. IV-A) | `python scripts/diagnose_fedavg.py` | `results/fedisic/diagnosis/fedavg_diagnosis.md` |
| Fig. 1 (design) | `cd assets && pdflatex design.tex` | `assets/design.pdf` |

To re-run the experiment itself, one target institution per process:

```bash
python src/run_experiment.py --config configs/fedisic.yaml --fold New_York   # also Barcelona, Vienna, Queensland
# or everything at once (features, 4 folds in parallel, analysis, tables):
bash scripts/reproduce.sh
```

On Kaggle (the paper run: CPU session, features attached from the output of a kernel that ran
`src/extract_features.py` on a T4 GPU):

```bash
python scripts/kaggle/make_kernel.py <kaggle_username> --features-kernel <user>/<kernel-with-features.npz>
kaggle kernels push -p scripts/kaggle/kernel
```

Finished `(seed, benchmark)` files are skipped, so an interrupted run resumes. To start from scratch, set `results:`
in the config to an empty folder. A quick check that the pipeline works takes a few minutes on a laptop CPU:

```bash
python src/run_experiment.py --config configs/smoke.yaml --fold New_York
```

## Settings

| | |
|---|---|
| Folds | leave-one-institution-out over Barcelona, Vienna, Queensland, New York |
| Benchmark | K = 10 Dirichlet clients from the source institutions, α ∈ {0.1, 0.5, 1.0, 100}, every client held out once |
| Strategies | Global, Fine-tune, Global + kNN, Local NCM, Local Head |
| Label budgets | n ∈ {0, 8, 16, 32, 64, 128, 256, 512}, 10 label draws each |
| Seeds | 42, 123, 456 (training runs); every other random seed is derived from them (`seed_of` in `src/run_experiment.py`) |
| FedAvg head | 100 rounds, 2 local epochs, FLamby class weights, learning rate chosen per fold from {0.05, 0.5, 2.0} on source data only |
| Hardware | features: Kaggle T4 GPU; experiment: Kaggle CPU session, four folds as four processes (about 2.5 h) |

Results can differ slightly between machines: an x86 Kaggle run and an Apple M2 run round matrix products differently,
so single label draws differ by up to about 0.35 balanced-accuracy points. On the same machine the scripts and the
notebook give identical CSVs.

## Results

Regret ρ: balanced-accuracy points lost by following the strategy's choice instead of the best strategy at the target,
averaged over the four folds, mean ± std over the three training runs (from `results/fedisic/summary.md`).

| n | ρ, Dirichlet α = 1.0 | ρ, always Fine-tune | top-1 match, Dirichlet |
|---|---|---|---|
| 8 | **1.54 ± 0.63** | 3.67 ± 0.38 | 0.75 |
| 16 | **1.90 ± 0.14** | 5.96 ± 0.63 | 0.75 |
| 32 | **2.39 ± 0.35** | 4.12 ± 0.76 | 0.75 |
| 64 | 2.88 ± 0.23 | **1.93 ± 0.64** | 0.50 |
| 128 | 3.81 ± 0.15 | **1.57 ± 0.48** | 0.42 |
| 256 | 5.65 ± 1.10 | **3.14 ± 0.63** | 0.08 |
| 512 | 7.95 ± 1.13 | **4.81 ± 0.42** | 0.00 |

<img src="results/fedisic/paper/scatter_sb_r.png" width="420" alt="Benchmark score against real score">

*Fig. 3: real score against benchmark score (Dirichlet α = 1.0). Points above the diagonal are strategies the
benchmark underrates (the local ones); points below are strategies it overrates (Global).*

## Replications

Sec. IV-D of the paper repeats the study on GDRBench (fundus grading) and Camelyon17-WILDS (histopathology). Their
configs, notebooks and results will be added to `configs/`, `notebooks/` and `results/`.

## Team

| Member | GitHub |
|---|---|
| Danish Rafie Ekaputra | [@0xRafie](https://github.com/0xRafie) |
| Fadhel Iqbal Hidayatullah | [@FadhelIqbalH](https://github.com/FadhelIqbalH) |
| Regina Avril Putri P. | [@reginaavril](https://github.com/reginaavril) |
| Keira Myeisharinna Putri P. | [@keirasharinna](https://github.com/keirasharinna) |

## Citation

```bibtex
@misc{ekaputra2026dirichlet,
  title  = {Dirichlet Benchmarks Are Unreliable for Choosing Post-Hoc Adaptation Strategies at Unseen
            Institutions in Federated Medical Imaging},
  author = {Ekaputra, Danish Rafie and Hidayatullah, Fadhel Iqbal and P., Regina Avril Putri and
            P., Keira Myeisharinna Putri},
  year   = {2026},
  note   = {Group paper, Cloud Computing course, Department of Statistics, Institut Teknologi Sepuluh Nopember}
}
```

## Acknowledgements

The Fed-ISIC2019 split and class weighting follow [FLamby](https://github.com/owkin/FLamby); treating strategy choice
as model selection and reporting mean ± std over runs follow [DomainBed](https://github.com/facebookresearch/DomainBed);
features come from [DINOv2](https://github.com/facebookresearch/dinov2). The notebook layout follows the
[BirdCLEF 2026 Perch v2 starter](https://www.kaggle.com/code/jaejohn/perch-v2-starter-train-infer).

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses and are not redistributed here: Fed-ISIC2019 CC BY-NC 4.0 (https://challenge.isic-archive.com/data/), Camelyon17-WILDS CC0 1.0 (https://wilds.stanford.edu/datasets/#camelyon17), GDRBench per-dataset terms (https://github.com/chehx/DGDR/blob/main/GDRBench/README.md). Extracted features are not included.
