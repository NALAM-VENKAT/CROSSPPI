<p align="center"><img src="docs/banner.svg" alt="CrossPPI: protein-protein binding affinity prediction" width="100%"></p>

<p align="center">
<b>Predict the binding affinity (pKD) of a protein pair from its two sequences, using ESM-2 features, contact graphs and cross-attention.</b>
</p>

<p align="center">
<a href="https://github.com/NALAM-VENKAT/CROSSPPI/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/NALAM-VENKAT/CROSSPPI/actions/workflows/ci.yml/badge.svg"></a>
<img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.7-ee4c2c?logo=pytorch&logoColor=white">
<img alt="PyG" src="https://img.shields.io/badge/PyTorch%20Geometric-2.6-3c2179">
<img alt="ESM-2" src="https://img.shields.io/badge/ESM--2-35M-0d9488">
<img alt="Flask" src="https://img.shields.io/badge/API-Flask-000000?logo=flask&logoColor=white">
</p>

<p align="center">
<a href="#screenshots">Screenshots</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#results">Results</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#prediction-server-and-website">Server</a> ·
<a href="#testing-and-ci">Tests</a> ·
<a href="#limitations">Limitations</a>
</p>

---

> [!NOTE]
> **Attribution.** This is a modified study copy of the open-source
> [CrossPPI](https://github.com/drugparadigm/CrossPPI) model by the original authors
> ([drugparadigm](https://github.com/drugparadigm)). The architecture and most of the code are theirs.
> The changes are listed [below](#what-is-different-from-the-original) and were made for study and
> experimentation, not as a new method.

> [!IMPORTANT]
> This is a research and learning project. Its reported scores are **optimistic** (see
> [Limitations](#limitations)), and its predictions must not be used to make experimental or
> clinical decisions.

## Contents

- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [What is different from the original](#what-is-different-from-the-original)
- [Results](#results)
- [Dataset](#dataset)
- [Quick start](#quick-start)
- [Prediction server and website](#prediction-server-and-website)
- [API reference](#api-reference)
- [Repository structure](#repository-structure)
- [Testing and CI](#testing-and-ci)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Credits and licence](#credits-and-licence)

## Screenshots

The demo website in [`website/`](website). Its numbers and chart are generated from
[`metrics(updated).txt`](metrics(updated).txt). The Predict panel below is talking to the real
`predict_server.py` and listing the real dataset; no prediction has been run in the picture.

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/screenshots/website-hero.png" alt="Website hero with headline metrics"><br><sub>Landing page and headline metrics</sub></td>
    <td width="50%" align="center"><img src="docs/screenshots/website-results.png" alt="Training curves and results table"><br><sub>Training curves and results</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/screenshots/website-predict.png" alt="Predict section with the dataset browser" width="50%"><br><sub>Predict section: browse the 6,436 dataset complexes, or paste your own sequences</sub></td>
  </tr>
</table>

## How it works

<p align="center"><img src="Picture1.jpg" alt="CrossPPI architecture" width="100%"></p>

Each protein (a **ligand** and a **receptor**) is described in two ways, then the two proteins
exchange information through cross-attention before a small network outputs pKD.

```mermaid
flowchart LR
    S[Protein sequence] --> E[ESM-2 35M]
    E -->|per-residue embeddings, 480-d| SEQ[Sequence branch<br/>multi-kernel 1D CNN]
    E -->|contact map above threshold| G[Graph branch<br/>4-layer GAT]
    SEQ --> X[Cross-fusion<br/>4 layers, 4 heads]
    G --> X
    X --> P[Per-protein MLP]
    P --> H[Joint MLP]
    H --> Y[pKD]
```

| Stage | What happens | Code |
|---|---|---|
| Features | ESM-2 gives per-residue embeddings and a contact map. Sequences are cut to 400 residues | [`embedding.py`](embedding.py), [`contact_map.py`](contact_map.py) |
| Sequence branch | ESM-2 embeddings (480 to 128 dimensions) are combined with amino-acid embeddings and passed through 1D convolutions with kernels 7, 11 and 15 | [`model/gnn_model_protein.py`](model/gnn_model_protein.py) |
| Graph branch | Residues are nodes and predicted contacts are edges. Four graph-attention layers with residual connections, then mean pooling | [`model/gnn_model_protein.py`](model/gnn_model_protein.py) |
| Cross-fusion | Sequence and graph tokens of each protein are concatenated. The receptor attends to the ligand and the ligand to the receptor, over four layers | [`model/cross_attention.py`](model/cross_attention.py) |
| Prediction | Pooled features go through one MLP per protein, are concatenated, then a 256, 1024, 512, 1 MLP gives pKD | [`main_cv.py`](main_cv.py) |

pKD is `-log10(KD)` with KD in molar units, so a larger number means tighter binding. The server
maps it to a plain label: below 5 weak or none, 5 to 7 moderate, 7 to 9 strong, 9 and above very strong.

## What is different from the original

| Area | Original | This version |
|---|---|---|
| ESM-2 backbone | 1280-d embeddings | `esm2_t12_35M_UR50D`, 480-d embeddings |
| Graph encoder | ReLU, 3 GAT layers | GELU, 4th GAT layer, residual connections, hidden size 384, 128 conv channels |
| Cross-fusion block | ReLU | GELU, wider feed-forward layer, attention scores clamped to [-20, 20] |
| Training | see upstream | AdamW (lr 2e-4, weight decay 1e-4), mixed precision, batch size 2, 30 epochs, gradient clipping at 1.0 |
| Validation | see upstream | 2-fold cross-validation |
| Extras in this repo | none | Flask prediction server, demo website, tests, CI, figure script |

The differences above come from the previous version of this README. This version has
**not** been re-measured against the original model on identical settings.

## Results

Held-out fold results from [`metrics(updated).txt`](metrics(updated).txt), best epoch per fold:

| Fold | Epoch | Pearson | Spearman | RMSE (pKD) | MAE (pKD) |
|---|---|---|---|---|---|
| 1 | 26 | 0.698 | 0.704 | 1.567 | 1.179 |
| 2 | 29 | **0.729** | 0.717 | **1.484** | **1.115** |

<p align="center"><img src="docs/training-curves.svg" alt="Held-out Pearson and RMSE by epoch for both folds" width="100%"></p>

> [!WARNING]
> Read these numbers together with [Limitations](#limitations). The best epoch is picked using the
> same held-out fold that is then reported, and in this split about half of the held-out rows have an
> identical ligand and receptor sequence pair in the training fold. They show that the code trains,
> not how well the model generalises to new protein pairs.

Regenerate the figure and the website chart after a new run:

```bash
python scripts/make_figures.py
```

## Dataset

[`data/PPB-Affinity-Modified(pkd).xlsx`](data) holds 6,436 protein complexes. The column called `KD(M)`
already stores **pKD**.

| | |
|---|---|
| Complexes (rows) | 6,436, from 1,600 different PDB entries |
| Sources | SKEMPI v2.0 (4,122), PDBbind v2020 (2,057), SAbDab (159), Affinity Benchmark v5.5 (98) |
| pKD | mean 7.78, range 1.39 to 15.70, most between 6.2 and 9.2 |
| Chain length | median 168 (ligand) and 148 (receptor); about 6 to 7% are longer than the 400-residue cut-off |
| Known irregularities | 10 rows use the residue code `Z` (encoded as `X`) and 1 row has the text "Not Found" instead of a sequence; both are tolerated by the pipeline |

Many rows are point mutants of the same complex, which matters for [evaluation](#limitations).

## Quick start

You need Python 3.10, and a GPU is strongly recommended for preprocessing and training. Prediction
works on CPU.

```bash
git clone https://github.com/NALAM-VENKAT/CROSSPPI.git
cd CROSSPPI
```

### 1. Environment

Either the conda export (Linux, CUDA 12):

```bash
conda env create -f ppi.yml
conda activate CrossPPI
```

or plain pip. Install PyTorch for your platform first (CPU build shown), then the rest:

```bash
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Generate ESM-2 inputs

Both scripts handle ligands and receptors by default; use `--chain ligands` or `--chain receptor` for one.
ESM-2 weights are downloaded on first use.

```bash
python contact_map.py   # writes data/contact_maps_ligands/ and data/contact_maps_receptor/
python embedding.py     # writes data/embeddings_ligands/ and data/embeddings_receptor/
```

### 3. Train

```bash
python main_cv.py
```

Checkpoints go to `save/` as `model_cv_(updated)<seed>_<fold>_<seed>.pth`, and a line is appended to
`metrics(updated).txt` each time the held-out Pearson improves. The first run also builds a processed
dataset cache in `dataset/` (large, and ignored by git).

### 4. Predict

Two trained checkpoints, one per fold, are included in [`save/`](save) (about 21 MB each).

```bash
python predict_server.py
```

## Prediction server and website

`predict_server.py` loads both checkpoints and averages their predictions. For each request it runs
ESM-2 on the two sequences, builds the contact graphs, and returns the ensemble mean with the spread
between the two models.

1. Start the server: `python predict_server.py` (listens on port 5000; ESM-2 weights are downloaded the first time).
2. Open [`website/index.html`](website/index.html) in a browser. The status bar in the **Predict** section turns green when the server is found.
3. Choose a complex from the dataset to compare prediction with experiment, or paste two sequences.

> [!NOTE]
> The checkpoints were each trained on half of the spreadsheet, and each one's training half is the
> other one's test half. A complex picked from the dataset has therefore been seen in training by at
> least one of the two models, so the "Predict &amp; Compare" result is **not** a held-out test.

The server enables CORS for all origins and binds to all network interfaces. Use it on your own machine only.

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | `{"status": "ok", "models_loaded": 2, "device": "cpu"}` |
| GET | `/dataset` | Every complex: id, both sequences (cut to 400), experimental pKD and its label |
| POST | `/predict` | Body `{"ligand_seq": "...", "receptor_seq": "..."}` |

`/predict` accepts the letters `ACDEFGHIKLMNPQRSTVWYX` (case and surrounding spaces are ignored),
uses only the first 400 residues of each sequence, and returns:

```json
{
  "pkd": 7.4012,
  "pkd_std": 0.1832,
  "kd_molar": "3.97e-08",
  "interpretation": "Strong Binder",
  "color": "#1d4ed8",
  "description": "High-affinity interaction (Kd ≈ 39.72 nM) — likely biologically significant",
  "ligand_len": 191,
  "receptor_len": 238,
  "num_models": 2
}
```

The values above only show the response shape. Bad input gives HTTP 400 with an `error` message,
and a failure inside the model gives HTTP 500.

## Repository structure

```text
CROSSPPI/
├── model/                  GAT + CNN feature extraction, cross-fusion attention
├── data/                   Dataset class, inference processor, the PPB-Affinity spreadsheet
├── save/                   Trained checkpoints, one per fold
├── website/                Demo page (HTML, CSS, JS) and generated metrics-data.js
├── scripts/make_figures.py Builds docs/training-curves.svg and the website chart data
├── tests/                  pytest suite (runs on CPU, no ESM-2 download)
├── docs/                   Banner, figure, screenshots
├── main_cv.py              Training with cross-validation
├── contact_map.py          ESM-2 contact maps
├── embedding.py            ESM-2 embeddings
├── predict_server.py       Flask API
├── metrics(updated).txt    Log of the training run reported above
├── ppi.yml                 Conda environment
└── requirements.txt        pip alternative
```

Older files kept from the original repository, not used by the current pipeline:

- `t.py` is a five-model inference script. It expects `model_cv_(t300(5_fold))…` checkpoints that are not in this repository and the original ReLU model, so it will not run as it is.
- `data/process_ligands.py` and `data/process_receptors.py` are earlier dataset classes. Nothing imports them, and they read columns (`Entry_ID`, `Target_Protein_ID`) that the bundled spreadsheet does not have.

## Testing and CI

```bash
pip install -r requirements-dev.txt
python -m pytest
```

41 tests run in a few seconds on CPU. They use the real checkpoints and the real spreadsheet; only
ESM-2 is replaced by synthetic protein graphs.

| Suite | Checks |
|---|---|
| `test_model.py` | Output shapes, padding masks, graphs with no edges, four cross-fusion layers |
| `test_server.py` | Both checkpoints load, `/health`, `/dataset`, input validation, end-to-end `/predict`, pKD labels |
| `test_preprocessing.py` | `contact_map.py` and `embedding.py` run as scripts, then `Protein_dataset` builds from their output |
| `test_dataset.py` | Spreadsheet columns, size, alphabet and the known irregularities |
| `test_figures.py` | Metrics log parsing, and that the README figure and website numbers match the log |

GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) runs the same suite on Python 3.10, checks the
website script, and fails if the generated figures are stale. These are software tests; they do not
measure how accurate the model is.

## Troubleshooting

| Problem | Fix |
|---|---|
| `module 'esm' has no attribute 'pretrained'` | `ppi.yml` lists both `fair-esm` and `esm`, which both install a package named `esm`. Run `pip uninstall -y esm fair-esm` then `pip install fair-esm==2.0.0` |
| `torch.jit` or other import errors from PyTorch Geometric | Use the tested pair: `torch==2.7.0` and `torch-geometric==2.6.1` |
| Website shows "Server offline" | Start `python predict_server.py` and keep it running; the page checks every 10 seconds |
| First prediction is slow | ESM-2 is downloaded and loaded on first use |
| `FileNotFoundError` for `data/PPB-Affinity-Modified(pkd).xlsx` | Run scripts from the repository root |

## Limitations

**Evaluation**

- **Near-duplicates across the split.** The 2-fold split is by row. Replaying the split in `main_cv.py` on the spreadsheet, 78 to 80% of held-out rows share a PDB entry with a training row, and about 50% have an identical ligand and receptor sequence pair in training (mostly point mutants and repeated measurements). A split grouped by PDB entry or by sequence similarity would be the honest test.
- **The best epoch is chosen on the held-out fold.** Checkpoints and the reported numbers both come from the best-Pearson epoch of the same fold, which biases the scores upwards. There is no separate validation or test set.
- **Short run.** Two folds, one seed, 30 epochs. No error bars, and no comparison with the original model on identical settings.
- **Suspicious labels.** A few pKD values look implausible, for example a maximum of 15.70 (KD about 2×10⁻¹⁶ M).

**Model and code behaviour**

- **Sequence pooling depends on the batch.** The pooled sequence embedding averages over the padded length of the batch, so a protein is scaled by its length divided by the longest protein in the batch. Training uses batches of two and the server uses batches of one. A test documents this; fixing it would change every prediction and need retraining.
- **Contact-map threshold differs.** Training maps use threshold 0.4, symmetrised, with no self-contacts (`contact_map.py`). `predict_server.py` and `data/protein_processor.py` binarise at 0.5 without symmetrising.
- **Training loader is not shuffled** (`shuffle=False` in `main_cv.py`).
- **Long chains are truncated** to 400 residues, so large complexes are only partly seen.
- **Sequences only.** The spreadsheet gives one ligand and one receptor sequence per complex. No 3D structure, mutation label or experimental condition is an input; structure enters only through ESM-2's predicted contacts.

**Project**

- The two checkpoints are fold models, not a final model trained on all data. Dataset complexes in the demo are not held out for them (see the note above).
- The environment file was exported from one Linux machine; other platforms should use `requirements.txt`.
- Training times and GPU memory use were not recorded.
- Preprocessing and training were not re-run for this documentation pass; ESM-2 weights could not be downloaded in the environment where the tests were written, so the ESM steps were tested with a stub.

## Roadmap

- Split by PDB entry or sequence similarity, with a separate test set and several seeds.
- Pick the checkpoint on a validation split, not on the reported fold.
- Use one contact-map threshold for training and serving, and fix the padded-length pooling.
- Compare against the original model on the same split.
- Train a final model on all data and add held-out examples to the demo.

## Credits and licence

- **CrossPPI** model and original code: [drugparadigm/CrossPPI](https://github.com/drugparadigm/CrossPPI). Please cite the original work if you use this model.
- **ESM-2**: [facebookresearch/esm](https://github.com/facebookresearch/esm).
- **PPB-Affinity** data, drawn from SKEMPI v2.0, PDBbind, SAbDab and the Affinity Benchmark.
- **PyTorch Geometric** for the graph layers.

This repository has no `LICENSE` file yet. The website footer says "MIT", copied from the original
project's page; check the upstream repository's licence before reusing or redistributing the code, the
checkpoints or the data, and add a matching `LICENSE` file here.
