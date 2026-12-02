<div align="center">


# 🧬 GenRecEdit: Model Editing for Cold-Start Generative Recommendation

**A reproducible TIGER-based workflow for bringing model editing into generative recommendation.**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-blue">
  <img alt="Task" src="https://img.shields.io/badge/Task-Cold--Start%20Recommendation-purple">
  <img alt="Framework" src="https://img.shields.io/badge/Backbone-TIGER-orange">
  <img alt="Status" src="https://img.shields.io/badge/Workflow-Reproducible-success">
</p>

</div>

---

## ✨ Overview

**GenRecEdit** brings model editing to generative recommendation for cold-start scenarios. This repository provides an end-to-end, reproducible workflow built around TIGER, covering:

1. training a base generative recommender,
2. preparing cold-start edit requests,
3. solving and applying GenRecEdit weight updates,
4. evaluating the edited model.

> The workflow is organized as a clean three-stage pipeline: **train → prepare edit data → edit & evaluate**.

---

## Reproduce Table 1

Use the original TIGER checkpoints and item-to-SID mappings for all three datasets.
The `replay` command loads the released edit weights. The `rebuild` command solves
the edits again from the original checkpoint and the released edit requests.

```bash
python -m pip install -r reproduction/requirements.txt
python Scripts/reproduce_table1.py replay Video_Games
python Scripts/reproduce_table1.py rebuild Video_Games
```

The [Table 1 reproduction guide](docs/table1_reproduction.md) lists the configurations
for Video Games, Software, and Phone, including the ordered decoder layers and the
expected Cold and Overall metrics.

---

## 🗂️ Repository Layout

```text
.
├── Scripts/
│   ├── rec_train.sh        # Train the base TIGER recommender
│   ├── prepare_data.sh     # Build GenRecEdit request JSON files
│   └── edit.sh             # Solve edits and evaluate the edited model
├── rec_main.py             # GenRec/TIGER training and evaluation entrypoint
├── edit_main.py            # GenRecEdit entrypoint
├── prepare_edit_data.py    # Reproducible data-preparation script
├── genrecedit/             # Editing algorithm
├── genrec/                 # Generative recommendation framework
├── util/                   # Hooking, statistics, and helper utilities
├── data/                   # Local datasets, caches, and checkpoints
├── results/                # Learned edit deltas
└── outputs/                # Logs and TensorBoard files
```

---

## ⚙️ Environment Setup

Create a clean Python environment and install the project requirements:

```bash
cd GenRecEdit
conda create -n genrecedit python=3.10 -y
conda activate genrecedit
python -m pip install -U pip
pip install -r requirements.txt
```

> **Note**: Use `requirements.txt` (`datasets==2.21.0`) for the three-stage custom workflow (`rec_train.sh`, `prepare_data.sh`, `edit.sh`), as `AmazonReviews2023` relies on HuggingFace dataset scripts. Use `reproduction/requirements.txt` only in a separate environment for `Scripts/reproduce_table1.py`.

By default, the scripts use GPU `0`. You can override the device when needed:

```bash
CUDA_VISIBLE_DEVICES=1 bash Scripts/rec_train.sh Video_Games
```

---

## 🚀 Train and edit a custom model

Use the following stages to train a new model and choose your own editing configuration.

### 🐯 Step 1: Train the Base Recommender

Train TIGER for the target category:

```bash
bash Scripts/rec_train.sh Video_Games
```

`rec_train.sh` writes checkpoints under:

```text
data/ckpt/TIGER_<category>/
```

To edit the resulting model, pass its checkpoint path as `PRETRAINED_MODEL_PATH`.

---

### 🧊 Step 2: Prepare Cold-Start Edit Requests

Generate covariance requests and augmented histories in a separate output directory
for the custom run.

```bash
bash Scripts/prepare_data.sh Video_Games \
  --number_per_item 5 \
  --output_dir outputs/edit-data/Video_Games
```

The script uses the TIGER cache under `data/cache/AmazonReviews2023/<category>/processed/`
and computes the sentence embeddings needed for augmentation if they are missing.
See the [data preparation guide](docs/data_preparation.md) for the direct Python
command and the tokenized inputs for retraining or fine-tuning.

---

### 🛠️ Step 3: Edit and Evaluate

`Scripts/edit.sh` uses the dataset's layer order, λ, and history count from the
[Table 1 configuration](reproduction/table1.json). It defaults to
`Cell_Phones_and_Accessories`. Pass a category and paths to use a custom checkpoint
and edit requests.

```bash
PRETRAINED_MODEL_PATH=/path/to/your_checkpoint.pth \
COVARIANCE_DATA_FILE=outputs/edit-data/Video_Games/edit_requests_COV.json \
EDIT_REQUESTS_FILE=outputs/edit-data/Video_Games/edit_requests_cold_test_augmented_5.json \
OUTPUT_DIR=outputs/custom-edit \
bash Scripts/edit.sh Video_Games
```

Use `POS2LAYER` (comma-separated, in SID position order), `COV_LAMBDA`, or
`NUMBER_KNOWLEDGE` to override an edit parameter. For the published checkpoint and
requests, Git LFS can hydrate the large files with `git lfs pull`. The
[Table 1 reproduction guide](docs/table1_reproduction.md) provides the commands
that also download and verify those inputs.

The script saves `results/<category>/deltaW_<request>_layers-<ordered-layers>_<lambda>_<count>.pt`
and reports Recall, NDCG, and IID Ratio when evaluating the edit.

---

## 🧩 Category Configuration

Keep the category consistent across all stages.

Supported categories:

```text
Video_Games
Cell_Phones_and_Accessories
Software
```

---

## 📦 Outputs

Typical generated artifacts:

```text
data/ckpt/TIGER_<category>/genrec_default_ori.pth
data/Edit/<category>/edit_requests_COV.json
data/Edit/<category>/edit_requests_cold_test_augmented_10.json
results/<category>/deltaW_*.pt
outputs/logs/
outputs/tensorboard/
```

Large files such as checkpoints, processed caches, and edit-request JSON files should be handled with **Git LFS** or stored outside Git when publishing a lightweight code release.

---

## 🧯 Troubleshooting

| Issue                                       | Suggested Fix                                                |
| ------------------------------------------- | ------------------------------------------------------------ |
| Missing base checkpoint | Use `git lfs pull` for the released files or set `PRETRAINED_MODEL_PATH` to your own checkpoint. |
| Argument mismatch between scripts | Use the same category in both commands and set `NUMBER_KNOWLEDGE` to match `--number_per_item` for custom edit requests. |
| CUDA out of memory                          | Reduce batch sizes in `genrec/default.yaml` or use a GPU with more memory. |

---

## 📚 Citation

If this repository helps your research, please cite:

```bibtex
@article{shen2026bringing,
  title={Bringing Model Editing to Generative Recommendation in Cold-Start Scenarios},
  author={Shen, Chenglei and Shi, Teng and Yu, Weijie and Zhang, Xiao and Xu, Jun},
  journal={arXiv preprint arXiv:2603.14259},
  year={2026}
}
```

---

<div align="center">


**GenRecEdit · Model Editing for Generative Recommendation**

</div>
