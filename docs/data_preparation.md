# Data Preparation

The packaged experiment consumes two GenRecEdit request files:

- `data/Edit/Cell_Phones_and_Accessories/edit_requests_COV.json`
- `data/Edit/Cell_Phones_and_Accessories/edit_requests_cold_test_augmented_10.json`

The original exploratory notebooks are preserved under `notebooks/`:

- `notebooks/数据划分_covdata.ipynb`
- `notebooks/数据划分_train.ipynb`

For reproducible use in the open-source repository, the notebook logic has been consolidated into:

- `prepare_edit_data.py`
- `Scripts/prepare_data.sh`

## What The Files Mean

`edit_requests_COV.json` is built from the tokenized training split and is used by GenRecEdit to compute covariance
statistics.

`edit_requests_cold_test_augmented_10.json` is built by:

1. Loading the Amazon Reviews 2023 split for the selected category.
2. Finding cold-test target items.
3. Loading item sentence embeddings from `data/cache/.../processed/sentence-t5-base.sent_emb`.
4. Finding similar training items by cosine similarity.
5. Replacing similar training-item positions with the cold target to create augmented edit examples.
6. Tokenizing the augmented examples with the TIGER tokenizer.
7. Writing GenRecEdit request JSON entries with:
   - `history`: tokenized input sequence
   - `target_sids`: semantic ID target tokens
   - `case_id`: string index

## Run

```bash
bash Scripts/prepare_data.sh
```

Equivalent direct command:

```bash
python prepare_edit_data.py \
  --category Cell_Phones_and_Accessories \
  --number_per_item 10 \
  --topk 10 \
  --cache_dir data/cache/ \
  --output_dir data/Edit/Cell_Phones_and_Accessories
```

## Required Inputs

The script reads and writes the processed TIGER cache under

```text
data/cache/AmazonReviews2023/Cell_Phones_and_Accessories/processed/
```

Similarity-based augmentation uses `sentence-t5-base.sent_emb`. The script computes and caches those embeddings when the file is missing, including when a released SID mapping is already present.

The dataset loader may also use HuggingFace `datasets.load_dataset` for Amazon Reviews 2023 if raw dataset cache is not
already available.

## Relationship To Notebooks

The notebooks are kept as research records. Prefer `prepare_edit_data.py` for repeatable generation because it:

- uses repository-relative paths,
- exposes parameters as CLI flags,
- writes directly into `data/Edit/<category>/`,
- avoids hard-coded local paths from the original project workspace.


## Prepare inputs for retraining or fine-tuning

Use `--save_tokenized_augmented` to save the Arrow dataset used by `rec_main.py`.
The output directory contains a regular edit-request JSON file and a separate
`edit_requests_cold_test_augmented_<count>_train.json` directory.

```bash
bash Scripts/prepare_data.sh Software \
  --number_per_item 5 \
  --save_tokenized_augmented \
  --output_dir outputs/edit-data/Software
```

Use `--retrain=true` to append those examples to the original training split.
Use `--fintune=true` with `--fintune_model_path_base=/path/to/checkpoint.pth` to
fine-tune on the augmented examples. For both modes, use
`--augmented_train_path=outputs/edit-data/Software/edit_requests_cold_test_augmented_5_train.json`
to select the Arrow directory. The default is
`data/Edit/<category>/edit_requests_cold_test_augmented_5_train.json`.
