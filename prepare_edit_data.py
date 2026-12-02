from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent


DEFAULT_MAX_ROWS = {
    "Video_Games": 0.5,
    "Office_Products": 0.1,
    "Cell_Phones_and_Accessories": 0.1,
    "Musical_Instruments": 0.5,
    "Industrial_and_Scientific": 0.5,
    "Software": 0.5,
    "Baby_Products": 0.2,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare GenRecEdit request JSON files.")
    parser.add_argument("--category", type=str, default="Cell_Phones_and_Accessories")
    parser.add_argument("--model_name", type=str, default="TIGER")
    parser.add_argument("--dataset_name", type=str, default="AmazonReviews2023")
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "data/cache"))
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--pretrained_model_path", type=str, default=None)
    parser.add_argument("--max_rows", type=float, default=None)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--number_per_item", type=int, default=10)
    parser.add_argument("--augmented_split", type=str, default="cold_test", choices=["cold_test", "warm_test", "test"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--write_cov", action="store_true", default=True)
    parser.add_argument("--no_write_cov", dest="write_cov", action="store_false")
    parser.add_argument("--write_augmented", action="store_true", default=True)
    parser.add_argument("--no_write_augmented", dest="write_augmented", action="store_false")
    parser.add_argument("--save_tokenized_augmented", action="store_true")
    return parser.parse_args()


def build_config(args):
    from accelerate import Accelerator

    from genrec.utils import get_config, init_device, init_seed

    max_rows = args.max_rows
    if max_rows is None:
        max_rows = DEFAULT_MAX_ROWS.get(args.category)
    if max_rows is None:
        raise ValueError(f"No default max_rows for category {args.category!r}; pass --max_rows explicitly.")

    pretrained_model_path = args.pretrained_model_path
    if pretrained_model_path is None:
        pretrained_model_path = str(REPO_ROOT / f"data/ckpt/TIGER_{args.category}/genrec_default_ori.pth")

    config = get_config(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        config_file=None,
        config_dict={
            "category": args.category,
            "max_rows": max_rows,
            "cache_dir": args.cache_dir,
            "pretrained_model_path": pretrained_model_path,
            "log_dir": str(REPO_ROOT / "outputs/logs"),
            "tensorboard_log_dir": str(REPO_ROOT / "outputs/tensorboard"),
        },
    )
    config["device"], config["use_ddp"] = init_device()
    config["accelerator"] = Accelerator(
        log_with="tensorboard",
        project_dir=os.path.join(config["tensorboard_log_dir"], config["dataset"], config["model"]),
    )
    init_seed(config["rand_seed"], config["reproducibility"])
    return config


def build_edit_requests_json(tokenized_datasets, split: str) -> List[Dict]:
    import torch

    dataset = tokenized_datasets[split]
    edit_requests = []

    for i in range(len(dataset)):
        example = dataset[i]
        input_ids = example["input_ids"]
        labels = example["labels"]

        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if isinstance(labels, torch.Tensor):
            labels = labels.tolist()

        edit_requests.append(
            {
                "history": input_ids,
                "target_sids": [str(x) for x in labels],
                "case_id": str(len(edit_requests)),
            }
        )

    return edit_requests


def load_sentence_embeddings(config: Dict, dataset, tokenizer) -> np.ndarray:
    import numpy as np

    model_name = Path(config.get("sent_emb_model", "sentence-t5-base")).name
    filename = f"{model_name}.sent_emb"
    sent_emb_path = Path(config["cache_dir"]) / config["dataset"] / config["category"] / "processed" / filename
    if not sent_emb_path.is_file():
        encode = getattr(tokenizer, "_encode_sent_emb", None)
        if encode is None:
            raise FileNotFoundError(f"Sentence embeddings are missing: {sent_emb_path}")
        return encode(dataset, str(sent_emb_path))
    return np.fromfile(sent_emb_path, dtype=np.float32).reshape(-1, config["sent_emb_dim"])


def build_augmented_split(
    sent_embs: np.ndarray,
    split_datasets: Dict[str, Dataset],
    item2id: Dict[str, int],
    topk: int,
    max_aug_per_target: Optional[int],
    key_name: str,
    seed: Optional[int],
) -> Tuple[List[Dict[str, List[str]]], Dataset]:
    import numpy as np
    from datasets import Dataset

    rng = np.random.default_rng(seed)
    train_ds = split_datasets["train"]
    target_ds = split_datasets[key_name]

    train_items = set()
    for seq in train_ds["item_seq"]:
        train_items.update(seq)
    train_items.discard("[PAD]")

    train_emb_indices = []
    train_items_list = []
    for item in train_items:
        item_id = item2id.get(item)
        if item_id is None or item_id <= 0:
            continue
        emb_idx = item_id - 1
        if 0 <= emb_idx < sent_embs.shape[0]:
            train_emb_indices.append(emb_idx)
            train_items_list.append(item)

    train_emb_indices = np.array(train_emb_indices, dtype=np.int64)
    train_embs = sent_embs[train_emb_indices]
    train_embs_norm = train_embs / np.maximum(np.linalg.norm(train_embs, axis=1, keepdims=True), 1e-12)
    train_items_array = np.array(train_items_list, dtype=object)

    target_items = []
    seen = set()
    for seq in target_ds["item_seq"]:
        if not seq:
            continue
        target = seq[-1]
        if target not in seen:
            seen.add(target)
            target_items.append(target)

    def item_to_embidx(item: str) -> Optional[int]:
        item_id = item2id.get(item)
        if item_id is None or item_id <= 0:
            return None
        emb_idx = item_id - 1
        if 0 <= emb_idx < sent_embs.shape[0]:
            return emb_idx
        return None

    target2sims: Dict[str, List[str]] = {}
    mapping_list: List[Dict[str, List[str]]] = []
    for target in target_items:
        target_idx = item_to_embidx(target)
        if target_idx is None:
            target2sims[target] = []
            mapping_list.append({target: []})
            continue

        target_vec = sent_embs[target_idx]
        target_norm = np.linalg.norm(target_vec)
        if target_norm < 1e-12:
            target2sims[target] = []
            mapping_list.append({target: []})
            continue

        sims = train_embs_norm @ (target_vec / target_norm)
        k = min(topk, sims.shape[0])
        if k <= 0:
            target2sims[target] = []
            mapping_list.append({target: []})
            continue

        topk_idx = np.argpartition(-sims, kth=k - 1)[:k]
        topk_idx = topk_idx[np.argsort(-sims[topk_idx])]
        sim_items = train_items_array[topk_idx].tolist()
        target2sims[target] = sim_items
        mapping_list.append({target: sim_items})

    inverted: Dict[str, List[Tuple[str, List[str], int]]] = {}
    for user, seq in zip(train_ds["user"], train_ds["item_seq"]):
        for pos, item in enumerate(seq):
            inverted.setdefault(item, []).append((user, seq, pos))

    aug_users = []
    aug_item_seqs = []
    n_sim_insert = 2
    for target, sim_items in target2sims.items():
        if not sim_items:
            continue
        sim_items_shuffled = sim_items.copy()
        rng.shuffle(sim_items_shuffled)

        candidate_set = set()
        candidates: List[Tuple[str, List[str]]] = []
        for sim_it in sim_items_shuffled:
            for user, seq, pos in inverted.get(sim_it, []):
                prefix = list(seq[:pos])
                for _ in range(n_sim_insert):
                    ins_pos = int(rng.integers(0, len(prefix) + 1))
                    prefix.insert(ins_pos, sim_it)

                n_del = min(2, len(prefix) // 4)
                for _ in range(n_del):
                    if not prefix:
                        break
                    del_pos = int(rng.integers(0, len(prefix)))
                    prefix.pop(del_pos)

                half = max(1, len(prefix) // 2)
                ins_pos = int(rng.integers(0, half))
                prefix.insert(ins_pos, target)

                new_seq = prefix + [target]
                key = tuple(new_seq)
                if key not in candidate_set:
                    candidate_set.add(key)
                    candidates.append((user, new_seq))

        if not candidates:
            continue

        if max_aug_per_target is not None:
            m = min(max_aug_per_target, len(candidates))
            rng.shuffle(candidates)
            chosen = sorted(candidates, key=lambda x: len(x[1]), reverse=True)[:m]
        else:
            chosen = candidates

        for user, new_seq in chosen:
            aug_users.append(user)
            aug_item_seqs.append(new_seq)

    return mapping_list, Dataset.from_dict({"user": aug_users, "item_seq": aug_item_seqs})


def write_json(path: Path, payload: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(payload)} requests to {path}")


def main():
    args = parse_args()
    from genrec.utils import get_dataset, get_tokenizer

    output_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "data/Edit" / args.category
    config = build_config(args)

    raw_dataset = get_dataset(args.dataset_name)(config)
    split_datasets = raw_dataset.split()
    tokenizer = get_tokenizer(args.model_name)(config, raw_dataset)

    if args.write_cov:
        # Use a non-"train" split name so TIGERTokenizer encodes one full sequence per row
        # instead of sliding-window expanding every training prefix.
        tokenized_cov = tokenizer.tokenize({"COV": split_datasets["train"]})
        cov_requests = build_edit_requests_json(tokenized_cov, "COV")
        write_json(output_dir / "edit_requests_COV.json", cov_requests)

    if args.write_augmented:
        sent_embs = load_sentence_embeddings(config, raw_dataset, tokenizer)
        _, augmented = build_augmented_split(
            sent_embs=sent_embs,
            split_datasets=split_datasets,
            item2id=raw_dataset.item2id,
            topk=args.topk,
            max_aug_per_target=args.number_per_item,
            key_name=args.augmented_split,
            seed=args.seed,
        )
        tokenized_augmented = tokenizer.tokenize({"cold_test_augmented": augmented})
        if args.save_tokenized_augmented:
            tokenized_path = output_dir / f"edit_requests_cold_test_augmented_{args.number_per_item}_train.json"
            tokenized_augmented["cold_test_augmented"].save_to_disk(str(tokenized_path))
            print(f"Saved tokenized augmented dataset to {tokenized_path}")

        augmented_requests = build_edit_requests_json(tokenized_augmented, "cold_test_augmented")
        write_json(output_dir / f"edit_requests_cold_test_augmented_{args.number_per_item}.json", augmented_requests)


if __name__ == "__main__":
    main()
