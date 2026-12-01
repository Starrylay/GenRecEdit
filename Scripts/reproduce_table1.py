"""Replay the released GenRecEdit updates or solve them from the original TIGER checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproduction"
UPSTREAM = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/"
    "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/benchmark/5core/timestamp_w_his"
)
RELEASE = (
    "https://media.githubusercontent.com/media/Starrylay/GenRecEdit/"
    "e6878d9c7c6e57479e840ccb8c045b11a2bd69b5"
)
SID_OFFSETS = (1, 257, 513, 769)
USER_TOKEN, EOS, HISTORY_LEN = 1025, 1026, 82
CUTOFFS = (10, 20, 50)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def checked(path, sha):
    if not path.is_file() or digest(path) != sha:
        raise ValueError(f"Missing file or SHA-256 mismatch: {path}")
    return path


def download(path, url, sha):
    if path.exists():
        return checked(path, sha)
    print(f"Downloading {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        stage = Path(staging.name)
        try:
            with urlopen(url, timeout=90) as source:
                shutil.copyfileobj(source, staging)
            staging.flush()
            checked(stage, sha)
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)
    return path


def released_file(relative_path, cache, sha):
    tracked = ROOT / relative_path
    if tracked.is_file():
        with tracked.open("rb") as f:
            is_lfs_pointer = f.read(8) == b"version "
        if not is_lfs_pointer:
            return checked(tracked, sha)
    return download(cache / relative_path, f"{RELEASE}/{relative_path}", sha)


def benchmark_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["history"]:
                yield row["user_id"], row["parent_asin"], row["history"]


def prepare_splits(category, spec, benchmark_dir):
    paths = {
        split: download(
            benchmark_dir / f"{category}.{split}.csv",
            f"{UPSTREAM}/{category}.{split}.csv",
            sha,
        )
        for split, sha in spec["benchmark_sha256"].items()
    }
    sid_path = checked(ASSETS / category / "item_to_sid.json", spec["sid_sha256"])
    sid = {
        item: tuple(code + offset for code, offset in zip(codes, SID_OFFSETS, strict=True))
        for item, codes in json.loads(sid_path.read_text()).items()
    }
    test = list(benchmark_rows(paths["test"]))
    count = int(len(test) * spec["max_rows"]) + 1
    users = {user for user, _, _ in test[:count]}
    train_items = {item for user, item, _ in benchmark_rows(paths["train"]) if user in users}
    cold, overall, cold_targets = [], [], set()
    for user, item, history in test:
        if user not in users:
            continue
        tokens = [USER_TOKEN]
        for past_item in history.split(" ")[-20:]:
            tokens.extend(sid[past_item])
        tokens.append(EOS)
        tokens.extend([0] * (HISTORY_LEN - len(tokens)))
        pair = (tokens, sid[item][:3])
        overall.append(pair)
        if item not in train_items:
            cold.append(pair)
            cold_targets.add(sid[item])
    splits = {"cold": cold, "overall": overall}
    expected_counts = {split: record["n"] for split, record in spec["paper"].items()}
    if {split: len(rows) for split, rows in splits.items()} != expected_counts:
        raise ValueError(f"Unexpected test split sizes for {category}")
    return splits, cold_targets


def load_model(spec, checkpoint, delta=None):
    import torch

    from genrec.models.TIGER.model import TIGER
    from genrec.utils import get_config, init_seed

    config = get_config("TIGER", "AmazonReviews2023", None, {
        "pos2layer": spec["pos2layer"],
        "deltaW_path": str(delta) if delta else None,
        "cls_model_path": "",
        "num_beams": max(CUTOFFS),
    })
    init_seed(config["rand_seed"], config["reproducibility"])
    tokenizer = SimpleNamespace(
        n_digit=len(SID_OFFSETS), vocab_size=EOS + 1, padding_token=0,
        eos_token=EOS, max_token_seq_len=HISTORY_LEN,
    )
    if delta:
        updates = torch.load(delta, map_location="cpu", weights_only=True)
        expected = {
            f"decoder.block.{layer}.layer.2.DenseReluDense.wo.weight"
            for layer in spec["pos2layer"]
        }
        if set(updates) != expected or any(
            t.shape != (config["d_model"], config["d_ff"]) or not torch.isfinite(t).all()
            for t in updates.values()
        ):
            raise ValueError(f"Incompatible GenRecEdit weights: {delta}")
    model = TIGER(config, None, tokenizer)
    if delta and model.deltaW_path is None:
        raise ValueError(f"TIGER could not load the requested delta: {delta}")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return SimpleNamespace(model=model.eval().cuda().requires_grad_(False), tokenizer=tokenizer)


def rebuild(category, spec, checkpoint, cache, output, cold_targets):
    import torch

    from genrecedit.editor import GenRecEdit
    from genrecedit.hparams import GenRecEditHyperParams
    from genrecedit.table1_values import optimize_values

    paths = spec["editing_files"]
    covariance = released_file(f"data/Edit/{category}/edit_requests_COV.json", cache, paths["covariance_sha256"])
    requests_file = spec["request_path"]
    if requests_file.startswith("reproduction/"):
        requests = checked(ROOT / requests_file, paths["requests_sha256"])
    else:
        requests = released_file(requests_file, cache, paths["requests_sha256"])
    requests = json.loads(requests.read_text())
    target_sids = {tuple(map(int, row["target_sids"][:4])) for row in requests}
    if target_sids != cold_targets:
        raise ValueError(f"The edit requests do not cover the expected cold items for {category}")
    bundle = load_model(spec, checkpoint)
    editor = GenRecEdit(GenRecEditHyperParams(
        model_name="TIGER",
        pos2layer=spec["pos2layer"],
        cov_lambda=spec["lambda"],
        number_knowledge=spec["simulated_histories_per_item"],
        covariance_data_file=str(covariance),
        covariance_cache_dir=str(output / "covariance"),
    ))
    updates = {}
    for position, layer in enumerate(spec["pos2layer"]):
        keys = editor.genrecedit_extract_keys(bundle, requests, layer, position)
        z, values = optimize_values(editor, bundle, requests, layer, position)
        valid = [i for i, value in enumerate(values) if value is not None]
        if not valid:
            raise ValueError(f"No edit requests converged at SID position {position}")
        update = editor.genrecedit_solve_weight_delta(
            bundle, layer, [z[i] for i in valid], [keys[i] for i in valid],
            [values[i] for i in valid], position,
        )
        updates.update({name: tensor.detach().cpu().double() for name, tensor in update.items()})
        print(f"SID position {position}, decoder layer {layer}: {len(valid)}/{len(requests)} retained", flush=True)
    path = output / "deltaW_rebuilt.pt"
    with NamedTemporaryFile(dir=output, delete=False) as staging:
        stage = Path(staging.name)
        try:
            torch.save(updates, staging)
            staging.flush()
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)
    return path


def evaluate(model, rows, batch_size, split):
    import torch

    labels = torch.tensor([label for _, label in rows], device="cuda")
    histories = torch.tensor([history for history, _ in rows], device="cuda")
    discounts = torch.arange(2, max(CUTOFFS) + 2, device="cuda").double().log2().reciprocal()
    totals = torch.zeros((len(CUTOFFS), 2), dtype=torch.float64, device="cuda")
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            history = histories[start:start + batch_size]
            target = labels[start:start + batch_size]
            batch = {"input_ids": history, "attention_mask": history.ne(0).long()}
            predictions = model.generate(batch, n_return_sequences=max(CUTOFFS))[:, :, :3]
            hits = (predictions == target[:, None, :]).all(-1)
            for i, cutoff in enumerate(CUTOFFS):
                top = hits[:, :cutoff]
                totals[i, 0] += (top * discounts[:cutoff]).amax(1).sum()
                totals[i, 1] += top.any(1).sum()
            if start % (50 * batch_size) == 0:
                print(f"{split}: {start}/{len(rows)}", flush=True)
    return {
        f"{metric}@{cutoff}": totals[i, j].item() / len(rows)
        for i, cutoff in enumerate(CUTOFFS)
        for j, metric in enumerate(("ndcg", "recall"))
    }


def main():
    manifest = json.loads((ASSETS / "table1.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "rebuild"))
    parser.add_argument("category", choices=manifest)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "table1")
    parser.add_argument("--benchmark-dir", type=Path, help="Directory for cached upstream benchmark CSVs")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")

    import torch

    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    spec = manifest[args.category]
    cache = args.output_dir.resolve() / "downloads"
    output = args.output_dir.resolve() / args.category / args.mode
    output.mkdir(parents=True, exist_ok=True)
    splits, cold_targets = prepare_splits(args.category, spec, args.benchmark_dir or cache / "benchmark")
    checkpoint = released_file(
        f"data/ckpt/TIGER_{args.category}/genrec_default_ori.pth", cache, spec["checkpoint_sha256"],
    )
    if args.mode == "rebuild":
        delta = rebuild(args.category, spec, checkpoint, cache, output, cold_targets)
    else:
        delta = checked(ASSETS / args.category / "deltaW_table1.pt", spec["delta_sha256"])
    model = load_model(spec, checkpoint, delta).model
    report = {"category": args.category, "mode": args.mode, "delta_sha256": digest(delta), "splits": {}}
    for split, rows in splits.items():
        actual = evaluate(model, rows, args.eval_batch_size, split)
        expected = spec["paper"][split]["metrics"]
        matches = [metric for metric in expected if f"{actual[metric]:.4f}" == f"{expected[metric]:.4f}"]
        report["splits"][split] = {"n": len(rows), "metrics": actual, "expected": expected, "matches": matches}
    result = json.dumps(report, indent=2)
    (output / "metrics.json").write_text(result + "\n")
    print(result)
    matches = sum(len(split["matches"]) for split in report["splits"].values())
    print(f"Table 1: {matches}/12 metrics match at four decimal places")
    return 0 if matches == 12 else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
