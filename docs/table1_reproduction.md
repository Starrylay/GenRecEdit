# Reproduce Table 1

Both modes use the published **original TIGER** checkpoint and item-to-SID mapping.
They evaluate the complete Cold and Overall test splits and report NDCG and Recall
at 10, 20, and 50. Scores are compared with Table 1 at four decimal places. [Paper, Table 1](https://arxiv.org/html/2603.14259v2#S5.T1)

## Setup

Use Linux with a CUDA GPU and Python 3.11. These runs were verified with PyTorch 2.8
and CUDA 12.8. Install the reproduction dependencies from the repository root.

```bash
python -m pip install -r reproduction/requirements.txt
```

The script downloads the pinned Amazon Reviews 2023 5-core timestamp benchmark.
It also fetches the original checkpoint and released edit inputs if the local files
are Git LFS pointers. Downloads and bundled assets are checked against SHA-256
digests. You can provide already-downloaded benchmark CSVs using
`--benchmark-dir /path/to/csvs`.

## 1. Evaluate the supplied edited weights

```bash
for category in Video_Games Software Cell_Phones_and_Accessories; do
    python Scripts/reproduce_table1.py replay "$category"
done
```

The script combines each `reproduction/<category>/deltaW_table1.pt` with that
category's `genrec_default_ori.pth` and applies the updates at the specified SID
generation positions. These `.pt` files store the position-wise weight updates.
The Video Games and Software updates are the original experiment files. The Phone
update was recomputed from the original base checkpoint and published edit requests
and reproduces the main table.

## 2. Recompute the edits from the original checkpoint

```bash
for category in Video_Games Software Cell_Phones_and_Accessories; do
    python Scripts/reproduce_table1.py rebuild "$category"
done
```

This independently computes the key activations, optimized values, covariance
statistics, and weight updates from `genrec_default_ori.pth`, the specified edit
requests, and `edit_requests_COV.json`. It saves `deltaW_rebuilt.pt` and evaluates
that file. The rebuild uses batched value optimization and needs more GPU memory
and time than replay. Set `CUDA_VISIBLE_DEVICES` to choose the GPU. You can
lower `--eval-batch-size` if evaluation runs out of memory.

| Category | Layers by SID position | λ | Histories per cold item | Cold rows | Overall rows |
|---|---|---:|---:|---:|---:|
| Video Games | `[0,1,2,3]` | 3000 | 5 | 13,611 | 20,737 |
| Software | `[3,2,1,0]` | 3000 | 15 | 2,226 | 9,386 |
| Phone | `[3,2,1,0]` | 1000 | 10 | 22,522 | 29,740 |

The Software K=15 request file contains 13,665 requests for 911 cold items.
The pinned paths, SHA-256 checksums, and expected metrics are listed in the
[reproduction manifest](../reproduction/table1.json). Outputs are written under
`outputs/table1/<category>/<mode>/`. The command exits with status 1 if any
metric differs from the paper at the reported precision.
