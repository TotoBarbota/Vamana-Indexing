# Vamana Indexing — Filtered & Stitched Graph ANN in C

[![C Tests](https://github.com/TotoBarbota/Vamana-Indexing/actions/workflows/test.yml/badge.svg)](https://github.com/TotoBarbota/Vamana-Indexing/actions/workflows/test.yml)
[![Live 3D Web Visualizer](https://img.shields.io/badge/Live_3D_Visualizer-GitHub_Pages-1b6658)](https://totobarbota.github.io/Vamana-Indexing/)

High-performance C implementation of **Vamana**, **Filtered Vamana**, and **Stitched Vamana** approximate nearest-neighbor (ANN) graph indexing with AVX2 SIMD distance computation, cooperative multi-threaded category parallelism, and an interactive **3D live visualizer** (both native Raylib and in-browser WebGL2).

> **Interactive 3D Browser Demo:** Watch Stitched Vamana construct the graph live in 3D PCA space, step through greedy search and robust pruning, and inspect exact 5-NN overlap directly on **[GitHub Pages](https://totobarbota.github.io/Vamana-Indexing/)** (zero install; powered by real 500-point slices of `dummy-data.bin` and `siftsmall_base.fvecs`).

---

## Live 3D Raylib Visualizer

`vamanaVisualizer` projects high-dimensional vectors to 3D via PCA (sampled over up to 4,096 vectors) and renders the real `threadStitchedVamanaIndexing_observed` graph-construction pipeline live—highlighting greedy search expansions, visited rings, robust-prune candidates, rejected edges, $\alpha$-coverage witnesses, and exact 5-NN overlap in the full input space.

| Completed 3D Graph (`500` pts, 100D → 3D PCA, Exact-KNN Overlay) | Active Step Focus (Greedy Search Expansion & Frontier Highlight) |
| :---: | :---: |
| ![Completed Vamana 3D Graph](docs/assets/visualizer-graph.png) | ![Vamana Live Step Focus](docs/assets/visualizer-focus.png) |

---

## Architecture & Engineering Highlights

- **AVX2 SIMD Distance Kernel (`src/graph.c`):** Vectorized 8-lane `squared_euclidean_distance` using `_mm256_sub_ps`, `_mm256_mul_ps`, and horizontal F32 reduction with scalar tail handling.
- **Fast Greedy Search (`src/graph.c`):** Replaced per-round `get_the_difference` array rebuilds and linear `arrayContains` scans with a per-query open-addressed `GreedyMembershipSlot` hash set (`VISITED` / `IN_LAMDA` bitflags), geometric capacity doubling (`reserve_int_array`), and `qsort` over `RankedPoint` (with a 32-element stack fast-path).
- **Straggler-Free Stitched Vamana Parallelism (`src/threadFunctions.c`, `src/graph.c`):**
  - Real-world filtered datasets are heavily skewed (in `testSets/dummy-data.bin`, 2 of 129 categories hold **61.8%** of all vectors), causing static per-filter thread assignment to stall one thread for 3–4× longer than peers.
  - **Hybrid Inter-/Intra-Category Scheduler:** Sorts categories largest-first (LPT). Large categories (`count >= max(4 * R_small, 128)`) run **cooperatively across all threads** using guided atomic batching (`batch = clamp(remaining / (4 * T), 1, 16)`), a striped `VertexLocks` mutex table (capped at 4,096 mutexes, strictly one lock held at a time to prevent deadlocks), thread-local `splitmix64` PRNG (eliminating global glibc `rand()` contention), and single-pass `qsort`-based `compute_pruned_neighbors`. Remaining small categories are dynamically work-stolen atomically across the same thread pool.
- **Interactive 3D Raylib Visualizer (`src/vamanaVisualizer.c`):** Supports both labeled `.bin` (100D + category + timestamp) and category-free `.fvecs` datasets (`3`–`256` dimensions, e.g., `testSets/siftsmall/siftsmall_base.fvecs`), real-time speed/step/pause/restart controls, degree-heat vs. category coloring, and automated `--screenshot` capture.

---

## Benchmarks

**Testbed:** Ubuntu (WSL2), `gcc -mavx2 -O3 -Wall -Wextra -pthread`, AMD Ryzen 5 2600 (4 vCPUs exposed in VM).  
**Dataset:** Bundled [`testSets/dummy-data.bin`](testSets/dummy-data.bin) (`10,000 × 100D` vectors, `129` skewed categories: Category 1 = `3,912` pts [39.1%], Category 0 = `2,270` [22.7%], Category 6 = `839` [8.4%]), queried with [`testSets/dummy-queries.bin`](testSets/dummy-queries.bin) (`10,000` queries) against [`testSets/groundtruth.ivecs`](testSets/groundtruth.ivecs) (`Recall@100`).  
*(The 1M SIGMOD contest dataset `contest-data-release-1m.bin` is not bundled in the repository; historical 1M course benchmark logs remain preserved in [`results.txt`](results.txt).)*

### 1. GreedySearch Hot-Path Optimization (`80e610d` Baseline vs. Hash-Set + `qsort`)

| Parameter Setting | Metric | Baseline (`80e610d`) | Hash-Set + `qsort` (`5184862`) | Speedup / Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`L=120, R=60, α=1.2`** | Indexing Wall Time (1T) | `26.52s` *(27.14s / 25.89s)* | **`14.10s`** *(median of 3)* | **1.88× faster** |
| | Indexing Wall Time (4T) | `15.12s` *(13.85s / 16.39s)* | **`7.50s`** *(median of 3)* | **2.02× faster** |
| | 10k Query Suite Time | `84.549s` (`0.008s` avg, `0.087s` max) | **`43.651s`** (`0.004s` avg, `0.034s` max) | **1.94× faster** |
| | Recall@100 (4T graph) | `98.122%` (`460,894 / 469,713`) | **`98.110%`** (`460,836 / 469,713`) | `-0.012 pp` *(parity)* |
| **`L=200, R=20, α=1.2`** | Indexing Wall Time (1T) | `65.87s` *(65.39s / 66.34s)* | **`26.76s`** *(median of 3)* | **2.46× faster** |
| | Indexing Wall Time (4T) | `32.75s` *(31.42s / 34.07s)* | **`13.49s`** *(median of 3)* | **2.43× faster** |
| | 10k Query Suite Time | `171.486s` (`0.017s` avg, `0.115s` max) | **`70.481s`** (`0.007s` avg, `0.063s` max) | **2.43× faster** |
| | Recall@100 (4T graph) | `97.185%` (`456,486 / 469,709`) | **`97.257%`** (`456,822 / 469,708`) | `+0.072 pp` *(parity)* |

### 2. Multithreaded Stitched Vamana Scaling (Static Per-Filter vs. Hybrid Cooperative Parallelism)

*(Medians of 3 trials per thread count; imbalance = `max_thread_time / min_thread_time` on median trial)*

| Config | Threads | Static Per-Filter (`5184862`) | Thread Imbalance (Static) | Hybrid Parallel (`b697884`) | Thread Imbalance (Hybrid) | Speedup vs. Static | Recall@100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L=120, R=60, α=1.2`** | `1` | `14.10s` | — | `15.69s` | — | — | `98.152%` |
| | `2` | `8.82s` | `1.22×` (`8.82s / 7.23s`) | **`8.64s`** | **`1.001×`** (`8.63s / 8.62s`) | `1.02×` | — |
| | `4` | `7.50s` | `3.16×` (`7.50s / 2.37s`) | **`4.51s`** (`3.48×` vs 1T) | **`1.004×`** (`4.49s / 4.47s`) | **1.66× faster** *(3.35× vs Baseline)* | **`98.152%`** |
| | `8` *(4 vCPUs)* | `7.81s` | `14.18×` (`7.80s / 0.55s`) | **`4.89s`** | **`1.006×`** (`4.84s / 4.81s`) | **1.60× faster** | — |
| **`L=200, R=20, α=1.2`** | `1` | `26.76s` | — | `35.98s` | — | — | `97.543%` |
| | `2` | `16.10s` | `1.21×` (`16.10s / 13.31s`) | **`12.05s`** (`2.99×` vs 1T) | **`1.000×`** (`12.05s / 12.05s`) | **1.34× faster** | — |
| | `4` | `13.49s` | `3.94×` (`13.49s / 3.42s`) | **`7.25s`** (`4.96×` vs 1T) | **`1.001×`** (`7.23s / 7.22s`) | **1.86× faster** *(4.52× vs Baseline)* | **`97.527%`** |
| | `8` *(4 vCPUs)* | `14.16s` | `26.22×` (`14.16s / 0.54s`) | **`7.14s`** | **`1.009×`** (`7.10s / 7.04s`) | **1.98× faster** | — |

> **Why Hybrid 1T takes slightly longer on `R=20` while raising Recall@100 by +0.27–0.34 pp:** `compute_pruned_neighbors` replaces `robust_prune_impl`'s legacy `int` distance truncation and element-skipping removal loop with exact `float` distance sorting and full-sweep $\alpha$-pruning, producing slightly denser, higher-quality pruned neighborhoods (`97.527%` vs `97.185%` Baseline). Under 4 threads, removing the Category-1 straggler cuts 4T indexing down to **`4.51s`** (`L=120, R=60`) and **`7.25s`** (`L=200, R=20`) with `< 1%` thread load imbalance.

---

## Build, Test & Run

### Prerequisites

```sh
sudo apt-get update
sudo apt-get install -y build-essential check libsubunit-dev
```

*(Required only for the optional 3D visualizer: Raylib 5.5 development headers/library via `libraylib-dev` or built from [upstream source](https://github.com/raysan5/raylib/wiki/Working-on-GNU-Linux) into `/usr/local`.)*

### Build Targets & Unit Tests

```sh
make              # Build all core CLI binaries (stitchedVamana, recallStitchedVamana,
                  # recallFilteredVamana, createFilteredVamana, groundtruth)
make test         # Compile and run Check unit tests (15/15 checks)
make stitched     # Build Stitched Vamana indexer only
make recalls      # Build Stitched Vamana recall evaluator only
make createFiltered  # Build Filtered Vamana indexer only
make recallf      # Build Filtered Vamana recall evaluator only
make visualize    # Build 3D Raylib live visualizer (requires Raylib)
make clean        # Remove build objects and compiled binaries
```

### CLI Usage Examples

**Stitched Vamana Indexing & Recall@100:**

```sh
./stitchedVamana -b testSets/dummy-data.bin -L 120 -R 60 -a 1.2 -t 4
./recallStitchedVamana -b testSets/dummy-data.bin -q testSets/dummy-queries.bin \
  -g testSets/groundtruth.ivecs --graph graphs/stitchedGraph -R 60 -a 1.2 -k 100 -L 120 -t 4
```

**Filtered Vamana Indexing & Recall@100:**

```sh
./createFilteredVamana -b testSets/dummy-data.bin --graph graphs/filteredGraph.bin -L 120 -a 1.2 -R 60 -t 4
./recallFilteredVamana -b testSets/dummy-data.bin -q testSets/dummy-queries.bin \
  -g testSets/groundtruth.ivecs --graph graphs/filteredGraph.bin -R 60 -a 1.2 -L 120 -k 100 -t 4
```

**3D Live Visualizer (`vamanaVisualizer`):**

```sh
make visualize

# Labeled 100D dataset (500-point slice for crisp graph inspection)
./vamanaVisualizer -b testSets/dummy-data.bin --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1

# Unlabeled 128D SIFT-small .fvecs dataset
./vamanaVisualizer -b testSets/siftsmall/siftsmall_base.fvecs --fvecs --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1

# Automated high-speed screenshot capture
./vamanaVisualizer -b testSets/dummy-data.bin --max-points 500 --seed 42 -L 100 -R 30 -a 1.2 -t 1 \
  --max-speed --screenshot docs/assets/visualizer-graph.png
```

**Visualizer Controls:** Left/right drag to orbit, scroll wheel to zoom, click any sphere to inspect outgoing Vamana links and exact 5-NN overlap; `Space` pause/resume, `N` step, `+`/`-` pace, `M` max speed, `F` follow active point, `K` exact-KNN overlay, `C` degree-heat/category colors, `H` step focus, `Left`/`Right` cycle visible points.

---

## Repository Layout

```text
├── headers/                   # Public C headers (dataset, graph, recallFunctions, structs, threads, time)
├── src/
│   ├── graph.c                # AVX2 distance, hash-set greedy search, pruning, Filtered & Vamana core
│   ├── threadFunctions.c      # Hybrid intra-/inter-category pthreads Stitched Vamana scheduler
│   ├── dataset.c              # .bin / .fvecs / .ivecs loaders & graph serialization
│   ├── stitchedVamana.c       # Stitched Vamana CLI indexer
│   ├── recallStitchedVamana.c # Stitched Vamana recall & query latency benchmark
│   ├── CreateFilteredVamana.c # Filtered Vamana CLI indexer
│   ├── recallFilteredVamana.c # Filtered Vamana recall evaluator
│   ├── recallFunctions.c      # Recall@k computation
│   └── vamanaVisualizer.c     # Live 3D Raylib PCA visualizer & screenshot tool
├── tests/                     # Check unit tests & graph mocks (15 tests)
├── testSets/                  # Bundled 10k 100D dummy dataset, queries, groundtruth, & 128D siftsmall
├── docs/
│   ├── index.html             # Live 3D WebGL2 Stitched Vamana visualizer (GitHub Pages)
│   ├── styles.css             # Dark instrument styling for the 3D WebGL2 UI
│   ├── vamana3d.js            # WebGL2 sphere/edge renderer + real Stitched Vamana JS engine
│   ├── data/                  # Pre-projected 500-pt 100D dummy & 128D siftsmall WebGL2 slices
│   └── assets/                # Native Raylib 3D visualizer showcase PNGs
├── .github/workflows/         # CI unit test & GitHub Pages deployment workflows
└── Project Analysis.pdf       # Original course design & algorithm analysis report
```

---

## Original Project & Authors

Built for the Software Development for Information Systems course (Department of Informatics & Telecommunications, NKUA / UoA) using the [SIGMOD 2024 Contest](https://transactional.blog/sigmod-contest/2024) filtered ANN problem setting:

- **Thomas Karagiannis** (`sdi1800064@di.uoa.gr`)
- **Konstantinos Mavraidis** (`sdi0700101@di.uoa.gr`)

See [`Project Analysis.pdf`](Project%20Analysis.pdf) for the original academic design report and [`results.txt`](results.txt) for historical 10k & 1M benchmark logs.
