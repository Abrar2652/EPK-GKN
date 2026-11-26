# EPK-GKN: signal enrichment in shortest-path graph kernel networks

HSP-GKN sums node features at each position along the shortest paths of a given length and learns linear
templates on these length-and-position coordinates. EPK-GKN keeps that path operator and template network
and changes one thing: each node also supplies propagated attributes (two steps of normalized-adjacency
propagation) and structural features (degree, core number, clustering coefficient) before the sum.

This repository studies what the position index adds once the signal is enriched, with three kinds of evidence:

- **Exact results.** Certificates and an exhaustive exact comparison of pooling levels on all connected graphs
  with up to ten vertices (`analysis/theory/`).
- **Controlled benchmarks.** Twelve TU datasets, ZINC and OGB MolHIV against a retrained HSP-GKN baseline, GIN,
  PNA and a GPS-style model, plus a placement study that separates the signal from how it is pooled.
- **Stability and cost.** Relabeling sensitivity of the one-path-per-pair backend, an invariant tie-averaged
  path rule, training-only allocation, training dynamics, and the cost of building, caching and reusing the vectors.

Every table and figure of the study is regenerated from stored run records by one command. No GPU and no dataset download is needed for steps 1 to 4.

## Method

![Pipeline: graph, signal enrichment, position counts, pooling levels, template network](docs/overview.png)

The figure is computed on a real seven-vertex graph; every colored cell is an actual value.

1. **Graph.** Vertices carry evidence `X` (attributes, or a degree feature when there are none).
2. **Enrich the signal.** `F = [X, ÂX, Â²X, degree, core, clustering]`, with `Â = D̃^{-1/2}(A+I)D̃^{-1/2}`. Nothing here is trained.
3. **Count positions.** For each path length `r`, `M_r[v, j]` counts how often vertex `v` sits at position `j` of a
   shortest path with `r` vertices. Three path rules are supported: all geodesics, tie-averaged (each vertex pair
   has total weight one), and one representative path per pair (the rule of the public HSP-GKN code).
4. **Pool.** The block `B_r = Fᵀ M_r` keeps length and position. Summing its columns gives the length level;
   dropping the paths gives the global level. The study asks what the finest level, position, adds.
5. **Predict.** Linear templates per length followed by a small MLP head, as in HSP-GKN. This is the only trained part.

Steps 1 to 4 are computed once per graph and cached; training runs on the cached vectors.

## Main findings

| Question | Finding |
|---|---|
| Does enrichment help? | On REDDIT-BINARY (+3.0 accuracy points, 95% interval 1.3 to 4.7) and ZINC (0.060 lower MAE, 0.047 to 0.076). On the other TU datasets and MolHIV the differences are small or uncertain. GIN or PNA is more accurate on most benchmarks. |
| Does position add information after enrichment? | Barely, with constant evidence: no pair of graphs with at most nine vertices has equal length sums and different positional blocks; 47 pairs exist among the 11.7 million ten-vertex graphs. For degree alone a seven-vertex pair already separates. |
| Does a trained model use position? | On ZINC, yes: 0.047 MAE over a parameter-matched length-only model. On REDDIT-BINARY about one point, carried mainly by the raw degree feature. Under the invariant tie-averaged rule, averaging only the added channels over positions raises ZINC MAE by 0.024 (0.008 to 0.041, five seeds, one seed reversed). |
| Is the standard backend stable? | No: one representative path per pair is not invariant to vertex relabeling. The tie-averaged rule is invariant and preserves the gains. |
| What does it cost? | Building vectors dominates (about 35 minutes on one core for the 2,000 REDDIT-BINARY graphs). It is repaid after about seven fits compared with GIN. A previously unseen graph takes a median of 127 ms, and seconds above 1,000 vertices. |

## Datasets

| Dataset | Graphs | Node input | Task, metric |
|---|---|---|---|
| MUTAG | 188 | node labels and attributes supplied with the data | classification, accuracy |
| PTC-MR | 344 | node labels and attributes supplied with the data | classification, accuracy |
| BZR | 405 | node labels and attributes supplied with the data | classification, accuracy |
| NCI1 | 4,110 | node labels and attributes supplied with the data | classification, accuracy |
| ENZYMES | 600 | node labels and attributes supplied with the data | classification, accuracy |
| PROTEINS | 1,113 | node labels and attributes supplied with the data | classification, accuracy |
| DD | 1,178 | node labels and attributes supplied with the data | classification, accuracy |
| IMDB-BINARY | 1,000 | one-hot degree | classification, accuracy |
| IMDB-MULTI | 1,500 | one-hot degree | classification, accuracy |
| COLLAB | 5,000 | one-hot degree | classification, accuracy |
| REDDIT-BINARY | 2,000 | degree divided by the l2 norm of the graph's degree vector | classification, accuracy |
| REDDIT-MULTI-5K | 4,999 | same as REDDIT-BINARY | classification, accuracy |
| ZINC (12k subset) | 12,000 | 28-way one-hot atom type | regression, MAE |
| OGB MolHIV | 41,127 | nine one-hot categorical atom fields (174 dimensions) | binary classification, ROC-AUC |

All datasets are public and download on first use (TU datasets and ZINC through PyTorch Geometric, MolHIV through OGB).
No model reads edge or bond attributes.

## Evaluation settings

- **Splits.** TU datasets: ten stratified outer folds; 10% of each outer training set is held out for validation
  (81% / 9% / 10% train / validation / test). ZINC and MolHIV: their fixed splits with training seeds 0 to 4.
  Split identifiers are stored in `analysis/records/splits/`.
- **Selection.** The checkpoint (best validation epoch) and the grid entry are chosen on validation data. The test
  set is evaluated once with the restored checkpoint.
- **Controlled pair.** HSP and EPK share the split, path rule, cutoff, normalization, template budget, optimizer grid
  and early stopping; only the node signal differs. In the main TU suite the cutoff, budget, weight decay and one
  learning-rate and dropout option per dataset come from the public HSP-GKN configuration, whose authors tuned them
  against test-fold accuracy. They are shared by both arms and compete on validation data with a generic alternative.
- **Comparators.** GIN, PNA and a GPS-style model (GIN layers with global attention and eight Laplacian eigenvectors),
  each with four layers of width 128 and a four-entry grid. These are restricted implementations, not tuned
  reproductions of the published systems.
- **Statistics.** TU effects are paired differences over the ten folds with a corrected-t (Nadeau-Bengio) 95% interval.
  ZINC and MolHIV effects use a bootstrap over the five seeds. Intervals are not adjusted for multiplicity.
- **Runs.** Main campaign: 2,354 runs in eight suites. Follow-up placement study on REDDIT-BINARY and ZINC: 595 runs.
  Path-rule extension on the other eleven TU datasets: 1,000 runs. Every run record is in this repository.

## Repository layout

| Path | What it is |
|---|---|
| `src/`, `configs/`, `manifests/`, `scripts/` | Model code, suite configurations, task manifests, and launchers of the main campaign |
| `results/<suite>/*.json` | 2,354 per-task run records of the main campaign (selected hyperparameters, validation history, test metric, timing) |
| `analysis/records/followup/*.json` | 595 run records of the follow-up study: the 555 fixed in advance (replication, allocation scope, path rule, placement arms), 35 of the added-channel control, and 5 of the same control under the tie-averaged rule on ZINC |
| `analysis/records/tu_tie/*.json`, `tu_tie_feature_stats.json` | 1,000 run records of the path-rule extension on the other eleven TU datasets, and per-dataset tie statistics |
| `analysis/records/splits/*.json` | Split identifiers (graph indices in loader order) for every dataset, fold, and seed |
| `analysis/records/relabel/` | Relabeling test: 100-graph sample reports and full held-out passes |
| `analysis/records/allocation_audit.json` | Training-only versus collection-wide allocation for every split |
| `analysis/records/addmean_tie/` | Added-channel control under the tie-averaged rule on ZINC: pre-training checks, graph-level predictions, partition indices, paired summary |
| `analysis/records/profile/` | Cost profile of the REDDIT-BINARY headline configuration |
| `analysis/records/implementation_checks.json` | Arm-construction, checkpoint-restoration, and determinism checks |
| `analysis/store/followup/checkpoints/` | Selected checkpoints and test predictions of the retrained headline models (30 models), and of the ten tie-averaged ZINC models of the added-channel comparison |
| `analysis/theory/` | Exact-arithmetic scripts and their outputs (certificates, catalogue study, witness searches) |
| `analysis/scripts/` | Table generators, follow-up runner, relabeling test, allocation audit, profiler |

Feature caches are not included. They are deterministic functions of the public datasets and can be
rebuilt (step 5); nothing in steps 1 to 4 reads them.

## How to reproduce

Steps 1 to 4 need only this repository and a CPU. Step 5 reruns training.

### Environment

```sh
python3.10 -m venv .venv
.venv/bin/pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install "numpy<2" scipy pandas scikit-learn networkx PyYAML tqdm matplotlib psutil \
    torch-geometric==2.8.0 ogb==1.3.6 "python-igraph>=1.0,<1.1" mpmath
```

Steps 1 to 4 run on CPU; a CPU-only torch build also works.

### 1. Campaign tables and the fifteen headline pairs (about 1 minute)

```sh
.venv/bin/python analysis/scripts/audit_records.py --out /tmp/audit
cat /tmp/audit/headline_pairs.txt
```

Writes `integrity.json` (record completeness, uniqueness, validation-selection and pairing checks),
`headline_pairs.{txt,json}`, `stats.json`, `tables/*.tex`, and `draft_comparison.txt`.
A second run into another directory produces byte-identical files.

### 2. Follow-up, stability, and cost tables

```sh
.venv/bin/python analysis/scripts/make_followup_tables.py --records analysis/records/followup \
    --campaign /tmp/audit/headline_pairs.json --out /tmp/followup
.venv/bin/python analysis/scripts/make_audit_tables.py --records analysis/records --out /tmp/audit2
(cd analysis/scripts && ../../.venv/bin/python make_tu_tie_tables.py --records ../records --campaign /tmp/audit/stats.json --out /tmp/tu_tie)
```

### 3. Exact results

```sh
cd analysis/theory
../../.venv/bin/python check_witnesses.py          # six-/seven-vertex certificates, default lift, strongly regular pair
../../.venv/bin/python check_edge_cases.py         # singletons, edgeless and disconnected graphs, zero features, cutoffs
../../.venv/bin/python check_catalogue.py --max-n 8 --workers 8      # all connected graphs with 4..8 vertices
../../.venv/bin/python search_position_witness.py data/graph9c.g6 --workers 16   # 261,080 graphs, a few CPU-hours
../../.venv/bin/python ../scripts/test_geodesic_matrices.py   # tie-averaged builder against brute-force enumeration
cd ../.. && .venv/bin/python analysis/scripts/make_theory_tables.py --out /tmp/theory
```

The ten-vertex search needs `graph10c.g6` (117 MB uncompressed) from Brendan McKay's graph lists
(`https://users.cecs.anu.edu.au/~bdm/data/graphs.html`), placed in `analysis/theory/data/`:

```sh
../../.venv/bin/python search_position_witness_fast.py data/graph10c.g6 --rules all,tie --workers 24
../../.venv/bin/python check_ten_vertex_witness.py     # re-verifies the stored ten-vertex pairs exactly
```

`check_ten_vertex_witness.py` also runs without the catalogue, from the stored `position_witness_fast_graph10c.json`.

### 4. Everything at once

```sh
analysis/scripts/build_paper.sh /tmp/build
```

This runs steps 1 and 2 and the table generation of step 3, the paired reanalysis of the 500-epoch validation
histories (`analyze_convergence.py`), the position contrasts (`make_position_tables.py`) and the unseen-graph latency
tables (`make_latency_tables.py`; the measurement itself is `profile_latency.py --model {HSP,EPK,GIN,GPS}`).
It also recomputes the tie-averaged added-channel comparison on ZINC from the saved graph-level predictions
(`analyze_addmean_tie.py`; the pre-training checks are `check_addmean_tie.py`).
It also draws the method schematic and the eight data figures, one script per figure in `analysis/scripts/figs/`
(`fig_*.py`, shared style in `figstyle.py`). Tables are written to `/tmp/build/tables` as LaTeX and figures to
`/tmp/build/figures` as PDF. To redraw one figure:

```sh
cd analysis/scripts/figs && ../../../.venv/bin/python fig_tu_forest.py --build /tmp/build --out /tmp/build/figures
```

The manuscript source is not part of this repository.

### 5. Rerunning experiments (GPU, datasets downloaded on first use)

```sh
./run_local_campaign.sh                                   # main campaign: features, then 2,354 tasks
cd analysis/scripts
../../.venv/bin/python build_master.py ZINC REDDIT-BINARY  # shared feature tensors for the follow-up
../../.venv/bin/python run_followup.py --list              # 595 tasks: 555 fixed in advance, 35 + 5 of the added-channel control
../../.venv/bin/python run_followup.py --worker 0 --nworkers 1 --device cuda:0
../../.venv/bin/python build_master.py MUTAG PTC_MR BZR ENZYMES IMDB-BINARY IMDB-MULTI PROTEINS NCI1 COLLAB REDDIT-MULTI-5K DD
../../.venv/bin/python run_tu_tie.py --datasets MUTAG,PTC_MR,BZR,ENZYMES,IMDB-BINARY,IMDB-MULTI,PROTEINS --device cuda:0   # three seeds
../../.venv/bin/python run_tu_tie.py --datasets NCI1,COLLAB,REDDIT-MULTI-5K,DD --seeds 0 --device cuda:0              # one seed
../../.venv/bin/python export_tie_stats.py
../../.venv/bin/python relabel_test.py --dataset ZINC && ../../.venv/bin/python relabel_full.py --dataset ZINC
../../.venv/bin/python allocation_audit.py                 # needs the campaign feature caches
../../.venv/bin/python check_implementation.py cuda:0
```

Reruns reproduce splits, inputs, and first-epoch losses exactly. Final checkpoints are identical on
the same GPU model with identical inputs and can differ across GPU models, which moves individual
fold scores by up to a few points; aggregate effects are stable (see the stability table written by step 2).

## License

MIT; see `LICENSE`.
