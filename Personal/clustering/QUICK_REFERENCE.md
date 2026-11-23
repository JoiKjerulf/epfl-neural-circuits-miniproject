# Clustering quick reference

For the current **k-means and hierarchical** analyses. `p` is a `NeuronProject`; `r = p.result`. Signatures list all parameters; shared options are explained once below. Parameters without defaults are required.

## Shared parameters

| Parameter | Meaning |
|---|---|
| `method` | `"kmeans"` or `"hierarchical"` (Ward linkage by default). Consensus class-recovery evaluation supports k-means, not hierarchical. |
| `k` | Requested cluster count per individual fit. Consensus can produce a different number of stable groups. |
| `k_range` | Cluster counts to evaluate, e.g. `[2, 3, 4]`. Default `range(2, 9)` means **2 through 8**, excluding the upper endpoint. |
| `runs` | Repeated fits per `k`, or per consensus batch where stated. More runs sample more initialisations and increase runtime. Hierarchical evaluation uses one deterministic fit regardless of `runs`. |
| `seed` | Starting random seed; default `0`. Repeated fits use successive seeds. Same data/settings/seed reproduce initialisations; hierarchical fitting ignores the seed. |
| `top_n` | Keep the largest `n` groups after size filtering. `None` means all. Default `None`, except ridgelines/Sankeys default to `10`. |
| `min_size=1` | Minimum neuron count for a displayed/summarised group. Does not change fitted memberships. |
| `cell_types=None` | All classes; a string or list, e.g. `"EXC"` or `["EXC", "SST"]`, restricts neurons. In plots/metadata operations this filters existing groups without reclustering. |
| `features=None` | All features; a list of feature **names** selects/reorders plotted features only. |
| `title=None` | Automatic plot title; a string overrides it. |
| `figsize=None` | Automatic figure size; `(width, height)` overrides it in inches. |

## NeuronProject: setup and fitting

Defined in `neuron_project.py`.

| Call | Behaviour / additional parameters |
|---|---|
| `p = NeuronProject()` | No parameters; create an empty project. |
| `p.load_part1_data(input_path)` | `input_path`: relative or absolute path to the Part 1 `.pkl` file. Load features and aligned metadata; convert voltage features to mV. Relative paths use the notebook's working directory. |
| `exc = p.subset(cell_types)` | Return an independent project containing the requested classes. Unlike plotting filters, subsequent clustering fits scaling and groups to this subset alone. |
| `p.cluster(method, k, seed=0)` | Fit one solution and store it in `p.result`. See shared parameters. |
| `p.consensus(method, k, runs)` | Fit repeatedly, calculate coassignment frequencies and extract stable groups. Store in `p.result`. Starting seed is fixed at `0`, threshold at `0.9`; this wrapper does not expose either option. Repeated hierarchical fits have no initialisation variation. |

Features: `Firing_Rate`, `AP_Threshold`, `AP_Duration`, `mean_Vm`, `SD_Vm`, `FFT_LF`, `FFT_HF`. Clustering removes incomplete/nonfinite rows and standardises features to mean zero and SD one. There is no dedicated project feature-selection method.

`cluster()` and `consensus()` replace `p.result`; save an earlier solution with `r = p.result` before another fit. Evaluation methods below leave it unchanged.

Consensus groups are connected components of pairs meeting the coassignment threshold, so not every pair within a group must meet it.

## NeuronProject: evaluation

### Internal quality and reproducibility

```python
scores = p.evaluate_k_range(method, k_range=range(2, 9), runs=20, seed=0)
```

- `method`: algorithm to evaluate (`"kmeans"` or `"hierarchical"`).
- `k_range`: candidate counts; e.g. `range(2, 20)` evaluates 2–19.
- `runs=20`: fits per candidate count. K-means uses one initialisation per fit; hierarchical uses one fit regardless of this value.
- `seed=0`: first initialisation seed; subsequent runs increment it.
- Returns one dictionary per `k`: silhouette and Calinski–Harabasz (**higher better**), Davies–Bouldin (**lower better**), means/population SDs, and mean pairwise ARI (**higher means more reproducible assignments**). Pairwise ARI is omitted for hierarchical.

### Known-class recovery

```python
recovery = p.evaluate_class_recovery(method, k_range=range(2, 9), runs=20, seed=0)
```

Parameters have the same meanings as above. Returns each run's ARI against `Cell_Type`, plus mean/population SD per `k`. This measures **class recovery**, not between-run reproducibility. Hierarchical returns one ARI with SD zero.

```python
representatives = p.representative_class_recovery_results(recovery, ks=None)
```

- `recovery`: output of `evaluate_class_recovery()` on the same unchanged data/features.
- `ks=None`: all evaluated counts; e.g. `[3, 4]` selects those counts.
- Returns `{k: result}` by refitting the run closest to each `k`'s mean ARI using its saved settings.

### Consensus recovery and statistical comparison

```python
consensus_scores = p.evaluate_consensus_class_recovery(
    method, k_range=range(2, 9), runs=50, seed=0, threshold=0.9, batches=30,
)
```

- `method`: use `"kmeans"`; hierarchical is not supported here.
- `k_range`: candidate cluster counts.
- `runs=50`: constituent fits **per batch, per k**.
- `seed=0`: first seed; batches use nonoverlapping blocks of seeds.
- `threshold=0.9`: minimum pairwise coassignment frequency for a connection. Raising it can split stable groups; lowering it can merge them.
- `batches=30`: consensus solutions per `k`, each with different seeds. `batches=1` disables significance testing.
- Returns a dictionary keyed by `k`: consensus ARI mean/population SD, individual batch scores, differences from constituent-run mean ARI, and one-sided paired t-test results with Holm correction across `k`. Variation concerns initialisations on these same neurons.

## Result summaries and membership

Defined in `cluster_result.py`. Group names are assigned largest first: ordinary `C0`, `C1`, etc.; consensus `G0`, `G1`, etc.

| Call | Behaviour / parameters |
|---|---|
| `r.print_summary(top_n=None, min_size=1)` | Print sizes, class counts, feature means ± sample SD in original units. **Selection parameters apply only to consensus summaries here.** |
| `r.summary()` | No parameters; return ordinary-cluster summary dictionaries. |
| `r.stable_group_summary(top_n=None, min_size=1)` | Return selected consensus-group summary dictionaries. |
| `r.select_groups(top_n=None, min_size=1)` | Return `(name, neuron_indices)` pairs for either solution type. |
| `r.select_stable_groups(top_n=None, min_size=1)` | Return consensus groups as lists of indices into the cleaned result. |
| `r.members(group_id)` | `group_id`: integer ordinary label, e.g. `0` for C0. Return its metadata; not for consensus. |
| `r.score_against_classes()` | No parameters; return ARI against `Cell_Type` using **all** neurons/groups, including singletons. Plot filters do not affect it. |

Useful fields: `matrix` (cleaned original-unit features), `scaled_matrix` (fitting features), `vector_metadata` (aligned metadata), `cluster_labels`, `stable_groups`, `consensus_matrix`, `consensus_labels_runs`, `ari_mean` (between-run agreement).

## UMAP computation

```python
r.compute_umap(n_neighbors=15, min_dist=0.1, seed=0, metric="euclidean")
```

- `n_neighbors=15`: neighbourhood size; smaller emphasises local structure, larger broader structure. Integer from 2 to one less than the neuron count.
- `min_dist=0.1`: permitted point packing; smaller allows tighter packing. Accepted range: 0–1.
- `seed=0`: embedding random seed.
- `metric="euclidean"`: distance measure between feature vectors.
- Returns/stores coordinates in `r.umap_embedding`. Uses fitting features, not labels, and leaves clustering unchanged.

## Metadata summaries and tests

```python
r.metadata_summary(field, kind, top_n=None, min_size=1, cell_types=None)
r.test_metadata_association(field, kind, top_n=None, min_size=1,
                            cell_types=None, resamples=9999, seed=0)
r.print_metadata_summary(field, kind, top_n=None, min_size=1,
                         cell_types=None, test=False, resamples=9999, seed=0)
```

- `field`: metadata key, e.g. `"Cell_Depth"` or `"Cell_Layer"`.
- `kind`: `"numeric"` for numerical summaries/Kruskal–Wallis; `"categorical"` for counts/proportions/chi-square.
- `top_n`, `min_size`, `cell_types`: shared filters. Group selection happens before cell-type filtering.
- `resamples=9999`: Monte Carlo draws for categorical tests with expected counts below five. More improves numerical precision and increases runtime; unused for numeric tests.
- `seed=0`: Monte Carlo random seed.
- `test=False`: print summaries only; `True` also prints the association test.

`metadata_summary()` returns dictionaries; `test_metadata_association()` returns statistics, p-value and effect size; `print_metadata_summary()` prints. Missing values are counted/omitted from calculations. Numeric tests require five valid values per nonempty group. These p-values are not multiplicity-adjusted.

## Figures

Import from `plotting.py`. All parameters appear in the signatures below; shared ones are defined at the top. “Stable group” plotting functions work with ordinary solutions too.

### Evaluation and consensus

```python
plot_k_evaluation(rows, title=None, figsize=None)
plot_class_recovery(rows, title=None, figsize=None, consensus_scores=None)
plot_consensus_matrix(result, threshold=None, order_by_stable_groups=True, title=None)
```

- `plot_k_evaluation`: `rows` is output of `evaluate_k_range()`; plot scores and ±SD bands.
- `plot_class_recovery`: `rows` is output of `evaluate_class_recovery()`; `consensus_scores=None` omits consensus, or pass the consensus evaluation dictionary to overlay its mean/SD and significance stars.
- `plot_consensus_matrix`: `result` must be consensus. `order_by_stable_groups=True` reorders neurons by membership; `False` keeps cleaned order. **`threshold` only adds title text; it does not recompute groups.** No `figsize` parameter.

### Dendrogram

```python
plot_hierarchical_dendrogram(matrix, linkage_method="ward", scale=True,
                            cut_k=None, max_leaves=40, title=None, figsize=None)
```

- `matrix`: feature rows, e.g. `r.matrix`; constructs its own merge tree.
- `linkage_method="ward"`: merge rule. Alternatives include `"complete"`, `"average"`, `"single"`; keep consistent with clustering.
- `scale=True`: standardise features; `False` retains supplied scales.
- `cut_k=None`: no marked cut; integer marks/colours a cut for that count without changing the result.
- `max_leaves=40`: display up to the last 40 subtrees; increase for more detail. Leaf labels indicate neuron counts.

### Feature profiles and distributions

```python
plot_stable_group_profile_heatmap(result, features=None, top_n=None, min_size=1,
    figsize=None, annotate=False, color_scale_cap=None, title=None)
plot_stable_group_ridgelines(result, features=None, top_n=10, min_size=1,
    figsize=None, title=None, bw_adjust=0.9, show_reference=True,
    continuous_style="kde", continuous_bins="auto", max_cols=None,
    histogram_indices=None)
```

Heatmap: colours are `(group mean − population mean) / population SD`, referenced to all cleaned neurons.

- `annotate=False`: `True` writes values in cells.
- `color_scale_cap=None`: automatic range; positive number caps the colour range in population SDs.

Ridgelines: feature distributions in original units.

- `bw_adjust=0.9`: KDE smoothing multiplier; larger makes smoother curves. Unused for histograms.
- `show_reference=True`: show full-population median as a dashed line.
- `continuous_style="kde"`: density curves; `"hist"` uses histograms throughout.
- `continuous_bins="auto"`: histogram binning; accepts a bin count, explicit edges or NumPy binning-rule string.
- `max_cols=None`: all panels in one row; e.g. `3` wraps at three columns.
- `histogram_indices=None`: zero-based panel positions to override as histograms, e.g. `[0, 2]`, following the selected `features` order.

### Class composition and UMAP

```python
plot_cluster_by_class_composition(result, top_n=None, min_size=1,
    normalize="group", figsize=None, title=None)
plot_umap(result, colour_by="class", top_n=None, min_size=1, figsize=None,
    title=None, reference=None, cell_types=None)
```

Composition `normalize`: `"group"` shows class proportions within groups; `"class"` shows the fraction of each class captured (denominator includes omitted groups); `None` shows counts.

UMAP parameters:

- `colour_by="class"`: known classes; `"group"`: fitted groups. Group filters apply to group colouring; omitted groups remain grey.
- `reference=None`: use this result's coordinates. Supply another result to reuse its coordinates by `Cell_Name`, preserving full map limits; it must contain all neurons in the displayed result.
- `cell_types`: hide other classes while preserving coordinates, map limits and group identities.
- Call `compute_umap()` on the coordinate source first. The plotting function never fits UMAP.

### Metadata figures

```python
plot_group_metadata_distribution(result, field, top_n=None, min_size=1,
    cell_types=None, figsize=None, title=None, seed=0)
plot_group_metadata_composition(result, field, top_n=None, min_size=1,
    cell_types=None, normalize="group", figsize=None, title=None)
```

- `field`: numeric metadata key for distribution (boxplots/points); categorical key for composition.
- Distribution `seed=0`: random seed for horizontal point jitter only.
- Composition `normalize="group"`: proportions within groups among valid metadata values; `None`: counts.

### Sankey comparison

```python
plot_stable_group_sankey_chain(results, top_n=10, min_size=1, top_ns=None,
    min_sizes=None, include_other_bin=True, include_excluded_bin=True,
    excluded_labels=None, grey_sink_flows=True, figsize=None, title=None,
    include_known_classes=False, stage_titles=None)
```

- `results`: ordered list of solutions; each later one must contain the same neurons or a subset, matched by `Cell_Name`.
- `top_n`, `min_size`: selection for every result. `top_ns=None`, `min_sizes=None`: optional lists overriding these per result, one entry each; `None` in `top_ns` keeps all groups.
- `include_other_bin=True`: collect omitted groups into Other; `False` omits that bin/its flows.
- `include_excluded_bin=True`: show neurons absent from the next result; `False` omits that bin/its flows.
- `excluded_labels=None`: automatic labels; list supplies one label per transition, including any known-class transition.
- `grey_sink_flows=True`: grey flows entering excluded bins; `False` uses the source-group colour. The current implementation does not apply this toggle to the Other bin.
- `include_known_classes=False`: `True` prepends known classes. Allows a single result vs ground truth; otherwise at least two results are required.
- `stage_titles=None`: automatic titles; list supplies one per result, excluding the optional known-class stage.

Plots return Matplotlib figures/axes; ridgelines have multiple axes, dendrogram additionally returns linkage. Save with:

```python
fig, ax = plot_cluster_by_class_composition(r)
fig.savefig("composition.png", dpi=300, bbox_inches="tight")
```

## Lower-level fitting options

Use `Clusterer` from `clusterer.py` for controls absent from `NeuronProject`:

```python
c = Clusterer(method="kmeans", k=8, scale=True, seed=0, **options)
r = c.fit(matrix, rows=None)
r = c.consensus(matrix, rows=None, runs=50, threshold=0.9)
```

- `method`, `k`, `seed`, `runs`, `threshold`: meanings above. `scale=True` standardises features; `False` retains input scales.
- `matrix`: feature rows; `rows=None`: optional aligned metadata dictionaries. Supply metadata for neuron summaries and class/metadata analyses.
- K-means `options`: `n_init` controls initialisations per fit, retaining the best. Ordinary fitting defaults to `"auto"`; consensus/evaluation defaults to `1` unless explicitly supplied. Example: `Clusterer(method="kmeans", k=3, n_init=10)`.
- Hierarchical `options`: `linkage="ward"` controls the merge rule; alternatives `"complete"`, `"average"`, `"single"`.
- These calls return results directly; they do not assign `p.result`.

## Unfinished leftovers

`r.class_composition()` is a placeholder. `r.stable_group_membership()` still expects sleep metadata. Use summaries/composition plots and `select_groups()` with `vector_metadata` instead.
