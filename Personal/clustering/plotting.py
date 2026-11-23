






def plot_k_evaluation(rows, title=None, figsize=None):
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("No evaluation rows to plot.")

    method = rows[0].get("method", "unknown")
    vector_kind = rows[0].get("vector_kind", "unknown")
    ks = [row["k"] for row in rows]

    if method == "hierarchical":
        metric_specs = [
            {
                "title": "Silhouette",
                "ylabel": "Silhouette",
                "mean_key": "silhouette_mean",
                "std_key": "silhouette_std",
                "color": "#1f77b4",
            },
            {
                "title": "Calinski-Harabasz",
                "ylabel": "Calinski-Harabasz",
                "mean_key": "calinski_harabasz_mean",
                "std_key": "calinski_harabasz_std",
                "color": "#2ca02c",
            },
            {
                "title": "Davies-Bouldin",
                "ylabel": "Davies-Bouldin",
                "mean_key": "davies_bouldin_mean",
                "std_key": "davies_bouldin_std",
                "color": "#d62728",
            },
        ]
    elif method == "kmeans":
        metric_specs = [
            {
                "title": "Silhouette",
                "ylabel": "Silhouette",
                "mean_key": "silhouette_mean",
                "std_key": "silhouette_std",
                "color": "#1f77b4",
            },
            {
                "title": "Calinski-Harabasz",
                "ylabel": "Calinski-Harabasz",
                "mean_key": "calinski_harabasz_mean",
                "std_key": "calinski_harabasz_std",
                "color": "#2ca02c",
            },
            {
                "title": "Davies-Bouldin",
                "ylabel": "Davies-Bouldin",
                "mean_key": "davies_bouldin_mean",
                "std_key": "davies_bouldin_std",
                "color": "#d62728",
            },
            {
                "title": "Mean pairwise ARI",
                "ylabel": "ARI",
                "mean_key": "ari_mean",
                "std_key": "ari_std",
                "color": "#9467bd",
            },
        ]
    elif method == "gmm":
        metric_specs = [
            {
                "title": "Silhouette",
                "ylabel": "Silhouette",
                "mean_key": "silhouette_mean",
                "std_key": "silhouette_std",
                "color": "#1f77b4",
            },
            {
                "title": "Calinski-Harabasz",
                "ylabel": "Calinski-Harabasz",
                "mean_key": "calinski_harabasz_mean",
                "std_key": "calinski_harabasz_std",
                "color": "#2ca02c",
            },
            {
                "title": "Davies-Bouldin",
                "ylabel": "Davies-Bouldin",
                "mean_key": "davies_bouldin_mean",
                "std_key": "davies_bouldin_std",
                "color": "#d62728",
            },
            {
                "title": "Mean pairwise ARI",
                "ylabel": "ARI",
                "mean_key": "ari_mean",
                "std_key": "ari_std",
                "color": "#9467bd",
            },
            {
                "title": "Information criterion",
                "ylabel": "Information criterion",
                "aic_mean_key": "aic_mean",
                "aic_std_key": "aic_std",
                "bic_mean_key": "bic_mean",
                "bic_std_key": "bic_std",
                "aic_color": "#8c564b",
                "bic_color": "#e377c2",
            },
        ]
    else:
        raise ValueError(f"Unsupported method for k-evaluation plot: {method}")

    n_panels = len(metric_specs)
    if method == "hierarchical":
        if figsize is None:
            figsize = (14.4, 4.2)
        fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
        axes = list(axes.ravel())
    else:
        if figsize is None:
            figsize = (9.6, 8.4)
        fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)
        axes = list(axes.ravel())

    for ax, spec in zip(axes, metric_specs):
        ax.set_title(spec["title"])
        ax.set_xlabel("k")
        ax.set_ylabel(spec["ylabel"])
        ax.set_xticks(ks)
        ax.grid(axis="y", alpha=0.25)

        if "mean_key" in spec:
            means = [row.get(spec["mean_key"]) for row in rows]
            ax.plot(
                ks,
                means,
                color=spec["color"],
                marker="o",
                linewidth=2,
            )

            std_key = spec.get("std_key")
            if std_key is not None:
                stds = [row.get(std_key) for row in rows]
                lower = []
                upper = []
                fill_ks = []
                for k, mean_value, std_value in zip(ks, means, stds):
                    if mean_value is None or std_value is None:
                        continue
                    fill_ks.append(k)
                    lower.append(mean_value - std_value)
                    upper.append(mean_value + std_value)

                if fill_ks:
                    ax.fill_between(
                        fill_ks,
                        lower,
                        upper,
                        color=spec["color"],
                        alpha=0.20,
                    )
        else:
            aic_means = [row.get(spec["aic_mean_key"]) for row in rows]
            aic_stds = [row.get(spec["aic_std_key"]) for row in rows]
            bic_means = [row.get(spec["bic_mean_key"]) for row in rows]
            bic_stds = [row.get(spec["bic_std_key"]) for row in rows]

            ax.plot(
                ks,
                aic_means,
                color=spec["aic_color"],
                marker="o",
                linewidth=2,
                label="AIC",
            )
            ax.plot(
                ks,
                bic_means,
                color=spec["bic_color"],
                marker="o",
                linewidth=2,
                label="BIC",
            )

            aic_fill_ks = []
            aic_lower = []
            aic_upper = []
            for k, mean_value, std_value in zip(ks, aic_means, aic_stds):
                if mean_value is None or std_value is None:
                    continue
                aic_fill_ks.append(k)
                aic_lower.append(mean_value - std_value)
                aic_upper.append(mean_value + std_value)

            if aic_fill_ks:
                ax.fill_between(
                    aic_fill_ks,
                    aic_lower,
                    aic_upper,
                    color=spec["aic_color"],
                    alpha=0.20,
                )

            bic_fill_ks = []
            bic_lower = []
            bic_upper = []
            for k, mean_value, std_value in zip(ks, bic_means, bic_stds):
                if mean_value is None or std_value is None:
                    continue
                bic_fill_ks.append(k)
                bic_lower.append(mean_value - std_value)
                bic_upper.append(mean_value + std_value)

            if bic_fill_ks:
                ax.fill_between(
                    bic_fill_ks,
                    bic_lower,
                    bic_upper,
                    color=spec["bic_color"],
                    alpha=0.20,
                )

            ax.legend(loc="best")

    # TODO: change these
    if title is None:

        if vector_kind == "objective":
            title = f"K evaluation: {method} on objective data"
        elif vector_kind == "with_diary":
            title = f"K evaluation: {method} on objective and diary data"
        else:
            title = f"K evaluation: {method} on ({vector_kind})"
    fig.suptitle(title)

    return fig, axes




def plot_class_recovery(rows, title=None, figsize=None, consensus_scores=None):
    """Plot mean ARI against known classes, with ±SD shading across runs.

    Takes the dictionaries returned by evaluate_class_recovery(). Styling
    matches plot_k_evaluation(); this is not pairwise agreement between runs.
    consensus_scores maps k to seed-batch statistics (or a legacy single ARI).
    Stars mark one-sided paired t-test p < 0.05 after Holm correction across k;
    the test compares consensus with the mean of its own constituent runs.
    """
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("No class-recovery evaluation rows to plot.")

    method = rows[0].get("method", "unknown")
    ks = [row["k"] for row in rows]
    means = [row["class_ari_mean"] for row in rows]
    stds = [row["class_ari_std"] for row in rows]
    colour = "#9467bd"

    fig, ax = plt.subplots(
        figsize=figsize or (4.8, 4.2), constrained_layout=True,
    )
    ax.set_title("ARI against known cell classes")
    ax.set_xlabel("k")
    ax.set_ylabel("ARI")
    ax.set_xticks(ks)
    ax.grid(axis="y", alpha=0.25)
    ax.plot(ks, means, color=colour, marker="o", linewidth=2,
            label="Individual runs (mean ± SD)")

    fill_ks, lower, upper = [], [], []
    for k, mean, std in zip(ks, means, stds):
        if mean is None or std is None:
            continue
        fill_ks.append(k)
        lower.append(mean - std)
        upper.append(mean + std)
    if fill_ks:
        ax.fill_between(fill_ks, lower, upper, color=colour, alpha=0.20)

    if consensus_scores:
        consensus_ks = sorted(consensus_scores)
        values = [consensus_scores[k] for k in consensus_ks]
        consensus_means = [v["consensus_ari_mean"] if isinstance(v, dict) else v for v in values]
        consensus_stds = [v["consensus_ari_std"] if isinstance(v, dict) else 0 for v in values]
        batched = any(isinstance(v, dict) and v["batches"] > 1 for v in values)
        ax.plot(consensus_ks, consensus_means,
                color="#1f77b4", marker="s", linewidth=2,
                label="Consensus (mean ± SD)" if batched else "Consensus stable groups")
        if batched:
            ax.fill_between(
                consensus_ks,
                [m - s for m, s in zip(consensus_means, consensus_stds)],
                [m + s for m, s in zip(consensus_means, consensus_stds)],
                color="#1f77b4", alpha=0.20,
            )
            for k, mean, std, value in zip(consensus_ks, consensus_means, consensus_stds, values):
                if isinstance(value, dict) and value["significant"]:
                    ax.annotate("*", (k, mean + std), xytext=(0, 4),
                                textcoords="offset points", ha="center", color="#1f77b4")
            ax.text(0.02, 0.02, "* Paired p < 0.05 (Holm-adjusted)",
                    transform=ax.transAxes, fontsize=8)
        ax.legend(loc="best")

    fig.suptitle(title if title is not None else f"Class recovery: {method}")
    return fig, ax


def plot_consensus_matrix(result, threshold=None, order_by_stable_groups=True, title=None):
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    if result is None or result.consensus_matrix is None:
        raise ValueError("Run project.consensus(...) first.")

    matrix = result.consensus_matrix
    if order_by_stable_groups and result.stable_groups:
        order = [index for group in result.stable_groups for index in group]
        matrix = matrix[np.ix_(order, order)]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_box_aspect(1)
    ax.set_facecolor("#f7f7f7")

    cmap = sns.blend_palette(
        ["#24152f", "#1b4f8a", "#096270", "#2ca02c", "#e5cf5b"],
        as_cmap=True,
    )


    image = ax.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    colorbar = fig.colorbar(image, ax=ax, label="P(same cluster)", fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)
    base_title = "Consensus matrix ordered by stable groups"
    if title is None:

        if threshold:
            ax.set_title(base_title+f": Threshold = {threshold:.1f}")
        else:
            ax.set_title("Consensus matrix ordered by stable groups")
    else:
        ax.set_title(title)

    ax.set_xlabel("Neuron j")
    ax.set_ylabel("Neuron i")
    ax.tick_params(length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")
    plt.tight_layout()
    plt.show()
    return fig, ax




def plot_hierarchical_dendrogram(
    matrix,
    linkage_method="ward",
    scale=True,
    cut_k=None,
    max_leaves=40,
    title=None,
    figsize=None,
):
    """Plot the sleep-project merge tree for complete neuron feature vectors.

    Uses the same Ward/scaling defaults as hierarchical clustering. Leaf labels
    show neuron counts in each displayed subtree; returns (figure, axes, linkage).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
    from sklearn.preprocessing import StandardScaler
    from clustering_helper_functions import clean_numeric_rows

    clean_matrix, _, _ = clean_numeric_rows(matrix)
    n = len(clean_matrix)
    if n < 2:
        raise ValueError("Need at least two complete vectors to draw a dendrogram.")

    x = np.asarray(clean_matrix, dtype=float)
    if scale:
        x = StandardScaler().fit_transform(x)

    # Build the full hierarchical merge tree.
    Z = linkage(x, method=linkage_method)

    cut_height = None
    if cut_k is not None:
        if not (2 <= cut_k <= n):
            raise ValueError(f"cut_k must be between 2 and {n}.")

        # Place the cut between merge heights rather than directly on a branch.
        upper = Z[n - cut_k, 2]                 # merge that would reduce k to k-1
        lower = 0.0 if cut_k == n else Z[n - cut_k - 1, 2]
        cut_height = 0.5 * (lower + upper)

    fig, ax = plt.subplots(figsize=figsize or (12, 6))

    project_palette = [
        "#1f77b4",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#ff7f0e",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    trunk_color = "#6f6f6f"
    link_color_func = None

    if cut_k is not None:
        cut_labels = [int(label) for label in fcluster(Z, t=cut_k, criterion="maxclust")]
        cluster_sizes = {}
        for label in cut_labels:
            cluster_sizes[label] = cluster_sizes.get(label, 0) + 1

        ordered_cluster_labels = [
            label
            for label, _size in sorted(
                cluster_sizes.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ]
        cluster_color_by_label = {
            label: project_palette[index % len(project_palette)]
            for index, label in enumerate(ordered_cluster_labels)
        }

        subtree_cluster_cache = {}

        def subtree_cluster_label(node_id):
            node_id = int(node_id)
            cached = subtree_cluster_cache.get(node_id)
            if cached is not None or node_id in subtree_cluster_cache:
                return cached

            if node_id < n:
                label = cut_labels[node_id]
            else:
                row_index = node_id - n
                left_child = int(Z[row_index, 0])
                right_child = int(Z[row_index, 1])
                left_label = subtree_cluster_label(left_child)
                right_label = subtree_cluster_label(right_child)
                label = left_label if left_label is not None and left_label == right_label else None

            subtree_cluster_cache[node_id] = label
            return label

        def link_color_func(node_id):
            cluster_label = subtree_cluster_label(node_id)
            if cluster_label is None:
                return trunk_color
            return cluster_color_by_label.get(cluster_label, trunk_color)

    d = dendrogram(
        Z,
        ax=ax,
        orientation="top",
        truncate_mode="lastp",
        p=max_leaves,
        show_contracted=True,
        leaf_rotation=90,
        leaf_font_size=8,
        distance_sort="ascending",
        color_threshold=cut_height if cut_height is not None else None,
        above_threshold_color=trunk_color,
        link_color_func=link_color_func,
    )

    # Replace the default mixed labels with consistent subtree-size labels.
    # Singleton original observations become (1), while collapsed internal
    # nodes become (size of subtree).
    labels = []
    for leaf_id in d["leaves"]:
        if leaf_id < n:
            labels.append("1")
        else:
            labels.append(f"{int(Z[leaf_id - n, 3])}")

    ax.set_xticklabels(labels, rotation=90)

    if cut_height is not None:
        ax.axhline(
            cut_height,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label=f"Cut for k = {cut_k}",
        )
        ax.legend(loc="upper right")

    ax.set_title(title if title is not None else f"Hierarchical clustering dendrogram using {linkage_method}")
    ax.set_xlabel("Neurons per displayed subtree")
    ax.set_ylabel("Merge distance")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.show()
    return fig, ax, Z


_NEURON_FEATURE_LABELS = {
    "Firing_Rate": "Firing rate (Hz)",
    "AP_Threshold": "AP threshold (mV)",
    "AP_Duration": "AP duration (ms)",
    "mean_Vm": "Mean Vm (mV)",
    "SD_Vm": "Vm SD (mV)",
    "FFT_LF": "FFT amplitude, 1–10 Hz (mV)",
    "FFT_HF": "FFT amplitude, 30–90 Hz (mV)",
    "Delta_Vm": "Whisking-onset change in Vm (mV)",
    "Delta_Firing_Rate": "Whisking-onset change in firing rate (Hz)",
}


def _selected_neuron_groups(result, top_n=None, min_size=1):
    """Select cleaned-row indices without changing the clustering result."""
    if result is None:
        raise ValueError("Run clustering or consensus first.")
    return result.select_groups(top_n, min_size)


def plot_group_metadata_distribution(
    result, field, top_n=None, min_size=1, cell_types=None,
    figsize=None, title=None, seed=0,
):
    """Boxplots and individual valid numeric metadata values for named groups."""
    import matplotlib.pyplot as plt
    import numpy as np

    summary = result.metadata_summary(field, "numeric", top_n, min_size, cell_types)
    groups = summary["groups"]
    populated = [(i, group) for i, group in enumerate(groups) if group["valid"]]
    if not populated:
        raise ValueError("No valid numeric metadata in the selected groups.")
    palette = [
        "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#ff7f0e", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    if len(groups) > len(palette):
        import seaborn as sns
        palette += sns.color_palette("husl", n_colors=len(groups) - len(palette))
    ordinary_names = [group["group"] for group in groups if group["group"] != "Noise"]
    colours = {name: palette[i] for i, name in enumerate(ordinary_names)}
    fig, ax = plt.subplots(figsize=figsize or (max(6, 0.8 * len(groups)), 4.8), constrained_layout=True)
    boxes = ax.boxplot([group["values"] for _, group in populated],
                       positions=[i for i, _ in populated], widths=0.55,
                       patch_artist=True, showfliers=False, manage_ticks=False)
    rng = np.random.default_rng(seed)
    for box, (i, group) in zip(boxes["boxes"], populated):
        colour = colours.get(group["group"], "#bdbdbd")
        box.set_facecolor(colour)
        box.set_alpha(0.3)
        ax.scatter(i + rng.uniform(-0.16, 0.16, group["valid"]), group["values"],
                   s=20, color=colour, alpha=0.7, edgecolors="white", linewidths=0.3)
    ax.set_xticks(range(len(groups)), [f"{g['group']}\n(n={g['valid']})" for g in groups])
    ax.set_xlabel("Group")
    ax.set_ylabel(field)
    ax.set_title(title or f"{field} by group")
    ax.grid(axis="y", alpha=0.2)
    return fig, ax


def plot_group_metadata_composition(
    result, field, top_n=None, min_size=1, cell_types=None,
    normalize="group", figsize=None, title=None,
):
    """Categorical metadata counts/proportions among valid values per group."""
    import matplotlib.pyplot as plt
    import numpy as np

    if normalize not in (None, "group"):
        raise ValueError("normalize must be None or 'group'.")
    summary = result.metadata_summary(field, "categorical", top_n, min_size, cell_types)
    groups = summary["groups"]
    categories = sorted({category for group in groups for category in group["counts"]})
    if not categories:
        raise ValueError("No valid categorical metadata in the selected groups.")
    counts = np.asarray([[g["counts"].get(category, 0) for category in categories] for g in groups])
    values = counts.astype(float)
    if normalize == "group":
        denominator = counts.sum(axis=1, keepdims=True)
        values = np.divide(values, denominator, out=np.zeros_like(values), where=denominator > 0)
    fig, ax = plt.subplots(figsize=figsize or (max(5, len(categories)), max(3, 0.65 * len(groups) + 2)),
                           constrained_layout=True)
    image = ax.imshow(values, cmap="Blues", aspect="auto", vmin=0,
                      vmax=1 if normalize else max(1, int(counts.max())))
    ax.set_xticks(range(len(categories)), categories)
    ax.set_yticks(range(len(groups)), [f"{g['group']} (n={g['valid']})" for g in groups])
    ax.set_xlabel(field)
    ax.set_ylabel("Group")
    ax.set_title(title or f"Group composition by {field}")
    for i in range(len(groups)):
        for j in range(len(categories)):
            label = str(counts[i, j])
            if normalize:
                label += f"\n({values[i, j]:.0%})" if groups[i]["valid"] else "\n(-)"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if values[i, j] > image.norm.vmax * 0.55 else "black")
    fig.colorbar(image, ax=ax, label="Proportion of valid values" if normalize else "Neuron count")
    return fig, ax


def plot_umap(
    result, colour_by="class", top_n=None, min_size=1, figsize=None, title=None,
    reference=None, cell_types=None,
):
    """Colour stored UMAP coordinates by known classes or discovered groups.

    Never fits UMAP. Group selection/naming matches the other group plots;
    filtered-out neurons and noise remain visible in grey.
    With reference, match neurons by Cell_Name and use its stored coordinates
    and full-map axis limits, while retaining result's classes/group labels.
    cell_types hides other cell classes without changing group names, colours
    or map limits. Legend counts describe the neurons actually displayed.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    source = result if reference is None else reference
    if result is None:
        raise ValueError("A clustering result is required.")
    if getattr(source, "umap_embedding", None) is None:
        target = "result" if reference is None else "reference"
        raise ValueError(f"Call {target}.compute_umap() before plotting.")
    if colour_by not in ("class", "group"):
        raise ValueError("colour_by must be 'class' or 'group'.")
    coordinates = np.asarray(source.umap_embedding)
    n = len(result.matrix)
    if coordinates.shape != (len(source.matrix), 2) or not np.isfinite(coordinates).all():
        raise ValueError("Stored UMAP coordinates must align with the result rows.")
    if len(result.vector_metadata) != n:
        raise ValueError("Neuron metadata must align with the result rows.")
    visible = None
    if cell_types is not None:
        requested = {cell_types} if isinstance(cell_types, str) else set(cell_types)
        classes = [row.get("Cell_Type", "Unknown") for row in result.vector_metadata]
        unknown = requested - set(classes)
        if unknown:
            raise ValueError(f"Unknown cell types: {sorted(unknown)}.")
        visible = [cell_type in requested for cell_type in classes]
        if not any(visible):
            raise ValueError("No neurons match the requested cell types.")
    if reference is not None:
        if len(reference.vector_metadata) != len(reference.matrix):
            raise ValueError("Reference metadata must align with its feature rows.")
        result_ids = [row.get("Cell_Name") for row in result.vector_metadata]
        reference_ids = [row.get("Cell_Name") for row in reference.vector_metadata]
        for ids in (result_ids, reference_ids):
            if any(name is None for name in ids) or len(set(ids)) != len(ids):
                raise ValueError("Reference matching requires unique Cell_Name values in both results.")
        reference_positions = {name: i for i, name in enumerate(reference_ids)}
        missing = [name for name in result_ids if name not in reference_positions]
        if missing:
            raise ValueError(f"Result neurons are missing from the reference: {missing[:3]}.")
        reference_coordinates = coordinates
        coordinates = coordinates[[reference_positions[name] for name in result_ids]]

    palette = [
        "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#ff7f0e", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    if colour_by == "class":
        classes = [row.get("Cell_Type", "Unknown") for row in result.vector_metadata]
        names = [name for name in ("EXC", "PV", "VIP", "SST") if name in classes]
        names += sorted(set(classes) - set(names))
        colours = {"EXC": "black", "PV": "red", "VIP": "blue", "SST": "orange"}
        groups = [(name, [i for i, value in enumerate(classes) if value == name],
                   colours.get(name, "#7f7f7f")) for name in names]
    else:
        selected = _selected_neuron_groups(result, top_n, min_size)
        ordinary = [(name, members) for name, members in selected if name != "Noise"]
        if len(ordinary) > len(palette):
            import seaborn as sns
            palette += sns.color_palette("husl", n_colors=len(ordinary) - len(palette))
        groups = [(name, members, palette[i]) for i, (name, members) in enumerate(ordinary)]
        shown = {i for _, members in selected for i in members}
        omitted = [i for i in range(n) if i not in shown]
        grey_groups = [(name, members, "#bdbdbd") for name, members in selected if name == "Noise"]
        if omitted:
            grey_groups.append(("Not shown", omitted, "#bdbdbd"))
        groups = grey_groups + groups

    fig, ax = plt.subplots(figsize=figsize or (6.5, 5.5), constrained_layout=True)
    for name, members, colour in groups:
        if visible is not None:
            members = [i for i in members if visible[i]]
            if not members:
                continue
        ax.scatter(coordinates[members, 0], coordinates[members, 1],
                   c=[colour], s=36, alpha=0.85, edgecolors="white", linewidths=0.3,
                   label=f"{name} (n={len(members)})")
    if reference is not None or visible is not None:
        # Preserve the full map extent while drawing only the selected neurons.
        ax.update_datalim(reference_coordinates if reference is not None else coordinates)
        ax.autoscale_view()
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title or ("UMAP by known cell class" if colour_by == "class" else "UMAP by group"))
    ax.legend(loc="best", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return fig, ax


def _neuron_feature_columns(result, features=None):
    """Resolve matrix columns; the default layout matches the Part 1 adapter."""
    names = result.vector_field_names
    if names is None:
        names = [
            "Firing_Rate", "AP_Threshold", "AP_Duration", "mean_Vm",
            "SD_Vm", "FFT_LF", "FFT_HF",
        ]
    if len(names) != len(result.matrix[0]):
        raise ValueError("Set result.vector_field_names to match the matrix columns.")
    requested = list(names) if features is None else list(features)
    if not requested or any(name not in names for name in requested):
        raise ValueError(f"Select at least one feature from {list(names)}.")
    return [(name, names.index(name)) for name in requested]


def plot_stable_group_profile_heatmap(
    result, features=None, top_n=None, min_size=1, figsize=None,
    annotate=False, color_scale_cap=None, title=None,
):
    """Plot group means relative to the entire cleaned population, as in SleepProject.

    Colour = (group mean - overall mean) / overall population SD. Filtering
    groups does not change that reference. Constant features are shown as zero.
    Accepts either single-run clusters or consensus stable groups.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    groups = _selected_neuron_groups(result, top_n, min_size)
    columns = _neuron_feature_columns(result, features)
    x = np.asarray(result.matrix, dtype=float)[:, [index for _, index in columns]]
    overall_mean, overall_sd = x.mean(axis=0), x.std(axis=0)
    values = np.asarray([
        np.divide(x[members].mean(axis=0) - overall_mean, overall_sd,
                  out=np.zeros_like(overall_mean), where=overall_sd > 0)
        for _, members in groups
    ])
    if color_scale_cap is not None and color_scale_cap <= 0:
        raise ValueError("color_scale_cap must be positive.")
    limit = max(float(np.abs(values).max()), 1e-12)
    if color_scale_cap is not None:
        limit = min(limit, color_scale_cap)
    fig, ax = plt.subplots(
        figsize=figsize or (max(7, 1.2 * len(columns)), max(3, 0.6 * len(groups) + 2)),
        constrained_layout=True,
    )
    image = ax.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(columns)),
                   [_NEURON_FEATURE_LABELS.get(name, name) for name, _ in columns],
                   rotation=35, ha="right")
    ax.set_yticks(range(len(groups)), [f"{name} (n={len(members)})" for name, members in groups])
    ax.set_title(title or "Group feature profiles")
    if annotate:
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="white" if abs(value) > limit * 0.55 else "black")
    extend = "both" if np.abs(values).max() > limit else "neither"
    fig.colorbar(image, ax=ax, label="Group mean − overall mean (overall SDs)", extend=extend)
    return fig, ax


def plot_stable_group_ridgelines(
    result, features=None, top_n=10, min_size=1, figsize=None, title=None,
    bw_adjust=0.9, show_reference=True, continuous_style="kde",
    continuous_bins="auto", max_cols=None, histogram_indices=None,
):
    """Show per-group feature distributions in original units.

    Dashed lines mark the median of the entire cleaned population. Curves use
    a common density-height scale within each feature panel. Singleton/constant
    groups are drawn as vertical marks instead of estimating a density.
    histogram_indices selects zero-based panel positions to render as histograms,
    in the order of features when supplied. Other panels use continuous_style.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from scipy.stats import gaussian_kde

    groups = _selected_neuron_groups(result, top_n, min_size)
    columns = _neuron_feature_columns(result, features)
    if continuous_style not in ("kde", "hist") or bw_adjust <= 0 or (max_cols is not None and max_cols < 1):
        raise ValueError("Use 'kde' or 'hist', positive bw_adjust, and max_cols >= 1.")
    histogram_indices = [] if histogram_indices is None else list(histogram_indices)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool)
           or i < 0 or i >= len(columns) for i in histogram_indices):
        raise ValueError(f"histogram_indices must contain panel indices from 0 to {len(columns) - 1}.")
    histogram_indices = set(histogram_indices)
    x = np.asarray(result.matrix, dtype=float)
    ncols = len(columns) if max_cols is None else min(max_cols, len(columns))
    nrows = (len(columns) + ncols - 1) // ncols
    n_groups = len(groups)
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False, constrained_layout=False,
        figsize=figsize or (max(6, 4.2 * ncols), max(4.8, 0.62 * n_groups + 2) * nrows),
    )
    # Preserve the sleep project's group palette, extending it rather than
    # reusing colours when more than ten groups are displayed.
    palette = [
        "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#ff7f0e", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    if n_groups > len(palette):
        palette += sns.color_palette("husl", n_colors=n_groups - len(palette))
    positions = list(reversed(range(n_groups)))
    group_labels = [f"{label} (n={len(members)})" for label, members in groups]
    max_label_length = max(len(label) for label in group_labels)
    left_margin = min(0.38, max(0.19, 0.12 + 0.006 * max_label_length))
    ridge_height = 0.85

    for axis_index, (ax, (name, index)) in enumerate(zip(axes.flat, columns)):
        panel_style = "hist" if axis_index in histogram_indices else continuous_style
        group_values = [x[members, index] for _, members in groups]
        selected_values = np.concatenate(group_values)
        lo, hi = float(selected_values.min()), float(selected_values.max())
        padding = 0.08 * (hi - lo) if hi > lo else max(abs(lo) * 0.08, 0.1)
        grid = np.linspace(lo - padding, hi + padding, 256)
        if name in ("Firing_Rate", "AP_Duration", "SD_Vm", "FFT_LF", "FFT_HF"):
            grid = np.linspace(max(0, lo - padding), hi + padding, 256)
        edges = np.histogram_bin_edges(selected_values, bins=continuous_bins)
        profiles = []
        for values in group_values:
            if panel_style == "hist":
                # Like the original, show probability per common bin, not density.
                counts, _ = np.histogram(values, bins=edges)
                profiles.append(counts.astype(float) / len(values))
            elif len(values) < 2 or np.ptp(values) == 0:
                profiles.append(None)
            else:
                try:
                    kde = gaussian_kde(
                        values, bw_method=lambda kde_obj: kde_obj.scotts_factor() * bw_adjust,
                    )
                    profiles.append(kde(grid))
                except (ValueError, np.linalg.LinAlgError):
                    # Singular or otherwise unsuitable samples get the same
                    # small marker as singleton/constant groups.
                    profiles.append(None)
        peak = max((float(profile.max()) for profile in profiles if profile is not None), default=1)
        if peak == 0:
            peak = 1

        if show_reference:
            ax.axvline(np.median(x[:, index]), color="#4a4a4a",
                       linestyle=(0, (3, 3)), linewidth=1, alpha=0.85, zorder=0)
        ax.set_facecolor("#f7f7f7")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4e4e4", linewidth=0.8)

        for i, (values, profile) in enumerate(zip(group_values, profiles)):
            baseline = positions[i]
            colour = palette[i]
            xmin, xmax = (edges[0], edges[-1]) if panel_style == "hist" else (grid[0], grid[-1])
            ax.hlines(baseline, xmin, xmax, color="#ebebeb", linewidth=0.8, zorder=1)
            if profile is None:
                marker_y = baseline + ridge_height * 0.35
                ax.vlines(values[0], baseline, marker_y, color=colour, linewidth=1.8, zorder=3)
                ax.scatter([values[0]], [marker_y], s=28, color=colour,
                           edgecolor="white", linewidth=0.6, zorder=4)
            elif panel_style == "hist":
                heights = baseline + np.append(profile / peak * ridge_height,
                                                profile[-1] / peak * ridge_height)
                ax.fill_between(edges, baseline, heights, step="post", color=colour,
                                alpha=0.55, linewidth=0, zorder=2)
                ax.step(edges, heights, where="post", color=colour, linewidth=1.6, zorder=3)
            else:
                heights = baseline + ridge_height * profile / peak
                ax.fill_between(grid, baseline, heights, color=colour, alpha=0.55,
                                linewidth=0, zorder=2)
                ax.plot(grid, heights, color=colour, linewidth=1.6, zorder=3)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.5, n_groups - 1 + ridge_height + 0.4)
        ax.set_title(_NEURON_FEATURE_LABELS.get(name, name), pad=10)
        ax.set_xlabel("")
        ax.set_yticks(positions)
        ax.tick_params(axis="y", length=0)
        if axis_index % ncols == 0:
            ax.set_yticklabels(group_labels)
            ax.tick_params(axis="y", labelleft=True, pad=8)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", labelleft=False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    if title is None:
        kind = "Stable group" if result.consensus_matrix is not None else "Cluster"
        title = f"{kind} feature distributions: {result.method}"
        if show_reference:
            title += " (dashed: overall median)"
    fig.suptitle(title, x=(left_margin + 0.995) / 2,
                 y=0.99 if nrows > 1 else 0.98, fontsize=16)
    fig.subplots_adjust(left=left_margin, right=0.995, bottom=0.12,
                        top=0.91 if nrows > 1 else 0.85,
                        wspace=0.06, hspace=0.22 if nrows > 1 else 0)
    if nrows == 1 and ncols == 1:
        returned_axes = axes.flat[0]
    elif nrows == 1:
        returned_axes = axes.ravel()[:len(columns)]
    else:
        returned_axes = axes
    plt.show()
    return fig, returned_axes


def plot_cluster_by_class_composition(
    result, top_n=None, min_size=1, normalize="group", figsize=None, title=None,
):
    """Compare groups with known classes using counts or proportions.

    normalize='group': class proportions within each displayed group.
    normalize='class': fraction of each class assigned to each displayed group,
    using all cleaned neurons as the denominator, including omitted groups.
    normalize=None: raw counts. Annotations always include neuron counts.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    groups = _selected_neuron_groups(result, top_n, min_size)
    if normalize not in (None, "group", "class"):
        raise ValueError("normalize must be None, 'group', or 'class'.")
    if len(result.vector_metadata) != len(result.matrix):
        raise ValueError("Neuron metadata must be aligned to the matrix.")
    classes = [row.get("Cell_Type", "Unknown") for row in result.vector_metadata]
    class_names = ["EXC", "PV", "VIP", "SST"]
    class_names += sorted(set(classes) - set(class_names))
    counts = np.asarray([
        [sum(classes[i] == cell_type for i in members) for cell_type in class_names]
        for _, members in groups
    ])
    values = counts.astype(float)
    if normalize is not None:
        denominator = (counts.sum(axis=1, keepdims=True) if normalize == "group"
                       else np.asarray([classes.count(name) for name in class_names]))
        values = np.divide(values, denominator, out=np.zeros_like(values), where=denominator > 0)
    fig, ax = plt.subplots(
        figsize=figsize or (6.5, max(3, 0.65 * len(groups) + 2)), constrained_layout=True,
    )
    image = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0,
                      vmax=1 if normalize is not None else max(1, int(counts.max())))
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(groups)), [f"{name} (n={len(members)})" for name, members in groups])
    ax.set_xlabel("Known cell class")
    ax.set_ylabel("Group")
    ax.set_title(title or "Group composition by known cell class")
    for i in range(len(groups)):
        for j in range(len(class_names)):
            text = str(counts[i, j])
            if normalize is not None:
                text += f"\n({values[i, j]:.0%})"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if values[i, j] > image.norm.vmax * 0.55 else "black")
    label = {None: "Neuron count", "group": "Proportion within group",
             "class": "Proportion of all neurons in class"}[normalize]
    fig.colorbar(image, ax=ax, label=label)
    return fig, ax


def _neuron_sankey_stage(result, top_n=None, min_size=1, known_classes=False):
    """Adapt cleaned neuron memberships to the old Sankey node structure."""
    if result is None or len(result.vector_metadata) != len(result.matrix):
        raise ValueError("A result with aligned neuron metadata is required.")
    neuron_ids = [row.get("Cell_Name") for row in result.vector_metadata]
    if any(neuron_id is None for neuron_id in neuron_ids):
        raise ValueError("Each neuron must have a Cell_Name for matching results.")
    if len(set(neuron_ids)) != len(neuron_ids):
        raise ValueError("Cell_Name must be unique within each result.")

    if known_classes:
        classes = [row.get("Cell_Type") for row in result.vector_metadata]
        if any(cell_type is None for cell_type in classes):
            raise ValueError("Each neuron must have a Cell_Type for the known-class stage.")
        order = [name for name in ("EXC", "PV", "VIP", "SST") if name in classes]
        order += sorted(set(classes) - set(order))
        groups = [(name, [i for i, value in enumerate(classes) if value == name]) for name in order]
        kind, title = "known_class", "Known cell classes"
    else:
        groups = _selected_neuron_groups(result, top_n, min_size)
        kind = "stable_group"
        if result.consensus_matrix is not None:
            title = f"{result.method}: consensus stable groups"
        else:
            title = f"{result.method}: k={len(set(result.cluster_labels))}"

    nodes, membership = [], {}
    for group_index, (label, members) in enumerate(groups):
        node_id = f"g{group_index}"
        nodes.append({"id": node_id, "kind": kind, "group_index": group_index,
                      "label": label, "count": len(members), "full_count": len(members)})
        for index in members:
            membership[neuron_ids[index]] = node_id
    return {"nodes": nodes, "membership": membership, "neuron_ids": neuron_ids, "title": title}


def _neuron_sankey_pair_data(left, right, include_other_bin=True, include_excluded_bin=True):
    """Count neuron-level flows, preserving the old 'Not shown'/excluded bins."""
    left_ids, right_ids = set(left["neuron_ids"]), set(right["neuron_ids"])
    if right_ids - left_ids:
        raise ValueError("Each later result must contain the same neurons or a subset of the preceding result.")
    counts, left_counts, right_counts = {}, {}, {}
    for neuron_id in left["neuron_ids"]:
        source = left["membership"].get(neuron_id, "other" if include_other_bin else None)
        if neuron_id not in right_ids:
            target = "excluded" if include_excluded_bin else None
        else:
            target = right["membership"].get(neuron_id, "other" if include_other_bin else None)
        if source is None or target is None:
            continue
        counts[source, target] = counts.get((source, target), 0) + 1
        left_counts[source] = left_counts.get(source, 0) + 1
        right_counts[target] = right_counts.get(target, 0) + 1

    left_nodes = [{**node, "count": left_counts[node["id"]]} for node in left["nodes"] if left_counts.get(node["id"], 0)]
    right_nodes = [{**node, "count": right_counts[node["id"]]} for node in right["nodes"] if right_counts.get(node["id"], 0)]
    for nodes, totals in [(left_nodes, left_counts), (right_nodes, right_counts)]:
        for kind in ("other", "excluded"):
            if totals.get(kind, 0):
                nodes.append({"id": kind, "kind": kind, "group_index": None,
                              "count": totals[kind], "full_count": totals[kind]})
    left_order = {node["id"]: i for i, node in enumerate(left_nodes)}
    right_order = {node["id"]: i for i, node in enumerate(right_nodes)}
    flows = [(source, target, count) for (source, target), count in sorted(
        counts.items(), key=lambda item: (left_order[item[0][0]], right_order[item[0][1]])
    )]
    return {"left_nodes": left_nodes, "right_nodes": right_nodes, "flows": flows,
            "excluded_n": right_counts.get("excluded", 0),
            "total_flow_n": sum(counts.values())}


def plot_stable_group_sankey_chain(
    results,
    top_n=10,
    min_size=1,
    top_ns=None,
    min_sizes=None,
    include_other_bin=True,
    include_excluded_bin=True,
    excluded_labels=None,
    grey_sink_flows=True,
    figsize=None,
    title=None,
    include_known_classes=False,
    stage_titles=None,
):
    """Compare neuron groupings using the original sleep-project Sankey renderer.

    results contains ClusterResults (single-run or consensus). Optionally prepend
    the known cell classes. top_ns, min_sizes and stage_titles refer to results,
    excluding that optional known-class stage. Neurons are matched by Cell_Name;
    later results must contain the same neurons or a subset of the preceding one.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import textwrap
    from matplotlib.colors import to_rgba
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path

    results = list(results)
    if not results or (len(results) < 2 and not include_known_classes):
        raise ValueError("Supply two results, or one result with include_known_classes=True.")
    if top_ns is None:
        top_ns = [top_n] * len(results)
    if min_sizes is None:
        min_sizes = [min_size] * len(results)
    if len(top_ns) != len(results) or len(min_sizes) != len(results):
        raise ValueError("top_ns and min_sizes must match the number of results.")
    if stage_titles is not None and len(stage_titles) != len(results):
        raise ValueError("stage_titles must match the number of results.")

    stages = [
        _neuron_sankey_stage(result, limit, minimum)
        for result, limit, minimum in zip(results, top_ns, min_sizes)
    ]
    if stage_titles is not None:
        for stage, label in zip(stages, stage_titles):
            stage["title"] = label
    if include_known_classes:
        stages.insert(0, _neuron_sankey_stage(results[0], known_classes=True))
    n_stages = len(stages)
    if excluded_labels is None:
        excluded_labels = ["Not retained in next result"] * (n_stages - 1)
    if len(excluded_labels) != n_stages - 1:
        raise ValueError("excluded_labels must have one label per transition.")
    pair_data = [
        _neuron_sankey_pair_data(left, right, include_other_bin, include_excluded_bin)
        for left, right in zip(stages, stages[1:])
    ]

    palette = [
        "#1f77b4",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#ff7f0e",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    max_group_index = -1
    for data in pair_data:
        for node in data["left_nodes"] + data["right_nodes"]:
            if node["kind"] == "stable_group":
                max_group_index = max(max_group_index, node["group_index"])
    if max_group_index + 1 > len(palette):
        fallback_palette = sns.color_palette("husl", n_colors=max_group_index + 1 - len(palette))
        palette = palette + [tuple(color) for color in fallback_palette]

    def stable_color(group_index):
        return palette[group_index % len(palette)]

    stage_columns = []
    for stage_index in range(n_stages):
        nodes = []
        source_nodes = pair_data[0]["left_nodes"] if stage_index == 0 else pair_data[stage_index - 1]["right_nodes"]
        for node in source_nodes:
            if node["kind"] == "excluded":
                continue
            nodes.append({
                "id": f"s{stage_index}:{node['id']}",
                "base_id": node["id"],
                "kind": node["kind"],
                "group_index": node["group_index"],
                "label": node.get("label"),
                "count": node["count"],
            })
        if stage_index > 0:
            excluded_count = pair_data[stage_index - 1]["excluded_n"]
            if include_excluded_bin and excluded_count > 0:
                nodes.append({
                    "id": f"s{stage_index}:excluded_from_{stage_index - 1}",
                    "base_id": "excluded",
                    "kind": "excluded",
                    "group_index": None,
                    "count": excluded_count,
                    "excluded_label": excluded_labels[stage_index - 1],
                })
        stage_columns.append(nodes)

    flows = []
    for stage_index, data in enumerate(pair_data):
        for left_node_id, right_node_id, count in data["flows"]:
            left_id = f"s{stage_index}:{left_node_id}"
            right_id = (
                f"s{stage_index + 1}:excluded_from_{stage_index}"
                if right_node_id == "excluded"
                else f"s{stage_index + 1}:{right_node_id}"
            )
            flows.append({
                "stage": stage_index,
                "left_id": left_id,
                "right_id": right_id,
                "count": count,
            })

    if not flows:
        raise ValueError("No positive flow counts available to plot.")

    stage_titles = [stage["title"] for stage in stages]
    max_label_length = max(len(title_text) for title_text in stage_titles)
    if figsize is None:
        figsize = (
            max(13.0, 4.0 * n_stages + 0.04 * max_label_length),
            max(6.2, 0.52 * max(len(column) for column in stage_columns) + 2.6),
        )

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor("#f7f7f7")

    left_margin = 0.11
    right_margin = 0.13
    node_width = 0.034
    stage_xs = [
        left_margin + i * ((1.0 - left_margin - right_margin) / (n_stages - 1))
        for i in range(n_stages)
    ]
    top_margin = 0.80
    available_height = 0.76
    gap = min(0.018, 0.22 / max(1, max(len(column) for column in stage_columns)))

    stage_totals = [sum(node["count"] for node in column) for column in stage_columns]
    height_scale = min(
        (available_height - gap * max(len(column) - 1, 0)) / total
        for column, total in zip(stage_columns, stage_totals)
        if total > 0
    )

    def node_color(node):
        if node["kind"] == "known_class":
            return {"EXC": "black", "PV": "red", "VIP": "blue", "SST": "orange"}.get(node["label"], "#7f7f7f")
        if node["kind"] == "stable_group":
            return stable_color(node["group_index"])
        if node["kind"] == "excluded":
            return "#969696"
        return "#c7c7c7"

    positioned_columns = []
    for stage_index, (x, column) in enumerate(zip(stage_xs, stage_columns)):
        cursor = top_margin
        positioned = []
        for node in column:
            height = node["count"] * height_scale
            y1 = cursor
            y0 = y1 - height
            positioned.append({
                **node,
                "x": x,
                "y0": y0,
                "y1": y1,
                "height": height,
                "y_center": (y0 + y1) / 2.0,
                "color": node_color(node),
                "stage_index": stage_index,
            })
            cursor = y0 - gap
        positioned_columns.append(positioned)

    node_by_id = {
        node["id"]: node
        for column in positioned_columns
        for node in column
    }
    source_offsets = {
        node["id"]: node["y1"]
        for column in positioned_columns
        for node in column
    }
    target_offsets = {
        node["id"]: node["y1"]
        for column in positioned_columns
        for node in column
    }

    def add_ribbon(left_node, right_node, count):
        height = count * height_scale
        left_top = source_offsets[left_node["id"]]
        left_bottom = left_top - height
        source_offsets[left_node["id"]] = left_bottom

        right_top = target_offsets[right_node["id"]]
        right_bottom = right_top - height
        target_offsets[right_node["id"]] = right_bottom

        x0 = left_node["x"] + node_width
        x1 = right_node["x"]
        control_dx = (x1 - x0) * 0.38
        path = Path(
            [
                (x0, left_top),
                (x0 + control_dx, left_top),
                (x1 - control_dx, right_top),
                (x1, right_top),
                (x1, right_bottom),
                (x1 - control_dx, right_bottom),
                (x0 + control_dx, left_bottom),
                (x0, left_bottom),
                (x0, left_top),
            ],
            [
                Path.MOVETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
                Path.LINETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
                Path.CLOSEPOLY,
            ],
        )
        ribbon_color = (
            "#d6d6d6"
            if grey_sink_flows and right_node["kind"] in ("change_this_to_other", "excluded")
            else left_node["color"]
        )
        ax.add_patch(
            PathPatch(
                path,
                facecolor=to_rgba(ribbon_color, alpha=0.45),
                edgecolor=None,#(1.0, 1.0, 1.0, 0.65),
                linewidth=0, #0.6
                zorder=1.5,
            )
        )

    for flow in flows:
        if flow["count"] <= 0:
            continue
        add_ribbon(node_by_id[flow["left_id"]], node_by_id[flow["right_id"]], flow["count"])

    for column in positioned_columns:
        for node in column:
            ax.add_patch(
                Rectangle(
                    (node["x"], node["y0"]),
                    node_width,
                    node["height"],
                    facecolor=node["color"],
                    edgecolor=None,#"white",
                    linewidth=0, #0.9
                    zorder=2.5,
                )
            )

    def node_label(node, compact=False):
        if node["kind"] in ("stable_group", "known_class"):
            label = node["label"]
            return label if compact else f"{label} (n={node['count']})"
        if node["kind"] == "excluded":
            base = node.get("excluded_label", "Excluded")
            return base if compact else f"{base} (n={node['count']})"
        return "Other" if compact else f"Not shown (n={node['count']})"

    first_column = positioned_columns[0]
    last_column = positioned_columns[-1]
    for node in first_column:
        ax.text(
            node["x"] - 0.015,
            node["y_center"],
            node_label(node),
            ha="right",
            va="center",
            fontsize=9.2,
            color="#333333",
        )
    for node in last_column:
        ax.text(
            node["x"] + node_width + 0.015,
            node["y_center"],
            node_label(node),
            ha="left",
            va="center",
            fontsize=9.2,
            color="#333333",
        )

    for stage_index in range(1, n_stages - 1):
        for node in positioned_columns[stage_index]:
            if node["kind"] == "excluded":
                ax.text(
                    node["x"] + node_width + 0.012,
                    node["y_center"],
                    node_label(node),
                    ha="left",
                    va="center",
                    fontsize=8.8,
                    color="#4a4a4a",
                )
                continue
            if node["height"] >= 0.040:
                ax.text(
                    node["x"] + node_width / 2.0,
                    node["y_center"],
                    node_label(node, compact=True),
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=8.1,
                    color="white" if node["kind"] == "stable_group" else "#444444",
                    zorder=3.0,
                )

    wrap_width = max(18, 34 - 4 * max(0, n_stages - 2))
    wrapped_stage_titles = [
        textwrap.fill(stage_title, width=wrap_width)
        for stage_title in stage_titles
    ]
    for x, stage_title in zip(stage_xs, wrapped_stage_titles):
        ax.text(
            x + node_width / 2.0,
            top_margin+0.050,
            stage_title,
            ha="center",
            va="center",
            fontsize=9.8,
            color="#444444",
        )

    starting_n = sum(flow["count"] for flow in flows if flow["stage"] == 0)
    if title is None:
        title = "Neuron grouping comparison"
    fig.suptitle(title, y=0.85)
    # ax.text(
    #     0.50,
    #     0.885,
    #     f"Starting neurons: {starting_n}",
    #     ha="center",
    #     va="center",
    #     fontsize=9.2,
    #     color="#555555",
    # )

    plt.show()
    return fig, ax
