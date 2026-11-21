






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
        restrict_to_diary_complete_cases=False,
    ):
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
        from sklearn.preprocessing import StandardScaler

        # analysis = self._analysis_inputs(
        #     restrict_to_diary_complete_cases=restrict_to_diary_complete_cases,
        # )
        # clean_matrix, clean_rows, clean_positions = clean_numeric_rows(
        #     analysis["matrix"],
        #     analysis["metadata"],
        # )
        # n = len(clean_matrix)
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

        fig, ax = plt.subplots(figsize=(12, 6))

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

        ax.set_title(f"Hierarchical clustering dendrogram using {linkage_method}")
        # ax.set_xlabel("Collapsed branches (labels show number of sleep recordings)")
        ax.set_ylabel("Merge distance")
        ax.grid(axis="y", alpha=0.2)

        plt.tight_layout()
        plt.show()
        return fig, ax, Z


def plot_cluster_by_class_composition():
    """"""