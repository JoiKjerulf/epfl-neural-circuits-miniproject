import math
from collections import Counter

from clustering_helper_functions import summarize_labels, summarize_stable_groups


class ClusterResult:
    def __init__(self, method, matrix, rows, labels=None, clean_positions=None, scaled_matrix=None):
        self.method = method
        self.matrix = matrix
        self.vector_metadata = rows
        self.cluster_labels = None if labels is None else [int(label) for label in labels]
        if self.cluster_labels is not None:
            # Name ordinary clusters by descending size. Counter preserves first
            # occurrence, so equal-sized clusters follow first-neuron order.
            # Keep DBSCAN's noise label separate from numbered clusters.
            counts = Counter(label for label in self.cluster_labels if label != -1)
            ordered_labels = sorted(counts, key=counts.get, reverse=True)
            label_map = {label: rank for rank, label in enumerate(ordered_labels)}
            self.cluster_labels = [
                label_map[label] if label != -1 else -1
                for label in self.cluster_labels
            ]
        self.clean_positions = [] if clean_positions is None else clean_positions
        self.scaled_matrix = scaled_matrix
        self.vector_field_names = None

        self.consensus_matrix = None
        self.consensus_labels_runs = []
        self.ari_mean = None
        self.stable_groups = []

        self.original_n_vectors = None
        self.clean_n_vectors = len(matrix)

        self.umap_embedding = None
        self.umap_settings = None

    def compute_umap(self, n_neighbors=15, min_dist=0.1, seed=0, metric="euclidean"):
        """Store a 2D UMAP of the features used for clustering, without labels.

        Recompute only when explicitly called. Cluster assignments, feature
        matrices and scores are unchanged; plotting reuses these coordinates.
        """
        import numpy as np

        if self.scaled_matrix is None:
            raise ValueError("This result has no feature matrix used for clustering.")
        x = np.asarray(self.scaled_matrix, dtype=float)
        if x.ndim != 2 or len(x) < 4 or x.shape[1] == 0 or not np.isfinite(x).all():
            raise ValueError("UMAP needs at least four complete, finite feature vectors.")
        if len(x) != len(self.matrix):
            raise ValueError("The clustering feature matrix must align with the result rows.")
        if not isinstance(n_neighbors, int) or not 2 <= n_neighbors < len(x):
            raise ValueError(f"n_neighbors must be between 2 and {len(x) - 1}.")
        if not 0 <= min_dist <= 1:
            raise ValueError("min_dist must be between 0 and 1.")
        try:
            from umap import UMAP
        except ImportError as error:
            raise ImportError("Install umap-learn to use result.compute_umap().") from error

        settings = {
            "n_components": 2, "n_neighbors": n_neighbors,
            "min_dist": min_dist, "metric": metric,
            "random_state": seed, "n_jobs": 1,
        }
        embedding = UMAP(**settings).fit_transform(x)
        self.umap_embedding = embedding
        self.umap_settings = settings
        return embedding


    def select_groups(self, top_n=None, min_size=1):
        """Return the same named groups used by all group plots, largest first."""
        if min_size < 1 or (top_n is not None and top_n < 1):
            raise ValueError("min_size and top_n must be positive.")
        if self.consensus_matrix is not None:
            # Match the group numbering used by ClusterResult's filtered summaries.
            groups = [
                (f"G{i}", members)
                for i, members in enumerate(self.select_stable_groups(top_n, min_size))
            ]
        elif self.cluster_labels is not None:
            groups = [
                (f"C{label}" if label != -1 else "Noise", [
                    i for i, value in enumerate(self.cluster_labels) if value == label
                ])
                for label in sorted(set(self.cluster_labels))
            ]
            groups = sorted(
                [(name, members) for name, members in groups if len(members) >= min_size],
                key=lambda group: len(group[1]), reverse=True,
            )
            if top_n is not None:
                groups = groups[:top_n]
        else:
            raise ValueError("The result has neither clustering labels nor consensus groups.")
        if not groups:
            raise ValueError("No groups match the selection.")
        return groups

    def metadata_summary(self, field, kind, top_n=None, min_size=1, cell_types=None):
        """Summarize aligned metadata using existing group names and membership.

        kind is 'numeric' or 'categorical'. Cell-type filtering happens after
        group selection and never renames or reclusters groups. Missing/nonfinite
        values are counted and omitted from calculations, not from clustering.
        Returned values and dictionaries use native Python containers.
        """
        import numpy as np

        if kind not in ("numeric", "categorical"):
            raise ValueError("kind must be 'numeric' or 'categorical'.")
        if len(self.vector_metadata) != len(self.matrix):
            raise ValueError("Neuron metadata must align with feature rows.")
        if not any(field in row for row in self.vector_metadata):
            raise ValueError(f"Metadata field {field!r} is not available.")
        requested = None
        if cell_types is not None:
            requested = {cell_types} if isinstance(cell_types, str) else set(cell_types)
            available = {row.get("Cell_Type") for row in self.vector_metadata}
            if not requested or requested - available:
                raise ValueError(f"Select cell types from {sorted(available, key=str)}.")

        groups = []
        for name, members in self.select_groups(top_n, min_size):
            if requested is not None:
                members = [i for i in members if self.vector_metadata[i].get("Cell_Type") in requested]
            values = []
            for i in members:
                value = self.vector_metadata[i].get(field)
                if value is None or str(value).strip() in ("", "<NA>"):
                    continue
                if kind == "numeric":
                    try:
                        value = float(value)
                    except (TypeError, ValueError) as error:
                        raise ValueError(f"{field!r} contains nonnumeric value {value!r}.") from error
                    if not math.isfinite(value):
                        continue
                else:
                    # Categorical NaN values are missing, rather than a category.
                    try:
                        if not math.isfinite(float(value)):
                            continue
                    except (TypeError, ValueError):
                        pass
                    value = str(value)
                values.append(value)
            group = {
                "group": name, "n": len(members), "valid": len(values),
                "missing": len(members) - len(values), "values": values,
            }
            if kind == "numeric":
                group.update({key: None for key in ("mean", "sd", "median", "q1", "q3")})
                if values:
                    q1, median, q3 = np.percentile(values, [25, 50, 75])
                    group.update(mean=float(np.mean(values)), median=float(median),
                                 q1=float(q1), q3=float(q3),
                                 sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
            else:
                group["counts"] = dict(Counter(values))
                group["proportions"] = {key: count / len(values) for key, count in group["counts"].items()}
            groups.append(group)
        return {"field": field, "kind": kind, "groups": groups,
                "cell_types": sorted(requested) if requested is not None else None}

    def test_metadata_association(
        self, field, kind, top_n=None, min_size=1, cell_types=None,
        resamples=9999, seed=0,
    ):
        """Overall group association, assuming independent neurons.

        Numeric: Kruskal-Wallis, requiring five valid values per nonempty group.
        Categorical: Pearson chi-square, with Monte Carlo p-value when any
        expected count is below five. Effect sizes are eta-squared H (numeric)
        and Cramer's V (categorical). P-values are not multiplicity-adjusted.
        Empty groups are explicitly reported; no nonempty groups are dropped.
        """
        import numpy as np
        from scipy.stats import MonteCarloMethod, chi2_contingency, kruskal

        summary = self.metadata_summary(field, kind, top_n, min_size, cell_types)
        groups = [group for group in summary["groups"] if group["valid"]]
        output = {
            "field": field, "kind": kind,
            "groups": [group["group"] for group in groups],
            "counts": {group["group"]: group["valid"] for group in summary["groups"]},
            "missing": {group["group"]: group["missing"] for group in summary["groups"]},
            "excluded_empty_groups": [group["group"] for group in summary["groups"] if not group["valid"]],
            "n": sum(group["valid"] for group in groups),
            "test": None, "statistic": None, "p_value": None,
            "effect_size": None, "effect_name": None, "reason": None,
        }
        if len(groups) < 2:
            output["reason"] = "Need at least two groups with valid metadata."
            return output
        if kind == "numeric":
            if any(group["valid"] < 5 for group in groups):
                output["reason"] = "Kruskal-Wallis requires at least five valid values in each group."
                return output
            values = [group["values"] for group in groups]
            if len({value for group in values for value in group}) == 1:
                statistic, p_value = 0.0, 1.0
            else:
                test = kruskal(*values)
                statistic, p_value = float(test.statistic), float(test.pvalue)
            effect = max(0.0, (statistic - len(groups) + 1) / (output["n"] - len(groups)))
            output.update(test="Kruskal-Wallis", statistic=statistic, p_value=p_value,
                          effect_size=effect, effect_name="eta_squared_H")
        else:
            categories = sorted({value for group in groups for value in group["values"]})
            if len(categories) < 2:
                output["reason"] = "Need at least two observed metadata categories."
                return output
            table = [[group["counts"].get(category, 0) for category in categories] for group in groups]
            test = chi2_contingency(table, correction=False)
            resampled = bool((test.expected_freq < 5).any())
            if resampled:
                if not isinstance(resamples, int) or resamples < 1:
                    raise ValueError("resamples must be a positive integer.")
                test = chi2_contingency(
                    table, correction=False,
                    method=MonteCarloMethod(n_resamples=resamples, rng=np.random.default_rng(seed)),
                )
            effect = math.sqrt(float(test.statistic) / (output["n"] * min(len(groups) - 1, len(categories) - 1)))
            output.update(test="Chi-square (Monte Carlo)" if resampled else "Chi-square",
                          statistic=float(test.statistic), p_value=float(test.pvalue),
                          effect_size=effect, effect_name="cramers_v", categories=categories,
                          table=table, resamples=resamples if resampled else None,
                          seed=seed if resampled else None)
        return output

    def print_metadata_summary(
        self, field, kind, top_n=None, min_size=1, cell_types=None,
        test=False, resamples=9999, seed=0,
    ):
        """Print a native-text metadata table and, optionally, the overall test."""
        summary = self.metadata_summary(field, kind, top_n, min_size, cell_types)
        def number(value):
            return "-" if value is None else f"{value:.3g}"
        headers = ["Group", "N", "Valid", "Missing"]
        headers += ["Mean ± SD", "Median", "Q1", "Q3"] if kind == "numeric" else ["Category counts (valid %)"]
        rows = []
        for group in summary["groups"]:
            row = [group["group"], str(group["n"]), str(group["valid"]), str(group["missing"])]
            if kind == "numeric":
                row += [f"{number(group['mean'])} ± {number(group['sd'])}",
                        number(group["median"]), number(group["q1"]), number(group["q3"])]
            else:
                row += [", ".join(f"{key}: {value} ({group['proportions'][key]:.0%})"
                                  for key, value in sorted(group["counts"].items())) or "-"]
            rows.append(row)
        widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
        print(field)
        print(" | ".join(value.ljust(width) for value, width in zip(headers, widths)))
        print("-+-".join("-" * width for width in widths))
        for row in rows:
            print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))
        if test:
            comparison = self.test_metadata_association(field, kind, top_n, min_size, cell_types, resamples, seed)
            if comparison["reason"]:
                print(f"Test not run: {comparison['reason']}")
            else:
                print(f"{comparison['test']}: statistic={comparison['statistic']:.4g}, "
                      f"p={comparison['p_value']:.4g}; {comparison['effect_name']}={comparison['effect_size']:.3g}")
            if comparison["excluded_empty_groups"]:
                print("No valid metadata: " + ", ".join(comparison["excluded_empty_groups"]))

    def summary(self):
        """
        Return a per-cluster summary for the current labels.

        This is a small convenience wrapper around summarize_labels(). It uses
        the current clustered matrix, the metadata for that matrix, and the
        current label assignment to produce one summary dictionary per cluster.
        """
        if self.cluster_labels is None:
            raise ValueError("This result has no single clustering labels. Run fit() instead of consensus().")
        return summarize_labels(
            self.matrix, self.vector_metadata, self.cluster_labels,
            feature_names=self.vector_field_names,
        )


    def stable_group_summary(self, top_n=None, min_size=1):
        """Return summary dictionaries for the selected consensus groups."""
        if self.consensus_matrix is None:
            raise ValueError("This result has no consensus groups. Run consensus() first.")
        groups = self.select_stable_groups(top_n=top_n, min_size=min_size)
        return summarize_stable_groups(
            self.matrix, self.vector_metadata, groups,
            feature_names=self.vector_field_names,
        )

    def print_summary(self, top_n=None, min_size=1):
        """Print a plain-text table for single-run clusters or consensus groups.

        Consensus selections use top_n and min_size. Feature values are means
        and sample SDs in the input matrix's units, rather than scaled units.
        A dash denotes an undefined SD for a group containing one neuron.
        """
        is_consensus = self.consensus_matrix is not None
        if is_consensus:
            summaries = self.stable_group_summary(top_n=top_n, min_size=min_size)
            id_key, size_key = "group", "size"
        else:
            summaries = self.summary()
            id_key, size_key = "cluster", "count"

        if not summaries:
            print("No groups to summarize.")
            return

        # The summary preserves feature order, including custom feature names.
        features = [key[:-5] for key in summaries[0] if key.endswith("_mean")]
        headers = ["Group" if is_consensus else "Cluster", "N", "Class counts", *features]
        table_rows = []
        for summary in summaries:
            classes = ", ".join(
                f"{name}={count}" for name, count in sorted(summary["class_counts"].items())
            )
            row = [str(summary[id_key]), str(summary[size_key]), classes or "-"]
            for feature in features:
                mean = summary[f"{feature}_mean"]
                sd = summary[f"{feature}_std"]
                sd_text = "-" if math.isnan(sd) else f"{sd:.3g}"
                row.append(f"{mean:.3g} ± {sd_text}")
            table_rows.append(row)

        # Pad columns using native Python formatting; no DataFrame is needed.
        widths = [
            max(len(row[i]) for row in [headers, *table_rows])
            for i in range(len(headers))
        ]
        print("Feature values: mean ± sample SD (input units).")
        print(" | ".join(value.ljust(width) for value, width in zip(headers, widths)))
        print("-+-".join("-" * width for width in widths))
        for row in table_rows:
            print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))

    def members(self, group_id):
        """
        Return the metadata rows for all sleep entries belonging to one cluster.

        group_id is a cluster label from self.cluster_labels. The returned list contains
        the metadata dictionaries aligned with the vectors that were assigned to that
        cluster, so this is a quick way to ask "which sleep records ended up in
        cluster X?"
        """
        if self.cluster_labels is None:
            raise ValueError("This result has no single clustering labels. Run fit() instead of consensus().")

        # index is the vector position in the clustered matrix, so using the
        # same index on self.vector_metadata gives the metadata for that
        # clustered sleep entry.
        return [
            self.vector_metadata[index]
            for index, label in enumerate(self.cluster_labels)
            if label == group_id
        ]


    def select_stable_groups(self, top_n=None, min_size=1):
        """
        Return the stable groups after optional size filtering and truncation.
        """
        # First drop groups that are too small
        groups = [group for group in self.stable_groups if len(group) >= min_size]
        # Put the biggest groups first
        groups = sorted(groups, key=len, reverse=True)

        # if no limit was requested, we can return all of the groups
        if top_n is None:
            return groups
        
        # otherwise just return the number of groups requested
        return groups[:top_n]


    def stable_group_membership(self, top_n=None, min_size=1):
        """
        Turn the selected stable groups into a flat list of sleep-entry rows.

        Stable groups are naturally stored as lists of indices, for example:

            [[4, 9, 15], [0, 2], [7, 8, 11]]

        but that format is awkward when we want to count subjects, build tables,
        or make plots. This function rewrites that information into one dictionary
        per sleep entry, where each dictionary says which stable group that sleep
        belongs to and includes a few useful metadata fields.
        """
        groups = self.select_stable_groups(top_n=top_n, min_size=min_size)
        # rows will become a flat list where each item represents one sleep entry.
        rows = []
        # Go through the selected stable groups one by one.
        for stable_group, members in enumerate(groups):
            # members is a list of indices pointing into self.rows / self.matrix.
            for clean_index in members:
                source_row = self.vector_metadata[clean_index]
                rows.append({
                    "stable_group": stable_group,
                    "clean_index": clean_index,
                    "subject_id": source_row["subject_id"],
                    "sleep_row_idx": source_row["sleep_row_idx"],
                    "sleep_start": source_row["sleep_start"],
                    "sleep_end": source_row["sleep_end"],
                })

        return rows
    

    def class_composition():
        """
        Compare cluster to known class counts/proportions.
        """
    

    def score_against_classes(self):
        """Return ARI against Cell_Type using every neuron in this result.

        Consensus results use all stable groups, including small/singleton
        groups. Display filters such as top_n do not affect the score.
        Single-run results use their existing cluster labels.
        """
        from sklearn.metrics import adjusted_rand_score

        if len(self.vector_metadata) != len(self.matrix):
            raise ValueError("Neuron metadata must be aligned to the matrix.")
        if self.consensus_matrix is not None:
            labels = [None] * len(self.matrix)
            for group_id, members in enumerate(self.stable_groups):
                for index in members:
                    if labels[index] is not None:
                        raise ValueError("A neuron belongs to more than one stable group.")
                    labels[index] = group_id
            if any(label is None for label in labels):
                raise ValueError("Stable groups must assign every neuron before computing full-data ARI.")
        elif self.cluster_labels is not None:
            labels = self.cluster_labels
        else:
            raise ValueError("This result has no group assignments to score.")

        truth = [row["Cell_Type"] for row in self.vector_metadata]
        return float(adjusted_rand_score(truth, labels))
