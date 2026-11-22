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
