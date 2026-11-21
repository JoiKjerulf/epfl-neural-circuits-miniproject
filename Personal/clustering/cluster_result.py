from clustering_helper_functions import summarize_labels


class ClusterResult:
    def __init__(self, method, matrix, rows, labels=None, clean_positions=None, scaled_matrix=None):
        self.method = method
        self.matrix = matrix
        self.vector_metadata = rows
        self.cluster_labels = None if labels is None else [int(label) for label in labels]
        self.clean_positions = [] if clean_positions is None else clean_positions
        self.scaled_matrix = scaled_matrix
        self.vector_kind = None
        self.vector_field_names = None
        self.vector_field_index = None

        self.consensus_matrix = None
        self.consensus_labels_runs = []
        self.ari_mean = None
        self.stable_groups = []

        self.original_n_vectors = None
        self.clean_n_vectors = len(matrix)
        self.restrict_to_diary_complete_cases = False
        self.project_total_n_vectors = None
        self.input_subset_n_vectors = None
        self.input_subset_kind = None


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
    

    def score_against_classes():
        """
        Obtain ARI against known classes.
        """
