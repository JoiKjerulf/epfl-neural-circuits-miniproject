import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from cluster_result import ClusterResult
from clustering_helper_functions import (
    clean_numeric_rows,
    coassignment_matrix,
    fit_model_and_labels,
    fit_predict,
    internal_validation_metrics,
    mean_std_or_none,
    mean_pairwise_ari,
    mean_std_pairwise_ari,
    stable_groups_from_consensus,
)


class Clusterer:
    def __init__(self, method="kmeans", k=8, scale=True, seed=0, **options):
        self.method = method
        self.k = k
        self.scale = scale
        self.seed = seed
        self.options = options

    def fit(self, matrix, rows=None):
        """
        Run one clustering on the input matrix and return the result.

        This is the basic "single clustering run" path:
        - clean the input matrix so only complete numeric vectors remain
        - convert the cleaned vectors to a numpy array
        - optionally scale the features
        - cluster the cleaned matrix once
        - return a ClusterResult containing that one label assignment

        Use this when you want one ordinary clustering result rather than a
        consensus/stability analysis across repeated runs.
        """
        # Remove vectors with missing or invalid values so the clustering method
        # only sees complete numeric rows.
        clean_matrix, clean_rows, clean_positions = clean_numeric_rows(matrix, rows)

        # Most methods that use a fixed number of clusters need at least k usable
        # vectors. DBSCAN is the exception because it does not use k that way.
        if len(clean_matrix) < self.k and self.method not in ("dbscan",):
            raise ValueError(f"Need at least {self.k} complete vectors; got {len(clean_matrix)}.")

        x = np.asarray(clean_matrix, dtype=float)

        # standardize the features so clustering is not dominated by
        # whichever feature has the largest raw scale.
        # this will only have an effect is self.scale is set to True
        x_model = self._scaled(x)

        # Run the chosen clustering method once and get one label per clean vector.
        labels = fit_predict(x_model, self.method, self.k, self.seed, self.options)

        # Return the clustering together with the cleaned matrix and the metadata
        # aligned to it, so labels can be traced back to the original sleep records.
        result = ClusterResult(self.method, clean_matrix, clean_rows, labels, clean_positions, scaled_matrix=x_model)
        result.original_n_vectors = len(matrix)

        return result

    def consensus(self, matrix, rows=None, runs=50, threshold=0.9):
        """

        Run repeated clustering on the same matrix and turn the results into a
        consensus view of which sleep vectors reliably group together.

        The steps are:

        1. Remove vectors that are missing values or contain invalid numbers.
        2. Convert the cleaned matrix to a numpy array and optionally scale it.
        3. Cluster the same cleaned matrix many times.
        4. Record the cluster labels from every run.
        5. Build a consensus matrix showing how often each pair of sleep vectors
        landed in the same cluster.
        6. Measure overall agreement between runs with mean pairwise ARI.
        7. Threshold the consensus matrix to extract stable groups.

        The returned ClusterResult stores the repeated clustering runs and the
        stability information derived from them.
        """
        # Consensus clustering only makes sense if we actually repeat the
        # clustering at least once.
        if runs < 1:
            raise ValueError("Consensus clustering needs at least one run.")

        # Drop vectors with missing or invalid values so every repeated run uses
        # the same clean numeric matrix.
        clean_matrix, clean_rows, clean_positions = clean_numeric_rows(matrix, rows)
        if len(clean_matrix) < self.k and self.method not in ("dbscan",):
            raise ValueError(f"Need at least {self.k} complete vectors; got {len(clean_matrix)}.")

        # standardize the features so clustering is not dominated by
        # whichever feature has the largest raw scale.
        # this will only have an effect is self.scale is set to True
        x = np.asarray(clean_matrix, dtype=float)
        x_model = self._scaled(x)

        # this will be a list of full clustering label lists each representing a run
        labels_runs = []
        for run in range(runs):
            run_options = dict(self.options)

            # For k-means, we want each repeated run to reflect exactly one random start,
            # because that variation is what the consensus matrix is meant
            # to measure.
            if self.method == "kmeans" and "n_init" not in run_options:
                run_options["n_init"] = 1

            # Use a different seed for each run so repeated runs can vary when the
            # clustering method is stochastic.
            labels = fit_predict(x_model, self.method, self.k, self.seed + run, run_options)
            labels_runs.append([int(label) for label in labels])

        # Build the result object around the cleaned matrix and metadata.
        result = ClusterResult(
            self.method,
            clean_matrix,
            clean_rows,
            labels=None,
            clean_positions=clean_positions,
            scaled_matrix=x_model,
        )

        result.original_n_vectors = len(matrix)

        # Keep every repeated run's labels so later code can inspect or reuse them.
        result.consensus_labels_runs = labels_runs

        # Convert the repeated labelings into a square matrix where cell (i, j)
        # says how often sleep vector i and sleep vector j clustered together.
        result.consensus_matrix = coassignment_matrix(labels_runs)

        # Mean pairwise ARI is a simple overall measure of how similar the repeated
        # clusterings were to each other.
        result.ari_mean = mean_pairwise_ari(labels_runs)

        # Threshold the consensus matrix and turn the above-threshold connections
        # into stable groups.
        result.stable_groups = stable_groups_from_consensus(result.consensus_matrix, threshold)
        return result

    def evaluate_k_range(self, matrix, rows=None, ks=range(2, 9), runs=20):
        """
        Evaluate candidate cluster counts without touching the live clustering flow.

        This reuses the same matrix cleaning and scaling behavior as fit() /
        consensus(), then computes internal validation metrics for each requested
        k. For stochastic methods, metrics are summarized across repeated runs.
        """
        if self.method not in ("kmeans", "hierarchical", "gmm"):
            raise ValueError(
                "evaluate_k_range() supports only kmeans, hierarchical, and gmm."
            )

        ks = list(ks)
        if not ks:
            return []

        clean_matrix, clean_rows, clean_positions = clean_numeric_rows(matrix, rows)
        x = np.asarray(clean_matrix, dtype=float)
        x_model = self._scaled(x)

        results = []
        for k in ks:
            if len(clean_matrix) < k:
                raise ValueError(f"Need at least {k} complete vectors; got {len(clean_matrix)}.")

            effective_runs = 1 if self.method == "hierarchical" else runs
            if effective_runs < 1:
                raise ValueError("evaluate_k_range() needs at least one run.")

            labels_runs = []
            silhouette_values = []
            calinski_harabasz_values = []
            davies_bouldin_values = []
            aic_values = []
            bic_values = []

            for run in range(effective_runs):
                run_options = dict(self.options)
                if self.method == "kmeans" and "n_init" not in run_options:
                    run_options["n_init"] = 1

                model, labels = fit_model_and_labels(
                    x_model,
                    self.method,
                    k,
                    self.seed + run,
                    run_options,
                )

                labels_runs.append(labels)

                metric_values = internal_validation_metrics(x_model, labels)
                silhouette_values.append(metric_values["silhouette"])
                calinski_harabasz_values.append(metric_values["calinski_harabasz"])
                davies_bouldin_values.append(metric_values["davies_bouldin"])

                if self.method == "gmm":
                    aic_values.append(float(model.aic(x_model)))
                    bic_values.append(float(model.bic(x_model)))

            silhouette_mean, silhouette_std = mean_std_or_none(silhouette_values)
            calinski_harabasz_mean, calinski_harabasz_std = mean_std_or_none(calinski_harabasz_values)
            davies_bouldin_mean, davies_bouldin_std = mean_std_or_none(davies_bouldin_values)
            aic_mean, aic_std = mean_std_or_none(aic_values)
            bic_mean, bic_std = mean_std_or_none(bic_values)
            ari_mean, ari_std = (
                (None, None)
                if self.method == "hierarchical"
                else mean_std_pairwise_ari(labels_runs)
            )

            results.append({
                "method": self.method,
                "k": int(k),
                "n_vectors_before_cleaning": len(matrix),
                "n_vectors_after_cleaning": len(clean_matrix),
                "runs": effective_runs,
                "silhouette_mean": silhouette_mean,
                "silhouette_std": silhouette_std,
                "calinski_harabasz_mean": calinski_harabasz_mean,
                "calinski_harabasz_std": calinski_harabasz_std,
                "davies_bouldin_mean": davies_bouldin_mean,
                "davies_bouldin_std": davies_bouldin_std,
                "ari_mean": ari_mean,
                "ari_std": ari_std,
                "aic_mean": aic_mean if self.method == "gmm" else None,
                "aic_std": aic_std if self.method == "gmm" else None,
                "bic_mean": bic_mean if self.method == "gmm" else None,
                "bic_std": bic_std if self.method == "gmm" else None,
            })

        return results


    def evaluate_class_recovery(self, matrix, known_labels, ks=range(2, 9), runs=20):
        """Compare each clustering run against known classes, separately from stability.

        known_labels must follow the original matrix row order. Missing numeric
        vectors and their matching labels are excluded together. For each k,
        return the individual ARIs and their mean/population SD. Hierarchical
        clustering is evaluated once, with SD zero, because it is deterministic.
        """
        if self.method not in ("kmeans", "hierarchical", "gmm"):
            raise ValueError("Class recovery supports kmeans, hierarchical, and gmm.")
        if len(matrix) != len(known_labels):
            raise ValueError("Matrix and known labels must have the same length.")
        ks = list(ks)
        if not ks:
            return []
        if runs < 1:
            raise ValueError("Class recovery needs at least one run.")

        clean_matrix, _, clean_positions = clean_numeric_rows(matrix)
        # Apply the numerical cleaning mask to ground truth as well, preserving
        # the neuron-to-label alignment without using labels to fit clusters.
        truth = [known_labels[i] for i in clean_positions]
        x_model = self._scaled(np.asarray(clean_matrix, dtype=float))
        effective_runs = 1 if self.method == "hierarchical" else runs

        results = []
        for k in ks:
            if not 1 <= k <= len(clean_matrix):
                raise ValueError(f"k must be between 1 and {len(clean_matrix)}; got {k}.")
            scores = []
            for run in range(effective_runs):
                run_options = dict(self.options)
                # As in the existing evaluation, each repeated k-means run uses
                # one initialisation unless n_init was explicitly configured.
                if self.method == "kmeans" and "n_init" not in run_options:
                    run_options["n_init"] = 1
                _, labels = fit_model_and_labels(
                    x_model, self.method, k, self.seed + run, run_options,
                )
                scores.append(float(adjusted_rand_score(truth, labels)))

            mean, std = mean_std_or_none(scores)
            results.append({
                "method": self.method,
                "k": int(k),
                "runs": effective_runs,
                "n_vectors_before_cleaning": len(matrix),
                "n_vectors_after_cleaning": len(clean_matrix),
                "class_ari_values": scores,
                "class_ari_mean": mean,
                "class_ari_std": std,
                "seed": self.seed,
                "scale": self.scale,
                "options": dict(run_options),
            })
        return results

    def evaluate_consensus_class_recovery(
        self, matrix, rows, ks=range(2, 9), runs=50, threshold=0.9, batches=30,
    ):
        """Compare consensus with its own runs across disjoint seed batches.

        Return k -> statistics dictionaries, including mean/population SD of
        consensus ARI and the paired differences from constituent-run mean ARI.
        A one-sided paired t-test asks whether consensus improves average ARI;
        Holm adjustment controls testing across the requested ks. Batches are
        the independent units. Inference concerns initialisations on this fixed
        dataset, not variation across neurons. The t-test assumes approximately
        normal batch differences or enough batches for a mean approximation.
        With batches=1, report scores without significance testing.
        """
        from scipy.stats import ttest_rel

        if self.method not in ("kmeans", "gmm"):
            raise ValueError("Seed-batch comparisons require kmeans or gmm.")
        if not isinstance(batches, int) or batches < 1:
            raise ValueError("batches must be a positive integer.")
        if not isinstance(runs, int) or runs < 2:
            raise ValueError("Each consensus batch needs at least two runs.")
        ks = list(dict.fromkeys(ks))
        scores = {}
        for k in ks:
            consensus_aris, individual_means = [], []
            for batch in range(batches):
                # Each batch uses new seeds; batch zero reproduces the original
                # single-consensus evaluation for these settings.
                clusterer = Clusterer(
                    method=self.method, k=k, scale=self.scale,
                    seed=self.seed + batch * runs, **self.options,
                )
                result = clusterer.consensus(matrix, rows, runs=runs, threshold=threshold)
                consensus_aris.append(result.score_against_classes())
                truth = [row["Cell_Type"] for row in result.vector_metadata]
                individual_means.append(float(np.mean([
                    adjusted_rand_score(truth, labels)
                    for labels in result.consensus_labels_runs
                ])))

            differences = np.asarray(consensus_aris) - np.asarray(individual_means)
            p_value = None
            if batches > 1:
                # Avoid NaN when every batch produces the same difference.
                if np.all(differences == differences[0]):
                    p_value = 0.0 if differences[0] > 0 else 1.0
                else:
                    p_value = float(ttest_rel(
                        consensus_aris, individual_means, alternative="greater",
                    ).pvalue)
            scores[int(k)] = {
                "consensus_ari_values": consensus_aris,
                "consensus_ari_mean": float(np.mean(consensus_aris)),
                "consensus_ari_std": float(np.std(consensus_aris)),
                "individual_batch_means": individual_means,
                "mean_difference": float(np.mean(differences)),
                "p_value": p_value,
                "p_value_holm": None,
                "significant": False,
                "batches": batches, "runs": runs,
                "seed": self.seed, "threshold": threshold,
            }

        # Holm adjustment also permits dependence between tests across k.
        tested = sorted(
            (k for k in scores if scores[k]["p_value"] is not None),
            key=lambda k: scores[k]["p_value"],
        )
        adjusted = 0.0
        for rank, k in enumerate(tested):
            adjusted = max(adjusted, min(1.0, (len(tested) - rank) * scores[k]["p_value"]))
            scores[k]["p_value_holm"] = adjusted
            scores[k]["significant"] = adjusted < 0.05
        return scores

    def _scaled(self, x):
        """
        Uses StandardScaler to scale the input to a mean of 0 and stddev 1
        """
        if not self.scale:
            return x
        return StandardScaler().fit_transform(x)
