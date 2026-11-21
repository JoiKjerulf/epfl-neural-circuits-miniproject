
import math
import statistics as stats
from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture




def fit_predict(x, method, k, seed, options):
    """
    Accepts a numeric matrix and performs a clustering of the vectors in the matrix
    using the specified method. Returns a list of indices of the clusters that each
    vector belongs to.
    
    """
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=options.get("n_init", "auto"), random_state=seed)
        return model.fit_predict(x)

    if method == "hierarchical":
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=options.get("linkage", "ward"),
        )
        return model.fit_predict(x)

    if method == "spectral":
        n_neighbors = options.get("n_neighbors", min(10, max(1, len(x) - 1)))
        model = SpectralClustering(
            n_clusters=k,
            random_state=seed,
            assign_labels=options.get("assign_labels", "kmeans"),
            affinity=options.get("affinity", "nearest_neighbors"),
            n_neighbors=n_neighbors,
        )
        return model.fit_predict(x)

    if method == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type=options.get("covariance_type", "full"),
            random_state=seed,
        )
        return model.fit_predict(x)

    if method == "dbscan":
        model = DBSCAN(
            eps=options.get("eps", 0.8),
            min_samples=options.get("min_samples", 5),
        )
        return model.fit_predict(x)

    raise ValueError(f"Unknown clustering method: {method}")


def fit_model_and_labels(x, method, k, seed, options):
    """
    Fit one supported clustering model and return both the model and labels.

    This helper exists for the parallel k-evaluation workflow, where we need
    access to the fitted model itself for metrics like GMM AIC/BIC.
    """
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=options.get("n_init", "auto"), random_state=seed)
        labels = model.fit_predict(x)
        return model, [int(label) for label in labels]

    if method == "hierarchical":
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=options.get("linkage", "ward"),
        )
        labels = model.fit_predict(x)
        return model, [int(label) for label in labels]

    if method == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type=options.get("covariance_type", "full"),
            random_state=seed,
        )
        labels = model.fit_predict(x)
        return model, [int(label) for label in labels]

    raise ValueError(
        f"fit_model_and_labels() supports only kmeans, hierarchical, and gmm; got {method}."
    )


def clean_numeric_rows(matrix, rows=None):
    """
    Removes vectors that contain missing entries and returns a new clean matrix and clean
    metadata list with a positions list to maintain knowledge of the original indices of the vectors 
    """
    clean_matrix = []
    clean_rows = []
    clean_positions = []

    for index, vector in enumerate(matrix):
        # first we check if the vector is missing any values
        if is_complete_vector(vector):
            # if it isn't we can add it to the clean matrix and record the index
            clean_matrix.append([float(value) for value in vector])
            clean_positions.append(index)
            if rows is None:
                clean_rows.append({"row": index})
            else:
                # then we can store the metadata row as well
                clean_rows.append(rows[index])

    return clean_matrix, clean_rows, clean_positions


def is_complete_vector(vector):
    """
    Checks to make sure each value in the input vector exists and is a finite number
    Returns a boolean value.
    """
    for value in vector:
        if value is None:
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def internal_validation_metrics(x, labels):
    """
    Compute standard internal clustering metrics for one label assignment.

    If the label assignment is not suitable for these metrics, return None
    values instead of raising.
    """
    unique_labels = sorted(set(int(label) for label in labels))
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= len(labels):
        return {
            "silhouette": None,
            "calinski_harabasz": None,
            "davies_bouldin": None,
        }

    return {
        "silhouette": float(silhouette_score(x, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(x, labels)),
        "davies_bouldin": float(davies_bouldin_score(x, labels)),
    }


def mean_std_or_none(values):
    """
    Return mean and population std for the defined values in a list.
    """
    clean = [value for value in values if value is not None]
    if not clean:
        return None, None
    if len(clean) == 1:
        return float(clean[0]), 0.0
    return float(stats.mean(clean)), float(stats.pstdev(clean))


def coassignment_matrix(labels_runs):
    """
    Build a consensus / co-assignment matrix from repeated clustering runs.

    'labels_runs' should be a list where each element is one full clustering of
    the sleep entries.

    The returned matrix has shape sleep_entry_index x sleep_entry_index
    and each cell (i, j) tells us how often sleep entry i and sleep entry
    j were placed in the same cluster across all runs.

    A value near
      1.0 means the pair almost always clusters together
      0.0 means the pair almost never clusters together
    """
    if not labels_runs:
        return np.zeros((0, 0), dtype=np.float32)

    n_runs = len(labels_runs)
    n_items = len(labels_runs[0])

    # start with all pairwise "together" counts at 0.
    # row i / column j will accumulate how many runs placed i and j together.
    consensus = np.zeros((n_items, n_items), dtype=np.float32)

    for labels in labels_runs:
        labels_array = np.asarray(labels, dtype=int)

        # look at each cluster label that appeared in this run.
        for label in np.unique(labels_array):
            # DBSCAN uses -1 for noise. Treating all noise points as one stable
            # group makes no sense, so we skip that label.
            if label == -1:
                continue

            # members are the positions of all sleep entries that landed in
            # this cluster identified by the current label during this run.
            members = np.where(labels_array == label)[0]

            # add 1 to every pair inside this cluster.
            # so if entries 4, 9, and 12 were together in this run, then
            # (4,4), (4,9), (4,12), (9,4), ... all get incremented.
            consensus[np.ix_(members, members)] += 1.0

    consensus /= n_runs
    return consensus


def mean_pairwise_ari(labels_runs):
    """
    Return the mean Adjusted Rand Index across all pairs of clustering runs.

    'labels_runs' should be a list where each element is one full clustering of
    the same sleep entries. For every pair of runs, we compute how similar the
    two labelings are using ARI, then average those similarities into one number.

    The result is a rough stability score:
    - higher means the clustering method tends to produce similar groupings
      across runs
    - lower means the group assignments vary more from run to run

    """
    scores = []

    # Compare every run to every later run exactly once.
    # If there are 100 runs, this walks through all unique run-pairs.
    for left in range(len(labels_runs)):
        for right in range(left + 1, len(labels_runs)):
            # ARI measures how similar two labelings are, while correcting for
            # similarity that could happen by chance.
            scores.append(adjusted_rand_score(labels_runs[left], labels_runs[right]))

    # If there were not enough runs to form even one pair, there is nothing to average.
    if not scores:
        return None

    # Turn all the pairwise similarities into one overall stability number.
    return float(sum(scores) / len(scores))


def mean_std_pairwise_ari(labels_runs):
    """
    Return the mean and population std of the pairwise ARI values across runs.

    This summarizes the spread of the ARI values computed for all unique run
    pairs within one evaluation setting.
    """
    scores = []

    for left in range(len(labels_runs)):
        for right in range(left + 1, len(labels_runs)):
            scores.append(adjusted_rand_score(labels_runs[left], labels_runs[right]))

    if not scores:
        return None, None

    if len(scores) == 1:
        return float(scores[0]), 0.0

    return float(stats.mean(scores)), float(stats.pstdev(scores))


def stable_groups_from_consensus(consensus, threshold=0.9):
    """
    Extract stable groups from a consensus matrix by thresholding pairwise agreement.

    consensus is a square matrix where cell (i, j) says how often sleep
    entry i and sleep entry j were placed in the same cluster across
    repeated runs.

    This function turns the consensus matrix into groups in two steps:

    First we threshold the matrix, where two entries are considered connected if
    their consensus value is at least at threshold.

    Second, we find connected components where every set of entries linked through
    those above threshold connections becomes one stable group.

    The returned value is a list of groups, each group is a list of indices telling
    you which clustered sleep entries from the matrix that was clustered belong together.
    Groups are sorted from largest to smallest.

    """
    consensus = np.asarray(consensus)

    # adjacency is now a True/False version of the consensus matrix:
    # True means "these two sleep entries are similar enough to count as linked".
    adjacency = consensus >= threshold

    # visited keeps track of which sleep entries we have already assigned to a
    # connected component, so we do not process them repeatedly.
    visited = np.zeros(consensus.shape[0], dtype=bool)

    # groups will end up as a list of lists, where each inner list contains the
    # indices of sleep entries belonging to one stable group.
    groups = []


    # start is the integer row index of one sleep entry in the consensus
    # matrix. We scan through all row indices and, whenever one has not already
    # been assigned to a group, we start building a new stable group from it.
    for start in range(consensus.shape[0]):
        if visited[start]:
            continue

        # If this entry has not been assigned yet, begin a new search from it.
        queue = [start]
        visited[start] = True
        group = [start]

        # This is a breadth-first search over the thresholded adjacency graph.
        while queue:
            current = queue.pop(0)

            # neighbors are all unvisited sleep entries that are strongly enough
            # connected to the current entry.
            neighbors = np.where(adjacency[current] & ~visited)[0]
            for other in neighbors:
                other = int(other)
                visited[other] = True
                queue.append(other)
                group.append(other)

        # Once the search finishes, we have collected one full connected component.
        groups.append(group)

    # Sort biggest-first so the main stable patterns appear first in summaries/plots.
    return sorted(groups, key=len, reverse=True)



def summarize_labels(matrix, rows, labels, feature_names=None):
    """Return neuron counts, class composition, and feature means/SDs per cluster.

    Values use the input matrix's units, not its standardised version. SDs
    use N-1 normalisation, matching Part 1; singleton SDs are NaN.
    """
    if feature_names is None:
        feature_names = [
            "Firing_Rate", "AP_Threshold", "AP_Duration", "mean_Vm",
            "SD_Vm", "FFT_LF", "FFT_HF",
        ]
    if not (len(matrix) == len(rows) == len(labels)):
        raise ValueError("Matrix, metadata, and labels must have the same length.")
    if len(matrix) == 0:
        return []

    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(feature_names):
        raise ValueError("Feature names must match the matrix columns.")

    summaries = []
    for label in sorted(set(labels)):
        positions = [i for i, value in enumerate(labels) if value == label]
        values = x[positions]
        cluster_rows = [rows[i] for i in positions]
        summary = {
            "cluster": int(label),
            "count": len(positions),
            "class_counts": dict(Counter(
                row["Cell_Type"] for row in cluster_rows if "Cell_Type" in row
            )),
            "neuron_ids": [
                row["Cell_Name"] for row in cluster_rows if "Cell_Name" in row
            ],
        }
        means = values.mean(axis=0)
        sds = values.std(axis=0, ddof=1) if len(positions) > 1 else np.full(x.shape[1], np.nan)
        for index, name in enumerate(feature_names):
            summary[f"{name}_mean"] = float(means[index])
            summary[f"{name}_std"] = float(sds[index])
        summaries.append(summary)

    return sorted(summaries, key=lambda row: row["count"], reverse=True)


def summarize_stable_groups(matrix, rows, groups, feature_names=None):
    """Summarize selected consensus groups using the single-run calculations.

    Each group contains indices into the cleaned matrix and aligned metadata.
    Only selected group members are included; omitted neurons are not pooled
    into an extra group.
    """
    if len(matrix) != len(rows):
        raise ValueError("Matrix and metadata must have the same length.")

    positions = []
    labels = []
    for group_id, members in enumerate(groups):
        positions.extend(members)
        labels.extend([group_id] * len(members))

    summaries = summarize_labels(
        [matrix[i] for i in positions],
        [rows[i] for i in positions],
        labels,
        feature_names=feature_names,
    )
    for summary in summaries:
        summary["group"] = summary.pop("cluster")
        summary["size"] = summary.pop("count")
    return summaries
