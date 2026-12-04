import pandas as pd
from clusterer import Clusterer
from plotting import plot_k_evaluation

PART1_FEATURE_NAMES = (
    "Firing_Rate", "AP_Threshold", "AP_Duration", "mean_Vm",
    "SD_Vm", "FFT_LF", "FFT_HF",
)

class NeuronProject:

    def __init__(self):
        self.feature_names = list(PART1_FEATURE_NAMES)
        self.data = pd.DataFrame()
        self.matrix = []
        self.vector_metadata_matrix = []
        self.result = None

        self.clusterer = None
    
    def load_part1_data(self, input_path):
        """Load Result_1.pkl into aligned neuron vectors and metadata.

        Voltage features are converted to mV; firing rate is in Hz and AP
        duration in ms. Missing features are left for Clusterer to filter.
        """
        result = pd.read_pickle(input_path)
        self.data = pd.concat(result.values(), ignore_index=True).drop(columns="FFT")

        voltage_features = ["AP_Threshold", "mean_Vm", "SD_Vm", "FFT_LF", "FFT_HF"]
        self.data[voltage_features] *= 1000

        self.feature_names = list(PART1_FEATURE_NAMES)
        self.matrix = self.data[self.feature_names].to_numpy(dtype=float).tolist()
        self.vector_metadata_matrix = self.data.drop(
            columns=self.feature_names
        ).to_dict(orient="records")
        self.result = None

    def load_part2_data(self, input_path):
        """Append whisking-onset changes to the loaded Part 1 neuron features.

        Match by Cell_Name, retaining project order and any class subset.
        Missing responses remain NaN for clustering-time cleaning. Repeated
        loads replace the two features rather than appending duplicate columns.
        """
        if self.data.empty:
            raise ValueError("Load Part 1 data before calling load_part2_data().")

        result = pd.read_pickle(input_path)
        responses = {}
        for frame in result.values():
            for row in frame.to_dict(orient="records"):
                name = row["Cell_Name"]
                if name in responses:
                    raise ValueError(f"Duplicate Part 2 neuron ID: {name!r}.")
                responses[name] = row

        delta_vm, delta_fr = [], []
        for name in self.data["Cell_Name"]:
            row = responses.get(name)
            if row is None:
                delta_vm.append(float("nan"))
                delta_fr.append(float("nan"))
            else:
                delta_vm.append(1000 * (row["Vm_Amplitude_post"] - row["Vm_Amplitude_pre"]))
                delta_fr.append(row["AP_FiringRate_post"] - row["AP_FiringRate_pre"])

        data = self.data.copy()
        data["Delta_Vm"] = delta_vm
        data["Delta_Firing_Rate"] = delta_fr
        feature_names = list(self.feature_names)
        for name in ("Delta_Vm", "Delta_Firing_Rate"):
            if name not in feature_names:
                feature_names.append(name)
        matrix = data[feature_names].to_numpy(dtype=float).tolist()

        self.data = data
        self.feature_names = feature_names
        self.matrix = matrix
        # Metadata rows already follow the preserved Part 1 neuron order.
        self.result = None

    

    def subset(self, cell_types):
        """Return an independent project containing only the requested cell types.

        Feature rows and metadata retain their order and alignment. Clustering
        then fits its scaler to this subset; the original project is unchanged.
        """
        from copy import deepcopy

        if isinstance(cell_types, str):
            cell_types = [cell_types]
        cell_types = set(cell_types)
        if len(self.matrix) != len(self.vector_metadata_matrix):
            raise ValueError("Feature rows and neuron metadata must be aligned.")
        available = {row["Cell_Type"] for row in self.vector_metadata_matrix}
        unknown = cell_types - available
        if unknown:
            raise ValueError(f"Unknown cell types: {sorted(unknown)}.")
        positions = [
            i for i, row in enumerate(self.vector_metadata_matrix)
            if row["Cell_Type"] in cell_types
        ]
        if not positions:
            raise ValueError("No neurons match the requested cell types.")
        project = NeuronProject()
        project.feature_names = list(self.feature_names)
        project.matrix = deepcopy([self.matrix[i] for i in positions])
        project.vector_metadata_matrix = deepcopy([
            self.vector_metadata_matrix[i] for i in positions
        ])
        if not self.data.empty:
            project.data = self.data.iloc[positions].copy().reset_index(drop=True)
        return project

    def cluster(self, method, k, seed=0):
        
        clusterer = Clusterer(method=method, k=k, seed=seed)
        cluster_result = clusterer.fit(self.matrix, self.vector_metadata_matrix)
        cluster_result.vector_field_names = list(self.feature_names)
        self.result = cluster_result

    
    def evaluate_k_range(self, method, k_range=range(2, 9), runs=20, seed=0):
        """Return score dictionaries for each k without replacing self.result.

        Reuses Clusterer's cleaning, scaling, and repeated-run evaluation.
        Hierarchical clustering is evaluated once per k because it is deterministic.
        """
        clusterer = Clusterer(method=method, seed=seed)
        return clusterer.evaluate_k_range(
            self.matrix,
            self.vector_metadata_matrix,
            ks=k_range,
            runs=runs,
        )
        

    def evaluate_class_recovery(self, method, k_range=range(2, 9), runs=20, seed=0):
        """Return per-run and mean/SD ARIs against the known neuron classes."""
        clusterer = Clusterer(method=method, seed=seed)
        known_labels = [row["Cell_Type"] for row in self.vector_metadata_matrix]
        return clusterer.evaluate_class_recovery(
            self.matrix, known_labels, ks=k_range, runs=runs,
        )

    def representative_class_recovery_results(self, recovery, ks=None):
        """Refit the run nearest each k's mean ARI without replacing self.result.

        Uses the saved seed, scaling and effective algorithm options. The return
        value maps k to ClusterResult; representative_run records the selection.
        Ties are resolved by choosing the first run with the smallest difference.
        """
        evaluations = {row["k"]: row for row in recovery}
        selected_ks = list(evaluations) if ks is None else list(ks)
        representatives = {}
        for k in selected_ks:
            if k not in evaluations:
                raise ValueError(f"No class-recovery evaluation found for k={k}.")
            evaluation = evaluations[k]
            if not all(key in evaluation for key in ("seed", "scale", "options")):
                raise ValueError("Rerun evaluate_class_recovery() to record reproducible fitting settings.")
            if evaluation["n_vectors_before_cleaning"] != len(self.matrix):
                raise ValueError("The neuron count has changed; rerun evaluate_class_recovery().")
            aris = evaluation["class_ari_values"]
            if not aris:
                raise ValueError(f"No per-run ARIs found for k={k}.")
            run_index = min(
                range(len(aris)),
                key=lambda i: abs(aris[i] - evaluation["class_ari_mean"]),
            )
            seed = evaluation["seed"] + run_index
            clusterer = Clusterer(
                method=evaluation["method"], k=k, seed=seed,
                scale=evaluation["scale"], **evaluation["options"],
            )
            result = clusterer.fit(self.matrix, self.vector_metadata_matrix)
            result.vector_field_names = list(self.feature_names)
            result.representative_run = {
                "run_index": run_index,
                "seed": seed,
                "class_ari": aris[run_index],
                "class_ari_mean": evaluation["class_ari_mean"],
            }
            representatives[k] = result
        return representatives

    def evaluate_consensus_class_recovery(
        self, method, k_range=range(2, 9), runs=50, seed=0, threshold=0.9, batches=30,
    ):
        """Sweep seed-batch consensus ARIs and paired tests; preserve self.result."""
        clusterer = Clusterer(method=method, seed=seed)
        return clusterer.evaluate_consensus_class_recovery(
            self.matrix, self.vector_metadata_matrix,
            ks=k_range, runs=runs, threshold=threshold, batches=batches,
        )

    def consensus(self, method, k, runs, threshold):
        """"""
        clusterer = Clusterer(method=method, k=k)
        cluster_result = clusterer.consensus(self.matrix, self.vector_metadata_matrix, runs=runs, threshold=threshold)
        cluster_result.vector_field_names = list(self.feature_names)
        self.result = cluster_result
