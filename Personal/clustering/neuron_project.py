import pandas as pd
from clusterer import Clusterer

class NeuronProject:

    def __init__(self):
        self.feature_names = [
            "Firing_Rate", "AP_Threshold", "AP_Duration", "mean_Vm",
            "SD_Vm", "FFT_LF", "FFT_HF",
        ]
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

        self.matrix = self.data[self.feature_names].to_numpy(dtype=float).tolist()
        self.vector_metadata_matrix = self.data.drop(
            columns=self.feature_names
        ).to_dict(orient="records")
        self.result = None

    

    def cluster(self, method, k, seed=0):
        
        clusterer = Clusterer(method=method, k=k, seed=seed)
        cluster_result = clusterer.fit(self.matrix, self.vector_metadata_matrix)
        self.result = cluster_result

    
    def evaluate_k_range(self, method, k_range, runs):
        """"""
    

    def consensus(self, method, k, runs):
        """"""
        clusterer = Clusterer(method=method, k=4)
        cluster_result = clusterer.consensus(self.matrix, self.vector_metadata_matrix)
        self.result = cluster_result
