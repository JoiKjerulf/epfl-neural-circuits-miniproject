from neuron_project import NeuronProject




myproject = NeuronProject()

myproject.load_part1_data("Results/Result_1.pkl")

myproject.cluster("kmeans", 4)