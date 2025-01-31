"""Probabilistic program implementation"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from probabilistics.deps.helpers import Generator as Gen, Process as Proc, Estimator as Es
from probabilistics.deps import Plotter as Plot, TrafficObservations as To
from program_base.program import Program


class ProbabilisticProgram(Program):
    """Probabilistic program implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Preparing program")

    # pylint: disable = R0914
    def run(self):
        """
        Base run function for program class
        """
        super().run()

        n = 3  # |StateSpace|
        l = 250  # Length of sequence (# of measurements)

        np.random.seed(2)  # random seed for reproducibility
        p = Gen.generate_p(n)  # distribution for markov chain
        traffic = Proc.generate_sequence(p, l)
        Plot.plot_sequence(p, traffic)
        regime, observations, traffic_states, agg_observations = To.traffic_data_observe()
        self.plot_observations(agg_observations)

        p = Gen.noisify(regime, noise_factor=0.2)
        seq = Proc.generate_sequence(p, l=5000)

        p_hat = Es.estimate_p(seq)

        p_figure = Plot.get_matrix_figure(p, h=175, title='Original')
        p_hat_figure = Plot.get_matrix_figure(p_hat, h=175, title='Estimated')
        Plot.plot_row(p_figure, p_hat_figure)

        lengths, errors = Es.accuracy(seq, p)
        Plot.plot_estimation_error(lengths, errors)

        l = 1000
        p_hats = []

        for observation in observations:
            p_hat = Es.estimate_p(observation, l)
            p_hats.append(p_hat.flatten())

        xx = np.array(p_hats)

        # Create a dataframe for investigating the values
        x_df = pd.DataFrame(xx, columns=['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7', 'f8', 'f9'])
        x_df.head()

        pca = PCA(n_components=2)

        p_components = pca.fit_transform(xx)

        print(pca.explained_variance_ratio_)
        print(pca.singular_values_)

        Plot.plot_pca_results(traffic_states=traffic_states, p_components=p_components)

    @staticmethod
    def plot_observations(observations):
        """plot observations"""
        for observation in observations:
            Plot.plot_sequence(observation[0][0], observation[0][1])
            Plot.plot_sequence(observation[1][0], observation[1][1])
