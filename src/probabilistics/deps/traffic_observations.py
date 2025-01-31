"""Traffic observations class"""

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from probabilistics.deps.helpers import Generator as Gnrt, Process as Proc


class TrafficObservations:
    """Traffic observations class"""

    @staticmethod
    def p_quiet():
        """Calm-traffic"""
        return [
            0.85, 0.1, 0.05,
            0.95, 0.04, 0.01,
            0.95, 0.03, 0.02]

    @staticmethod
    def p_usual():
        """casually-active traffic"""
        return [
            0.2, 0.6, 0.2,
            0.1, 0.7, 0.3,
            0.15, 0.55, 0.3]

    @staticmethod
    def p_busy():
        """extremely busy/congestion"""
        return [
            0.05, 0.25, 0.7,
            0.05, 0.35, 0.6,
            0.01, 0.09, 0.9]

    @staticmethod
    def regimes():
        """Regimes"""
        return [
            np.array(TrafficObservations.p_quiet()).reshape(3, 3),
            np.array(TrafficObservations.p_usual()).reshape(3, 3),
            np.array(TrafficObservations.p_busy()).reshape(3, 3)]

    @staticmethod
    def traffic_data_observe():
        """
        Generate traffic observation
        """
        n = 3
        observations = []
        p_s = []
        traffic_states = []

        for _ in range(100):
            regime = np.random.choice([0, 1, 2])  # pick a random regime
            p = Gnrt.noisify(TrafficObservations.regimes()[regime], noise_factor=0.2)
            p_s.append(p)
            traffic_states.append(regime)
            sequence = Proc.generate_sequence(p, l=1000)
            observations.append(sequence)

        plt.figure(figsize=(25, 6))
        cmap = sns.color_palette("prism", n)

        # visualize first 150 samples of each sequence
        _ = sns.heatmap(np.asarray(observations)[:25, :150], cmap=cmap, annot=False)

        plt.title("Observations")
        plt.show()

        # Select 2 sequences from each regime and visualize
        traffic_states = np.array(traffic_states)
        quiet_observations = np.where(traffic_states == 0)[0][:2]  # time series with quite traffic profile
        usual_observations = np.where(traffic_states == 1)[0][:2]  # usual traffic
        busy_observations = np.where(traffic_states == 2)[0][:2]  # busy traffic
        aggregated_observations = []

        index0 = quiet_observations[0]
        index1 = quiet_observations[1]
        aggregated_observations.append(
            [(p_s[index0], observations[index0][:150]), (p_s[index1], observations[index1][:150])])

        index0 = usual_observations[0]
        index1 = usual_observations[1]

        aggregated_observations.append(
            [(p_s[index0], observations[index0][:150]), (p_s[index1], observations[index1][:150])])

        index0 = busy_observations[0]
        index1 = busy_observations[1]
        aggregated_observations.append(
            [(p_s[index0], observations[index0][:150]), (p_s[index1], observations[index1][:150])])

        return TrafficObservations.regimes()[0], observations, traffic_states, aggregated_observations
