"""Data generator for probabilistic models"""

import numpy as np


class Generator:
    """Generator class definition"""

    @staticmethod
    def generate_p(n: int = 3):
        """
        Generates a stochastic matrix with the specified size
        :type n: object
        :return returns stochastic matrix
        """
        p = np.random.rand(n, n)
        # Divide each row by sum of the entire row to normalize row to 1
        p = p / p.sum(axis=1)[:, None]
        return p

    @staticmethod
    def noisify(base_p, noise_factor=0.05):
        """
        Adds random noise to given matrix
        :param noise_factor: noise scaling factor
        :type base_p: base signal
        :return returns noisy signal
        """
        (_, n) = base_p.shape
        p = np.random.rand(n, n)
        # Divide each row by sum of the entire row to normalize row to 1
        sampled = base_p + p * noise_factor
        sampled = sampled / sampled.sum(axis=1)[:, None]
        return sampled

    @staticmethod
    def generate_noisy(n=3, noise_factor=0.05):
        """Generate noisy data"""
        return Generator.noisify(Generator.generate_p(n), noise_factor)
