"""Estimator"""

import numpy as np


class Estimator:
    """Estimator class definition"""

    @staticmethod
    def estimate_p(sequence, l=0):
        """
        Function for estimating the stochastic matrix of a given Markov chain realization (observations)
        Optional parameter l can be used for specifying the number of observations to use in estimation
        """
        # make sure the length to be used in estimation does not exceed the available length
        # use entire data available if L is not specified
        ls = len(sequence)
        if l == 0 or l > ls:
            l = ls

        # get the number of distinct states in the sequence (State Space)
        n = np.unique(sequence).shape[0]

        p_hat = np.zeros((n, n))

        # loop through the sequence and count the state transitions
        previous_state = sequence[0]
        for state in sequence[1:l]:
            current_state = state
            p_hat[previous_state, current_state] += 1
            previous_state = current_state

        p_hat = p_hat / l
        p_hat = p_hat / p_hat.sum(axis=1)[:, None]

        return p_hat

    @staticmethod
    def accuracy(sequence, p):
        """
        Accuracy estimation for estimator
        """
        # different values for the parameter to try
        lengths = [50, 100, 200, 500, 1000, 2000, 3000, 5000]

        p_hats = []
        errors = []

        for l in lengths:
            p_hat = Estimator.estimate_p(sequence, l)
            p_hats.append(p_hat)

            # error matrix
            p_diff = p - p_hat

            # Sqrt of sum of all components of the error matrix
            error = np.sqrt(np.sum(p_diff ** 2))
            errors.append(error)

        return lengths, errors
