"""Process modelling class"""

import numpy as np


class Process:
    """Process class definition"""

    def __init__(self):
        pass

    @staticmethod
    def iterate_process(current_state, p):
        """
        :param current_state: current state of process
        :param p: overall matrix data
        :return:
        """
        x, y = p.shape
        if x != y:
            raise ValueError('State transition matrix needs to be a square matrix')

        if current_state >= x:
            raise ValueError(f"Current state should be a in {range(x)}")

        if current_state < 0:
            raise ValueError('Current state should be a positive integer')

        # Get the row with index of the current state, mask other rows out
        # That row is the multinomial  probability mass function, that lists the
        # discrete probability values for transitioning to target states from the current state
        pmf = np.ma.masked_values((p[current_state]), 0.0)

        cdf = np.cumsum(pmf)  # Compute cdf from pmf
        cdf = np.insert(cdf, 0, 0)  # Insert 0 to the 0th position

        r = np.random.uniform(0.0, 1.0)  # Sample from uniform [0,1]
        m = (np.where(cdf < r))[0]  # Get indices of elements with value less than 'r'
        next_state = m[len(m) - 1]  # Next state is the
        return next_state

    @staticmethod
    def generate_sequence(p, l=1000):
        """
        :param p: matrix
        :param l: process len
        :return: return generated process samples
        """
        state = 0
        sequence = []

        for _ in range(l):
            # Appending each new sample to the array to obtain a time-series
            sequence.append(state)
            state = Process.iterate_process(state, p)

        return sequence
