from scipy.signal import oaconvolve
import numpy as np


def _valid_convolve(Q, T):
    return oaconvolve(Q, T, mode="valid")


def setup(Q, T):
    return


def sliding_dot_product(Q, T):
    return _valid_convolve(np.ascontiguousarray(Q[::-1]), T)
