import math
import numpy as np

from scipy.fft import next_fast_len
from scipy.special import lambertw
from sdp import pocketfft_r2c_c2r_sdp

# _duccfft replaced _pocketfft in scipy 1.18
try:
    from scipy.fft._duccfft.basic import c2r, r2c
except ModuleNotFoundError:  # pragma: no cover
    from scipy.fft._pocketfft.basic import c2r, r2c


def _optimize_oa_cir_size(m, n):
    """
    Compute a potentially-optimized value for the size of
    circular convolution in overlap-add

    Parameters
    ----------
    m : int
        The length of query

    n : int
        The length of time series

    Returns
    -------
    out : int
        The size of chunk in overlap-add
    """
    N = -(m - 1) * lambertw(-1 / (2 * (m - 1) * math.e), k=-1).real
    N = next_fast_len(math.ceil(N), real=True)

    # For the computed N, we measure the number of chunks,
    # and recompute N to obtain smaller `N` if possible
    # Example:
    # n = 100
    # m = 6
    # N = 45
    # chunk_size = N - (m-1) = 40
    # n_chunk = ceil(n/chunk_size) = 3
    # N = ceil(n/n_chunk) + m - 1 = 39
    # next_fast_len(40, real=True) = 40
    # 40 is smaller than 45, the original N
    n_chunks = math.ceil(n / (N - (m - 1)))
    return next_fast_len(math.ceil(n / n_chunks) + (m - 1), real=True)


def _valid_oa_convolve(Q, T, chunk_size):
    """
    Compute the valid convolution between Q and T using the overlap-add method.

    `T` is split into non-overlapping chunks of `chunk_size` elements
    (the last chunk may be shorter). Each chunk is fully convolved with `Q`,
    and the chunk results are summed at their proper offsets (overlap-add),
    which gives the full linear convolution between `Q` and `T`. Finally,
    only the "valid" part is kept.

    Parameters
    ----------
    Q : numpy.ndarray
        Query array or subsequence

    T : numpy.ndarray
        Time series or sequence

    chunk_size : int
        Number of elements of `T` in each chunk. Must be at least 1.

    Returns
    -------
    out : numpy.ndarray
        The valid convolution between Q and T, of length `len(T) - len(Q) + 1`.
    """
    m = len(Q)
    n = len(T)
    num_chunks = math.ceil(n / chunk_size)
    next_divisble_n = num_chunks * chunk_size

    # Zero-pad T so the last chunk is full-sized, then view it as
    # (num_chunks, chunk_size). This padding only makes the chunks equal-sized;
    T_padded = np.empty(next_divisble_n, dtype=np.float64)
    T_padded[:n] = T
    T_padded[n:] = 0.0
    chunks = T_padded.reshape(num_chunks, chunk_size)

    # Compute full convolution between each chunk and Q:
    # The full linear conv between a chunk (of length `chunk_size`) and Q
    # (of length `m``) has length `N = chunk_size + m - 1`. This can be
    # computed via N-circular convolution, i.e.
    # c2r(
    #   False,
    #   r2c(True, chunk, n=N) * r2c(True, Q, n=N)
    # )
    # Instead of performing the operation above for each chunk seperately,
    # we can compute the RFFT of (padded) Q only once. Also, r2c accepts 2D
    # array, so we can call it once for computing RFFT of each (padded) chunk
    # c2r also accepts 2D array, which allows us to call it once when
    # converting per-chunk convolution from frequency domain to time
    N = chunk_size + m - 1
    chunk_convs = c2r(
        False,
        r2c(True, chunks, n=N, axis=-1) * r2c(True, Q, n=N),
        n=N,
        axis=-1,
    )  # shape: (num_chunks, N)

    # full convolution between Q and T_padded
    out = np.zeros(next_divisble_n + m - 1, dtype=np.float64)
    for i, chunk_conv in enumerate(chunk_convs):
        start = i * chunk_size
        out[start : start + N] += chunk_conv

    # Keep only the "valid" part, where Q fully overlaps T (length: n - m + 1).
    # Anything at index >= n involves the zero padding and is discarded.
    return out[m - 1 : n]


def _valid_convolve(Q, T, chunk_size=None):
    """
    Compute the valid convolution between Q and T.

    The overlap-add method is used unless `chunk_size` is smaller than 1
    or covers all of `T`, in which case no chunking is done.

    Parameters
    ----------
    Q : numpy.ndarray
        Query array or subsequence.

    T : numpy.ndarray
        Time series or sequence.

    chunk_size : int, default None
        Number of elements of `T` in each chunk of the overlap-add method.
        If `None` (default), it will automatically be set to a
        potentially-optimal value

    Returns
    -------
    out : numpy.ndarray
        The valid convolution between Q and T, of length
        `len(T) - len(Q) + 1`.

    Notes
    -----
    The valid convolution between ``Q`` and ``T`` is equivalent to
    the sliding dot product between Q[::-1] and T. So, similarly,
    to calculate the sliding dot product between Q and T, one can
    calculate the valid convolution between Q[::-1] and T.
    """
    m = len(Q)
    n = len(T)
    if chunk_size is None:
        N = _optimize_oa_cir_size(m, n)
    else:
        N = chunk_size + m - 1

    next_fast_n = next_fast_len(n, real=True)
    if N < next_fast_n:
        # ToDo: Maybe add check for approx cost ratio < 1.0
        return _valid_oa_convolve(Q, T, N - (m - 1))

    return pocketfft_r2c_c2r_sdp._valid_convolve(Q, T)


def setup(Q, T):
    return


def sliding_dot_product(Q, T, chunk_size=None):
    """
    Compute the sliding dot product between Q and T.

    Parameters
    ----------
    Q : numpy.ndarray
        Query array or subsequence.

    T : numpy.ndarray
        Time series or sequence.

    chunk_size : int, default None
        Number of elements of `T` per chunk in the overlap-add convolution.
        See `_valid_convolve`.

    Returns
    -------
    out : numpy.ndarray
        The sliding dot product between Q and T, of length
        `len(T) - len(Q) + 1`.
    """
    if len(Q) == len(T):
        # Only one window, so the result is a single dot product
        return np.array([np.dot(Q, T)])

    # Convolution is a flip-and-slide. So, flipping Q first turns the
    # convolution into a sliding dot product.
    return _valid_convolve(Q[::-1], T, chunk_size=chunk_size)
