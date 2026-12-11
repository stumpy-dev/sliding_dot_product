import math
import numpy as np
import warnings

from scipy.fft import next_fast_len
from scipy.special import lambertw
from sdp import pocketfft_r2c_c2r_sdp, scipy_oaconvolve_sdp

# _duccfft replaced _pocketfft in scipy 1.18
try:
    from scipy.fft._duccfft.basic import c2r, r2c
except ModuleNotFoundError:  # pragma: no cover
    from scipy.fft._pocketfft.basic import c2r, r2c


def _approx_cost_convolve(N):
    """
    Returns an approximate cost of arithmetic operations
    required for calculating an N-circular convolution

    Parameters
    ----------
    N : int
        The length of input and output arrays in
        N-circular convolution

    Returns
    -------
    out : float
        An approximate cost of arithmetic operations
        required for calculating an N-circular convolution

    Notes
    -----
    A single N-circular convolution between Q and T
    can be computed as follows:

    IRFFT(
        RFFT(Q')
        * RFFT(T')
    )
    where Q' and T', respectively, correspond to
    Q and T, each padded with 0s (if needed) till
    their lengths become N. The arithmetic cost of
    operation consists of the following items:
    * cost of computing RFFT for Q'
    * cost of computing RFFT for T'
    * cost of multiplying the two RFFTs
    * cost of using IRFFT to get outcome in time domain

    When N is exact power of two, and the algorithm is radix-two
    Cooley-Tukey, FFT requires (N/2)*log2(N) number of complex
    multiplications [1]. For real-valued array, RFFT can be used,
    and its cost is roughly half of the cost of FFT [2]. So, for RFFT
    (and similarly for IRFFT), the operation cost can be modeled as
    (N/4)*log2(N). It is also assumed that, when N is NOT exact power of two,
    the operation cost of N-circular convolution can still be estimated by
    the same model. The costs are as follows:

    * cost of computing RFFT for Q      --> (N/4)*log2(N)
    * cost of computing RFFT for T      --> (N/4)*log2(N)
    * cost of multiplying the two RFFTs --> N/2
    * cost of using IRFFT               --> (N/4)*log2(N)

    [1] Rowell, D. & Massachusetts Institute of Technology (2008).
    Signal processing: continuous and discrete (Lecture 11).
    MIT OpenCourseWare.
    https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/19d7d8714e21683929fd97ead7e45e94_lecture_11.pdf

    [2] H. Sorensen, D. Jones, M. Heideman and C. Burrus,
    "Real-valued fast Fourier transform algorithms,"
    in IEEE Transactions on Acoustics, Speech, and Signal Processing,
    vol. 35, no. 6, pp. 849-863, June 1987, doi: 10.1109/TASSP.1987.1165220.
    """
    c = (N / 4) * math.log2(N)

    return c + (c + c + N / 2)


def _approx_cost_oa_convolve(N, num_chunks):
    """
    Returns an approximate cost of arithmetic operations
    required for overlap-add where `num_chunks` N-circular
    convolutions are required. See 'Notes'
    below for details.

    Parameters
    ----------
    N : int
        The length of input and output arrays in circular convolution

    num_chunks : int
        The number of chunks in overlap-add

    Returns
    -------
    out : float
        An approximate operation cost of overlap-add

    Notes
    -----
    The N-circular convolution can be computed as follows:

    IRFFT(
        RFFT(Q')
        * RFFT(T')
    )

    where Q' and T', respectively, correspond to
    Q and T, each padded with 0s (if needed) till
    their lengths become N.

    When N is exact power of two, and the algorithm is radix-two
    Cooley-Tukey, FFT requires (N/2)*log2(N) number of complex
    multiplications [1]. For real-valued array, RFFT can be used,
    and its cost is roughly half of the cost of FFT [2]. So,
    the cost of RFFT (and similarly IRFFT) can be modeled as
    `(N/4)*log2(N)`.

    The overlap-add operation consists of:

    * cost of computing RFFT for Q        --> (N/4)*log2(N)  # once
    * cost of computing RFFT for a chunk  --> (N/4)*log2(N)  # per chunk
    * cost of multiplying the two RFFTs   --> N/2            # per chunk
    * cost of using IRFFT                 --> (N/4)*log2(N)  # per chunk

    [1] Rowell, D. & Massachusetts Institute of Technology (2008).
    Signal processing: continuous and discrete (Lecture 11).
    MIT OpenCourseWare.
    https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/19d7d8714e21683929fd97ead7e45e94_lecture_11.pdf

    [2] H. Sorensen, D. Jones, M. Heideman and C. Burrus,
    "Real-valued fast Fourier transform algorithms,"
    in IEEE Transactions on Acoustics, Speech, and Signal Processing,
    vol. 35, no. 6, pp. 849-863, June 1987, doi: 10.1109/TASSP.1987.1165220.
    """
    c = (N / 4) * math.log2(N)

    return c + num_chunks * (c + c + N / 2)


def _optimize_oa_cir_size(m, n):
    """
    Compute a potentially-optimized value for the size of
    circular convolution in overlap-add.

    Parameters
    ----------
    m : int
        The length of query

    n : int
        The length of time series

    Returns
    -------
    out : int
        The size of circular convolution (per chunk) in overlap-add.

    Notes
    -----
    The cost of overlap-add is as follows (See Notes in _approx_cost_oa_convolve):

    c_oa = (N/4) * log2(N) + num_chunks * ((N/4) * log2(N) + (N/4) * log2(N) + N/2)
    where num_chunks is ceil(n / (N - (m-1))).

    When num_chunks is large, the one-time cost of RFFT for Q can be ignored,
    and the ceil operator can be relaxed. Therefore:

    c_oa = (n / (N - m + 1)) * N/2 * (log2(N) + 1)  # simplified equation

    So, to minimize c_oa, one needs to find the optimal solution that
    minimizes `(1/(N-m+1)) * N * (log2(N) + 1)`. Note that the constant
    factors "n" and "1/2" have no impact on the optimal value of N.

    Objective:
    Min f(N), where f(N) = N * (log2(N) + 1) / (N - m + 1)

    To find optimal solution, we can solve d(f(N))/dN = 0
    See:
    https://github.com/scipy/scipy/blob/54ef5423f2e4376230ec3bfda6912a07a50958e3/scipy/signal/_signaltools.py#L758-L809

    and that gives us `N = -K*W(-1/(2*e*K))`, where K=m-1
    and W is the Lambert W function (branch -1)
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
    next_divisbile_n = num_chunks * chunk_size

    # Zero-pad T so the last chunk is full-sized, then view it as
    # (num_chunks, chunk_size). This padding only makes the chunks equal-sized;
    # it does not affect the result.
    T_padded = np.empty(next_divisbile_n, dtype=np.float64)
    T_padded[:n] = T
    T_padded[n:] = 0.0
    chunks = T_padded.reshape(num_chunks, chunk_size)

    # Compute full convolution between each chunk and Q:
    # The full linear conv between a chunk (of length `chunk_size`) and Q
    # (of length `m`) has length `N = chunk_size + m - 1`. This can be
    # computed via N-circular convolution, i.e.
    # c2r(
    #   False,
    #   r2c(True, chunk, n=N) * r2c(True, Q, n=N)
    # )
    # Instead of performing the operation above for each chunk separately,
    # we can compute the RFFT of (padded) Q only once. Also, r2c accepts 2D
    # array, so we can call it once for computing several RFFTs, each for a
    # (padded) chunk. c2r also accepts 2D array. So, it can be called once
    # when converting per-chunk convolution from frequency to time domain
    N = chunk_size + m - 1
    chunk_convs = c2r(
        False,
        r2c(True, chunks, n=N, axis=-1) * r2c(True, Q, n=N),
        n=N,
        axis=-1,
    )  # shape: (num_chunks, N)

    # full convolution between Q and T_padded
    out = np.zeros(next_divisbile_n + m - 1, dtype=np.float64)
    for i, chunk_conv in enumerate(chunk_convs):
        start = i * chunk_size
        out[start : start + N] += chunk_conv

    # Keep only the "valid" part, where Q fully overlaps T (length: n - m + 1).
    # Anything at index >= n involves the zero padding and is discarded.
    return out[m - 1 : n]


def _valid_convolve(Q, T, chunk_size=None):
    """
    Compute the valid convolution between Q and T.

    When chunk_size is None (default), a potentially-optimal
    value for `chunk_size` is computed for overlap-add.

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
    """
    m = len(Q)
    n = len(T)
    next_fast_n = next_fast_len(n, real=True)
    if chunk_size is None:
        N = _optimize_oa_cir_size(m, n)
        n_chunks = math.ceil(n / (N - (m - 1)))
        oa_cost = _approx_cost_oa_convolve(N, n_chunks)
        one_shot_cost = _approx_cost_convolve(next_fast_n)
        if oa_cost >= one_shot_cost:
            N = next_fast_n
    else:
        N = chunk_size + m - 1

    if N < next_fast_n:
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
    try:
        if len(Q) == len(T):
            # Only one window, so the result is a single dot product
            return np.array([np.dot(Q, T)])

        # Convolution can be seen as a FLIP-and-SLIDE process in time domain.
        # So, to achieve the sliding dot product between Q and T,
        # the convolution between Q[::-1] and T can be calculated instead.
        # Note that the input to convolution is Q[::-1] (NOT Q) so that
        # the "FLIP" part in the FLIP-and-SLIDE process changes it back to
        # Q, and then the "SLIDE" part gives the sliding dot product
        # between Q and T.
        return _valid_convolve(Q[::-1], T, chunk_size=chunk_size)

    except Exception as e:  # pragma: no cover
        # Fallback
        msg = (
            "scipy_oaconvolve is used because _valid_oa_convolve "
            + f"failed with this error:\n{e}"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return scipy_oaconvolve_sdp.sliding_dot_product(Q, T)
