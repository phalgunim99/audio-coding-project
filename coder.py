"""Pre-filter audio coder: pre-filter -> uniform quantiser -> inverse post-filter.

The pre-filter B(z) is a monic FIR filter. It is built from reflection coefficients in (-1, 1), so it is always
minimum phase and the decoder's post-filter 1/B(z) is always stable. The quantiser has a fixed bit depth, and its step
is set from the peak of the pre-filtered signal, so every filter is compared at the same bit rate.
"""
import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly
from pesq import pesq

SR = 16000
K_MAX = 0.95  # reflection coefficients are limited to [-K_MAX, K_MAX]


def load(path):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    return x / (np.max(np.abs(x)) + 1e-12) * 0.9


def reflection_to_fir(k):
    """Step-up recursion: reflection coefficients -> monic minimum-phase FIR [1, b1, ..., bP]."""
    a = np.array([1.0])
    for ki in k:
        a_ext = np.concatenate([a, [0.0]])
        a = a_ext + ki * a_ext[::-1]
    return a


def quantise(y, bits):
    """Mid-rise uniform quantiser over the peak range of y, with 2**bits levels (like normalised PCM)."""
    level = np.max(np.abs(y)) + 1e-12
    step = 2 * level / 2 ** bits
    q = (np.floor(np.clip(y, -level, level - 1e-12) / step) + 0.5) * step
    return q


def code(x, b, bits):
    y = lfilter(b, [1.0], x)
    return lfilter([1.0], b, quantise(y, bits))


def snr_db(x, x_hat):
    return 10 * np.log10(np.sum(x ** 2) / (np.sum((x - x_hat) ** 2) + 1e-20))


def pesq_wb(x, x_hat):
    return pesq(SR, x, np.clip(x_hat, -1, 1), "wb")


def score(signals, k, bits):
    """Mean wideband PESQ and mean SNR of the decoded signals for reflection coefficients k."""
    b = reflection_to_fir(k)
    p, s = [], []
    for x in signals:
        x_hat = code(x, b, bits)
        p.append(pesq_wb(x, x_hat))
        s.append(snr_db(x, x_hat))
    return float(np.mean(p)), float(np.mean(s))
