from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def text_to_7bit_bits(text):
    """Represent an ASCII string as a one-dimensional 7-bit, MSB-first array."""
    if not text.isascii():
        raise ValueError("Only ASCII text is supported by this helper.")
    return np.array(
        [(ord(character) >> shift) & 1
         for character in text
         for shift in range(6, -1, -1)],
        dtype=np.uint8,
    )


def int_to_bits(value, width):
    """Represent a nonnegative integer as a fixed-width, MSB-first bit array."""
    if value < 0 or value >= 2**width:
        raise ValueError("Integer does not fit in the requested bit width.")
    return np.array([(value >> shift) & 1 for shift in range(width - 1, -1, -1)], dtype=np.uint8)


def bits_to_int(bits):
    """Convert an MSB-first bit sequence to an integer."""
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_snr_db(reference, estimate):
    """Compute waveform SNR after truncating signals to their common length."""
    reference = np.asarray(reference, dtype=float).reshape(-1)
    estimate = np.asarray(estimate, dtype=float).reshape(-1)
    common_length = min(len(reference), len(estimate))
    if common_length == 0:
        raise ValueError("Cannot compute SNR for empty signals.")
    reference = reference[:common_length]
    estimate = estimate[:common_length]
    error = estimate - reference
    return float(10 * np.log10((np.sum(reference**2) + 1e-15) / (np.sum(error**2) + 1e-15)))