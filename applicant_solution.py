import json
import gdown
import os

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers

# Download the dataset
url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"
if not os.path.exists(downloaded_file):
    gdown.download(url, downloaded_file, quiet=False, fuzzy=True)
else:
    print(f"{downloaded_file} already exists, skipping download.")

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)

def rank1_from_band_matrix(band_matrix):
    """
    Estimate the strongest spatially coherent rank-1 component
    shared across RX channels.
    """
    cov = band_matrix.conj().T @ band_matrix / band_matrix.shape[0]
    _, vecs = np.linalg.eigh(cov)

    # Principal spatial direction
    shared = band_matrix @ vecs[:, -1]
    denom = np.vdot(shared, shared) + 1e-30

    rank1 = np.column_stack([
        (np.vdot(shared, band_matrix[:, ch]) / denom) * shared
        for ch in range(band_matrix.shape[1])
    ])

    return rank1

def rank1_whitened_from_band_matrix(band_matrix):
    """
    Estimate rank-1 shared interference after channel-wise power normalization.
    This prevents one RX channel from dominating the spatial direction.
    """
    scale = np.sqrt(np.mean(np.abs(band_matrix) ** 2, axis=0, keepdims=True)) + 1e-30
    normalized = band_matrix / scale

    rank1_normalized = rank1_from_band_matrix(normalized)

    return rank1_normalized * scale

def scale_rank1_by_channel_least_squares(rx_after_tx, rank1_interference):
    """
    Scale the estimated rank-1 interference independently for each RX channel.

    The scaling coefficients are obtained by least squares in the scored
    frequency band. This is an algebraic projection: we find the coefficient
    that best matches the residual band component for each channel.
    """
    residual_band = np.column_stack([
        helpers["score_filter"](rx_after_tx[:, ch])
        for ch in range(rx_after_tx.shape[1])
    ])

    component_band = np.column_stack([
        helpers["score_filter"](rank1_interference[:, ch])
        for ch in range(rank1_interference.shape[1])
    ])

    scaled = np.zeros_like(rank1_interference)

    for ch in range(rank1_interference.shape[1]):
        denom = np.vdot(component_band[:, ch], component_band[:, ch]) + 1e-30

        # Complex least-squares coefficient
        alpha = np.vdot(component_band[:, ch], residual_band[:, ch]) / denom

        scaled[:, ch] = alpha * rank1_interference[:, ch]

    return scaled

def your_canceller(tx_n, rx):
    """
    Two-stage interference cancellation:
    1. Remove the TX-driven nonlinear interference using the provided baseline.
    2. Estimate and subtract a spatially coherent rank-1 residual component.
    """
    # Stage 1: provided TX-driven nonlinear cancellation
    rx_after_tx = baseline(tx_n, rx, helpers["fit_tx_prediction"])

    # Stage 2: extract the scored frequency band from the residual
    residual_band = np.column_stack([
        helpers["score_filter"](rx_after_tx[:, ch])
        for ch in range(rx_after_tx.shape[1])
    ])

    rank1_interference = rank1_whitened_from_band_matrix(residual_band)
    rank1_interference = scale_rank1_by_channel_least_squares(
        rx_after_tx,
        rank1_interference
    )

    rx_hat = rx_after_tx - rank1_interference


    return rx_hat

print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
