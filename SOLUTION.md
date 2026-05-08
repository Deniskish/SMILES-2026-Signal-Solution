# SMILES-2026 Signal Interference Cancellation Solution

## Overview

This solution implements a multi-stage interference cancellation pipeline for the SMILES-2026 Signal Interference Cancellation task.

The task is to recover a cleaner received signal `rx_hat` from the corrupted received signal `rx`, using the known transmitted signals `tx`. The received signal contains interference caused by the device's own transmission, as well as an additional spatially coherent external interference source shared across the receive channels.

## Method

The final solution uses three main stages.

### 1. TX-driven nonlinear baseline cancellation

First, I apply the provided baseline model. This stage estimates the interference component that can be explained by nonlinear combinations of the transmitted signals and subtracts it from the received signal.

This removes the main TX-driven interference component.

### 2. Whitened rank-1 residual interference estimation

After the baseline cancellation, the residual signal still contains a spatially coherent component shared across the RX channels.

To estimate this component, I first apply the provided score-band filter to the residual signal. Then I normalize the RX channels by their average power before estimating the rank-1 spatial component. This whitening step prevents the strongest RX channel from dominating the shared spatial direction estimation.

The rank-1 component is estimated from the covariance matrix of the normalized residual band signal.

### 3. Per-channel least-squares scaling

The estimated rank-1 component is then scaled independently for each RX channel. The scaling coefficients are obtained using complex least squares in the scored frequency band.

This allows the shared interference waveform to be matched more accurately to each receive channel before subtraction.

## Results

The provided baseline achieves approximately:

```text
Average score: 4.02 dB
The final solution achieves approximately:
Average score: 9.63 dB

How to reproduce
Create a Python environment and install the required packages: pip install numpy scipy gdown, python applicant_solution.py.

This will produce results.json with the baseline and final solution metrics.