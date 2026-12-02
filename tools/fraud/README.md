# Private Fraud Analytics Research

Research infrastructure for exact-feature and sketch-based
fraud detection, with planned encrypted evaluation using FHE-rs.

## Dataset
IBM TabFormer synthetic credit-card transactions.

Source revision:
ebb7cd68ee1897599568107740bc452104bbbaf8

Archive SHA-256:
e9f589a0958f40d60f81b1a2e8428db86e00c05755caf44fb055827976c0efa2

Raw data, generated features, models, and experimental
results are stored outside this Git repository.

## Experimental configurations
A: Cleartext, exact features
B: Cleartext, sketches
C: FHE-rs, exact features
D: FHE-rs, sketches

Threshold-FHE extensions are planned for C and D.

## Experimental protocol
Training: 1991-2017
Validation: 2018
Held-out test: 2019
Supplementary holdout: 2020

The frozen experiment manifest is maintained separately
from the source code.

## Current implementation
- Dataset validation and characterization
- Chronological historical feature extraction
- A0 exact-feature linear baseline
- A1 enhanced-feature ablations

The 2019 held-out test has not been used for model selection.

## Limitations
The dataset is synthetic.
Institutional boundaries are simulated.
Current FHE workloads are planned, not yet implemented.
Model training and feature generation currently run in cleartext.
