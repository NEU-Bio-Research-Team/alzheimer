# Paper and supplement audit

Checked against the main article, not only its abstract:

- Methods: 19 electrodes, 500 Hz, 0.5--45 Hz fourth-order Butterworth filtering,
  linked-mastoid reference and non-overlapping 2-second epochs.
- Spectral analysis: 1,000-sample Hamming windows, 50% overlap, 1,024-point FFT,
  and delta/theta/alpha/beta/gamma bands.
- Connectivity: ordinary WPLI, thresholds 0.10--0.40 in 0.05 steps, nodal
  clustering and efficiency, surrogate normalization and threshold AUC.
- Statistics: Group x Electrode mixed ANOVA, Bonferroni post-hoc threshold
  0.0167, and FieldTrip-style cluster permutation with 5,000 permutations.
- Machine learning: subject LOOCV, SMOTE within training data, LASSO or PCA,
  Gaussian NB/RBF-SVM/XGBoost, with accuracy/AUC/F1 and SHAP reporting.
- Figure 5 reports the graph + LASSO + Gaussian NB result (accuracy 0.8136,
  AUC 0.866). These values are stored as comparison targets, never hard-coded as
  reproduced output.

Supplementary Material 1 was downloaded and checksum-locked. It contains five
supplementary figures (Omega, clustering, spectral post-hoc, nonlinear post-hoc,
and graph post-hoc results). It does not supply the missing PE embedding values,
surrogate generation count/rewiring parameters, or machine-learning
hyperparameters. Those omissions are recorded in `ASSUMPTIONS.md`.

The epoch totals 5,445/3,182/3,182 supplied in the reproduction brief were also
searched verbatim in the article full text and supplement and were not found.
They are therefore labeled external audit targets rather than paper results.
