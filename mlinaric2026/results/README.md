# Result status

The paper targets for AD/FTD are ROC-AUC 0.6510 for the full stacked model and
0.7065 for the best single base model (delta cross-correlation, Log-Euclidean
FgMDM). These are reference values, not locally generated values.

Verification completed in this workspace:

- all 88 derivative files match the ds004504 v1.0.5 SHA-256 manifest;
- 12 unit/compatibility tests pass;
- real-data extraction passed for `sub-001` (AD) and `sub-066` (FTD);
- the default AutoReject smoke run retained 117/119 epochs for `sub-001` and
  109/109 epochs for `sub-066`;
- generated 19×19 matrices were finite and strictly SPD.

The full 59-subject extraction, base LOSOCV grid, and nested stacked LOSOCV have
not been executed in this working copy because they require thousands of FgMDM
fits. Running the commands in the main README writes the numerical reproduction
CSV files into this directory.

