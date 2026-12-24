# Assumptions and unresolved reporting gaps

The article and Supplementary Material 1 were both inspected. The supplement is
a DOCX containing five figures only; it does not provide additional numerical
method parameters.

## Data and preprocessing

- The article does not identify an OpenNeuro snapshot. The local reproducible
  input is explicitly locked to ds004504 v1.0.9. This version is not attributed
  to the authors.
- The supplied derivatives are used because reproducing EEGLAB ASR, ICA and
  ICLabel exactly is impossible from the reported information. ASR threshold,
  ICA settings and ICLabel rejection thresholds remain **UNREPORTED**.
- Raw BIDS metadata says reference `A1 A2`, but A1/A2 are not channels in either
  raw or derivative `.set` files. The exact derivative reference cannot be
  independently reconstructed or verified.
- The derivatives are already cleaned and band-limited. An additional 0.5–45 Hz
  filter is disabled to avoid undocumented double filtering. Band filters use a
  fourth-order zero-phase Butterworth SOS; zero-phase and edge padding are
  assumptions.
- The reproduction brief's counts AD=5,445, FTD=3,182 and HC=3,182 do not occur
  in the Cai article or its supplement. They are incompatible with the article's
  2-second epochs and match 5-second segmentation. They are retained only as
  external audit targets, never forced by truncating data.

## Feature definitions

- Spectral power is absolute PSD integrated by trapezoidal rule. Relative power
  is implemented as a sensitivity mode because the paper does not specify the
  unit.
- Permutation entropy parameters are **UNREPORTED**. The transparent default is
  embedding dimension `m=3`, delay `tau=1`, normalized by `ln(m!)`.
- Standard Omega complexity is one whole-head effective-rank value per band. It
  cannot produce an electrode topography, although the paper shows one. This
  reproduction does not invent an electrode-wise Omega definition.
- WPLI is ordinary (not debiased squared) WPLI across 2-second epoch Fourier
  observations.
- Thresholds 0.10–0.40 are interpreted as proportional graph density. The paper
  does not state whether they are density or absolute weight thresholds.
- GRETNA's exact Markov wiring settings are **UNREPORTED**. We use 100 binary
  degree-preserving surrogates and ten attempted edge swaps per empirical edge.
  Both values are configurable.
- Disconnected node pairs contribute zero to global/nodal efficiency. Graph AUC
  uses trapezoidal integration over density without range normalization.

## Statistics and machine learning

- Cluster adjacency uses Delaunay triangulation of standard 10–20 2-D positions,
  matching the description but not FieldTrip's exact neighbour template.
- Positive class is FTD; the paper does not state a positive-class convention.
- LASSO is L1 logistic regression with `C=0.1`; PCA retains 95% variance.
  GNB/SVM/XGBoost/SMOTE settings in `config.yaml` are **UNREPORTED** assumptions.
- The paper reports Python 3.8 and scikit-learn 1.4.2. The reproduction run uses
  Python 3.11 and locks scikit-learn 1.4.2; the Python-version difference remains
  explicit and may affect numerical results.
- `paper_style` applies the article's global group-derived candidate filter and
  is explicitly leakage-prone. `audited` fits scaler, SMOTE, LASSO/PCA and model
  only within each outer training fold. Their results are never pooled together.

