# Face Recognition with PCA and LDA (Eigenfaces vs. Fisherfaces)

A from-scratch NumPy/SciPy implementation of **PCA (Eigenfaces)** and **PCA + LDA (Fisherfaces)**
combined with minimum-distance classifiers (Euclidean and Mahalanobis), evaluated on the
ORL / Olivetti face database (40 persons × 10 images, 64 × 64 pixels).

The focus is a clean evaluation protocol and an explanation of *why* the methods behave as they do,
in particular why the Mahalanobis classifier collapses when too many dimensions are kept.

**Full write-up:** [report/report.pdf](report/report.pdf)

![Test accuracy vs. dimensionality](figures/acc_all_10_splits.png)

## Results

5 training / 5 test images per person, mean ± std over 10 random stratified splits.
The hyperparameters $p$ and $m$ are chosen by 5-fold cross-validation **inside the training set**;
the test set is only used to report the final accuracy.

| Method | Chosen (median) | Test accuracy |
|---|---|---|
| Baseline: Euclidean, 4096 pixels | – | 80.2 ± 3.3 % |
| PCA + Mahalanobis | $m = 50$ | 94.8 ± 1.4 % |
| Fisherfaces: PCA + LDA + Euclidean | $p = 55$, $m = 39$ | 95.0 ± 1.4 % |

Full per-split results: [`results/summary.txt`](results/summary.txt).

## Methods

With the training mean $\boldsymbol{\mu}$, PCA projects onto the leading eigenvectors of the total scatter matrix

$$
\mathbf{S}_t = \frac{1}{q}\sum_{j=1}^{q}(\mathbf{x}_j-\boldsymbol{\mu})(\mathbf{x}_j-\boldsymbol{\mu})^{T}.
$$

LDA maximises the ratio of between-class to within-class scatter,
$\mathbf{S}_b\mathbf{w} = \lambda\,\mathbf{S}_w\mathbf{w}$. Because $\operatorname{rank}(\mathbf{S}_w) \le q-c$,
the data is first reduced by PCA to $p \le q-c$ dimensions (Fisherfaces).

Classification uses the nearest class mean, either with the Euclidean distance or with the Mahalanobis distance
based on the pooled within-class covariance. In the eigenbasis of that covariance,

$$
d^2(\mathbf{z}, \boldsymbol{\mu}_i) = \sum_{k=1}^{m}\frac{\big(\mathbf{v}_k^{T}(\mathbf{z}-\boldsymbol{\mu}_i)\big)^2}{\lambda^{w}_k},
$$

so directions with small estimated eigenvalues $\lambda^{w}_k$ get a large weight. With only 200 training images these
small eigenvalues are underestimated by up to four orders of magnitude, which explains the collapse of the
Mahalanobis classifier for large $m$:

![Eigenvalue reliability](figures/eigenvalue_reliability.png)

![Eigenfaces and Fisherfaces](figures/eigenfaces_fisherfaces.png)

## Repository structure

| File | Content |
|---|---|
| `dimred.py` | All methods: data loading, splits, PCA, LDA, classifiers, cross-validation |
| `experiments.ipynb` / `experiments.py` | Runs all experiments and creates the figures (same content as notebook and script) |
| `preprocessing_check.ipynb` / `.py` | Checks whether per-image normalisation helps (CV on training data only) |
| `figures/`, `results/` | Generated figures and numeric results |
| `report/report.pdf`, `report/main.tex` | Write-up of the method and the results (PDF and LaTeX source) |

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab experiments.ipynb     # or: python experiments.py
```

The dataset is downloaded automatically by `sklearn.datasets.fetch_olivetti_faces` on the first run.
All splits and folds use fixed seeds (0–9), so the results are reproducible.
Tested with Python 3.14, NumPy 2.5, SciPy 1.18, scikit-learn 1.9 and Matplotlib 3.11.

## References

- M. Turk and A. Pentland, "Eigenfaces for recognition," *J. Cognitive Neuroscience*, 3(1), 1991.
- P. N. Belhumeur, J. P. Hespanha and D. J. Kriegman, "Eigenfaces vs. Fisherfaces," *IEEE TPAMI*, 19(7), 1997.
- X. D. Jiang, B. Mandal and A. Kot, "Eigenfeature regularization and extraction in face recognition," *IEEE TPAMI*, 30(3), 2008.
- F. S. Samaria and A. C. Harter, "Parameterisation of a stochastic model for human face identification," *IEEE WACV*, 1994 (ORL dataset).

## License

[MIT](LICENSE)
