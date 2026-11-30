# # Pre-processing check: per-image normalisation
# 
# Supplementary check for Sec. 2.1 of the report: evidence for the decision *not* to normalise each image.
# 
# The Olivetti/ORL images are already roughly aligned (frontal, upright, dark homogeneous background) and scaled to [0, 1].
# Here we test whether an additional per-image normalisation (zero mean, unit variance per image) improves the accuracy:
# 
# $$\tilde{\mathbf{x}} = \frac{\mathbf{x} - \bar{x}}{s_x}$$
# 
# **The decision is made with stratified 5-fold cross-validation on the TRAINING data only** (same folds as in the main
# experiment), because the test data must only be used to compute the final accuracy.


import os
import numpy as np
import dimred as dr

X, y, _ = dr.load_data()
X_norm = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)

print(f"Pixel range: {X.min():.2f} to {X.max():.2f}")
print(f"Mean brightness per image: {X.mean(axis=1).min():.2f} to {X.mean(axis=1).max():.2f}")
print(f"Contrast (std) per image:  {X.std(axis=1).min():.2f} to {X.std(axis=1).max():.2f}")


# same 10 splits as in the main experiment; fixed settings so that only the pre-processing changes
# evaluation: CV accuracy on the training data of each split (the test data is NOT used here)
n_splits, m_fixed, p_fixed = 10, 50, 60
methods = [
    ("Baseline: Euclidean, 4096 dims", lambda a, b, c: dr.classify_euclidean(a, b, c)),
    (f"PCA (m={m_fixed}) + Mahalanobis", dr.make_pca_maha(m_fixed)),
    (f"Fisherfaces (p={p_fixed}) + Euclidean", dr.make_fisher(p_fixed)),
]

lines = ["CV accuracy on the training data (mean ± std over 10 splits)",
         f"{'Method':40s} {'raw':>16s} {'per-image norm':>18s}"]
for name, method in methods:
    accs = {}
    for label, data in [("raw", X), ("norm", X_norm)]:
        a = []
        for seed in range(n_splits):
            X_tr, y_tr, _, _ = dr.stratified_split(data, y, n_train=5, seed=seed)   # test part not used
            a.append(dr.cv_accuracy(X_tr, y_tr, method, seed=seed))
        accs[label] = np.array(a)
    lines.append(f"{name:40s} {100*accs['raw'].mean():7.1f} ± {100*accs['raw'].std():.1f} % "
                 f"{100*accs['norm'].mean():9.1f} ± {100*accs['norm'].std():.1f} %")

table = "\n".join(lines)
print(table)

os.makedirs("results", exist_ok=True)
with open("results/preprocessing_check.txt", "w") as f:
    f.write(table + "\n")


# **Conclusion:** the per-image normalisation does not improve the cross-validation accuracy on the training data,
# so the raw [0, 1] images are used in the main experiments.
