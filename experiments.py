# # Dimensionality Reduction for Face Classification
# 
# **Face recognition with PCA and LDA** – ORL / Olivetti faces (40 persons × 10 images, 64×64 pixels)
# 
# All functions live in `dimred.py`. This notebook only runs the experiments and creates the figures for the report.
# 
# **Notation:** $n = 4096$ image dimensionality, $q$ number of training images, $c = 40$ classes, $m$ reduced dimensionality used by the classifier, $p$ number of PCA dimensions kept before LDA.


# ## 0. Setup
# 
# **Locally (PyCharm / VS Code):** just run the cell.
# 
# **In Google Colab:** first upload `dimred.py` via the folder icon on the left, then run the cell.


import os
import numpy as np
import matplotlib.pyplot as plt

import dimred as dr

# light style with white background for all figures, independent of the IDE theme (e.g. PyCharm dark mode)
plt.style.use("default")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.edgecolor": "white",
                     # figures are created at their final size in the report, so 8 pt stays readable
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "savefig.dpi": 300, "savefig.bbox": "tight"})

os.makedirs("figures", exist_ok=True)   # folder for the report figures
os.makedirs("results", exist_ok=True)   # folder for numeric results

# fixed colours so that every method looks the same in all figures
COL = {"pca_euc": "tab:blue", "pca_maha": "tab:orange", "lda_euc": "tab:green", "lda_maha": "tab:red"}


# ## 1. Data and train/test split


X, y, images = dr.load_data()
X_train, y_train, X_test, y_test = dr.stratified_split(X, y, n_train=5, seed=0)
q, c = len(X_train), len(np.unique(y_train))

print("X:", X.shape)
print("Train:", X_train.shape, "Test:", X_test.shape)
print(f"q = {q}, c = {c}, q - c = {q - c}")


# first 10 images of the dataset
fig, axes = plt.subplots(1, 10, figsize=(12, 1.8))
for i in range(10):
    axes[i].imshow(images[i], cmap="gray")
    axes[i].set_title(f"Person {y[i]}", fontsize=8)
    axes[i].axis("off")
plt.show()


# ## 2. PCA


mean, W_pca, eigvals = dr.pca_fit(X_train)

print("W_pca:", W_pca.shape)
print("First 5 eigenvalues:", eigvals[:5])
print("Last eigenvalue:", eigvals[-1])


# eigenvalue spectrum and retained variance
cum_var = np.cumsum(eigvals) / eigvals.sum()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].semilogy(np.arange(1, len(eigvals) + 1), eigvals)
ax[0].set_xlabel("component k")
ax[0].set_ylabel("eigenvalue (log scale)")
ax[0].grid(alpha=0.3)

ax[1].plot(np.arange(1, len(eigvals) + 1), 100 * cum_var)
ax[1].set_xlabel("number of components m")
ax[1].set_ylabel("retained variance [%]")
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/pca_spectrum.png", dpi=200)
plt.show()


# ## 3. Baseline and PCA + Euclidean classifier


# baseline: no dimensionality reduction (n = 4096 dims)
acc_base = dr.accuracy(dr.classify_euclidean(X_train, y_train, X_test), y_test)
print(f"Baseline (Euclidean, 4096 dims): {acc_base:.3f}")

# PCA + Euclidean for every dimensionality m
m_values = np.arange(1, q)          # rank of centred training data is q - 1 = 199
acc_pca_euc = []
for m in m_values:
    Z_train = dr.pca_project(X_train, mean, W_pca, m)
    Z_test = dr.pca_project(X_test, mean, W_pca, m)
    y_pred = dr.classify_euclidean(Z_train, y_train, Z_test)
    acc_pca_euc.append(dr.accuracy(y_pred, y_test))
acc_pca_euc = np.array(acc_pca_euc)

for m in [10, 50, 199]:
    print(f"PCA + Euclidean, m = {m:3d}: {acc_pca_euc[m - 1]:.3f}")


# accuracy against dimensionality
plt.figure(figsize=(7, 4))
plt.plot(m_values, 100 * acc_pca_euc, color=COL["pca_euc"], label="PCA + Euclidean")
plt.axhline(100 * acc_base, ls="--", c="gray", label="Baseline (4096 dims)")
plt.xlabel("dimensionality m")
plt.ylabel("test accuracy [%]")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/acc_pca_euclidean.png", dpi=200)
plt.show()


# ## 4. PCA + Mahalanobis classifier


# verification: whitening + Euclidean must give exactly the same predictions as the direct formula
m_check = 50
Z_train = dr.pca_project(X_train, mean, W_pca, m_check)
Z_test = dr.pca_project(X_test, mean, W_pca, m_check)

pred_whiten = dr.classify_mahalanobis(Z_train, y_train, Z_test)
pred_direct = dr.classify_mahalanobis_direct(Z_train, y_train, Z_test)
print("Identical predictions:", np.array_equal(pred_whiten, pred_direct))


# PCA + Mahalanobis for every m where the pooled covariance is invertible (m <= q - c)
m_max_maha = q - c
print("Mahalanobis possible up to m =", m_max_maha)

m_values_maha = np.arange(1, m_max_maha + 1)
acc_pca_maha = []
for m in m_values_maha:
    Z_train = dr.pca_project(X_train, mean, W_pca, m)
    Z_test = dr.pca_project(X_test, mean, W_pca, m)
    acc_pca_maha.append(dr.safe_accuracy(dr.classify_mahalanobis, Z_train, y_train, Z_test, y_test))
acc_pca_maha = np.array(acc_pca_maha)

for m in [10, 50, 100, 160]:
    print(f"PCA + Mahalanobis, m = {m:3d}: {acc_pca_maha[m - 1]:.3f}")
best = np.nanargmax(acc_pca_maha)
print(f"Best (on test data, for information only): m = {m_values_maha[best]}, accuracy = {acc_pca_maha[best]:.3f}")


# Euclidean vs Mahalanobis on PCA features
plt.figure(figsize=(7, 4))
plt.plot(m_values, 100 * acc_pca_euc, color=COL["pca_euc"], label="PCA + Euclidean")
plt.plot(m_values_maha, 100 * acc_pca_maha, color=COL["pca_maha"], label="PCA + Mahalanobis")
plt.axhline(100 * acc_base, ls="--", c="gray", label="Baseline (Euclidean, 4096 dims)")
plt.axvline(m_max_maha, ls=":", c="k", lw=0.8)
plt.xlabel("dimensionality m")
plt.ylabel("test accuracy [%]")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/acc_pca_euc_vs_maha.png", dpi=200)
plt.show()


# ## 4b. Why does Mahalanobis collapse for large m? Reliability of the eigenvalues
# 
# In the eigenspace of $\Sigma$ the Mahalanobis distance is $\sum_k (z_k - \bar z_k)^2 / \lambda_k$ (slide 90).
# The eigenvalues $\lambda_k$ are learned from only $q = 200$ training images. Here we compare them with the within-class variance of the **unseen test data** along the same eigenvectors, which approximates the true population variance (slide 97). Log scale, because the eigenvalues are used as weights $1/\lambda_k$.


m_spec = q - c                       # largest m for which Sigma is invertible
lam_train, var_test = dr.eigenspectrum_train_vs_test(X_train, y_train, X_test, y_test, m_spec)
k = np.arange(1, m_spec + 1)

fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.0))
ax[0].semilogy(k, lam_train, color="k", label="training eigenvalues")
ax[0].semilogy(k, var_test, color="tab:red", label="test variance")
ax[0].set_xlabel("eigenvector index k")
ax[0].set_ylabel("within-class variance")
ax[0].grid(alpha=0.3)
ax[0].legend(loc="lower left")

ax[1].semilogy(k, var_test / lam_train, color="tab:purple")
ax[1].axhline(1, ls="--", c="gray")
ax[1].set_xlabel("eigenvector index k")
ax[1].set_ylabel("test var. / train. eigenvalue")
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/eigenvalue_reliability.png", dpi=200)
plt.show()

ratio = var_test / lam_train
for kk in [1, 10, 50, 100, 140, 160]:
    print(f"k = {kk:3d}: training eigenvalue = {lam_train[kk - 1]:.2e}, test variance = {var_test[kk - 1]:.2e}, ratio = {ratio[kk - 1]:.1f}")


# ## 5. PCA + LDA (Fisherfaces)
# 
# LDA needs an invertible within-class scatter $S_w$. In the 4096-dim pixel space $\operatorname{rank}(S_w) \le q - c = 160$, so we first reduce to $p$ dims with PCA, then apply LDA (at most $c - 1 = 39$ directions).
# 
# **Choice of p:** stratified 5-fold cross-validation on the training data only (each fold = 1 image per person). Inside a fold only 160 images are used for fitting, so $p \le 160 - 40 = 120$.


p_grid = list(range(40, 121, 10))
cv_p = [dr.cv_accuracy(X_train, y_train, dr.make_fisher(p), seed=0) for p in p_grid]
p_best = p_grid[int(np.argmax(cv_p))]

for p, a in zip(p_grid, cv_p):
    print(f"p = {p:3d}: CV accuracy = {a:.3f}")
print("Chosen p:", p_best)

plt.figure(figsize=(2.3, 2.0))
plt.plot(p_grid, 100 * np.array(cv_p), marker="o", ms=3, color=COL["lda_euc"])
plt.xlabel("PCA dimensions p before LDA")
plt.ylabel("CV accuracy [%]")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/cv_choice_of_p.png", dpi=200)
plt.show()


# Fisherfaces with the chosen p, accuracy for m = 1 ... c - 1
mean_f, W_pca_p, W_lda = dr.fisher_fit(X_train, y_train, p_best)
m_values_lda = np.arange(1, c)

acc_lda_euc, acc_lda_maha = [], []
for m in m_values_lda:
    Z_train = dr.fisher_project(X_train, mean_f, W_pca_p, W_lda, m)
    Z_test = dr.fisher_project(X_test, mean_f, W_pca_p, W_lda, m)
    acc_lda_euc.append(dr.accuracy(dr.classify_euclidean(Z_train, y_train, Z_test), y_test))
    acc_lda_maha.append(dr.accuracy(dr.classify_mahalanobis(Z_train, y_train, Z_test), y_test))
acc_lda_euc, acc_lda_maha = np.array(acc_lda_euc), np.array(acc_lda_maha)

print(f"PCA + LDA + Euclidean,   m = 39: {acc_lda_euc[-1]:.3f}")
print(f"PCA + LDA + Mahalanobis, m = 39: {acc_lda_maha[-1]:.3f}")
print("Euclidean and Mahalanobis identical after LDA:", np.allclose(acc_lda_euc, acc_lda_maha))

# why: after LDA the pooled within-class covariance is a multiple of the identity
Z_train = dr.fisher_project(X_train, mean_f, W_pca_p, W_lda, c - 1)
Sigma = dr.pooled_covariance(Z_train, y_train)
print("Sigma after LDA is a multiple of I:", np.allclose(Sigma, Sigma[0, 0] * np.eye(c - 1)))


# equivalence check: PCA to p dims + Mahalanobis gives the SAME predictions as
# Fisherfaces with the same p (all c - 1 LDA directions + Euclidean)
for p in [40, 60, 80, 100]:
    pred_maha = dr.make_pca_maha(p)(X_train, y_train, X_test)
    pred_fisher = dr.make_fisher(p)(X_train, y_train, X_test)
    print(f"p = {p:3d}: identical predictions = {np.array_equal(pred_maha, pred_fisher)}, "
          f"accuracy = {dr.accuracy(pred_maha, y_test):.3f}")


# all curves of this split (log scale on the x-axis because the LDA curve ends at m = 39)
plt.figure(figsize=(7, 4))
plt.plot(m_values, 100 * acc_pca_euc, color=COL["pca_euc"], label="PCA + Euclidean")
plt.plot(m_values_maha, 100 * acc_pca_maha, color=COL["pca_maha"], label="PCA + Mahalanobis")
plt.plot(m_values_lda, 100 * acc_lda_euc, color=COL["lda_euc"], label=f"PCA (p={p_best}) + LDA + Euclidean")
plt.plot(m_values_lda, 100 * acc_lda_maha, color=COL["lda_maha"], ls="--", label=f"PCA (p={p_best}) + LDA + Mahalanobis")
plt.axhline(100 * acc_base, ls="--", c="gray", label="Baseline (4096 dims)")
plt.xscale("log")
plt.xlabel("dimensionality m (log scale)")
plt.ylabel("test accuracy [%]")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("figures/acc_all_single_split.png", dpi=200)
plt.show()


# ## 6. Eigenfaces and Fisherfaces


fisherfaces = W_pca_p @ W_lda          # LDA directions expressed in pixel space

fig, ax = plt.subplots(2, 6, figsize=(5.4, 2.1))
ax[0, 0].imshow(mean.reshape(64, 64), cmap="gray")
ax[0, 0].set_title("mean face", fontsize=7)
for i in range(5):
    ax[0, i + 1].imshow(W_pca[:, i].reshape(64, 64), cmap="gray")
    ax[0, i + 1].set_title(f"Eigenface {i + 1}", fontsize=7)
for i in range(6):
    ax[1, i].imshow(fisherfaces[:, i].reshape(64, 64), cmap="gray")
    ax[1, i].set_title(f"Fisherface {i + 1}", fontsize=7)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig("figures/eigenfaces_fisherfaces.png", dpi=200)
plt.show()


# ## 7. Repetition over 10 random splits
# 
# Every split: new random 5/5 split per person, PCA/LDA refitted, $p$ and $m$ chosen again by CV on that split's training data.


n_splits = 10
m_grid = list(range(5, 116, 5))           # candidate m for PCA + Mahalanobis (inside a fold m <= 120)

results = []
for seed in range(n_splits):
    results.append(dr.run_split(X, y, seed, p_grid, m_grid))
    r = results[-1]
    print(f"split {seed}: p = {r['p_best']:3d}, m = {r['m_best']:3d}, "
          f"PCA+Maha = {r['acc_pca_maha_cv']:.3f}, Fisherfaces = {r['acc_fisher_cv']:.3f}")


def mean_std(key):
    A = np.array([r[key] for r in results])
    return np.nanmean(A, axis=0), np.nanstd(A, axis=0)

curves = [("pca_euc", "PCA + Euclidean", "-", True),
          ("pca_maha", "PCA + Mahalanobis", "-", True),
          ("lda_euc", "PCA + LDA + Euclidean", "-", True),
          ("lda_maha", "PCA + LDA + Mahalanobis (identical)", "--", False)]   # no band: it would cover the green one

plt.figure(figsize=(5.2, 2.9))
for key, label, ls, band in curves:
    m_, s_ = mean_std(key)
    x_ = np.arange(1, len(m_) + 1)
    plt.plot(x_, 100 * m_, color=COL[key], ls=ls, label=label)
    if band:
        plt.fill_between(x_, 100 * (m_ - s_), 100 * (m_ + s_), color=COL[key], alpha=0.15, lw=0)
b_m, b_s = mean_std("baseline")
plt.axhline(100 * b_m, ls="--", c="gray", label="Baseline (4096 dims)")
plt.xscale("log")
plt.xlabel("dimensionality m (log scale)")
plt.ylabel("test accuracy [%]")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/acc_all_10_splits.png", dpi=200)
plt.show()


# ## 8. Summary (test accuracy, mean ± std over 10 splits) – also saved to `results/summary.txt`


lines = []
rows = [
    ("Baseline: Euclidean, 4096 dims", None, "baseline"),
    ("PCA + Mahalanobis (m chosen by CV)", "m_best", "acc_pca_maha_cv"),
    ("Fisherfaces: PCA + LDA + Euclidean (p chosen by CV, m = 39)", "p_best", "acc_fisher_cv"),
]
lines.append(f"{'Method':62s} {'chosen (median)':>16s} {'accuracy':>16s}")
for name, param, key in rows:
    vals = np.array([r[key] for r in results])
    chosen = "-" if param is None else f"{param[0]} = {np.median([r[param] for r in results]):.0f}"
    lines.append(f"{name:62s} {chosen:>16s} {100 * vals.mean():8.1f} ± {100 * vals.std():.1f} %")

lines.append("")
lines.append("Per split (CV choices and test accuracy):")
for r in results:
    lines.append(f"  split {r['seed']}: p = {r['p_best']:3d}, m = {r['m_best']:3d}, baseline = {r['baseline']:.3f}, "
                 f"PCA+Maha = {r['acc_pca_maha_cv']:.3f}, Fisherfaces = {r['acc_fisher_cv']:.3f}")

lines.append("")
lines.append("Mean curves at selected m (mean ± std over 10 splits):")
for key, label, _, _ in curves[:3]:
    m_, s_ = mean_std(key)
    pts = [mm for mm in [1, 5, 10, 20, 39, 50, 100, 150, 160, 199] if mm <= len(m_)]
    vals = ", ".join(f"m={mm}: {100 * m_[mm - 1]:.1f}±{100 * s_[mm - 1]:.1f}" for mm in pts)
    lines.append(f"  {label}: {vals}")

summary = "\n".join(lines)
print(summary)
with open("results/summary.txt", "w") as f:
    f.write(summary + "\n")
