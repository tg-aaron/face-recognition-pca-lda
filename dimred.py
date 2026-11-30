"""
Dimensionality reduction for face classification (PCA, LDA / Fisherfaces).

Dataset : ORL / AT&T face database (Olivetti version), 40 persons x 10 images, 64x64 pixels
Methods : PCA, PCA + LDA (Fisherfaces)
Classif.: minimum distance to class mean (Euclidean and Mahalanobis)

Notation:
    n = 4096  dimensionality of an image vector
    q         number of training images      (N in the code)
    c = 40    number of classes / persons    (C in the code)
    m         reduced dimensionality used by the classifier
    p         number of PCA dimensions kept before LDA (Fisherfaces)

All parameters (means, projections, covariances) and the choice of p and m are estimated
from the TRAINING data only (p and m by cross-validation inside the training set).
The test data is used only to compute the accuracy and, in eigenspectrum_train_vs_test,
to measure the variance of unseen images along the PCA directions (diagnostic only;
no parameter is chosen from it).
"""
import numpy as np
import scipy.linalg
from sklearn.datasets import fetch_olivetti_faces


# --- Data ---
def load_data():
    """Load the faces and reshape every 64x64 image into a vector of n = 4096 pixels."""
    data = fetch_olivetti_faces()
    images = data.images                        # (400, 64, 64)
    y = data.target                             # (400,)  person ID 0 to 39
    X = images.reshape(len(images), 64 * 64)    # (400, 4096)
    return X, y, images


# --- Train/test split: n_train images per person for training, the rest for testing ---
def stratified_split(X, y, n_train=5, seed=0):
    rng = np.random.default_rng(seed=seed)      # fixed seed -> same split every run

    train_idx = []
    test_idx = []
    for person in np.unique(y):
        idx = np.where(y == person)[0]          # indices of the images of this person
        idx = rng.permutation(idx)              # shuffle them
        train_idx.extend(idx[:n_train])         # first n_train -> training
        test_idx.extend(idx[n_train:])          # remaining -> testing

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


# --- PCA (fitted on training data only) ---
def pca_fit(X_train):
    mean = X_train.mean(axis=0)                 # mean face, shape (4096,)
    Xc = X_train - mean                         # centre the training data

    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    W_pca = Vt.T                                # principal directions as columns, shape (4096, q)
    eigvals = s**2 / (len(X_train) - 1)         # variance along each direction
    return mean, W_pca, eigvals


def pca_project(X, mean, W_pca, m):
    """Project data onto the first m principal components (always with the TRAINING mean)."""
    return (X - mean) @ W_pca[:, :m]


# --- Classifier: minimum distance to class mean ---
def class_means(Z, labels):
    """Return the class labels and the mean vector of every class, shape (c, m)."""
    classes = np.unique(labels)
    means = np.array([Z[labels == c].mean(axis=0) for c in classes])
    return classes, means


def classify_euclidean(Z_train, y_train, Z_test):
    """Assign every test vector to the class with the nearest mean (Euclidean distance)."""
    classes, means = class_means(Z_train, y_train)
    dist = np.zeros((len(Z_test), len(classes)))     # distance of each test vector to each class mean
    for k in range(len(classes)):
        diff = Z_test - means[k]
        dist[:, k] = (diff ** 2).sum(axis=1)          # squared Euclidean distance
    return classes[np.argmin(dist, axis=1)]           # index of the smallest distance per row


def accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


# --- Scatter matrices (used by the Mahalanobis classifier and by LDA) ---
def scatter_matrices(Z, labels):
    """Within-class scatter S_W and between-class scatter S_B of the rows of Z."""
    classes, means = class_means(Z, labels)
    overall_mean = Z.mean(axis=0)
    dim = Z.shape[1]
    S_W = np.zeros((dim, dim))
    S_B = np.zeros((dim, dim))
    for k, c in enumerate(classes):
        Z_c = Z[labels == c]
        diff = Z_c - means[k]
        S_W += diff.T @ diff                          # spread of the images around their class mean
        dm = (means[k] - overall_mean)[:, None]
        S_B += len(Z_c) * (dm @ dm.T)                 # spread of the class means around the overall mean
    return S_W, S_B


# --- Classifier: minimum Mahalanobis distance to class mean ---
def pooled_covariance(Z, labels):
    """Pooled within-class covariance: the same covariance matrix for all classes.

    Sigma = S_W / (q - c). With only 5 images per person, a separate covariance per
    class could not be estimated; S_W has rank at most q - c, so Sigma is only
    invertible for m <= q - c.
    """
    S_W, _ = scatter_matrices(Z, labels)
    return S_W / (len(Z) - len(np.unique(labels)))


def whiten(Z, L):
    """Return L^-1 z for every row z (L = Cholesky factor of Sigma, Sigma = L L^T).

    Then ||L^-1 (z - mu)||^2 = (z - mu)^T Sigma^-1 (z - mu), i.e. the Euclidean
    distance of the whitened data is the Mahalanobis distance of the original data.
    """
    return np.linalg.solve(L, Z.T).T


def classify_mahalanobis(Z_train, y_train, Z_test):
    """Minimum Mahalanobis distance classifier: whiten the data, then use the Euclidean classifier."""
    Sigma = pooled_covariance(Z_train, y_train)       # estimated from the TRAINING data only
    L = np.linalg.cholesky(Sigma)
    return classify_euclidean(whiten(Z_train, L), y_train, whiten(Z_test, L))


def classify_mahalanobis_direct(Z_train, y_train, Z_test):
    """Same classifier, computed directly with Sigma^-1 (only used to verify the implementation)."""
    classes, means = class_means(Z_train, y_train)
    Sigma_inv = np.linalg.inv(pooled_covariance(Z_train, y_train))
    dist = np.zeros((len(Z_test), len(classes)))
    for k in range(len(classes)):
        diff = Z_test - means[k]
        dist[:, k] = np.sum((diff @ Sigma_inv) * diff, axis=1)   # (z - mu)^T Sigma^-1 (z - mu)
    return classes[np.argmin(dist, axis=1)]


# --- Reliability of the eigenvalues ---
def eigenspectrum_train_vs_test(X_train, y_train, X_test, y_test, m):
    """Within-class eigenvalues learned from the training data vs. the variance of unseen test data.

    1. PCA to m dims (fitted on training data), pooled within-class covariance Sigma of the TRAINING data.
    2. Eigen-decomposition Sigma = V diag(lambda) V^T  -> lambda_k = what the classifier uses (as 1/lambda_k).
    3. Project the TEST data on the same eigenvectors v_k and compute its within-class variance along each v_k.
       This approximates the true (population) variance along v_k.
    """
    mean, W_pca, _ = pca_fit(X_train)
    Z_train = pca_project(X_train, mean, W_pca, m)
    Z_test = pca_project(X_test, mean, W_pca, m)

    lam_train, V = np.linalg.eigh(pooled_covariance(Z_train, y_train))
    order = np.argsort(lam_train)[::-1]               # sort in descending order
    lam_train, V = lam_train[order], V[:, order]

    var_test = np.diag(V.T @ pooled_covariance(Z_test, y_test) @ V)   # v_k^T Sigma_test v_k
    return lam_train, var_test


# --- LDA and Fisherfaces (PCA to p dims, then LDA) ---
def lda_fit(Z_train, y_train):
    """LDA directions: solve S_B w = lambda S_W w and keep the c - 1 largest eigenvalues.

    scipy normalises the eigenvectors so that W^T S_W W = I.
    S_W must be invertible, which is why LDA is applied after PCA (Fisherfaces).
    """
    S_W, S_B = scatter_matrices(Z_train, y_train)
    eigvals, W = scipy.linalg.eigh(S_B, S_W)
    C = len(np.unique(y_train))
    order = np.argsort(eigvals)[::-1][: C - 1]       # at most c - 1 useful directions
    return W[:, order], eigvals[order]


def fisher_fit(X_train, y_train, p):
    """Fisherfaces: PCA to p dimensions, then LDA. Everything from the training data only."""
    mean, W_pca, _ = pca_fit(X_train)
    W_pca_p = W_pca[:, :p]
    W_lda, _ = lda_fit((X_train - mean) @ W_pca_p, y_train)
    return mean, W_pca_p, W_lda


def fisher_project(X, mean, W_pca_p, W_lda, m):
    """Project data onto the first m LDA directions."""
    return ((X - mean) @ W_pca_p) @ W_lda[:, :m]


# --- Stratified k-fold cross-validation (inside the training data only) ---
def stratified_folds(y, n_folds=5, seed=0):
    """Split the indices into n_folds folds, each with the same number of images per person."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        fold_of[idx] = np.arange(len(idx)) % n_folds  # 5 training images per person -> 1 per fold
    return [np.where(fold_of == k)[0] for k in range(n_folds)]


def cv_accuracy(X, y, fit_predict, n_folds=5, seed=0):
    """Mean validation accuracy of a method over the folds.

    fit_predict(X_tr, y_tr, X_val) must fit the method on (X_tr, y_tr) and return predictions for X_val.
    """
    accs = []
    for val_idx in stratified_folds(y, n_folds, seed):
        tr_idx = np.setdiff1d(np.arange(len(y)), val_idx)
        y_pred = fit_predict(X[tr_idx], y[tr_idx], X[val_idx])
        accs.append(accuracy(y_pred, y[val_idx]))
    return np.mean(accs)


def make_pca_maha(m):
    """Method 'PCA to m dims + Mahalanobis' in the fit_predict form needed by cv_accuracy."""
    def fit_predict(X_tr, y_tr, X_te):
        mean, W_pca, _ = pca_fit(X_tr)
        return classify_mahalanobis(pca_project(X_tr, mean, W_pca, m), y_tr,
                                    pca_project(X_te, mean, W_pca, m))
    return fit_predict


def make_fisher(p):
    """Method 'Fisherfaces with p PCA dims (all c - 1 LDA dims) + Euclidean' for cv_accuracy."""
    def fit_predict(X_tr, y_tr, X_te):
        mean, W_pca_p, W_lda = fisher_fit(X_tr, y_tr, p)
        m = W_lda.shape[1]
        return classify_euclidean(fisher_project(X_tr, mean, W_pca_p, W_lda, m), y_tr,
                                  fisher_project(X_te, mean, W_pca_p, W_lda, m))
    return fit_predict


# --- One complete experiment on one random train/test split ---
def safe_accuracy(classify, Z_train, y_train, Z_test, y_test):
    """Accuracy, or NaN if the covariance matrix is not invertible (Cholesky fails)."""
    try:
        return accuracy(classify(Z_train, y_train, Z_test), y_test)
    except np.linalg.LinAlgError:
        return np.nan


def run_split(X, y, seed, p_grid, m_grid, n_train=5):
    """All curves for one split. p (Fisherfaces) and m (PCA + Mahalanobis) are chosen by CV on the training data."""
    X_train, y_train, X_test, y_test = stratified_split(X, y, n_train=n_train, seed=seed)
    N, C = len(X_train), len(np.unique(y_train))
    res = {"seed": seed}

    res["baseline"] = accuracy(classify_euclidean(X_train, y_train, X_test), y_test)

    mean, W_pca, _ = pca_fit(X_train)
    res["pca_euc"] = np.array([
        accuracy(classify_euclidean(pca_project(X_train, mean, W_pca, m), y_train,
                                    pca_project(X_test, mean, W_pca, m)), y_test)
        for m in range(1, N)])
    res["pca_maha"] = np.array([
        safe_accuracy(classify_mahalanobis, pca_project(X_train, mean, W_pca, m), y_train,
                      pca_project(X_test, mean, W_pca, m), y_test)
        for m in range(1, N - C + 1)])

    # parameter choice by stratified 5-fold CV on the TRAINING data only
    res["cv_p"] = np.array([cv_accuracy(X_train, y_train, make_fisher(p), seed=seed) for p in p_grid])
    res["p_best"] = p_grid[int(np.argmax(res["cv_p"]))]
    res["cv_m"] = np.array([cv_accuracy(X_train, y_train, make_pca_maha(m), seed=seed) for m in m_grid])
    res["m_best"] = m_grid[int(np.argmax(res["cv_m"]))]

    mean_f, W_pca_p, W_lda = fisher_fit(X_train, y_train, res["p_best"])
    Z_tr = [fisher_project(X_train, mean_f, W_pca_p, W_lda, m) for m in range(1, C)]
    Z_te = [fisher_project(X_test, mean_f, W_pca_p, W_lda, m) for m in range(1, C)]
    res["lda_euc"] = np.array([accuracy(classify_euclidean(a, y_train, b), y_test) for a, b in zip(Z_tr, Z_te)])
    res["lda_maha"] = np.array([safe_accuracy(classify_mahalanobis, a, y_train, b, y_test) for a, b in zip(Z_tr, Z_te)])

    # test accuracy at the CV-chosen settings
    res["acc_pca_maha_cv"] = res["pca_maha"][res["m_best"] - 1]
    res["acc_fisher_cv"] = res["lda_euc"][-1]          # all c - 1 LDA dimensions
    return res


# --- Quick check when the file is run directly ---
if __name__ == "__main__":
    X, y, _ = load_data()
    X_train, y_train, X_test, y_test = stratified_split(X, y)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    acc_base = accuracy(classify_euclidean(X_train, y_train, X_test), y_test)
    print(f"Baseline (Euclidean, 4096 dims): {acc_base:.3f}")
