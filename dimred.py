"""
Dimensionality reduction for face classification (PCA, LDA / Fisherfaces).

Dataset : ORL / AT&T face database (Olivetti version), 40 persons x 10 images, 64x64 pixels
Methods : PCA (later: PCA + LDA)
Classif.: minimum distance to class mean (Euclidean and Mahalanobis)

All parameters (means, projections) are estimated from the TRAINING data only.
The test data is used only to compute the accuracy.
"""
import numpy as np
from sklearn.datasets import fetch_olivetti_faces


# --- Data ---
def load_data():
    """Load the faces and reshape every 64x64 image into a vector of 4096 pixels."""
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
    W_pca = Vt.T                                # principal directions as columns, shape (4096, N)
    eigvals = s**2 / (len(X_train) - 1)         # variance along each direction
    return mean, W_pca, eigvals


def pca_project(X, mean, W_pca, d):
    """Project data onto the first d principal components (always with the TRAINING mean)."""
    return (X - mean) @ W_pca[:, :d]


# --- Classifier: minimum distance to class mean ---
def class_means(Z, labels):
    """Return the class labels and the mean vector of every class, shape (C, d)."""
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


# --- Classifier: minimum Mahalanobis distance to class mean ---
def pooled_covariance(Z, labels):
    """Pooled within-class covariance: the same covariance matrix for all classes.

    Sigma = S_W / (N - C). With only 5 images per person, a separate covariance per
    class could not be estimated; S_W has rank at most N - C, so Sigma is only
    invertible for d <= N - C.
    """
    classes, means = class_means(Z, labels)
    d = Z.shape[1]
    S_W = np.zeros((d, d))                            # within-class scatter matrix
    for k, c in enumerate(classes):
        diff = Z[labels == c] - means[k]
        S_W += diff.T @ diff
    return S_W / (len(Z) - len(classes))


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


# --- Quick check when the file is run directly ---
if __name__ == "__main__":
    X, y, _ = load_data()
    X_train, y_train, X_test, y_test = stratified_split(X, y)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    acc_base = accuracy(classify_euclidean(X_train, y_train, X_test), y_test)
    print(f"Baseline (Euclidean, 4096 dims): {acc_base:.3f}")
