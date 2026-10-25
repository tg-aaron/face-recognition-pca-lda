import numpy as np
from sklearn.datasets import fetch_olivetti_faces

data = fetch_olivetti_faces()
images = data.images      # (400, 64, 64)
y = data.target           # (400,)  person ID 0 to 39

X = images.reshape(400, 64*64)


# --- Train/test split: 5 images per person for training, 5 for testing ---
rng = np.random.default_rng(seed=0)   # fixed seed -> same split every run

train_idx = []
test_idx = []
for person in range(40):
    idx = np.where(y == person)[0]    # indices of the 10 images of this person
    idx = rng.permutation(idx)        # shuffle them
    train_idx.extend(idx[:5])        # first 5 -> training
    test_idx.extend(idx[5:])         # remaining 5 -> testing

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Train:", X_train.shape, y_train.shape)
print("Test: ", X_test.shape, y_test.shape)


# --- PCA (fitted on training data only) ---
mean = X_train.mean(axis=0)          # mean face, shape (4096,)
Xc = X_train - mean                    # centre the training data

U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
W_pca = Vt.T                           # principal directions as columns, shape (4096, 200)
eigvals = s**2 / (len(X_train) - 1)    # variance along each direction

print("W_pca:", W_pca.shape)
print("First 5 eigenvalues:", eigvals[:5])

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


# --- Baseline: no dimensionality reduction (4096 dims) ---
acc_base = accuracy(classify_euclidean(X_train, y_train, X_test), y_test)
print(f"Baseline (Euclidean, 4096 dims): {acc_base:.3f}")

# --- PCA + Euclidean for every dimensionality d ---
d_values = range(1, 200)                              # rank of centred training data is N - 1 = 199
acc_pca_euc = []
for d in d_values:
    Z_train = (X_train - mean) @ W_pca[:, :d]
    Z_test = (X_test - mean) @ W_pca[:, :d]
    y_pred = classify_euclidean(Z_train, y_train, Z_test)
    acc_pca_euc.append(accuracy(y_pred, y_test))

print(f"PCA + Euclidean, d = 10:  {acc_pca_euc[9]:.3f}")
print(f"PCA + Euclidean, d = 50:  {acc_pca_euc[49]:.3f}")
print(f"PCA + Euclidean, d = 199: {acc_pca_euc[198]:.3f}")
