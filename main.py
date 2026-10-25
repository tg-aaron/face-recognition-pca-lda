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

# --- Project train and test data onto the first d components ---
d = 50
Z_train = (X_train - mean) @ W_pca[:, :d]
Z_test = (X_test - mean) @ W_pca[:, :d]

print("Z_train:", Z_train.shape, "Z_test:", Z_test.shape)