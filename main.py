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