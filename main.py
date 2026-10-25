import numpy as np
from sklearn.datasets import fetch_olivetti_faces

data = fetch_olivetti_faces()
images = data.images      # (400, 64, 64)
y = data.target           # (400,)  person ID 0 to 39

X = images.reshape(400, 64*64)

print("X:", X.shape)
print("y:", y.shape)