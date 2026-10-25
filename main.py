import numpy as np
from sklearn.datasets import fetch_olivetti_faces

data = fetch_olivetti_faces()
print(data.images.shape)