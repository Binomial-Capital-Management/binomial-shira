"""New in SHIRA 0.2: preprocessing, support vector machines, clustering and a neural network.

    before:  from sklearn.preprocessing import StandardScaler
    after:   from shira.sklearn import StandardScaler

The same one-line change as for every other scikit-learn model.
"""

import numpy as np

import shira.sklearn as sk
from shira.sklearn import KMeans, LinearSVC, MLPRegressor, StandardScaler

rng = np.random.default_rng(0)
X = rng.normal(size=(50_000, 16))
y = X[:, 0] * 2.0 + np.tanh(X[:, 1] * X[:, 2]) + rng.normal(scale=0.5, size=50_000)

scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)
print(f"{'StandardScaler':<16} ran on: {sk.last_backend}")

svc = LinearSVC().fit(Xs, (y > 0).astype(int))
print(f"{'LinearSVC':<16} ran on: {sk.last_backend:<8} train accuracy: {svc.score(Xs, (y > 0).astype(int)):.4f}")

km = KMeans(n_clusters=8, n_init=1, random_state=0).fit(Xs)
print(f"{'KMeans':<16} ran on: {sk.last_backend:<8} clusters: {len(set(km.labels_.tolist()))}")

net = MLPRegressor(hidden_layer_sizes=(100,), max_iter=20, random_state=0).fit(Xs, y)
print(f"{'MLPRegressor':<16} ran on: {sk.last_backend:<8} train R^2: {net.score(Xs, y):.4f}")
