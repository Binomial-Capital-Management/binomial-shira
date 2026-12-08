"""See what SHIRA did with a call.

A call SHIRA covers runs on SHIRA. Any other call runs on the stock library, unchanged, and SHIRA logs
one line saying why. Each module's `last_backend` tells you which one ran; turn on logging to read the
reason.
"""

import logging

import numpy as np

import shira.sklearn as sk
import shira.xgboost as xgb
from shira.sklearn import PCA

logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

rng = np.random.default_rng(0)
X = rng.normal(size=(20_000, 8))
y = X[:, 0] + rng.normal(scale=0.5, size=20_000)

xgb.XGBRegressor(n_estimators=50).fit(X, y)
print("XGBRegressor          ran on:", xgb.last_backend)

# PCA on a small matrix is one of the few calls the stock library still runs: it is already fast there, and the
# log line above says so
PCA(n_components=3).fit(X[:2000])
print("PCA on 2,000 rows     ran on:", sk.last_backend)
