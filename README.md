# SHIRA

Simons Hardware Integrated Runtime Architecture.


SHIRA makes scikit-learn, XGBoost, LightGBM and CatBoost faster. You keep the code you have and
change one import.

SHIRA has controls to produce results bit-identical to the stock library, and by default is much
faster within a very tight error bound.

The release note, with the full performance tables in its appendix, is
[docs/SHIRA-0.2-release.pdf](docs/SHIRA-0.2-release.pdf). The 0.1 note is
[docs/SHIRA-0.1-release.pdf](docs/SHIRA-0.1-release.pdf).

## New in 0.2

- 37 more scikit-learn models: preprocessing, generalised linear models, bagging and AdaBoost, support
  vector machines, neighbours, clustering, decomposition, Gaussian processes and neural networks.
- 32 XGBoost, LightGBM and CatBoost options that ran on the stock library in 0.1.
- Prediction and SHAP values for every tree family.
- `shira.panel`: a loader that builds a training panel from one file per column.

## Install

SHIRA 0.2.0 runs on:

- macOS 15 or later on Apple Silicon
- Linux on AMD x86-64

It needs Python 3.13. Download the wheel for your platform from the
[Releases page](https://github.com/Binomial-Capital-Management/binomial-shira/releases) and install it:

```
pip install shira-0.2.0-py313-none-macosx_15_0_arm64.whl        # Mac
pip install shira-0.2.0-py313-none-manylinux_2_28_x86_64.whl    # Linux
```

On Linux the chip must support AVX2 (every AMD Zen chip, from 2017 on) and the system must have
glibc 2.27 or later.

pip also installs the versions of the stock libraries SHIRA is built against: scikit-learn 1.8.0,
XGBoost 3.2.0, LightGBM 4.6.0, CatBoost 1.2.10 and NumPy 2.4.2. Install into a virtual environment
with pip; other install layouts are not supported in this version.

## Use

Change the import. Everything after it stays the same.

| Before | After |
|---|---|
| `import xgboost as xgb` | `import shira.xgboost as xgb` |
| `import lightgbm as lgb` | `import shira.lightgbm as lgb` |
| `import catboost as cb` | `import shira.catboost as cb` |
| `from sklearn.ensemble import RandomForestRegressor` | `from shira.sklearn import RandomForestRegressor` |

```python
import shira.xgboost as xgb

model = xgb.XGBRegressor(n_estimators=200)
model.fit(X, y)
predictions = model.predict(X_test)
```

To switch a whole program without touching its imports, call `shira.patch()` once at the top:

```python
import shira
shira.patch()

import xgboost as xgb          # now runs on SHIRA
from sklearn.linear_model import Ridge
```

`shira.unpatch()` puts the stock libraries back.

What you get back is the stock library's own object (an `xgboost.Booster`, a `lightgbm.Booster`, a
CatBoost model, a scikit-learn estimator), so saving, loading, predicting and everything else you do
with it work as before.

A call SHIRA does not cover yet runs on the stock library, and SHIRA logs one line saying why. Each
module's `last_backend` tells you which one ran:

```python
import shira.lightgbm as lgb
lgb.LGBMRegressor().fit(X, y)
print(lgb.last_backend)        # "shira", or the stock library's name
```

## Bit-identical results

By default SHIRA takes its fastest route for tree models. Set these environment variables before
your program starts to get results bit-identical to the stock library instead:

| Models | Setting |
|---|---|
| XGBoost | `SHIRA_XGB_MODE=ordinary` |
| LightGBM | `SHIRA_LGB_MODE=ordinary` |
| CatBoost | `SHIRA_CAT_MODE=ordinary` |
| scikit-learn HistGradientBoosting | `SHIRA_HGB_MODE=ordinary` |
| scikit-learn RandomForest, ExtraTrees and single trees | `SHIRA_FOREST_MODE=ordinary` |
| scikit-learn GradientBoosting | `SHIRA_GB_MODE=ordinary` |
| scikit-learn Bagging and AdaBoost | `SHIRA_FOREST_MODE=ordinary` |
| scikit-learn MLPRegressor and MLPClassifier | `SHIRA_MLP_EXACT=1` |
| scikit-learn BernoulliRBM | `SHIRA_RBM_EXACT=1` |
| scikit-learn KMeans, neighbours, DBSCAN, GaussianProcessRegressor, NMF, FastICA | `SHIRA_XGB_MODE=ordinary` |

scikit-learn's linear and statistics models (LinearRegression, Ridge, Lasso, LogisticRegression, PCA
and the others) have no setting: SHIRA matches the stock library to rounding on them.

## What is covered today

<!-- coverage:start -->
**By default** SHIRA runs these calls itself:

| Library | Calls |
|---|---|
| XGBoost | default regression, pseudo-Huber, absolute error, quantile, Poisson, Tweedie, binary logistic, multiclass softprob, sample weights, missing values, early stopping, lossguide, subsample + colsample, monotone constraints, max_depth 12, max_bin 512, scale_pos_weight 3, num_parallel_tree 4, booster dart, booster gblinear, tree_method approx, tree_method exact, gradient-based sampling, ranking pairwise, ranking ndcg, categorical feature, custom objective, XGBRegressor.fit, XGBClassifier.fit, XGBClassifier multiclass, XGBRanker.fit, QuantileDMatrix, pandas DataFrame |
| LightGBM | default regression, L1, Huber, quantile, Poisson, binary, multiclass, lambdarank, sample weights, missing values, early stopping, categorical feature, pre-built Dataset, bagging + feature_fraction, GOSS, DART, random forest mode, linear_tree, extra_trees, monotone constraints, max_depth 6, max_bin 511, LGBMRegressor.fit, LGBMClassifier.fit, LGBMRanker.fit, lgb.cv, pandas DataFrame |
| CatBoost | default regression (RMSE), MAE, Quantile, Poisson, binary (Logloss), MultiClass, MultiClassOneVsAll, sample weights, missing values, early stopping, depth 10, Ordered boosting, Bernoulli bootstrap, Bayesian bootstrap, MVS bootstrap, rsm 0.5, grow_policy Depthwise, grow_policy Lossguide, categorical feature (CTR), categorical one-hot, categorical + binary, categorical + MultiClass, categorical + weights + MultiClass, Pool input, pandas DataFrame |
| scikit-learn | `DecisionTreeRegressor`, `DecisionTreeClassifier`, `ExtraTreeRegressor`, `ExtraTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, `IsolationForest`, `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `GradientBoostingRegressor`, `GradientBoostingClassifier`, `AdaBoostRegressor`, `BaggingRegressor`, `AdaBoostClassifier`, `BaggingClassifier`, `LinearRegression`, `Ridge`, `LogisticRegression`, `Lasso`, `ElasticNet`, `BayesianRidge`, `ARDRegression`, `Lars`, `LassoLars`, `HuberRegressor`, `QuantileRegressor`, `SGDRegressor`, `GammaRegressor`, `TweedieRegressor`, `SGDClassifier`, `TruncatedSVD`, `FactorAnalysis`, `NMF`, `FastICA`, `GaussianNB`, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `SVC`, `SVR`, `LinearSVC`, `LinearSVR`, `NuSVC`, `NuSVR`, `OneClassSVM`, `KNeighborsClassifier`, `KNeighborsRegressor`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `OneHotEncoder`, `OrdinalEncoder`, `MaxAbsScaler`, `SimpleImputer`, `KernelRidge`, `GaussianProcessRegressor`, `MLPRegressor`, `MLPClassifier`, `BernoulliRBM`, `PoissonRegressor count target`, `PoissonRegressor count target newton-cholesky`, `TweedieRegressor power 1.5 count target`, `SGDRegressor early_stopping`, `SGDRegressor average elasticnet`, `SGDClassifier log_loss`, `StandardScaler with NaN`, `StandardScaler float32`, `StandardScaler pandas DataFrame`, `StandardScaler partial_fit`, `StandardScaler with_mean=False`, `MinMaxScaler feature_range`, `MaxAbsScaler with NaN`, `RobustScaler quantile_range`, `RobustScaler with NaN`, `SimpleImputer mean with NaN`, `SimpleImputer median`, `SimpleImputer most_frequent`, `SimpleImputer constant`, `OneHotEncoder sparse_output=False`, `OneHotEncoder float with NaN`, `OneHotEncoder str`, `OneHotEncoder pandas DataFrame`, `OneHotEncoder drop first`, `OrdinalEncoder float with NaN`, `OrdinalEncoder str`, `OrdinalEncoder use_encoded_value`, `SVC default (converged)`, `SVC class_weight balanced`, `SVC probability`, `SVC linear kernel`, `SVC poly kernel`, `SVC sigmoid kernel`, `SVC gamma auto, C 10, tol 1e-4`, `SVC shrinking off`, `SVC ovo`, `SVR default (converged)`, `SVR linear kernel`, `SVR epsilon 0.5, C 5`, `NuSVC default (converged)`, `NuSVC probability`, `NuSVR default (converged)`, `OneClassSVM default (converged)`, `KMeans elkan`, `KMeans init random`, `AgglomerativeClustering complete`, `AgglomerativeClustering average`, `AgglomerativeClustering single`, `NMF init random`, `NMF shuffle`, `NMF fit_transform`, `FastICA deflation`, `FastICA exp`, `FastICA whiten False`, `FastICA eigh`, `FastICA fit_transform`, `NearestNeighbors kneighbors`, `KNeighborsClassifier weights=distance`, `KNeighborsClassifier brute`, `KNeighborsRegressor kd_tree 3 features`, `KNeighborsRegressor ball_tree`, `KNeighborsClassifier manhattan`, `NearestNeighbors radius_neighbors`, `DBSCAN 3 features`, `MLPRegressor fast default`, `MLPRegressor early_stopping`, `MLPRegressor sgd`, `MLPRegressor lbfgs`, `MLPRegressor poisson count target`, `MLPRegressor tanh`, `MLPRegressor poisson fast default`, `BernoulliRBM binary input`, `BernoulliRBM CSR input`, `BernoulliRBM partial_fit`, `MLPClassifier fast default`, `MLPClassifier early_stopping`, `MLPClassifier sgd`, `MLPClassifier lbfgs`, `MLPClassifier multiclass early_stopping`, `MLPClassifier tanh` |

**With the bit-identical settings** these calls give exactly the stock library's results:

| Library | Calls |
|---|---|
| XGBoost | default regression, pseudo-Huber, absolute error, quantile, Poisson, Tweedie, binary logistic, multiclass softprob, sample weights, missing values, early stopping, lossguide, subsample + colsample, monotone constraints, max_depth 12, max_bin 512, scale_pos_weight 3, num_parallel_tree 4, booster dart, booster gblinear, tree_method approx, tree_method exact, gradient-based sampling, ranking pairwise, ranking ndcg, categorical feature, custom objective, XGBRegressor.fit, XGBClassifier.fit, XGBClassifier multiclass, XGBRanker.fit, xgb.cv, QuantileDMatrix, pandas DataFrame |
| LightGBM | default regression, L1, Huber, quantile, Poisson, binary, multiclass, lambdarank, sample weights, missing values, early stopping, categorical feature, pre-built Dataset, bagging + feature_fraction, GOSS, DART, random forest mode, linear_tree, extra_trees, monotone constraints, max_depth 6, max_bin 511, LGBMRegressor.fit, LGBMClassifier.fit, LGBMRanker.fit, lgb.cv, pandas DataFrame |
| CatBoost | default regression (RMSE), MAE, Quantile, sample weights, missing values, early stopping, depth 10, Bernoulli bootstrap, Bayesian bootstrap, MVS bootstrap, rsm 0.5, Pool input, pandas DataFrame |
| scikit-learn | `DecisionTreeRegressor`, `DecisionTreeClassifier`, `ExtraTreeRegressor`, `ExtraTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, `IsolationForest`, `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `GradientBoostingRegressor`, `GradientBoostingClassifier`, `AdaBoostRegressor`, `BaggingRegressor`, `AdaBoostClassifier`, `BaggingClassifier`, `LinearRegression`, `Ridge`, `LogisticRegression`, `Lasso`, `ElasticNet`, `BayesianRidge`, `ARDRegression`, `Lars`, `LassoLars`, `HuberRegressor`, `QuantileRegressor`, `SGDRegressor`, `GammaRegressor`, `TweedieRegressor`, `SGDClassifier`, `TruncatedSVD`, `FactorAnalysis`, `NMF`, `FastICA`, `GaussianNB`, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `SVC`, `SVR`, `LinearSVC`, `LinearSVR`, `NuSVC`, `NuSVR`, `OneClassSVM`, `KNeighborsClassifier`, `KNeighborsRegressor`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `OneHotEncoder`, `OrdinalEncoder`, `MaxAbsScaler`, `SimpleImputer`, `KernelRidge`, `GaussianProcessRegressor`, `MLPRegressor`, `MLPClassifier`, `BernoulliRBM`, `PoissonRegressor count target`, `PoissonRegressor count target newton-cholesky`, `TweedieRegressor power 1.5 count target`, `SGDRegressor early_stopping`, `SGDRegressor average elasticnet`, `SGDClassifier log_loss`, `StandardScaler with NaN`, `StandardScaler float32`, `StandardScaler pandas DataFrame`, `StandardScaler partial_fit`, `StandardScaler with_mean=False`, `MinMaxScaler feature_range`, `MaxAbsScaler with NaN`, `RobustScaler quantile_range`, `RobustScaler with NaN`, `SimpleImputer mean with NaN`, `SimpleImputer median`, `SimpleImputer most_frequent`, `SimpleImputer constant`, `OneHotEncoder sparse_output=False`, `OneHotEncoder float with NaN`, `OneHotEncoder str`, `OneHotEncoder pandas DataFrame`, `OneHotEncoder drop first`, `OrdinalEncoder float with NaN`, `OrdinalEncoder str`, `OrdinalEncoder use_encoded_value`, `SVC default (converged)`, `SVC class_weight balanced`, `SVC probability`, `SVC linear kernel`, `SVC poly kernel`, `SVC sigmoid kernel`, `SVC gamma auto, C 10, tol 1e-4`, `SVC shrinking off`, `SVC ovo`, `SVR default (converged)`, `SVR linear kernel`, `SVR epsilon 0.5, C 5`, `NuSVC default (converged)`, `NuSVC probability`, `NuSVR default (converged)`, `OneClassSVM default (converged)`, `KMeans elkan`, `KMeans init random`, `AgglomerativeClustering complete`, `AgglomerativeClustering average`, `AgglomerativeClustering single`, `NMF init random`, `NMF shuffle`, `NMF fit_transform`, `FastICA deflation`, `FastICA exp`, `FastICA whiten False`, `FastICA eigh`, `FastICA fit_transform`, `NearestNeighbors kneighbors`, `KNeighborsClassifier weights=distance`, `KNeighborsClassifier brute`, `KNeighborsRegressor kd_tree 3 features`, `KNeighborsRegressor ball_tree`, `KNeighborsClassifier manhattan`, `NearestNeighbors radius_neighbors`, `DBSCAN 3 features`, `MLPRegressor fast default`, `MLPRegressor early_stopping`, `MLPRegressor sgd`, `MLPRegressor lbfgs`, `MLPRegressor poisson count target`, `MLPRegressor tanh`, `MLPRegressor poisson fast default`, `BernoulliRBM binary input`, `BernoulliRBM CSR input`, `BernoulliRBM partial_fit`, `MLPClassifier fast default`, `MLPClassifier early_stopping`, `MLPClassifier sgd`, `MLPClassifier lbfgs`, `MLPClassifier multiclass early_stopping`, `MLPClassifier tanh` |

In that mode any other call runs on the stock library, so the result is the stock library's either way.
<!-- coverage:end -->

One difference on Linux: with the bit-identical settings, CatBoost fits with sample weights run on
the stock library.

## Next

More neural nets, LLM inference, GPUs, Intel, Windows.

## Licence

The Python files are open source under the Apache License, Version 2.0 (`LICENSE`). The compiled
library that ships inside the package is free to use and to redistribute with the package, under the
SHIRA Binary Licence (`LICENSE-BINARY`). `NOTICE` lists the libraries SHIRA works with and their
licences.

## Examples and docs

- [`examples/`](examples): one short runnable script per use case.
- [Install](docs/install.md), [using SHIRA](docs/usage.md), [bit-identical results](docs/bit-identical.md),
  [what is covered](docs/coverage.md), [troubleshooting](docs/troubleshooting.md).
