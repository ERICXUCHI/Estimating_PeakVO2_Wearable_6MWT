import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from dataloader.dataset import TABULAR


def _splits(gender, shared, count, seed):
    """Keep participants from the same recording together in every inner fit."""
    rows = np.arange(len(gender))
    cv = StratifiedKFold(count, shuffle=True, random_state=seed)
    groups = [hold for _, hold in cv.split(rows, gender)]
    if shared.any():
        a, b = np.flatnonzero(shared)
        first = next(group for group in groups if a in group)
        second = next(group for group in groups if b in group)
        if first is not second:
            swap = next((i for i in first if i != a and gender[i] == gender[b]), None)
            if swap is None:
                swap = next(i for i in first if i != a)
            first[first == swap], second[second == b] = b, swap
    for hold in groups:
        yield np.setdiff1d(rows, hold), np.sort(hold)


def _predict(x, train, test, y, *steps):
    model = make_pipeline(SimpleImputer(strategy="median"), *steps)
    model.fit(x[train], y)
    return np.asarray(model.predict(x[test]), dtype=float).ravel()


def _ridge_baseline(features, train, test, y):
    clinical = features["tabular"]
    poly = _predict(clinical, train, test, y, PolynomialFeatures(2, include_bias=False),
                    StandardScaler(), Ridge(alpha=300))
    raw = np.c_[clinical, features["raw"], features["physiology"]]
    selected = _predict(raw, train, test, y, StandardScaler(), SelectKBest(f_regression, k=80),
                        Ridge(alpha=100))

    # Each modality gets its own projection fitted on the training partition.
    blocks = []
    for name, width in (("tabular", 0), ("ecg_embedding", 8), ("ppg_embedding", 8),
                        ("ecg_raw", 6), ("ppg_imu_raw", 12), ("physiology", 10)):
        x = features[name]
        steps = [SimpleImputer(strategy="median"), StandardScaler()]
        if width:
            components = min(width, len(train), x.shape[1])
            steps.append(PCA(components, svd_solver="randomized", random_state=42))
        transform = make_pipeline(*steps)
        blocks.append(np.vstack((transform.fit_transform(x[train]), transform.transform(x[test]))))
    design = np.column_stack(blocks)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(design[:len(y)], y)
    return 0.5 * poly + 0.1 * ridge.predict(design[len(y):]) + 0.4 * selected


class TabularRegressor:
    """Fit TabPFN and ridge on prepared clinical and sensor feature matrices."""

    def __init__(self, features, shared, checkpoint, device="cuda"):
        self.checkpoint = str(checkpoint)
        self.device = device
        self.shared = np.asarray(shared, dtype=bool)
        x = {name: np.asarray(features[name], dtype=float) for name in TABULAR}
        self.gender = x["tabular"][:, 0]
        self.weight = x["tabular"][:, 3]
        x["raw"] = np.c_[x["ecg_raw"], x["ppg_imu_raw"]]
        x["foundation"] = np.c_[x["ecg_embedding"], x["ppg_embedding"]]
        self.features = x

    def _tabpfn(self, seed, temperature, estimators=32):
        from tabpfn import TabPFNRegressor

        return TabPFNRegressor(
            model_path=self.checkpoint, device=self.device, n_estimators=estimators,
            softmax_temperature=temperature, random_state=seed, fit_mode="fit_preprocessors",
            n_preprocessing_jobs=1, show_progress_bar=False,
        )

    def _baseline(self, train, test, y, seed):
        x = self.features
        oof = np.empty(len(train))
        for fit, hold in _splits(self.gender[train], self.shared[train], 4, 2718 + seed):
            oof[hold] = _ridge_baseline(x, train[fit], train[hold], y[fit])
        error = y - oof
        base = _ridge_baseline(x, train, test, y)

        def pls(name, components=1, rows=slice(None)):
            return _predict(x[name], train[rows], test, error[rows], StandardScaler(),
                            PLSRegression(n_components=components, scale=False, max_iter=2000))

        raw = x["raw"]
        context = np.c_[raw, raw * self.gender[:, None]]
        raw_delta = _predict(raw, train, test, error, StandardScaler(),
                             SelectKBest(f_regression, k=40), Ridge(alpha=300))
        context_delta = _predict(context, train, test, error, StandardScaler(),
                                 SelectKBest(f_regression, k=80), Ridge(alpha=1000))
        female = self.gender[test] == 0
        estimate = np.where(female, base + 0.4 * raw_delta + 0.4 * pls("foundation"),
                            base + 0.8 * context_delta + 0.4 * pls("ppg_embedding"))

        direct = self._tabpfn(4200 + seed, 0.5).fit(x["tabular"][train], y)
        clinical = np.asarray(direct.predict(x["tabular"][test]), dtype=float).ravel()
        estimate = np.where(female, 0.7 * estimate + 0.3 * clinical, estimate)
        embedding = _predict(x["foundation"], train, test, error,
                             SelectKBest(f_regression, k=20), self._tabpfn(9000 + seed, 0.7))
        weight = np.where(female, 0.2, 0.1)
        estimate = (1 - weight) * estimate + weight * (base + embedding)
        heart = 0.8 * estimate + 0.2 * (base + pls("heart_rate", 2))
        temporal = base + pls("ppg_dynamic", rows=self.gender[train] == 1)
        return np.where(female, estimate, 0.6 * heart + 0.4 * temporal)

    def fit_fold(self, train, test, target, fold):
        """Return cross-fitted training errors and three estimates for the held-out walks."""
        if target.shape != train.shape or np.intersect1d(train, test).size:
            raise ValueError("Pass disjoint row indices and one target per training row")

        oof = np.empty(len(train))
        splits = _splits(self.gender[train], self.shared[train], 5, 17100 + fold)
        for j, (fit, hold) in enumerate(splits, 1):
            seed = 17200 + 100 * fold + j
            oof[hold] = self._baseline(train[fit], train[hold], target[fit], seed)
        error = target - oof
        baseline = self._baseline(train, test, target, 17300 + fold)

        x = self.features["residual_features"]
        model = self._tabpfn(17400 + fold, 0.7, estimators=4)
        tabpfn = _predict(x, train, test, error, SelectKBest(f_regression, k=32), model)
        ridge = _predict(x, train, test, error, StandardScaler(),
                         SelectKBest(f_regression, k=40), Ridge(alpha=1000))
        correction = 0.125 * (tabpfn + ridge)

        mass_target = target * self.weight[train]
        absolute = _predict(self.features["tabular"], train, test, mass_target,
                            StandardScaler(), Ridge(alpha=100))
        estimates = np.column_stack((baseline, correction, absolute / self.weight[test]))
        return error, estimates
