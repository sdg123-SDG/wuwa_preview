"""模型注册表：分类器（任务一、二）和排序器（任务三）。参数用 dict 传入，runner 的网格直接展开成这些 dict。"""

import numpy as np


def make_classifier(name, params, seed, n_jobs):
    p = dict(params)
    if name == "lr":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            C=p.get("C", 1.0),
            max_iter=p.get("max_iter", 300),
            class_weight=p.get("class_weight", "balanced"),
            random_state=seed,
        )
    if name == "linsvm":
        from sklearn.svm import LinearSVC

        return LinearSVC(
            C=p.get("C", 1.0),
            max_iter=p.get("max_iter", 2000),
            class_weight=p.get("class_weight", "balanced"),
            dual="auto",
            random_state=seed,
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=p.get("n_estimators", 300),
            num_leaves=p.get("num_leaves", 31),
            learning_rate=p.get("learning_rate", 0.05),
            subsample=p.get("subsample", 0.8),
            subsample_freq=1,
            colsample_bytree=p.get("colsample_bytree", 0.8),
            min_child_samples=p.get("min_child_samples", 20),
            class_weight=p.get("class_weight", "balanced"),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(
            hidden_layer_sizes=tuple(p.get("hidden", [128])),
            alpha=p.get("alpha", 1e-4),
            max_iter=p.get("max_iter", 200),
            early_stopping=True,
            n_iter_no_change=8,
            random_state=seed,
        )
    if name == "majority":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"未知分类器 {name}")


def proba(model, X):
    """统一返回 (n, K) 的类别分数；没有 predict_proba 的（LinearSVC）用 decision_function 做 softmax。"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    if d.ndim == 1:
        d = np.stack([-d, d], 1)
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class LRRanker:
    """把“展示价值>0”当二分类，分数用 decision_function。"""

    def __init__(self, p, seed, n_jobs):
        from sklearn.linear_model import LogisticRegression

        self.m = LogisticRegression(
            C=p.get("C", 1.0),
            max_iter=p.get("max_iter", 300),
            class_weight=p.get("class_weight", "balanced"),
            random_state=seed,
        )

    def fit(self, X, gains, sizes):
        self.m.fit(X, (np.asarray(gains) > 0).astype(int))
        return self

    def score(self, X):
        return self.m.decision_function(X)


class LGBMRegRanker:
    """回归展示价值（0/1/2），用预测值排序。"""

    def __init__(self, p, seed, n_jobs):
        from lightgbm import LGBMRegressor

        self.m = LGBMRegressor(
            n_estimators=p.get("n_estimators", 300),
            num_leaves=p.get("num_leaves", 15),
            learning_rate=p.get("learning_rate", 0.05),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=p.get("min_child_samples", 10),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )

    def fit(self, X, gains, sizes):
        self.m.fit(X, np.asarray(gains, float))
        return self

    def score(self, X):
        return self.m.predict(X)


class LambdaRankRanker:
    """LightGBM LambdaRank：直接优化章节内的排序；训练行必须按章节连续排列，sizes 是各章节的候选数。"""

    def __init__(self, p, seed, n_jobs):
        from lightgbm import LGBMRanker

        self.m = LGBMRanker(
            objective="lambdarank",
            n_estimators=p.get("n_estimators", 300),
            num_leaves=p.get("num_leaves", 15),
            learning_rate=p.get("learning_rate", 0.05),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=p.get("min_child_samples", 10),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )

    def fit(self, X, gains, sizes):
        self.m.fit(X, np.asarray(gains).astype(int), group=list(sizes))
        return self

    def score(self, X):
        return self.m.predict(X)


RANKERS = {"lr": LRRanker, "lgbm_reg": LGBMRegRanker, "lambdarank": LambdaRankRanker}
