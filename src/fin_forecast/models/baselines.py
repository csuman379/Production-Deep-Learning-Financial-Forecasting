"""Non-deep-learning baselines sharing a common fit/predict/save/load interface."""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge


class TabularQuantileBaseline(ABC):
    """Base interface for non-DL quantile baselines evaluated on identical folds."""

    def __init__(self, quantiles: Sequence[float]) -> None:
        self.quantiles = [float(q) for q in quantiles]

    @abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TabularQuantileBaseline:
        ...

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return array of shape (N, len(quantiles))."""
        ...

    @abstractmethod
    def save(self, directory: Path) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> TabularQuantileBaseline:
        ...


class ZeroReturnBaseline(TabularQuantileBaseline):
    """Zero-return (random-walk) median + empirical train-fold residual quantiles."""

    def __init__(self, quantiles: Sequence[float]) -> None:
        super().__init__(quantiles)
        self.q_offsets: np.ndarray | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> ZeroReturnBaseline:
        del x_train, x_val, y_val, sample_weight
        self.q_offsets = np.quantile(y_train, self.quantiles).astype(np.float32)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.q_offsets is None:
            raise RuntimeError("ZeroReturnBaseline must be fitted first.")
        return np.tile(self.q_offsets.reshape(1, -1), (len(x), 1)).astype(np.float32)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "zero",
            "quantiles": self.quantiles,
            "q_offsets": self.q_offsets.tolist() if self.q_offsets is not None else [],
        }
        (directory / "model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> ZeroReturnBaseline:
        data = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        inst = cls(data["quantiles"])
        inst.q_offsets = np.asarray(data["q_offsets"], dtype=np.float32)
        return inst


class RidgeQuantileBaseline(TabularQuantileBaseline):
    """L2-regularized linear baseline with empirical train-fold residual quantiles."""

    def __init__(
        self,
        quantiles: Sequence[float],
        alpha: float = 50.0,
        fit_intercept: bool = True,
    ) -> None:
        super().__init__(quantiles)
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        self.resid_quantiles: np.ndarray | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> RidgeQuantileBaseline:
        del x_val, y_val
        self.model.fit(x_train, y_train, sample_weight=sample_weight)
        preds = self.model.predict(x_train)
        resid = y_train - preds
        self.resid_quantiles = np.quantile(resid, self.quantiles).astype(np.float32)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.resid_quantiles is None:
            raise RuntimeError("RidgeQuantileBaseline must be fitted first.")
        point = self.model.predict(x).reshape(-1, 1).astype(np.float32)
        out = point + self.resid_quantiles.reshape(1, -1)
        return np.sort(out, axis=1).astype(np.float32)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "ridge",
            "quantiles": self.quantiles,
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "coef": self.model.coef_.tolist(),
            "intercept": float(self.model.intercept_),
            "resid_quantiles": (
                self.resid_quantiles.tolist() if self.resid_quantiles is not None else []
            ),
        }
        (directory / "model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> RidgeQuantileBaseline:
        data = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        inst = cls(
            quantiles=data["quantiles"],
            alpha=float(data["alpha"]),
            fit_intercept=bool(data["fit_intercept"]),
        )
        inst.model.coef_ = np.asarray(data["coef"], dtype=np.float64)
        inst.model.intercept_ = float(data["intercept"])
        inst.resid_quantiles = np.asarray(data["resid_quantiles"], dtype=np.float32)
        return inst


class LightGBMQuantileBaseline(TabularQuantileBaseline):
    """Per-quantile LightGBM regressors with early stopping on purged validation set."""

    def __init__(self, quantiles: Sequence[float], params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(quantiles)
        self.params = dict(params or {})
        self.seed = seed
        self.models: dict[float, Any] = {}

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> LightGBMQuantileBaseline:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed. Install with `pip install -e .[lgbm]`."
            ) from exc

        cfg = dict(self.params)
        cfg.pop("name", None)
        cfg.pop("time_decay_half_life_days", None)
        early_stopping = int(cfg.pop("early_stopping_rounds", 50))

        self.models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                random_state=self.seed,
                verbosity=-1,
                **cfg,
            )
            callbacks = [lgb.early_stopping(early_stopping, verbose=False)] if x_val is not None and y_val is not None else None
            eval_set = [(x_val, y_val)] if x_val is not None and y_val is not None else None
            model.fit(
                x_train,
                y_train,
                sample_weight=sample_weight,
                eval_set=eval_set,
                callbacks=callbacks,
            )
            self.models[q] = model
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.models:
            raise RuntimeError("LightGBMQuantileBaseline must be fitted first.")
        cols = [self.models[q].predict(x).reshape(-1, 1) for q in self.quantiles]
        out = np.concatenate(cols, axis=1)
        return np.sort(out, axis=1).astype(np.float32)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "lgbm_models.pkl").open("wb") as fh:
            pickle.dump({"quantiles": self.quantiles, "params": self.params, "seed": self.seed, "models": self.models}, fh)

    @classmethod
    def load(cls, directory: Path) -> LightGBMQuantileBaseline:
        with (directory / "lgbm_models.pkl").open("rb") as fh:
            payload = pickle.load(fh)
        inst = cls(quantiles=payload["quantiles"], params=payload["params"], seed=payload["seed"])
        inst.models = payload["models"]
        return inst
