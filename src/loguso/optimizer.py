from __future__ import annotations

"""
loguso.py

Logarithmically partitioned mixed-variable surrogate optimization.

The implementation is intentionally compatible with the earlier dsopt-style
argument handling, while extending the surrogate family to CatBoost,
XGBoost, and LightGBM.
"""

import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor


from .arguments import analyze_arguments, hypercube_to_arguments
from .mipt import mipt
from .uncertainty import (
    MIPTUncertainty,
    APosterioriUncertainty,
    VoronoiUncertainty,
)


# ---------------------------------------------------------------------------
# Small utilities.
# ---------------------------------------------------------------------------
EPS = 1e-12
DUAL_OPT_MODES = {"both", "both-fix", "both-fix-min", "both-fix-max", "both-ext-min", "both-ext-max"}
EXTENDED_DUAL_OPT_MODES = {"both-ext-min", "both-ext-max"}


def _compute_exp_func(payload: Tuple[Any, Dict[str, Any]]) -> float:
    exp_func, point = payload
    return float(exp_func(**point))


def _is_dual_opt(opt: str) -> bool:
    return opt in DUAL_OPT_MODES


@dataclass
class LocalSearchConfig:
    max_iters: int = 20
    ordered_radius_fraction: float = 0.10
    categorical_radius: int = 2
    max_cat_alternatives: int = 8
    two_move_samples: int = 24
    kick_samples: int = 8
    uncertainty_slack: float = 0.05
    expand_rate: float = 1.25
    shrink_rate: float = 0.65
    tabu_tenure: int = 12


@dataclass
class _SelectionRecord:
    indices: np.ndarray
    direction: str
    predicted_value: float
    uncertainty: float
    part_id: int
    part_bounds: Tuple[float, float]


# ---------------------------------------------------------------------------
# Discrete encodings.
# ---------------------------------------------------------------------------
def _hypercube_to_indices(hyperpoints: np.ndarray, arg_len: np.ndarray) -> np.ndarray:
    hyper = np.atleast_2d(np.asarray(hyperpoints, dtype=float))
    idx = np.floor(hyper * arg_len.reshape(1, -1)).astype(int)
    max_idx = arg_len.reshape(1, -1) - 1
    np.clip(idx, 0, max_idx, out=idx)
    return idx



def _indices_to_hyper_centers(indices: np.ndarray, arg_len: np.ndarray) -> np.ndarray:
    idx = np.atleast_2d(np.asarray(indices, dtype=float))
    return (idx + 0.5) / arg_len.reshape(1, -1)



def _indices_to_sample(
    indices: np.ndarray,
    arg_type: np.ndarray,
    arg_array: np.ndarray,
) -> pd.DataFrame:
    idx = np.atleast_2d(np.asarray(indices, dtype=int))
    dim = idx.shape[1]
    data = np.empty(idx.shape, dtype=object)
    for j in range(dim):
        data[:, j] = arg_array[j][idx[:, j]]

    df = pd.DataFrame(data=data)
    for j in range(dim):
        if arg_type[j] == "c":
            categories = list(arg_array[j])
            df[j] = pd.Categorical(df[j], categories=categories)
        else:
            df[j] = df[j].astype(float)
    return df



def _indices_to_arguments(indices: np.ndarray, arg_dict: Dict[str, Any], arg_len: np.ndarray) -> List[Dict[str, Any]]:
    hyper = _indices_to_hyper_centers(indices, arg_len)
    return hypercube_to_arguments(hyper, arg_dict)



def _unique_row_indices(indices: np.ndarray) -> np.ndarray:
    if len(indices) == 0:
        return np.empty((0,), dtype=int)
    _, keep = np.unique(indices, axis=0, return_index=True)
    return np.sort(keep)



def _row_tuple(row: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(x) for x in row.tolist())



def _point_key_set(indices: np.ndarray) -> set[Tuple[int, ...]]:
    return {_row_tuple(row) for row in indices}



def _evaluate_parallel(
    executor: Optional[ProcessPoolExecutor],
    exp_func: Any,
    points: Sequence[Dict[str, Any]],
) -> np.ndarray:
    if executor is None:
        values = [_compute_exp_func((exp_func, p)) for p in points]
        return np.asarray(values, dtype=float)
    values = list(executor.map(_compute_exp_func, [(exp_func, p) for p in points]))
    return np.asarray(values, dtype=float)


# ---------------------------------------------------------------------------
# Surrogate models.
# ---------------------------------------------------------------------------
class BaseSurrogate:
    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class CatBoostSurrogate(BaseSurrogate):
    def __init__(
        self,
        cat_cols: Sequence[int],
        probabilistic: bool,
        model_seed: int,
        thread_count: int = 1,
        val_fraction: float = 0.2,
    ) -> None:
        self.cat_cols = list(cat_cols)
        self.probabilistic = probabilistic
        self.model_seed = int(model_seed)
        self.thread_count = int(max(1, thread_count))
        self.val_fraction = float(max(0.0, min(0.4, val_fraction)))
        self.model: Optional[CatBoostRegressor] = None

    def _build(self) -> CatBoostRegressor:
        return CatBoostRegressor(
            loss_function="RMSEWithUncertainty" if self.probabilistic else "RMSE",
            eval_metric="RMSE",
            iterations=900,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=8.0,
            random_strength=1.0,
            bootstrap_type="Bayesian",
            bagging_temperature=1.0,
            boosting_type="Ordered",
            grow_policy="SymmetricTree",
            posterior_sampling=True,
            random_seed=self.model_seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=self.thread_count,
        )

    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        values = np.asarray(values, dtype=float)
        model = self._build()
        n = len(values)
        valid = int(round(self.val_fraction * n))
        if n >= 25 and 5 <= valid < n:
            perm = rng.permutation(n)
            valid_idx = perm[:valid]
            train_idx = perm[valid:]
            model.fit(
                sample.iloc[train_idx],
                values[train_idx],
                cat_features=self.cat_cols,
                eval_set=(sample.iloc[valid_idx], values[valid_idx]),
                use_best_model=True,
                verbose=False,
            )
        else:
            model.fit(sample, values, cat_features=self.cat_cols, verbose=False)
        self.model = model

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("CatBoost surrogate has not been fitted")
        pred = self.model.predict(sample)
        pred = np.asarray(pred)
        if pred.ndim == 2:
            return pred[:, 0].astype(float)
        return pred.astype(float)

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("CatBoost surrogate has not been fitted")
        if self.probabilistic:
            pred = np.asarray(self.model.predict(sample), dtype=float)
            if pred.ndim == 2 and pred.shape[1] >= 2:
                return np.maximum(pred[:, 1], 0.0)
            return np.zeros(len(sample), dtype=float)

        pred = np.asarray(
            self.model.virtual_ensembles_predict(
                sample,
                prediction_type="TotalUncertainty",
                virtual_ensembles_count=16,
            ),
            dtype=float,
        )
        if pred.ndim == 2 and pred.shape[1] >= 2:
            return np.maximum(pred[:, 1], 0.0)
        return np.zeros(len(sample), dtype=float)


class XGBoostSurrogate(BaseSurrogate):
    def __init__(self, model_seed: int, n_jobs: int = 1) -> None:
        self.model_seed = int(model_seed)
        self.n_jobs = int(max(1, n_jobs))
        self.model: Optional[xgb.XGBRegressor] = None

    def _build(self, seed: int) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=1,
            grow_policy="depthwise",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=3,
            gamma=0.5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=0.0,
            random_state=int(seed),
            n_jobs=self.n_jobs,
            verbosity=0,
        )

    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        model = self._build(self.model_seed)
        model.fit(sample, np.asarray(values, dtype=float), verbose=False)
        self.model = model

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoost surrogate has not been fitted")
        return np.asarray(self.model.predict(sample), dtype=float)

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(sample), dtype=float)


class XGBoostEnsembleSurrogate(BaseSurrogate):
    def __init__(self, model_seed: int, ensemble_size: int = 8, n_jobs: int = 1) -> None:
        self.model_seed = int(model_seed)
        self.ensemble_size = int(max(2, ensemble_size))
        self.n_jobs = int(max(1, n_jobs))
        self.models: List[xgb.XGBRegressor] = []

    def _build(self, seed: int) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=1,
            grow_policy="depthwise",
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=3,
            gamma=0.5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=0.0,
            random_state=int(seed),
            n_jobs=self.n_jobs,
            verbosity=0,
        )

    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        self.models = []
        values = np.asarray(values, dtype=float)
        n = len(values)
        for _ in range(self.ensemble_size):
            seed = int(rng.integers(0, 2**31 - 1))
            boot = rng.integers(0, n, size=n)
            model = self._build(seed)
            model.fit(sample.iloc[boot], values[boot], verbose=False)
            self.models.append(model)

    def _stacked_predictions(self, sample: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError("XGBoost ensemble surrogate has not been fitted")
        preds = [np.asarray(model.predict(sample), dtype=float) for model in self.models]
        return np.column_stack(preds)

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        preds = self._stacked_predictions(sample)
        return preds.mean(axis=1)

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        preds = self._stacked_predictions(sample)
        unc = preds.std(axis=1, ddof=1)
        return np.maximum(unc, 0.0)


class LightGBMSurrogate(BaseSurrogate):
    def __init__(self, cat_cols: Sequence[int], model_seed: int, n_jobs: int = 1) -> None:
        self.cat_cols = list(cat_cols)
        self.model_seed = int(model_seed)
        self.n_jobs = int(max(1, n_jobs))
        self.model: Optional[LGBMRegressor] = None

    def _build(self, seed: int) -> LGBMRegressor:
        return LGBMRegressor(
            objective="regression",
            boosting_type="gbdt",
            n_estimators=450,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=8,
            min_split_gain=0.1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=5.0,
            random_state=int(seed),
            verbosity=-1,
            n_jobs=self.n_jobs,
        )

    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        model = self._build(self.model_seed)
        model.fit(sample, np.asarray(values, dtype=float), categorical_feature=self.cat_cols)
        self.model = model

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBM surrogate has not been fitted")
        return np.asarray(self.model.predict(sample), dtype=float)

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(sample), dtype=float)


class LightGBMEnsembleSurrogate(BaseSurrogate):
    def __init__(self, cat_cols: Sequence[int], model_seed: int, ensemble_size: int = 8, n_jobs: int = 1) -> None:
        self.cat_cols = list(cat_cols)
        self.model_seed = int(model_seed)
        self.ensemble_size = int(max(2, ensemble_size))
        self.n_jobs = int(max(1, n_jobs))
        self.models: List[LGBMRegressor] = []

    def _build(self, seed: int) -> LGBMRegressor:
        return LGBMRegressor(
            objective="regression",
            boosting_type="gbdt",
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=8,
            min_split_gain=0.1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=5.0,
            random_state=int(seed),
            verbosity=-1,
            n_jobs=self.n_jobs,
        )

    def fit(self, sample: pd.DataFrame, values: np.ndarray, rng: np.random.Generator) -> None:
        self.models = []
        values = np.asarray(values, dtype=float)
        n = len(values)
        for _ in range(self.ensemble_size):
            seed = int(rng.integers(0, 2**31 - 1))
            boot = rng.integers(0, n, size=n)
            model = self._build(seed)
            model.fit(sample.iloc[boot], values[boot], categorical_feature=self.cat_cols)
            self.models.append(model)

    def _stacked_predictions(self, sample: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError("LightGBM ensemble surrogate has not been fitted")
        preds = [np.asarray(model.predict(sample), dtype=float) for model in self.models]
        return np.column_stack(preds)

    def predict_mean(self, sample: pd.DataFrame) -> np.ndarray:
        preds = self._stacked_predictions(sample)
        return preds.mean(axis=1)

    def predict_uncertainty(self, sample: pd.DataFrame) -> np.ndarray:
        preds = self._stacked_predictions(sample)
        unc = preds.std(axis=1, ddof=1)
        return np.maximum(unc, 0.0)


# ---------------------------------------------------------------------------
# A-posteriori uncertainty with spread-based denominator for opt='both'.
# ---------------------------------------------------------------------------
class SpreadAwareAPosterioriUncertainty:
    EPSILON = 1e-10

    def __init__(self, init_sample: pd.DataFrame, init_values: Sequence[float], alpha: float) -> None:
        self.alpha = float(alpha)
        values = np.asarray(init_values, dtype=float)
        n = len(values)
        if n < 4:
            self.rel_errors = np.full(n, 1.0, dtype=float)
            self.uncertain_xgb = self._make_model(0)
            self.uncertain_xgb.fit(init_sample, self.rel_errors, verbose=False)
            return

        k = n // 2
        div1_sample = init_sample.iloc[:k]
        div1_values = values[:k]
        div2_sample = init_sample.iloc[k:]
        div2_values = values[k:]

        uncertain_xgb1 = self._make_model(11)
        uncertain_xgb1.fit(div1_sample, div1_values, verbose=False)

        uncertain_xgb2 = self._make_model(29)
        uncertain_xgb2.fit(div2_sample, div2_values, verbose=False)

        init_predictions = np.concatenate(
            [uncertain_xgb2.predict(div1_sample), uncertain_xgb1.predict(div2_sample)]
        )
        spread = max(np.max(values) - np.min(values), self.EPSILON)
        self.rel_errors = np.abs(init_predictions - values) / spread

        self.uncertain_xgb = self._make_model(47)
        self.uncertain_xgb.fit(init_sample, self.rel_errors, verbose=False)

    @staticmethod
    def _make_model(seed: int) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            tree_method="hist",
            objective="reg:squarederror",
            enable_categorical=True,
            max_cat_to_onehot=1,
            learning_rate=0.08,
            max_depth=4,
            n_estimators=300,
            verbosity=0,
            random_state=int(seed),
            n_jobs=1,
        )

    def predict(self, cand_sample: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.uncertain_xgb.predict(cand_sample), dtype=float)

    def update(
        self,
        computed_sample: pd.DataFrame,
        predicted_values: Sequence[float],
        computed_values: Sequence[float],
        all_values: Optional[Sequence[float]] = None,
    ) -> None:
        predicted_values = np.asarray(predicted_values, dtype=float)
        computed_values = np.asarray(computed_values, dtype=float)
        scale_values = np.asarray(all_values if all_values is not None else computed_values, dtype=float)
        spread = max(np.max(scale_values) - np.min(scale_values), self.EPSILON)
        rel_errors_new = np.abs(predicted_values - computed_values) / spread
        self.rel_errors = np.concatenate([self.alpha * self.rel_errors, rel_errors_new])
        self.uncertain_xgb.fit(computed_sample, self.rel_errors, verbose=False)


# ---------------------------------------------------------------------------
# Prediction helpers.
# ---------------------------------------------------------------------------
def _build_surrogate(
    model: str,
    uncertainty_metric: str,
    cat_cols: Sequence[int],
    rng: np.random.Generator,
    surrogate_n_jobs: int,
    natural_ensemble_size: int,
) -> BaseSurrogate:
    family = model.lower()
    seed = int(rng.integers(0, 2**31 - 1))

    if family == "catboost":
        return CatBoostSurrogate(
            cat_cols=cat_cols,
            probabilistic=(uncertainty_metric == "natural"),
            model_seed=seed,
            thread_count=surrogate_n_jobs,
        )
    if family == "xgboost":
        if uncertainty_metric == "natural":
            return XGBoostEnsembleSurrogate(seed, ensemble_size=natural_ensemble_size, n_jobs=surrogate_n_jobs)
        return XGBoostSurrogate(seed, n_jobs=surrogate_n_jobs)
    if family == "lightgbm":
        if uncertainty_metric == "natural":
            return LightGBMEnsembleSurrogate(
                cat_cols=cat_cols,
                model_seed=seed,
                ensemble_size=natural_ensemble_size,
                n_jobs=surrogate_n_jobs,
            )
        return LightGBMSurrogate(cat_cols=cat_cols, model_seed=seed, n_jobs=surrogate_n_jobs)

    raise ValueError(f"Unsupported surrogate model family: {model}")



def _make_uncertainty_model(
    uncertainty_metric: str,
    dim: int,
    computed_sample: pd.DataFrame,
    computed_values: np.ndarray,
    alpha: float,
    opt: str,
    seed: Optional[int],
):
    metric = uncertainty_metric.lower()
    if metric == "mipt":
        return MIPTUncertainty(dim)
    if metric == "aposteriori":
        if _is_dual_opt(opt):
            return SpreadAwareAPosterioriUncertainty(computed_sample, computed_values, alpha)
        return APosterioriUncertainty(computed_sample, computed_values, alpha)
    if metric == "voronoi":
        return VoronoiUncertainty(seed=seed)
    if metric == "natural":
        return None
    raise ValueError(f"Unsupported uncertainty metric: {uncertainty_metric}")



def _predict_mean_and_uncertainty(
    indices: np.ndarray,
    surrogate: BaseSurrogate,
    uncertainty_metric: str,
    uncertainty_model: Any,
    computed_hyper: np.ndarray,
    arg_type: np.ndarray,
    arg_array: np.ndarray,
    arg_len: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    sample = _indices_to_sample(indices, arg_type=arg_type, arg_array=arg_array)
    hyper = _indices_to_hyper_centers(indices, arg_len)
    mean = surrogate.predict_mean(sample)

    metric = uncertainty_metric.lower()
    if metric == "natural":
        unc = surrogate.predict_uncertainty(sample)
    elif metric == "mipt":
        unc = np.asarray(uncertainty_model.predict(hyper, computed_hyper), dtype=float)
    elif metric == "aposteriori":
        unc = np.asarray(uncertainty_model.predict(sample), dtype=float)
    elif metric == "voronoi":
        unc = np.asarray(uncertainty_model.predict(hyper, computed_hyper), dtype=float)
    else:
        raise ValueError(f"Unsupported uncertainty metric: {uncertainty_metric}")

    return np.asarray(mean, dtype=float), np.asarray(unc, dtype=float), sample, hyper


# ---------------------------------------------------------------------------
# Candidate partitioning.
# ---------------------------------------------------------------------------
def _largest_remainder_allocation(weights: np.ndarray, total: int) -> np.ndarray:
    if total <= 0:
        return np.zeros(len(weights), dtype=int)
    scaled = np.asarray(weights, dtype=float)
    scaled = scaled / max(np.sum(scaled), EPS)
    raw = scaled * float(total)
    base = np.floor(raw).astype(int)
    remainder = raw - base
    shortfall = total - int(base.sum())
    if shortfall > 0:
        order = np.argsort(-remainder)
        for j in order[:shortfall]:
            base[j] += 1
    return base



def _partition_by_log_uncertainty(
    uncertainties: np.ndarray,
    n_parts: int,
    q: float,
    min_candidates_per_part: int,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    n = len(uncertainties)
    if n == 0:
        return [], []

    n_parts = max(1, min(int(n_parts), n))
    order = np.argsort(uncertainties)
    unc_sorted = uncertainties[order]

    grid = np.linspace(0.0, 1.0, n_parts + 1)
    q_eff = max(1.0, float(q))
    if abs(q_eff - 1.0) < 1e-12:
        frac = grid
    else:
        # Stable equivalent of (exp(q * grid) - 1) / (exp(q) - 1).
        # This avoids overflow when q grows large under repeated
        # multiplication by log_scale_increase_rate.
        exp_neg_q = np.exp(-q_eff)
        denom = max(1.0 - exp_neg_q, EPS)
        frac = (np.exp(-q_eff * (1.0 - grid)) - exp_neg_q) / denom
    desired = np.diff(frac)

    min_count = max(1, int(min_candidates_per_part))
    if min_count * n_parts > n:
        min_count = max(1, n // n_parts)

    counts = np.full(n_parts, min_count, dtype=int)
    remaining = n - int(counts.sum())
    if remaining > 0:
        counts += _largest_remainder_allocation(desired, remaining)

    while counts.sum() > n:
        for i in range(n_parts - 1, -1, -1):
            if counts[i] > 1 and counts.sum() > n:
                counts[i] -= 1

    while counts.sum() < n:
        counts[np.argmin(counts)] += 1

    partitions: List[np.ndarray] = []
    bounds: List[Tuple[float, float]] = []
    start = 0
    for count in counts:
        end = min(n, start + int(count))
        part = order[start:end]
        if len(part) == 0:
            continue
        partitions.append(part)
        bounds.append((float(unc_sorted[start]), float(unc_sorted[end - 1])))
        start = end

    return partitions, bounds


# ---------------------------------------------------------------------------
# Objective direction scheduling.
# ---------------------------------------------------------------------------
def _better(value: float, best: float, direction: str) -> bool:
    if direction == "min":
        return value < best
    return value > best



def _best_in_part(pred: np.ndarray, part_indices: np.ndarray, direction: str) -> int:
    if direction == "min":
        local = np.argmin(pred[part_indices])
    else:
        local = np.argmax(pred[part_indices])
    return int(part_indices[local])



def _select_records_from_partitions(
    cand_indices: np.ndarray,
    cand_pred: np.ndarray,
    cand_unc: np.ndarray,
    partitions: List[np.ndarray],
    bounds: List[Tuple[float, float]],
    opt: str,
    iteration: int,
    both_focus_factor: float,
) -> List[_SelectionRecord]:
    records: List[_SelectionRecord] = []
    n_parts = len(partitions)

    if opt in {"min", "max"}:
        for part_id, part in enumerate(partitions):
            best_global = _best_in_part(cand_pred, part, opt)
            records.append(
                _SelectionRecord(
                    indices=np.asarray(cand_indices[best_global], dtype=int),
                    direction=opt,
                    predicted_value=float(cand_pred[best_global]),
                    uncertainty=float(cand_unc[best_global]),
                    part_id=part_id,
                    part_bounds=bounds[part_id],
                )
            )
        return records

    dual_parts = max(1, int(math.ceil(n_parts / max(1.0, both_focus_factor))))
    min_selected = 0
    max_selected = 0

    for part_id, part in enumerate(partitions):
        min_global = _best_in_part(cand_pred, part, "min")
        max_global = _best_in_part(cand_pred, part, "max")

        if part_id < dual_parts:
            if opt in EXTENDED_DUAL_OPT_MODES:
                directions = ["min", "max"]
            else:
                directions = ["min" if ((part_id + iteration) % 2 == 0) else "max"]
        else:
            if opt in {"both", "both-fix"}:
                directions = ["min" if min_selected <= max_selected else "max"]
            elif opt in {"both-fix-min", "both-ext-min"}:
                directions = ["min"]
            elif opt in {"both-fix-max", "both-ext-max"}:
                directions = ["max"]
            else:
                raise ValueError(f"Unsupported dual optimization mode: {opt}")

        for direction in directions:
            chosen_global = min_global if direction == "min" else max_global
            if direction == "min":
                min_selected += 1
            else:
                max_selected += 1

            records.append(
                _SelectionRecord(
                    indices=np.asarray(cand_indices[chosen_global], dtype=int),
                    direction=direction,
                    predicted_value=float(cand_pred[chosen_global]),
                    uncertainty=float(cand_unc[chosen_global]),
                    part_id=part_id,
                    part_bounds=bounds[part_id],
                )
            )

    return records


# ---------------------------------------------------------------------------
# Local search.
# ---------------------------------------------------------------------------
def _within_trust_region(
    candidate: np.ndarray,
    center: np.ndarray,
    ord_dims: np.ndarray,
    cat_dims: np.ndarray,
    ord_radius: np.ndarray,
    cat_radius: int,
) -> bool:
    if len(ord_dims) > 0:
        if np.any(np.abs(candidate[ord_dims] - center[ord_dims]) > ord_radius[ord_dims]):
            return False
    if len(cat_dims) > 0:
        if int(np.sum(candidate[cat_dims] != center[cat_dims])) > int(cat_radius):
            return False
    return True



def _one_move_neighbors(
    current: np.ndarray,
    seed: np.ndarray,
    arg_len: np.ndarray,
    ord_dims: np.ndarray,
    cat_dims: np.ndarray,
    ord_radius: np.ndarray,
    cat_radius: int,
    config: LocalSearchConfig,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    neighbors: List[np.ndarray] = []

    for j in ord_dims:
        max_step = max(1, int(ord_radius[j]))
        steps = sorted({1, max_step, max(1, max_step // 2)})
        for step in steps:
            for sign in (-1, 1):
                cand = current.copy()
                cand[j] = int(np.clip(cand[j] + sign * step, 0, arg_len[j] - 1))
                if np.array_equal(cand, current):
                    continue
                if _within_trust_region(cand, seed, ord_dims, cat_dims, ord_radius, cat_radius):
                    neighbors.append(cand)

    for j in cat_dims:
        values = list(range(int(arg_len[j])))
        values = [v for v in values if v != int(current[j])]
        if len(values) > config.max_cat_alternatives:
            values = list(rng.choice(values, size=config.max_cat_alternatives, replace=False))
        for value in values:
            cand = current.copy()
            cand[j] = int(value)
            if _within_trust_region(cand, seed, ord_dims, cat_dims, ord_radius, cat_radius):
                neighbors.append(cand)

    return neighbors



def _two_move_neighbors(
    current: np.ndarray,
    seed: np.ndarray,
    arg_len: np.ndarray,
    ord_dims: np.ndarray,
    cat_dims: np.ndarray,
    ord_radius: np.ndarray,
    cat_radius: int,
    config: LocalSearchConfig,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    all_dims = list(range(len(current)))
    if len(all_dims) < 2:
        return []

    neighbors: List[np.ndarray] = []
    for _ in range(config.two_move_samples):
        d1, d2 = rng.choice(all_dims, size=2, replace=False)
        cand = current.copy()
        for d in (int(d1), int(d2)):
            if d in set(ord_dims.tolist()):
                step = max(1, int(ord_radius[d]))
                move = int(rng.choice([-1, 1])) * int(rng.choice([1, max(1, step // 2), step]))
                cand[d] = int(np.clip(cand[d] + move, 0, arg_len[d] - 1))
            else:
                choices = [v for v in range(int(arg_len[d])) if v != int(cand[d])]
                if choices:
                    cand[d] = int(rng.choice(choices))
        if not np.array_equal(cand, current) and _within_trust_region(
            cand, seed, ord_dims, cat_dims, ord_radius, cat_radius
        ):
            neighbors.append(cand)
    return neighbors



def _kick_neighbors(
    current: np.ndarray,
    seed: np.ndarray,
    arg_len: np.ndarray,
    ord_dims: np.ndarray,
    cat_dims: np.ndarray,
    ord_radius: np.ndarray,
    cat_radius: int,
    config: LocalSearchConfig,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    all_dims = list(range(len(current)))
    neighbors: List[np.ndarray] = []
    if not all_dims:
        return neighbors

    for _ in range(config.kick_samples):
        cand = current.copy()
        n_changes = int(rng.integers(2, min(5, len(all_dims) + 1)))
        dims = rng.choice(all_dims, size=n_changes, replace=False)
        for d in dims:
            d = int(d)
            if d in set(ord_dims.tolist()):
                low = int(max(0, seed[d] - ord_radius[d]))
                high = int(min(arg_len[d] - 1, seed[d] + ord_radius[d]))
                cand[d] = int(rng.integers(low, high + 1))
            else:
                choices = [v for v in range(int(arg_len[d])) if v != int(cand[d])]
                if choices:
                    cand[d] = int(rng.choice(choices))
        if not np.array_equal(cand, current) and _within_trust_region(
            cand, seed, ord_dims, cat_dims, ord_radius, cat_radius
        ):
            neighbors.append(cand)
    return neighbors



def _evaluate_neighbor_batch(
    neighbors: List[np.ndarray],
    direction: str,
    part_bounds: Tuple[float, float],
    evaluated_set: set[Tuple[int, ...]],
    tabu: deque[Tuple[int, ...]],
    surrogate: BaseSurrogate,
    uncertainty_metric: str,
    uncertainty_model: Any,
    computed_hyper: np.ndarray,
    arg_type: np.ndarray,
    arg_array: np.ndarray,
    arg_len: np.ndarray,
    config: LocalSearchConfig,
) -> Optional[Tuple[np.ndarray, float, float]]:
    if not neighbors:
        return None

    unique: List[np.ndarray] = []
    seen: set[Tuple[int, ...]] = set()
    tabu_set = set(tabu)
    for cand in neighbors:
        key = _row_tuple(cand)
        if key in seen or key in evaluated_set or key in tabu_set:
            continue
        seen.add(key)
        unique.append(cand)

    if not unique:
        return None

    idx = np.asarray(unique, dtype=int)
    pred, unc, _, _ = _predict_mean_and_uncertainty(
        idx,
        surrogate=surrogate,
        uncertainty_metric=uncertainty_metric,
        uncertainty_model=uncertainty_model,
        computed_hyper=computed_hyper,
        arg_type=arg_type,
        arg_array=arg_array,
        arg_len=arg_len,
    )

    u_low, u_high = part_bounds
    slack = config.uncertainty_slack * max(u_high - u_low, 1.0)
    feasible = (unc >= u_low - slack) & (unc <= u_high + slack)
    if not np.any(feasible):
        return None

    feasible_idx = np.where(feasible)[0]
    if direction == "min":
        local = feasible_idx[np.argmin(pred[feasible_idx])]
    else:
        local = feasible_idx[np.argmax(pred[feasible_idx])]

    return idx[local], float(pred[local]), float(unc[local])



def _local_refine_candidate(
    seed_indices: np.ndarray,
    seed_predicted: float,
    direction: str,
    part_bounds: Tuple[float, float],
    evaluated_set: set[Tuple[int, ...]],
    surrogate: BaseSurrogate,
    uncertainty_metric: str,
    uncertainty_model: Any,
    computed_hyper: np.ndarray,
    arg_type: np.ndarray,
    arg_array: np.ndarray,
    arg_len: np.ndarray,
    config: LocalSearchConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    dim = len(seed_indices)
    ord_dims = np.where(arg_type != "c")[0].astype(int)
    cat_dims = np.where(arg_type == "c")[0].astype(int)

    max_ord_radius = np.maximum(1, np.ceil(config.ordered_radius_fraction * arg_len).astype(int))
    ord_radius = max_ord_radius.copy()
    cat_radius = max(1, min(config.categorical_radius, len(cat_dims))) if len(cat_dims) > 0 else 0

    best = np.asarray(seed_indices, dtype=int).copy()
    current = best.copy()
    best_pred = float(seed_predicted)
    current_pred = float(seed_predicted)
    best_unc = float(np.mean(part_bounds))
    tabu: deque[Tuple[int, ...]] = deque(maxlen=max(1, config.tabu_tenure))
    tabu.append(_row_tuple(current))

    for _ in range(config.max_iters):
        improved = False

        for generator in (_one_move_neighbors, _two_move_neighbors, _kick_neighbors):
            neighbors = generator(
                current=current,
                seed=seed_indices,
                arg_len=arg_len,
                ord_dims=ord_dims,
                cat_dims=cat_dims,
                ord_radius=ord_radius,
                cat_radius=cat_radius,
                config=config,
                rng=rng,
            )
            best_neighbor = _evaluate_neighbor_batch(
                neighbors,
                direction=direction,
                part_bounds=part_bounds,
                evaluated_set=evaluated_set,
                tabu=tabu,
                surrogate=surrogate,
                uncertainty_metric=uncertainty_metric,
                uncertainty_model=uncertainty_model,
                computed_hyper=computed_hyper,
                arg_type=arg_type,
                arg_array=arg_array,
                arg_len=arg_len,
                config=config,
            )
            if best_neighbor is None:
                continue

            cand_idx, cand_pred, cand_unc = best_neighbor
            if _better(cand_pred, current_pred, direction):
                current = cand_idx
                current_pred = cand_pred
                tabu.append(_row_tuple(current))
                if _better(cand_pred, best_pred, direction):
                    best = cand_idx
                    best_pred = cand_pred
                    best_unc = cand_unc
                ord_radius = np.maximum(1, np.minimum(arg_len - 1, np.ceil(ord_radius * config.expand_rate).astype(int)))
                if len(cat_dims) > 0:
                    cat_radius = min(len(cat_dims), max(1, int(math.ceil(cat_radius * config.expand_rate))))
                improved = True
                break

        if not improved:
            ord_radius = np.maximum(1, np.floor(ord_radius * config.shrink_rate).astype(int))
            if len(cat_dims) > 0:
                cat_radius = max(1, int(math.floor(cat_radius * config.shrink_rate)))
            if np.all(ord_radius <= 1) and (len(cat_dims) == 0 or cat_radius <= 1):
                break
            current = best.copy()
            current_pred = best_pred
            tabu.append(_row_tuple(current))

    return best, float(best_pred), float(best_unc)


# ---------------------------------------------------------------------------
# Main optimizer.
# ---------------------------------------------------------------------------
def loguso(
    exp_func,
    arg_dict,
    opt: str = "min",
    model: str = "xgboost",
    initial_sample_size: int = 50,
    iterative_sample_size: int = 8,
    parallel_tasks: Optional[int] = None,
    max_evaluations: int = 1000,
    k: int = 40,
    candidate_pool_size: Optional[int] = None,
    candidate_pool_min: int = 1000,
    candidate_pool_max: int = 10000,
    candidate_mipt_alpha: float = 0.5,
    candidate_mipt_k: int = 40,
    uncertainty_metric: str = "mipt",
    alpha: float = 1.0,
    natural_ensemble_size: int = 8,
    log_scale_increase_rate: float = 1.2,
    adaptive_log_scale_rollback: bool = True,
    log_scale_improvement_tol: float = 1.0e-4,
    log_scale_stagnation_iters: int = 4,
    log_scale_rollback_factor: float = 1.5,
    log_scale_reset_after_rollbacks: int = 3,
    both_parts_decrease_rate: float = 1.05,
    min_candidates_per_part: int = 32,
    local_search: bool = True,
    local_search_max_iters: int = 20,
    local_search_ordered_radius_fraction: float = 0.075,
    local_search_categorical_radius: int = 1,
    surrogate_n_jobs: int = 1,
    verbose_level: int = 0,
    seed: Optional[int] = None,
    filename: Optional[str] = None,
    return_history: bool = False,
):
    """
    Surrogate optimization over mixed real / integer / categorical domains.

    Parameters intentionally mirror dsopt where practical. In particular,
    `iterative_sample_size` is the nominal batch size, while `parallel_tasks`
    controls the number of worker processes used for expensive evaluations.

    Notes on dual-direction modes
    -----------------------------
    In addition to `min` and `max`, the optimizer supports `both`, `both-fix`,
    `both-fix-min`, `both-fix-max`, `both-ext-min`, and `both-ext-max`.
    `both` is kept as a backward-compatible alias for `both-fix`.

    In the fixed-size variants, one representative is selected from each
    uncertainty part, so the realized batch size remains close to
    `iterative_sample_size`. In the extended variants, the low-uncertainty
    prefix may contribute both a min-oriented and a max-oriented representative,
    so the realized batch size may exceed `iterative_sample_size` while still
    respecting `max_evaluations`.
    """
    opt = opt.lower()
    model = model.lower()
    uncertainty_metric = uncertainty_metric.lower()

    if opt not in {"min", "max"} | DUAL_OPT_MODES:
        raise ValueError(
            "opt must be one of {'min', 'max', 'both', 'both-fix', "
            "'both-fix-min', 'both-fix-max', 'both-ext-min', 'both-ext-max'}"
        )
    if uncertainty_metric not in {"mipt", "aposteriori", "voronoi", "natural"}:
        raise ValueError("Unsupported uncertainty metric")
    if log_scale_increase_rate < 1.0:
        raise ValueError("log_scale_increase_rate must be at least 1.0")
    if log_scale_improvement_tol < 0.0:
        raise ValueError("log_scale_improvement_tol must be non-negative")
    if log_scale_stagnation_iters < 1:
        raise ValueError("log_scale_stagnation_iters must be at least 1")
    if log_scale_rollback_factor <= 1.0:
        raise ValueError("log_scale_rollback_factor must be greater than 1.0")
    if log_scale_reset_after_rollbacks < 1:
        raise ValueError("log_scale_reset_after_rollbacks must be at least 1")

    batch_size = int(max(1, iterative_sample_size))
    max_workers = int(max(1, parallel_tasks if parallel_tasks is not None else batch_size))

    rng = np.random.default_rng(seed)
    dim, arg_type, arg_array, arg_len = analyze_arguments(arg_dict)
    cat_cols = [int(i) for i in np.where(arg_type == "c")[0].tolist()]

    local_cfg = LocalSearchConfig(
        max_iters=local_search_max_iters,
        ordered_radius_fraction=local_search_ordered_radius_fraction,
        categorical_radius=local_search_categorical_radius,
    )

    history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Initial design.
    # ------------------------------------------------------------------
    n0 = int(max(1, min(initial_sample_size, max_evaluations)))
    init_hyper = mipt(n0, dim, rng, alpha=candidate_mipt_alpha, k=max(2, candidate_mipt_k))
    init_indices = _hypercube_to_indices(init_hyper, arg_len)
    keep = _unique_row_indices(init_indices)
    init_indices = init_indices[keep]

    # top up if MIPT collapsed onto duplicate discrete designs
    while len(init_indices) < n0:
        extra = rng.random((n0 - len(init_indices), dim))
        extra_idx = _hypercube_to_indices(extra, arg_len)
        init_indices = np.vstack([init_indices, extra_idx])
        init_indices = init_indices[_unique_row_indices(init_indices)]

    computed_indices = init_indices
    computed_hyper = _indices_to_hyper_centers(computed_indices, arg_len)
    computed_sample = _indices_to_sample(computed_indices, arg_type=arg_type, arg_array=arg_array)
    computed_points = _indices_to_arguments(computed_indices, arg_dict, arg_len)

    executor: Optional[ProcessPoolExecutor] = None
    if max_workers > 1:
        executor = ProcessPoolExecutor(max_workers=max_workers)
    try:
        computed_values = _evaluate_parallel(executor, exp_func, computed_points)
        total_evaluated = len(computed_values)

        if _is_dual_opt(opt):
            best_min_idx = int(np.argmin(computed_values))
            best_max_idx = int(np.argmax(computed_values))
            best_min_value = float(computed_values[best_min_idx])
            best_max_value = float(computed_values[best_max_idx])
            best_min_point = computed_points[best_min_idx]
            best_max_point = computed_points[best_max_idx]
        elif opt == "min":
            best_idx = int(np.argmin(computed_values))
            best_value = float(computed_values[best_idx])
            best_point = computed_points[best_idx]
        else:
            best_idx = int(np.argmax(computed_values))
            best_value = float(computed_values[best_idx])
            best_point = computed_points[best_idx]

        if verbose_level >= 2:
            print(f"initial design: evaluated {total_evaluated} points")
            if _is_dual_opt(opt):
                print(f"  best min = {best_min_value}")
                print(f"  best max = {best_max_value}")
            else:
                print(f"  best {opt} = {best_value}")

        surrogate = _build_surrogate(
            model=model,
            uncertainty_metric=uncertainty_metric,
            cat_cols=cat_cols,
            rng=rng,
            surrogate_n_jobs=surrogate_n_jobs,
            natural_ensemble_size=natural_ensemble_size,
        )
        surrogate.fit(computed_sample, computed_values, rng)

        uncertainty_model = _make_uncertainty_model(
            uncertainty_metric=uncertainty_metric,
            dim=dim,
            computed_sample=computed_sample,
            computed_values=computed_values,
            alpha=alpha,
            opt=opt,
            seed=seed,
        )

        evaluated_set = _point_key_set(computed_indices)
        log_q = 1.0
        log_q_initial = 1.0
        stagnation_count = 0
        rollback_events_since_improvement = 0
        both_focus_factor = 1.0
        iteration = 0

        # history for the initial sample
        for point, value in zip(computed_points, computed_values):
            record = {
                "iteration": 0,
                "point": point,
                "computed": float(value),
                "predicted": None,
                "uncertainty": None,
                "direction": "init",
                "log_q_before": float(log_q),
                "log_q_after": float(log_q),
                "log_q_event": "init",
            }
            if _is_dual_opt(opt):
                record["best_min"] = best_min_value
                record["best_max"] = best_max_value
            else:
                record["best_value"] = best_value
            history.append(record)

        # --------------------------------------------------------------
        # Main loop.
        # --------------------------------------------------------------
        while total_evaluated < max_evaluations:
            iteration += 1
            if _is_dual_opt(opt):
                prev_best_min_value = best_min_value
                prev_best_max_value = best_max_value
            else:
                prev_best_value = best_value
            remaining_budget = int(max_evaluations - total_evaluated)
            nominal_new_points = int(min(batch_size, remaining_budget))
            if nominal_new_points <= 0:
                break

            if candidate_pool_size is None:
                how_many = int(k * max(len(computed_indices), nominal_new_points))
                how_many = max(candidate_pool_min, min(candidate_pool_max, how_many))
            else:
                how_many = int(max(candidate_pool_min, min(candidate_pool_max, candidate_pool_size)))

            cand_hyper = rng.random((how_many, dim))
            cand_indices = _hypercube_to_indices(cand_hyper, arg_len)
            cand_indices = cand_indices[_unique_row_indices(cand_indices)]

            # remove already evaluated points
            if len(cand_indices) > 0:
                mask = np.array([_row_tuple(row) not in evaluated_set for row in cand_indices], dtype=bool)
                cand_indices = cand_indices[mask]

            # conservative top-up when duplicates are excessive
            refill_rounds = 0
            target_pool = max(nominal_new_points * min_candidates_per_part, how_many // 2)
            while len(cand_indices) < nominal_new_points and refill_rounds < 3:
                refill_rounds += 1
                extra = rng.random((nominal_new_points * 8, dim))
                extra_indices = _hypercube_to_indices(extra, arg_len)
                extra_indices = extra_indices[_unique_row_indices(extra_indices)]
                if len(extra_indices) > 0:
                    mask = np.array([_row_tuple(row) not in evaluated_set for row in extra_indices], dtype=bool)
                    extra_indices = extra_indices[mask]
                    cand_indices = np.vstack([cand_indices, extra_indices]) if len(cand_indices) > 0 else extra_indices
                    cand_indices = cand_indices[_unique_row_indices(cand_indices)]
                if len(cand_indices) >= target_pool:
                    break

            if len(cand_indices) == 0:
                break

            cand_pred, cand_unc, _, _ = _predict_mean_and_uncertainty(
                cand_indices,
                surrogate=surrogate,
                uncertainty_metric=uncertainty_metric,
                uncertainty_model=uncertainty_model,
                computed_hyper=computed_hyper,
                arg_type=arg_type,
                arg_array=arg_array,
                arg_len=arg_len,
            )

            partitions, bounds = _partition_by_log_uncertainty(
                cand_unc,
                n_parts=nominal_new_points,
                q=log_q,
                min_candidates_per_part=min_candidates_per_part,
            )
            if not partitions:
                break

            selected = _select_records_from_partitions(
                cand_indices=cand_indices,
                cand_pred=cand_pred,
                cand_unc=cand_unc,
                partitions=partitions,
                bounds=bounds,
                opt=opt,
                iteration=iteration,
                both_focus_factor=both_focus_factor,
            )

            if local_search:
                refined: List[_SelectionRecord] = []
                for record in selected:
                    best_idx, best_pred, best_unc = _local_refine_candidate(
                        seed_indices=record.indices,
                        seed_predicted=record.predicted_value,
                        direction=record.direction,
                        part_bounds=record.part_bounds,
                        evaluated_set=evaluated_set,
                        surrogate=surrogate,
                        uncertainty_metric=uncertainty_metric,
                        uncertainty_model=uncertainty_model,
                        computed_hyper=computed_hyper,
                        arg_type=arg_type,
                        arg_array=arg_array,
                        arg_len=arg_len,
                        config=local_cfg,
                        rng=rng,
                    )
                    refined.append(
                        _SelectionRecord(
                            indices=best_idx,
                            direction=record.direction,
                            predicted_value=best_pred,
                            uncertainty=best_unc,
                            part_id=record.part_id,
                            part_bounds=record.part_bounds,
                        )
                    )
                selected = refined

            # deduplicate after local refinement
            final_selected: List[_SelectionRecord] = []
            used_now: set[Tuple[int, ...]] = set()
            for record in selected:
                key = _row_tuple(record.indices)
                if key in evaluated_set or key in used_now:
                    continue
                used_now.add(key)
                final_selected.append(record)

            if not final_selected:
                break

            selection_limit = remaining_budget if opt in EXTENDED_DUAL_OPT_MODES else nominal_new_points
            final_selected = final_selected[:selection_limit]
            select_indices = np.asarray([rec.indices for rec in final_selected], dtype=int)
            select_pred = np.asarray([rec.predicted_value for rec in final_selected], dtype=float)
            select_unc = np.asarray([rec.uncertainty for rec in final_selected], dtype=float)
            select_dir = [rec.direction for rec in final_selected]

            select_points = _indices_to_arguments(select_indices, arg_dict, arg_len)
            select_values = _evaluate_parallel(executor, exp_func, select_points)

            # bookkeeping
            computed_indices = np.vstack([computed_indices, select_indices])
            computed_hyper = _indices_to_hyper_centers(computed_indices, arg_len)
            computed_sample = _indices_to_sample(computed_indices, arg_type=arg_type, arg_array=arg_array)
            computed_points.extend(select_points)
            computed_values = np.concatenate([computed_values, select_values])
            total_evaluated += len(select_values)
            evaluated_set.update(_point_key_set(select_indices))

            if _is_dual_opt(opt):
                new_min_idx = int(np.argmin(computed_values))
                new_max_idx = int(np.argmax(computed_values))
                best_min_value = float(computed_values[new_min_idx])
                best_max_value = float(computed_values[new_max_idx])
                best_min_point = computed_points[new_min_idx]
                best_max_point = computed_points[new_max_idx]
            elif opt == "min":
                best_idx = int(np.argmin(computed_values))
                best_value = float(computed_values[best_idx])
                best_point = computed_points[best_idx]
            else:
                best_idx = int(np.argmax(computed_values))
                best_value = float(computed_values[best_idx])
                best_point = computed_points[best_idx]

            if verbose_level >= 2:
                print(f"iteration {iteration}: evaluated {len(select_values)} points, total = {total_evaluated}")
                if _is_dual_opt(opt):
                    print(f"  best min = {best_min_value}")
                    print(f"  best max = {best_max_value}")
                else:
                    print(f"  best {opt} = {best_value}")

            surrogate = _build_surrogate(
                model=model,
                uncertainty_metric=uncertainty_metric,
                cat_cols=cat_cols,
                rng=rng,
                surrogate_n_jobs=surrogate_n_jobs,
                natural_ensemble_size=natural_ensemble_size,
            )
            surrogate.fit(computed_sample, computed_values, rng)

            if uncertainty_metric == "aposteriori":
                if isinstance(uncertainty_model, SpreadAwareAPosterioriUncertainty):
                    uncertainty_model.update(computed_sample, select_pred, select_values, all_values=computed_values)
                else:
                    uncertainty_model.update(computed_sample, select_pred, select_values)
            elif uncertainty_metric == "voronoi":
                pass
            elif uncertainty_metric == "mipt":
                pass
            elif uncertainty_metric == "natural":
                pass

            for point, value, pred, unc, direction in zip(select_points, select_values, select_pred, select_unc, select_dir):
                record = {
                    "iteration": iteration,
                    "point": point,
                    "computed": float(value),
                    "predicted": float(pred),
                    "uncertainty": float(unc),
                    "direction": direction,
                }
                if _is_dual_opt(opt):
                    record["best_min"] = best_min_value
                    record["best_max"] = best_max_value
                else:
                    record["best_value"] = best_value
                history.append(record)

            improved = False
            log_q_before_update = float(log_q)
            improvement_tol_scale = max(1.0, abs(float(prev_best_min_value)) if _is_dual_opt(opt) else abs(float(prev_best_value)))
            if _is_dual_opt(opt):
                min_improvement = float(prev_best_min_value) - float(best_min_value)
                max_improvement = float(best_max_value) - float(prev_best_max_value)
                min_tol_scale = max(1.0, abs(float(prev_best_min_value)))
                max_tol_scale = max(1.0, abs(float(prev_best_max_value)))
                improved = (
                    min_improvement > min_tol_scale * float(log_scale_improvement_tol)
                    or max_improvement > max_tol_scale * float(log_scale_improvement_tol)
                )
            elif opt == "min":
                improvement = float(prev_best_value) - float(best_value)
                improved = improvement > improvement_tol_scale * float(log_scale_improvement_tol)
            else:
                improvement = float(best_value) - float(prev_best_value)
                improved = improvement > improvement_tol_scale * float(log_scale_improvement_tol)

            log_q_event = "grow"
            if improved:
                stagnation_count = 0
                rollback_events_since_improvement = 0
                log_q *= float(log_scale_increase_rate)
            else:
                stagnation_count += 1
                if adaptive_log_scale_rollback and stagnation_count >= int(log_scale_stagnation_iters):
                    if rollback_events_since_improvement + 1 >= int(log_scale_reset_after_rollbacks):
                        new_log_q = log_q_initial
                        log_q_event = "reset"
                        if verbose_level >= 2:
                            print(
                                f"  log_q reset to {new_log_q:.6g} after prolonged stagnation "
                                f"({stagnation_count} iterations without significant improvement)"
                            )
                    else:
                        new_log_q = max(log_q_initial, float(log_q) / float(log_scale_rollback_factor))
                        log_q_event = "rollback"
                        if verbose_level >= 2:
                            print(
                                f"  log_q rollback: {float(log_q):.6g} -> {new_log_q:.6g} "
                                f"after {stagnation_count} stagnant iterations"
                            )
                    log_q = float(new_log_q)
                    stagnation_count = 0
                    rollback_events_since_improvement += 1
                else:
                    log_q_event = "grow_no_improve"
                    log_q *= float(log_scale_increase_rate)

            log_q_after_update = float(log_q)
            for record in history:
                if record["iteration"] == iteration:
                    record["log_q_before"] = log_q_before_update
                    record["log_q_after"] = log_q_after_update
                    record["log_q_event"] = log_q_event
            both_focus_factor *= float(both_parts_decrease_rate)
    finally:
        if executor is not None:
            executor.shutdown()

    if filename is not None and history:
        rows: List[Dict[str, Any]] = []
        for rec in history:
            row = {
                "iteration": rec["iteration"],
                "computed": rec["computed"],
                "predicted": rec["predicted"],
                "uncertainty": rec["uncertainty"],
                "direction": rec["direction"],
                "log_q_before": rec.get("log_q_before"),
                "log_q_after": rec.get("log_q_after"),
                "log_q_event": rec.get("log_q_event"),
            }
            point = rec["point"]
            for key, value in point.items():
                row[key] = value
            if "best_value" in rec:
                row["best_value"] = rec["best_value"]
            if "best_min" in rec:
                row["best_min"] = rec["best_min"]
            if "best_max" in rec:
                row["best_max"] = rec["best_max"]
            rows.append(row)
        pd.DataFrame(rows).to_csv(filename, index=False)

    if _is_dual_opt(opt):
        result = {
            "min": {"value": best_min_value, "point": best_min_point},
            "max": {"value": best_max_value, "point": best_max_point},
        }
        if return_history:
            result["history"] = history
        return result

    if return_history:
        return {"value": best_value, "point": best_point, "history": history}
    return best_value, best_point


if __name__ == "__main__":
    pass
