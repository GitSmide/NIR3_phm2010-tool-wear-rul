from typing import Callable, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.config import LOTO_FOLDS


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Считает базовые метрики регрессии износа (RMSE, MAE, R2)."""
    return {
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_loto(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_factory: Callable,
    target_col: str = "VB_max",
    scale: bool = True,
    selector_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Запускает кросс-инструментальную валидацию Leave-One-Tool-Out (3 фолда).

    Параметры:
        df: DataFrame со столбцами ['tool', 'cut', target_col, *feature_cols].
        feature_cols: список признаков для обучения.
        model_factory: функция без аргументов, возвращающая свежий экземпляр модели (fit/predict).
        scale: применять ли StandardScaler внутри каждого фолда.
        selector_fn: опциональная функция (X_train, y_train) -> массив индексов отобранных признаков.

    Возвращает:
        metrics_df: таблица метрик по каждому фолду + строка 'mean'.
        preds_df: таблица предсказаний ['fold', 'tool', 'cut', 'y_true', 'y_pred'].
    """
    fold_metrics = []
    all_preds = []

    for split in LOTO_FOLDS:
        train_df = df[df["tool"].isin(split["train"])]
        test_df = df[df["tool"] == split["test"]]

        X_train = train_df[feature_cols].values.astype(np.float32)
        y_train = train_df[target_col].values.astype(np.float32)
        X_test = test_df[feature_cols].values.astype(np.float32)
        y_test = test_df[target_col].values.astype(np.float32)

        if scale:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        if selector_fn is not None:
            selected_idx = selector_fn(X_train, y_train)
            X_train = X_train[:, selected_idx]
            X_test = X_test[:, selected_idx]

        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test), dtype=np.float32).ravel()

        metrics = compute_regression_metrics(y_test, y_pred)
        metrics["fold"] = split["fold"]
        metrics["test_tool"] = split["test"]
        fold_metrics.append(metrics)

        all_preds.append(
            pd.DataFrame(
                {
                    "fold": split["fold"],
                    "tool": test_df["tool"].values,
                    "cut": test_df["cut"].values,
                    "y_true": y_test,
                    "y_pred": y_pred,
                }
            )
        )

    metrics_df = pd.DataFrame(fold_metrics)[["fold", "test_tool", "RMSE", "MAE", "R2"]]
    mean_row = pd.DataFrame(
        [
            {
                "fold": "mean",
                "test_tool": "all",
                "RMSE": metrics_df["RMSE"].mean(),
                "MAE": metrics_df["MAE"].mean(),
                "R2": metrics_df["R2"].mean(),
            }
        ]
    )
    metrics_df = pd.concat([metrics_df, mean_row], ignore_index=True)
    preds_df = pd.concat(all_preds, ignore_index=True)

    return metrics_df, preds_df