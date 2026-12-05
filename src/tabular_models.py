"""Fixed-parameter tabular baseline experiments under LOTO."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from src.config import SEED, DATA_PROCESSED_DIR, METRICS_DIR, PREDICTIONS_DIR, FIGURES_DIR
from src.validation import evaluate_loto


def select_top30(X, y):
    scores, _ = f_regression(X, y)
    scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(float).max)
    return np.argsort(-scores, kind='stable')[:min(30, X.shape[1])]


def catboost_factory():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=500, depth=5, learning_rate=0.05,
                             loss_function='RMSE', random_seed=SEED,
                             thread_count=8, verbose=False, allow_writing_files=False)


def tabpfn_factory():
    from tabpfn import TabPFNRegressor
    import torch
    return TabPFNRegressor(device='cuda' if torch.cuda.is_available() else 'cpu', random_state=SEED)


MODELS = {
    'Ridge': (lambda: Ridge(alpha=1.0), True, None),
    'SVR': (lambda: SVR(kernel='rbf', C=100, epsilon=1.0, gamma='scale'), True, select_top30),
    'Random Forest': (lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                       random_state=SEED, n_jobs=8), False, None),
    'CatBoost': (catboost_factory, False, None),
    'TabPFN': (tabpfn_factory, True, select_top30),
}
DATASETS = {'base': ('features_base.parquet', 21), 'extended': ('features_extended.parquet', 94)}


def load_dataset(name):
    filename, count = DATASETS[name]
    df = pd.read_parquet(DATA_PROCESSED_DIR / filename).sort_values(['tool', 'cut']).reset_index(drop=True)
    cols = [c for c in df.columns if c not in {'tool', 'cut', 'VB_max'}]
    assert len(cols) == count and len(df) == 945
    assert not df.duplicated(['tool', 'cut']).any()
    assert df.groupby('tool').size().to_dict() == {'c1':315, 'c4':315, 'c6':315}
    assert np.isfinite(df[cols + ['VB_max']].to_numpy(dtype=float)).all()
    return df, cols


def run_benchmark(model_names=None):
    names = list(MODELS) if model_names is None else list(model_names)
    for directory in (METRICS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        df, cols = load_dataset(dataset)
        for name in names:
            factory, scale, selector = MODELS[name]
            print(f'Running {dataset} / {name}', flush=True)
            metrics, preds = evaluate_loto(df, cols, factory, scale=scale, selector_fn=selector)
            assert len(preds) == 945 and np.isfinite(preds['y_pred']).all()
            for table in (metrics, preds):
                table.insert(0, 'model', name)
                table.insert(0, 'dataset', dataset)
            stem = dataset + '_' + name.lower().replace(' ', '_')
            metrics.to_csv(METRICS_DIR / f'tabular_{stem}.csv', index=False)
            preds.to_csv(PREDICTIONS_DIR / f'tabular_{stem}.csv', index=False)
            print(metrics.to_string(index=False), flush=True)
    return collect_results()


def collect_results():
    metrics, predictions = [], []
    for dataset in DATASETS:
        for name in MODELS:
            stem = dataset + '_' + name.lower().replace(' ', '_')
            m = METRICS_DIR / f'tabular_{stem}.csv'
            p = PREDICTIONS_DIR / f'tabular_{stem}.csv'
            if m.exists() and p.exists():
                metrics.append(pd.read_csv(m))
                predictions.append(pd.read_csv(p))
    if not metrics:
        raise RuntimeError('No completed experiments')
    metrics = pd.concat(metrics, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    folds = metrics[metrics['fold'].astype(str) != 'mean']
    summary = folds.groupby(['dataset', 'model'])[['MAE','RMSE','R2']].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index().sort_values(['dataset','MAE_mean'])
    metrics.to_csv(METRICS_DIR / 'tabular_metrics.csv', index=False)
    summary.to_csv(METRICS_DIR / 'tabular_summary.csv', index=False)
    predictions.to_csv(PREDICTIONS_DIR / 'tabular_predictions.csv', index=False)
    return summary, predictions


def plot_results(summary, predictions):
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for metric, label in [('MAE','MAE, мкм'), ('RMSE','RMSE, мкм'), ('R2','R²')]:
        table = summary.pivot(index='model', columns='dataset', values=metric+'_mean')
        ax = table.plot.bar(figsize=(10,5), rot=15)
        ax.set_ylabel(label); ax.set_xlabel('Модель'); ax.grid(axis='y', alpha=.3)
        ax.legend(title='Признаки'); ax.figure.tight_layout()
        ax.figure.savefig(FIGURES_DIR / f'tabular_{metric.lower()}.png', dpi=300)
        plt.show(); plt.close(ax.figure)
    for dataset in DATASETS:
        for tool in ('c1','c4','c6'):
            part = predictions[(predictions.dataset == dataset) & (predictions.tool == tool)]
            if part.empty: continue
            fig, ax = plt.subplots(figsize=(11,5))
            true = part.drop_duplicates('cut').sort_values('cut')
            ax.plot(true.cut, true.y_true, color='black', linewidth=2, label='Измеренный износ')
            for name, group in part.groupby('model'):
                group = group.sort_values('cut')
                ax.plot(group.cut, group.y_pred, label=name, alpha=.85)
            ax.set(xlabel='Номер прохода', ylabel='VBmax, мкм', title=f'{tool} — {dataset}')
            ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
            fig.savefig(FIGURES_DIR / f'predictions_{dataset}_{tool}.png', dpi=300)
            plt.show(); plt.close(fig)
