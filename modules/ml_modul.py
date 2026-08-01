"""Модуль ML с лекции: load / preprocess / train / predict / evaluate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "release_year",
    "price_usd",
    "metacritic",
    "current_players",
    "recommendations",
]
CATEGORICAL_FEATURES = ["genre", "is_free"]


def load_data(file_path: str | Path) -> pl.DataFrame:
    return pl.read_csv(file_path)


def preprocess_data(df: pl.DataFrame, target_column: str) -> tuple[Any, Any]:
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    work = df.clone()
    exprs: list[pl.Expr] = []
    for col in num_cols + [target_column]:
        if col in work.columns and work.schema[col].is_numeric():
            exprs.append(pl.col(col).fill_null(pl.col(col).median()))
    for col in cat_cols:
        modes = work.select(pl.col(col).drop_nulls().mode()).to_series()
        fill = str(modes[0]) if len(modes) else "unknown"
        exprs.append(pl.col(col).cast(pl.Utf8).fill_null(fill))
    if exprs:
        work = work.with_columns(exprs)
    work = work.unique(maintain_order=True)

    pieces: list[pl.DataFrame] = []
    if num_cols:
        pieces.append(work.select(num_cols))
    for col in cat_cols:
        levels = work[col].unique().sort().to_list()
        for level in levels[1:]:
            pieces.append(
                work.select(
                    (pl.col(col) == level).cast(pl.Float64).alias(f"{col}__{level}")
                )
            )

    X = StandardScaler().fit_transform(pl.concat(pieces, how="horizontal").to_numpy())
    y = work[target_column].to_numpy()
    return X, y


def train_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model


def predict(model, X):
    return model.predict(X)


def evaluate_model(y_true, y_pred):
    return mean_squared_error(y_true, y_pred), r2_score(y_true, y_pred)
