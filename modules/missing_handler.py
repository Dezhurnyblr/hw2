"""Подсчёт, отчёт и заполнение пропусков (mean / median / mode)"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl

FillStrategy = Literal["mean", "median", "mode"]


class MissingHandler:
    """Анализ и заполнение пропущенных значений в polars.DataFrame."""

    def __init__(self, df: pl.DataFrame | None = None) -> None:
        self.df = df.clone() if df is not None else None

    def set_data(self, df: pl.DataFrame) -> MissingHandler:
        """Установить DataFrame."""
        self.df = df.clone()
        return self

    def _ensure_data(self) -> pl.DataFrame:
        if self.df is None:
            raise ValueError("DataFrame не задан. Используйте set_data().")
        return self.df

    def _is_numeric(self, column: str) -> bool:
        df = self._ensure_data()
        return df.schema[column].is_numeric()

    def count_missing(self) -> pl.DataFrame:
        """Подсчитать пустые / пропущенные значения в каждом столбце."""
        df = self._ensure_data()
        nulls = df.null_count()
        return (
            nulls.transpose(include_header=True, header_name="column", column_names=["missing_count"])
            .sort("missing_count", descending=True)
        )

    def missing_percentage(self) -> pl.DataFrame:
        """Доля пропусков по столбцам (в процентах)."""
        df = self._ensure_data()
        n = df.height
        counts = self.count_missing()
        if n == 0:
            return counts.with_columns(pl.lit(0.0).alias("missing_pct"))
        return counts.with_columns(
            (pl.col("missing_count") / n * 100).round(2).alias("missing_pct")
        )

    def missing_report(self, print_report: bool = True) -> pl.DataFrame:
        """
        Отчёт о пропущенных значениях.

        Столбцы отчёта: column, missing_count, missing_pct, dtype, non_null
        """
        df = self._ensure_data()
        n = df.height
        rows = []
        null_row = df.null_count().row(0)
        for i, col in enumerate(df.columns):
            missing = int(null_row[i])
            rows.append(
                {
                    "column": col,
                    "missing_count": missing,
                    "missing_pct": round(missing / n * 100, 2) if n else 0.0,
                    "dtype": str(df.schema[col]),
                    "non_null": n - missing,
                }
            )

        report = pl.DataFrame(rows).sort("missing_count", descending=True)

        if print_report:
            total_cells = df.height * df.width
            total_missing = int(sum(null_row))
            print("=" * 60)
            print("ОТЧЁТ О ПРОПУЩЕННЫХ ЗНАЧЕНИЯХ")
            print("=" * 60)
            print(f"Строк: {df.height} | Столбцов: {df.width}")
            pct = (total_missing / total_cells * 100) if total_cells else 0.0
            print(f"Всего пропусков: {total_missing} из {total_cells} ({pct:.2f}%)")
            print("-" * 60)
            cols_with_na = report.filter(pl.col("missing_count") > 0)
            if cols_with_na.is_empty():
                print("Пропущенных значений нет.")
            else:
                print(cols_with_na)
            print("=" * 60)

        return report

    def fill_missing(
        self,
        strategy: FillStrategy = "mean",
        columns: list[str] | None = None,
        inplace: bool = True,
    ) -> pl.DataFrame:
        """
        Заполнить пропущенные значения.

        strategy:
            - mean   — среднее (только числовые столбцы)
            - median — медиана (только числовые столбцы)
            - mode   — наиболее частое значение (любые столбцы)
        """
        df = self._ensure_data().clone()
        target_cols = columns if columns is not None else list(df.columns)
        fill_log: list[str] = []
        exprs: list[pl.Expr] = []

        for col in target_cols:
            if col not in df.columns:
                raise KeyError(f"Столбец '{col}' не найден")
            missing = int(df.select(pl.col(col).null_count()).item())
            if missing == 0:
                continue

            if strategy == "mean":
                if not self._is_numeric(col):
                    fill_log.append(f"{col}: пропущен (нечисловой для mean)")
                    continue
                value: Any = df.select(pl.col(col).mean()).item()
                exprs.append(pl.col(col).fill_null(value))
                fill_log.append(
                    f"{col}: mean={value:.4f}" if value is not None else f"{col}: mean=null"
                )

            elif strategy == "median":
                if not self._is_numeric(col):
                    fill_log.append(f"{col}: пропущен (нечисловой для median)")
                    continue
                value = df.select(pl.col(col).median()).item()
                exprs.append(pl.col(col).fill_null(value))
                fill_log.append(
                    f"{col}: median={value:.4f}" if value is not None else f"{col}: median=null"
                )

            elif strategy == "mode":
                modes = df.select(pl.col(col).drop_nulls().mode()).to_series()
                if modes.is_empty():
                    fill_log.append(f"{col}: mode недоступен (все значения пустые)")
                    continue
                value = modes[0]
                exprs.append(pl.col(col).fill_null(value))
                fill_log.append(f"{col}: mode={value}")

            else:
                raise ValueError("strategy должен быть 'mean', 'median' или 'mode'")

        if exprs:
            df = df.with_columns(exprs)

        print(f"[MissingHandler] Заполнение strategy='{strategy}':")
        for line in fill_log:
            print(f"  • {line}")

        if inplace:
            self.df = df
        return df

    def fill_mixed(
        self,
        numeric_strategy: FillStrategy = "median",
        categorical_strategy: FillStrategy = "mode",
        inplace: bool = True,
    ) -> pl.DataFrame:
        """
        Комбинированное заполнение:
        числовые — mean/median, категориальные — mode.
        """
        df = self._ensure_data()
        numeric_cols = [c for c in df.columns if df.schema[c].is_numeric()]
        other_cols = [c for c in df.columns if c not in numeric_cols]

        temp = MissingHandler(df)
        result = df.clone()

        if numeric_cols:
            result = temp.fill_missing(
                strategy=numeric_strategy, columns=numeric_cols, inplace=True
            )
        if other_cols:
            temp.set_data(result)
            result = temp.fill_missing(
                strategy=categorical_strategy, columns=other_cols, inplace=True
            )

        if inplace:
            self.df = result
        return result

    def get_data(self) -> pl.DataFrame:
        """Вернуть текущий DataFrame."""
        return self._ensure_data().clone()
