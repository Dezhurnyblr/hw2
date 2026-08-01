"""Предобработка и проверки качества данных"""

from __future__ import annotations

from typing import Any

import polars as pl


class DataProcessor:
    """Предобработка polars.DataFrame: проверки, очистка, преобразования."""

    def __init__(self, df: pl.DataFrame | None = None) -> None:
        self.df = df.clone() if df is not None else None
        self._log: list[str] = []

    def set_data(self, df: pl.DataFrame) -> DataProcessor:
        """Установить / заменить текущий DataFrame."""
        self.df = df.clone()
        self._log.append(f"Данные установлены: shape=({self.df.height}, {self.df.width})")
        return self

    def _ensure_data(self) -> pl.DataFrame:
        if self.df is None:
            raise ValueError(
                "DataFrame не задан. Используйте set_data() или передайте df в конструктор."
            )
        return self.df


    def check_empty(self) -> bool:
        """Проверить, пуст ли DataFrame."""
        df = self._ensure_data()
        is_empty = df.is_empty()
        self._log.append(f"Проверка пустоты: empty={is_empty}")
        return is_empty

    def check_duplicates(self, subset: list[str] | None = None) -> int:
        """Подсчитать количество дубликатов."""
        df = self._ensure_data()
        if subset:
            unique_h = df.unique(subset=subset, maintain_order=True).height
        else:
            unique_h = df.unique(maintain_order=True).height
        count = df.height - unique_h
        self._log.append(f"Дубликаты: {count}")
        return count

    def check_dtypes(self) -> dict[str, str]:
        """Вернуть типы столбцов."""
        df = self._ensure_data()
        dtypes = {name: str(dtype) for name, dtype in zip(df.columns, df.dtypes)}
        self._log.append(f"Типы данных проверены для {len(dtypes)} столбцов")
        return dtypes

    def check_columns(self, required: list[str]) -> dict[str, bool]:
        """Проверить наличие обязательных столбцов."""
        df = self._ensure_data()
        result = {col: col in df.columns for col in required}
        missing = [c for c, ok in result.items() if not ok]
        if missing:
            self._log.append(f"Отсутствуют столбцы: {missing}")
        else:
            self._log.append("Все обязательные столбцы присутствуют")
        return result

    def check_numeric_range(
        self,
        column: str,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> int:
        """Подсчитать значения вне допустимого диапазона."""
        df = self._ensure_data()
        if column not in df.columns:
            raise KeyError(f"Столбец '{column}' не найден")

        expr = pl.col(column).cast(pl.Float64, strict=False)
        mask = pl.lit(False)
        if min_value is not None:
            mask = mask | (expr < min_value)
        if max_value is not None:
            mask = mask | (expr > max_value)

        count = int(df.select(mask.sum()).item())
        self._log.append(
            f"Выбросы/вне диапазона в '{column}' [{min_value}, {max_value}]: {count}"
        )
        return count

    def quality_report(self, required_columns: list[str] | None = None) -> dict[str, Any]:
        """Сводный отчёт о качестве данных."""
        df = self._ensure_data()
        nulls = df.null_count()
        missing_total = int(sum(nulls.row(0)))
        report: dict[str, Any] = {
            "rows": df.height,
            "columns": df.width,
            "empty": df.is_empty(),
            "duplicates": self.check_duplicates(),
            "memory_mb": round(df.estimated_size("mb"), 3),
            "dtypes": {name: str(dtype) for name, dtype in zip(df.columns, df.dtypes)},
            "missing_total": missing_total,
        }
        if required_columns:
            report["required_columns"] = self.check_columns(required_columns)

        self._log.append("Сформирован отчёт о качестве данных")
        return report


    def drop_duplicates(
        self,
        subset: list[str] | None = None,
        keep: str = "first",
    ) -> DataProcessor:
        """Удалить дубликаты."""
        df = self._ensure_data()
        before = df.height
        keep_strategy = "first" if keep == "first" else "last" if keep == "last" else "none"
        if subset:
            self.df = df.unique(subset=subset, keep=keep_strategy, maintain_order=True)
        else:
            self.df = df.unique(keep=keep_strategy, maintain_order=True)
        removed = before - self.df.height
        self._log.append(f"Удалено дубликатов: {removed}")
        return self

    def drop_columns(self, columns: list[str]) -> DataProcessor:
        """Удалить указанные столбцы (если существуют)."""
        df = self._ensure_data()
        existing = [c for c in columns if c in df.columns]
        self.df = df.drop(existing)
        self._log.append(f"Удалены столбцы: {existing}")
        return self

    def rename_columns(self, mapping: dict[str, str]) -> DataProcessor:
        """Переименовать столбцы."""
        df = self._ensure_data()
        self.df = df.rename(mapping)
        self._log.append(f"Переименованы столбцы: {mapping}")
        return self

    def convert_dtypes(self, mapping: dict[str, Any]) -> DataProcessor:
        """Привести столбцы к указанным типам."""
        df = self._ensure_data()
        casts: list[pl.Expr] = []
        for col, dtype in mapping.items():
            if col not in df.columns:
                continue
            if dtype in (float, "float", "float64"):
                casts.append(pl.col(col).cast(pl.Float64, strict=False))
            elif dtype in (int, "int", "int64"):
                casts.append(pl.col(col).cast(pl.Int64, strict=False))
            elif dtype in (str, "str", "string"):
                casts.append(pl.col(col).cast(pl.Utf8, strict=False))
            elif dtype in (bool, "bool"):
                casts.append(pl.col(col).cast(pl.Boolean, strict=False))
            else:
                casts.append(pl.col(col).cast(dtype, strict=False))
        if casts:
            self.df = df.with_columns(casts)
        self._log.append(f"Преобразованы типы: {list(mapping.keys())}")
        return self

    def filter_rows(self, condition: pl.Expr) -> DataProcessor:
        """Отфильтровать строки по выражению Polars."""
        df = self._ensure_data()
        before = df.height
        self.df = df.filter(condition)
        self._log.append(f"Фильтрация: {before} -> {self.df.height} строк")
        return self

    def normalize_column(self, column: str, method: str = "minmax") -> DataProcessor:
        """Нормализовать числовой столбец (minmax или zscore)."""
        df = self._ensure_data()
        if column not in df.columns:
            raise KeyError(f"Столбец '{column}' не найден")

        col = pl.col(column).cast(pl.Float64, strict=False)
        if method == "minmax":
            expr = (col - col.min()) / (col.max() - col.min())
        elif method == "zscore":
            expr = (col - col.mean()) / col.std()
        else:
            raise ValueError("method должен быть 'minmax' или 'zscore'")

        self.df = df.with_columns(expr.alias(column).fill_null(0.0))
        self._log.append(f"Нормализация '{column}' методом {method}")
        return self

    def get_data(self) -> pl.DataFrame:
        """Вернуть текущий DataFrame."""
        return self._ensure_data().clone()

    def get_log(self) -> list[str]:
        """Вернуть журнал операций."""
        return list(self._log)

    def describe_numeric(self) -> pl.DataFrame:
        """Описательная статистика числовых столбцов."""
        df = self._ensure_data()
        numeric = df.select(pl.col(pl.NUMERIC_DTYPES))
        if numeric.width == 0:
            return pl.DataFrame()
        return numeric.describe()
