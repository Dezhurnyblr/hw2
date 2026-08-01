"""Загрузка данных: CSV, JSON, API"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import requests


class DataLoader:
    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self._last_source: str | None = None

    @property
    def last_source(self) -> str | None:
        return self._last_source

    def load_csv(self, path: str | Path, **kwargs: Any) -> pl.DataFrame:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"CSV-файл не найден: {path}")
        df = pl.read_csv(path, **kwargs)
        self._last_source = f"csv:{path}"
        print(f"[DataLoader] CSV загружен: {path} ({df.height} строк, {df.width} столбцов)")
        return df

    def load_json(self, path: str | Path, **kwargs: Any) -> pl.DataFrame:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"JSON-файл не найден: {path}")
        df = pl.read_json(path, **kwargs)
        self._last_source = f"json:{path}"
        print(f"[DataLoader] JSON загружен: {path} ({df.height} строк, {df.width} столбцов)")
        return df

    def load_from_api(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        json_path: str | None = None,
    ) -> pl.DataFrame:
        response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if json_path is not None:
            if json_path not in payload:
                raise KeyError(f"Ключ '{json_path}' отсутствует в ответе API")
            payload = payload[json_path]
        if isinstance(payload, dict):
            payload = [payload]
        df = pl.DataFrame(payload, infer_schema_length=None)
        self._last_source = f"api:{url}"
        print(f"[DataLoader] API загружен: {url} ({df.height} строк, {df.width} столбцов)")
        return df

    def load(
        self,
        source: str | Path,
        source_type: str | None = None,
        **kwargs: Any,
    ) -> pl.DataFrame:
        source_str = str(source)
        if source_type is None:
            if source_str.startswith(("http://", "https://")):
                source_type = "api"
            elif source_str.lower().endswith(".csv"):
                source_type = "csv"
            elif source_str.lower().endswith(".json"):
                source_type = "json"
            else:
                raise ValueError("Укажите source_type: 'csv', 'json' или 'api'.")

        source_type = source_type.lower()
        if source_type == "csv":
            return self.load_csv(source, **kwargs)
        if source_type == "json":
            return self.load_json(source, **kwargs)
        if source_type == "api":
            return self.load_from_api(source_str, **kwargs)
        raise ValueError(f"Неизвестный тип источника: {source_type}")
