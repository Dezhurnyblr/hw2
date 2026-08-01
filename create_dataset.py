"""Сбор датасета Steam через публичный API."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import polars as pl

from modules.steam_parser import DEFAULT_APP_IDS, SteamParser

DATA_DIR = Path(__file__).resolve().parent / "data"


def add_demo_missing(df: pl.DataFrame, seed: int = 42) -> pl.DataFrame:
    if df.is_empty():
        return df
    rng = random.Random(seed)
    n = df.height
    indices = list(range(n))

    def nullify(column: str, k: int) -> pl.Expr:
        k = min(k, n)
        chosen = set(rng.sample(indices, k=k)) if k else set()
        return (
            pl.when(pl.int_range(0, pl.len()).is_in(list(chosen)))
            .then(None)
            .otherwise(pl.col(column))
            .alias(column)
        )

    cols = set(df.columns)
    exprs: list[pl.Expr] = []
    if "price_usd" in cols:
        exprs.append(nullify("price_usd", max(3, n // 12)))
    if "positive_rating_pct" in cols:
        exprs.append(nullify("positive_rating_pct", max(2, n // 15)))
    if "metacritic" in cols:
        exprs.append(nullify("metacritic", max(4, n // 10)))
    if "genre" in cols:
        exprs.append(nullify("genre", max(2, n // 20)))
    if "current_players" in cols:
        exprs.append(nullify("current_players", max(2, n // 15)))
    return df.with_columns(exprs) if exprs else df


def add_duplicates(df: pl.DataFrame) -> pl.DataFrame:
    if df.height < 2:
        return df
    return pl.concat([df, df.head(1), df.slice(1, 1)], how="vertical")


def build_dataset(limit: int | None = 45, delay: float = 1.2, seed: int = 42) -> pl.DataFrame:
    parser = SteamParser(delay_sec=delay)
    rows = parser.collect(app_ids=DEFAULT_APP_IDS, limit=limit)
    if not rows:
        raise RuntimeError("Не удалось загрузить игры. Проверьте интернет.")
    return add_duplicates(add_demo_missing(pl.DataFrame(rows), seed=seed))


def save_dataset(df: pl.DataFrame) -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "steam_games.csv"
    json_path = DATA_DIR / "steam_games.json"
    df.write_csv(csv_path)
    json_path.write_text(json.dumps(df.to_dicts(), ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    argp = argparse.ArgumentParser(description="Собрать датасет Steam")
    argp.add_argument("--limit", type=int, default=40)
    argp.add_argument("--delay", type=float, default=1.2)
    argp.add_argument("--seed", type=int, default=42)
    args = argp.parse_args()

    df = build_dataset(limit=args.limit, delay=args.delay, seed=args.seed)
    csv_path, json_path = save_dataset(df)
    print(f"Создан датасет: {df.height} строк, {df.width} столбцов")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {json_path}")
    print(f"Пропусков: {int(sum(df.null_count().row(0)))}")


if __name__ == "__main__":
    main()
