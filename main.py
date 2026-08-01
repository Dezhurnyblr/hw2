"""Домашняя работа №2 — демо модулей на датасете Steam."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import polars as pl
from sklearn.model_selection import train_test_split

from modules import DataLoader, DataProcessor, MissingHandler, Visualizer, ml_modul as ml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "steam_games.csv"
DATA_JSON = ROOT / "data" / "steam_games.json"
OUT = ROOT / "output"
TARGET = "positive_rating_pct"


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    section("1. data_loader + data_processing")
    loader = DataLoader()
    df = loader.load_csv(DATA)
    print(df.head(3))
    print("JSON:", loader.load_json(DATA_JSON).shape)
    print("API:", loader.load_from_api("https://jsonplaceholder.typicode.com/users").shape)

    processor = DataProcessor(df)
    print("quality:", processor.quality_report(required_columns=["name", "price_usd"]))
    processor.drop_duplicates()
    processor.convert_dtypes(
        {
            "price_usd": float,
            "positive_rating_pct": float,
            "metacritic": float,
            "current_players": float,
            "recommendations": float,
            "release_year": int,
        }
    )
    df = processor.get_data()

    section("3. missing_handler")
    missing = MissingHandler(df)
    print(missing.count_missing())
    missing.missing_report(print_report=True)
    df = missing.fill_mixed(numeric_strategy="median", categorical_strategy="mode")
    print("После заполнения:")
    MissingHandler(df).missing_report(print_report=True)

    section("2. visualization")
    viz = Visualizer(df)
    viz.add_histogram("price_hist", "price_usd", bins=12, title="Цены (USD)")
    viz.add_line_plot("rating_year", "release_year", "positive_rating_pct", title="Рейтинг по годам")
    viz.add_scatter("price_meta", "price_usd", "metacritic", hue="genre", title="Цена vs Metacritic")
    print("Добавлено:", viz.list_plots())
    viz.remove_visualization("rating_year")
    print("После remove:", viz.list_plots())

    yearly = (
        df.group_by("release_year")
        .agg(pl.col("positive_rating_pct").mean().alias("avg_rating"))
        .sort("release_year")
    )
    Visualizer(yearly).add_line_plot(
        "avg_rating_year", "release_year", "avg_rating", title="Средний рейтинг по годам"
    ).render_all(output_dir=OUT)

    viz.add_scatter("rating_players", "positive_rating_pct", "current_players", title="Рейтинг vs онлайн")
    viz.render_all(output_dir=OUT)

    section("4. ml_modul")
    data = ml.load_data(DATA)
    X, y = ml.preprocess_data(data, TARGET)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = ml.train_model(X_train, y_train)
    y_pred = ml.predict(model, X_test)
    mse, r2 = ml.evaluate_model(y_test, y_pred)
    print(f"MSE: {mse:.2f}")
    print(f"R^2: {r2:.2f}")

    section("5. Датасет: Steam games")
    print(f"Файл: {DATA}")
    print(f"Строк: {df.height}, столбцов: {df.width}")
    print(f"Графики: {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
