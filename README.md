# Домашняя работа №2

Датасет: игры Steam.

## Задание

| # | Реализация |
|---|------------|
| 1 | `modules/data_loader.py`, `modules/data_processing.py` |
| 2 | `modules/visualization.py` — add/remove histogram, line, scatter |
| 3 | `modules/missing_handler.py` — count, report, fill (mean/median/mode) |
| 4 | `modules/ml_modul.py` — load → preprocess → train → predict → evaluate |
| 5 | `data/steam_games.csv` |

## Структура

```
main.py
create_dataset.py
requirements.txt
data/
  steam_games.csv
  steam_games.json
modules/
  data_loader.py
  data_processing.py
  visualization.py
  missing_handler.py
  ml_modul.py
  steam_parser.py
output/
```

## Запуск

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (cmd)
.\.venv\Scripts\activate.bat

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

Пересбор датасета:

```bash
python create_dataset.py --limit 40
```

## Пример вывода `python main.py`

```
============================================================
1. data_loader + data_processing
============================================================
[DataLoader] CSV загружен: data/steam_games.csv (42 строк, 12 столбцов)
shape: (3, 12)
┌────────┬─────────────────────┬────────┬─────────────┬─────┬────────────┬─────────┐
│ app_id ┆ name                ┆ genre  ┆ developer   ┆ ... ┆ is_free    ┆ ...     │
│ 730    ┆ Counter-Strike 2    ┆ Action ┆ Valve       ┆ ... ┆ true       ┆ ...     │
│ 570    ┆ Dota 2              ┆ Action ┆ Valve       ┆ ... ┆ true       ┆ ...     │
│ 578080 ┆ PUBG: BATTLEGROUNDS ┆ Action ┆ PUBG Corp.  ┆ ... ┆ true       ┆ ...     │
└────────┴─────────────────────┴────────┴─────────────┴─────┴────────────┴─────────┘
[DataLoader] JSON загружен: data/steam_games.json (42 строк, 12 столбцов)
JSON: (42, 12)
[DataLoader] API загружен: https://jsonplaceholder.typicode.com/users (10 строк, 8 столбцов)
API: (10, 8)
quality: {'rows': 42, 'columns': 12, 'duplicates': 2, 'missing_total': 24, ...}

============================================================
3. missing_handler
============================================================
┌─────────────────────┬───────────────┐
│ column              ┆ missing_count │
│ metacritic          ┆ 9             │
│ price_usd           ┆ 6             │
│ genre               ┆ 2             │
│ positive_rating_pct ┆ 2             │
│ current_players     ┆ 2             │
└─────────────────────┴───────────────┘

ОТЧЁТ О ПРОПУЩЕННЫХ ЗНАЧЕНИЯХ
Строк: 40 | Столбцов: 12
Всего пропусков: 21 из 480 (4.38%)
┌─────────────────────┬───────────────┬─────────────┐
│ column              ┆ missing_count ┆ missing_pct │
│ metacritic          ┆ 9             ┆ 22.5        │
│ price_usd           ┆ 6             ┆ 15.0        │
│ genre               ┆ 2             ┆ 5.0         │
│ positive_rating_pct ┆ 2             ┆ 5.0         │
│ current_players     ┆ 2             ┆ 5.0         │
└─────────────────────┴───────────────┴─────────────┘

[MissingHandler] Заполнение strategy='median':
  • price_usd: median=14.9900
  • positive_rating_pct: median=91.5000
  • metacritic: median=88.0000
  • current_players: median=18428.0000
[MissingHandler] Заполнение strategy='mode':
  • genre: mode=Action

После заполнения:
Всего пропусков: 0 из 480 (0.00%)
Пропущенных значений нет.

============================================================
2. visualization
============================================================
[Visualizer] Добавлена гистограмма 'price_hist'
[Visualizer] Добавлен линейный график 'rating_year'
[Visualizer] Добавлена диаграмма рассеяния 'price_meta'
Добавлено: ['price_hist', 'rating_year', 'price_meta']
[Visualizer] Удалена визуализация 'rating_year'
После remove: ['price_hist', 'price_meta']
[Visualizer] График 'avg_rating_year' сохранён: output/avg_rating_year.png
[Visualizer] График 'price_hist' сохранён: output/price_hist.png
[Visualizer] График 'price_meta' сохранён: output/price_meta.png
[Visualizer] График 'rating_players' сохранён: output/rating_players.png

============================================================
4. ml_modul
============================================================
MSE: 81.60
R^2: -1.54

============================================================
5. Датасет: Steam games
============================================================
Файл: data/steam_games.csv
Строк: 40, столбцов: 12
Графики: ['avg_rating_year.png', 'price_hist.png', 'price_meta.png', 'rating_players.png']
```
