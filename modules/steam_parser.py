"""Загрузка карточек игр через публичные API Steam."""

from __future__ import annotations

import time
from typing import Any

import requests

DEFAULT_APP_IDS: list[int] = [
    730,
    570,
    578080,
    1172470,
    271590,
    440,
    252490,
    1245620,
    1091500,
    292030,
    367520,
    413150,
    105600,
    1145360,
    504230,
    620,
    550,
    381210,
    739630,
    892970,
    548430,
    632360,
    646570,
    945360,
    1097150,
    252950,
    289070,
    1086940,
    814380,
    374320,
    582010,
    2050650,
    1364780,
    1778820,
    1551360,
    244210,
    227300,
    1250410,
    1085660,
    230410,
    238960,
    2344520,
    2357570,
    1174180,
    1599340,
    1063730,
    1172620,
    275850,
    264710,
    242760,
    1326470,
    322330,
    427520,
    526870,
    394360,
    236390,
    359550,
    1938090,
    1517290,
    1203220,
    1966720,
    1623730,
    2358720,
    1903340,
    1248130,
    431960,
    400,
    220,
]


class SteamParser:
    """Загрузка карточек игр через публичные API Steam."""

    STORE_URL = "https://store.steampowered.com/api/appdetails"
    REVIEWS_URL = "https://store.steampowered.com/appreviews/{app_id}"
    PLAYERS_URL = (
        "https://api.steampowered.com/ISteamUserStats/"
        "GetNumberOfCurrentPlayers/v1/"
    )

    def __init__(
        self,
        timeout: int = 20,
        delay_sec: float = 1.2,
        country: str = "us",
        language: str = "english",
    ) -> None:
        self.timeout = timeout
        self.delay_sec = delay_sec
        self.country = country
        self.language = language
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Lesson2SteamHomework/1.0 (educational; polars)",
                "Accept": "application/json",
            }
        )

    def fetch_app_details(self, app_id: int) -> dict[str, Any] | None:
        """Детали игры из Steam Store API."""
        response = self.session.get(
            self.STORE_URL,
            params={
                "appids": app_id,
                "cc": self.country,
                "l": self.language,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        entry = payload.get(str(app_id), {})
        if not entry.get("success"):
            return None
        data = entry.get("data") or {}
        if data.get("type") != "game":
            return None
        return data

    def fetch_review_score(self, app_id: int) -> float | None:
        """Процент положительных отзывов (0–100)."""
        response = self.session.get(
            self.REVIEWS_URL.format(app_id=app_id),
            params={
                "json": 1,
                "language": "all",
                "purchase_type": "all",
                "num_per_page": 0,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("success") != 1:
            return None
        summary = payload.get("query_summary") or {}
        total = int(summary.get("total_reviews") or 0)
        if total <= 0:
            return None
        positive = int(summary.get("total_positive") or 0)
        return round(positive / total * 100, 1)

    def fetch_current_players(self, app_id: int) -> int | None:
        """Текущий онлайн игроков."""
        response = self.session.get(
            self.PLAYERS_URL,
            params={"appid": app_id},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        result = (payload.get("response") or {}).get("result")
        if result != 1:
            return None
        return int((payload.get("response") or {}).get("player_count") or 0)

    def parse_game(self, app_id: int) -> dict[str, Any] | None:
        """Собрать одну запись датасета по AppID."""
        details = self.fetch_app_details(app_id)
        time.sleep(self.delay_sec)
        if details is None:
            print(f"  [skip] {app_id}: нет данных / не game")
            return None

        release = details.get("release_date") or {}
        date_str = str(release.get("date") or "")
        release_year = self._parse_year(date_str)

        genres = details.get("genres") or []
        genre = genres[0]["description"] if genres else None

        developers = details.get("developers") or []
        developer = developers[0] if developers else None

        price_info = details.get("price_overview") or {}
        is_free = bool(details.get("is_free"))
        if is_free:
            price_usd = 0.0
        elif "final" in price_info:
            price_usd = round(float(price_info["final"]) / 100.0, 2)
        else:
            price_usd = None

        metacritic = (details.get("metacritic") or {}).get("score")

        positive_rating_pct = self.fetch_review_score(app_id)
        time.sleep(self.delay_sec)

        current_players = self.fetch_current_players(app_id)
        time.sleep(self.delay_sec)

        row = {
            "app_id": app_id,
            "name": details.get("name"),
            "genre": genre,
            "developer": developer,
            "release_year": release_year,
            "price_usd": price_usd,
            "positive_rating_pct": positive_rating_pct,
            "metacritic": metacritic,
            "current_players": current_players,
            "is_free": is_free,
            "recommendations": (details.get("recommendations") or {}).get("total"),
            "steam_url": f"https://store.steampowered.com/app/{app_id}/",
        }
        print(
            f"  [ok] {app_id}: {row['name']} | "
            f"${row['price_usd']} | rating={row['positive_rating_pct']}% | "
            f"online={row['current_players']}"
        )
        return row

    def collect(
        self,
        app_ids: list[int] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Собрать список игр. limit — сколько максимум успешно загрузить."""
        ids = list(dict.fromkeys(app_ids or DEFAULT_APP_IDS))  # unique, keep order
        rows: list[dict[str, Any]] = []
        print(f"[SteamParser] Загрузка до {limit or len(ids)} игр из {len(ids)} AppID...")

        for app_id in ids:
            if limit is not None and len(rows) >= limit:
                break
            try:
                row = self.parse_game(app_id)
            except requests.RequestException as exc:
                print(f"  [error] {app_id}: {exc}")
                time.sleep(self.delay_sec * 2)
                continue
            if row is not None:
                rows.append(row)

        print(f"[SteamParser] Готово: {len(rows)} игр")
        return rows

    @staticmethod
    def _parse_year(date_str: str) -> int | None:
        """Вытащить год из строк вида '21 Nov, 2013' / 'Nov 21, 2013'."""
        if not date_str:
            return None
        for token in date_str.replace(",", " ").split():
            if token.isdigit() and len(token) == 4:
                year = int(token)
                if 1990 <= year <= 2100:
                    return year
        return None
