"""Добавление и удаление визуализаций (histogram / line / scatter)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import polars as pl


class Visualizer:
    """
    Менеджер визуализаций.

    Позволяет добавлять и удалять графики разных типов,
    а затем отображать или сохранять их.
    """

    SUPPORTED_TYPES = ("histogram", "line", "scatter")

    def __init__(self, df: pl.DataFrame | None = None) -> None:
        self.df = df.clone() if df is not None else None
        self._plots: dict[str, dict[str, Any]] = {}
        plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})

    def set_data(self, df: pl.DataFrame) -> Visualizer:
        """Установить данные для визуализации."""
        self.df = df.clone()
        return self

    def _ensure_data(self) -> pl.DataFrame:
        if self.df is None:
            raise ValueError("DataFrame не задан. Используйте set_data().")
        return self.df

    def list_plots(self) -> list[str]:
        """Список имён добавленных визуализаций."""
        return list(self._plots.keys())

    def get_plot_info(self, name: str) -> dict[str, Any]:
        """Информация о визуализации по имени."""
        if name not in self._plots:
            raise KeyError(f"Визуализация '{name}' не найдена")
        info = dict(self._plots[name])
        info.pop("figure", None)
        return info


    def add_histogram(
        self,
        name: str,
        column: str,
        bins: int = 20,
        color: str = "#2a9d8f",
        title: str | None = None,
        overwrite: bool = False,
    ) -> Visualizer:
        """Добавить гистограмму."""
        df = self._ensure_data()
        if column not in df.columns:
            raise KeyError(f"Столбец '{column}' не найден")
        self._register(
            name,
            plot_type="histogram",
            overwrite=overwrite,
            column=column,
            bins=bins,
            color=color,
            title=title or f"Гистограмма: {column}",
        )
        print(f"[Visualizer] Добавлена гистограмма '{name}' по столбцу '{column}'")
        return self

    def add_line_plot(
        self,
        name: str,
        x: str,
        y: str,
        color: str = "#e76f51",
        marker: str = "o",
        title: str | None = None,
        overwrite: bool = False,
    ) -> Visualizer:
        """Добавить линейный график."""
        df = self._ensure_data()
        for col in (x, y):
            if col not in df.columns:
                raise KeyError(f"Столбец '{col}' не найден")
        self._register(
            name,
            plot_type="line",
            overwrite=overwrite,
            x=x,
            y=y,
            color=color,
            marker=marker,
            title=title or f"Линейный график: {y} от {x}",
        )
        print(f"[Visualizer] Добавлен линейный график '{name}' ({x} -> {y})")
        return self

    def add_scatter(
        self,
        name: str,
        x: str,
        y: str,
        hue: str | None = None,
        color: str = "#264653",
        title: str | None = None,
        overwrite: bool = False,
    ) -> Visualizer:
        """Добавить диаграмму рассеяния."""
        df = self._ensure_data()
        for col in (x, y):
            if col not in df.columns:
                raise KeyError(f"Столбец '{col}' не найден")
        if hue is not None and hue not in df.columns:
            raise KeyError(f"Столбец '{hue}' не найден")

        self._register(
            name,
            plot_type="scatter",
            overwrite=overwrite,
            x=x,
            y=y,
            hue=hue,
            color=color,
            title=title or f"Диаграмма рассеяния: {y} vs {x}",
        )
        print(f"[Visualizer] Добавлена диаграмма рассеяния '{name}' ({x}, {y})")
        return self

    def add_visualization(self, name: str, plot_type: str, **kwargs: Any) -> Visualizer:
        """Универсальный метод добавления визуализации по типу."""
        plot_type = plot_type.lower()
        if plot_type == "histogram":
            return self.add_histogram(name, **kwargs)
        if plot_type == "line":
            return self.add_line_plot(name, **kwargs)
        if plot_type == "scatter":
            return self.add_scatter(name, **kwargs)
        raise ValueError(
            f"Неизвестный тип '{plot_type}'. Допустимо: {self.SUPPORTED_TYPES}"
        )


    def remove_visualization(self, name: str) -> Visualizer:
        """Удалить визуализацию по имени."""
        if name not in self._plots:
            raise KeyError(f"Визуализация '{name}' не найдена. Есть: {self.list_plots()}")
        fig = self._plots[name].get("figure")
        if fig is not None:
            plt.close(fig)
        del self._plots[name]
        print(f"[Visualizer] Удалена визуализация '{name}'")
        return self

    def remove_by_type(self, plot_type: str) -> list[str]:
        """Удалить все визуализации указанного типа. Возвращает имена удалённых."""
        plot_type = plot_type.lower()
        to_remove = [n for n, cfg in self._plots.items() if cfg["plot_type"] == plot_type]
        for name in to_remove:
            self.remove_visualization(name)
        return to_remove

    def clear(self) -> Visualizer:
        """Удалить все визуализации."""
        for name in list(self._plots.keys()):
            self.remove_visualization(name)
        return self


    def render(
        self,
        name: str,
        show: bool = False,
        save_path: str | Path | None = None,
    ) -> plt.Figure:
        """Построить (или перестроить) график по сохранённым параметрам."""
        if name not in self._plots:
            raise KeyError(f"Визуализация '{name}' не найдена")

        df = self._ensure_data()
        cfg = self._plots[name]
        old_fig = cfg.get("figure")
        if old_fig is not None:
            plt.close(old_fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        plot_type = cfg["plot_type"]

        if plot_type == "histogram":
            data = (
                df.select(pl.col(cfg["column"]).cast(pl.Float64, strict=False).drop_nulls())
                .to_series()
                .to_list()
            )
            ax.hist(data, bins=cfg["bins"], color=cfg["color"], edgecolor="white", alpha=0.9)
            ax.set_xlabel(cfg["column"])
            ax.set_ylabel("Частота")

        elif plot_type == "line":
            plot_df = (
                df.select([cfg["x"], cfg["y"]])
                .drop_nulls()
                .sort(cfg["x"])
            )
            ax.plot(
                plot_df[cfg["x"]].to_list(),
                plot_df[cfg["y"]].to_list(),
                color=cfg["color"],
                marker=cfg["marker"],
                linewidth=2,
            )
            ax.set_xlabel(cfg["x"])
            ax.set_ylabel(cfg["y"])

        elif plot_type == "scatter":
            if cfg.get("hue"):
                hue_col = cfg["hue"]
                categories = (
                    df.select(pl.col(hue_col).drop_nulls().unique())
                    .to_series()
                    .to_list()
                )
                palette = [
                    "#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51",
                    "#457b9d", "#1d3557", "#a8dadc", "#e63946", "#6d597a",
                    "#b56576", "#e56b6f", "#eaac8b", "#355070", "#6d6875",
                    "#ffb4a2", "#b5838d", "#9b5de5", "#00bbf9", "#00f5d4",
                ]
                for i, cat in enumerate(categories):
                    subset = df.filter(pl.col(hue_col) == cat).drop_nulls(
                        subset=[cfg["x"], cfg["y"]]
                    )
                    ax.scatter(
                        subset[cfg["x"]].to_list(),
                        subset[cfg["y"]].to_list(),
                        label=str(cat),
                        color=palette[i % len(palette)],
                        alpha=0.85,
                        edgecolors="white",
                        linewidths=0.4,
                    )
                ax.legend(title=hue_col, fontsize=7, loc="best")
            else:
                plot_df = df.select([cfg["x"], cfg["y"]]).drop_nulls()
                ax.scatter(
                    plot_df[cfg["x"]].to_list(),
                    plot_df[cfg["y"]].to_list(),
                    c=cfg["color"],
                    alpha=0.75,
                    edgecolors="white",
                    linewidths=0.4,
                )
            ax.set_xlabel(cfg["x"])
            ax.set_ylabel(cfg["y"])

        ax.set_title(cfg["title"])
        fig.tight_layout()

        cfg["figure"] = fig

        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=140, bbox_inches="tight")
            print(f"[Visualizer] График '{name}' сохранён: {path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig

    def render_all(
        self,
        show: bool = False,
        output_dir: str | Path | None = None,
    ) -> dict[str, plt.Figure]:
        """Отрисовать все добавленные визуализации."""
        figures: dict[str, plt.Figure] = {}
        out = Path(output_dir) if output_dir else None
        for name in self.list_plots():
            save_path = out / f"{name}.png" if out else None
            figures[name] = self.render(name, show=show, save_path=save_path)
        return figures

    def _register(self, name: str, plot_type: str, overwrite: bool, **params: Any) -> None:
        if name in self._plots and not overwrite:
            raise ValueError(
                f"Визуализация '{name}' уже существует. "
                "Удалите её или передайте overwrite=True."
            )
        if name in self._plots and overwrite:
            fig = self._plots[name].get("figure")
            if fig is not None:
                plt.close(fig)

        self._plots[name] = {"plot_type": plot_type, "figure": None, **params}
