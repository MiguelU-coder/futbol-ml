"""Gráficas de la evaluación del modelo (las usa notebooks/evaluacion_modelo.ipynb).

Cada función recibe la tabla puntuada de `evaluation.per_match_scores` y devuelve
la figura. Convenciones: menor es mejor en todas las métricas, los bigotes son
intervalos del 95 %, la referencia "base" va siempre en gris y cada modelo
conserva su color en todas las gráficas.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from futbol_ml import evaluation
from futbol_ml.markets import score_matrix

# Paleta categórica en orden fijo (validada para daltonismo) y tintas de texto.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#fcfcfb"
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 110, "lines.linewidth": 2,
}
BASE = "base"
LOW_SCORES = [(0, 0), (1, 0), (0, 1), (1, 1)]


def use_style() -> None:
    plt.rcParams.update(STYLE)


def model_colors(models) -> dict[str, str]:
    """Color fijo por modelo (orden alfabético); la referencia en gris."""
    others = sorted(m for m in set(models) if m != BASE)
    colors = {m: SERIES[i % len(SERIES)] for i, m in enumerate(others)}
    return {**colors, BASE: MUTED}


def metric_intervals(table: pd.DataFrame, colors: dict[str, str]) -> plt.Figure:
    """Una gráfica por métrica: punto = media, bigote = IC 95 %; arriba el mejor modelo."""
    metrics = [m for m in evaluation.METRICS if m in set(table["metrica"])]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 1.2 + 0.45 * table["model"].nunique() * len(metrics)),
                             squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        rows = table[table["metrica"] == metric].sort_values("valor", ascending=False).reset_index(drop=True)
        for y, r in rows.iterrows():
            color = colors[r.model]
            ax.plot([r.ic_bajo, r.ic_alto], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(r.valor, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(f"{r.valor:.4f}", (r.ic_alto, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_2)
        ax.set_yticks(range(len(rows)), rows["model"])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{evaluation.METRICS[metric]} (menor es mejor)")
        ax.margins(x=0.15)
    fig.tight_layout()
    return fig


def paired_differences(comparisons: list[evaluation.Comparison]) -> plt.Figure:
    """Diferencia pareada de cada comparación con su IC; a la izquierda de 0 = mejora."""
    verdict_ink = {"mejor": SERIES[0], "peor": SERIES[1], "sin diferencia clara": MUTED}
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.55 * len(comparisons)))
    for y, c in enumerate(reversed(comparisons)):
        color = verdict_ink[c.verdict]
        ax.plot([c.ci_low, c.ci_high], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(c.diff, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{c.verdict} ({c.p_better:.0%} de los remuestreos a favor)", (max(c.ci_high, 0), y),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
    labels = [f"{c.candidate} vs {c.reference}\n{evaluation.METRICS[c.metric]}" for c in reversed(comparisons)]
    ax.set_yticks(range(len(comparisons)), labels, fontsize=8)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_ylim(-0.6, len(comparisons) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("diferencia por partido (candidato − referencia)  ←  mejora   |   empeora  →")
    ax.set_title("¿Cada añadido mejora? Si el bigote no toca el 0, no es suerte")
    ax.margins(x=0.6)
    fig.tight_layout()
    return fig


def cumulative_advantage(scored: pd.DataFrame, colors: dict[str, str], models: list[str]) -> plt.Figure:
    """Log loss ahorrado frente a la referencia, acumulado partido a partido en el tiempo."""
    base = scored[scored["model"] == BASE].set_index("fixture_id")["log_loss"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for model in models:
        rows = scored[scored["model"] == model].sort_values("date")
        gain = (base.reindex(rows["fixture_id"]).to_numpy() - rows["log_loss"].to_numpy()).cumsum()
        ax.plot(pd.to_datetime(rows["date"]), gain, color=colors[model], label=model, linewidth=1.5)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_title("Ventaja acumulada sobre la frecuencia histórica (sube = el modelo aporta)")
    ax.set_ylabel("log loss ahorrado (acumulado)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def _reliability(ax, table: pd.DataFrame, color: str, title: str, note: str) -> None:
    lim = (0, max(0.05, float(table[["predicha", "ic_alto"]].max().max()) * 1.1))
    ax.plot(lim, lim, color=MUTED, linewidth=1, linestyle="--")
    for r in table.itertuples():
        ax.plot([r.predicha, r.predicha], [r.ic_bajo, r.ic_alto], color=color, linewidth=1.5,
                solid_capstyle="round")
    ax.scatter(table["predicha"], table["real"], s=20 + table["partidos"] / table["partidos"].max() * 80,
               color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("probabilidad que da el modelo")
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=8, color=INK_2)


def calibration_1x2(scored: pd.DataFrame, model: str, color: str) -> plt.Figure:
    """Diagrama de fiabilidad para local, empate y visitante (punto = tramo; tamaño = partidos)."""
    rows = scored[scored["model"] == model]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (col, code, label) in zip(axes, (("p_home", "H", "Gana el local"), ("p_draw", "D", "Empate"),
                                             ("p_away", "A", "Gana el visitante"))):
        hits = rows["result"] == code
        predicted, real, z = evaluation.calibration_gap(rows[col], hits)
        note = f"media predicha {predicted:.1%}\nfrecuencia real {real:.1%}" + ("\nsesgo sistemático" if abs(z) > 2 else "")
        _reliability(ax, evaluation.calibration_table(rows[col], hits), color, label, note)
    axes[0].set_ylabel("frecuencia real")
    fig.suptitle(f"Calibración 1X2 de {model}: sobre la diagonal = bien calibrado", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def calibration_over(scored: pd.DataFrame, model: str, color: str) -> plt.Figure:
    rows = scored[scored["model"] == model]
    hits = rows["over25"].astype(bool)
    predicted, real, z = evaluation.calibration_gap(rows["p_over25"], hits)
    note = f"media predicha {predicted:.1%}\nfrecuencia real {real:.1%}" + ("\nsesgo sistemático" if abs(z) > 2 else "")
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    _reliability(ax, evaluation.calibration_table(rows["p_over25"], hits), color,
                 f"Más de 2.5 goles ({model})", note)
    ax.set_ylabel("frecuencia real")
    fig.tight_layout()
    return fig


def low_scores(scored: pd.DataFrame, models: list[str], colors: dict[str, str]) -> tuple[plt.Figure, pd.DataFrame]:
    """Frecuencia real de 0-0, 1-0, 0-1 y 1-1 frente a la predicha por cada modelo."""
    first = scored[scored["model"] == models[0]]
    real = {f"{h}-{a}": float(np.mean((first["home_goals"] == h) & (first["away_goals"] == a))) for h, a in LOW_SCORES}
    table = {"real": real}
    for model in models:
        rows = scored[scored["model"] == model]
        total = np.zeros(len(LOW_SCORES))
        for h, a, rho in zip(rows["xg_home"], rows["xg_away"], rows["rho"]):
            m = score_matrix(h, a, rho)
            total += [m[i, j] for i, j in LOW_SCORES]
        table[model] = dict(zip(real, total / len(rows)))
    table = pd.DataFrame(table)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(table.columns)
    x = np.arange(len(table))
    for k, col in enumerate(table.columns):
        color = INK_2 if col == "real" else colors[col]
        ax.bar(x + (k - (len(table.columns) - 1) / 2) * width, table[col], width * 0.92, color=color, label=col)
    ax.set_xticks(x, table.index)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.set_title("Marcadores bajos: frecuencia real frente a la predicha")
    ax.legend(frameon=False, fontsize=9, ncol=len(table.columns), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig, table


def rho_over_time(scored: pd.DataFrame, model: str, color: str) -> plt.Figure:
    """ρ de Dixon-Coles estimado cada mes del backtest (con los partidos jugados hasta entonces)."""
    monthly = scored[scored["model"] == model].groupby("month")["rho"].first()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(pd.PeriodIndex(monthly.index, freq="M").to_timestamp(), monthly.to_numpy(), color=color, marker="o",
            markersize=4)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_title(f"ρ estimado cada mes ({model}); por debajo de 0 = más 0-0 y 1-1 de lo que da Poisson")
    ax.set_ylabel("ρ")
    fig.tight_layout()
    return fig
