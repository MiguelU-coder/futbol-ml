"""Informe de la jornada (notebook): qué apostar, cuánto, dónde y con qué cuotas.

Este módulo calcula las tablas y dibuja las gráficas; el notebook
`notebooks/informe_jornada.ipynb` las muestra. `futbol-ml report` lo ejecuta y
guarda una copia con fecha en reports/. Reutiliza la lógica de `slate`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from futbol_ml import jornada, portfolio
from futbol_ml.betting import kelly_fraction
from futbol_ml.models.match_model import MatchModel

GUIDE_SELECTIONS = ["1", "X", "2", "1X", "X2", "12", "O2.5", "U2.5", "BTTS", "NOBTTS"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "figure.dpi": 110,
})


@dataclass(frozen=True)
class ReportInputs:
    league_id: int
    days: int = 7
    top: int = 6
    bankroll: float | None = None
    home: str | None = None
    away: str | None = None


def selection_label(selection: str, home: str, away: str) -> str:
    labels = {"1": f"Gana {home}", "X": "Empate", "2": f"Gana {away}",
              "1X": f"{home} o empate", "X2": f"{away} o empate", "12": "No hay empate", "O2.5": "Más de 2.5 goles",
              "U2.5": "Menos de 2.5 goles", "BTTS": "Ambos marcan", "NOBTTS": "No marcan ambos"}
    return labels.get(selection, selection)


def odds_guide(candidates: pd.DataFrame, cfg: portfolio.PortfolioConfig) -> pd.DataFrame:
    """Para cada partido y selección: cuota justa, cuota mínima para apostar y stake orientativo."""
    guide = candidates[candidates["selection"].isin(GUIDE_SELECTIONS)].copy()
    guide["cuota_justa"] = 1 / guide["p_final"]
    guide["cuota_minima"] = portfolio.min_odds(guide["p_final"], cfg.min_ev)
    guide["hay_valor"] = guide["mejor_cuota"] >= guide["cuota_minima"]

    def stake_at(odds: float, p: float) -> float:
        if np.isnan(odds) or odds > cfg.max_odds:
            return 0.0
        return min(cfg.kelly_fraction * kelly_fraction(p, odds), cfg.max_stake)

    guide["stake_cuota_minima"] = [stake_at(o, p) for o, p in zip(guide["cuota_minima"], guide["p_final"])]
    guide["apostable"] = guide["cuota_minima"] <= cfg.max_odds
    return guide


# ---------------------------------------------------------------- datos

@dataclass(frozen=True)
class JornadaData:
    preds: pd.DataFrame
    candidates: pd.DataFrame
    slate: pd.DataFrame
    guide: pd.DataFrame
    top: pd.DataFrame
    sims: dict[str, dict[str, float]]
    last_odds: pd.Timestamp | None


def jornada_data(
    model: MatchModel, features: pd.DataFrame, matches: pd.DataFrame, odds: pd.DataFrame,
    inputs: ReportInputs, cfg: portfolio.PortfolioConfig,
) -> JornadaData:
    games = jornada.select_matches(features, matches, inputs.league_id, inputs.days, inputs.top, inputs.home, inputs.away)
    if games.empty:
        raise ValueError("No hay partidos pendientes que cumplan el filtro para el informe.")
    preds, candidates = jornada.build_candidates(model, games, odds, cfg)
    slate = portfolio.build_slate(candidates, cfg)
    top = jornada.top_elo(matches, inputs.league_id, inputs.top) if inputs.top > 0 else pd.DataFrame()
    last_odds = odds["captured_at"].max() if "captured_at" in odds and not odds.empty else None
    sims = {col: portfolio.simulate(slate, col) for col in ("p_final", "p_mercado")}
    return JornadaData(preds, candidates, slate, odds_guide(candidates, cfg), top, sims, last_odds)


def _money(fraction: float, bankroll: float | None) -> str:
    return f"{fraction:.1%}" + (f" · ${fraction * bankroll:,.0f}" if bankroll else "")


def recommendations_table(data: JornadaData, cfg: portfolio.PortfolioConfig, bankroll: float | None) -> pd.DataFrame:
    """Qué apostar, cuánto y desde qué cuota."""
    s = data.slate
    return pd.DataFrame({
        "Partido": s["partido"],
        "Apuesta": [selection_label(sel, h, a) for sel, h, a in zip(s["selection"], s["home"], s["away"])],
        "Cuota mínima": portfolio.min_odds(s["p_final"], cfg.min_ev).round(2),
        "Mejor cuota vista": s["mejor_cuota"].round(2),
        "Prob. final": (s["p_final"] * 100).round(1),
        "EV %": (s["ev"] * 100).round(1),
        "EV % si acierta el mercado": (s["ev_si_mercado"] * 100).round(1),
        "Stake": [_money(v, bankroll) for v in s["stake"]],
    })


def guide_table(data: JornadaData, cfg: portfolio.PortfolioConfig, bankroll: float | None) -> pd.DataFrame:
    """Cuota justa, mínima y mejor vista de cada selección, partido por partido."""
    info = data.preds.set_index("fixture_id")
    g = data.guide.assign(
        orden=lambda d: d["selection"].map({s: i for i, s in enumerate(GUIDE_SELECTIONS)}),
        fecha=lambda d: d["fixture_id"].map(info["date"]),
    ).sort_values(["fecha", "orden"])
    return pd.DataFrame({
        "Partido": [f"{p} ({f.tz_convert('America/Bogota'):%a %d/%m %H:%M})" for p, f in zip(g["partido"], g["fecha"])],
        "Selección": [selection_label(sel, h, a) for sel, h, a in zip(g["selection"], g["home"], g["away"])],
        "Prob. final %": (g["p_final"] * 100).round(1),
        "Prob. mercado %": (g["p_mercado"] * 100).round(1),
        "Cuota justa": g["cuota_justa"].round(2),
        "Cuota mínima": [f"{m:.2f}" if ok else f"> {cfg.max_odds:g} (no apostar)" for m, ok in zip(g["cuota_minima"], g["apostable"])],
        "Mejor cuota vista": g["mejor_cuota"].round(2),
        "Stake a cuota mínima": [_money(v, bankroll) if ok else "—" for v, ok in zip(g["stake_cuota_minima"], g["apostable"])],
        "Hay valor": g["hay_valor"].map({True: "sí", False: ""}),
    }).reset_index(drop=True)


# ---------------------------------------------------------------- gráficas

def _short(name: str) -> str:
    for prefix in ("Atlético ", "Deportivo ", "Independiente ", "Deportes ", "Rionegro "):
        name = name.replace(prefix, "")
    return name


def _legend_below(ax, n_items: int, height_in: float) -> None:
    """Leyenda bajo el eje (arriba tapaba el título)."""
    ax.legend(frameon=False, ncol=n_items, loc="upper center", bbox_to_anchor=(0.5, -0.45 / height_in - 0.08), fontsize=9)


def plot_probabilities(data: JornadaData):
    wide = data.candidates.pivot_table(index="fixture_id", columns="selection", values="p_final")
    view = data.preds.set_index("fixture_id").join(wide[["1", "X", "2"]]).sort_values("date", ascending=False)
    names = [f"{h} ({he:.0f}) vs {a} ({ae:.0f})" for h, he, a, ae in
             zip(view.home_name, view.home_elo, view.away_name, view.away_elo)]
    height = 0.55 * len(view) + 1.6
    fig, ax = plt.subplots(figsize=(10, height))
    left = np.zeros(len(view))
    for color, (col, label) in zip(SERIES, [("1", "Local"), ("X", "Empate"), ("2", "Visitante")]):
        vals = view[col].to_numpy() * 100
        ax.barh(names, vals, left=left, color=color, label=label, height=0.7, edgecolor=SURFACE, linewidth=2)
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 10:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilidad final (%)  ·  entre paréntesis, Elo")
    ax.set_title("Probabilidad de cada resultado")
    ax.grid(visible=False)
    _legend_below(ax, 3, height)
    fig.tight_layout()
    return fig


def plot_min_vs_best(data: JornadaData):
    """Punto = mejor cuota observada; raya roja = cuota mínima. Hay valor si el punto queda a la derecha."""
    priced = data.guide[data.guide["mejor_cuota"].notna() & data.guide["apostable"]].copy()
    if priced.empty:
        return None
    priced["etiqueta"] = [f"{_short(h)}–{_short(a)}: {selection_label(s, 'local', 'visitante').lower()}"
                          for h, a, s in zip(priced.home, priced.away, priced.selection)]
    priced = priced.sort_values("mejor_cuota")
    y = np.arange(len(priced))
    height = 0.3 * len(priced) + 1.6
    fig, ax = plt.subplots(figsize=(10, height))
    ax.hlines(y, priced["cuota_minima"], priced["mejor_cuota"], color=GRID, linewidth=2)
    ax.scatter(priced["cuota_minima"], y, marker="|", s=220, color=SERIES[7], linewidths=2.5, label="Cuota mínima para apostar")
    colors = np.where(priced["hay_valor"], SERIES[2], SERIES[0])
    ax.scatter(priced["mejor_cuota"], y, s=60, color=colors, zorder=3, edgecolor=SURFACE, linewidth=1.5,
               label="Mejor cuota observada (verde = hay valor)")
    ax.set_yticks(y, priced["etiqueta"], fontsize=8)
    ax.set_xscale("log")
    ticks = [t for t in (1.2, 1.5, 2, 2.5, 3, 4, 5, 6) if t <= max(priced[["cuota_minima", "mejor_cuota"]].max()) * 1.1]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Cuota decimal (escala logarítmica)")
    ax.set_title("Cuota mínima frente a la mejor cuota del mercado")
    ax.grid(axis="y", visible=False)
    _legend_below(ax, 2, height)
    fig.tight_layout()
    return fig


def plot_risk(data: JornadaData):
    slate = data.slate
    if slate.empty:
        return None
    scenarios = [("p_final", "Si acierta la probabilidad final"), ("p_mercado", "Si acierta el mercado")]
    sims = [portfolio.simulate_profits(slate, col) * 100 for col, _ in scenarios]
    lo, hi = -slate["stake"].sum() * 100, (slate["stake"] * (slate["mejor_cuota"] - 1)).sum() * 100
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.hist(sims, bins=np.linspace(lo, hi, 40), color=[SERIES[0], SERIES[3]], rwidth=0.9,
            label=[f"{label} (media {s.mean():+.2f}%, pierde en el {(s < 0).mean():.0%})" for (_, label), s in zip(scenarios, sims)])
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Resultado de la jornada (% del bankroll)")
    ax.set_ylabel("Simulaciones")
    ax.set_title("Riesgo de la jornada (20.000 simulaciones)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- ejecución del notebook

TEMPLATE = Path("notebooks/informe_jornada.ipynb")
PARAM_ENV = {"bankroll": "INFORME_BANKROLL", "top": "INFORME_TOP", "days": "INFORME_DAYS",
             "model_weight": "INFORME_MODEL_WEIGHT", "home": "INFORME_HOME", "away": "INFORME_AWAY"}


def run_report_notebook(
    out_dir: Path, params: dict[str, object], template: Path = TEMPLATE, prefix: str = "informe_jornada",
) -> Path:
    """Ejecuta el notebook `template` con `params` y guarda una copia con fecha en `out_dir`."""
    try:
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
    except ImportError as exc:
        raise RuntimeError("Faltan las dependencias del notebook: usa `uv run --group notebook futbol-ml report`.") from exc
    env = {PARAM_ENV[k]: str(v) for k, v in params.items() if v is not None}
    previous = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        nb = nbformat.read(template, as_version=4)
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(template.parent)}})
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}_{pd.Timestamp.now(tz='America/Bogota'):%Y-%m-%d}.ipynb"
    nbformat.write(nb, path)
    return path
