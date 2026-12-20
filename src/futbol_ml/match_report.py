"""Análisis de un partido (notebook): por qué se sugiere o se descarta cada apuesta.

Este módulo calcula las tablas, los textos y las gráficas; el notebook
`notebooks/analisis_partido.ipynb` los muestra. `futbol-ml match-report` lo ejecuta
y guarda una copia con fecha en reports/. Reutiliza la lógica de `slate` y `report`.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import poisson

from futbol_ml import jornada, portfolio
from futbol_ml.betting import fair_probabilities, kelly_fraction
from futbol_ml.features.matches import is_finished
from futbol_ml.markets import score_matrix
from futbol_ml.models.match_model import MatchModel
from futbol_ml.report import GRID, INK_2, SERIES, SURFACE, selection_label

BET_SELECTIONS = ["1", "X", "2", "1X", "X2", "12", "O1.5", "U1.5", "O2.5", "U2.5", "O3.5", "U3.5", "BTTS", "NOBTTS"]
CARD_LINES = (3.5, 4.5, 5.5, 6.5, 7.5)
SHOWN_SCORES = 5  # la matriz de marcadores muestra 0..5 goles por equipo
WEEKDAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

# Nombre legible de cada variable del modelo (las que no están se muestran tal cual).
FEATURE_NAMES = {
    "elo_diff": "Diferencia de Elo", "home_elo": "Elo del local", "away_elo": "Elo del visitante",
    "home_gf_avg": "Goles a favor recientes del local", "home_ga_avg": "Goles en contra recientes del local",
    "away_gf_avg": "Goles a favor recientes del visitante", "away_ga_avg": "Goles en contra recientes del visitante",
    "home_points_avg": "Puntos recientes del local", "away_points_avg": "Puntos recientes del visitante",
    "home_points_home": "Puntos del local en casa", "away_points_away": "Puntos del visitante fuera",
    "away_travel_km": "Viaje del visitante (km)", "home_travel_km": "Viaje del local (km)",
    "neutral_venue": "Campo neutral", "stadium_capacity": "Aforo del estadio",
}


def kickoff_text(date: pd.Timestamp) -> str:
    """'miércoles 04/11/2026 20:30' en hora de Colombia (sin depender del idioma del sistema)."""
    local = date.tz_convert("America/Bogota")
    return f"{WEEKDAYS[local.weekday()]} {local:%d/%m/%Y %H:%M}"


def label(selection: str, home: str, away: str) -> str:
    extra = {f"{s}{line}": f"{'Más' if s == 'O' else 'Menos'} de {line} goles" for s in "OU" for line in (1.5, 3.5)}
    return extra.get(selection) or selection_label(selection, home, away)


# ---------------------------------------------------------------- datos

@dataclass(frozen=True)
class MatchData:
    game: pd.Series             # fila de variables del partido
    pred: pd.Series             # xg_home, xg_away, p_home, p_draw, p_away, rho
    bets: pd.DataFrame          # una fila por selección con cuota: probabilidades, EV y decisión
    odds_history: pd.DataFrame  # captured_at, selection, odds (todas las fotos del partido)
    finished: pd.DataFrame      # partidos jugados de la liga (para forma y cara a cara)
    team_stats: pd.DataFrame    # FBref de la temporada (puede estar vacío)
    contributions: dict[str, pd.Series]  # aporte de cada variable a log(goles esperados)

    @property
    def home(self) -> str:
        return self.game["home_name"]

    @property
    def away(self) -> str:
        return self.game["away_name"]


def bet_table(candidates: pd.DataFrame, cfg: portfolio.PortfolioConfig) -> pd.DataFrame:
    """Selecciones con cuota: EV con el modelo, con el mercado y con la mezcla, y si se apuesta."""
    bets = candidates[candidates["selection"].isin(BET_SELECTIONS) & candidates["mejor_cuota"].notna()].copy()
    bets["ev_modelo"] = bets["p_modelo"] * bets["mejor_cuota"] - 1
    bets["ev_final"] = bets["p_final"] * bets["mejor_cuota"] - 1
    bets["cuota_justa"] = 1 / bets["p_final"]
    bets["cuota_minima"] = portfolio.min_odds(bets["p_final"], cfg.min_ev)
    slate = portfolio.build_slate(candidates, cfg)
    chosen = set(slate["selection"])
    bets["apostar"] = bets["selection"].isin(chosen)
    stakes = dict(zip(slate["selection"], slate["stake"]))
    bets["stake"] = bets["selection"].map(stakes).fillna(0.0)
    bets["kelly_modelo"] = [cfg.kelly_fraction * kelly_fraction(p, o) for p, o in zip(bets["p_modelo"], bets["mejor_cuota"])]
    order = {s: i for i, s in enumerate(BET_SELECTIONS)}
    return bets.sort_values("selection", key=lambda s: s.map(order)).reset_index(drop=True)


def match_data(
    model: MatchModel, features: pd.DataFrame, matches: pd.DataFrame, odds: pd.DataFrame,
    team_stats: pd.DataFrame, league_id: int, home: str, away: str, cfg: portfolio.PortfolioConfig,
) -> MatchData:
    games = jornada.select_matches(features, matches, league_id, days=60, home=home, away=away)
    if games.empty:
        raise ValueError(f"No encuentro un partido pendiente '{home}' vs '{away}'.")
    game = games.iloc[[0]]
    fixture = int(game["fixture_id"].iloc[0])
    pre_kickoff = odds[(odds["fixture_id"] == fixture) & (odds["captured_at"] < odds["event_start"])] if len(odds) else odds
    latest = pre_kickoff.sort_values("captured_at").groupby(["sportsbook", "selection"]).tail(1) if len(odds) else odds
    preds, candidates = jornada.build_candidates(model, game, latest, cfg)
    season = int(game["season"].iloc[0])
    league = features[features["league_id"] == league_id]  # trae el Elo previo a cada partido
    stats = team_stats[(team_stats["league_id"] == league_id) & (team_stats["season"] == season)] if len(team_stats) else team_stats
    return MatchData(
        game=game.iloc[0], pred=preds.iloc[0], bets=bet_table(candidates, cfg),
        odds_history=pre_kickoff[["captured_at", "sportsbook", "selection", "odds"]] if len(odds) else pd.DataFrame(),
        finished=league[is_finished(league)].sort_values("date"), team_stats=stats,
        contributions={side: model.contributions(game, side).iloc[0] for side in ("home", "away")},
    )


# ---------------------------------------------------------------- tablas y textos

def _pct(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.1%}"


def bets_summary(data: MatchData, bankroll: float | None) -> pd.DataFrame:
    b = data.bets
    money = [f"{s:.1%}" + (f" · ${s * bankroll:,.0f}" if bankroll else "") if s > 0 else "—" for s in b["stake"]]
    return pd.DataFrame({
        "Apuesta": [label(s, data.home, data.away) for s in b["selection"]],
        "Cuota": b["mejor_cuota"].round(2),
        "Prob. modelo": b["p_modelo"].map(_pct), "Prob. mercado": b["p_mercado"].map(_pct),
        "Prob. final": b["p_final"].map(_pct),
        "Cuota mínima": b["cuota_minima"].round(2),
        "EV solo modelo": b["ev_modelo"].map(lambda v: f"{v:+.1%}"),
        "EV final": b["ev_final"].map(lambda v: f"{v:+.1%}"),
        "Decisión": np.where(b["apostar"], "APOSTAR", ""), "Stake": money,
    })


def explain_bet(row: pd.Series, data: MatchData, cfg: portfolio.PortfolioConfig) -> str:
    """Una frase que explica por qué se apuesta o no a esta selección."""
    name = label(row["selection"], data.home, data.away)
    head = f"**{name} @ {row['mejor_cuota']:.2f}**"
    gap = row["p_modelo"] - row["p_mercado"] if pd.notna(row["p_mercado"]) else np.nan
    view = ("" if pd.isna(gap) or abs(gap) < 0.02 else
            f" El modelo la ve {'más' if gap > 0 else 'menos'} probable que el mercado "
            f"({row['p_modelo']:.0%} frente a {row['p_mercado']:.0%}).")
    if row["apostar"]:
        return (f"✅ {head}: probabilidad final {row['p_final']:.1%}, cuota justa {row['cuota_justa']:.2f}; "
                f"la casa paga más, así que el EV es {row['ev_final']:+.1%}.{view} "
                f"Stake {row['stake']:.1%} del bankroll (¼ Kelly con tope). Apuesta solo si la cuota sigue en "
                f"{row['cuota_minima']:.2f} o más.")
    if row["mejor_cuota"] > cfg.max_odds:
        return f"❌ {head}: cuota por encima de {cfg.max_odds:g}; demasiada varianza y error de modelo."
    if row["ev_modelo"] >= cfg.min_ev:
        return (f"⚠️ {head}: **solo el modelo** ve valor ({row['ev_modelo']:+.1%}).{view} Al mezclarlo con el mercado "
                f"(peso del modelo {cfg.model_weight:.0%}) el EV queda en {row['ev_final']:+.1%}. Haría falta una cuota "
                f"de {row['cuota_minima']:.2f}. Es la apuesta a vigilar si sube la cuota, o una apuesta especulativa "
                f"pequeña (como mucho {row['kelly_modelo']:.1%} del bankroll) si confías en el modelo.")
    return (f"❌ {head}: EV final {row['ev_final']:+.1%}; ni el modelo ni el mercado la ven por encima de la cuota. "
            f"Haría falta {row['cuota_minima']:.2f}.")


def recent_form(data: MatchData, team: str, n: int = 6) -> pd.DataFrame:
    f = data.finished
    games = f[(f["home_name"] == team) | (f["away_name"] == team)].tail(n)
    is_home = games["home_name"] == team
    gf = np.where(is_home, games["home_goals"], games["away_goals"]).astype(int)
    ga = np.where(is_home, games["away_goals"], games["home_goals"]).astype(int)
    return pd.DataFrame({
        "Fecha": games["date"].dt.tz_convert("America/Bogota").dt.strftime("%d/%m/%Y").to_numpy(),
        "Rival": np.where(is_home, games["away_name"], games["home_name"]),
        "Campo": np.where(is_home, "casa", "fuera"),
        "Marcador": [f"{a}-{b}" for a, b in zip(gf, ga)],
        "Resultado": np.select([gf > ga, gf == ga], ["G", "E"], "P"),
    })


def head_to_head(data: MatchData, n: int = 8) -> pd.DataFrame:
    f = data.finished
    ids = {data.game["home_id"], data.game["away_id"]}
    games = f[f["home_id"].isin(ids) & f["away_id"].isin(ids)].tail(n)
    return pd.DataFrame({
        "Fecha": games["date"].dt.tz_convert("America/Bogota").dt.strftime("%d/%m/%Y").to_numpy(),
        "Partido": [f"{h} {int(hg)}-{int(ag)} {a}" for h, hg, ag, a in
                    zip(games["home_name"], games["home_goals"], games["away_goals"], games["away_name"])],
        "Goles": (games["home_goals"] + games["away_goals"]).astype(int).to_numpy(),
    })


def card_rates(data: MatchData) -> pd.DataFrame:
    """Amarillas, rojas y faltas por partido de cada equipo (FBref) y la media de la liga."""
    s = data.team_stats
    if s.empty:
        return pd.DataFrame()
    per_match = s.assign(amarillas_pp=s["amarillas"] / s["pj"], rojas_pp=s["rojas"] / s["pj"], faltas_pp=s["faltas"] / s["pj"])
    order = [data.game["home_id"], data.game["away_id"]]  # local primero: mismos colores que el resto
    teams = per_match.set_index("team_id").reindex(order).dropna(subset=["pj"]).reset_index()
    league = per_match[["amarillas_pp", "rojas_pp", "faltas_pp"]].mean().to_frame().T.assign(equipo="Media de la liga", pj=np.nan)
    return pd.concat([teams[["equipo", "pj", "amarillas_pp", "rojas_pp", "faltas_pp"]], league], ignore_index=True)


def card_lines(expected_yellows: float) -> pd.DataFrame:
    """Probabilidad y cuota justa de 'más de N amarillas' suponiendo un Poisson."""
    probs = [1 - poisson.cdf(int(line), expected_yellows) for line in CARD_LINES]
    return pd.DataFrame({"Línea": [f"Más de {line} amarillas" for line in CARD_LINES],
                         "Probabilidad": [f"{p:.0%}" for p in probs],
                         "Cuota justa": [round(1 / p, 2) for p in probs]})


# ---------------------------------------------------------------- gráficas

def plot_1x2(data: MatchData):
    """Modelo, mercado y mezcla para 1X2: muestra dónde discrepan."""
    rows = data.bets.set_index("selection").reindex(["1", "X", "2"])
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (col, name, color) in enumerate([("p_modelo", "Modelo", SERIES[0]), ("p_mercado", "Mercado sin margen", SERIES[3]),
                                            ("p_final", "Final (mezcla)", SERIES[2])]):
        bars = ax.bar(x + (i - 1) * 0.27, rows[col] * 100, 0.25, color=color, label=name)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK_2, padding=2)
    ax.set_xticks(x, [f"Gana {data.home}", "Empate", f"Gana {data.away}"])
    ax.set_ylabel("Probabilidad (%)")
    ax.set_ylim(0, rows[["p_modelo", "p_mercado", "p_final"]].max().max() * 135)
    ax.set_title("Resultado: qué dice el modelo y qué dice el mercado")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_scores(data: MatchData):
    """Matriz de marcadores del modelo (Poisson con los goles esperados)."""
    m = score_matrix(data.pred["xg_home"], data.pred["xg_away"], data.pred["rho"])[: SHOWN_SCORES + 1, : SHOWN_SCORES + 1] * 100
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(m, cmap="Blues")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if m[i, j] > m.max() * 0.6 else INK_2)
    ax.set_xlabel(f"Goles de {data.away}")
    ax.set_ylabel(f"Goles de {data.home}")
    ax.set_title(f"Marcadores (%) · goles esperados {data.pred['xg_home']:.2f} - {data.pred['xg_away']:.2f}")
    ax.grid(visible=False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="%")
    fig.tight_layout()
    return fig


def plot_total_goals(data: MatchData):
    """Distribución del total de goles con las líneas del mercado."""
    m = score_matrix(data.pred["xg_home"], data.pred["xg_away"], data.pred["rho"])
    totals = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    dist = pd.Series({k: m[totals == k].sum() * 100 for k in range(8)})
    league = data.finished[data.finished["season"] == data.game["season"]]
    real = (league["home_goals"] + league["away_goals"]).astype(int).clip(upper=7).value_counts(normalize=True).reindex(dist.index, fill_value=0) * 100
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(dist.index - 0.2, dist, 0.4, color=SERIES[0], label="Este partido (modelo)")
    ax.bar(dist.index + 0.2, real, 0.4, color=GRID, label=f"Liga {int(data.game['season'])} (real)")
    ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK_2, padding=2)
    for line in (1.5, 2.5, 3.5):
        ax.axvline(line, color=SERIES[7], linestyle="--", linewidth=1)
        ax.text(line + 0.05, dist.max() * 1.22, f"{line}", ha="left", fontsize=8, color=SERIES[7])
    ax.set_xticks(dist.index, [str(k) if k < 7 else "7+" for k in dist.index])
    ax.set_xlabel("Goles totales")
    ax.set_ylabel("% de partidos")
    ax.set_ylim(0, dist.max() * 1.3)
    ax.set_title("Total de goles y líneas de más/menos")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_ev(data: MatchData, cfg: portfolio.PortfolioConfig):
    """EV de cada selección: solo modelo frente a final. Se apuesta si el EV final pasa la línea."""
    b = data.bets.sort_values("ev_final")
    names = [f"{label(s, data.home, data.away)} @ {o:.2f}" for s, o in zip(b["selection"], b["mejor_cuota"])]
    y = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(9.5, 0.38 * len(b) + 1.5))
    ax.barh(y + 0.2, b["ev_modelo"] * 100, 0.38, color=SERIES[0], label="Solo modelo")
    ax.barh(y - 0.2, b["ev_final"] * 100, 0.38, color=np.where(b["apostar"], SERIES[2], SERIES[1]), label="Final (mezcla con el mercado)")
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.axvline(cfg.min_ev * 100, color=SERIES[2], linestyle="--", linewidth=1.2)
    ax.text(cfg.min_ev * 100, len(b) - 0.3, f" mínimo {cfg.min_ev:.0%}", color=SERIES[2], fontsize=8, va="bottom")
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("Valor esperado por cada 100 apostados")
    ax.set_title("¿Hay valor? EV de cada apuesta")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def odds_movement(history: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad sin margen de 1X2 y más de 2.5 en cada foto de cuotas (media entre casas)."""
    rows = []
    for (taken, book), grp in history.groupby(["captured_at", "sportsbook"]):
        fair, _ = fair_probabilities(dict(zip(grp["selection"], grp["odds"])))
        rows.append({"captured_at": taken, **{k: fair.get(k, np.nan) for k in ("1", "X", "2", "O2.5")}})
    return pd.DataFrame(rows).groupby("captured_at").mean() if rows else pd.DataFrame()


def plot_odds_movement(data: MatchData):
    moves = odds_movement(data.odds_history)
    if len(moves) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    times = moves.index.tz_convert("America/Bogota")
    for col, name, color in [("1", f"Gana {data.home}", SERIES[0]), ("X", "Empate", SERIES[3]),
                             ("2", f"Gana {data.away}", SERIES[1]), ("O2.5", "Más de 2.5", SERIES[6])]:
        ax.plot(times, moves[col] * 100, marker="o", markersize=3, color=color, label=name)
        ax.text(times[-1], moves[col].iloc[-1] * 100, f"  {moves[col].iloc[-1]:.1%}", va="center", fontsize=8, color=color)
    ax.set_ylabel("Probabilidad del mercado (%)")
    ax.set_title("Cómo se ha movido el mercado")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_contributions(data: MatchData, top: int = 6):
    """Qué variables suben o bajan los goles esperados de cada equipo (en % sobre la base)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, side, team in zip(axes, ("home", "away"), (data.home, data.away)):
        c = data.contributions[side].drop("base")
        c = c[c.abs().nlargest(top).index].sort_values()
        effect = (np.exp(c) - 1) * 100
        ax.barh([FEATURE_NAMES.get(k, k) for k in c.index], effect, color=np.where(effect > 0, SERIES[2], SERIES[1]), height=0.6)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_title(f"Goles de {team}: {data.pred['xg_' + side]:.2f}", fontsize=11)
        ax.set_xlabel("Efecto sobre los goles esperados (%)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("¿Por qué esos goles esperados? (aporte de cada variable)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_elo(data: MatchData, since_days: int = 400):
    f = data.finished[data.finished["date"] >= data.finished["date"].max() - pd.Timedelta(days=since_days)]
    fig, ax = plt.subplots(figsize=(9, 4))
    for side, team, color in (("home", data.home, SERIES[0]), ("away", data.away, SERIES[1])):
        tid = data.game[f"{side}_id"]
        series = pd.concat([
            f[f["home_id"] == tid][["date", "home_elo"]].set_axis(["date", "elo"], axis=1),
            f[f["away_id"] == tid][["date", "away_elo"]].set_axis(["date", "elo"], axis=1),
        ]).sort_values("date")
        ax.plot(series["date"].dt.tz_convert("America/Bogota"), series["elo"], color=color, label=team)
        ax.text(series["date"].iloc[-1].tz_convert("America/Bogota"), series["elo"].iloc[-1], f"  {data.game[f'{side}_elo']:.0f}",
                va="center", fontsize=9, color=color)
    ax.set_ylabel("Elo antes de cada partido")
    ax.set_title("Nivel (Elo) en el último año")
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cards(data: MatchData):
    rates = card_rates(data)
    if rates.empty:
        return None
    mu = rates["amarillas_pp"].iloc[:2].sum()
    fig, (ax, ax_dist) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
    colors = [SERIES[0], SERIES[1], GRID]
    bars = ax.barh(rates["equipo"], rates["amarillas_pp"], color=colors[: len(rates)], height=0.6)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, color=INK_2, padding=3)
    ax.set_xlabel("Amarillas por partido (FBref, temporada)")
    ax.set_title("Tarjetas de cada equipo", fontsize=11)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, rates["amarillas_pp"].max() * 1.3)
    k = np.arange(0, 14)
    probs = poisson.pmf(k, mu) * 100
    ax_dist.bar(k, probs, color=np.where(k > 4.5, SERIES[3], GRID), width=0.8)
    ax_dist.set_xlabel("Amarillas totales en el partido")
    ax_dist.set_ylabel("%")
    ax_dist.set_title(f"Reparto esperado (media {mu:.1f}; en color, más de 4.5)", fontsize=11)
    ax_dist.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig
