"""Línea de comandos: futbol-ml <comando>."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv

from futbol_ml import config, evaluation, storage
from futbol_ml.api_client import ApiFootballClient, ApiFootballError
from futbol_ml.config import (DEFAULT_SOURCE, LEAGUES, SOURCE_LEAGUES, MatchModelConfig, PlayerModelConfig,
                              get_api_key, resolve_league)
from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.features.players import build_player_features
from futbol_ml.features.teams import team_table
from futbol_ml.features.venues import add_venue_features
from futbol_ml.backtest import summarize, walk_forward
from futbol_ml.betting import StakeConfig, evaluate_bets, fair_probabilities, parse_odds
from futbol_ml.markets import market_probabilities, top_scores
from futbol_ml.reference import load_reference, normalize
from futbol_ml.ingest import fetch_fixtures, fetch_players, teams_in
from futbol_ml.models import match_model, player_model
from futbol_ml.synthetic import synthetic_matches, synthetic_players
from futbol_ml import jornada, portfolio, report, sharpapi
from futbol_ml.thesportsdb import TheSportsDBClient, TheSportsDBError, fetch_season

log = logging.getLogger("futbol_ml")


def _model_file(name: str):
    return config.ARTIFACTS_DIR / f"{name}_model.joblib"


def _print_metrics(title: str, metrics: dict[str, float]) -> None:
    print(f"\n{title}")
    for name, value in metrics.items():
        print(f"  {name:<28} {value:.4f}" if not name.startswith("n_") else f"  {name:<28} {int(value)}")


def cmd_leagues(args: argparse.Namespace) -> None:
    client = ApiFootballClient(get_api_key())
    payload = client.get("leagues", {"country": args.country})
    for item in payload.get("response", []):
        seasons = [s["year"] for s in item.get("seasons", [])]
        print(f"{item['league']['id']:>5}  {item['league']['name']:<35} temporadas {min(seasons)}-{max(seasons)}")


def _ingest_thesportsdb(args: argparse.Namespace) -> None:
    if args.with_players:
        raise ValueError("TheSportsDB no se usa para jugadores; quita --with-players.")
    client = TheSportsDBClient()
    league_id = resolve_league(args.league, "thesportsdb")
    for season in args.seasons:
        matches = fetch_season(client, league_id, season)
        stored = storage.replace_league_season(matches, storage.MATCHES_TABLE)
        played = int(matches["home_goals"].notna().sum())
        print(f"Liga {league_id} {season} (TheSportsDB): {stored} partidos, {played} jugados, {stored - played} pendientes")


def cmd_ingest(args: argparse.Namespace) -> None:
    source = args.source or DEFAULT_SOURCE.get(args.league.lower(), "apifootball")
    if source == "thesportsdb":
        _ingest_thesportsdb(args)
        return
    client = ApiFootballClient(get_api_key())
    league_id = resolve_league(args.league, "apifootball")
    for season in args.seasons:
        matches = fetch_fixtures(client, league_id, season)
        print(f"Liga {league_id} {season}: {storage.replace_league_season(matches, storage.MATCHES_TABLE)} partidos")
        if args.with_players:
            team_ids = teams_in(matches)
            print(f"Liga {league_id} {season}: descargando jugadores de {len(team_ids)} equipos (~{len(team_ids)}-{2 * len(team_ids)} peticiones)")
            players = fetch_players(client, league_id, season, team_ids)
            print(f"Liga {league_id} {season}: {storage.replace_league_season(players, storage.PLAYERS_TABLE)} registros de jugadores")


def cmd_demo(args: argparse.Namespace) -> None:
    seasons = list(range(2021, 2026))
    for league_id in LEAGUES.values():
        storage.replace_league_season(synthetic_matches(league_id, seasons), storage.MATCHES_TABLE)
        storage.replace_league_season(synthetic_players(league_id, seasons), storage.PLAYERS_TABLE)
    print(f"Datos sintéticos guardados en {config.DB_PATH} (ligas {list(LEAGUES.values())}, temporadas {seasons})")


def _match_features() -> pd.DataFrame:
    return add_venue_features(build_match_features(storage.load_matches()), storage.load_reference())


def cmd_import_data(args: argparse.Namespace) -> None:
    matches = storage.load_matches()
    league_id = resolve_league(args.league)
    reference = load_reference(Path(args.dir), matches[matches["league_id"] == league_id])
    counts = storage.save_reference(reference)
    print(f"Importados desde {args.dir}: {counts['stadiums']} estadios, {counts['team_venues']} equipos, "
          f"{counts['match_venues']} partidos con su estadio")


def cmd_train(args: argparse.Namespace) -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.target in ("matches", "all"):
        cfg = MatchModelConfig(half_life_days=args.half_life)
        model, metrics = match_model.train_and_evaluate(_match_features(), cfg, kind=args.model)
        joblib.dump(model, _model_file("match"))
        _print_metrics(f"Modelo de partidos [{args.model}] (corte temporal 80/20, menor log_loss/brier es mejor)", metrics)
        if cfg.dixon_coles:
            print(f"  rho Dixon-Coles (con todos los partidos): {model.rho:+.4f}")
    if args.target in ("players", "all"):
        model, metrics = player_model.train_and_evaluate(build_player_features(storage.load_players()))
        joblib.dump(model, _model_file("player"))
        _print_metrics("Modelo de jugadores (G+A por 90 de la próxima temporada)", metrics)


def cmd_backtest(args: argparse.Namespace) -> None:
    features = _match_features()
    if args.league:
        features = features[features["league_id"] == resolve_league(args.league)]
    print(f"Walk-forward mes a mes con {args.models} (reentrena cada mes; puede tardar un poco)...")
    half_lives = (None, *args.half_life)
    preds = walk_forward(features, tuple(args.models), start=args.start, half_lives=half_lives,
                         groups=tuple(args.groups))
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS_DIR / "backtest.csv"
    preds.to_csv(out, index=False)
    print("\nTotal (menor log_loss/brier es mejor; 'base' = frecuencia histórica)")
    print(summarize(preds).round(4).to_string())
    print("\nPor temporada")
    print(summarize(preds, by="season").round(4).to_string())
    print(f"\nPredicciones fuera de muestra guardadas en {out}")
    print("\nCONCLUSIONES (intervalos del 95 % con bootstrap por meses; detalle y gráficas en "
          "notebooks/evaluacion_modelo.ipynb)")
    for note in evaluation.recommendations(evaluation.per_match_scores(preds)):
        print(" -", note.replace("**", "").replace("`", ""))


def _explain_side(model: match_model.MatchModel, row: pd.DataFrame, side: str, top: int) -> None:
    contrib = model.contributions(row, side).iloc[0]
    base = contrib.pop("base")
    shown = contrib[contrib.abs().sort_values(ascending=False).index[:top]]
    label = "local" if side == "home" else "visitante"
    print(f"\nGoles esperados del {label}: {np.exp(base + contrib.sum()):.2f} (punto de partida {np.exp(base):.2f})")
    for name, value in shown.items():
        raw = row[name].iloc[0] if name in row else float("nan")
        print(f"  {name:<22} = {raw:>8.2f}  ->  x{np.exp(value):.2f}")


def cmd_explain(args: argparse.Namespace) -> None:
    model: match_model.MatchModel = joblib.load(_model_file("match"))
    features = _match_features()
    if args.home and args.away:
        row = _find_fixture(_upcoming(features, args.league), args.home, args.away).to_frame().T.infer_objects()
        print(f"{row.home_name.iloc[0]} vs {row.away_name.iloc[0]}  [modelo {model.kind}]")
        print("Cada variable multiplica los goles esperados (x1.10 = +10 %).")
        for side in ("home", "away"):
            _explain_side(model, row, side, args.top)
        return
    played = features[is_finished(features)]
    importance = pd.DataFrame({
        side: model.contributions(played, side).drop(columns="base").abs().mean() for side in ("home", "away")
    })
    importance = importance.assign(total=importance.sum(axis=1)).sort_values("total", ascending=False)
    print(f"Importancia global [modelo {model.kind}]: |SHAP| medio sobre {len(played)} partidos (escala log de goles)")
    print(importance.head(args.top).round(4).to_string())


def _upcoming(features: pd.DataFrame, league: str | None) -> pd.DataFrame:
    return jornada.upcoming_matches(features, resolve_league(league) if league else None)


def cmd_predict(args: argparse.Namespace) -> None:
    model: match_model.MatchModel = joblib.load(_model_file("match"))
    upcoming = _upcoming(_match_features(), args.league).head(args.limit)
    if upcoming.empty:
        print("No hay partidos pendientes en la base de datos.")
        return
    preds = model.predict(upcoming)
    lambdas = list(zip(preds["xg_home"], preds["xg_away"], preds["rho"]))
    markets = [market_probabilities(h, a, rho) for h, a, rho in lambdas]
    extra = pd.DataFrame({
        "o2.5": [m["O2.5"] for m in markets],
        "btts": [m["BTTS"] for m in markets],
        "marcador": [top_scores(h, a, 1, rho)[0][0] for h, a, rho in lambdas],
    }, index=preds.index)
    table = pd.concat([upcoming[["date", "home_name", "away_name"]], preds.drop(columns="rho"), extra], axis=1)
    print(table.assign(date=table["date"].dt.strftime("%Y-%m-%d")).round(3).to_string(index=False))


def _find_fixture(upcoming: pd.DataFrame, home: str, away: str) -> pd.Series:
    """Busca el próximo partido cuyo local y visitante contengan los textos dados (sin tildes)."""
    hits = upcoming[
        upcoming["home_name"].map(normalize).str.contains(normalize(home), regex=False)
        & upcoming["away_name"].map(normalize).str.contains(normalize(away), regex=False)
    ]
    if hits.empty:
        options = "\n".join(f"  {r.home_name} vs {r.away_name}" for r in upcoming.head(20).itertuples())
        raise ValueError(f"No encuentro un partido pendiente '{home}' vs '{away}'. Próximos:\n{options}")
    return hits.iloc[0]


def cmd_value(args: argparse.Namespace) -> None:
    model: match_model.MatchModel = joblib.load(_model_file("match"))
    fixture = _find_fixture(_upcoming(_match_features(), args.league), args.home, args.away)
    pred = model.predict(fixture.to_frame().T.infer_objects()).iloc[0]
    probs = market_probabilities(pred["xg_home"], pred["xg_away"], pred["rho"])
    odds = parse_odds(args.odds)
    cfg = StakeConfig(kelly_fraction=args.kelly, max_stake=args.max_stake / 100, min_edge=args.min_ev / 100)
    bets = evaluate_bets(probs, odds, cfg, args.bankroll)

    print(f"{fixture.home_name} vs {fixture.away_name} — {fixture.date:%Y-%m-%d %H:%M} UTC")
    print(f"Goles esperados: {pred.xg_home:.2f} - {pred.xg_away:.2f}   "
          f"Marcadores más probables: {', '.join(f'{s} ({p:.0%})' for s, p in top_scores(pred.xg_home, pred.xg_away, 3, pred.rho))}")
    _, margins = fair_probabilities(odds)
    for group, margin in margins.items():
        print(f"Margen de la casa en {group}: {margin:.1%}")
    pct = {"p_modelo": "{:.1%}", "p_implicita": "{:.1%}", "p_justa": "{:.1%}", "ev": "{:+.1%}"}
    shown = bets.assign(**{col: bets[col].map(lambda v, f=fmt: "—" if pd.isna(v) else f.format(v)) for col, fmt in pct.items()})
    print()
    print(shown.round({"cuota_justa_modelo": 2, "stake_%": 2}).to_string(index=False))
    value_bets = bets[bets["stake_%"] > 0]
    print()
    if value_bets.empty:
        print("Ninguna selección tiene valor esperado positivo según el modelo: no apostar.")
    else:
        print(f"Con valor según el modelo: {', '.join(value_bets['seleccion'])}. "
              "Recuerda: el EV solo es real si el modelo está bien calibrado; compruébalo con un backtest.")


def cmd_teams(args: argparse.Namespace) -> None:
    league_id = resolve_league(args.league)
    matches = storage.load_matches()
    matches = matches[matches["league_id"] == league_id]
    if matches.empty:
        print(f"No hay partidos de la liga {league_id}. Ejecuta `futbol-ml ingest --league {args.league} --seasons ...`.")
        return
    prefix = {"apertura": "Apertura", "finalizacion": "Finalización"}.get(args.torneo or "")
    table = team_table(matches, args.season, round_prefix=prefix)
    if args.sort == "elo":
        table = table.sort_values("elo", ascending=False)
    season = args.season or int(matches["season"].max())
    torneo = f" {prefix}" if prefix else ""
    print(f"Liga {league_id} — temporada {season}{torneo} (forma: últimos 5, el más reciente a la derecha)\n")
    print(table.to_string(index=True))


SELECTION_LABELS = {
    "X": "Empate", "BTTS": "Ambos marcan", "NOBTTS": "No marcan ambos",
    **{f"O{l}": f"Más de {l} goles" for l in (0.5, 1.5, 2.5, 3.5, 4.5)},
    **{f"U{l}": f"Menos de {l} goles" for l in (0.5, 1.5, 2.5, 3.5, 4.5)},
}


def _selection_label(selection: str, home: str, away: str) -> str:
    return {"1": f"Gana {home}", "2": f"Gana {away}"}.get(selection, SELECTION_LABELS.get(selection, selection))


def _portfolio_config(args: argparse.Namespace) -> portfolio.PortfolioConfig:
    return portfolio.PortfolioConfig(
        model_weight=args.model_weight, kelly_fraction=args.kelly, max_stake=args.max_stake / 100,
        max_exposure=args.max_exposure / 100, min_ev=args.min_ev / 100, max_odds=args.max_odds,
    )


def cmd_report(args: argparse.Namespace) -> None:
    params = {"bankroll": args.bankroll, "top": args.top, "days": args.days, "model_weight": args.model_weight,
              "home": args.home, "away": args.away}
    path = report.run_report_notebook(Path(args.out), params)
    print(f"Informe ejecutado y guardado en {path}")


def cmd_match_report(args: argparse.Namespace) -> None:
    params = {"bankroll": args.bankroll, "model_weight": args.model_weight, "home": args.home, "away": args.away}
    prefix = f"partido_{normalize(args.home).replace(' ', '-')}_{normalize(args.away).replace(' ', '-')}"
    path = report.run_report_notebook(Path(args.out), params, Path("notebooks/analisis_partido.ipynb"), prefix)
    print(f"Análisis del partido ejecutado y guardado en {path}")


def cmd_slate(args: argparse.Namespace) -> None:
    cfg = _portfolio_config(args)
    model: match_model.MatchModel = joblib.load(_model_file("match"))
    matches = storage.load_matches()
    league_id = resolve_league(args.league)
    if not (args.home or args.away) and args.top > 0:
        best = jornada.top_elo(matches, league_id, args.top)
        print(f"Top {args.top} por Elo: " + ", ".join(f"{r.equipo} ({r.elo:.0f})" for r in best.itertuples()))
    games = jornada.select_matches(_match_features(), matches, league_id, args.days, args.top, args.home, args.away)
    if games.empty:
        print("No hay partidos pendientes que cumplan el filtro.")
        return
    preds, candidates = jornada.build_candidates(model, games, jornada.latest_odds(), cfg)

    # 1) Predicción de cada partido (probabilidad final: modelo + mercado si hay cuotas).
    wide = candidates.pivot_table(index="fixture_id", columns="selection", values="p_final")
    has_odds = candidates.groupby("fixture_id")["p_mercado"].apply(lambda s: s.notna().any())
    summary = preds.set_index("fixture_id").assign(
        fecha=lambda d: d["date"].dt.strftime("%m-%d %H:%M"),
        elo=lambda d: d["home_elo"].round().astype(int).astype(str) + "-" + d["away_elo"].round().astype(int).astype(str),
        p1=wide["1"], pX=wide["X"], p2=wide["2"], o25=wide["O2.5"], btts=wide["BTTS"],
        marcador=[top_scores(h, a, 1, rho)[0][0] for h, a, rho in zip(preds["xg_home"], preds["xg_away"], preds["rho"])],
        cuotas=has_odds.map({True: "sí", False: "no"}),
    )
    print(f"\nPREDICCIONES (probabilidad final = {cfg.model_weight:.0%} modelo + {1 - cfg.model_weight:.0%} mercado "
          "cuando hay cuotas; si no, solo modelo)")
    cols = ["fecha", "home_name", "away_name", "elo", "p1", "pX", "p2", "o25", "btts", "marcador", "cuotas"]
    print(summary[cols].rename(columns={"home_name": "local", "away_name": "visitante"}).round(2).to_string(index=False))

    # 2) Cartera de apuestas.
    slate = portfolio.build_slate(candidates, cfg)
    print(f"\nAPUESTAS CON VALOR (EV ≥ {cfg.min_ev:.0%}, cuota ≤ {cfg.max_odds}, ¼ Kelly = {cfg.kelly_fraction}, "
          f"tope {cfg.max_stake:.0%}/apuesta y {cfg.max_exposure:.0%}/jornada)")
    if slate.empty:
        print("Ninguna. No apostar también es una decisión: sin ventaja, el margen de la casa hace perder a la larga.")
        return
    table = slate.assign(
        apuesta=[_selection_label(s, h, a) for s, h, a in zip(slate["selection"], slate["home"], slate["away"])],
        cuota_minima=portfolio.min_odds(slate["p_final"], cfg.min_ev),
        stake_pct=slate["stake"] * 100,
    )
    cols = ["partido", "apuesta", "p_modelo", "p_mercado", "p_final", "mejor_cuota", "cuota_minima", "ev", "ev_si_mercado", "stake_pct"]
    if args.bankroll:
        table = table.assign(stake_dinero=(table["stake"] * args.bankroll).round(0))
        cols.append("stake_dinero")
    print(table[cols].round(3).to_string(index=False))

    # 3) Riesgo de la jornada.
    print(f"\nRIESGO DE LA JORNADA ({len(slate)} apuestas, exposición {slate['stake'].sum():.1%} del bankroll)")
    for name, column in (("si acierta la probabilidad final", "p_final"), ("si acierta el mercado", "p_mercado")):
        sim = portfolio.simulate(slate, column)
        money = (lambda v: f" ({v * args.bankroll:+,.0f})") if args.bankroll else (lambda v: "")
        print(f"  {name:<34} ganancia esperada {sim['ganancia_esperada']:+.2%}{money(sim['ganancia_esperada'])}  "
              f"P(perder) {sim['p_perder']:.0%}  rango 90% [{sim['p5']:+.1%}, {sim['p95']:+.1%}]  "
              f"peor caso {sim['peor']:+.1%}")
    print("\nLas cuotas de referencia son de DraftKings/FanDuel. En tu casa de apuestas, juega solo si su cuota "
          "es ≥ cuota_minima.")


def cmd_odds_snapshot(args: argparse.Namespace) -> None:
    slug = sharpapi.LEAGUES.get(args.league.lower(), args.league)
    odds = sharpapi.fetch_odds(sharpapi.SharpAPIClient(), slug)
    if odds.empty:
        print(f"SharpAPI no devolvió cuotas prepartido para {slug}.")
        return
    matches = storage.load_matches()
    linked, unknown = sharpapi.link_fixtures(odds, matches[matches["league_id"] == resolve_league(args.league)])
    new_rows = storage.save_odds(linked)
    events = linked.drop_duplicates("event_id")
    print(f"{slug}: {len(linked)} cuotas de {sharpapi.match_key(events).nunique()} partidos "
          f"({', '.join(sorted(linked['sportsbook'].unique()))}); {new_rows} filas nuevas guardadas")
    if unknown:
        print(f"Equipos sin reconocer (añádelos a TEAM_ALIASES en sharpapi.py): {unknown}")
    missing = events["fixture_id"].isna().sum()
    if missing:
        print(f"{missing} partidos sin enlazar con la base de datos (¿falta `ingest` reciente?)")

    # Nombres de la base de datos (cada casa escribe los equipos a su manera).
    names = matches.set_index("fixture_id")[["home_name", "away_name"]]
    main = linked[linked["selection"].isin(["1", "X", "2", "O2.5", "U2.5"])].assign(
        partido=lambda d: sharpapi.match_key(d),
        home_team=lambda d: d["fixture_id"].map(names["home_name"]).fillna(d["home_team"]),
        away_team=lambda d: d["fixture_id"].map(names["away_name"]).fillna(d["away_team"]),
    )
    first_start = main.groupby("partido")["event_start"].transform("min")
    best = main.assign(event_start=first_start).pivot_table(
        index=["event_start", "home_team", "away_team"], columns="selection", values="odds", aggfunc="max")
    best = best.reindex(columns=[c for c in ["1", "X", "2", "O2.5", "U2.5"] if c in best.columns])
    print("\nMejor cuota disponible por selección:")
    print(best.reset_index().assign(event_start=lambda d: d["event_start"].dt.strftime("%m-%d %H:%M"))
          .to_string(index=False))


def cmd_fbref_stats(args: argparse.Namespace) -> None:
    from futbol_ml import fbref

    league_id = LEAGUES["colombia"]
    matches = storage.load_matches()
    matches = matches[matches["league_id"] == league_id]
    print("Descargando de FBref: se abre un navegador; si aparece un CAPTCHA, resuélvelo.")
    stats = fbref.link_teams(fbref.tidy_team_seasons(fbref.fetch_team_seasons(args.seasons)), matches, league_id)
    for season, rows in stats.groupby("season"):
        stored = storage.replace_league_season(rows, storage.TEAM_STATS_TABLE)
        print(f"Liga {league_id} {season} (FBref): {stored} equipos, "
              f"{int(rows['amarillas'].sum())} amarillas y {int(rows['rojas'].sum())} rojas")


def cmd_espn_stats(args: argparse.Namespace) -> None:
    from futbol_ml import espn
    from futbol_ml.models import xg_model

    league_id = LEAGUES["colombia"]
    matches = storage.load_matches()
    matches = matches[matches["league_id"] == league_id]
    for season in args.seasons:
        print(f"Descargando {season} de ESPN (lo ya descargado sale de la caché)...")
        espn_matches, shots = espn.tidy_season(espn.fetch_season(season), season)
        linked = espn.link_fixtures(espn_matches, matches)
        storage.replace_league_season(linked, storage.MATCH_STATS_TABLE)
        storage.replace_league_season(shots.assign(league_id=league_id), storage.SHOTS_TABLE)
        print(f"  {len(espn_matches)} partidos en ESPN, {len(linked)} enlazados, {len(shots)} tiros")

    # El xG se recalcula con todos los tiros guardados: cada temporada, con un modelo de las anteriores.
    shots = storage.load_table(storage.SHOTS_TABLE)
    shots = shots.assign(xg=xg_model.shot_xg(shots))
    stats = xg_model.add_match_xg(storage.load_table(storage.MATCH_STATS_TABLE), shots)
    storage.replace_table(shots, storage.SHOTS_TABLE)
    storage.replace_table(stats, storage.MATCH_STATS_TABLE)
    by_season = shots.groupby("season").agg(tiros=("xg", "size"), goles=("goal", "sum"), xg=("xg", "sum"))
    print("\nGoles de tiro (sin autogoles) frente a xG por temporada:")
    print(by_season.round(1).to_string())


def cmd_drop_league(args: argparse.Namespace) -> None:
    print(f"Liga {args.league}: {storage.delete_league(args.league)} filas borradas")


def cmd_players(args: argparse.Namespace) -> None:
    model: player_model.PlayerModel = joblib.load(_model_file("player"))
    features = build_player_features(storage.load_players())
    if args.league:
        features = features[features["league_id"] == resolve_league(args.league)]
    if args.position:
        features = features[features["position"] == args.position]
    ranking = player_model.project_players(model, features, PlayerModelConfig().min_minutes)
    print(ranking.head(args.limit).round(3).to_string(index=False))


def _add_jornada_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--league", default="colombia")
    p.add_argument("--top", type=int, default=6, help="Partidos con algún equipo del top N en Elo (0 = todos)")
    p.add_argument("--days", type=int, default=7, help="Horizonte en días")
    p.add_argument("--home", help="Partido concreto: parte del nombre del local")
    p.add_argument("--away", help="Partido concreto: parte del nombre del visitante")
    p.add_argument("--bankroll", type=float, help="Para mostrar stakes y resultados en dinero")
    p.add_argument("--model-weight", type=float, default=0.3, help="Peso del modelo frente al mercado (0.3)")
    p.add_argument("--kelly", type=float, default=0.25)
    p.add_argument("--max-stake", type=float, default=3.0, help="Tope por apuesta, %% del bankroll (3)")
    p.add_argument("--max-exposure", type=float, default=10.0, help="Tope de la jornada, %% del bankroll (10)")
    p.add_argument("--min-ev", type=float, default=3.0, help="EV mínimo en %% (3)")
    p.add_argument("--max-odds", type=float, default=6.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="futbol-ml", description="ML para rendimiento de equipos y partidos de fútbol")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("leagues", help="Lista las ligas de un país en API-Football (para verificar IDs)")
    p.add_argument("--country", default="Colombia")
    p.set_defaults(func=cmd_leagues)

    p = sub.add_parser("ingest", help="Descarga partidos desde TheSportsDB o API-Football")
    p.add_argument("--league", required=True, help=f"Alias {sorted(LEAGUES)} o ID numérico de la fuente")
    p.add_argument("--source", choices=sorted(SOURCE_LEAGUES),
                   help=f"Por defecto: {DEFAULT_SOURCE} (y apifootball para IDs numéricos)")
    p.add_argument("--seasons", required=True, type=int, nargs="+")
    p.add_argument("--with-players", action="store_true",
                   help="También jugadores (en pausa: ~20-80 peticiones por temporada y el plan gratuito los recorta)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("demo", help="Carga datos sintéticos para probar el pipeline sin API key")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("train", help="Entrena y evalúa los modelos")
    p.add_argument("--target", choices=["matches", "players", "all"], default="matches")
    p.add_argument("--model", choices=match_model.MODEL_KINDS, default=match_model.DEFAULT_KIND,
                   help=f"Modelo de partidos (por defecto {match_model.DEFAULT_KIND})")
    p.add_argument("--half-life", type=float, default=None,
                   help="Peso por recencia: días en que un partido pasa a contar la mitad (por defecto, sin peso)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("backtest", help="Walk-forward mes a mes: compara modelos fuera de muestra")
    p.add_argument("--models", nargs="+", choices=match_model.MODEL_KINDS, default=list(match_model.MODEL_KINDS))
    p.add_argument("--start", help="Primer mes a evaluar, p. ej. 2024-07 (por defecto tras 300 partidos)")
    p.add_argument("--half-life", type=float, nargs="*", default=[],
                   help="Vidas medias (días) del peso por recencia a comparar, p. ej. 180 365")
    p.add_argument("--groups", nargs="*", default=[], choices=sorted(match_model.FEATURE_GROUPS),
                   help="Grupos de variables a probar: quita los que el modelo usa y añade los apagados "
                        "(p. ej. xg altitud descanso)")
    p.add_argument("--league")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("explain", help="Explica el modelo con valores SHAP (global o de un partido)")
    p.add_argument("--home", help="Con --away: explica ese partido pendiente")
    p.add_argument("--away")
    p.add_argument("--league")
    p.add_argument("--top", type=int, default=8)
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("predict", help="Probabilidades 1X2, más de 2.5 goles, ambos marcan y marcador probable")
    p.add_argument("--league")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("value", help="Compara el modelo con las cuotas de un partido: EV y stake (Kelly)",
                       description="Selecciones: 1 X 2 1X X2 12 BTTS NOBTTS O0.5..O4.5 U0.5..U4.5 (cuotas decimales)")
    p.add_argument("--home", required=True, help="Parte del nombre del local, p. ej. nacional")
    p.add_argument("--away", required=True, help="Parte del nombre del visitante")
    p.add_argument("--odds", required=True, nargs="+", metavar="SEL=CUOTA", help="p. ej. 1=1.45 X=4.20 2=7.50 O2.5=1.90")
    p.add_argument("--league")
    p.add_argument("--bankroll", type=float, help="Si lo das, muestra el stake en dinero")
    p.add_argument("--kelly", type=float, default=0.25, help="Fracción de Kelly (por defecto 0.25)")
    p.add_argument("--max-stake", type=float, default=5.0, help="Tope por apuesta en %% del bankroll (5)")
    p.add_argument("--min-ev", type=float, default=0.0, help="EV mínimo en %% para apostar (0)")
    p.set_defaults(func=cmd_value)

    p = sub.add_parser("teams", help="Tabla de rendimiento por equipo: puntos, goles, forma y Elo")
    p.add_argument("--league", default="colombia")
    p.add_argument("--season", type=int, help="Por defecto, la más reciente cargada")
    p.add_argument("--sort", choices=["pts", "elo"], default="pts")
    p.add_argument("--torneo", choices=["apertura", "finalizacion"], help="Solo un torneo del año")
    p.set_defaults(func=cmd_teams)

    p = sub.add_parser("import-data", help="Importa teams.csv, stadiums.csv y matches.csv propios")
    p.add_argument("--dir", default="data", help="Carpeta con los CSV (separador ';')")
    p.add_argument("--league", default="colombia", help="Liga con la que se enlazan los equipos")
    p.set_defaults(func=cmd_import_data)

    p = sub.add_parser("slate", help="Jornada: predicciones de los equipos top Elo, cartera de apuestas y riesgo")
    _add_jornada_args(p)
    p.set_defaults(func=cmd_slate)

    p = sub.add_parser("report", help="Informe (notebook) de la jornada: qué apostar, cuánto, dónde y cuotas mínimas")
    _add_jornada_args(p)
    p.add_argument("--out", default="reports", help="Carpeta de salida (reports)")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("match-report", help="Notebook de un partido: gráficas y por qué de cada apuesta sugerida")
    p.add_argument("--home", required=True, help="Parte del nombre del local")
    p.add_argument("--away", required=True, help="Parte del nombre del visitante")
    p.add_argument("--bankroll", type=float, help="Para mostrar stakes en dinero")
    p.add_argument("--model-weight", type=float, default=0.3, help="Peso del modelo frente al mercado (0.3)")
    p.add_argument("--out", default="reports")
    p.set_defaults(func=cmd_match_report)

    p = sub.add_parser("odds-snapshot", help="Guarda una foto de las cuotas prepartido de SharpAPI")
    p.add_argument("--league", default="colombia", help=f"Alias {sorted(sharpapi.LEAGUES)} o slug de SharpAPI")
    p.set_defaults(func=cmd_odds_snapshot)

    p = sub.add_parser("fbref-stats", help="Tarjetas y faltas por equipo y temporada desde FBref (Liga BetPlay)")
    p.add_argument("--seasons", required=True, type=int, nargs="+")
    p.set_defaults(func=cmd_fbref_stats)

    p = sub.add_parser("espn-stats", help="Tiros, córners y xG por partido desde ESPN (Liga BetPlay, vía soccerdata)")
    p.add_argument("--seasons", required=True, type=int, nargs="+")
    p.set_defaults(func=cmd_espn_stats)

    p = sub.add_parser("drop-league", help="Borra de la base de datos todos los datos de una liga")
    p.add_argument("--league", required=True, type=int, help="ID numérico, p. ej. 239 (Colombia en API-Football)")
    p.set_defaults(func=cmd_drop_league)

    p = sub.add_parser("players", help="Ranking de jugadores por G+A/90 proyectado")
    p.add_argument("--league")
    p.add_argument("--position", choices=["Goalkeeper", "Defender", "Midfielder", "Attacker"])
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_players)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Lee .env desde el directorio actual hacia arriba; las variables ya definidas tienen prioridad.
    load_dotenv(find_dotenv(usecwd=True))
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ApiFootballError, TheSportsDBError, sharpapi.SharpAPIError, FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("Cancelado. Lo ya descargado queda en caché y no vuelve a gastar cuota.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
