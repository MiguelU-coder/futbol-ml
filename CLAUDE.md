# futbol-ml

Modelo de partidos de la Liga BetPlay (Poisson/XGBoost con Elo y forma) y herramientas de apuestas (mercados, EV, Kelly, informe de jornada). Detalles en README.md.

## Preparar el entorno (sesión nueva o en la nube)

```bash
uv sync --group notebook
uv run futbol-ml ingest --league colombia --seasons 2023 2024 2025 2026   # TheSportsDB, sin clave (~5 min)
uv run futbol-ml import-data      # data/teams.csv, stadiums.csv, matches.csv
uv run --group fbref futbol-ml espn-stats --seasons 2023 2024 2025 2026   # tiros y xG por partido (ESPN, sin clave, ~15 min)
uv run futbol-ml train
uv sync --group notebook --group fbref && uv run futbol-ml fbref-stats --seasons 2023 2024 2025 2026   # tarjetas (FBref, abre un navegador)
```

`data/futbol.db`, la caché y `artifacts/` no están en git: se regeneran con los comandos de arriba. Las fotos de cuotas (`odds_snapshots`) solo existen en el equipo de casa, donde las guarda un temporizador cada 2 horas.

Claves (variables de entorno o `.env`, nunca en el repo): `SHARPAPI_KEY` (cuotas), `SPORTAPI_KEY`, `API_FOOTBALL_KEY` (Champions). Sin ellas funciona todo lo de la Liga BetPlay salvo `odds-snapshot`.

## Convenciones

- Código y textos en español; tests con `uv run pytest` (deben pasar todos).
- Las variables de partido se calculan en orden cronológico sin mirar el futuro (`features/matches.py`); cualquier variable nueva debe respetarlo y validarse con `futbol-ml backtest`.
- Los notebooks se regeneran con `jupyter nbconvert --execute --inplace`.
