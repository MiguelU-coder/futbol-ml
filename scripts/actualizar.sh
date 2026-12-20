#!/usr/bin/env bash
# Tareas programadas de futbol-ml (las ejecutan los temporizadores de systemd).
#   actualizar.sh cuotas   -> guarda una foto de las cuotas de SharpAPI
#   actualizar.sh diario   -> resultados nuevos, reentrenar, informe de la jornada y notebook
set -euo pipefail

cd "$(dirname "$0")/.."
UV="${UV:-$HOME/.local/bin/uv}"

case "${1:-}" in
  cuotas)
    "$UV" run futbol-ml odds-snapshot
    ;;
  diario)
    "$UV" run futbol-ml ingest --league colombia --seasons "$(date +%Y)"
    # Tiros y xG de los partidos nuevos (sin navegador). Si ESPN falla, se entrena con lo que ya había.
    "$UV" run --group fbref futbol-ml espn-stats --seasons "$(date +%Y)" || echo "espn-stats falló; sigo" >&2
    "$UV" run futbol-ml train   # Poisson, sin Dixon-Coles ni peso por recencia (config.py, backtest 2026-11)
    "$UV" run --group notebook futbol-ml report
    "$UV" run --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/analisis_liga_betplay.ipynb
    ;;
  *)
    echo "Uso: $0 {cuotas|diario}" >&2
    exit 2
    ;;
esac
