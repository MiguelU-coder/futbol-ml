# futbol-ml

Modelos de machine learning para el rendimiento de equipos y partidos de la Liga BetPlay (Primera A de Colombia) y la Champions League.

| Fuente | Liga | Clave | Notas |
|---|---|---|---|
| [TheSportsDB](https://www.thesportsdb.com/league/4497) | Liga BetPlay (ID 4497) | Gratuita `123`, sin registro (`THESPORTSDB_KEY` para la de pago) | Se descarga fecha por fecha: unas 20 peticiones por temporada, 30 por minuto. Separa Apertura y Finalización por semestre. |
| [API-Football](https://www.api-football.com/) | Champions (ID 2) | `API_FOOTBALL_KEY` | El plan gratuito no trae 2025–2026. |
| [ESPN](https://www.espn.com/soccer/league/_/name/col.1) vía [soccerdata](https://soccerdata.readthedocs.io/) | Liga BetPlay (`col.1`) | Sin clave | Tiros, tiros a puerta, córners, posesión y el relato de Opta tiro a tiro (para el xG). ~2400 peticiones para 2023–2026, en caché. |
| [FBref](https://fbref.com/) vía soccerdata | Liga BetPlay | Sin clave | Tarjetas y faltas por temporada. Sin xG para Colombia. Abre un navegador por el CAPTCHA. |

## Instalación

```bash
uv sync
cp .env.example .env   # pon tu API_FOOTBALL_KEY (se carga sola al ejecutar futbol-ml)
```

## Uso

```bash
# 1. Probar todo sin API key (datos sintéticos)
uv run futbol-ml demo

# 1b. Datos reales (con la clave en .env o en la variable API_FOOTBALL_KEY)
uv run futbol-ml leagues --country Colombia          # verifica el ID de la Liga BetPlay
uv run futbol-ml ingest --league colombia --seasons 2023 2024 2025 2026   # TheSportsDB
uv run futbol-ml ingest --league champions --seasons 2023                  # API-Football

# 1c. Datos propios de estadios (teams.csv, stadiums.csv, matches.csv en data/, separador ';')
uv run futbol-ml import-data

# 1d. Tarjetas y faltas por equipo desde FBref (gratis; para el notebook de análisis).
#     FBref bloquea a los bots: se abre un Chromium y, si sale un CAPTCHA, hay que resolverlo.
uv sync --group fbref
uv run futbol-ml fbref-stats --seasons 2023 2024 2025 2026

# 1e. Tiros y xG por partido desde ESPN (gratis, sin navegador; ~15 min la primera vez, luego caché)
uv run --group fbref futbol-ml espn-stats --seasons 2023 2024 2025 2026

# 2. Entrenar y evaluar
uv run futbol-ml train

# 3. Usar
uv run futbol-ml teams --league colombia               # tabla: puntos, goles, forma y Elo
uv run futbol-ml teams --league colombia --sort elo    # ordenada por nivel (Elo)
uv run futbol-ml teams --league colombia --torneo finalizacion
uv run futbol-ml predict --league colombia             # probabilidades 1X2 de partidos pendientes
```

## Modelos, backtest y explicaciones

Las variables se calculan recorriendo los partidos en orden cronológico: antes de cada partido se toma una foto del estado de los equipos (Elo, forma de los últimos 5, forma como local/visitante, estadio) y después se actualiza con el resultado. El Elo vuelve un 20 % hacia 1500 al empezar cada temporada y los ascendidos arrancan en 1420.

```bash
uv run futbol-ml train --model poisson   # por defecto; o --model xgb (XGBoost)
uv run futbol-ml backtest                # walk-forward mes a mes: base vs poisson vs xgb
uv run futbol-ml explain                 # importancia global (SHAP)
uv run futbol-ml explain --home nacional --away pereira   # por qué predice eso en un partido
```

Backtest walk-forward, Liga BetPlay 2023–2026 (1317 partidos fuera de muestra, log loss): referencia 1.068, **Poisson 1.023**, XGBoost 1.030. Sin diferencia clara entre los dos; Poisson sigue por defecto.

### xG (goles esperados)

FBref no tiene xG de la liga colombiana (y desde 2026 tampoco las estadísticas avanzadas de Opta para ninguna liga), así que el xG se calcula aquí. `espn-stats` baja de ESPN, con el lector de soccerdata, el relato de Opta de cada partido: cada tiro dice desde dónde se hizo ("from the centre of the box"), con qué ("header") y cómo llegó ("with a cross", "following a fast break", penalti, tiro libre). Una regresión logística (`models/xg_model.py`) convierte esos atributos en la probabilidad de gol del tiro, y el xG de un equipo en un partido es la suma de sus tiros.

- **Sin mirar el futuro:** los tiros de cada temporada se valoran con un modelo entrenado solo con las temporadas anteriores (2023, la primera, usa sus propios tiros).
- **Calidad:** fuera de muestra (2024–2026, ~31 000 tiros) separa goles de fallos con un AUC de 0.80, en línea con los modelos de xG públicos que usan zonas. El total de xG por temporada queda cerca de los goles (2024: 927 frente a 905; 2025: 984 frente a 1000). En 2026 se queda corto (853 frente a 919): la liga marca más que en años anteriores.
- **En el modelo de partidos:** la forma (goles a favor/en contra de los últimos 5) mezcla goles y xG a partes iguales (`MatchModelConfig.xg_form_weight = 0.5`). Frente a la forma solo con goles mejora todas las métricas (1X2 −0.0017, más/menos 2.5 −0.0010, marcador −0.0003; −0.003 y −0.004 en 2025 y 2026, las temporadas con más historia), aunque ninguna diferencia sale del azar con 1317 partidos. Se adoptó porque todas van en la misma dirección y no añade variables.
- **Lo que no funcionó** (apagado en `exclude_features`, se puede volver a probar): las medias de xG y de tiros a puerta como variables aparte (empeoran más/menos 2.5 y el marcador exacto, también si se expresan relativas a la media de la liga), los días de descanso y la altitud del estadio (sin efecto distinguible: el Elo y la ventaja de local ya la recogen).

```bash
uv run futbol-ml backtest --models poisson --groups xg descanso altitud   # prueba a añadir o quitar cada grupo
```

Grupos: `elo`, `forma`, `xg`, `descanso`, `estadio`, `altitud`, `liga`. Los que el modelo usa se prueban quitándolos (`poisson-forma`) y los apagados, añadiéndolos (`poisson+xg`); las conclusiones del backtest dicen si cada uno aporta. Las estadísticas de ESPN (tiros, córners, tarjetas por partido) quedan en las tablas `match_stats` y `shots` para futuros mercados (córners).

**Dixon-Coles.** Los goles de los dos equipos no son del todo independientes: suele haber más 0-0 y 1-1 (y menos 1-0/0-1) de lo que da el producto de dos Poisson. Al entrenar se estima un parámetro ρ que corrige esos cuatro marcadores (`train` lo muestra; ρ < 0 = más empates bajos) y se aplica a todos los mercados. Está **desactivada por defecto** (`MatchModelConfig(dixon_coles=True)` para usarla). El backtest muestra cada modelo con los mismos goles esperados sin corrección (`poisson`) y con ella (`poisson+dc`), y además del log loss 1X2 da `ll_o2.5` (más/menos 2.5) y `ll_marcador` (marcador exacto), los mercados donde más se nota. Con los datos reales (1313 partidos, 2023–2026) empeora el marcador exacto (+0.0038 de log loss, IC 95 % +0.0002 a +0.0080) y no mejora el 1X2: la Liga BetPlay tiene *menos* 0-0 de lo que da Poisson (9.8 % frente a 10.7 %) y ρ < 0 los sube todavía más. En 2025–2026 ayuda un poco, pero sin salir del azar; conviene repetir la comparación al sumar temporadas.

**Peso por recencia.** `--half-life 365` hace que un partido de hace un año cuente la mitad que uno de hoy (las plantillas cambian cada torneo). El backtest lo compara con `--half-life 180 365` (variantes `+t180d`, `+t365d`) y `train --half-life 365` lo usa en el modelo final si compensa. Con los datos de 2023–2026 no compensa: 365 días empeora el log loss 1X2 en +0.0031 (IC +0.0011 a +0.0050) y 180 días, el doble; por eso el modelo final no usa peso por recencia.

### Evaluación con estadística firme

`backtest` termina con **conclusiones en palabras** (qué modelo usar, si cada añadido mejora de verdad, sesgos de calibración). El detalle con gráficas está en [`notebooks/evaluacion_modelo.ipynb`](notebooks/evaluacion_modelo.ipynb):

- Log loss, **RPS** (la métrica estándar en fútbol), más/menos 2.5 y marcador exacto, cada una con **intervalo del 95 %** (bootstrap remuestreando meses enteros).
- **Comparaciones pareadas** partido a partido: una mejora solo cuenta si todo su intervalo queda del lado bueno.
- Ventaja acumulada en el tiempo, **calibración** 1X2 y más de 2.5 goles con intervalos de Wilson, y marcadores bajos frente a Dixon-Coles.

```bash
uv run futbol-ml backtest --models poisson --half-life 365
uv run jupyter nbconvert --execute --inplace notebooks/evaluacion_modelo.ipynb
```

## Apuestas: mercados y valor esperado

`predict` muestra, además del 1X2, la probabilidad de más de 2.5 goles (`o2.5`), de que ambos marquen (`btts`) y el marcador más probable. `value` compara el modelo con las cuotas de un partido:

```bash
uv run futbol-ml value --home nacional --away pereira \
    --odds 1=1.40 X=4.50 2=8.00 O2.5=1.85 U2.5=1.95 BTTS=2.10 NOBTTS=1.70 --bankroll 500000
```

Selecciones: `1 X 2 1X X2 12 BTTS NOBTTS O0.5…O4.5 U0.5…U4.5`, con cuotas decimales. Para cada una muestra la probabilidad del modelo, la implícita en la cuota, la "justa" (sin el margen de la casa, si das todas las cuotas del mercado), el EV y el stake con Kelly fraccional (`--kelly 0.25`, tope `--max-stake 5` % del bankroll).

**Cautela:** el EV solo es real si el modelo está bien calibrado. Una diferencia grande con el mercado suele ser un error del modelo (no conoce bajas, rotaciones ni motivación). Hasta tener un backtest con cuotas históricas, úsalo como referencia, no como señal para apostar.

## Jornada: predicción + optimización financiera

```bash
uv run futbol-ml slate --bankroll 500000                         # partidos del top 6 en Elo, próximos 7 días
uv run futbol-ml slate --home nacional --away pereira            # un partido concreto
uv run futbol-ml slate --top 0 --days 3                          # todos los partidos de los próximos 3 días
```

1. **Predicción:** probabilidad final = `--model-weight` (0.3) × modelo + el resto × mercado sin margen (últimas cuotas de `odds-snapshot`). Sin cuotas, solo el modelo.
2. **Cartera:** una apuesta por partido (la de mayor EV), solo si EV ≥ 3 % y cuota ≤ 6; stake con ¼ de Kelly, tope 3 % por apuesta y 10 % por jornada. Muestra la **cuota mínima**: en tu casa de apuestas, juega solo si su cuota es igual o mayor.
3. **Riesgo:** simulación Monte Carlo de la jornada (ganancia esperada, probabilidad de perder, rango del 90 %, peor caso) suponiendo que acierta la probabilidad final y, como contraste, que acierta el mercado.

El peso del modelo (0.3) es provisional: hay que fijarlo con un backtest contra cuotas de cierre. Si en "si acierta el mercado" la ganancia esperada es negativa, la ventaja depende por completo de que el modelo sepa más que las casas.

## Informe de jornada (notebook)

```bash
uv run --group notebook futbol-ml report --bankroll 500000     # guarda reports/informe_jornada_AAAA-MM-DD.ipynb
uv run --group notebook jupyter lab notebooks/informe_jornada.ipynb   # abrirlo y cambiar parámetros
```

Recomendación de la jornada (apostar o no), qué apostar y cuánto, guía de cuotas justas/mínimas/máximas por partido, gráficas de probabilidades, cuota mínima frente a mejor cuota y riesgo, y dónde apostar. Acepta las mismas opciones que `slate`. La actualización diaria lo genera solo.

La doble oportunidad (1X, X2, 12) toma su probabilidad de mercado del 1X2 sin margen (X2 = X + 2), así que se mezcla con el modelo como el resto de selecciones.

## Análisis de un partido (notebook)

```bash
uv run --group notebook futbol-ml match-report --home millonarios --away america --bankroll 500000
# guarda reports/partido_millonarios_america_AAAA-MM-DD.ipynb
```

Explica el porqué de cada apuesta del partido: veredicto, una frase por selección (apostar, a vigilar o descartar, y desde qué cuota), y gráficas de EV (solo modelo frente a mezcla), modelo frente a mercado en 1X2, aporte de cada variable a los goles esperados, matriz de marcadores, total de goles frente a la liga, movimiento de las cuotas, Elo y forma, cara a cara y tarjetas (FBref, con cuotas justas de más/menos amarillas).

## Guardar cuotas (SharpAPI)

```bash
uv run futbol-ml odds-snapshot     # necesita SHARPAPI_KEY en .env
```

Cada ejecución guarda una foto de las cuotas prepartido (1X2, más/menos goles, ambos marcan, doble oportunidad) en la tabla `odds_snapshots`, enlazada con los partidos de la base de datos. Cuesta 5 peticiones (el plan gratuito permite 12/minuto, con 60 s de retraso y solo DraftKings y FanDuel). Ejecutarlo seguido no duplica datos. La última foto antes del inicio de cada partido es la cuota de cierre (`sharpapi.closing_odds`), la que se usará para el backtest de apuestas y el CLV: conviene programarlo varias veces al día.

## Tareas programadas (systemd)

`scripts/actualizar.sh cuotas` guarda cuotas y `scripts/actualizar.sh diario` baja resultados, reentrena, genera el informe de la jornada y regenera el notebook de análisis. Para que se ejecuten solos (cuotas cada 2 horas, diario a las 7:30):

```bash
cp scripts/systemd/futbol-ml-* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now futbol-ml-cuotas.timer futbol-ml-diario.timer
systemctl --user list-timers 'futbol-ml-*'        # próximas ejecuciones
journalctl --user -u futbol-ml-cuotas -n 20       # qué pasó en la última
systemctl --user disable --now futbol-ml-cuotas.timer futbol-ml-diario.timer   # desactivar
```

## Notebook de análisis

[`notebooks/analisis_liga_betplay.ipynb`](notebooks/analisis_liga_betplay.ipynb) trae tabla del torneo, evolución del Elo, resultados por temporada, goles frente a Poisson, calibración del modelo, mapa de estadios, distancia de viaje y predicciones de los próximos partidos.

```bash
uv run --group notebook jupyter lab notebooks/
```

## Cómo funciona

| Módulo | Qué hace |
|---|---|
| `thesportsdb.py` | Cliente de TheSportsDB: fecha por fecha, reintento ante el límite de velocidad y caché solo de fechas cerradas (las que tienen partidos pendientes se vuelven a pedir). |
| `api_client.py` | Cliente con caché en disco (`data/cache/`) y pausa entre peticiones: repetir una ingesta no gasta cuota. |
| `ingest.py` | Convierte `/fixtures` y `/players` en tablas planas. |
| `storage.py` | SQLite en `data/futbol.db`. Volver a cargar una liga y temporada reemplaza sus datos. |
| `features/matches.py` | Elo (con ventaja de local y margen de goles) y forma de los últimos 5 partidos, calculados **solo con partidos anteriores**. |
| `models/match_model.py` | Dos regresiones de Poisson (goles del local y del visitante) que se convierten en P(local/empate/visitante), con la corrección de Dixon-Coles (ρ). Se evalúa con un corte temporal contra la frecuencia histórica. |
| `evaluation.py`, `evaluation_plots.py` | Intervalos de confianza, comparaciones pareadas, calibración, recomendaciones automáticas y sus gráficas. |
| `features/teams.py` | Tabla por equipo (PJ, G, E, P, GF, GC, DG, puntos, forma de los últimos 5) y Elo actual con toda la historia cargada. |
| `reference.py` | Importa tus CSV (Windows-1252, fechas de Excel), traduce los equipos a los de TheSportsDB (`TEAM_ALIASES`) y empareja cada partido con su estadio. |
| `features/venues.py` | Distancia de viaje de local y visitante, cancha neutral y capacidad del estadio. |
| `features/players.py` | Estadísticas por 90', suma de varios equipos en una misma temporada y pares temporada → siguiente. |
| `models/player_model.py` | Gradient boosting que proyecta goles + asistencias por 90 de la próxima temporada, ponderado por minutos. Se compara contra "repetirá lo de esta temporada". |

## Jugadores (en pausa)

El modelo de jugadores sigue en el código, pero no se usa por defecto: `ingest --with-players` y `train --target players`.
El plan gratuito solo deja leer 3 páginas de `/players` y las plantillas de la Liga BetPlay ocupan 4, así que los datos quedarían incompletos.

## Limitaciones conocidas

- **Cuota del plan gratuito**: 100 peticiones al día. `/players` va paginado (20 jugadores por página), así que una liga y temporada cuesta unas 15–40 peticiones. Usa `--skip-players` si solo necesitas partidos.
- El plan gratuito no da acceso a todas las temporadas. Revisa en tu panel cuáles tienes disponibles.
- El modelo de jugadores necesita **al menos dos temporadas consecutivas** de la misma liga.
- El Elo es global por equipo. Los equipos colombianos y los de Champions no se enfrentan, así que sus escalas no son comparables entre ligas.

## Tests

```bash
uv run pytest --cov=futbol_ml --cov-report=term-missing
```
