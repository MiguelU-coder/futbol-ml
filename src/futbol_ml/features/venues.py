"""Variables de estadio: distancia de viaje, cancha neutral, capacidad y altitud.

Si el dataset dice en qué estadio se jugó un partido, se usa ese; si no, el
estadio habitual del local. La "casa" de cada equipo es su estadio habitual
(más fiable que la ciudad del dataset, que tiene algún error).

La altitud pesa mucho en Colombia: Bogotá, Tunja y Pasto están a más de 2500 m y
Barranquilla o Santa Marta al nivel del mar. `away_altitude_gain_m` es cuánto
sube el visitante respecto a su casa (negativo si baja).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from futbol_ml.reference import ReferenceData, normalize

VENUE_COLUMNS = ["away_travel_km", "home_travel_km", "neutral_venue", "stadium_capacity"]
ALTITUDE_COLUMNS = ["venue_altitude_m", "away_altitude_gain_m"]
# Altitud aproximada (m sobre el nivel del mar) de las ciudades de stadiums.csv, normalizadas.
CITY_ALTITUDE_M = {
    "barrancabermeja": 75, "barranquilla": 18, "bogota": 2640, "bucaramanga": 959, "cali": 1000,
    "cucuta": 320, "envigado": 1575, "ibague": 1285, "itagui": 1550, "manizales": 2150,
    "medellin": 1495, "monteria": 18, "neiva": 442, "pasto": 2527, "pereira": 1411,
    "rionegro": 2125, "santa marta": 6, "tunja": 2782, "valledupar": 169, "villavicencio": 467,
}
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_venue_features(features: pd.DataFrame, reference: ReferenceData | None) -> pd.DataFrame:
    """Añade VENUE_COLUMNS y ALTITUDE_COLUMNS. Sin datos de referencia quedan vacías y el modelo las ignora."""
    if reference is None:
        return features.assign(**{col: np.nan for col in VENUE_COLUMNS + ALTITUDE_COLUMNS})

    stadiums = reference.stadiums.set_index("stadium_id")
    home_stadium = reference.team_venues.set_index("team_id")["home_stadium_id"]
    played_at = reference.match_venues.set_index("fixture_id")

    venue = features["fixture_id"].map(played_at["stadium_id"]).fillna(features["home_id"].map(home_stadium))
    neutral = features["fixture_id"].map(played_at["neutral"]).fillna(0)

    def coords(stadium_ids: pd.Series) -> tuple[pd.Series, pd.Series]:
        return stadium_ids.map(stadiums["latitude"]), stadium_ids.map(stadiums["longitude"])

    venue_lat, venue_lon = coords(venue)
    home_lat, home_lon = coords(features["home_id"].map(home_stadium))
    away_lat, away_lon = coords(features["away_id"].map(home_stadium))
    altitude = stadiums["city"].map(lambda city: CITY_ALTITUDE_M.get(normalize(city), np.nan)).astype(float)
    venue_altitude = venue.map(altitude)
    return features.assign(
        venue_altitude_m=venue_altitude,
        away_altitude_gain_m=venue_altitude - features["away_id"].map(home_stadium).map(altitude),
        away_travel_km=haversine_km(away_lat, away_lon, venue_lat, venue_lon),
        home_travel_km=haversine_km(home_lat, home_lon, venue_lat, venue_lon),
        neutral_venue=neutral.astype(float),
        stadium_capacity=venue.map(stadiums["capacity"]).astype(float),
    )
