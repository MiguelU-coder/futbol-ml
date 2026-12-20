"""Estadística para evaluar el modelo con firmeza: intervalos de confianza, comparaciones y calibración.

Un log loss de 1.025 frente a 1.028 no dice nada por sí solo: con ~1300 partidos
la diferencia puede ser suerte. Aquí cada métrica sale con su intervalo del 95 %
y cada comparación entre modelos con un veredicto en palabras.

- Bootstrap por meses: se remuestrean meses enteros (no partidos sueltos) porque
  los partidos del mismo mes comparten modelo y contexto; así el intervalo es
  honesto y no demasiado estrecho.
- Comparación pareada: los dos modelos predicen los mismos partidos, así que se
  mide la diferencia partido a partido, que es mucho más precisa que comparar
  dos medias por separado.
- Calibración: si el modelo dice 40 %, ¿pasa el 40 % de las veces? Con intervalo
  de Wilson para ver qué desvíos son reales y cuáles ruido.

Entrada: la tabla de `backtest.walk_forward` (una fila por partido y modelo).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from futbol_ml.models.match_model import OUTCOMES

N_BOOT = 2000
METRICS = {
    "log_loss": "log loss 1X2",
    "rps": "RPS 1X2",
    "ll_o25": "log loss más/menos 2.5",
    "ll_marcador": "log loss marcador exacto",
}
EPS = 1e-12


def per_match_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """Añade la puntuación de cada partido (menor es mejor) para cada métrica.

    - log_loss: −log P(resultado que salió).
    - rps (Ranked Probability Score): penaliza más fallar por dos casillas
      (dar ganador al local y que gane el visitante) que por una (empate). Es la
      métrica estándar en fútbol porque respeta el orden local < empate < visitante.
    - ll_o25 y ll_marcador: solo para modelos (la referencia "base" queda en NaN).
    """
    probs = preds[["p_home", "p_draw", "p_away"]].to_numpy(float)
    onehot = (preds["result"].to_numpy()[:, None] == np.array(OUTCOMES)[None, :]).astype(float)
    p_true = (probs * onehot).sum(axis=1)
    cum_gap = np.cumsum(probs, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    out = preds.assign(
        log_loss=-np.log(np.clip(p_true, EPS, None)),
        rps=(cum_gap**2).sum(axis=1) / 2,
    )
    if "p_over25" in preds:
        p = np.clip(preds["p_over25"].to_numpy(float), EPS, 1 - EPS)
        hit = preds["over25"].astype(float).to_numpy()
        out["ll_o25"] = -(hit * np.log(p) + (1 - hit) * np.log(1 - p))
        out["ll_marcador"] = -np.log(np.clip(preds["p_score"].to_numpy(float), EPS, None))
    return out


def _cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Medias bootstrap remuestreando grupos (meses) enteros con reemplazo."""
    frame = pd.DataFrame({"v": values, "c": clusters}).dropna()
    grouped = frame.groupby("c")["v"].agg(["sum", "count"])
    sums, counts = grouped["sum"].to_numpy(), grouped["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def metric_table(scored: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Media e intervalo del 95 % de cada métrica por modelo (una fila por modelo y métrica)."""
    rows = []
    for model, group in scored.groupby("model"):
        for metric in METRICS:
            if metric not in group or group[metric].isna().all():
                continue
            boots = _cluster_bootstrap(group[metric].to_numpy(), group["month"].to_numpy(), n_boot, seed)
            rows.append({"model": model, "metrica": metric, "valor": group[metric].mean(),
                         "ic_bajo": np.percentile(boots, 2.5), "ic_alto": np.percentile(boots, 97.5),
                         "partidos": int(group[metric].notna().sum())})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Comparison:
    """Resultado de comparar el modelo `candidate` contra `reference` en una métrica."""

    reference: str
    candidate: str
    metric: str
    diff: float          # media de (candidato − referencia); negativo = el candidato es mejor
    ci_low: float
    ci_high: float
    p_better: float      # fracción de remuestreos en que el candidato es mejor
    n: int

    @property
    def verdict(self) -> str:
        if self.ci_high < 0:
            return "mejor"
        if self.ci_low > 0:
            return "peor"
        return "sin diferencia clara"

    def sentence(self) -> str:
        what = METRICS.get(self.metric, self.metric)
        base = (f"{self.candidate} frente a {self.reference} en {what}: {self.diff:+.4f} "
                f"(IC 95 % {self.ci_low:+.4f} a {self.ci_high:+.4f}; mejor en el {self.p_better:.0%} de los remuestreos, "
                f"{self.n} partidos)")
        if self.verdict == "mejor":
            return f"{base}. **Mejora real**: el intervalo entero está por debajo de cero."
        if self.verdict == "peor":
            return f"{base}. **Empeora**: el intervalo entero está por encima de cero."
        return f"{base}. **No se distingue del azar** con estos datos."


def compare(scored: pd.DataFrame, reference: str, candidate: str, metric: str = "log_loss",
            n_boot: int = N_BOOT, seed: int = 0) -> Comparison:
    """Diferencia pareada partido a partido (candidato − referencia) con bootstrap por meses."""
    cols = ["fixture_id", "month", metric]
    pair = scored.loc[scored["model"] == reference, cols].merge(
        scored.loc[scored["model"] == candidate, ["fixture_id", metric]], on="fixture_id", suffixes=("_ref", "_cand"),
    ).dropna()
    if pair.empty:
        raise ValueError(f"No hay partidos comunes entre {reference!r} y {candidate!r} con {metric}.")
    diff = (pair[f"{metric}_cand"] - pair[f"{metric}_ref"]).to_numpy()
    boots = _cluster_bootstrap(diff, pair["month"].to_numpy(), n_boot, seed)
    return Comparison(reference, candidate, metric, float(diff.mean()), float(np.percentile(boots, 2.5)),
                      float(np.percentile(boots, 97.5)), float(np.mean(boots < 0)), len(pair))


def wilson_interval(hits: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de Wilson para una proporción (se porta bien con pocos casos o frecuencias extremas)."""
    hits, n = np.asarray(hits, float), np.asarray(n, float)
    p = np.divide(hits, n, out=np.zeros_like(hits), where=n > 0)
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def calibration_table(probs: pd.Series, hits: pd.Series, bins: int = 8, min_count: int = 15) -> pd.DataFrame:
    """Agrupa las predicciones por tramos de probabilidad y compara con la frecuencia real.

    Tramos por cuantiles (cada uno con parecido número de partidos); se descartan
    los que tengan menos de `min_count` casos. `fuera` marca los tramos cuyo
    intervalo de Wilson no contiene la probabilidad media predicha.
    """
    frame = pd.DataFrame({"p": probs.to_numpy(float), "hit": hits.astype(float).to_numpy()}).dropna()
    frame["tramo"] = pd.qcut(frame["p"], q=min(bins, frame["p"].nunique()), duplicates="drop")
    table = frame.groupby("tramo", observed=True).agg(predicha=("p", "mean"), real=("hit", "mean"),
                                                     aciertos=("hit", "sum"), partidos=("hit", "size"))
    table = table[table["partidos"] >= min_count].reset_index(drop=True)
    table["ic_bajo"], table["ic_alto"] = wilson_interval(table["aciertos"], table["partidos"])
    table["fuera"] = (table["predicha"] < table["ic_bajo"]) | (table["predicha"] > table["ic_alto"])
    return table


def calibration_gap(probs: pd.Series, hits: pd.Series) -> tuple[float, float, float]:
    """Sesgo global: (media predicha, frecuencia real, z) — |z| > 2 indica un sesgo sistemático."""
    p, h = probs.to_numpy(float), hits.astype(float).to_numpy()
    se = np.sqrt(np.sum(p * (1 - p))) / len(p)
    return float(p.mean()), float(h.mean()), float((h.mean() - p.mean()) / se) if se > 0 else 0.0


def recommendations(scored: pd.DataFrame, reference_model: str = "base", n_boot: int = N_BOOT) -> list[str]:
    """Conclusiones en palabras sencillas a partir del backtest: qué usar y de qué fiarse.

    1. Mejor modelo por log loss y si supera a la referencia de verdad.
    2. Si cada añadido (Dixon-Coles "+dc", peso por recencia "+tNNN", grupos de variables "-grupo") aporta.
    3. Sesgos de calibración en local, empate, visitante y más de 2.5 goles.
    """
    models = [m for m in scored["model"].unique() if m != reference_model]
    if not models:
        return ["El backtest no tiene modelos que evaluar."]
    means = scored[scored["model"].isin(models)].groupby("model")["log_loss"].mean().sort_values()
    best = means.index[0]
    notes = []

    vs_base = compare(scored, reference_model, best, "log_loss", n_boot)
    if vs_base.verdict == "mejor":
        notes.append(f"**Modelo recomendado: `{best}`.** Supera a la frecuencia histórica con confianza "
                     f"({vs_base.diff:+.4f} de log loss por partido, IC 95 % {vs_base.ci_low:+.4f} a {vs_base.ci_high:+.4f}).")
    else:
        notes.append(f"**Cuidado:** el mejor modelo (`{best}`) no supera con claridad a la frecuencia histórica "
                     f"({vs_base.sentence()}). Sus probabilidades no deberían usarse para apostar.")

    for plain, addon in addon_pairs(models):
        if addon.endswith("+dc"):
            label = f"La corrección de Dixon-Coles en `{plain}`"
        elif "+t" in addon:
            label = f"Dar más peso a lo reciente (vida media {addon.split('+t')[1].removesuffix('d')} días) en `{plain}`"
        else:
            group = plain.split("-", 1)[1] if "-" in plain else addon.split("+", 1)[1]
            label = f"Las variables de {group} (`{addon}` frente a `{plain}`)"
        notes.append(_addon_note(scored, plain, addon, label, n_boot))

    best_rows = scored[scored["model"] == best]
    checks = [("p_home", best_rows["result"] == "H", "victorias locales"),
              ("p_draw", best_rows["result"] == "D", "empates"),
              ("p_away", best_rows["result"] == "A", "victorias visitantes")]
    if "p_over25" in best_rows and best_rows["p_over25"].notna().all():
        checks.append(("p_over25", best_rows["over25"].astype(bool), "partidos con más de 2.5 goles"))
    biased = []
    for col, hits, label in checks:
        predicted, real, z = calibration_gap(best_rows[col], hits)
        if abs(z) > 2:
            direction = "subestima" if real > predicted else "sobreestima"
            biased.append(f"{direction} los {label} (predice {predicted:.1%}, ocurren {real:.1%})")
    if biased:
        notes.append(f"**Calibración:** `{best}` " + "; ".join(biased)
                     + ". Al apostar en esos mercados exige más margen (sube `--min-ev`) o evítalos.")
    else:
        notes.append(f"**Calibración:** `{best}` no muestra sesgos sistemáticos en 1X2"
                     + (" ni en más/menos 2.5" if len(checks) > 3 else "")
                     + ": sus probabilidades se pueden leer tal cual.")
    notes.append("**Recuerda:** batir a la frecuencia histórica no es batir a las casas. Antes de apostar en serio, "
                 "compara con las cuotas de cierre (CLV) cuando haya suficientes fotos de cuotas.")
    return notes


def addon_pairs(models) -> list[tuple[str, str]]:
    """Parejas (sin añadido, con añadido) presentes: "+dc", peso por recencia "+t<días>d"
    y grupos de variables ("<modelo>-<grupo>" sin el grupo, "<modelo>+<grupo>" con él)."""
    from futbol_ml.models.match_model import FEATURE_GROUPS

    models = set(models)
    pairs = []
    for model in sorted(models):
        if "-" in model and model.split("-", 1)[0] in models:
            pairs.append((model, model.split("-", 1)[0]))
            continue
        plain, _, group = model.partition("+")
        if group in FEATURE_GROUPS and plain in models:
            pairs.append((plain, model))
            continue
        if model.endswith("+dc") and model.removesuffix("+dc") in models:
            pairs.append((model.removesuffix("+dc"), model))
        if "+t" in model and model.split("+t")[0] in models:
            pairs.append((model.split("+t")[0], model))
    return pairs


def all_comparisons(scored: pd.DataFrame, reference_model: str = "base", n_boot: int = N_BOOT) -> list[Comparison]:
    """El mejor modelo contra la referencia y cada añadido contra su versión sin él."""
    models = [m for m in scored["model"].unique() if m != reference_model]
    best = scored[scored["model"].isin(models)].groupby("model")["log_loss"].mean().idxmin()
    out = [compare(scored, reference_model, best, "log_loss", n_boot)]
    for plain, addon in addon_pairs(models):
        out += [compare(scored, plain, addon, m, n_boot) for m in ("log_loss", "ll_marcador")
                if m in scored and scored.loc[scored["model"] == addon, m].notna().any()]
    return out


def _addon_note(scored: pd.DataFrame, plain: str, with_addon: str, label: str, n_boot: int) -> str:
    comparisons = [compare(scored, plain, with_addon, m, n_boot) for m in ("log_loss", "ll_marcador")
                   if m in scored and scored.loc[scored["model"] == with_addon, m].notna().any()]
    verdicts = {c.verdict for c in comparisons}
    detail = "; ".join(f"{METRICS[c.metric]} {c.diff:+.4f} (IC {c.ci_low:+.4f} a {c.ci_high:+.4f})" for c in comparisons)
    if verdicts == {"mejor"} or ("mejor" in verdicts and "peor" not in verdicts):
        action = "**mejora** → mantener"
    elif "peor" in verdicts:
        action = "**empeora** → quitar"
    else:
        action = "no cambia nada distinguible del azar → da igual; mantener lo más simple"
    return f"{label}: {action} ({detail})."
