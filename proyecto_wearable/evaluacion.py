"""Métricas de la rodilla derecha por ciclo: con / sin exoesqueleto, y barridos de sensibilidad."""

from __future__ import annotations

import numpy as np
import pandas as pd

from control import ASISTENCIA
from dinamica import ResultadoID

VENTANA = (
    0.115,
    0.378,
)  # fracción del ciclo con asistencia (pull-up), requisitos finales (~0.34 s)


def ventana_idx(a: int, b: int, ventana: tuple[float, float] = VENTANA) -> slice:
    return slice(a + int(ventana[0] * (b - a)), a + int(ventana[1] * (b - a)))


def normalizar(
    y: np.ndarray, ciclos: list[tuple[int, int]], n: int = 101, discreto: bool = False
) -> np.ndarray:
    """Cada ciclo (contacto a contacto) remuestreado a n puntos en 0-100 % -> matriz (ciclos, n).

    Con `discreto` (p. ej. el estado de la FSM) se toma la muestra más cercana en vez de interpolar.
    """
    filas = []
    for a, b in ciclos:
        if discreto:
            filas.append(
                y[a + np.round(np.linspace(0, 1, n) * (b - a - 1)).astype(int)]
            )
        else:
            filas.append(
                np.interp(np.linspace(0, 1, n), np.linspace(0, 1, b - a), y[a:b])
            )
    return np.array(filas)


def tabla_biomimetica(
    r: ResultadoID, ciclos: list[tuple[int, int]], theta_off: float = 20.0, n: int = 21
) -> np.ndarray:
    """Momento extensor medio (0-1) en función del avance de la extensión, x = (θ_on - θ)/(θ_on - θ_off)."""
    curvas = []
    for a, b in ciclos:
        v = ventana_idx(a, b)
        th, m = np.rad2deg(r.theta[v]), -r.tau_rodilla[v]
        x = (th[0] - th) / (th[0] - theta_off)
        orden = np.argsort(x)
        curvas.append(np.interp(np.linspace(0, 1, n), x[orden], m[orden]))
    c = np.clip(np.mean(curvas, axis=0), 0, None)
    c[0] = c[-1] = 0.0
    return c / c.max()


def metricas(
    r: ResultadoID,
    tau_exo: np.ndarray,
    ciclos: list[tuple[int, int]],
    fs: float,
    estado: np.ndarray | None = None,
) -> dict[str, float]:
    """Promedio por ciclo. Momento extensor = -τ (convención del modelo: + = flexión)."""
    tau_bio = r.tau_rodilla - tau_exo
    p_bio, p_exo = tau_bio * r.dtheta, tau_exo * r.dtheta
    filas = []
    for a, b in ciclos:
        c, v = slice(a, b), ventana_idx(a, b)
        apoyo = r.apoyo_r[c]
        bal = ~apoyo
        f = {
            "M_ext_bio_pico [Nm]": np.max(-tau_bio[v]),
            "M_ext_bio_min_ventana [Nm]": np.min(-tau_bio[v]),
            "W+_bio_ventana [J]": np.clip(p_bio[v], 0, None).sum() / fs,
            "W+_bio_apoyo [J]": np.clip(p_bio[c][apoyo], 0, None).sum() / fs,
            "tau_bio_rms_balanceo [Nm]": np.sqrt(np.mean(tau_bio[c][bal] ** 2)),
            "M_flex_cadera_pico_balanceo [Nm]": np.max(r.tau_cadera[c][bal]),
            "tau_exo_pico [Nm]": np.max(np.abs(tau_exo[v])),
            "P_exo_pico [W]": np.max(p_exo[c]),
            "W+_exo [J]": np.clip(p_exo[c], 0, None).sum() / fs,
            "W-_exo [J]": np.clip(p_exo[c], None, 0).sum() / fs,
            "tau_exo_rms_balanceo [Nm]": np.sqrt(np.mean(tau_exo[c][bal] ** 2)),
        }
        if estado is not None:
            on = np.where(estado[c] == ASISTENCIA)[0]
            f["asistencia_inicio [%]"] = 100 * on[0] / (b - a) if len(on) else np.nan
            f["asistencia_fin [%]"] = 100 * on[-1] / (b - a) if len(on) else np.nan
        filas.append(f)
    return pd.DataFrame(filas).mean().to_dict()


def comparar(condiciones: dict[str, dict[str, float]], referencia: str) -> pd.DataFrame:
    """Tabla de métricas por condición con el cambio porcentual frente a la referencia."""
    df = pd.DataFrame(condiciones)
    for c in df.columns:
        if c != referencia:
            df[f"{c} vs {referencia} [%]"] = (
                100 * (df[c] - df[referencia]) / df[referencia].abs().replace(0, np.nan)
            )
    return df
