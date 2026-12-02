"""Prueba del exo con datos reales (Camargo et al. 2021): el controlador sobre 22 personas y 4 alturas de escalón.

Por cada ensayo se corre la FSM + actuador a 500 Hz sobre la rodilla derecha medida y se evalúa cada apoyo del
pie derecho con el momento medido (dinámica inversa con plataformas de fuerza en los escalones):
- detección: si la asistencia se activa en los apoyos de subida y si se activa donde no debe (bajada, plano);
- beneficio: momento extensor pico y trabajo positivo de la rodilla en el apoyo, con y sin exo.
El contacto del pie sale de los eventos de la marcha del dataset (equivale a una plantilla ideal).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter

import camargo
import control
import datos
import dinamica
from modelo import Exo, Sujeto, construir_modelo, fijar_masa_exo

ACTIVIDAD = {
    "stairascent": "subida",
    "walk-stairascent": "subida",
    "stairascent-walk": "llegada arriba",
    "stairdescent": "bajada",
    "walk-stairdescent": "bajada",
    "stairdescent-walk": "bajada",
    "idle": "plano y giros",
}


@dataclass
class Config:
    """Una condición de prueba: parámetros del controlador y de dónde lee el ángulo."""

    pc: control.ParamControl
    sensor: str = "ik"  # "ik": ángulo de la captura de movimiento (encoder ideal); "gon": goniómetro real
    asistir: bool = True


def senales(
    e: camargo.Ensayo, fs: float, sensor: str = "ik", fc_vel: float = 20.0
) -> dict[str, np.ndarray]:
    """Señales del ensayo a fs: ángulo y velocidad que lee el controlador, cinemática real, momento y apoyo.

    Con el goniómetro la velocidad se calcula como en el firmware: diferencia hacia atrás y Butterworth
    causal de 2.º orden a `fc_vel` Hz.
    """
    t, th = camargo.remuestrear(e.theta, e.t, fs)
    _, dth = camargo.remuestrear(np.gradient(e.theta, e.t), e.t, fs)
    s = {
        "t": t,
        "theta": th,
        "dtheta": dth,
        "ddtheta": np.gradient(dth, 1 / fs),
        "tau": np.interp(t, e.t, e.tau_rodilla),  # NaN donde no hay plataforma
        "apoyo": np.interp(t, e.t, e.apoyo.astype(float)) > 0.5,
        "actividad": np.array(
            [
                ACTIVIDAD.get(x, "otra")
                for x in e.etiqueta[np.clip(np.searchsorted(e.t, t), 0, len(e.t) - 1)]
            ]
        ),
    }
    if sensor == "gon":
        _, g = camargo.remuestrear(e.theta_gon, e.t, fs)
        b, a = butter(2, fc_vel / (fs / 2))
        s["theta_sensor"], s["dtheta_sensor"] = (
            g,
            lfilter(b, a, np.r_[0.0, np.diff(g)] * fs),
        )
    else:
        s["theta_sensor"], s["dtheta_sensor"] = th, dth
    return s


def apoyos(apoyo: np.ndarray) -> list[tuple[int, int, int]]:
    """(contacto, despegue, contacto siguiente) del pie: el apoyo y el balanceo que le sigue."""
    on = np.where(np.diff(apoyo.astype(int)) == 1)[0] + 1
    off = np.where(np.diff(apoyo.astype(int)) == -1)[0] + 1
    out = []
    for a, c in zip(on[:-1], on[1:]):
        b = off[(off > a) & (off < c)]
        if len(b):
            out.append((int(a), int(b[0]), int(c)))
    return out


def evaluar_ensayo(
    e: camargo.Ensayo, cfg: Config, pa: control.ParamActuador, fs: float = 500.0
) -> pd.DataFrame:
    """Una fila por apoyo del pie derecho: actividad, detección, torque del exo y efecto en la rodilla."""
    s = senales(e, fs, cfg.sensor)
    sim = control.simular_senales(
        s["theta_sensor"],
        s["dtheta_sensor"],
        s["ddtheta"],
        e.masa * 9.81 * s["apoyo"],
        fs,
        cfg.pc,
        pa,
        e.masa,
        cfg.asistir,
        w_real=s["dtheta"],
    )
    tau_bio = s["tau"] - sim.tau_exo
    filas = []
    for a, b, c in apoyos(s["apoyo"]):
        if not 0.25 < (b - a) / fs < 2.0:
            continue
        ap, asis = slice(a, b), sim.estado[a:b] == control.ASISTENCIA
        p_sin, p_con, p_exo = (
            s["tau"][ap] * s["dtheta"][ap],
            tau_bio[ap] * s["dtheta"][ap],
            sim.tau_exo[ap] * s["dtheta"][ap],
        )
        valido = np.isfinite(s["tau"][ap]).mean() > 0.98

        def w_pos(p):
            return np.nansum(np.clip(p, 0, None)) / fs / e.masa if valido else np.nan

        def pico(m):
            return np.nanmax(-m) / e.masa if valido else np.nan

        filas.append(
            {
                "sujeto": e.sujeto,
                "ensayo": e.nombre,
                "altura [cm]": round(100 * e.altura, 1),
                "masa [kg]": e.masa,
                "actividad": Counter(s["actividad"][ap]).most_common(1)[0][0],
                "apoyo [s]": (b - a) / fs,
                "rodilla al contacto [°]": np.rad2deg(s["theta_sensor"][a]),
                "momento válido": valido,
                "asistida": bool(asis.any()),
                "inicio [% apoyo]": 100 * np.argmax(asis) / (b - a)
                if asis.any()
                else np.nan,
                "tau_exo pico [Nm]": np.max(-sim.tau_exo[ap]),
                "W+ exo [J]": np.clip(p_exo, 0, None).sum() / fs,
                "W- exo [J]": np.clip(p_exo, None, 0).sum() / fs,
                "M_ext pico sin exo [Nm/kg]": pico(s["tau"][ap]),
                "M_ext pico con exo [Nm/kg]": pico(tau_bio[ap]),
                "W+ rodilla sin exo [J/kg]": w_pos(p_sin),
                "W+ rodilla con exo [J/kg]": w_pos(p_con),
                "resistencia en el balanceo [Nm rms]": np.sqrt(
                    np.mean(sim.tau_exo[b:c] ** 2)
                ),
            }
        )
    return pd.DataFrame(filas)


def curvas(
    e: camargo.Ensayo,
    cfg: Config,
    pa: control.ParamActuador,
    actividad: str = "subida",
    fs: float = 500.0,
    n: int = 101,
) -> dict[str, np.ndarray]:
    """Curvas de los apoyos de una actividad normalizadas a 0-100 % del apoyo (filas = apoyos con momento válido).

    Claves: ángulo [°], momento extensor sin exo y biológico con exo [Nm/kg], torque extensor del exo [Nm].
    """
    s = senales(e, fs, cfg.sensor)
    sim = control.simular_senales(
        s["theta_sensor"],
        s["dtheta_sensor"],
        s["ddtheta"],
        e.masa * 9.81 * s["apoyo"],
        fs,
        cfg.pc,
        pa,
        e.masa,
        cfg.asistir,
        w_real=s["dtheta"],
    )
    x = np.linspace(0, 1, n)
    out = {k: [] for k in ("theta", "M_sin", "M_con", "tau_exo")}
    for a, b, _ in apoyos(s["apoyo"]):
        ap = slice(a, b)
        if (
            Counter(s["actividad"][ap]).most_common(1)[0][0] != actividad
            or np.isfinite(s["tau"][ap]).mean() < 0.98
        ):
            continue
        xi = np.linspace(0, 1, b - a)

        def f(y):
            return np.interp(x, xi[np.isfinite(y)], y[np.isfinite(y)])

        out["theta"].append(f(np.rad2deg(s["theta"][ap])))
        out["M_sin"].append(f(-s["tau"][ap] / e.masa))
        out["M_con"].append(f(-(s["tau"][ap] - sim.tau_exo[ap]) / e.masa))
        out["tau_exo"].append(f(-sim.tau_exo[ap]))
    return {k: np.array(v).reshape(-1, n) for k, v in out.items()}


def _evaluar_sujeto(args: tuple) -> pd.DataFrame:
    sujeto, cfgs, pa, fs = args
    partes = [
        evaluar_ensayo(e, cfg, pa, fs).assign(condicion=nombre)
        for e in camargo.cargar(sujetos=[sujeto])
        for nombre, cfg in cfgs.items()
    ]
    return pd.concat(partes, ignore_index=True)


def evaluar(
    sujetos: list[str],
    cfgs: dict[str, Config],
    pa: control.ParamActuador,
    fs: float = 500.0,
    procesos: int = 8,
) -> pd.DataFrame:
    """Todas las condiciones en todos los ensayos de los sujetos (en paralelo por sujeto)."""
    with ProcessPoolExecutor(procesos) as ex:
        return pd.concat(
            ex.map(_evaluar_sujeto, [(s, cfgs, pa, fs) for s in sujetos]),
            ignore_index=True,
        )


def resumen(df: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    """Media por sujeto y luego media (y DE) entre sujetos: cada persona pesa lo mismo."""
    cols = df.select_dtypes("number").columns.drop(
        ["masa [kg]", "altura [cm]"], errors="ignore"
    ).tolist() + ["asistida"]
    por_sujeto = df.groupby(por + ["sujeto"])[cols].mean()
    return por_sujeto.groupby(por).agg(["mean", "std"])


# ---------------------------------------------------------------- validación del método sin plataformas (MuJoCo)
def sujeto_modelo(sujeto: str, destino=camargo.DESTINO) -> Sujeto:
    """Medidas del sujeto: masa medida y, del .osim escalado, largos y masas de muslo, pierna y pie.

    Sin .osim (AB07) se usan las proporciones de Winter con la estatura.
    """
    info = pd.read_csv(destino / "sujetos.csv").set_index("Subject").loc[sujeto]
    antro = pd.read_csv(destino / "antropometria.csv").set_index("Subject")
    M, H = float(info["Weight"]), float(info["Height"])
    if sujeto in antro.index:
        a = antro.loc[sujeto]
        return Sujeto(
            masa=M,
            largo_muslo=a.largo_muslo,
            largo_pierna=a.largo_pierna,
            masa_muslo=a.masa_muslo,
            masa_pierna=a.masa_pierna,
            masa_pie=a.masa_pie,
        )
    return Sujeto(
        masa=M,
        largo_muslo=0.245 * H,
        largo_pierna=0.246 * H,
        masa_muslo=0.100 * M,
        masa_pierna=0.0465 * M,
        masa_pie=0.0145 * M,
    )


def tramo_subida(e: camargo.Ensayo, margen: float = 0.5) -> slice:
    """Muestras (200 Hz) desde antes de pisar la escalera hasta llegar arriba."""
    sub = np.where(
        np.isin(e.etiqueta, ["walk-stairascent", "stairascent", "stairascent-walk"])
    )[0]
    m = int(margen * camargo.FS)
    return slice(max(sub[0] - m, 0), min(sub[-1] + m, len(e.t)))


def trayectoria_subida(
    model: mujoco.MjModel, e: camargo.Ensayo, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """qpos de myofullbody durante la subida (IK de OpenSim, mismo filtrado que el .mot de OpenCap) y su tiempo."""
    tr = tramo_subida(e)
    df = e.ik.iloc[tr].reset_index(drop=True)
    df[["knee_angle_r", "knee_angle_l"]] *= -1  # gait2392: flexión negativa
    df.insert(0, "time", e.t[tr] - e.t[tr][0])
    df = datos.suavizar_remuestrear(df, fs, fc=6.0)
    return datos.trayectoria(model, df, t_quieto=0.3), df["time"].to_numpy() + e.t[tr][
        0
    ]


def validar_ensayo(args: tuple) -> pd.DataFrame:
    """Dinámica inversa con la GRF estimada (sin exo y con el exo de 2 kg) frente a la medida con plataformas."""
    e, exo, fs = args
    _, model = construir_modelo(sujeto_modelo(e.sujeto), exo)
    Q, t = trayectoria_subida(model, e, fs)
    d = mujoco.MjData(model)
    fijar_masa_exo(model, d, exo, 0.0)
    rA = dinamica.dinamica_inversa(model, Q, fs)
    fijar_masa_exo(model, d, exo, 1.0)
    rB = dinamica.dinamica_inversa(model, Q, fs)
    medido = np.interp(t, e.t, e.tau_rodilla)
    apoyo = np.interp(t, e.t, e.apoyo.astype(float)) > 0.5
    act = np.array(
        [
            ACTIVIDAD.get(x, "otra")
            for x in e.etiqueta[np.clip(np.searchsorted(e.t, t), 0, len(e.t) - 1)]
        ]
    )
    filas = []
    for a, b, c in apoyos(apoyo):
        ap, bal = slice(a, b), slice(b, c)
        if (
            Counter(act[ap]).most_common(1)[0][0] != "subida"
            or np.isfinite(medido[ap]).mean() < 0.98
        ):
            continue
        m, est = -medido[ap] / e.masa, -rA.tau_rodilla[ap] / e.masa
        ok, mitad = np.isfinite(m), slice(0, (b - a) // 2)
        filas.append(
            {
                "sujeto": e.sujeto,
                "ensayo": e.nombre,
                "altura [cm]": round(100 * e.altura, 1),
                "r": np.corrcoef(m[ok], est[ok])[0, 1],
                "RMSE [Nm/kg]": np.sqrt(np.mean((m[ok] - est[ok]) ** 2)),
                "pico medido [Nm/kg]": np.nanmax(m[mitad]),
                "pico estimado [Nm/kg]": est[mitad].max(),
                "2a mitad medido [Nm/kg]": np.nanmean(m[(b - a) // 2 :]),
                "2a mitad estimado [Nm/kg]": np.mean(est[(b - a) // 2 :]),
                "cadera ext pico medido [Nm/kg]": np.nanmax(
                    -np.interp(t[ap], e.t, e.tau_cadera)
                )
                / e.masa,
                "cadera ext pico estimado [Nm/kg]": np.max(-rA.tau_cadera[ap]) / e.masa,
                "dM_ext rodilla apoyo por la masa [%]": 100
                * (np.max(-rB.tau_rodilla[ap]) / np.max(-rA.tau_rodilla[ap]) - 1),
                "dM_flex cadera balanceo por la masa [%]": 100
                * (np.max(rB.tau_cadera[bal]) / np.max(rA.tau_cadera[bal]) - 1),
            }
        )
    return pd.DataFrame(filas)


def validar(
    ensayos: list[camargo.Ensayo], exo: Exo, fs: float = 500.0, procesos: int = 8
) -> pd.DataFrame:
    """`validar_ensayo` en paralelo (un modelo escalado por ensayo)."""
    with ProcessPoolExecutor(procesos) as ex:
        return pd.concat(
            ex.map(validar_ensayo, [(e, exo, fs) for e in ensayos]), ignore_index=True
        )
