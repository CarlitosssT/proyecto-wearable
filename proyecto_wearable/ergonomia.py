"""Ergonomía de la interfaz persona-exo: holguras, desalineación de la bisagra, fuerzas en los manguitos y calor."""

from __future__ import annotations

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from modelo import Exo

_OBJ = mujoco.mjtObj
P_CAPILAR = 4.3e3  # Pa, presión de cierre capilar (~32 mmHg, Landis 1930): límite para la presión sostenida


def _poses(
    model: mujoco.MjModel, Q: np.ndarray, paso: int = 1
) -> tuple[np.ndarray, np.ndarray, mujoco.MjData]:
    """Pose de la tibia en el marco del fémur (R, p) en cada muestra (cada `paso`)."""
    d = mujoco.MjData(model)
    f, t = (
        mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, n) for n in ("femur_r", "tibia_r")
    )
    R, p = [], []
    for k in range(0, len(Q), paso):
        d.qpos[:] = Q[k]
        mujoco.mj_kinematics(model, d)
        Rf = d.xmat[f].reshape(3, 3)
        R.append(Rf.T @ d.xmat[t].reshape(3, 3))
        p.append(Rf.T @ (d.xpos[t] - d.xpos[f]))
    return np.array(R), np.array(p), d


def _rot(eje: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Matrices de rotación (Rodrigues) alrededor de `eje` para cada ángulo de `phi`."""
    K = np.array([[0, -eje[2], eje[1]], [eje[2], 0, -eje[0]], [-eje[1], eje[0], 0]])
    s, c = np.sin(phi)[:, None, None], np.cos(phi)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def desalineacion(
    model: mujoco.MjModel,
    Q: np.ndarray,
    exo: Exo,
    mascara: np.ndarray,
    desplazamientos: dict[str, tuple[float, float]],
    paso: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Desplazamiento del manguito de la pierna si el exo tuviera una bisagra fija de un solo eje.

    La rodilla del modelo no es una bisagra pura (traslaciones acopladas): una bisagra rígida obliga al manguito
    a deslizar sobre la pierna. Se calcula el error entre el punto del manguito que sigue a la tibia y el que
    sigue a la bisagra (con su mejor ángulo en cada instante), para la bisagra en el eje de la rodilla
    (referencia de pie), en la posición óptima y desplazada (mm, [antero-posterior, próximo-distal]).
    Devuelve el resumen (mm) y las series de error por caso.
    """
    R, p, d = _poses(model, Q, paso)
    m = mascara[::paso]
    jid = mujoco.mj_name2id(model, _OBJ.mjOBJ_JOINT, "knee_angle_r")
    q = Q[::paso, model.jnt_qposadr[jid]]
    k0 = int(
        np.argmin(np.where(m, q, np.inf))
    )  # pose de colocación: rodilla más extendida (de pie)
    # eje y punto de la rodilla en el marco del fémur en la pose de colocación
    d.qpos[:] = Q[k0 * paso]
    mujoco.mj_kinematics(model, d)
    mujoco.mj_comPos(model, d)
    f = mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, "femur_r")
    Rf = d.xmat[f].reshape(3, 3)
    eje = Rf.T @ d.xaxis[jid]
    c0 = Rf.T @ (d.xanchor[jid] - d.xpos[f])
    talus = model.body_pos[mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, "talus_r")]
    s_loc = (
        talus / np.linalg.norm(talus) * exo.d_manguito_pierna
    )  # centro del manguito en el marco de la tibia
    real = np.einsum("nij,j->ni", R, s_loc) + p  # el manguito sigue a la pierna
    s0 = real[k0]
    # direcciones del plano sagital en el marco del fémur: a lo largo de la pierna (en la colocación) y antero-posterior
    u_pd = s0 - c0 - np.dot(s0 - c0, eje) * eje
    u_pd /= np.linalg.norm(u_pd)
    u_ap = np.cross(eje, u_pd)

    def error(c: np.ndarray) -> np.ndarray:
        # la bisagra es libre: en cada instante toma el ángulo que mejor sigue a la pierna (solución cerrada)
        v = s0 - c
        vp = v - np.dot(v, eje) * eje
        w = real - c
        phi = np.arctan2(w @ np.cross(eje, vp), w @ vp)
        return real - (c + np.einsum("nij,j->ni", _rot(eje, phi), v))

    def caso(dx: tuple[float, float]) -> np.ndarray:
        return error(c0 + 1e-3 * (dx[0] * u_ap + dx[1] * u_pd))

    opt = least_squares(
        lambda x: np.linalg.norm(caso(x)[m], axis=1), x0=[0.0, 0.0], diff_step=0.5
    ).x
    casos = {
        "eje de la rodilla (referencia de pie)": (0.0, 0.0),
        "posición óptima": tuple(opt),
        **desplazamientos,
    }
    series, filas = {}, []
    for nombre, dx in casos.items():
        e = caso(dx)[m] * 1000
        series[nombre] = e
        filas.append(
            {
                "caso": nombre,
                "desplazamiento AP, PD [mm]": f"{dx[0]:.0f}, {dx[1]:.0f}",
                "error máx [mm]": np.linalg.norm(e, axis=1).max(),
                "error rms [mm]": np.sqrt(np.mean(np.sum(e**2, axis=1))),
                "deslizamiento a lo largo de la pierna máx [mm]": np.abs(
                    e @ u_pd
                ).max(),
                "error perpendicular máx [mm]": np.linalg.norm(
                    e - np.outer(e @ u_pd, u_pd), axis=1
                ).max(),
            }
        )
    series["_angulo"] = np.rad2deg(q[m])
    return pd.DataFrame(filas).set_index("caso"), series


def presiones(
    tau: np.ndarray, exo: Exo, ancho_muslo: float = 0.07, ancho_pierna: float = 0.06
) -> dict[str, tuple[np.ndarray, float]]:
    """Presión media (Pa) en cada manguito por el torque de la bisagra, y su área de apoyo (m²).

    Fuerza = torque / distancia del manguito a la rodilla, repartida en media circunferencia del manguito
    (cota baja: los picos locales son mayores).
    """
    out = {}
    for nombre, d_, r_, w_ in [
        ("muslo", exo.d_manguito_muslo, exo.r_manguito_muslo, ancho_muslo),
        ("pierna", exo.d_manguito_pierna, exo.r_manguito_pierna, ancho_pierna),
    ]:
        area = np.pi * r_ * w_
        out[nombre] = (np.abs(tau) / d_ / area, area)
    return out


def fuerzas_manguitos(tau: np.ndarray, exo: Exo) -> pd.DataFrame:
    """Fuerza pico, presión media pico y fracción del tiempo sobre la presión capilar en cada manguito."""
    filas = []
    for nombre, (p, area) in presiones(tau, exo).items():
        filas.append(
            {
                "manguito": nombre,
                "área de apoyo [cm²]": area * 1e4,
                "fuerza pico [N]": p.max() * area,
                "presión media pico [kPa]": p.max() / 1e3,
                "tiempo sobre presión capilar [%]": 100 * np.mean(p > P_CAPILAR),
            }
        )
    return pd.DataFrame(filas).set_index("manguito")


def calentamiento(
    p_cobre: float,
    masa: float = 0.78,
    c: float = 600.0,
    t_amb: float = 25.0,
    t_lim: float = 43.0,
) -> dict[str, float]:
    """Calentamiento del motor sin enfriamiento (cota superior): ritmo y tiempo hasta `t_lim` en la carcasa.

    `c` es un calor específico medio supuesto (mezcla de aluminio, acero y cobre). 43 °C es el límite de
    IEC 60601-1 para partes en contacto prolongado con la piel.
    """
    ritmo = p_cobre / (masa * c) * 60
    return {
        "pérdidas en el cobre [W]": p_cobre,
        "calentamiento [°C/min]": ritmo,
        f"minutos de subida continua hasta {t_lim:.0f} °C": (t_lim - t_amb) / ritmo,
    }


def _distancia(model: mujoco.MjModel, d: mujoco.MjData, a: int, b: int) -> float:
    """Distancia entre dos geoms (m), hasta 0.3 m.

    Con `distmax` grande, `mj_geomDistance` devuelve a veces 0 para geoms lejanos (falla numérica aislada):
    se mide con radios crecientes y un 0 solo se acepta si el radio más chico también lo confirma.
    """
    cerca = mujoco.mj_geomDistance(model, d, a, b, 0.05, None)
    if cerca < 0.05:
        return cerca
    for dm in (0.15, 0.3):
        v = mujoco.mj_geomDistance(model, d, a, b, dm, None)
        if 0.05 <= v < dm:  # dentro del radio y no es el 0 espurio
            return v
    return 0.3


def holguras(
    model: mujoco.MjModel,
    Q: np.ndarray,
    pares: dict[str, tuple[list[str], list[str]]],
    paso: int = 5,
) -> pd.DataFrame:
    """Distancia mínima en toda la subida entre geoms del exo y del entorno o del cuerpo (mm, hasta 300).

    `pares`: nombre -> (geoms del exo, cuerpos u objetos a comparar; "suelo" = geoms del mundo).
    Para el cuerpo se usan solo las cápsulas y mallas de los huesos: la distancia a la piel es menor.
    """
    d = mujoco.MjData(model)

    def gid(n):
        return mujoco.mj_name2id(model, _OBJ.mjOBJ_GEOM, n)

    filas = []
    for nombre, (exo_g, otros) in pares.items():
        a = [gid(g) for g in exo_g]
        b = [
            i
            for i in range(model.ngeom)
            if (
                (
                    "suelo" in otros
                    and model.geom_bodyid[i] == 0
                    and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
                )
                or (
                    mujoco.mj_id2name(model, _OBJ.mjOBJ_BODY, model.geom_bodyid[i])
                    in otros
                    and model.geom_type[i]
                    in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_MESH)
                )
            )
        ]
        dmin, tmin = np.inf, 0
        for k in range(0, len(Q), paso):
            d.qpos[:] = Q[k]
            mujoco.mj_kinematics(model, d)
            dk = min(_distancia(model, d, i, j) for i in a for j in b)
            if dk < dmin:
                dmin, tmin = dk, k
        filas.append(
            {
                "par": nombre,
                "distancia mínima [mm]": 1000 * dmin,
                "instante [muestra]": tmin,
            }
        )
    return pd.DataFrame(filas).set_index("par")
