"""Lectura del .mot (OpenSim/OpenCap), mapeo a qpos de myofullbody y detección de la escalera."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from modelo import R_FIX, Escalera, Escalon

# coordenadas OpenSim que existen con el mismo nombre y signo en myofullbody
DIRECTAS = [
    f"{j}_{s}"
    for s in "rl"
    for j in (
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "knee_angle",
        "ankle_angle",
        "subtalar_angle",
        "mtp_angle",
    )
]
RENOMBRADAS = {
    "lumbar_extension": "flex_extension",
    "lumbar_bending": "lat_bending",
    "lumbar_rotation": "axial_rotation",
    "elbow_flex_r": "elbow_flexion_r",
    "elbow_flex_l": "elbow_flexion_l",
}
# rotación de la pelvis de OpenSim: secuencia Z-X-Y fija al cuerpo (tilt, list, rotation).
# Verificado: con "espacial" los pies se deslizan en todos los apoyos sobre la escalera.
ORDEN_PELVIS = "intrinseco"


def leer_mot(ruta: str | Path) -> pd.DataFrame:
    """Lee un .mot de OpenSim (cabecera hasta 'endheader')."""
    lineas = Path(ruta).read_text().splitlines()
    fin = next(i for i, l in enumerate(lineas) if l.strip().lower() == "endheader")
    df = pd.read_csv(ruta, sep="\t", skiprows=fin + 1)
    df.columns = [c.strip() for c in df.columns]
    return df


def suavizar_remuestrear(df: pd.DataFrame, fs: float, fc: float = 6.0) -> pd.DataFrame:
    """Butterworth 4º orden sin desfase (fc Hz) y spline cúbica a fs Hz."""
    t = df["time"].to_numpy()
    b, a = butter(4, fc / (0.5 / np.median(np.diff(t))))
    t_new = np.arange(t[0], t[-1] + 1e-9, 1 / fs)
    out = {"time": t_new}
    for c in df.columns.drop("time"):
        out[c] = CubicSpline(t, filtfilt(b, a, df[c].to_numpy()))(t_new)
    return pd.DataFrame(out)


def _rot_pelvis(tilt: float, lst: float, rot: float) -> np.ndarray:
    if ORDEN_PELVIS == "espacial":
        return Rotation.from_euler("zxy", [tilt, lst, rot], degrees=True).as_matrix()
    return Rotation.from_euler("ZXY", [tilt, lst, rot], degrees=True).as_matrix()


def _hombro(
    flex: float, add: float, rot: float, lado: str
) -> tuple[float, float, float]:
    """(flex, add, rot) de OpenSim -> (plano de elevación, elevación, rotación) del hombro de MyoSuite."""
    sgn = 1 if lado == "r" else -1
    R = Rotation.from_euler(
        "ZXY", [flex, sgn * add, sgn * rot], degrees=True
    ).as_matrix()
    d = R @ np.array([0.0, -1.0, 0.0])  # dirección del húmero en el tórax
    elev = np.arccos(np.clip(-d[1], -1, 1))
    # máximo suave de la componente lateral: evita el salto de +-180° del plano cuando el brazo
    # cruza la línea media con poca elevación (los brazos solo son aproximados)
    lat = sgn * d[2]
    plano = np.arctan2(d[0], 0.5 * (lat + np.sqrt(lat**2 + 0.04)))
    return plano, elev, np.deg2rad(rot) - plano


class Mapeo:
    """Convierte una fila de coordenadas OpenSim en el qpos de myofullbody (con acoplamientos)."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model

        def jid(n):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)

        self.adr = {
            n: model.jnt_qposadr[jid(n)]
            for n in DIRECTAS
            + list(RENOMBRADAS.values())
            + [
                f"{j}_{s}"
                for s in "rl"
                for j in ("elv_angle", "shoulder_elv", "shoulder_rot", "pro_sup")
            ]
        }
        # acoplamientos q_dep = q0_dep + poly(q_ind - q0_ind)
        self.acoples = []
        for e in range(model.neq):
            if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[e]:
                continue
            i1 = model.jnt_qposadr[model.eq_obj1id[e]]
            i2 = (
                model.jnt_qposadr[model.eq_obj2id[e]]
                if model.eq_obj2id[e] >= 0
                else None
            )
            self.acoples.append((i1, i2, model.eq_data[e][:5].copy()))

    def acoplar(self, q: np.ndarray) -> None:
        q0 = self.model.qpos0
        for i1, i2, c in self.acoples:
            x = 0.0 if i2 is None else q[i2] - q0[i2]
            q[i1] = q0[i1] + c @ x ** np.arange(5)

    def qpos(self, fila: dict[str, float]) -> np.ndarray:
        q = self.model.qpos0.copy()
        R = (
            R_FIX
            @ _rot_pelvis(
                fila["pelvis_tilt"], fila["pelvis_list"], fila["pelvis_rotation"]
            )
            @ R_FIX.T
        )
        q[3:7] = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        q[0:3] = R_FIX @ np.array(
            [fila["pelvis_tx"], fila["pelvis_ty"], fila["pelvis_tz"]]
        )
        for c in DIRECTAS:
            if c in fila:
                q[self.adr[c]] = np.deg2rad(fila[c])
        for c, j in RENOMBRADAS.items():
            if c in fila:
                q[self.adr[j]] = np.deg2rad(fila[c])
        for s in "rl":
            if f"arm_flex_{s}" in fila:
                plano, elev, rot = _hombro(
                    fila[f"arm_flex_{s}"], fila[f"arm_add_{s}"], fila[f"arm_rot_{s}"], s
                )
                q[self.adr[f"elv_angle_{s}"]], q[self.adr[f"shoulder_elv_{s}"]] = (
                    plano,
                    elev,
                )
                q[self.adr[f"shoulder_rot_{s}"]] = np.clip(rot, -1.57, 2.09)
            if f"pro_sup_{s}" in fila:  # OpenSim: 90° ~ neutro (aprox.)
                q[self.adr[f"pro_sup_{s}"]] = np.deg2rad(fila[f"pro_sup_{s}"] - 90)
        self.acoplar(q)
        return q


def sitios_contacto(model: mujoco.MjModel, lado: str) -> np.ndarray:
    return np.array(
        [
            i
            for i in range(model.nsite)
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i).startswith(
                f"contacto_{lado}_"
            )
        ]
    )


def trayectoria(
    model: mujoco.MjModel, df: pd.DataFrame, t_quieto: float = 2.0
) -> np.ndarray:
    """qpos por fila; desplaza la raíz para empezar en el origen con los pies en el suelo."""
    mapeo = Mapeo(model)
    Q = np.array([mapeo.qpos(r) for r in df.to_dict("records")])
    Q[:, 0:2] -= Q[0, 0:2]
    data = mujoco.MjData(model)
    sitios = np.r_[sitios_contacto(model, "r"), sitios_contacto(model, "l")]
    zmin = []
    for k in np.where(df["time"].to_numpy() < t_quieto)[0]:
        data.qpos[:] = Q[k]
        mujoco.mj_kinematics(model, data)
        zmin.append(data.site_xpos[sitios, 2].min())
    Q[:, 2] -= np.median(zmin)
    return Q


def posiciones_sitios(
    model: mujoco.MjModel, Q: np.ndarray, sitios: np.ndarray
) -> np.ndarray:
    """Posición mundial de los sitios para cada qpos (N x n_sitios x 3)."""
    data = mujoco.MjData(model)
    P = np.zeros((len(Q), len(sitios), 3))
    for k, q in enumerate(Q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        P[k] = data.site_xpos[sitios]
    return P


def apoyos(
    P: np.ndarray, fs: float, v_max: float = 0.6, t_min: float = 0.2, hueco: float = 0.1
) -> list[tuple[int, int]]:
    """Segmentos de apoyo de un pie: su punto más lento va a menos de v_max (une huecos cortos)."""
    v = np.linalg.norm(np.gradient(P, 1 / fs, axis=0), axis=2).min(1)
    quieto = np.r_[False, v < v_max, False].astype(int)
    seg = list(
        zip(np.where(np.diff(quieto) == 1)[0], np.where(np.diff(quieto) == -1)[0])
    )
    unidos = []
    for a, b in seg:
        if unidos and (a - unidos[-1][1]) / fs < hueco:
            unidos[-1] = (unidos[-1][0], b)
        else:
            unidos.append((a, b))
    return [(a, b) for a, b in unidos if (b - a) / fs >= t_min]


def detectar_escalera(
    Pr: np.ndarray,
    Pl: np.ndarray,
    Q: np.ndarray,
    fs: float,
    ancho: float = 1.0,
    n_extra: int = 1,
) -> tuple[Escalera, list[dict], dict]:
    """Ajusta una escalera regular (contrahuella y huella) a las alturas y posiciones de los pies en apoyo."""
    desp = Q[-1, 0:2] - Q[0, 0:2]
    u = desp / np.linalg.norm(desp)  # dirección de avance (horizontal)
    n = np.array([-u[1], u[0]])
    info = []
    for lado, P in (("r", Pr), ("l", Pl)):
        for a, b in apoyos(P, fs):
            s = P[a:b, :, :2] @ u
            info.append(
                dict(
                    lado=lado,
                    ini=a,
                    fin=b,
                    h=float(np.median(P[a:b, :, 2].min(1))),
                    talon=float(np.median(s.min(1))),
                    punta=float(np.median(s.max(1))),
                )
            )
    h = np.array([ap["h"] for ap in info])
    R = np.max(h) / max(1, round(np.max(h) / 0.18))  # contrahuella inicial ~18 cm
    for _ in range(5):  # nivel entero de cada apoyo y ajuste de R
        k = np.round(h / R)
        R = (k @ h) / (k @ k)
    for ap, ki in zip(info, k):
        ap["nivel"] = int(ki)
    niveles = sorted({int(x) for x in k})
    punta = np.array(
        [max(ap["punta"] for ap in info if ap["nivel"] == kv) for kv in niveles]
    )
    T, a0 = np.polyfit(niveles, punta, 1)  # punta del pie ~ a0 + T * nivel
    lat = float(np.median(Q[:, 0:2] @ n))
    escalones = []
    for kv in range(1, max(niveles) + 1 + n_extra):
        s0 = (
            a0 + T * (kv - 1) + 0.01
        )  # borde del escalón delante de la punta del nivel inferior
        prof = T if kv < max(niveles) + n_extra else T + 0.4
        c = u * (s0 + prof / 2) + n * lat
        escalones.append(
            Escalon(
                centro=np.r_[c, kv * R / 2],
                semiejes=np.array([prof / 2, ancho / 2, kv * R / 2]),
                yaw=float(np.arctan2(u[1], u[0])),
            )
        )
    return (
        Escalera(escalones),
        info,
        dict(contrahuella=float(R), huella=float(T), direccion=u),
    )
