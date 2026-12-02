"""Dinámica inversa con cinemática prescrita y fuerza del suelo estimada (sin plataformas de fuerza).

Fuerza del suelo (GRF) estimada solo con la cinemática:
1. Fuerza total = ecuaciones de fuerza de la raíz de `mj_inverse` (m·(a_com - g)), filtrada a `fc_grf`.
2. Centro de presión antero-posterior: el que cumple el balance de momento sagital (dentro del pie).
3. Reparto entre pies en doble apoyo: transición suave del pie de atrás al de adelante (Ren et al.,
   J Biomech 2008), como restricción blanda.
Los momentos frontal y vertical no se imponen (la cinemática de video es ruidosa en esos planos);
lo que no explica la GRF queda como residuo en la pelvis, como los actuadores residuales de OpenSim.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import lsq_linear
from scipy.signal import butter, filtfilt

import datos

_OBJ = mujoco.mjtObj


@dataclass
class ResultadoID:
    """Señales de la pierna derecha (rad, Nm, N) para cada instante de t."""

    t: np.ndarray
    theta: np.ndarray  # ángulo de rodilla (+ = flexión)
    dtheta: np.ndarray
    ddtheta: np.ndarray
    tau_rodilla: (
        np.ndarray
    )  # momento neto requerido en la rodilla (+ = flexor, - = extensor)
    tau_cadera: np.ndarray  # hip_flexion_r (+ = flexor)
    tau_tobillo: np.ndarray  # ankle_angle_r (+ = dorsiflexor)
    grf_r: np.ndarray  # fuerza del suelo en el pie derecho (N x 3)
    grf_l: np.ndarray
    apoyo_r: np.ndarray  # máscara de apoyo del pie derecho (cinemática)
    apoyo_l: np.ndarray  # máscara de apoyo del pie izquierdo
    residuo: np.ndarray  # fuerza/momento de la raíz no explicado por el suelo (N x 6)
    masa: float


def velocidades(
    model: mujoco.MjModel, Q: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """qvel por diferencias centrales en la variedad (cuaterniones) y qacc derivando qvel."""
    V = np.zeros((len(Q), model.nv))
    for k in range(1, len(Q) - 1):
        mujoco.mj_differentiatePos(model, V[k], 2 / fs, Q[k - 1], Q[k + 1])
    V[0], V[-1] = V[1], V[-2]
    return V, np.gradient(V, 1 / fs, axis=0)


def mascara_apoyo(P: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Máscara de apoyo del pie y altura de su superficie de apoyo en cada instante."""
    N = len(P)
    mascara, h = np.zeros(N, dtype=bool), np.full(N, np.nan)
    for a, b in datos.apoyos(P, fs, hueco=0.15):
        mascara[a:b] = True
        h[a:b] = np.median(P[a:b, :, 2].min(1))
    idx = np.where(~np.isnan(h))[0]
    return mascara, np.interp(np.arange(N), idx, h[idx])


def reparto(
    mr: np.ndarray, ml: np.ndarray, fs: float, t_trans: float = 0.35
) -> tuple[np.ndarray, np.ndarray]:
    """Fracción de la carga en cada pie: rampa coseno del pie de atrás al de adelante en doble apoyo."""
    sr, sl = mr.astype(float), ml.astype(float)
    ambos = np.r_[0, (mr & ml).astype(int), 0]
    for a, b in zip(
        np.where(np.diff(ambos) == 1)[0], np.where(np.diff(ambos) == -1)[0]
    ):
        if b < len(mr) and mr[b] != ml[b]:
            atras_r = not mr[b]  # el pie que despega al final del doble apoyo
        elif a > 0 and mr[a - 1] != ml[a - 1]:
            atras_r = bool(mr[a - 1])  # el pie que ya estaba apoyado
        else:
            sr[a:b] = sl[a:b] = 0.5
            continue
        n, n_tr = b - a, int(t_trans * fs)
        if n <= n_tr:  # doble apoyo de la marcha: 1 -> 0
            s_atras = 0.5 * (1 + np.cos(np.pi * np.arange(n) / n))
        else:  # de pie: 50/50 y luego 0.5 -> 0
            s_atras = np.full(n, 0.5)
            s_atras[-n_tr:] = 0.25 * (1 + np.cos(np.pi * np.arange(n_tr) / n_tr))
        sr[a:b], sl[a:b] = (s_atras, 1 - s_atras) if atras_r else (1 - s_atras, s_atras)
    return sr, sl


def _acoples(model: mujoco.MjModel, joint: str) -> list[tuple[int, np.ndarray]]:
    """(dof dependiente, coeficientes) de los acoplamientos de una articulación."""
    j = mujoco.mj_name2id(model, _OBJ.mjOBJ_JOINT, joint)
    return [
        (model.jnt_dofadr[model.eq_obj1id[e]], model.eq_data[e][:5].copy())
        for e in range(model.neq)
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[e] == j
    ]


def dinamica_inversa(
    model: mujoco.MjModel,
    Q: np.ndarray,
    fs: float,
    fc_grf: float = 5.0,
    mu: float = 0.6,
    w_fuerza: float = 10.0,
    w_reparto: float = 3.0,
    ridge: float = 0.03,
) -> ResultadoID:
    """Momentos articulares netos (músculos + tejidos) con la cinemática prescrita y la GRF estimada.

    Por instante se reparten fuerzas entre los puntos de la planta en apoyo (pirámide de fricción, Fz >= 0)
    para igualar: la fuerza total de la raíz (prioridad), el momento sagital (ubica el centro de presión en
    el eje antero-posterior) y, de forma blanda, el reparto entre pies de la transición suave. Restricciones y
    fuerzas pasivas desactivadas; la rodilla se proyecta sobre sus gdl acoplados por trabajo virtual.
    """
    m2 = copy.copy(model)
    B = mujoco.mjtDisableBit
    m2.opt.disableflags |= (
        B.mjDSBL_CONSTRAINT | B.mjDSBL_SPRING | B.mjDSBL_DAMPER | B.mjDSBL_ACTUATION
    )
    d2 = mujoco.MjData(m2)
    V, A = velocidades(m2, Q, fs)
    N = len(Q)
    BW = float(m2.body_mass.sum()) * 9.81
    aristas = np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]], dtype=float)

    sitios = {s: datos.sitios_contacto(m2, s) for s in "rl"}
    P = {s: datos.posiciones_sitios(m2, Q, sitios[s]) for s in "rl"}
    mask, W = {}, {}
    for s in "rl":
        mask[s], h = mascara_apoyo(P[s], fs)
        rampa = np.clip(uniform_filter1d(mask[s].astype(float), int(0.06 * fs)), 0, 1)
        W[s] = rampa[:, None] / (
            1 + np.exp((P[s][:, :, 2] - h[:, None] - 0.09) / 0.015)
        )  # fuera: punto en el aire
    share = dict(zip("rl", reparto(mask["r"], mask["l"], fs)))

    # pase 1: fuerza generalizada total y objetivos filtrados (fuerza de la raíz y momento sagital)
    raiz = m2.jnt_bodyid[0]
    F = np.zeros((N, m2.nv))
    Rr = np.zeros((N, 3, 3))
    for k in range(N):
        d2.qpos[:], d2.qvel[:], d2.qacc[:] = Q[k], V[k], A[k]
        mujoco.mj_inverse(m2, d2)
        F[k], Rr[k] = d2.qfrc_inverse, d2.xmat[raiz].reshape(3, 3)
    u = (Q[-1, :2] - Q[0, :2]) / np.linalg.norm(Q[-1, :2] - Q[0, :2])
    eje_lat = np.array([-u[1], u[0], 0.0])  # eje del momento sagital
    b, a = butter(2, fc_grf / (fs / 2))
    f_obj = filtfilt(b, a, F[:, :3], axis=0)
    m_obj = filtfilt(b, a, np.einsum("nij,nj->ni", Rr, F[:, 3:6]) @ eje_lat)

    jac = np.zeros((3, m2.nv))
    cop = {s: np.full((N, 3), np.nan) for s in "rl"}
    for k in range(N):  # pase 2: centro de presión por instante
        d2.qpos[:] = Q[k]
        mujoco.mj_kinematics(m2, d2)
        mujoco.mj_comPos(m2, d2)
        act = [
            (s, i, W[s][k, j])
            for s in "rl"
            for j, i in enumerate(sitios[s])
            if W[s][k, j] > 0.02
        ]
        if not act:
            continue
        cols = []
        for s, i, _ in act:
            mujoco.mj_jacSite(m2, d2, jac, None, i)
            filas = np.vstack(
                [
                    w_fuerza * jac[:, :3].T,
                    eje_lat @ Rr[k] @ jac[:, 3:6].T,
                    w_reparto * np.array([[s == "r"] * 3, [s == "l"] * 3], dtype=float),
                ]
            )
            cols.append(filas @ aristas.T)
        b_obj = np.r_[
            w_fuerza * f_obj[k],
            m_obj[k],
            w_reparto * share["r"][k] * f_obj[k, 2],
            w_reparto * share["l"][k] * f_obj[k, 2],
        ]
        w = np.array([x[2] for x in act])
        reg = ridge * np.repeat(1 / np.maximum(w, 0.05), 4)
        fz = (
            lsq_linear(
                np.vstack([np.hstack(cols), np.diag(reg)]),
                np.r_[b_obj, np.zeros(len(reg))],
                bounds=(0, np.repeat(w * 2.5 * BW, 4)),
            )
            .x.reshape(-1, 4)
            .sum(1)
        )
        for s in "rl":
            sel = [n for n, a in enumerate(act) if a[0] == s]
            if sel and fz[sel].sum() > 1.0:
                cop[s][k] = (
                    fz[sel] @ d2.site_xpos[[act[n][1] for n in sel]] / fz[sel].sum()
                )

    # pase 3: GRF de cada pie = reparto x fuerza total, en el centro de presión filtrado (4 Hz)
    b4, a4 = butter(2, 4.0 / (fs / 2))
    grf, cop_f = {}, {}
    for s in "rl":
        ok = ~np.isnan(cop[s][:, 0])
        cop_f[s] = filtfilt(
            b4,
            a4,
            np.array(
                [
                    np.interp(np.arange(N), np.where(ok)[0], cop[s][ok, i])
                    for i in range(3)
                ]
            ).T,
            axis=0,
        )
        grf[s] = share[s][:, None] * f_obj
    calcn = {s: mujoco.mj_name2id(m2, _OBJ.mjOBJ_BODY, f"calcn_{s}") for s in "rl"}

    def jid(n):
        return mujoco.mj_name2id(m2, _OBJ.mjOBJ_JOINT, n)

    def dof(n):
        return m2.jnt_dofadr[jid(n)]

    q_rod = m2.jnt_qposadr[jid("knee_angle_r")]
    acoples = _acoples(m2, "knee_angle_r")
    tau = {k: np.zeros(N) for k in ("rodilla", "cadera", "tobillo")}
    residuo = np.zeros((N, 6))
    for k in range(N):
        d2.qpos[:] = Q[k]
        mujoco.mj_kinematics(m2, d2)
        mujoco.mj_comPos(m2, d2)
        f = F[k].copy()
        for s in "rl":
            mujoco.mj_jac(m2, d2, jac, None, cop_f[s][k], calcn[s])
            f -= jac.T @ grf[s][k]
        residuo[k] = f[:6]
        x = Q[k, q_rod] - m2.qpos0[q_rod]
        tau["rodilla"][k] = f[dof("knee_angle_r")] + sum(
            f[dd] * (c[1] + 2 * c[2] * x + 3 * c[3] * x**2 + 4 * c[4] * x**3)
            for dd, c in acoples
        )
        tau["cadera"][k], tau["tobillo"][k] = (
            f[dof("hip_flexion_r")],
            f[dof("ankle_angle_r")],
        )
    return ResultadoID(
        t=np.arange(N) / fs,
        theta=Q[:, q_rod],
        dtheta=V[:, dof("knee_angle_r")],
        ddtheta=A[:, dof("knee_angle_r")],
        tau_rodilla=tau["rodilla"],
        tau_cadera=tau["cadera"],
        tau_tobillo=tau["tobillo"],
        grf_r=grf["r"],
        grf_l=grf["l"],
        apoyo_r=mask["r"],
        apoyo_l=mask["l"],
        residuo=residuo,
        masa=float(m2.body_mass.sum()),
    )


def ciclos(apoyo: np.ndarray, fs: float, t_min: float = 0.6) -> list[tuple[int, int]]:
    """Ciclos del pie (contacto a contacto) a partir de su máscara de apoyo."""
    hs = np.where(np.diff(apoyo.astype(int)) == 1)[0] + 1
    return [(a, b) for a, b in zip(hs[:-1], hs[1:]) if (b - a) / fs >= t_min]
