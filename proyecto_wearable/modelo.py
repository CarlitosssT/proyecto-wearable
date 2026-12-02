"""Modelo MuJoCo: myofullbody escalado al sujeto + exoesqueleto de rodilla derecha + escalera."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import myo_sim
import numpy as np

# OpenSim (X adelante, Y arriba, Z derecha) -> MuJoCo (Z arriba): v_mj = R_FIX @ v_os
R_FIX = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_OBJ = mujoco.mjtObj


@dataclass
class Sujeto:
    """Medidas del sujeto (las que no se dan quedan como en myofullbody)."""

    masa: float = 62.0  # kg (modelo escalado .osim)
    largo_muslo: float = 0.37  # m, cadera-rodilla (marcadores .trc)
    largo_pierna: float = 0.37  # m, rodilla-tobillo (marcadores .trc)
    masa_muslo: float = 7.65  # kg, femur (modelo escalado)
    masa_pierna: float = 3.05  # kg, tibia (modelo escalado)
    masa_pie: float = 1.29  # kg, talus + calcn + toes (pierna + pie = 4.34 kg)


@dataclass
class Exo:
    """Exoesqueleto de rodilla: geometría, masas y límites del actuador."""

    lado: str = "r"
    masa_motor: float = 1.0  # kg, en la bisagra: MyActuator X6-50-L (0.78 kg) + soporte
    motor_diametro: float = 0.080  # m, X6-50-L (80 x 63.5 mm)
    motor_largo: float = 0.0635  # m
    motor_separacion: float = (
        0.068  # m, del centro de la rodilla a la cara interna del motor
    )
    masa_muslo: float = 0.5  # kg, barra + manguito del muslo
    masa_pierna: float = 0.5  # kg, barra + manguito de la pierna
    d_manguito_muslo: float = 0.20  # m sobre la rodilla
    d_manguito_pierna: float = 0.15  # m bajo la rodilla
    r_manguito_muslo: float = 0.075  # m
    r_manguito_pierna: float = 0.058  # m
    tau_max: float = 30.0  # Nm, saturación de software (1.2 x 25 Nm)
    tau_estructural: float = 88.0  # Nm, ~70 Nm (pico, Lin et al.) + 25 %

    @property
    def masa_total(self) -> float:
        return self.masa_motor + self.masa_muslo + self.masa_pierna

    @property
    def salida_lateral(self) -> float:
        """Cuánto sobresale el exo hacia afuera desde el centro de la rodilla (m), con el disco indicador."""
        return self.motor_separacion + self.motor_largo + 0.005


@dataclass
class Escalon:
    """Caja de un escalón (solo visual): centro de la huella, semiejes y yaw."""

    centro: np.ndarray
    semiejes: np.ndarray
    yaw: float


@dataclass
class Escalera:
    escalones: list[Escalon] = field(default_factory=list)


def _escalar_segmento(spec: mujoco.MjSpec, nombre: str, s: float, masa: float) -> None:
    """Escala uniformemente la geometría de un cuerpo (y la posición de sus hijos) y fija su masa."""
    b = spec.body(nombre)
    for hijo in b.bodies:
        hijo.pos = hijo.pos * s
    for g in b.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = spec.mesh(g.meshname)
            mesh.scale = mesh.scale * s
            g.pos = g.pos * s
        elif not np.isnan(g.fromto[0]):
            g.fromto = g.fromto * s
            g.size = g.size * s
        else:
            g.pos = g.pos * s
            g.size = g.size * s
    for site in b.sites:
        site.pos = site.pos * s
    ratio = masa / b.mass
    b.ipos = b.ipos * s
    b.inertia = b.inertia * ratio * s**2
    if not np.isnan(b.fullinertia[0]):
        b.fullinertia = b.fullinertia * ratio * s**2
    b.mass = masa


def _desigualdad_inercia(I: np.ndarray, holgura: float) -> np.ndarray:
    """Sube los dos momentos menores si A + B < C (inercias planas de mallas tras escalar o redondear)."""
    I = np.array(I, dtype=float)
    o = np.argsort(I)
    if I.min() > 0 and I[o[0]] + I[o[1]] <= I[o[2]] * (1 + holgura):
        I[o[:2]] *= 1 + holgura
    return I


def escalar_sujeto(spec: mujoco.MjSpec, sujeto: Sujeto) -> dict[str, float]:
    """Escala muslo y pierna a las medidas del sujeto y la masa total a `sujeto.masa`."""
    m0 = spec.compile()

    def pos(b):
        return m0.body_pos[mujoco.mj_name2id(m0, _OBJ.mjOBJ_BODY, b)]

    factores = {}
    escalados = {}
    for lado in "rl":
        s_f = sujeto.largo_muslo / np.linalg.norm(pos(f"tibia_{lado}"))
        s_t = sujeto.largo_pierna / np.linalg.norm(pos(f"talus_{lado}"))
        factores[f"muslo_{lado}"], factores[f"pierna_{lado}"] = s_f, s_t
        escalados[f"femur_{lado}"] = (s_f, sujeto.masa_muslo)
        escalados[f"tibia_{lado}"] = (s_t, sujeto.masa_pierna)
        # traslaciones acopladas de rodilla y rótula (relativas al fémur)
        for eq in spec.equalities:
            j = spec.joint(eq.name1) if eq.name1 else None
            if (
                eq.name2 == f"knee_angle_{lado}"
                and j is not None
                and j.type == mujoco.mjtJoint.mjJNT_SLIDE
            ):
                eq.data[:5] = eq.data[:5] * s_f
    masa_c = {
        b.name: m0.body_mass[mujoco.mj_name2id(m0, _OBJ.mjOBJ_BODY, b.name)]
        for b in spec.bodies
    }
    # pie: masa del sujeto repartida en proporción a la del modelo (sin cambiar la geometría)
    pie = {f"{n}_{lado}" for n in ("talus", "calcn", "toes") for lado in "rl"}
    k_pie = sujeto.masa_pie / sum(masa_c[n] for n in pie if n.endswith("_r"))
    masa_resto = sum(
        m for n, m in masa_c.items() if n not in escalados and n not in pie
    )
    k = (
        sujeto.masa - sum(m for _, m in escalados.values()) - 2 * sujeto.masa_pie
    ) / masa_resto
    for b in spec.bodies:
        f = k_pie if b.name in pie else k
        if b.name in escalados:
            _escalar_segmento(spec, b.name, *escalados[b.name])
        elif masa_c[b.name] > 0 and b.explicitinertial:
            b.mass *= f
            b.inertia = _desigualdad_inercia(b.inertia * f, 1e-9)
            if not np.isnan(b.fullinertia[0]):
                b.fullinertia = b.fullinertia * f
        elif masa_c[b.name] > 0:  # masa inferida de los geoms: se fija explícita
            i = mujoco.mj_name2id(m0, _OBJ.mjOBJ_BODY, b.name)
            b.mass, b.ipos, b.iquat = (
                masa_c[b.name] * f,
                m0.body_ipos[i],
                m0.body_iquat[i],
            )
            b.inertia, b.explicitinertial = m0.body_inertia[i] * f, True
    factores["masa_resto"], factores["masa_pie"] = k, k_pie
    return factores


def _puntos_planta(model: mujoco.MjModel, cuerpo: str) -> list[np.ndarray]:
    """Puntos más bajos de los geoms de colisión del pie en la pose neutra (marco local del cuerpo)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    bid = mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, cuerpo)
    zb = np.array([0.0, 0.0, 1.0])
    puntos = []
    for g in np.where(model.geom_bodyid == bid)[0]:
        if model.geom_contype[g] == 0:
            continue
        c, R, sz = (
            data.geom_xpos[g],
            data.geom_xmat[g].reshape(3, 3),
            model.geom_size[g],
        )
        t = model.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            cand = [c + R[:, 2] * sz[1] - sz[0] * zb, c - R[:, 2] * sz[1] - sz[0] * zb]
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            S = R @ np.diag(sz**2) @ R.T
            cand = [c - S @ zb / np.sqrt(zb @ S @ zb)]
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            cand = [c - sz[0] * zb]
        else:
            continue
        Rb = data.xmat[bid].reshape(3, 3)
        puntos += [Rb.T @ (p - data.xpos[bid]) for p in cand]
    return puntos


def agregar_sitios_contacto(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
    """Sitios en la planta de cada pie (talón, mediopié, antepié) para estimar la fuerza del suelo."""
    for lado in "rl":
        i = 0
        for cuerpo in (f"calcn_{lado}", f"toes_{lado}"):
            for p in _puntos_planta(model, cuerpo):
                spec.body(cuerpo).add_site(
                    name=f"contacto_{lado}_{i}",
                    pos=p,
                    size=[0.008, 0, 0],
                    rgba=[1, 0.2, 0.2, 1],
                    group=5,
                )
                i += 1


def _inercia_puntual(
    masas: list[float], posiciones: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Centro de masa y tensor de inercia (fullinertia) de masas puntuales, con un mínimo para estabilidad."""
    m = np.array(masas)
    P = np.array(posiciones)
    com = (m[:, None] * P).sum(0) / m.sum()
    I = np.zeros((3, 3))
    for mi, p in zip(m, P - com):
        I += mi * (p @ p * np.eye(3) - np.outer(p, p))
    I += np.eye(3) * 1e-4 * m.sum()
    return com, np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])


def agregar_exo(spec: mujoco.MjSpec, model: mujoco.MjModel, exo: Exo) -> None:
    """Agrega el exoesqueleto (cuerpos soldados a fémur y tibia), su actuador y sus sensores."""
    L = exo.lado

    def bid(b):
        return mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, b)

    jid = mujoco.mj_name2id(model, _OBJ.mjOBJ_JOINT, f"knee_angle_{L}")
    rodilla = model.body_pos[
        bid(f"tibia_{L}")
    ].copy()  # centro de rodilla en el marco del fémur
    eje = model.jnt_axis[jid] / np.linalg.norm(model.jnt_axis[jid])
    lat = -eje if L == "r" else eje  # hacia afuera (lateral)
    u_muslo = -rodilla / np.linalg.norm(rodilla)  # rodilla -> cadera
    u_pierna = model.body_pos[bid(f"talus_{L}")] / np.linalg.norm(
        model.body_pos[bid(f"talus_{L}")]
    )
    negro, gris, azul = (
        [0.12, 0.12, 0.14, 1],
        [0.7, 0.72, 0.76, 1],
        [0.15, 0.45, 0.95, 0.55],
    )
    vis = dict(contype=0, conaffinity=0, group=1)

    # lado muslo: motor + reductora en la bisagra, barra lateral y manguito
    th = spec.body(f"femur_{L}").add_body(name="exo_muslo", pos=rodilla)
    d0, d1 = (
        exo.motor_separacion,
        exo.motor_separacion + exo.motor_largo,
    )  # caras interna y externa del motor
    p_motor = lat * (d0 + d1) / 2
    th.add_geom(
        name="exo_motor",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=np.r_[lat * d0, lat * d1],
        size=[exo.motor_diametro / 2, 0, 0],
        rgba=gris,
        **vis,
    )
    th.add_geom(
        name="exo_indicador",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=np.r_[lat * d1, lat * (d1 + 0.005)],
        size=[0.025, 0, 0],
        rgba=[0.3, 0.3, 0.3, 1],
        **vis,
    )
    c_m = u_muslo * exo.d_manguito_muslo
    th.add_geom(
        name="exo_barra_muslo",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=np.r_[lat * 0.075, c_m + lat * exo.r_manguito_muslo],
        size=[0.011, 0, 0],
        rgba=negro,
        **vis,
    )
    th.add_geom(
        name="exo_manguito_muslo",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=np.r_[c_m - u_muslo * 0.035, c_m + u_muslo * 0.035],
        size=[exo.r_manguito_muslo, 0, 0],
        rgba=azul,
        **vis,
    )
    th.add_site(
        name="imu_muslo",
        pos=c_m + lat * (exo.r_manguito_muslo + 0.01),
        size=[0.012, 0, 0],
        rgba=[1, 0.6, 0, 1],
        group=1,
    )
    th.mass = exo.masa_motor + exo.masa_muslo
    th.ipos, th.fullinertia = _inercia_puntual(
        [exo.masa_motor, exo.masa_muslo], [p_motor, c_m * 0.6 + lat * 0.05]
    )
    th.explicitinertial = True

    # lado pierna: barra de salida y manguito
    sh = spec.body(f"tibia_{L}").add_body(name="exo_pierna", pos=[0, 0, 0])
    c_p = u_pierna * exo.d_manguito_pierna
    sh.add_geom(
        name="exo_barra_pierna",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=np.r_[lat * 0.075, c_p + lat * exo.r_manguito_pierna],
        size=[0.011, 0, 0],
        rgba=negro,
        **vis,
    )
    sh.add_geom(
        name="exo_manguito_pierna",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=np.r_[c_p - u_pierna * 0.03, c_p + u_pierna * 0.03],
        size=[exo.r_manguito_pierna, 0, 0],
        rgba=azul,
        **vis,
    )
    sh.add_site(
        name="imu_pierna",
        pos=c_p + lat * (exo.r_manguito_pierna + 0.01),
        size=[0.012, 0, 0],
        rgba=[1, 0.6, 0, 1],
        group=1,
    )
    sh.mass = exo.masa_pierna
    sh.ipos, sh.fullinertia = _inercia_puntual(
        [exo.masa_pierna], [c_p * 0.6 + lat * 0.05]
    )
    sh.explicitinertial = True

    # actuador ideal de torque en el eje de la rodilla (+ = flexión, - = extensión)
    act = spec.add_actuator(
        name="exo_rodilla", target=f"knee_angle_{L}", trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    act.gainprm[0] = 1.0
    act.ctrlrange = [-exo.tau_max, exo.tau_max]
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    # sensores: encoder de la bisagra, torque del actuador e IMUs en los manguitos
    sens = [
        (
            "exo_encoder_pos",
            mujoco.mjtSensor.mjSENS_JOINTPOS,
            _OBJ.mjOBJ_JOINT,
            f"knee_angle_{L}",
        ),
        (
            "exo_encoder_vel",
            mujoco.mjtSensor.mjSENS_JOINTVEL,
            _OBJ.mjOBJ_JOINT,
            f"knee_angle_{L}",
        ),
        (
            "exo_torque",
            mujoco.mjtSensor.mjSENS_ACTUATORFRC,
            _OBJ.mjOBJ_ACTUATOR,
            "exo_rodilla",
        ),
    ]
    for seg in ("muslo", "pierna"):
        sens += [
            (
                f"imu_{seg}_gyro",
                mujoco.mjtSensor.mjSENS_GYRO,
                _OBJ.mjOBJ_SITE,
                f"imu_{seg}",
            ),
            (
                f"imu_{seg}_acc",
                mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                _OBJ.mjOBJ_SITE,
                f"imu_{seg}",
            ),
        ]
    for nombre, tipo, objtype, obj in sens:
        spec.add_sensor(name=nombre, type=tipo, objtype=objtype, objname=obj)


def agregar_escalera(spec: mujoco.MjSpec, escalera: Escalera) -> None:
    """Escalones como cajas visuales (no colisionan; la cinemática viene del .mot)."""
    for i, e in enumerate(escalera.escalones):
        spec.worldbody.add_geom(
            name=f"escalon_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=e.centro,
            size=e.semiejes,
            euler=[0, 0, e.yaw],
            rgba=[0.62, 0.5, 0.36, 1],
            contype=0,
            conaffinity=0,
            group=0,
        )


def construir_modelo(
    sujeto: Sujeto, exo: Exo | None, escalera: Escalera | None = None
) -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    """myofullbody escalado + sitios de contacto + exoesqueleto (opcional) + escalera (opcional)."""
    spec = myo_sim.load_spec("myofullbody")
    escalar_sujeto(spec, sujeto)
    m0 = spec.compile()
    agregar_sitios_contacto(spec, m0)
    if exo is not None:
        agregar_exo(spec, m0, exo)
    if escalera is not None:
        agregar_escalera(spec, escalera)
    return spec, spec.compile()


def exportar_xml(spec: mujoco.MjSpec, ruta: str) -> mujoco.MjModel:
    """Guarda el modelo en XML y verifica que cargue.

    myofullbody compone los brazos derecho e izquierdo con las mismas clases por defecto (`myoarm*`):
    `to_xml` las escribe dos veces. Se quitan las copias, que solo difieren en el material de los geoms
    de colisión (ocultos); cualquier otra diferencia da error.
    """
    import copy as _copy
    import xml.etree.ElementTree as ET

    def firma(e: ET.Element) -> bytes:
        e = _copy.deepcopy(e)
        for x in e.iter():
            x.attrib.pop("material", None)
        return ET.tostring(e)

    # inercias planas de las mallas (A + B = C): el redondeo del XML puede violar la desigualdad;
    # se suben 1e-5 (relativo) los dos momentos menores solo para escribir el archivo
    originales = {}
    for b in spec.bodies:
        if b.explicitinertial and np.isnan(b.fullinertia[0]):
            I = _desigualdad_inercia(b.inertia, 1e-5)
            if not np.array_equal(I, b.inertia):
                originales[b.name] = np.array(b.inertia)
                b.inertia = I
    try:
        raiz = ET.fromstring(spec.to_xml())
    finally:
        for n, I in originales.items():
            spec.body(n).inertia = I
    if spec.compiler.balanceinertia:  # to_xml no escribe esta opción del compilador
        raiz.find("compiler").set("balanceinertia", "true")
    vistos = {}
    for padre in list(raiz.iter()):
        for hijo in list(padre):
            if hijo.tag == "default" and "class" in hijo.attrib:
                txt = firma(hijo)
                if hijo.attrib["class"] in vistos:
                    if vistos[hijo.attrib["class"]] != txt:
                        raise ValueError(
                            f"clase por defecto repetida y distinta: {hijo.attrib['class']}"
                        )
                    padre.remove(hijo)
                else:
                    vistos[hijo.attrib["class"]] = txt
    xml = ET.tostring(raiz, encoding="unicode")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(xml + "\n")  # salto final: lo exige el hook end-of-file-fixer
    return mujoco.MjModel.from_xml_path(str(ruta))


def fijar_masa_exo(
    model: mujoco.MjModel, data: mujoco.MjData, exo: Exo, factor: float
) -> None:
    """Escala la masa del exo en el modelo compilado (barridos de sensibilidad sin recompilar)."""
    nominal = {
        "exo_muslo": exo.masa_motor + exo.masa_muslo,
        "exo_pierna": exo.masa_pierna,
    }
    for nombre, m_nom in nominal.items():
        b = mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, nombre)
        m_new = max(m_nom * factor, 1e-6)
        model.body_inertia[b] *= m_new / model.body_mass[b]
        model.body_mass[b] = m_new
    mujoco.mj_setConst(model, data)


def inercia_pierna(
    model: mujoco.MjModel, lado: str = "r", con_exo: bool = False
) -> tuple[float, float]:
    """Masa e inercia de pierna + pie respecto al eje de la rodilla, en la pose neutra (como Winter)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    raiz = mujoco.mj_name2id(model, _OBJ.mjOBJ_BODY, f"tibia_{lado}")
    j = mujoco.mj_name2id(model, _OBJ.mjOBJ_JOINT, f"knee_angle_{lado}")
    eje, o = data.xaxis[j], data.xanchor[j]
    m = I = 0.0
    for b in range(model.nbody):
        p = b
        while p not in (0, raiz):
            p = model.body_parentid[p]
        if p != raiz or (not con_exo and model.body(b).name.startswith("exo_")):
            continue
        R = data.ximat[b].reshape(3, 3)
        r = data.xipos[b] - o
        r -= eje * (r @ eje)
        m += model.body_mass[b]
        I += eje @ R @ np.diag(model.body_inertia[b]) @ R.T @ eje + model.body_mass[
            b
        ] * (r @ r)
    return float(m), float(I)
