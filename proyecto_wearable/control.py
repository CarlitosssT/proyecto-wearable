"""Controlador del exoesqueleto (máquina de estados + perfil de torque por posición) y modelo del actuador."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

BALANCEO, APOYO, ASISTENCIA, FIN_APOYO = 0, 1, 2, 3
ESTADOS = {BALANCEO: "balanceo", APOYO: "apoyo", ASISTENCIA: "asistencia", FIN_APOYO: "fin de apoyo"}


@dataclass
class ParamControl:
    """Parámetros de la estrategia de asistencia (unidades de la articulación)."""

    tau_pico: float = 25.0          # Nm, asistencia: 15-25 Nm (30-50 % de ~51 Nm); se dimensiona con el máximo
    tau_sat: float = 30.0           # Nm, saturación de software (1.2 x 25 Nm)
    theta_off: float = 20.0         # °, sin torque por debajo de este ángulo (sin hiperextensión)
    w_on: float = 30.0              # °/s de extensión que dispara la asistencia
    w_off: float = 10.0             # °/s: por debajo termina la extensión (o si la rodilla flexiona)
    rampa: float = 0.2              # fracción del recorrido para subir / bajar el torque
    retardo: float = 0.0            # s, latencia total sensor -> torque
    umbral_contacto: float = 0.05   # fracción del peso para detectar apoyo (plantilla FSR)
    forma: str = "trapecio"         # "trapecio" o "biomimetico" (tabla del momento biológico medio)
    tabla: np.ndarray | None = None  # forma biomimética: valores 0-1 en x = 0, 1/(n-1), ..., 1


@dataclass
class ParamActuador:
    """Actuador visto desde la rodilla. Los valores del motor elegido salen de `catalogo.actuador()`."""

    tau_pico: float               # Nm, torque pico a la salida
    w_vacio: float                # rad/s, velocidad sin carga a la salida
    J_ref: float                  # kg m², inercia del rotor reflejada (J_m N²)
    b: float                      # Nm s/rad, amortiguamiento viscoso reflejado
    tau_c: float                  # Nm, fricción de Coulomb reflejada (backdrive)
    f_corte: float = 30.0         # Hz, ancho de banda del lazo de torque
    curva_w: np.ndarray | None = None    # rad/s, envolvente torque-velocidad del fabricante
    curva_tau: np.ndarray | None = None  # Nm (sin curva: recta tau_pico -> w_vacio)

    def torque_max(self, w: float) -> float:
        """Torque disponible como motor a la velocidad |w|."""
        if self.curva_w is not None:
            return float(np.interp(abs(w), self.curva_w, self.curva_tau, right=0.0))
        return self.tau_pico * max(0.0, 1 - abs(w) / self.w_vacio)


def perfil(x: float, rampa: float) -> float:
    """Trapecio suavizado en x en [0, 1]: sube y baja con cosenos en las fracciones `rampa`."""
    if x <= 0 or x >= 1:
        return 0.0
    if x < rampa:
        return 0.5 * (1 - np.cos(np.pi * x / rampa))
    if x > 1 - rampa:
        return 0.5 * (1 - np.cos(np.pi * (1 - x) / rampa))
    return 1.0


class ControladorFSM:
    """Estima la fase con encoder (θ, dθ/dt) y plantilla de contacto, y pide torque extensor en el pull-up."""

    def __init__(self, p: ParamControl, fs: float, masa: float):
        self.p, self.peso = p, masa * 9.81
        self.cola = deque(maxlen=int(round(p.retardo * fs)) + 1)
        self.estado, self.theta_on, self.armado = BALANCEO, 0.0, False

    def paso(self, theta: float, dtheta: float, fz_pie: float) -> tuple[float, int]:
        """Una iteración: (torque pedido en Nm, + = flexor; estado). Usa la muestra con retardo."""
        self.cola.append((np.rad2deg(theta), np.rad2deg(dtheta), fz_pie))
        th, dth, fz = self.cola[0]
        p, contacto = self.p, fz > self.p.umbral_contacto * self.peso
        if not contacto:
            self.estado = BALANCEO
        elif self.estado == BALANCEO:
            self.estado, self.armado = APOYO, False
        elif self.estado == APOYO:
            # se arma tras la pausa de aceptación de carga: la extensión del final del balanceo no dispara
            self.armado |= dth > -p.w_off
            if self.armado and dth < -p.w_on and th > p.theta_off + 5:
                self.estado, self.theta_on = ASISTENCIA, th
        elif self.estado == ASISTENCIA and (th <= p.theta_off or dth > -p.w_off):
            self.estado = FIN_APOYO
        tau = 0.0
        if self.estado == ASISTENCIA:
            x = (self.theta_on - th) / max(self.theta_on - p.theta_off, 1e-6)
            if p.forma == "biomimetico" and p.tabla is not None:
                forma = np.interp(x, np.linspace(0, 1, len(p.tabla)), p.tabla) if 0 < x < 1 else 0.0
            else:
                forma = perfil(x, p.rampa)
            tau = -p.tau_pico * forma
        return float(np.clip(tau, -p.tau_sat, p.tau_sat)), self.estado


class Actuador:
    """Límite torque-velocidad, ancho de banda y resistencia al ser movido (inercia y fricción reflejadas)."""

    def __init__(self, p: ParamActuador, fs: float):
        self.p, self.a, self.tau = p, np.exp(-2 * np.pi * p.f_corte / fs), 0.0

    def paso(self, tau_cmd: float, w: float, dw: float) -> tuple[float, float]:
        """(torque del motor, torque neto sobre la rodilla) para la velocidad y aceleración de la rodilla."""
        p = self.p
        lim = p.torque_max(w) if tau_cmd * w > 0 else p.tau_pico
        self.tau = self.a * self.tau + (1 - self.a) * float(np.clip(tau_cmd, -lim, lim))
        resistencia = -(p.J_ref * dw + p.b * w + p.tau_c * np.tanh(w / 0.1))
        return self.tau, self.tau + resistencia


@dataclass
class Simulacion:
    """Registro del lazo de control (500 Hz) sobre la cinemática prescrita."""

    t: np.ndarray
    estado: np.ndarray
    tau_cmd: np.ndarray
    tau_motor: np.ndarray
    tau_exo: np.ndarray       # neto sobre la rodilla (motor + resistencia)
    theta_sensor: np.ndarray  # lo que lee el encoder (sensor del modelo)
    armado: np.ndarray        # 1 si la FSM ya pasó la aceptación de carga y puede disparar la asistencia


def simular(model: mujoco.MjModel, Q: np.ndarray, V: np.ndarray, A_rodilla: np.ndarray, fz_pie: np.ndarray,
            fs: float, pc: ParamControl, pa: ParamActuador | None, asistir: bool = True) -> Simulacion:
    """Corre el controlador en el lazo de MuJoCo: sensores del modelo -> FSM -> actuador -> ctrl."""
    data = mujoco.MjData(model)
    act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "exo_rodilla")
    sen = {n: model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, n)]
           for n in ("exo_encoder_pos", "exo_encoder_vel")}
    ctrl = ControladorFSM(pc, fs, float(model.body_mass.sum()))
    actuador = Actuador(pa, fs) if pa is not None else None
    N = len(Q)
    out = {k: np.zeros(N) for k in ("estado", "tau_cmd", "tau_motor", "tau_exo", "theta_sensor", "armado")}
    for k in range(N):
        data.qpos[:], data.qvel[:] = Q[k], V[k]
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_sensorPos(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_sensorVel(model, data)
        th, dth = data.sensordata[sen["exo_encoder_pos"]], data.sensordata[sen["exo_encoder_vel"]]
        tau_cmd, estado = ctrl.paso(th, dth, fz_pie[k])
        tau_cmd = tau_cmd if asistir else 0.0
        if actuador is None:
            tau_m = tau_net = tau_cmd
        else:
            tau_m, tau_net = actuador.paso(tau_cmd, dth, A_rodilla[k])
        data.ctrl[act] = tau_m
        for key, val in zip(out, (estado, tau_cmd, tau_m, tau_net, th, ctrl.armado and estado == APOYO)):
            out[key][k] = val
    return Simulacion(t=np.arange(N) / fs, **out)
