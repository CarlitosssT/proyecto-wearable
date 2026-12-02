"""Visor interactivo de MuJoCo: reproduce la subida con el exoesqueleto en bucle.

Uso (con el entorno wearable activo, desde esta carpeta, después de correr el notebook):
    python visor.py            # velocidad real
    python visor.py 0.3        # cámara lenta (30 %)

Es una reproducción: la cinemática es la medida (.mot) y el exo no la cambia, así que los botones de
simulación del visor (Run/Pause, Reset) no hacen nada. Teclas propias:
    espacio      pausa / sigue
    <- / ->      retrocede / avanza 20 ms (en pausa)
    flecha arriba / abajo   x2 / /2 la velocidad
    Enter        cámara que sigue al sujeto / cámara libre
    Retroceso    vuelve al inicio de la subida
Mouse: botón izquierdo gira, derecho mueve, rueda acerca (con la cámara libre se puede mover a cualquier lado).
El indicador del motor se pone naranja cuando el exo da torque.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from control import ESTADOS
from modelo import Escalera, Escalon, Exo, Sujeto, construir_modelo
from video import GRIS, NARANJA

RES = Path(__file__).parent / "resultados" / "simulacion.npz"
T_INICIO = 2.3  # s, un poco antes del primer paso de subida
PASO = 0.02  # s por pulsación de flecha en pausa
# códigos GLFW; las letras no se usan porque el visor ya las asigna a opciones de visualización
ESPACIO, DERECHA, IZQUIERDA, ABAJO, ARRIBA, RETROCESO = 32, 262, 263, 264, 265, 259
ENTER = (257, 335)  # Enter del teclado y del teclado numérico


@dataclass
class Reproduccion:
    """Estado de la reproducción, modificado por las teclas (hilo del visor)."""

    duracion: float
    t: float = T_INICIO
    velocidad: float = 1.0
    pausa: bool = False
    seguir: bool = True

    def tecla(self, k: int) -> None:
        if k == ESPACIO:
            self.pausa = not self.pausa
        elif k in (DERECHA, IZQUIERDA) and self.pausa:
            self.t = (self.t + (PASO if k == DERECHA else -PASO)) % self.duracion
        elif k == ARRIBA:
            self.velocidad = min(self.velocidad * 2, 4.0)
        elif k == ABAJO:
            self.velocidad = max(self.velocidad / 2, 1 / 16)
        elif k in ENTER:
            self.seguir = not self.seguir
        elif k == RETROCESO:
            self.t = T_INICIO


def main(velocidad: float = 1.0) -> None:
    z = np.load(RES)
    esc = Escalera(
        [
            Escalon(c, s, y)
            for c, s, y in zip(z["esc_centro"], z["esc_semiejes"], z["esc_yaw"])
        ]
    )
    _, model = construir_modelo(Sujeto(), Exo(), esc)
    data = mujoco.MjData(model)
    Q, tau, fs = z["Q"], z["tau_motor"], float(z["fs"])
    estado = (
        z["estado"] if "estado" in z.files else None
    )  # simulacion.npz anteriores no lo guardan
    ind = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "exo_indicador")
    rodilla = model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")
    ]
    tau_max = max(np.abs(tau).max(), 1e-6)
    rep = Reproduccion(duracion=len(Q) / fs, velocidad=velocidad)
    ayuda = (
        "espacio: pausa | <- ->: cuadro a cuadro | arriba/abajo: velocidad | "
        "Enter: cámara que sigue / libre | Retroceso: reiniciar"
    )

    with mujoco.viewer.launch_passive(model, data, key_callback=rep.tecla) as v:
        with v.lock():
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.0, 75, -8
        ultimo = time.perf_counter()
        while v.is_running():
            ahora = time.perf_counter()
            if not rep.pausa:
                rep.t = (rep.t + (ahora - ultimo) * rep.velocidad) % rep.duracion
            ultimo = ahora
            k = min(int(rep.t * fs), len(Q) - 1)
            with v.lock():
                data.qpos[:] = Q[k]
                mujoco.mj_forward(model, data)
                model.geom_rgba[ind] = GRIS + (NARANJA - GRIS) * min(
                    1.0, abs(tau[k]) / tau_max
                )
                if rep.seguir:
                    v.cam.lookat[:] = [Q[k, 0] + 0.15, Q[k, 1], Q[k, 2] - 0.05]
            fase = ESTADOS[int(estado[k])] if estado is not None else "-"
            v.set_texts(
                [
                    (
                        int(mujoco.mjtFont.mjFONT_NORMAL),
                        int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                        "t\nrodilla\nestado\ntorque exo\nvelocidad\ncámara",
                        f"{rep.t:5.2f} s{'  (pausa)' if rep.pausa else ''}\n{np.rad2deg(Q[k, rodilla]):4.0f}°\n{fase}\n"
                        f"{-tau[k]:5.1f} Nm (extensor)\nx{rep.velocidad:g}\n{'sigue' if rep.seguir else 'libre'}",
                    ),
                    (
                        int(mujoco.mjtFont.mjFONT_NORMAL),
                        int(mujoco.mjtGridPos.mjGRID_BOTTOMLEFT),
                        ayuda,
                        "",
                    ),
                ]
            )
            v.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
