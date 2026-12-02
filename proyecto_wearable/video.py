"""Video de la subida con el exoesqueleto: render de MuJoCo + panel por ciclo con las fases de la subida."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable

import imageio
import matplotlib as mpl
import mujoco
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

import figuras
from control import ASISTENCIA, ESTADOS, Simulacion
from dinamica import ResultadoID
from evaluacion import VENTANA, normalizar

GRIS, NARANJA = np.array([0.3, 0.3, 0.3, 1.0]), np.array([1.0, 0.45, 0.0, 1.0])
PCT = np.linspace(0, 100, 101)


def _fuente(tam: int) -> ImageFont.ImageFont:
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def _panel(
    r: ResultadoID,
    sim: Simulacion,
    ciclos: list[tuple[int, int]],
    alto: int,
    destacar: int | None,
) -> tuple[np.ndarray, Callable[[float], int]]:
    """Panel estático normalizado por ciclo, con las fases de la subida; destaca el ciclo `destacar`.

    Con `destacar` = None todos los ciclos se ven igual y las fases son las medias.
    Devuelve la imagen y la función % del ciclo -> píxel x del cursor.
    """
    with mpl.rc_context(figuras.RC):
        fig = Figure(figsize=(1.3 * alto / 100, alto / 100), dpi=100)
        canvas = FigureCanvasAgg(fig)
        (ax_r, ax_m), ax_f, ax_a = figuras.ejes(fig, [2.0, 2.0])
        fig.subplots_adjust(left=0.11, right=0.98, top=0.94, bottom=0.1)
        ev = figuras.eventos(r, ciclos)
        ev = ev.mean(0) if destacar is None else ev[destacar]
        fin_pull_up = 100 * VENTANA[1]
        figuras.ventana(ax_r, 100 * VENTANA[0], fin_pull_up, tam=7)
        if destacar is not None:  # asistencia de la FSM en este ciclo
            on = np.where(
                normalizar(sim.estado, ciclos, discreto=True)[destacar] == ASISTENCIA
            )[0]
            if len(on):
                ax_m.axvspan(
                    PCT[on[0]],
                    PCT[on[-1]],
                    color="tab:orange",
                    alpha=0.15,
                    lw=0,
                    label="asistencia (FSM)",
                )
        series = [
            (ax_r, np.rad2deg(r.theta), figuras.AZUL, "rodilla"),
            (ax_m, -r.tau_rodilla, "0.45", "requerido"),
            (ax_m, -(r.tau_rodilla - sim.tau_exo), figuras.AZUL, "biológico con exo"),
            (ax_m, -sim.tau_exo, "tab:orange", "exo"),
        ]
        for ax, y, c, nombre in series:
            for i, yi in enumerate(normalizar(y, ciclos)):
                fuerte = destacar is None or i == destacar
                ax.plot(
                    PCT,
                    yi,
                    c=c,
                    lw=2.0 if destacar == i else 1.2,
                    alpha=1.0 if fuerte else 0.25,
                    label=nombre if i == (destacar or 0) and ax is ax_m else None,
                )
        for ax in (ax_r, ax_m):
            figuras.marcar(ax, ev)
            ax.tick_params(labelsize=7)
        ax_m.axhline(0, c="#999999", lw=0.6)
        ax_r.set_ylabel("rodilla [°]", fontsize=8)
        ax_m.set_ylabel("momento extensor [Nm]", fontsize=8)
        ax_r.set_title(
            f"ciclo {destacar + 1}" if destacar is not None else "ciclos de subida",
            fontsize=10,
        )
        ax_m.legend(fontsize=6.5, loc="upper right", ncol=2)
        figuras.barras(ax_f, ax_a, ev, fin_pull_up, tam=6.5, xlabel=figuras.X_LABEL)
        ax_a.tick_params(labelsize=7)
        ax_a.xaxis.label.set_fontsize(8)
        canvas.draw()
    img = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    x0, x1 = ax_m.transData.transform([(0, 0), (100, 0)])[:, 0].round().astype(int)
    return img, lambda p: int(x0 + (x1 - x0) * p / 100)


def renderizar(
    model: mujoco.MjModel,
    Q: np.ndarray,
    r: ResultadoID,
    sim: Simulacion,
    fs: float,
    ruta: str | Path,
    t0: float,
    t1: float,
    ciclos: list[tuple[int, int]],
    fps: int = 30,
    velocidad: float = 1.0,
    primer_plano: bool = False,
    ancho: int = 640,
    alto: int = 480,
) -> Path:
    """Escribe el mp4: escena (izquierda) y panel por ciclo con cursor en el % del ciclo actual (derecha)."""
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, alto, ancho)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = (
        (1.1, 65, -5) if primer_plano else (3.1, 75, -6)
    )
    opt = mujoco.MjvOption()
    ind = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "exo_indicador")
    rodilla = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tibia_r")
    paneles = {k: _panel(r, sim, ciclos, alto, k) for k in [None, *range(len(ciclos))]}
    fuente = _fuente(18)
    tau_max = max(np.abs(sim.tau_motor).max(), 1e-6)
    frames = []
    for tt in np.arange(t0, t1, velocidad / fps):
        k = min(int(round(tt * fs)), len(Q) - 1)
        data.qpos[:] = Q[k]
        mujoco.mj_forward(model, data)
        model.geom_rgba[ind] = GRIS + (NARANJA - GRIS) * min(
            1.0, abs(sim.tau_motor[k]) / tau_max
        )
        cam.lookat[:] = (
            data.xpos[rodilla]
            if primer_plano
            else [Q[k, 0] + 0.15, Q[k, 1], Q[k, 2] - 0.05]
        )
        rend.update_scene(data, camera=cam, scene_option=opt)
        # ciclo en curso y % del ciclo (None fuera de los ciclos de subida)
        c = next((i for i, (a, b) in enumerate(ciclos) if a <= k < b), None)
        pct = (
            100 * (k - ciclos[c][0]) / (ciclos[c][1] - ciclos[c][0])
            if c is not None
            else None
        )
        img = Image.fromarray(rend.render())
        dib = ImageDraw.Draw(img)
        fase = (
            f"ciclo {c + 1}: {pct:3.0f} % del ciclo"
            if c is not None
            else "fuera de los ciclos de subida"
        )
        txt = (
            f"t = {tt:4.2f} s   rodilla = {np.rad2deg(r.theta[k]):4.0f}°\n{fase}\n"
            f"estado: {ESTADOS[int(sim.estado[k])]}\n"
            f"torque exo = {-sim.tau_exo[k]:5.1f} Nm (extensor)"
        )
        dib.multiline_text(
            (12, 10),
            txt,
            fill=(255, 255, 255),
            font=fuente,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        panel, x_de = paneles[c]
        pan = panel.copy()
        if pct is not None:
            x = int(np.clip(x_de(pct), 0, pan.shape[1] - 2))
            pan[:, x : x + 2] = (200, 0, 0)
        frames.append(np.hstack([np.asarray(img), pan]))
    model.geom_rgba[ind] = GRIS
    ruta = Path(ruta)
    imageio.mimwrite(ruta, frames, fps=fps, macro_block_size=8)
    return ruta
