"""Video de la subida con el exoesqueleto: render de MuJoCo + panel con las curvas de la rodilla."""

from __future__ import annotations

from pathlib import Path

import imageio
import mujoco
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from control import ASISTENCIA, ESTADOS, Simulacion
from dinamica import ResultadoID

GRIS, NARANJA = np.array([0.3, 0.3, 0.3, 1.0]), np.array([1.0, 0.45, 0.0, 1.0])


def _fuente(tam: int) -> ImageFont.ImageFont:
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def _panel(r: ResultadoID, sim: Simulacion, t0: float, t1: float, alto: int) -> tuple[np.ndarray, callable]:
    """Panel estático con las curvas; devuelve la imagen y la función tiempo -> píxel x."""
    fig = Figure(figsize=(alto / 100, alto / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots(2, 1, sharex=True)
    sel = (r.t >= t0) & (r.t <= t1)
    t = r.t[sel]
    ax[0].plot(t, np.rad2deg(r.theta[sel]), c="k")
    ax[0].set_ylabel("rodilla [°]")
    m_req, m_bio, exo = -r.tau_rodilla[sel], -(r.tau_rodilla - sim.tau_exo)[sel], -sim.tau_exo[sel]
    ax[1].plot(t, m_req, c="0.5", label="requerido")
    ax[1].plot(t, m_bio, c="tab:blue", label="biológico con exo")
    ax[1].plot(t, exo, c="tab:orange", label="exo")
    ax[1].set_ylabel("momento extensor [Nm]")
    ax[1].set_xlabel("t [s]")
    ax[1].legend(fontsize=7, loc="upper right")
    for a in ax:
        on = (sim.estado[sel] == ASISTENCIA).astype(int)
        for i0, i1 in zip(np.where(np.diff(np.r_[0, on]) == 1)[0], np.where(np.diff(np.r_[on, 0]) == -1)[0]):
            a.axvspan(t[i0], t[i1], color="tab:orange", alpha=0.15, lw=0)
        a.grid(alpha=0.3)
    fig.tight_layout()
    canvas.draw()
    img = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    x0, x1 = (ax[1].transData.transform([(t0, 0), (t1, 0)])[:, 0]).round().astype(int)
    return img, lambda tt: int(x0 + (x1 - x0) * (tt - t0) / (t1 - t0))


def renderizar(model: mujoco.MjModel, Q: np.ndarray, r: ResultadoID, sim: Simulacion, fs: float,
               ruta: str | Path, t0: float, t1: float, fps: int = 30, velocidad: float = 1.0,
               primer_plano: bool = False, ancho: int = 640, alto: int = 480) -> Path:
    """Escribe el mp4: escena (izquierda) y panel de curvas con cursor (derecha)."""
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, alto, ancho)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = (1.1, 65, -5) if primer_plano else (3.1, 75, -6)
    opt = mujoco.MjvOption()
    ind = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "exo_indicador")
    rodilla = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tibia_r")
    panel, x_de = _panel(r, sim, t0, t1, alto)
    fuente = _fuente(18)
    tau_max = max(np.abs(sim.tau_motor).max(), 1e-6)
    frames = []
    for tt in np.arange(t0, t1, velocidad / fps):
        k = min(int(round(tt * fs)), len(Q) - 1)
        data.qpos[:] = Q[k]
        mujoco.mj_forward(model, data)
        model.geom_rgba[ind] = GRIS + (NARANJA - GRIS) * min(1.0, abs(sim.tau_motor[k]) / tau_max)
        cam.lookat[:] = data.xpos[rodilla] if primer_plano else [Q[k, 0] + 0.15, Q[k, 1], Q[k, 2] - 0.05]
        rend.update_scene(data, camera=cam, scene_option=opt)
        img = Image.fromarray(rend.render())
        dib = ImageDraw.Draw(img)
        txt = (f"t = {tt:4.2f} s   rodilla = {np.rad2deg(r.theta[k]):4.0f}°\n"
               f"estado: {ESTADOS[int(sim.estado[k])]}\n"
               f"torque exo = {-sim.tau_exo[k]:5.1f} Nm (extensor)")
        dib.multiline_text((12, 10), txt, fill=(255, 255, 255), font=fuente, stroke_width=2, stroke_fill=(0, 0, 0))
        pan = panel.copy()
        x = np.clip(x_de(tt), 0, pan.shape[1] - 2)
        pan[:, x:x + 2] = (200, 0, 0)
        frames.append(np.hstack([np.asarray(img), pan]))
    model.geom_rgba[ind] = GRIS
    ruta = Path(ruta)
    imageio.mimwrite(ruta, frames, fps=fps, macro_block_size=8)
    return ruta
