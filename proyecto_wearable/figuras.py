"""Estilo común de las figuras por ciclo: media ± rango, ventana de asistencia y barras con las fases de la subida."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dinamica import ResultadoID

FONDO, AZUL, GRIS_TXT = "#fafaf8", "#2a76d2", "#8a8a85"
# rcParams del estilo; se aplican con plt.rc_context(RC) solo a las figuras de fases
RC = {
    "figure.facecolor": FONDO,
    "axes.facecolor": FONDO,
    "savefig.facecolor": FONDO,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#b5b5b0",
    "axes.grid": True,
    "grid.color": "#e3e3e0",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": GRIS_TXT,
    "ytick.color": GRIS_TXT,
    "ytick.left": False,
    "axes.labelcolor": "#444444",
    "axes.titlelocation": "left",
    "axes.titlesize": 13,
    "legend.frameon": False,
}

EVENTOS = ("despegue izq.", "contacto izq.", "despegue der.", "flexión máx.")
X_LABEL = "Ciclo de subida de la pierna derecha (%)"


def _cambios(m: np.ndarray, signo: int) -> np.ndarray:
    return np.where(np.diff(m.astype(int)) == signo)[0] + 1


def eventos(r: ResultadoID, ciclos: list[tuple[int, int]]) -> np.ndarray:
    """Eventos de cada ciclo en % del ciclo -> matriz (ciclos, 4) en el orden de EVENTOS (nan si falta)."""
    filas = []
    for a, b in ciclos:
        n = b - a
        off_l, on_l, off_r = (
            _cambios(r.apoyo_l[a:b], -1),
            _cambios(r.apoyo_l[a:b], 1),
            _cambios(r.apoyo_r[a:b], -1),
        )
        e = np.full(4, np.nan)
        if len(off_l):
            e[0] = off_l[0]
            on_l = on_l[on_l > off_l[0]]
        if len(on_l):
            e[1] = on_l[0]
        if len(off_r):
            e[2] = off_r[0]
            e[3] = off_r[0] + np.argmax(
                r.theta[a + off_r[0] : b]
            )  # máxima flexión en el balanceo
        filas.append(100 * e / n)
    return np.array(filas)


def fases(
    ev: np.ndarray, fin_pull_up: float
) -> list[tuple[str, float, float, str, str]]:
    """Fases de la subida (McFadyen y Winter, 1988): (nombre, inicio %, fin %, color, color del texto).

    El pull-up va del despegue contralateral al fin de la ventana de asistencia medida.
    """
    d_izq, _, d_der, flex = ev
    return [
        ("Aceptación\nde peso", 0, d_izq, "#c2c2b6", "#222222"),
        ("Pull up", d_izq, fin_pull_up, AZUL, "white"),
        ("Avance", fin_pull_up, d_der, "#a3c4ef", "#222222"),
        ("Despeje\ndel pie", d_der, flex, "#545350", "white"),
        ("Colocación\ndel pie", flex, 100, "#8a8985", "white"),
    ]


def ejes(fig: Figure, alturas: list[float]) -> tuple[list[Axes], Axes, Axes]:
    """Ejes para curvas (uno por altura) + dos filas de barras (fases y apoyo/balanceo) con eje x común."""
    gs = fig.add_gridspec(
        len(alturas) + 2,
        1,
        height_ratios=[*alturas, 0.13 * sum(alturas), 0.08 * sum(alturas)],
        hspace=0.12,
    )
    curvas = [fig.add_subplot(gs[i]) for i in range(len(alturas))]
    ax_fase, ax_apoyo = fig.add_subplot(gs[-2]), fig.add_subplot(gs[-1])
    for ax in curvas:
        ax.set_xlim(0, 100)
        ax.tick_params(labelbottom=False)
        ax.spines["bottom"].set_visible(True)
    for ax in (ax_fase, ax_apoyo):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(False)
    ax_fase.tick_params(bottom=False, labelbottom=False)
    return curvas, ax_fase, ax_apoyo


def _rotulo(ax: Axes, x0: float, x1: float, texto: str, color: str, tam: float) -> None:
    """Texto centrado en la barra; si no cabe se achica, luego se abrevia y, como último recurso, se oculta."""
    t = ax.text(
        (x0 + x1) / 2,
        0.5,
        texto,
        ha="center",
        va="center",
        color=color,
        fontsize=tam,
        linespacing=1.0,
    )
    rend = ax.figure.canvas.get_renderer()
    ancho = (
        abs(ax.transData.transform((x1, 0))[0] - ax.transData.transform((x0, 0))[0])
        * 0.92
    )
    for txt in (texto, texto.split()[0][:5] + "."):
        t.set_text(txt)
        t.set_fontsize(tam)
        w = t.get_window_extent(rend).width
        if w <= ancho or tam * ancho / w >= 0.8 * tam:
            t.set_fontsize(min(tam, tam * ancho / w))
            return
    t.set_fontsize(tam * ancho / w)
    t.set_visible(tam * ancho / w >= 4.5)


def barras(
    ax_fase: Axes,
    ax_apoyo: Axes,
    ev: np.ndarray,
    fin_pull_up: float,
    tam: float = 9,
    xlabel: str | None = None,
) -> None:
    """Dibuja las fases y la división apoyo/balanceo (separadas por el despegue derecho)."""
    gap = 0.25
    for nombre, x0, x1, c, ct in fases(ev, fin_pull_up):
        ax_fase.barh(0.5, x1 - x0 - gap, left=x0 + gap / 2, height=0.8, color=c)
        _rotulo(ax_fase, x0, x1, nombre, ct, tam)
    d_der = ev[2]
    for nombre, x0, x1, c, ct in [
        (f"Apoyo ({d_der:.0f} %)", 0, d_der, "#e0dfd8", "#222222"),
        (f"Balanceo ({100 - d_der:.0f} %)", d_der, 100, "#8a8985", "white"),
    ]:
        ax_apoyo.barh(0.5, x1 - x0 - gap, left=x0 + gap / 2, height=0.8, color=c)
        _rotulo(ax_apoyo, x0, x1, nombre, ct, tam)
    ax_apoyo.set_xticks(np.arange(0, 101, 20))
    ax_apoyo.tick_params(axis="x", length=0, pad=6)
    ax_apoyo.set_xlabel(
        xlabel
        if xlabel is not None
        else f"{X_LABEL}   punteado = {', '.join(EVENTOS[:3])}",
        color="#444444",
    )


def marcar(ax: Axes, ev: np.ndarray) -> None:
    """Líneas punteadas en el despegue izquierdo, contacto izquierdo y despegue derecho."""
    for x in ev[:3]:
        ax.axvline(x, c="#666666", ls=":", lw=0.9)


def ventana(
    ax: Axes,
    x0: float,
    x1: float,
    texto: str | None = "ventana de\nasistencia",
    tam: float = 9,
) -> None:
    """Franja azul clara de la ventana de asistencia, con su rótulo arriba."""
    ax.axvspan(x0, x1, color=AZUL, alpha=0.11, lw=0)
    if texto:
        ax.text(
            (x0 + x1) / 2,
            0.97,
            texto,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color="#555555",
            fontsize=tam,
            linespacing=1.0,
        )


def curva(
    ax: Axes,
    x: np.ndarray,
    Y: np.ndarray,
    color: str,
    label: str | None = None,
    lw: float = 2.2,
) -> None:
    """Media de los ciclos (línea) y rango entre ciclos (banda)."""
    ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.18, lw=0)
    ax.plot(x, Y.mean(0), c=color, lw=lw, label=label)
