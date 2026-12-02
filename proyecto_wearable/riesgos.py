"""Análisis de riesgos centrado en la persona usuaria: fallas inyectadas en el lazo y matriz de riesgos (ISO 14971)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

import control
import evaluacion
from control import ParamActuador, ParamControl, Simulacion
from dinamica import ResultadoID

# escalas cualitativas (juicio de ingeniería; se revisan con pruebas en personas)
SEVERIDAD = {1: "despreciable", 2: "menor", 3: "seria", 4: "crítica"}
PROBABILIDAD = {1: "improbable", 2: "remota", 3: "ocasional", 4: "frecuente"}


def nivel(r: int) -> str:
    """Aceptabilidad del riesgo S x P: <= 4 aceptable, 5-8 reducir tanto como sea posible, >= 9 inaceptable."""
    return "aceptable" if r <= 4 else ("reducir" if r <= 8 else "inaceptable")


def _falso_contacto(
    fz: np.ndarray, apoyo: np.ndarray, peso: float, fs: float, dur: float = 0.1
) -> np.ndarray:
    """Plantilla que marca contacto `dur` s a mitad de cada balanceo (rebote, pisada sobre un objeto)."""
    out = fz.copy()
    cambios = np.flatnonzero(np.diff(apoyo.astype(int))) + 1
    for a, b in zip(cambios[:-1], cambios[1:]):
        if not apoyo[a]:
            c, n = (a + b) // 2, int(dur * fs / 2)
            out[c - n : c + n] = peso
    return out


def escenarios_falla(
    model: mujoco.MjModel,
    Q: np.ndarray,
    V: np.ndarray,
    r: ResultadoID,
    fz: np.ndarray,
    fs: float,
    pc: ParamControl,
    pa: ParamActuador,
) -> dict[str, Simulacion]:
    """Corre el lazo con fallas de sensores, de latencia y de energía (mismo movimiento)."""
    peso = float(model.body_mass.sum()) * 9.81

    def sim(f, p=pc, **kw):
        return control.simular(model, Q, V, r.ddtheta, f, fs, p, pa, **kw)

    sims = {
        "normal": sim(fz),
        "plantilla pegada en contacto": sim(np.full_like(fz, peso)),
        "plantilla sin señal": sim(np.zeros_like(fz)),
    }
    for dur in (0.1, 0.25):
        sims[f"falso contacto en el balanceo ({1000 * dur:.0f} ms)"] = sim(
            _falso_contacto(fz, r.apoyo_r, peso, fs, dur)
        )
    for sesgo in (10, 20):
        sims[f"encoder +{sesgo}° (lee más flexión)"] = sim(
            fz, sesgo_encoder=np.deg2rad(sesgo)
        )
    sims["encoder -10° (lee menos flexión)"] = sim(fz, sesgo_encoder=-np.deg2rad(10))
    sims["retardo de 150 ms"] = sim(fz, replace(pc, retardo=0.15))
    sims["corte de energía (exo pasivo)"] = sim(fz, asistir=False)
    return sims


def resumen_fallas(
    sims: dict[str, Simulacion],
    r: ResultadoID,
    ciclos: list[tuple[int, int]],
    fs: float,
    ref: dict[str, float],
) -> pd.DataFrame:
    """Lo que siente la pierna en cada falla: torque en el balanceo, cerca de la extensión completa y beneficio.

    Los torques se buscan en toda la toma (una falla puede actuar antes del primer ciclo contado); el
    beneficio se promedia en los ciclos.
    """
    bal, th = ~r.apoyo_r, np.rad2deg(r.theta)
    filas = {}
    for nombre, s in sims.items():
        ext = np.clip(-s.tau_motor, 0, None)  # torque extensor del motor
        m = evaluacion.metricas(r, s.tau_exo, ciclos, fs)
        empuja = ext > 5
        filas[nombre] = {
            "torque extensor máx en el balanceo [Nm]": ext[bal].max(),
            "torque extensor máx con rodilla < 20° [Nm]": ext[th < 20].max(),
            "ángulo mínimo con más de 5 Nm extensor [°]": th[empuja].min()
            if empuja.any()
            else np.nan,
            "asistencias por ciclo": np.mean(
                [
                    np.sum(
                        np.diff((s.estado[a:b] == control.ASISTENCIA).astype(int)) == 1
                    )
                    for a, b in ciclos
                ]
            ),
            "dW+ bio ventana vs sin exo [%]": 100
            * (m["W+_bio_ventana [J]"] / ref["W+_bio_ventana [J]"] - 1),
        }
    return pd.DataFrame(filas).T


@dataclass
class Peligro:
    """Un peligro para la persona: qué hace, qué le puede pasar, por qué, cómo se controla y con qué evidencia."""

    peligro: str
    situacion: str  # qué está haciendo la persona
    dano: str
    causa: str
    S: int  # severidad (1-4)
    P0: int  # probabilidad sin controles (1-4)
    controles: str
    evidencia: str
    P1: int  # probabilidad con controles


def tabla(peligros: list[Peligro]) -> pd.DataFrame:
    """Matriz de riesgos: riesgo inicial y residual (S x P) con su nivel de aceptabilidad."""
    df = pd.DataFrame([vars(p) for p in peligros])
    df.index = np.arange(1, len(df) + 1)
    df["R0"], df["R1"] = df.S * df.P0, df.S * df.P1
    df["nivel inicial"], df["nivel residual"] = df.R0.map(nivel), df.R1.map(nivel)
    return df


def dibujar_matriz(ax: Axes, df: pd.DataFrame, columna_p: str, titulo: str) -> None:
    """Matriz severidad x probabilidad coloreada por aceptabilidad, con el número de cada peligro."""
    colores = {"aceptable": "#cfe8cf", "reducir": "#fbe3b0", "inaceptable": "#f4b6b0"}
    for s in SEVERIDAD:
        for p in PROBABILIDAD:
            ax.add_patch(
                Rectangle(
                    (p - 0.5, s - 0.5),
                    1,
                    1,
                    facecolor=colores[nivel(s * p)],
                    edgecolor="white",
                    lw=2,
                )
            )
    for (s, p), grupo in df.groupby(["S", columna_p]):
        ax.text(
            p,
            s,
            ", ".join(str(i) for i in grupo.index),
            ha="center",
            va="center",
            fontsize=8,
            wrap=True,
        )
    ax.set(
        xlim=(0.5, 4.5),
        ylim=(0.5, 4.5),
        xticks=list(PROBABILIDAD),
        yticks=list(SEVERIDAD),
        title=titulo,
        xlabel="probabilidad",
        ylabel="severidad",
    )
    ax.set_xticklabels([f"{k}\n{v}" for k, v in PROBABILIDAD.items()], fontsize=8)
    ax.set_yticklabels([f"{v} {k}" for k, v in SEVERIDAD.items()], fontsize=8)


def peligros(n: dict[str, float]) -> list[Peligro]:
    """Peligros para quien lleva el exo, con la evidencia numérica de la simulación (`n`, ver el notebook)."""
    return [
        Peligro(
            "Empuje de la rodilla en el aire",
            "pierna en balanceo, pasando el pie sobre el borde del escalón",
            "tropiezo con el escalón y caída",
            "falso contacto de la plantilla (pisa un objeto, rebote) o falla de la FSM",
            4,
            3,
            "torque solo con contacto + armado + velocidad + ángulo; rampa; confirmar el apoyo con la IMU de la pierna; "
            "plantilla que no vuelve a cero en 2 s = falla (modo transparente)",
            f"plantilla pegada: {n['tau_bal_pegada']:.0f} Nm en el aire al colocar el pie (una vez; luego deja de "
            f"asistir); falso contacto de 100 ms: {n['tau_bal_100']:.1f} Nm; de 250 ms: {n['tau_bal_250']:.1f} Nm",
            2,
        ),
        Peligro(
            "Empuje hacia la hiperextensión",
            "final del pull-up, rodilla casi recta",
            "dolor o lesión de la cápsula posterior y los ligamentos",
            "encoder mal calibrado o θ_off mal ajustado",
            3,
            2,
            "θ_off = 20°; fin por velocidad (independiente del ángulo); tope mecánico en 0° ajustable a la persona; "
            "calibración de pie al ponerlo",
            f"encoder +20°: el empuje termina a {n['th_sesgo20']:.0f}° (por la condición de velocidad)",
            1,
        ),
        Peligro(
            "Torque excesivo o brusco",
            "cualquier momento de la subida",
            "pérdida de equilibrio, tirón en la rodilla",
            "falla de software o del driver",
            3,
            2,
            f"saturación de software {n['tau_sat']:.0f} Nm y límite de corriente en el driver; rampas; "
            "el motor puede dar 45 Nm: el límite debe estar en el hardware",
            f"torque pedido {n['tau_pico']:.0f} Nm = {n['frac_pico']:.0f} % del momento de la persona",
            1,
        ),
        Peligro(
            "Asistencia a destiempo",
            "pull-up",
            "la persona trabaja contra el exo; fatiga, desconfianza",
            "latencia del procesador o de la comunicación",
            2,
            2,
            "watchdog: si el lazo pasa de 50 ms, torque 0 con rampa",
            f"150 ms de retardo: el trabajo biológico cambia {n['dW_ret150']:+.1f} % (sin beneficio)",
            1,
        ),
        Peligro(
            "La asistencia desaparece de golpe",
            "a mitad de la escalera",
            "la persona debe hacer todo el esfuerzo más el peso del exo; caída si depende de la ayuda",
            "batería agotada, desconexión",
            3,
            2,
            "motor fácil de mover a mano (backdrive 0.2 Nm); aviso de batería baja con vibración antes de cortar; "
            "rampa de salida; criterio: la persona debe poder subir sin ayuda",
            f"exo pasivo: trabajo biológico {n['dW_pasivo']:+.1f} % vs sin exo",
            1,
        ),
        Peligro(
            "Presión de las abrazaderas",
            "uso de varios minutos",
            "dolor, marcas, lesión de piel frágil, "
            "mala circulación si las correas aprietan",
            "fuerza de la asistencia y correas ajustadas",
            2,
            3,
            "abrazaderas anchas y acolchadas; correas con poca pretensión; revisar la piel al quitarlo",
            f"presión media pico {n['p_muslo']:.0f} kPa (muslo) y {n['p_pierna']:.0f} kPa (pierna), sobre la capilar "
            f"{n['pct_capilar']:.0f} % del tiempo (intermitente)",
            2,
        ),
        Peligro(
            "Desalineación con la rodilla",
            "toda la subida",
            "roce, ampollas, fuerzas sobre la rodilla",
            "bisagra de un eje vs rodilla que rueda y desliza; colocación imprecisa",
            2,
            3,
            "marca de colocación en el epicóndilo lateral; bisagra autoalineable o con ranura; interfaz de baja fricción",
            f"bien colocada: {n['e_ok']:.0f} mm; 10 mm adelante: {n['e_10']:.0f} mm; 20 mm: {n['e_20']:.0f} mm",
            2,
        ),
        Peligro(
            "Pellizco en la bisagra",
            "sentarse, arrodillarse, ponérselo",
            "pellizco de piel o ropa, hematoma",
            "partes móviles cerca de la rodilla",
            2,
            2,
            "cubierta de la bisagra; tope en 120°; separaciones mínimas entre partes móviles",
            "no simulado",
            1,
        ),
        Peligro(
            "Calor del motor sobre la piel",
            "subidas largas o seguidas",
            "incomodidad, quemadura de contacto",
            "pérdidas en el cobre del motor",
            3,
            2,
            "el motor no toca la piel (separador aislante); sensor de temperatura en el driver; límite de uso continuo",
            f"{n['p_cu']:.0f} W de pérdidas: hasta {n['dT']:.1f} °C/min sin enfriamiento; "
            f"43 °C tras ~{n['t43']:.0f} min de subida continua",
            1,
        ),
        Peligro(
            "Golpe contra el entorno",
            "pasamanos, marcos de puerta, la otra pierna",
            "contusión, desequilibrio",
            "el motor sobresale por el lado de la rodilla",
            2,
            2,
            "perfil lateral bajo, bordes redondeados",
            f"sale {n['salida']:.0f} mm del centro de la rodilla; holgura mínima {n['h_izq']:.0f} mm a la otra pierna "
            f"(hueso) y {n['h_esc']:.0f} mm a la escalera",
            1,
        ),
        Peligro(
            "Peso añadido",
            "uso prolongado",
            "fatiga, compensación con la cadera, dolor",
            "2 kg en la pierna",
            2,
            3,
            "masa cerca de la rodilla y del lado del muslo; ≤ 2 kg",
            f"exo pasivo: cadera +{n['cadera']:.0f} % en el balanceo",
            2,
        ),
        Peligro(
            "Uso fuera de la tarea",
            "caminar en plano, bajar escaleras, sentarse",
            "asistencia en el momento equivocado; caída al bajar",
            "la FSM está pensada solo para subir",
            4,
            3,
            "modo transparente por defecto; armar solo si la rodilla llega flexionada al contacto (FSM ajustada); botón de pausa",
            "datos reales de 22 personas: la FSM original se activa en el 50 % de los apoyos de bajada; la ajustada en < 0.5 %",
            2,
        ),
        Peligro(
            "Mala colocación o talla",
            "ponérselo sin ayuda",
            "desalineación, presión mayor, asistencia mal dirigida",
            "cada persona tiene otras medidas",
            2,
            3,
            "barras telescópicas y abrazaderas de varias tallas; guía de colocación con lista de chequeo; entrenamiento",
            "solo se modeló una persona (62 kg, muslo y pierna 0.37 m)",
            2,
        ),
        Peligro(
            "Riesgo eléctrico y de batería",
            "uso y carga",
            "descarga, quemadura, incendio",
            "batería de 48 V de ion de litio",
            4,
            1,
            "48 V < 60 V DC (tensión de seguridad); batería con BMS certificado; carcasa aislada y sellada",
            "no simulado",
            1,
        ),
        Peligro(
            "La persona no puede detenerlo",
            "algo se siente raro",
            "ansiedad, pérdida de confianza, caída",
            "sin control directo del usuario",
            3,
            2,
            "botón de parada al alcance de la mano; aviso háptico del estado; familiarización supervisada; "
            "consentimiento informado",
            "no simulado",
            1,
        ),
    ]


def figura_matriz(df: pd.DataFrame, axs: list[Axes]) -> None:
    """Matrices inicial y residual lado a lado."""
    dibujar_matriz(axs[0], df, "P0", "Riesgo inicial (sin controles)")
    dibujar_matriz(axs[1], df, "P1", "Riesgo residual (con controles)")
