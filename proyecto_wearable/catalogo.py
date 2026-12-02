"""Catálogo MyActuator: filtro de selección contra los requisitos y actuador del motor elegido."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from control import ParamActuador

CARPETA = Path(__file__).parent / "catalogo_myactuator"
RPM = 2 * np.pi / 60  # rpm -> rad/s


@dataclass
class Requisitos:
    """Requisitos del actuador a la salida (rodilla)."""

    tau_asistencia: float = 25.0  # Nm, a la velocidad pico de la ventana
    w_asistencia: float = 256.0  # °/s, velocidad pico en la ventana
    tau_sat: float = 30.0  # Nm, saturación de software (debe ser <= pico del actuador)
    tau_rms: float = 10.0  # Nm, torque rms por ciclo (calor; lo da la simulación)
    w_balanceo: float = (
        630.0  # °/s: sin carga debe girar más rápido (si no, la fem frena)
    )
    masa_max: float = 1.0  # kg, presupuesto de motor + reductora en la bisagra


def cargar(incluir_descontinuados: bool = False) -> pd.DataFrame:
    """Catálogo principal (separador ';', coma decimal) indexado por modelo (p. ej. 'X6-50-L')."""
    df = pd.read_csv(
        CARPETA / "motors_MyActuator_Series_L_H_X.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        na_values="N/A",
    )
    df.index = df.motor_name.str.split().str[1]
    if not incluir_descontinuados:
        df = df[df.discontinued != "yes"]
    return df


def envolvente(fila: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Torque máximo vs velocidad a la salida (rad/s, Nm), monótona decreciente.

    Con curva del fabricante: pico a 10 rpm (definición de la ficha), puntos del ensayo de carga y 0 Nm
    en vacío. Sin curva: recta pico -> velocidad en vacío.
    """
    pts = [(10.0, fila.peak_torque_Nm), (fila.no_load_speed_rpm, 0.0)]
    if isinstance(fila.characteristic_curve_file, str):
        c = pd.read_csv(CARPETA / fila.characteristic_curve_file)
        pts += list(zip(c.speed_rpm, np.minimum(c.torque_Nm, fila.peak_torque_Nm)))
    w, tau = np.array(sorted(pts)).T
    tau = np.maximum.accumulate(tau[::-1])[
        ::-1
    ]  # el torque disponible no sube con la velocidad
    w, i = np.unique(w, return_index=True)
    return np.r_[0.0, w] * RPM, np.r_[fila.peak_torque_Nm, tau[i]]


def seleccionar(cat: pd.DataFrame, req: Requisitos) -> pd.DataFrame:
    """Chequeo de cada motor contra los requisitos; ordena los que cumplen por masa."""
    filas = {}
    for nombre, f in cat.iterrows():
        w, tau = envolvente(f)
        disp = float(np.interp(np.deg2rad(req.w_asistencia), w, tau))
        chequeos = {
            f"torque a {req.w_asistencia:.0f} °/s [Nm]": disp,
            "pico [Nm]": f.peak_torque_Nm,
            "nominal [Nm]": f.nominal_torque_Nm,
            "vacío [°/s]": f.no_load_speed_rpm * 6,
            "masa [kg]": f.motor_mass_kg,
            "reducción": f.motor_name.split()[-1] if ":" in f.motor_name else "-",
            "curva": isinstance(f.characteristic_curve_file, str),
            "ok torque": disp >= req.tau_asistencia,
            "ok pico": f.peak_torque_Nm >= req.tau_sat,
            "ok calor": f.nominal_torque_Nm >= req.tau_rms,
            "ok balanceo": f.no_load_speed_rpm * 6 >= req.w_balanceo,
            "ok masa": f.motor_mass_kg <= req.masa_max,
        }
        chequeos["cumple"] = all(v for k, v in chequeos.items() if k.startswith("ok"))
        filas[nombre] = chequeos
    return pd.DataFrame(filas).T.sort_values(
        ["cumple", "masa [kg]"], ascending=[False, True]
    )


@dataclass
class Modulo:
    """Datos de ficha del actuador elegido que usa la simulación (todo referido a la salida)."""

    nombre: str
    kt: float  # Nm/A(rms), constante de torque del módulo (incluye la reducción)
    R_linea: float  # ohm, resistencia línea-línea (conexión Y: fase = R/2)
    tension: float  # V
    masa: float  # kg
    J_ref: float  # kg m², inercia del rotor reflejada a la salida
    tau_c: float  # Nm, torque para mover el actuador apagado (backdrive)
    b: float  # Nm s/rad, viscosidad reflejada (estimada)
    diametro: float  # m
    largo: float  # m


# X6-50-L (RMD-X V4.1, 19.612:1, 48 V). Ficha: kt 1.8 Nm/A rms, R 0.4 ohm, backdrive 0.2 Nm, 0.78 kg, 80 x 63.5 mm.
# Inercia: la ficha da 0.0019 kg m² sin decir de qué lado. Se usa el rotor del X6-60 (mismo motor y reducción,
# 0.66 kg cm²) reflejado: 0.66e-4 * 19.612² = 0.025 kg m² (conservador; ver la sensibilidad del notebook).
# Viscosidad: igual al backdrive a la velocidad en vacío (0.2 Nm / 18.4 rad/s).
X6_50_L = Modulo(
    nombre="X6-50-L",
    kt=1.8,
    R_linea=0.4,
    tension=48.0,
    masa=0.78,
    J_ref=0.66e-4 * 19.612**2,
    tau_c=0.2,
    b=0.2 / (176 * RPM),
    diametro=0.080,
    largo=0.0635,
)
# Finalistas para comparar (mismo criterio). X4-36-L: 36:1, 24 V, rotor 0.82 kg cm² (ficha: 0.000082 kg m²).
X4_36_L = Modulo(
    nombre="X4-36-L",
    kt=1.8,
    R_linea=0.4,
    tension=24.0,
    masa=0.36,
    J_ref=0.82e-4 * 36**2,
    tau_c=0.2,
    b=0.2 / (111 * RPM),
    diametro=0.055,
    largo=0.061,
)
# X6-60 (versión V4 del mismo motor, sin curva): kt 2.1 Nm/A, backdrive 1.6 Nm, rotor 0.66 kg cm².
X6_60 = Modulo(
    nombre="X6-60",
    kt=2.1,
    R_linea=0.41,
    tension=48.0,
    masa=0.82,
    J_ref=0.66e-4 * 19.612**2,
    tau_c=1.6,
    b=1.6 / (176 * RPM),
    diametro=0.080,
    largo=0.0675,
)
FINALISTAS = {m.nombre: m for m in (X4_36_L, X6_50_L, X6_60)}


def actuador(
    modulo: Modulo,
    cat: pd.DataFrame | None = None,
    f_corte: float = 30.0,
    **cambios: float,
) -> ParamActuador:
    """ParamActuador con la envolvente torque-velocidad del catálogo y la resistencia del módulo."""
    cat = cargar() if cat is None else cat
    f = cat.loc[modulo.nombre]
    w, tau = envolvente(f)
    p = dict(
        tau_pico=float(f.peak_torque_Nm),
        w_vacio=float(f.no_load_speed_rpm * RPM),
        J_ref=modulo.J_ref,
        b=modulo.b,
        tau_c=modulo.tau_c,
        f_corte=f_corte,
        curva_w=w,
        curva_tau=tau,
    )
    p.update(cambios)
    return ParamActuador(**p)


def consumo(
    modulo: Modulo, tau: np.ndarray, w: np.ndarray, fs: float
) -> dict[str, float]:
    """Corriente de fase, pérdidas en el cobre y energía eléctrica para el torque y la velocidad de salida."""
    i = np.abs(tau) / modulo.kt
    p_cu = 1.5 * i**2 * modulo.R_linea  # 3 fases x I² x R/2
    p_e = tau * w + p_cu
    return {
        "I_fase_pico [A rms]": float(i.max()),
        "I_fase_rms_ciclo [A]": float(np.sqrt(np.mean(i**2))),
        "tau_rms_ciclo [Nm]": float(np.sqrt(np.mean(tau**2))),
        "P_electrica_pico [W]": float(p_e.max()),
        "P_cobre_media [W]": float(p_cu.mean()),
        "E_electrica [J]": float(np.clip(p_e, 0, None).sum() / fs),
        "I_bus_pico [A]": float(np.clip(p_e, 0, None).max() / modulo.tension),
    }
