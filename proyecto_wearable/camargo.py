"""Dataset abierto de Camargo et al. (J Biomech 2021): subida y bajada de escaleras de 22 personas.

Fuente: https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/ (Mendeley Data, 3 partes).
Cada ensayo de escalera es: caminar -> subir 4 escalones -> caminar -> girar -> caminar -> bajar -> caminar.
Se usan la cinemática (IK de OpenSim), la dinámica inversa con plataformas de fuerza en los escalones (ID),
los eventos de la marcha (gcRight), el goniómetro de rodilla y las etiquetas de la actividad.

Los .mat guardan tablas de MATLAB (objetos MCOS); se leen con scipy sin dependencias extra. La descarga
lee solo los archivos de escaleras desde los zip remotos (pedidos HTTP por rangos), sin bajar los ~24 GB.
"""

from __future__ import annotations

import io
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.interpolate import CubicSpline
from scipy.io.matlab._mio5 import MatFile5Reader
from scipy.signal import butter, filtfilt

DESTINO = Path(__file__).resolve().parent.parent / "datasets" / "camargo"
PARTES = [  # (dataset de Mendeley, id del zip de sujetos)
    ("fcgm3chfff", "9c30f2e4-2d39-4d95-b691-1163c927455e"),
    ("k9kvm5tn3f", "2b976163-2870-458c-816d-30e07f17ad90"),
    ("jj3r5f9pnf", "2800004c-be9c-40fa-b9bd-50ad3ec1b085"),
]
INFO_SUJETOS = "https://data.mendeley.com/public-files/datasets/fcgm3chfff/files/d0f204d7-903c-4064-aff6-7080b2b5acb8/file_downloaded"
SENSORES = ("conditions", "ik", "id", "gcRight", "gon")
_PATRON = re.compile(
    r"^(AB\d+)/[^/]+/stair/(" + "|".join(SENSORES) + r")/(stair_\d_[rl]_\d+_\d+)\.mat$",
    re.I,
)
_UA = {"User-Agent": "curl/8.0"}
FS = 200.0  # Hz, IK / ID / eventos (el goniómetro se lleva a esta grilla)
ID_COLS = {
    "knee_angle_r_moment": "rodilla",
    "hip_flexion_r_moment": "cadera",
    "ankle_angle_r_moment": "tobillo",
}


# ---------------------------------------------------------------- lectura de tablas de MATLAB
def leer_tabla(fuente: str | Path | bytes) -> pd.DataFrame:
    """Tabla de MATLAB guardada en un .mat v7 -> DataFrame (columnas numéricas o de texto)."""
    m = sio.loadmat(io.BytesIO(fuente) if isinstance(fuente, bytes) else fuente)
    fws = m["__function_workspace__"].ravel().tobytes()
    cabecera = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + fws[:4]
    r = MatFile5Reader(
        io.BytesIO(cabecera + fws[8:]), struct_as_record=False, squeeze_me=True
    )
    r.initialize_read()
    r.mat_stream.seek(128)
    h, _ = r.read_var_header()
    celdas = r.read_var_array(h, process=True).MCOS[0][2]

    def es_celda(c):
        return isinstance(c, np.ndarray) and c.dtype == object and c.size > 0

    nombres = next(
        c for c in celdas if es_celda(c) and all(isinstance(x, str) for x in c)
    )
    columnas = next(
        c
        for c in celdas
        if es_celda(c) and all(isinstance(x, np.ndarray) and x.size > 1 for x in c)
    )
    return pd.DataFrame({n: np.atleast_1d(d) for n, d in zip(nombres, columnas)})


def altura_escalon(fuente: bytes) -> float:
    """Contrahuella del ensayo (m), del archivo de condiciones (en pulgadas)."""
    return 0.0254 * float(
        sio.loadmat(io.BytesIO(fuente), squeeze_me=True)["stairHeight"]
    )


# ---------------------------------------------------------------- descarga por rangos
class _ArchivoHttp:
    """Archivo remoto de solo lectura (pedidos por rangos) para abrir zips sin bajarlos completos."""

    BLOQUE = 1 << 20

    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={**_UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.url, self.size = (
                r.geturl(),
                int(r.headers["Content-Range"].split("/")[1]),
            )
        self.pos, self.cache = 0, (-1, b"")

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _rango(self, a: int, b: int) -> bytes:
        for intento in range(6):
            try:
                req = urllib.request.Request(
                    self.url, headers={**_UA, "Range": f"bytes={a}-{b}"}
                )
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.read()
            except OSError:
                if intento == 5:
                    raise
        return b""

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        c0, cd = self.cache
        if c0 <= self.pos and self.pos + n <= c0 + len(cd):
            d = cd[self.pos - c0 : self.pos - c0 + n]
        elif n >= self.BLOQUE:
            d = self._rango(self.pos, self.pos + n - 1)
        else:
            cd = self._rango(self.pos, min(self.pos + self.BLOQUE, self.size) - 1)
            self.cache, d = (self.pos, cd), cd[:n]
        self.pos += len(d)
        return d


def _url(dataset: str, archivo: str) -> str:
    return f"https://data.mendeley.com/public-files/datasets/{dataset}/files/{archivo}/file_downloaded"


def _ensayo(archivos: dict[str, bytes]) -> dict[str, np.ndarray]:
    """Columnas compactas de un ensayo, en la grilla de 200 Hz de la IK (float32)."""
    ik, idd = leer_tabla(archivos["ik"]), leer_tabla(archivos["id"])
    gc, cond, gon = (
        leer_tabla(archivos["gcRight"]),
        leer_tabla(archivos["conditions"]),
        leer_tabla(archivos["gon"]),
    )
    t = ik["Header"].to_numpy()

    def interp(df, c):
        return np.interp(t, df["Header"].to_numpy(), df[c].to_numpy())

    tg, kg = gon["Header"].to_numpy(), gon["knee_sagittal"].to_numpy()
    b, a = butter(
        4, 80.0 / (0.5 / np.median(np.diff(tg)))
    )  # antialias antes de pasar de 1 kHz a 200 Hz
    etiqueta = cond["Label"].astype(str).to_numpy()
    idx = np.clip(np.searchsorted(cond["Header"].to_numpy(), t), 0, len(etiqueta) - 1)
    return {
        "t": t.astype(np.float32),
        "ik": ik.drop(columns="Header").to_numpy(np.float32),
        "id": np.c_[[interp(idd, c) for c in ID_COLS]].T.astype(np.float32),
        "gc": np.c_[interp(gc, "HeelStrike"), interp(gc, "ToeOff")].astype(np.float32),
        "gon": np.interp(t, tg, filtfilt(b, a, kg)).astype(np.float32),
        "etiqueta": etiqueta[idx].astype(str),
        "altura": np.float32(altura_escalon(archivos["conditions"])),
        "ik_cols": np.array(ik.columns.drop("Header")).astype(str),
    }


def descargar(destino: Path = DESTINO, hilos: int = 8) -> None:
    """Baja y compacta los ensayos de escalera de los 22 sujetos (~1.2 GB de tráfico, un .npz por sujeto)."""
    destino.mkdir(parents=True, exist_ok=True)
    info = destino / "sujetos.csv"
    if not info.exists():
        with urllib.request.urlopen(
            urllib.request.Request(INFO_SUJETOS, headers=_UA), timeout=120
        ) as r:
            leer_tabla(r.read()).to_csv(info, index=False)
    for dataset, archivo in PARTES:
        url = _url(dataset, archivo)
        grupos: dict[str, dict[str, dict[str, zipfile.ZipInfo]]] = {}
        for zi in zipfile.ZipFile(_ArchivoHttp(url)).infolist():
            m = _PATRON.match(zi.filename)
            if m:
                grupos.setdefault(m[1], {}).setdefault(m[3].lower(), {})[m[2]] = (
                    zi  # AB25 y AB28: "Stair_1_L_..."
                )
        for sujeto, ensayos in sorted(grupos.items()):
            salida = destino / f"{sujeto}.npz"
            if salida.exists():
                continue
            completos = sorted(k for k, v in ensayos.items() if set(v) == set(SENSORES))
            if not completos:
                continue

            def bajar(nombres: list[str]) -> dict[str, dict]:
                z = zipfile.ZipFile(_ArchivoHttp(url))
                return {
                    n: _ensayo({s: z.read(ensayos[n][s]) for s in SENSORES})
                    for n in nombres
                }

            with ThreadPoolExecutor(hilos) as ex:
                res = {
                    k: v
                    for parte in ex.map(
                        bajar, [completos[i::hilos] for i in range(hilos)]
                    )
                    for k, v in parte.items()
                }
            arrays = {"ik_cols": next(iter(res.values()))["ik_cols"]}
            for n, d in res.items():
                arrays.update({f"{n}/{k}": v for k, v in d.items() if k != "ik_cols"})
            np.savez_compressed(salida, **arrays)
            print(f"{sujeto}: {len(res)} ensayos", flush=True)


def antropometria_osim(texto: str) -> dict[str, float]:
    """Largos y masas del lado derecho de un .osim escalado (gait2392): muslo, pierna y pie."""
    raiz = ET.fromstring(texto)
    masa = {b.get("name"): float(b.findtext("mass")) for b in raiz.iter("Body")}
    rodilla = next(j for j in raiz.iter("CustomJoint") if j.get("name") == "knee_r")
    eje = next(
        t for t in rodilla.iter("TransformAxis") if t.get("name") == "translation2"
    )
    f = eje.find("MultiplierFunction")
    x, y = (
        np.array(f.find(f"function/SimmSpline/{c}").text.split(), float) for c in "xy"
    )
    tobillo = next(j for j in raiz.iter() if j.get("name") == "ankle_r")
    trasl = next(
        o
        for o in tobillo.iter("PhysicalOffsetFrame")
        if o.findtext("socket_parent") == "/bodyset/tibia_r"
    )
    return {
        "largo_muslo": float(-np.interp(0.0, x, y) * float(f.findtext("scale"))),
        "largo_pierna": float(
            -np.array(trasl.findtext("translation").split(), float)[1]
        ),
        "masa_muslo": masa["femur_r"],
        "masa_pierna": masa["tibia_r"],
        "masa_pie": masa["talus_r"] + masa["calcn_r"] + masa["toes_r"],
        "masa_modelo": sum(masa.values()),
    }


def descargar_modelos(destino: Path = DESTINO) -> pd.DataFrame:
    """Antropometría de los modelos de OpenSim escalados de cada sujeto -> antropometria.csv."""
    filas = {}
    for dataset, archivo in PARTES:
        z = zipfile.ZipFile(_ArchivoHttp(_url(dataset, archivo)))
        for zi in z.infolist():
            m = re.match(r"^(AB\d+)/osimxml/\1\.osim$", zi.filename)
            if m:
                filas[m[1]] = antropometria_osim(z.read(zi).decode("utf-8", "replace"))
    df = pd.DataFrame(filas).T.rename_axis("Subject").sort_index()
    df.to_csv(destino / "antropometria.csv")
    return df


# ---------------------------------------------------------------- uso
@dataclass
class Ensayo:
    """Un ensayo de escalera en convención del proyecto (rad y Nm; + = flexión / momento flexor)."""

    sujeto: str
    nombre: str
    altura: float  # m, contrahuella
    masa: float  # kg
    t: np.ndarray  # s, desde el inicio del ensayo
    theta: np.ndarray  # rodilla derecha (IK con captura de movimiento)
    theta_gon: np.ndarray  # rodilla derecha (goniómetro en la piel)
    tau_rodilla: (
        np.ndarray
    )  # momento neto de la rodilla derecha (ID con plataformas de fuerza)
    tau_cadera: np.ndarray
    tau_tobillo: np.ndarray
    fase_hs: np.ndarray  # % del ciclo desde el contacto del talón derecho
    fase_to: np.ndarray  # % desde el despegue del pie derecho
    etiqueta: (
        np.ndarray
    )  # actividad: idle, walk, stairascent, stairdescent y transiciones
    ik: pd.DataFrame  # coordenadas de OpenSim (grados y m)

    @property
    def apoyo(self) -> np.ndarray:
        """Pie derecho apoyado: el último evento fue un contacto de talón (no un despegue)."""
        return self.fase_hs < self.fase_to


def cargar(sujetos: list[str] | None = None, destino: Path = DESTINO) -> list[Ensayo]:
    """Ensayos descargados (todos o los de `sujetos`), ordenados por sujeto y nombre."""
    info = pd.read_csv(destino / "sujetos.csv").set_index("Subject")
    ensayos = []
    for archivo in sorted(destino.glob("AB*.npz")):
        if sujetos is not None and archivo.stem not in sujetos:
            continue
        z = np.load(archivo, allow_pickle=False)
        cols = list(z["ik_cols"])
        for n in sorted({k.split("/")[0] for k in z.files if "/" in k}):

            def g(k):
                return z[f"{n}/{k}"]

            ik = pd.DataFrame(g("ik").astype(float), columns=cols)
            t = g("t").astype(float)
            ensayos.append(
                Ensayo(
                    sujeto=archivo.stem,
                    nombre=n,
                    altura=float(g("altura")),
                    masa=float(info.loc[archivo.stem, "Weight"]),
                    t=t - t[0],
                    theta=-np.deg2rad(
                        ik["knee_angle_r"].to_numpy()
                    ),  # OpenSim: flexión negativa
                    theta_gon=-np.deg2rad(g("gon").astype(float)),
                    tau_rodilla=-g("id")[:, 0].astype(float),
                    tau_cadera=g("id")[:, 1].astype(float),
                    tau_tobillo=g("id")[:, 2].astype(float),
                    fase_hs=g("gc")[:, 0].astype(float),
                    fase_to=g("gc")[:, 1].astype(float),
                    etiqueta=g("etiqueta"),
                    ik=ik,
                )
            )
    return ensayos


def remuestrear(
    y: np.ndarray, t: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Señal suave a fs Hz con spline cúbica (la IK / ID vienen a 200 Hz)."""
    t_new = np.arange(t[0], t[-1] + 1e-9, 1 / fs)
    return t_new, CubicSpline(t, y, axis=0)(t_new)
