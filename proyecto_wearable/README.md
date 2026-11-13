# Exoesqueleto de rodilla para subir escaleras (MyoSuite / MuJoCo)

Simulación de un exoesqueleto de rodilla derecha que asiste la extensión durante la subida del
cuerpo sobre el escalón (pull-up). El modelo humano es `myofullbody` de MyoSuite, escalado al sujeto
y movido por la cinemática de `datasets/prueba1.mot` (OpenCap).

## Cómo correrlo

1. Activar el entorno: `C:\Users\andre\envs\wearable\Scripts\Activate.ps1`.
2. Abrir `exo_rodilla_escaleras.ipynb` con el kernel **Python (wearable)** y ejecutar todo (~3-4 min).
   Los resultados quedan en `resultados/`.
3. Visor interactivo de MuJoCo (después del notebook), desde esta carpeta:
   `python visor.py` (velocidad real) o `python visor.py 0.3` (cámara lenta).

## Archivos

| Archivo | Contenido |
|---|---|
| `modelo.py` | Escalado del sujeto, exoesqueleto (cuerpos, actuador, encoder, IMUs), escalera, exportación a XML |
| `datos.py` | Lectura del `.mot`, mapeo OpenSim → MuJoCo, detección de apoyos y escalera |
| `dinamica.py` | Dinámica inversa y fuerza del suelo estimada sin plataformas |
| `control.py` | Máquina de estados, perfiles de torque y actuador (envolvente torque-velocidad, inercia y fricción reflejadas) |
| `catalogo.py` | Catálogo MyActuator (`catalogo_myactuator/`): filtro de selección, datos de ficha del X6-50-L y consumo eléctrico |
| `evaluacion.py` | Métricas con / sin exo |
| `video.py`, `visor.py` | Video con panel de curvas y visor interactivo |

## Supuestos principales

- La cinemática es prescrita: el efecto del exo es la reducción del momento y del trabajo biológico de la rodilla.
- La fuerza del suelo se estima con la cinemática (fuerza total, balance sagital y transición suave en doble apoyo).
- Actuador: MyActuator X6-50-L (19.612:1, 48 V, 0.78 kg), con la curva y la ficha del fabricante. La inercia del rotor
  se toma del X6-60 (mismo motor y reducción) porque la ficha del X6-50-L no dice de qué lado es su valor; la viscosidad es estimada.
- Solo están escalados el muslo, la pierna y las masas. El resto del cuerpo queda como `myofullbody` hasta tener el `.osim` escalado.
