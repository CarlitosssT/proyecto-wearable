# Exoesqueleto de rodilla para subir escaleras (MyoSuite / MuJoCo)

Simulación de un exoesqueleto de rodilla derecha que asiste la extensión durante la subida del
cuerpo sobre el escalón (pull-up). El modelo humano es `myofullbody` de MyoSuite, escalado al sujeto
y movido por la cinemática de `datasets/prueba1.mot` (OpenCap). La sección 10 del notebook lo pone a prueba con
datos reales de 22 personas subiendo escaleras con plataformas de fuerza (Camargo et al., J Biomech 2021).

## Cómo correrlo

1. Activar el entorno: `C:\Users\andre\envs\wearable\Scripts\Activate.ps1`.
2. Abrir `exo_rodilla_escaleras.ipynb` con el kernel **Python (wearable)** y ejecutar todo (~15 min).
   Los resultados quedan en `resultados/`. La primera vez, la sección 10 baja los datos de Camargo et al.
   (`camargo.descargar()`: solo los archivos de escalera, ~1.2 GB de tráfico, ~25 min) a `../datasets/camargo/`
   (183 MB, fuera de git).
3. Visor interactivo de MuJoCo (después del notebook), desde esta carpeta:
   `python visor.py` (velocidad real) o `python visor.py 0.3` (cámara lenta).

## Archivos

| Archivo | Contenido |
|---|---|
| `modelo.py` | Escalado del sujeto, exoesqueleto (cuerpos, actuador, encoder, IMUs), escalera, exportación a XML |
| `datos.py` | Lectura del `.mot`, mapeo OpenSim → MuJoCo, detección de apoyos y escalera |
| `dinamica.py` | Dinámica inversa y fuerza del suelo estimada sin plataformas |
| `control.py` | Máquina de estados (original y ajustada con datos reales: ángulo al contacto y antirrebote), perfiles de torque y actuador (envolvente torque-velocidad, inercia y fricción reflejadas) |
| `catalogo.py` | Catálogo MyActuator (`catalogo_myactuator/`): filtro de selección, datos de ficha del X6-50-L y consumo eléctrico |
| `evaluacion.py` | Métricas con / sin exo |
| `ergonomia.py` | Interfaz persona-exo: desalineación de la bisagra, presión en las abrazaderas, calor del motor y holguras |
| `camargo.py` | Dataset de Camargo et al. 2021: lectura de las tablas de MATLAB con scipy, descarga por rangos de los zip de Mendeley (solo escaleras) y antropometría de los `.osim` |
| `cohorte.py` | Prueba con datos reales: FSM + actuador sobre la rodilla medida de cada persona, detección por actividad, beneficio con el momento medido y validación del método sin plataformas |
| `riesgos.py` | Fallas inyectadas en el lazo de control y matriz de riesgos para la persona usuaria (ISO 14971) |
| `figuras.py` | Estilo común de las figuras por ciclo y barras con las fases de la subida |
| `video.py`, `visor.py` | Video con panel por ciclo (curvas + fases) y visor interactivo |

## Supuestos principales

- La cinemática es prescrita: el efecto del exo es la reducción del momento y del trabajo biológico de la rodilla.
- La fuerza del suelo se estima con la cinemática (fuerza total, balance sagital y transición suave en doble apoyo).
- Actuador: MyActuator X6-50-L (19.612:1, 48 V, 0.78 kg), con la curva y la ficha del fabricante. La inercia del rotor
  se toma del X6-60 (mismo motor y reducción) porque la ficha del X6-50-L no dice de qué lado es su valor; la viscosidad es estimada.
- Datos reales (sección 10): el contacto del pie sale de los eventos de la marcha del dataset (plantilla ideal) y el momento
  sin exo es el de OpenSim con plataformas; las 9 personas de la parte 1 (AB06-AB14) se usan para ajustar la FSM y las otras 13 solo para probar.
- Solo están escalados el muslo, la pierna y las masas. El resto del cuerpo queda como `myofullbody` hasta tener el `.osim` escalado.
