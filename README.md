# Detección de conexión/desconexión de un estuario intermitente

Snake paramétrico con flujo de vector de gradiente (GVF) y realce de
contraste multiescala inspirado en curvelets, adaptado del método de
Ma, Antoniadis y Le Dimet (2006) *"Curvelet-Based Snake for Multiscale
Detection and Tracking of Geophysical Fluids"* (IEEE TGRS), para detectar
la interfaz tierra-agua en la desembocadura de un estuario intermitente
(Laguna de Cahuil, Pichilemu) y decidir si está **conectada o desconectada**
del mar.

Proyecto final del curso IEE3787 — Procesamiento Multiescala de Imágenes,
Pontificia Universidad Católica de Chile.

## Requisitos

- Python 3.9+
- Dependencias listadas en `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Ejecución (una línea)

```bash
python demo.py
```

Esto procesa el cuadro de ejemplo `data/frame_0001.jpg`, imprime el
porcentaje de intersección entre los dos contornos, el veredicto de
conexión/desconexión y guarda la figura de resultado
(`resultado_frame_0001.png`) en el directorio actual.

También se puede indicar cualquier otro cuadro de la carpeta `data/`:

```bash
python demo.py data/frame_0010.jpg
```

`data/frame_0010.jpg` corresponde a un cuadro nublado, usado como prueba de
estrés: en este caso el algoritmo **no** ajusta correctamente el contorno,
a diferencia de `frame_0001.jpg`, `frame_0002.jpg` y `frame_0003.jpg`,
tomados con buena iluminación.

## Estructura del repositorio

```
.
├── demo.py                  # script de una linea (punto de entrada)
├── requirements.txt
├── data/                    # cuadros de ejemplo extraidos del video
│   ├── frame_0001.jpg
│   ├── frame_0002.jpg
│   ├── frame_0003.jpg
│   └── frame_0010.jpg
└── estuario_snake/           # logica del algoritmo (modulos .py, sin notebooks)
    ├── __init__.py
    ├── config.py            # parametros del pipeline
    ├── preprocessing.py     # clasificacion de color y realce por proyeccion
    ├── snake.py             # snake GVF, flood-fill e interseccion de contornos
    ├── multiscale.py        # decomposicion multiescala (sustituto de curvelets)
    └── pipeline.py          # detect_frame(): pipeline completo por cuadro
```

Toda la lógica reutilizable vive en el paquete `estuario_snake/` (módulos
`.py`); `demo.py` solo la invoca.

## Resumen del algoritmo

1. **Clasificación de color** (`preprocessing.color_preprocess`): separa
   agua (azul), tierra (café) y espuma (blanca) mediante un índice
   `wscore = B - max(R, G)` y umbrales de brillo/saturación.
2. **Semillas fijas y región alcanzable** (`snake.flood_land`): dos
   semillas circulares en tierra, una a cada lado de la boca; se calcula
   por inundación la tierra conectada a cada semilla sin cruzar agua o
   espuma, y se usa el borde de esa región como contorno inicial.
3. **Snake GVF multiescala** (`snake.evolve_snake`): el contorno evoluciona
   de escala gruesa a fina sobre un campo GVF derivado de un mapa de bordes
   multiescala (`snake.edge_map`).
4. **Realce por proyección de color** (`preprocessing.color_projection_refine`):
   proyecta cada píxel sobre el vector que une el color mediano de tierra y
   de agua (estimados dentro/alrededor de la semilla) para obtener un índice
   de tierra más discriminante, y se repite el snake con este índice.
5. **Decisión de conectividad** (`snake.snake_intersection_pct`,
   `snake.evaluate_intersection`): si ambos contornos delimitan la misma
   tierra (alta intersección) hay una barra de arena y el estuario está
   *desconectado*; si delimitan tierras separadas por agua (baja
   intersección) la boca está abierta y el estuario está *conectado*.
