"""Parametros del algoritmo de deteccion de conexion/desconexion de un estuario.

Todos los parametros del pipeline (snake GVF, umbrales de color, criterio de
interseccion) se centralizan aqui para poder ajustarlos sin tocar la logica.
"""

# Resolucion de trabajo (lado en pixeles de la imagen cuadrada) y numero de
# snaxels que discretizan cada contorno cerrado.
SIZE = 2 ** 9
N_SNAXELS = 500

# Semillas (dos islas de tierra, una a cada lado de la desembocadura),
# definidas a resolucion base 256 px y escaladas linealmente con SIZE.
_SEED_BASE = 256
SEEDS = [
    (20.0 * SIZE / _SEED_BASE, 127.0 * SIZE / _SEED_BASE, 5.0 * SIZE / _SEED_BASE),
    (100.0 * SIZE / _SEED_BASE, 165.0 * SIZE / _SEED_BASE, 5.0 * SIZE / _SEED_BASE),
]

# --- Clasificacion de color (agua azul / tierra cafe / espuma blanca) ---
HIST_BINS = 128
FOAM_BRIGHT = 0.68
FOAM_SAT = 0.08
WATER_THR = 0.018
WATER_THR_SAND = 0.032
OCEAN_Y_FRAC = 0.30
SANDBAR_Y_FRAC = 0.55
LAND_BRIGHT_MAX = 0.72
LAND_DARKEN = 1.0
FOAM_TO_WATER = 0.92
LAND_THR = 0.45
LIDX_SMOOTH = 1.5
LIDX_UNCERTAIN = 0.35
MIN_BARRIER_SPECK = max(16, (SIZE // 64) ** 2)
OCEAN_SEED_FRAC = 0.10
OPEN_WATER_WSCORE = 0.048
OPEN_WATER_MX = 0.57
LAGOON_INLAND_MIN = 500
WET_SAND_MX = 0.62
WET_SAND_WSCORE = 0.028
LAGOON_CLOSED_MX = 0.55
LAGOON_CLOSED_WSCORE = 0.045

# --- Snake GVF sobre el borde tierra-agua (mismos parametros para ambas islas) ---
ALPHA = 0.05
BETA = 0.18
GAMMA = 1.0
KAPPA = 0.78
KAPPA_REFINE = 0.88
SNAKE_ITERS_REFINE = 180
GVF_MU = 0.20
GVF_ITERS = 220
SNAKE_ITERS = 140
MIN_REACH_COVERAGE = 0.97
DETECT_SIGMAS = [2.0, 1.0]
DENOISE_SIGMAS = [1.0, 2.0, 4.0, 8.0]
DENOISE_THR = 1.1
ME_LEVELS = 3
ME_ORIENT = 8

# --- Criterio de conexion/desconexion por interseccion de contornos ---
INTERSECT_OK_CONNECTED = 90.0
INTERSECT_OK_DISCONNECTED = 5.0
PROJ_WATER_RING = 5
PROJ_OCEAN_FRAC = 0.22
LIDX_SMOOTH_REFINE = 0.9

# --- Estilo de graficos ---
ISLAND_NAMES = ['tierra superior', 'tierra inferior']
SNAKE_COLORS = ['#FF0000', '#0000FF']
SNAKE_LW = [2.5, 2.5]
SEED_LW = 2.0
DASH_INF = (0, (12, 6))
