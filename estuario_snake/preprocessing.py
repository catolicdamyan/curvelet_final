"""Clasificacion de color (agua/tierra/espuma) y realce de contraste.

Contiene el preprocesado cromatico inicial (color_preprocess) y el realce
por proyeccion de color dentro de la semilla (color_projection_refine), que
mejora la discriminacion tierra/agua respecto de un umbral de color fijo.
"""
from collections import deque

import numpy as np
from scipy.ndimage import gaussian_filter, label, binary_dilation

from . import config as cfg


def color_preprocess(rgb):
    """Clasifica cada pixel en agua / tierra / espuma y genera un indice de
    tierra suave (lidx) usado como entrada del mapa de bordes del snake.

    Semantica cromatica: agua azul, tierra cafe, espuma blanca.
    wscore = B - max(R, G) separa agua de tierra; el lidx se suaviza con una
    gaussiana y el flood-fill de tierra usa la mascara binaria `land`.
    """
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    val = mx
    wscore = b - np.maximum(r, g)
    h_img = rgb.shape[0]
    y_frac = np.arange(h_img, dtype=float)[:, np.newaxis] / h_img
    in_sand = (y_frac >= cfg.OCEAN_Y_FRAC) & (y_frac < cfg.SANDBAR_Y_FRAC)
    ws_thr = np.where(in_sand, cfg.WATER_THR_SAND, cfg.WATER_THR)

    foam = (mx > cfg.FOAM_BRIGHT) & (sat < cfg.FOAM_SAT)
    water = (wscore > ws_thr) & (~foam)
    # Tierra mojada (arena oscura sin azul fuerte): el snake debe alcanzarla.
    wet_land = in_sand & (mx < cfg.WET_SAND_MX) & (wscore < cfg.WET_SAND_WSCORE) & (~foam)
    land = (~foam) & (~water) & (mx < cfg.LAND_BRIGHT_MAX)
    land = land | wet_land
    water = water & (~wet_land)
    uncertain = (~foam) & (~water) & (~land)

    if np.any(water):
        water_level = float(np.median(mx[water]))
    else:
        water_level = 0.65

    enh = mx.copy()
    enh[foam] = water_level * cfg.FOAM_TO_WATER
    enh[land] = mx[land] * cfg.LAND_DARKEN

    lidx = np.zeros_like(mx)
    lidx[land] = 1.0
    lidx[water | foam] = 0.0
    lidx[uncertain] = cfg.LIDX_UNCERTAIN
    lidx = gaussian_filter(lidx, cfg.LIDX_SMOOTH)
    lidx = np.clip(lidx, 0.0, 1.0)

    meta = {
        'sat': sat, 'val': val, 'wscore': wscore, 'mx': mx,
        'foam': foam, 'water': water, 'land': land,
        'lidx': lidx,
    }
    return lidx, enh, meta


def clean_barriers(land, water, foam, protect=None):
    """Quita manchas pequenas de agua/espuma; no toca agua conectada al mar
    (canales finos que se marcan en `protect`)."""
    barrier = water | foam
    bl, nb = label(barrier)
    land = land.copy()
    water = water.copy()
    foam = foam.copy()
    for i in range(1, nb + 1):
        comp = bl == i
        if protect is not None and np.any(comp & protect):
            continue
        if comp.sum() < cfg.MIN_BARRIER_SPECK:
            land[comp] = True
            water[comp] = False
            foam[comp] = False
    return land, water, foam


def open_ocean_conn(barrier, mx, wscore, ocean_frac=cfg.OCEAN_SEED_FRAC,
                     w_thr=cfg.OPEN_WATER_WSCORE, mx_thr=cfg.OPEN_WATER_MX):
    """Agua abierta (azul brillante) conectada al mar por inundacion desde el
    borde superior de la imagen; no incluye tierra mojada ni laguna cerrada."""
    open_water = barrier & (wscore > w_thr) & (mx > mx_thr)
    h, w = barrier.shape
    conn = np.zeros((h, w), bool)
    q = deque()
    y_top = int(ocean_frac * h)
    for y in range(y_top):
        for x in range(w):
            if open_water[y, x]:
                conn[y, x] = True
                q.append((x, y))
    while q:
        x, y = q.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nx < 0 or nx >= w or ny < 0 or ny >= h:
                continue
            if open_water[ny, nx] and not conn[ny, nx]:
                conn[ny, nx] = True
                q.append((nx, ny))
    return conn


def lagoon_open_to_ocean(open_conn, y_frac):
    """True si existe un canal de agua abierta bajo la franja de arena
    (indicio de que la desembocadura esta abierta al mar)."""
    inland = (y_frac > 0.38) & (y_frac < 0.55) & (
        np.arange(open_conn.shape[1])[None, :] / open_conn.shape[1] <= 0.55
    )
    return int((open_conn & inland).sum()) >= cfg.LAGOON_INLAND_MIN


def build_land_barriers(water, foam, land, mx, wscore, y_frac, open_conn, lagoon_open):
    """Si la laguna esta abierta al mar, solo el agua oceanica conectada actua
    de barrera; si esta cerrada, el agua interior se trata como tierra
    logica (arena + vegetacion unidas por la barra de arena)."""
    land = land.copy()
    water = water.copy()
    foam = foam.copy()
    barrier_raw = water | foam
    if lagoon_open:
        barrier_flood = open_conn | foam
    else:
        closed = barrier_raw & (~open_conn) & (~foam)
        land = land | closed
        water = water & open_conn
        barrier_flood = open_conn | foam
    land, water, foam = clean_barriers(land, water, foam, protect=open_conn)
    return land, water, foam, barrier_flood, open_conn


def color_projection_refine(rgb, snake_masks, barrier, ocean_conn, ocean_frac=cfg.PROJ_OCEAN_FRAC):
    """Realce de contraste tierra/agua por proyeccion de color.

    Paso extra del algoritmo final: se estima el color mediano de tierra
    (dentro de la union semilla/snake) y de agua (anillo alrededor de esa
    region mas el oceano abierto), se proyecta cada pixel de la imagen sobre
    el vector que une ambos colores, y se recalibra el indice de tierra
    (lidx) con los percentiles de esa proyeccion. Es mas discriminante que
    el umbral de color fijo de `color_preprocess` porque se adapta al color
    local de la escena en cada cuadro.
    """
    h, w = rgb.shape[:2]
    y_frac = np.arange(h, dtype=float)[:, np.newaxis] / h
    land_union = np.zeros((h, w), bool)
    for m in snake_masks:
        land_union |= m
    if not land_union.any():
        land_union = np.ones((h, w), bool)

    y_ocean = int(ocean_frac * h)
    ocean = np.zeros((h, w), bool)
    ocean[:y_ocean, :] = True
    struct = np.ones((2 * cfg.PROJ_WATER_RING + 1, 2 * cfg.PROJ_WATER_RING + 1), bool)
    ring = binary_dilation(land_union, structure=struct) & (~land_union)
    water_pick = (barrier & ring) | (ocean_conn & (~land_union)) | (ocean & (~land_union))
    if water_pick.sum() < 80:
        water_pick = barrier | ocean_conn

    mu_land = np.median(rgb[land_union], axis=0)
    mu_water = np.median(rgb[water_pick], axis=0)
    vec = mu_land - mu_water
    vn = vec / (np.linalg.norm(vec) + 1e-8)

    proj = np.sum((rgb - mu_water) * vn, axis=2)
    land_vals = proj[land_union]
    water_vals = proj[water_pick]
    if land_vals.size < 20 or water_vals.size < 20:
        p_lo = float(np.percentile(proj, 10))
        p_hi = float(np.percentile(proj, 90))
    else:
        p_lo = float(np.percentile(water_vals, 15))
        p_hi = float(np.percentile(land_vals, 85))
    if p_hi <= p_lo + 1e-6:
        p_lo, p_hi = float(proj.min()), float(proj.max() + 1e-6)

    lidx = np.clip((proj - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    lidx = gaussian_filter(lidx, cfg.LIDX_SMOOTH_REFINE)
    lidx = np.clip(lidx, 0.0, 1.0)
    # Preservar barrera fina conectada al mar en el indice continuo.
    lidx[ocean_conn] = np.minimum(lidx[ocean_conn], 0.12)

    mx = np.max(rgb, axis=2)
    enh = np.clip((proj - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    enh = gaussian_filter(enh, 0.8)
    enh[land_union] = np.maximum(enh[land_union], mx[land_union] * cfg.LAND_DARKEN)

    meta = {
        'proj': proj, 'mu_land': mu_land, 'mu_water': mu_water,
        'vec': vec, 'p_lo': p_lo, 'p_hi': p_hi,
        'land_union': land_union, 'water_pick': water_pick,
    }
    return lidx, enh, meta


def land_water_from_lidx(lidx, foam_hint, open_conn):
    """Recalcula las mascaras binarias tierra/agua/espuma a partir del indice
    continuo `lidx` (usado tras el realce por proyeccion de color)."""
    land = (lidx >= cfg.LAND_THR) & (~open_conn)
    water = ((lidx < 0.22) | open_conn) & (~foam_hint)
    foam = foam_hint & (~land) & (~open_conn)
    return land, water, foam
