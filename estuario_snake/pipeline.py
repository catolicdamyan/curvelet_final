"""Pipeline completo de deteccion de conexion/desconexion para un cuadro.

Combina la clasificacion de color (preprocessing.py), el snake GVF
(snake.py) y la decomposicion multiescala (multiscale.py) en la funcion
`detect_frame`, que es el punto de entrada usado por `demo.py` y por el
notebook de ejemplo.
"""
import os
import time

import numpy as np
from PIL import Image
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from . import config as cfg
from .preprocessing import (
    color_preprocess, open_ocean_conn, lagoon_open_to_ocean,
    build_land_barriers, color_projection_refine, land_water_from_lidx,
)
from .snake import (
    flood_land, seeds_share_land, evolve_snake, snake_mask, seed_disk_mask,
    edge_map, gvf_field, snake_intersection_pct, closed,
)
from .multiscale import pyramid, subbands


def detect_frame(frame, folder=None):
    """Ejecuta el pipeline completo (clasificacion de color -> snake GVF ->
    realce por proyeccion -> segunda pasada del snake -> interseccion) sobre
    un cuadro y devuelve un diccionario con todos los resultados intermedios.
    """
    if folder is None:
        folder = os.getcwd()
    t0 = time.perf_counter()
    rgb = np.asarray(
        Image.open(os.path.join(folder, frame)).convert('RGB').resize((cfg.SIZE, cfg.SIZE)),
        dtype=float,
    ) / 255.0

    # 1) Clasificacion de color inicial.
    lidx, img, class_meta = color_preprocess(rgb)
    y_frac_img = np.arange(cfg.SIZE, dtype=float)[:, np.newaxis] / cfg.SIZE
    mx_img = class_meta['mx']
    barrier_raw = class_meta['water'] | class_meta['foam']
    open_conn = open_ocean_conn(barrier_raw, mx_img, class_meta['wscore'])
    lagoon_open = lagoon_open_to_ocean(open_conn, y_frac_img)
    land, water, foam, barrier, open_conn = build_land_barriers(
        class_meta['water'], class_meta['foam'], class_meta['land'],
        mx_img, class_meta['wscore'], y_frac_img, open_conn, lagoon_open,
    )
    valid = np.ones(lidx.shape, bool)
    shape = lidx.shape

    # 2) Semillas fijas y region alcanzable (primera pasada del snake).
    seed_list = []
    snake_list_pass1 = []
    reach_list = []
    reach_snakes = {}
    for cx0, cy0, rad in cfg.SEEDS:
        t = np.linspace(0.0, 2 * np.pi, cfg.N_SNAXELS, endpoint=False)
        seed_x = cx0 + rad * np.cos(t)
        seed_y = cy0 + rad * np.sin(t)
        reach = flood_land(land, barrier, cx0, cy0)
        rkey = reach.tobytes()
        if rkey not in reach_snakes:
            sx, sy = evolve_snake(lidx, valid, reach, cx0, cy0, rad, cfg.N_SNAXELS, barrier=barrier)
            reach_snakes[rkey] = (sx.copy(), sy.copy(), reach)
        else:
            sx, sy, reach = reach_snakes[rkey]
        seed_list.append((seed_x, seed_y))
        snake_list_pass1.append((sx, sy))
        reach_list.append(reach)

    # 3) Realce por proyeccion de color dentro de la union semilla/snake.
    pass1_masks = [snake_mask(sx, sy, shape) for sx, sy in snake_list_pass1]
    seed_masks = [seed_disk_mask(cx, cy, rad, shape) for cx, cy, rad in cfg.SEEDS]
    snake_masks_for_proj = [m | s for m, s in zip(pass1_masks, seed_masks)]

    lidx, img, proj_meta = color_projection_refine(rgb, snake_masks_for_proj, barrier, open_conn)
    land_r, water_r, foam_r = land_water_from_lidx(lidx, class_meta['foam'], open_conn)
    open_conn = open_ocean_conn(water_r | foam_r, mx_img, class_meta['wscore'])
    lagoon_open = lagoon_open_to_ocean(open_conn, y_frac_img)
    land, water, foam, barrier, open_conn = build_land_barriers(
        water_r, foam_r, land_r, mx_img, class_meta['wscore'], y_frac_img, open_conn, lagoon_open,
    )
    seeds_connected, _ = seeds_share_land(land, barrier, cfg.SEEDS)

    # 4) Segunda pasada del snake sobre el indice de tierra refinado.
    snake_list = []
    for idx, (cx0, cy0, rad) in enumerate(cfg.SEEDS):
        reach = flood_land(land, barrier, cx0, cy0)
        sx, sy = evolve_snake(
            lidx, valid, reach, cx0, cy0, rad, cfg.N_SNAXELS, barrier=barrier,
            kappa=cfg.KAPPA_REFINE, snake_iters=cfg.SNAKE_ITERS_REFINE,
        )
        snake_list.append((sx, sy))
        reach_list[idx] = reach

    # 5) Decision de conectividad por interseccion de contornos.
    ix = None
    if len(snake_list) >= 2:
        sx0, sy0 = snake_list[0]
        sx1, sy1 = snake_list[1]
        ix = snake_intersection_pct(sx0, sy0, sx1, sy1, shape)
    shared = ix is not None and ix['interseccion_pct'] >= cfg.INTERSECT_OK_CONNECTED

    emap = edge_map(lidx, valid, cfg.DETECT_SIGMAS[-1], barrier=barrier)
    u0, v0 = gvf_field(emap, cfg.GVF_MU, cfg.GVF_ITERS)
    pyr = pyramid(img, cfg.ME_LEVELS)
    thetas = np.linspace(0.0, np.pi, cfg.ME_ORIENT, endpoint=False)
    sb = subbands(pyr[0], thetas)

    return {
        'frame': frame, 'rgb': rgb, 'img': img, 'lidx': lidx, 'valid': valid,
        'barrier': barrier, 'reach_list': reach_list, 'seed_list': seed_list,
        'snake_list': snake_list, 'ix': ix, 'shared': shared,
        'seeds_connected': seeds_connected, 'lagoon_open': lagoon_open,
        't_computo': time.perf_counter() - t0,
        'emap': emap, 'u0': u0, 'v0': v0, 'pyr': pyr, 'sb': sb,
    }


def plot_seed(seed_x, seed_y, color='k', lw=cfg.SEED_LW, zorder=5, ax=None):
    if ax is None:
        ax = plt.gca()
    ax.plot(closed(seed_x), closed(seed_y), color=color, lw=lw, ls='--', zorder=zorder)


def plot_resultado(rgb, seed_list, snake_list, show_legend=True, ax=None):
    """Grafica la imagen con las semillas (punteado) y los dos snakes
    convergidos (uno solido, otro punteado largo) sobre ella."""
    if ax is None:
        ax = plt.gca()
    ax.imshow(rgb, zorder=0)
    for seed_x, seed_y in seed_list:
        plot_seed(seed_x, seed_y, ax=ax, zorder=6)
    if snake_list:
        sx0, sy0 = snake_list[0]
        ax.plot(closed(sx0), closed(sy0), color=cfg.SNAKE_COLORS[0], lw=cfg.SNAKE_LW[0],
                linestyle='-', solid_capstyle='round', zorder=3)
    if len(snake_list) >= 2:
        sx1, sy1 = snake_list[1]
        ax.plot(closed(sx1), closed(sy1), color=cfg.SNAKE_COLORS[1], lw=cfg.SNAKE_LW[1],
                linestyle=cfg.DASH_INF, dash_capstyle='butt', zorder=5)
    if show_legend:
        ax.legend(
            handles=[
                Line2D([0], [0], color=cfg.SNAKE_COLORS[0], lw=cfg.SNAKE_LW[0], linestyle='-',
                       label='snake %s' % cfg.ISLAND_NAMES[0]),
                Line2D([0], [0], color=cfg.SNAKE_COLORS[1], lw=cfg.SNAKE_LW[1], linestyle=cfg.DASH_INF,
                       label='snake %s' % cfg.ISLAND_NAMES[1]),
            ],
            loc='upper right', fontsize=10,
        )
    ax.axis('off')
