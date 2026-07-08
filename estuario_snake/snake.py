"""Snake GVF (contorno activo parametrico) y utilidades geometricas.

Implementa el modelo de Kass et al. (1987) con fuerza externa GVF (Xu &
Prince, 1998), inicializado desde la region de tierra alcanzable por
inundacion (flood-fill) en vez de un simple circulo, y el criterio de
interseccion entre contornos usado para decidir la conexion/desconexion.
"""
from collections import deque

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter, map_coordinates, laplace
from skimage.measure import find_contours

from . import config as cfg


def snake_mask(x, y, shape):
    """Mascara binaria del interior de un contorno cerrado (x, y)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    path = Path(np.column_stack([x, y]))
    return path.contains_points(pts).reshape(h, w)


def seed_disk_mask(cx, cy, rad, shape):
    """Mascara de un disco circular (usada para la semilla inicial)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2


def flood_land(land, barrier, cx, cy):
    """Tierra conectada a la semilla (cx, cy) sin cruzar agua/espuma."""
    h, w = land.shape
    reach = np.zeros((h, w), bool)
    q = deque([(int(round(cx)), int(round(cy)))])
    seen = set()
    while q:
        x, y = q.popleft()
        if (x, y) in seen or x < 0 or x >= w or y < 0 or y >= h:
            continue
        seen.add((x, y))
        if barrier[y, x] or not land[y, x]:
            continue
        reach[y, x] = True
        q.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
    return reach


def seeds_share_land(land, barrier, seeds):
    """Indica si todas las semillas alcanzan exactamente la misma tierra
    (es decir, si estan conectadas por tierra continua)."""
    reaches = [flood_land(land, barrier, cx, cy) for cx, cy, _ in seeds]
    if len(reaches) < 2:
        return True, reaches
    return np.array_equal(reaches[0], reaches[1]), reaches


def resample(x, y, n):
    """Reparametriza el contorno cerrado en n puntos equiespaciados por
    longitud de arco."""
    xc = np.concatenate([x, x[:1]])
    yc = np.concatenate([y, y[:1]])
    d = np.sqrt(np.diff(xc) ** 2 + np.diff(yc) ** 2)
    s = np.concatenate([[0.0], np.cumsum(d)])
    sn = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.interp(sn, s, xc), np.interp(sn, s, yc)


def land_contour(reach, cx, cy, n):
    """Contorno exterior de la tierra alcanzable (por curvas de nivel),
    usado como inicializacion del snake en vez de un circulo."""
    h, w = reach.shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    padded = np.pad(reach, 1, mode='constant', constant_values=False)
    cs = find_contours(padded.astype(float), 0.5)
    best = None
    best_cov = -1
    for c in cs:
        x = c[:, 1] - 1.0
        y = c[:, 0] - 1.0
        path = Path(np.column_stack([x, y]))
        cov = int((reach & path.contains_points(pts).reshape(h, w)).sum())
        if cov > best_cov:
            best_cov = cov
            best = (x, y)
    if best is not None and best_cov > 0:
        return resample(best[0], best[1], n)
    return None, None


def edge_map(lidx, valid, sigma, barrier=None):
    """Mapa de bordes multiescala a partir del indice de tierra `lidx`,
    combinando el gradiente de la mascara binaria, del indice continuo, de
    la barrera agua/espuma y de la region valida, cada uno suavizado a la
    escala `sigma` (analogo practico del mapa de bordes por umbralizacion
    de coeficientes curvelet del metodo original)."""
    land_bin = ((lidx >= cfg.LAND_THR) & valid).astype(float)
    g = gaussian_filter(land_bin, sigma)
    gy, gx = np.gradient(g)
    m = np.hypot(gx, gy)
    gs = gaussian_filter(lidx * valid.astype(float), sigma)
    gy2, gx2 = np.gradient(gs)
    m = np.maximum(m, np.hypot(gx2, gy2))
    if barrier is not None:
        gb = gaussian_filter(barrier.astype(float), max(0.6, sigma * 0.45))
        gy4, gx4 = np.gradient(gb)
        m = np.maximum(m, np.hypot(gx4, gy4) * 1.15)
    gv = gaussian_filter(valid.astype(float), max(1.0, sigma * 0.8))
    gy3, gx3 = np.gradient(gv)
    m = np.maximum(m, np.hypot(gx3, gy3) * 0.85)
    m = m * valid.astype(float)
    return m / (m.max() + 1e-8)


def gvf_field(f, mu, iters):
    """Campo de flujo de vector de gradiente (GVF, Xu & Prince 1998): difunde
    el gradiente del mapa de bordes `f` para ampliar el rango de captura del
    snake, resolviendo la ecuacion de difusion de forma iterativa."""
    fy, fx = np.gradient(f)
    mag = fx ** 2 + fy ** 2
    u = fx.copy()
    v = fy.copy()
    for _ in range(iters):
        u += mu * laplace(u) - (u - fx) * mag
        v += mu * laplace(v) - (v - fy) * mag
    nm = np.hypot(u, v) + 1e-8
    return u / nm, v / nm


def snake_matrix(n, alpha, beta, gamma):
    """Matriz de energia interna del snake cerrado (tension alpha, rigidez
    beta); devuelve la inversa de (A + gamma*I) para el paso implicito."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2 * alpha + 6 * beta
        A[i, (i - 1) % n] = -(alpha + 4 * beta)
        A[i, (i + 1) % n] = -(alpha + 4 * beta)
        A[i, (i - 2) % n] = beta
        A[i, (i + 2) % n] = beta
    return np.linalg.inv(A + gamma * np.eye(n))


def evolve(x, y, u, v, A_inv, gamma, kappa, iters):
    """Evolucion implicita del snake: energia interna + fuerza externa (GVF),
    recorte a los bordes de la imagen y reparametrizacion."""
    h, w = u.shape
    for _ in range(iters):
        fx = map_coordinates(u, [y, x], order=1, mode='nearest')
        fy = map_coordinates(v, [y, x], order=1, mode='nearest')
        x = A_inv @ (gamma * x + kappa * fx)
        y = A_inv @ (gamma * y + kappa * fy)
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        x, y = resample(x, y, len(x))
    return x, y


def reach_coverage(x, y, reach):
    """Fraccion de la region `reach` cubierta por el interior del contorno
    (x, y); se usa para detectar si el snake colapso lejos de la tierra."""
    h, w = reach.shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    path = Path(np.column_stack([x, y]))
    inside = path.contains_points(pts).reshape(h, w)
    target = int(reach.sum())
    if target == 0:
        return 0.0
    return float((reach & inside).sum()) / target


def evolve_snake(lidx, valid, reach, cx0, cy0, rad, n, barrier=None,
                  kappa=cfg.KAPPA, snake_iters=cfg.SNAKE_ITERS):
    """Detecta el contorno tierra-agua para una semilla: inicializa desde el
    borde de la tierra alcanzable, evoluciona el snake GVF de escala gruesa a
    fina, y revierte al contorno inicial si el ajuste final pierde
    demasiada cobertura de la region alcanzable (salvaguarda de robustez)."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    x_seed = cx0 + rad * np.cos(t)
    y_seed = cy0 + rad * np.sin(t)
    x_cont, y_cont = land_contour(reach, cx0, cy0, n)
    if x_cont is None:
        x_cont, y_cont = x_seed, y_seed
    base_cov = reach_coverage(x_cont, y_cont, reach)

    x, y = x_cont.copy(), y_cont.copy()
    A_inv = snake_matrix(n, cfg.ALPHA, cfg.BETA, cfg.GAMMA)
    for sigma in cfg.DETECT_SIGMAS:
        f = edge_map(lidx, valid, sigma, barrier=barrier)
        u, v = gvf_field(f, cfg.GVF_MU, cfg.GVF_ITERS)
        xn, yn = evolve(x, y, u, v, A_inv, cfg.GAMMA, kappa, snake_iters)
        x, y = xn, yn

    if base_cov > 0 and reach_coverage(x, y, reach) < cfg.MIN_REACH_COVERAGE * base_cov:
        x, y = x_cont, y_cont
    return x, y


def closed(a):
    """Cierra el contorno repitiendo el primer punto al final (graficar)."""
    return np.append(a, a[0])


def snake_intersection_pct(x0, y0, x1, y1, shape):
    """Porcentaje de superposicion entre dos contornos: interseccion sobre
    el area minima (~100% = mismo contorno; ~0% = sin solapamiento real)."""
    m0 = snake_mask(x0, y0, shape)
    m1 = snake_mask(x1, y1, shape)
    a0 = int(m0.sum())
    a1 = int(m1.sum())
    inter = int((m0 & m1).sum())
    union = int((m0 | m1).sum())
    denom = min(a0, a1)
    pct_min = 100.0 * inter / denom if denom else 0.0
    pct_iou = 100.0 * inter / union if union else 0.0
    return {
        'area_0_px': a0,
        'area_1_px': a1,
        'interseccion_px': inter,
        'union_px': union,
        'interseccion_pct': pct_min,
        'iou_pct': pct_iou,
    }


def evaluate_intersection(ix, seeds_connected, lagoon_open):
    """Veredicto textual de conexion/desconexion a partir del porcentaje de
    interseccion entre los dos contornos y del estado de la laguna."""
    pct = ix['interseccion_pct']
    if seeds_connected:
        if pct >= cfg.INTERSECT_OK_CONNECTED:
            return 'OK (tierra conectada, contornos coinciden)'
        if pct >= 50.0:
            return 'parcial (tierra conectada, poco solapamiento)'
        return 'FALLO (tierra conectada pero contornos distintos)'
    if lagoon_open:
        if pct <= cfg.INTERSECT_OK_DISCONNECTED:
            return 'OK (laguna abierta al mar, sin solapamiento)'
        if pct <= 15.0:
            return 'parcial (leve cruce sobre canal fino)'
        return 'FALLO (cruce indebido sobre agua conectada al mar)'
    if pct >= cfg.INTERSECT_OK_CONNECTED:
        return 'OK (laguna cerrada, misma tierra)'
    if pct >= 30.0:
        return 'parcial (laguna cerrada, solapamiento parcial)'
    return 'FALLO (laguna cerrada, contornos separados)'
