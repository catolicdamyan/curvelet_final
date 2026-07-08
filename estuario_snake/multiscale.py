"""Decomposicion multiescala tipo piramide/starlet usada como sustituto
practico de la transformada curvelet del metodo original (Ma et al., 2006).

Genera la componente suave (piramide gaussiana), el modulo de detalle
(usado por el metodo semi-T) y las subbandas orientadas (usadas por el
metodo comp-T).
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def pyramid(im, levels):
    """Piramide gaussiana: version suavizada y submuestreada (factor 2 por
    nivel) de la imagen."""
    out = [im]
    for _ in range(levels - 1):
        out.append(gaussian_filter(out[-1], 1.0)[::2, ::2])
    return out


def detail_mag(im):
    """Modulo de la banda de detalle (todas las orientaciones combinadas),
    usado por el metodo semi-T de estimacion de movimiento."""
    bp = im - gaussian_filter(im, 2.0)
    gy, gx = np.gradient(bp)
    return np.hypot(gx, gy)


def subbands(im, thetas):
    """Subbandas direccionales: proyeccion del gradiente de la banda de
    detalle sobre cada orientacion `theta`, usadas por el metodo comp-T."""
    bp = im - gaussian_filter(im, 2.0)
    gy, gx = np.gradient(bp)
    return [np.abs(gx * np.cos(th) + gy * np.sin(th)) for th in thetas]


def curvelet_band(im, s_lo, s_hi):
    """Banda de detalle entre dos escalas (diferencia de gaussianas) y su
    modulo de gradiente, usada para ilustrar la descomposicion multiescala."""
    bp = gaussian_filter(im, s_lo) - gaussian_filter(im, s_hi)
    gy, gx = np.gradient(bp)
    return np.hypot(gx, gy)
