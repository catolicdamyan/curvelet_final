"""Deteccion de conexion/desconexion de un estuario intermitente mediante
snakes GVF con realce multiescala tipo curvelet.

Modulos:
    config        parametros del pipeline
    preprocessing clasificacion de color y realce de contraste
    snake         snake GVF y utilidades geometricas
    multiscale    decomposicion multiescala (sustituto de curvelets)
    pipeline      pipeline completo (detect_frame) y utilidades de graficado
"""
from .pipeline import detect_frame, plot_resultado, plot_seed

__all__ = ['detect_frame', 'plot_resultado', 'plot_seed']
