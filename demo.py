#!/usr/bin/env python
"""Demo de una sola linea: detecta el borde tierra-agua de un cuadro con dos
semillas fijas y reporta si el estuario esta conectado o desconectado.

Uso:
    python demo.py                     # usa data/frame_0001.jpg
    python demo.py data/frame_0010.jpg # usa un cuadro cualquiera

Guarda la figura de resultado en la carpeta actual como
"resultado_<nombre_del_cuadro>.png" y no requiere argumentos para correr.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from estuario_snake import detect_frame, plot_resultado
from estuario_snake.snake import evaluate_intersection

DEFAULT_FRAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'frame_0001.jpg')


def main(frame_path):
    folder, frame = os.path.split(os.path.abspath(frame_path))
    result = detect_frame(frame, folder)

    ix = result['ix']
    pct = ix['interseccion_pct'] if ix is not None else 0.0
    veredicto = 'sin datos'
    if ix is not None:
        veredicto = evaluate_intersection(ix, result['seeds_connected'], result['lagoon_open'])

    print('cuadro              : %s' % frame)
    print('tiempo de computo   : %.2f s' % result['t_computo'])
    print('interseccion        : %.1f %%' % pct)
    print('veredicto           : %s' % veredicto)

    plt.figure(figsize=(6, 6))
    plot_resultado(result['rgb'], result['seed_list'], result['snake_list'])
    plt.title(frame)
    plt.tight_layout()
    out_name = 'resultado_%s.png' % os.path.splitext(frame)[0]
    plt.savefig(out_name, dpi=200, bbox_inches='tight')
    print('figura guardada en  : %s' % out_name)


if __name__ == '__main__':
    frame_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FRAME
    main(frame_arg)
