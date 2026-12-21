"""Revisa, en un escaneo mejorado ya publicado, cómo quedaron cortadas las hojas dobles. No cambia nada.

La página publicada muestra media hoja, pero adentro del PDF está la imagen de la hoja entera: de ahí se saca por dónde
se cortó. Avisa si el corte pisa letras, si quedó lejos del lomo del libro con letras de por medio o si una hoja con dos
páginas quedó sin separar. Son avisos para volver a pasar el programa por ese texto, no una prueba de que esté mal."""
import math
import re

import cv2
import numpy as np
import pymupdf

from . import escaneo

_N = rb'(-?[\d.]+)'
_MARCO = re.compile(_N + rb' ' + _N + rb' m\s+' + _N + rb' ' + _N + rb' l\s+' + _N + rb' ' + _N + rb' l\s+' + _N + rb' ' + _N +
                    rb' l\s+h\s+W\s+n', re.S)


def _parte(pg):
    """(xref de la imagen de la hoja, cuartos de giro, desde, hasta) de una página: qué parte del ancho de la hoja
    derecha muestra, de 0 a 1. None si la página no está armada con una sola imagen recortada."""
    ims = [x for x in pg.get_image_info(xrefs=True) if x['xref'] > 0 and x['width'] >= 300 and x['height'] >= 300]
    m = _MARCO.search(pg.read_contents())
    if len(ims) != 1 or not m:
        return None
    im = ims[0]
    v = [float(x) for x in m.groups()]
    alto = pg.rect.height
    try:
        inv = ~pymupdf.Matrix(*im['transform'])
    except Exception:
        return None
    a, b = im['transform'][0], im['transform'][1]
    k = int(round(math.degrees(math.atan2(b, a)) / 90)) % 4                   # cuartos de vuelta en el sentido del reloj
    xs = []
    for i in range(0, 8, 2):
        q = pymupdf.Point(v[i], alto - v[i + 1]) * inv                        # de la página al cuadrado de la imagen
        xs.append({0: q.x, 1: 1 - q.y, 2: 1 - q.x, 3: q.y}[k])
    xs.sort()
    return im['xref'], k, (xs[0] + xs[1]) / 2, (xs[2] + xs[3]) / 2


def _imagen(d, xref, k):
    x = pymupdf.Pixmap(d, xref)
    if x.colorspace is None or x.colorspace.n != 1 or x.alpha:
        x = pymupdf.Pixmap(pymupdf.csGRAY, x)
    g = np.frombuffer(x.samples, np.uint8).reshape(x.height, x.stride)[:, :x.width]
    return np.ascontiguousarray(np.rot90(g, -k)) if k else g.copy()


def _lomo(g):
    """El lomo, buscado en la imagen como está y llevada a 300 ppp de una hoja A4 apaisada (el programa la mira así)."""
    r = escaneo.lomo(g)
    if r[0] is None or not r[1]:
        f = 3508 / g.shape[1]
        if abs(f - 1) > .01:
            h = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            x, dos = escaneo.lomo(h)
            if x is not None and dos:
                return int(round(x / f)), dos
    return r


def _letras_entre(g, a, b):
    """Cuántas letras enteras hay entre dos columnas."""
    a, b = sorted((int(a), int(b)))
    h, w = g.shape
    n, _, st, _ = cv2.connectedComponentsWithStats((g[:, a:b] < 128).astype(np.uint8), connectivity=8)
    x0, an, al, ar = st[1:, 0], st[1:, 2], st[1:, 3], st[1:, 4]
    return int(((x0 > 1) & (x0 + an < b - a - 1) & (al > h * .005) & (al < h * .03) & (an > w * .0015) & (an < w * .03) & (ar > .15 * al * an) & (ar < .8 * al * an)).sum())


def revisar(d):
    """Lista de (páginas, aviso) con las hojas que habría que volver a cortar."""
    hojas = {}                                                                # imagen → [(página, desde, hasta)]
    for i, pg in enumerate(d):
        p = _parte(pg)
        if p:
            hojas.setdefault((p[0], p[1]), []).append((i + 1, p[2], p[3]))
    malos, cortes, enteras = [], [], []
    for c, partes in hojas.items():
        partes.sort(key=lambda t: t[1])
        pags = [t[0] for t in partes]
        g = _imagen(d, *c)
        if g.shape[1] < g.shape[0] * 1.15:
            continue
        if len(partes) == 1 and partes[0][2] - partes[0][1] > .9:             # la hoja entera, sin separar
            enteras.append((pags, _lomo(g)))
            continue
        corte = partes[0][2] if partes[0][1] < .05 else partes[0][1]          # el borde de adentro
        if not .2 < corte < .8:
            continue
        cortes.append((pags, corte, c))
        z, a = escaneo._letras_cerca(g, int(round(corte * g.shape[1])))
        pisa = int(z[min(len(z) - 1, max(0, int(round(corte * g.shape[1])) - a))])
        if pisa >= 4:
            malos.append((pags, f'pisa {pisa} letras'))
    if len(cortes) >= 4:
        medio = float(np.median([x for _, x, _ in cortes]))
        for pags, x, c in cortes:
            if abs(x - medio) > .05:
                g = _imagen(d, *c)
                n = _letras_entre(g, x * g.shape[1], medio * g.shape[1])
                if n >= 15:
                    malos.append((pags, f'lejos del lomo, con {n} letras de por medio'))
    con = [p for p, r in enteras if r[0] is not None and r[1]]
    if con and len(con) + len(cortes) >= .25 * (len(enteras) + len(cortes)):
        malos += [(p, 'dos páginas en una hoja') for p in con]
    return malos


def resumen(malos):
    """Una línea para «Avisos»."""
    grupos = {}
    for pags, que in malos:
        k = 'pisa letras' if que.startswith('pisa') else 'lejos del lomo' if que.startswith('lejos') else que
        grupos.setdefault(k, []).append('-'.join(str(x) for x in pags))
    return '; '.join(f'cortes: {len(v)} {k} (págs. {", ".join(v[:12])}{"…" if len(v) > 12 else ""})' for k, v in grupos.items())
