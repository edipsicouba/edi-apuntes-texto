"""Revisa, en un escaneo mejorado ya publicado, cómo quedaron las páginas: el corte de las hojas dobles, páginas de
costado, letra chica y manchas de puntitos. No cambia nada.

La página publicada muestra media hoja, pero adentro del PDF está la imagen de la hoja entera: de ahí se saca por dónde
se cortó. Avisa si el corte parte renglones lejos del lomo o si una hoja con dos páginas quedó sin separar. Son avisos para volver a pasar el programa por ese texto, no una prueba de que esté mal."""
import math
import re

import cv2
import numpy as np
import pymupdf

from . import escaneo

_N = rb'(-?[\d.]+)'
_MARCO = re.compile(_N + rb' ' + _N + rb' m\s+' + _N + rb' ' + _N + rb' l\s+' + _N + rb' ' + _N + rb' l\s+' + _N + rb' ' + _N +
                    rb' l\s+h\s+W\s+n', re.S)


def _como_se_armo(d):
    """Las láminas de costado se publican con un giro de página: para medir, la página tal como se armó."""
    giros = [pg.rotation for pg in d]
    for pg in d:
        if pg.rotation:
            pg.set_rotation(0)
    return giros


def _como_estaba(d, giros):
    for pg, r in zip(d, giros):
        if r:
            pg.set_rotation(r)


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


def _renglones_partidos(g, x):
    """Cuántos renglones siguen de un lado al otro del corte: en un lomo hay aire entre las dos páginas."""
    h, w = g.shape
    a, b = max(0, int(x - .03 * w)), min(w, int(x + .03 * w))
    n, _, st, _ = cv2.connectedComponentsWithStats((g[:, a:b] < 128).astype(np.uint8), connectivity=8)
    x0, y0, an, al, ar = (st[1:, k] for k in range(5))
    letra = (al > h * .005) & (al < h * .03) & (an > w * .0015) & (an < w * .03) & (ar > .15 * al * an) & (ar < .8 * al * an)
    izq, der = {}, {}
    for c, y, m, t in zip(x0[letra] + a, y0[letra], an[letra], al[letra]):
        r = int((y + t / 2) / (.012 * h))
        if c + m <= x + 2:
            izq[r] = min(izq.get(r, w), x - (c + m))
        elif c >= x - 2:
            der[r] = min(der.get(r, w), c - x)
        else:
            izq[r] = der[r] = 0
    return sum(1 for r in izq if r in der and izq[r] + der[r] < .012 * w)


def revisar(d):
    """Lista de (páginas, aviso) con las hojas que habría que volver a cortar."""
    giros = _como_se_armo(d)
    try:
        return _revisar(d)
    finally:
        _como_estaba(d, giros)


def _revisar(d):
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
        if ((g < 40) | (g > 215)).mean() > .97:                               # fotocopia en blanco y negro: sin la trama
            f = 3508 / g.shape[1]
            m = escaneo.trama(g if f < 1.05 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST))
            if m:
                g = escaneo._sin(g, cv2.resize(m[1].astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
        if len(partes) == 1 and partes[0][2] - partes[0][1] > .9:             # la hoja entera, sin separar
            enteras.append((pags, _lomo(g)))
            continue
        corte = partes[0][2] if partes[0][1] < .05 else partes[0][1]          # el borde de adentro
        if not .2 < corte < .8:
            continue
        cortes.append((pags, corte, _renglones_partidos(g, corte * g.shape[1])))
    if cortes:
        medio = float(np.median([t[1] for t in cortes]))
        for pags, x, partidos in cortes:
            if partidos >= 3 and (len(cortes) < 4 or abs(x - medio) > .05):
                malos.append((pags, f'cortada sobre el texto ({partidos} renglones)'))
    con = [p for p, r in enteras if r[0] is not None and r[1]]
    if con and len(con) + len(cortes) >= .25 * (len(enteras) + len(cortes)):
        malos += [(p, 'dos páginas en una hoja') for p in con]
        con = []
    sin = [p for p, r in enteras if r[0] is None or not r[1]] + con
    if len(sin) >= 3:
        malos += [(p, 'apaisada sin lomo a la vista') for p in sin]
    return malos


_CAJA = re.compile(rb'q\s+' + _N + rb' ' + _N + rb' ' + _N + rb' ' + _N + rb' re\s+W\s+n')


def ancho_util(d):
    """Qué parte del ancho de la hoja ocupa el contenido en la página típica (en el celular, la hoja llena la pantalla:
    si el contenido ocupa la mitad, la letra se ve a la mitad). None si no se puede saber."""
    v = []
    giros = _como_se_armo(d)
    for pg in d:
        m = _CAJA.search(pg.read_contents())
        if m:
            v.append(float(m.group(3)) / pg.rect.width)
    _como_estaba(d, giros)
    return float(np.median(v)) if len(v) >= .5 * len(d) and v else None


def _vista(pg, dpi):
    pix = pg.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)


def de_costado(d):
    """Páginas con los renglones de costado."""
    malas = []
    for i, pg in enumerate(d):
        c = escaneo.costado(_vista(pg, 72), 72)
        if c is not None and c < escaneo.DE_COSTADO:
            malas.append(i + 1)
    return malas


def con_trama(d):
    """Páginas donde se ve una mancha grande de puntitos (lo oscuro alrededor del libro, en las fotocopias)."""
    malas = []
    giros = _como_se_armo(d)
    for i, pg in enumerate(d):
        m = _CAJA.search(pg.read_contents())
        gris = _vista(pg, 24)                                                 # a esta escala la mancha es un gris parejo
        gris = ((gris > 70) & (gris < 190)).astype(np.uint8)
        if not m or cv2.erode(gris, np.ones((7, 7), np.uint8)).mean() < .03:  # casi ninguna página sigue de acá
            continue
        x, y, w, h = (float(t) for t in m.groups())
        alto = pg.rect.height
        pix = pg.get_pixmap(dpi=escaneo.DPI, colorspace=pymupdf.csGRAY, clip=pymupdf.Rect(x, alto - y - h, x + w, alto - y))
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
        t = escaneo.trama(np.where(g < 128, 0, 255).astype(np.uint8))
        if t and t[0].mean() > .08:
            malas.append(i + 1)
    _como_estaba(d, giros)
    return malas


def resumen(malos):
    """Una línea para «Avisos»."""
    grupos = {}
    for pags, que in malos:
        k = 'cortadas sobre el texto' if que.startswith('cortada') else que
        grupos.setdefault(k, []).append('-'.join(str(x) for x in pags))
    return '; '.join(f'cortes: {len(v)} {k} (págs. {", ".join(v[:12])}{"…" if len(v) > 12 else ""})' for k, v in grupos.items())
