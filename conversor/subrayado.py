"""Subrayados (1/1/2027). En un PDF digital son rayas finas dibujadas justo debajo de las letras; en un escaneo se buscan en la imagen.

Sirven para dos cosas: el .md los marca (<u>así</u>) y un renglón subrayado entero es un título, que va en su propio párrafo.
No cuentan los bordes de un cuadro (van más abajo y siguen de largo) ni las rayas que alguien hizo a mano sobre la fotocopia
(torcidas, de grosor desparejo, que no empiezan ni terminan con la palabra)."""
import numpy as np
import pymupdf

FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP


# ---------------------------------------------------------------- digital
def _horizontales(p):
    """Rayas finas de la página: ([(x0, x1, y, grosor)] horizontales, ya unidas las que siguen una de otra; [(x, y0, y1)] verticales)."""
    hor, ver = [], []
    try:
        for d in p.get_cdrawings():
            for it in d['items']:
                if it[0] == 'l':
                    (x0, y0), (x1, y1) = it[1], it[2]
                    g = d.get('width') or 1.0
                elif it[0] == 're':
                    x0, y0, x1, y1 = it[1][:4]
                    g = min(abs(y1 - y0), abs(x1 - x0))
                    if 's' in (d.get('type') or '') and abs(x1 - x0) > 4 and abs(y1 - y0) > 4:      # un recuadro: sus cuatro lados
                        ver += [(x0, min(y0, y1), max(y0, y1)), (x1, min(y0, y1), max(y0, y1))]
                        hor += [(min(x0, x1), max(x0, x1), y, d.get('width') or 1.0) for y in (y0, y1)]
                        continue
                else:
                    continue
                if abs(y1 - y0) < 2.2 and abs(x1 - x0) > 2 and g < 2.6:
                    hor.append((min(x0, x1), max(x0, x1), (y0 + y1) / 2, max(g, abs(y1 - y0))))
                elif abs(x1 - x0) < 2.2 and abs(y1 - y0) > 3:
                    ver.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
            if len(hor) > 4000:
                return [], []
    except Exception:
        return [], []
    hor.sort(key=lambda h: (round(h[2] * 2), h[0]))
    out = []
    for h in hor:
        o = out[-1] if out else None
        if o and abs(o[2] - h[2]) < .7 and h[0] - o[1] < 1.6:
            out[-1] = (o[0], max(o[1], h[1]), o[2], max(o[3], h[3]))
        else:
            out.append(h)
    return out, ver


def digitales(p):
    """Las rayas que subrayan letras en una página digital: [(x0, x1, y)], en puntos."""
    hor, ver = _horizontales(p)
    if not hor:
        return []
    filas = []
    for b in p.get_text('rawdict', flags=FLAGS)['blocks']:
        for l in b.get('lines', ()):
            if l['dir'][0] < .99:
                continue
            for s in l['spans']:
                for c in s['chars']:
                    if c['c'].strip():
                        filas.append((c['origin'][1], c['bbox'][0], c['bbox'][2], s['size'] or 1.0))
    filas.sort(key=lambda f: f[0])
    ys, usadas = np.array([f[0] for f in filas]) if filas else np.zeros(0), []
    for x0, x1, y, g in hor:
        i, j = np.searchsorted(ys, y - 14), np.searchsorted(ys, y + 1.5)
        v = [f for f in filas[i:j] if -.06 * f[3] < y - f[0] < .3 * f[3] and f[1] > x0 - .55 * (f[2] - f[1]) - .6 and f[2] < x1 + .55 * (f[2] - f[1]) + .6]
        if not v:
            continue
        v.sort(key=lambda f: f[1])
        z = sorted(f[3] for f in v)[len(v) // 2]
        corre = sorted(y - f[0] for f in v)[len(v) // 2] / z
        izq, der = v[0][1] - x0, x1 - v[-1][2]
        if sum(f[2] - f[1] for f in v) < .5 * (x1 - x0) or izq > .6 * z or der > 1.6 * z:
            continue                                             # una raya que sigue de largo: un separador, una línea para completar
        celda = any(min(abs(a - x0), abs(a - x1)) < 2.5 and b - 2 < y < c + 2 for a, b, c in ver)
        if corre > .21 and (celda or izq > .25 * z or der > .5 * z) or celda and corre > .15:
            continue                                             # el borde de un cuadro
        # el borde de un cuadro sin costados: hay otras rayas igual de largas, un renglón más arriba o más abajo
        if corre > .17 and sum(abs(o[0] - x0) < 1.5 and abs(o[1] - x1) < 1.5 and 5 < abs(o[2] - y) < 60 for o in hor) >= 2:
            continue
        usadas.append((x0, x1, y))
    return usadas


def toca(c, z, usadas):
    """¿Esa letra (de rawdict) tiene una de las rayas debajo?"""
    y, x = c['origin'][1], (c['bbox'][0] + c['bbox'][2]) / 2
    return any(a - .5 < x < b + .5 and -.06 * z < q - y < .3 * z for a, b, q in usadas)


def cuanto(it):
    """0: nada subrayado; 1: una parte; 2: el renglón entero. «it»: las palabras con su letra (cursiva.de_tramos)."""
    v = [c for w, c, _ in it if any(x.isalnum() for x in w)]
    k = sum(1 for c in v if int(c) & 2)
    return 0 if not k else 2 if k >= len(v) - (len(v) > 6) else 1
