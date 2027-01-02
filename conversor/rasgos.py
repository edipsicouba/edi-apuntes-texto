"""Negritas, subrayados y viñetas en un escaneo (1/1/2027). En un PDF digital lo dice el archivo; en una hoja escaneada se mide en la imagen.

- Negrita: el grosor del trazo de cada palabra, comparado con el de las demás de su tamaño. Como en las cursivas, una palabra sola es una
  medida floja: se decide por tramos.
- Subrayado: una raya derecha, pareja, paralela al renglón, que empieza y termina con una palabra. Las que alguien hizo a mano sobre la
  fotocopia son torcidas, de grosor desparejo y no respetan dónde empieza una palabra: esas no cuentan.
- Viñeta: un punto lleno a la izquierda del renglón. Los lectores lo saltean o lo leen como «e», «o» o «*»."""
import re
import unicodedata

import numpy as np

from . import cursiva

FIN = re.compile(r'[.:;!?…»”")\]]\W*$')


def tinta(g):
    """La hoja en tinta (0 a 1), con el fondo parejo aunque la fotocopia tenga sombras."""
    import cv2
    c = cv2.resize(g, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    f = cv2.medianBlur(cv2.dilate(c, np.ones((5, 5), np.uint8)), 21)
    f = cv2.resize(f, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    b = 1 - g.astype(np.float32) / np.maximum(f, 40)
    o = np.percentile(b[::3, ::3][b[::3, ::3] > .25], 70) if (b[::3, ::3] > .25).sum() > 200 else .7
    return np.clip((b - .08) / max(.2, o - .08), 0, 1)


def grosor(b):
    """Grosor medio del trazo de una palabra, en píxeles: dos veces la tinta sobre el largo del borde. No depende de cuán borroneada esté."""
    if b.size < 30:
        return 0.0
    dx, dy = np.diff(b, axis=1)[:-1], np.diff(b, axis=0)[:, :-1]
    borde = np.sqrt(dx * dx + dy * dy).sum()
    return float(2 * b.sum() / borde) if borde > 8 else 0.0


# lo que cada letra engrosa o afina la medida de una palabra (ajustado sobre treinta hojas de libros distintos)
LETRA = {'C': -0.07, 'D': 0.05, 'F': 0.02, 'G': -0.04, 'H': 0.05, 'I': 0.05, 'L': 0.04, 'M': 0.03, 'O': -0.03, 'P': 0.05, 'Q': 0.03, 'R': 0.03, 'S':
         -0.05, 'T': 0.05, 'V': -0.06, 'b': 0.04, 'c': -0.1, 'd': 0.07, 'e': -0.03, 'f': 0.04, 'h': 0.11, 'j': -0.04, 'k': -0.02, 'l': 0.06, 'm':
         0.05, 'n': 0.05, 'o': -0.02, 'p': 0.1, 'q': 0.07, 's': -0.1, 'u': 0.03, 'v': -0.05, 'w': -0.05, 'x': -0.1}


def _tramo(med, ren, piso, k=18.0, cambio=3.2, entra=None, sale=None):
    """El reparto más verosímil entre palabras comunes y marcadas, por tramos de renglones seguidos. med: [(medida, peso)]. «entra» y «sale»:
    lo que cuesta empezar o terminar un tramo en cada palabra (menos, donde suele empezar o terminar un título)."""
    entra, sale = entra or [cambio] * len(med), sale or [cambio] * len(med)
    out, i = [False] * len(med), 0
    while i < len(med):
        j = i
        while j < len(med) and ren[j] == ren[i]:
            j += 1
        D, C, tr = 0.0, -entra[i], []
        for q in range(i, j):
            m, p = med[q]
            v = max(-5.0, min(7.0, k * (m - piso) * p))
            d2, c2 = max((D, 0), (C - (sale[q - 1] if q > i else 0), 1)), max((C, 1), (D - entra[q], 0))
            tr.append((d2[1], c2[1]))
            D, C = d2[0] - v / 2, c2[0] + v / 2
        e = 1 if C - sale[j - 1] > D else 0
        for q in range(j - 1, i - 1, -1):
            out[q] = bool(e)
            e = tr[q - i][e]
        i = j
    return out


def parejo(g, k):
    """Una foto con sombra, o una hoja gris: se divide por la claridad que tiene el papel en cada lugar y se emparejan los trazos. Si el papel ya es
    blanco, la imagen queda como está. k: puntos de la imagen por punto tipográfico. Devuelve (imagen, ¿la cambió?)."""
    import cv2
    e = max(1, int(round(k)))
    ch = cv2.resize(g, (max(1, g.shape[1] // e), max(1, g.shape[0] // e)), interpolation=cv2.INTER_AREA)
    f = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    f = cv2.GaussianBlur(cv2.medianBlur(f, 21), (0, 0), 6)
    b = f[f.shape[0] // 20:-max(1, f.shape[0] // 20), f.shape[1] // 20:-max(1, f.shape[1] // 20)]
    if b.size < 100 or float(np.percentile(b, 35)) > 212:        # más de la mitad del papel es blanco
        return g, False
    grande = lambda x: cv2.resize(x, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    t = 1 - np.clip(g.astype(np.float32) / np.maximum(grande(f), 12), 0, 1)
    m = cv2.dilate(cv2.resize(t, (ch.shape[1] * 2, ch.shape[0] * 2), interpolation=cv2.INTER_AREA), np.ones((25, 25), np.uint8))
    t = np.clip((t / np.maximum(grande(cv2.GaussianBlur(m, (0, 0), 14)), .18) - .12) / .75, 0, 1)
    return (255 - 255 * t).astype(np.uint8), True


def aclarar(g, k):
    """Da vuelta las franjas oscuras con letra blanca (el título de un cuadro, un rótulo): los lectores las leen mal o las saltean. Cambia la
    imagen y devuelve cuántas dio vuelta. k: píxeles por punto."""
    import cv2
    e = min(1.0, 2.0 / k)                                        # alcanza con mirar a 144 dpi
    c = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA) if e < 1 else g
    q = k * e
    t = (c < 92).astype(np.uint8)
    lado = max(3, int(2.2 * q))
    m = cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((lado, 2 * lado), np.uint8))          # la letra blanca queda tapada
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, int(7 * q)), max(3, int(26 * q))), np.uint8))      # y lo que no es una franja, afuera
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    H, W = c.shape
    veces = 0
    for i in range(1, n):
        x, y, w, h, s = (int(v) for v in st[i])
        if not 8 * q < h < 46 * q or w < 3 * h or s < .88 * w * h or x < 2 or y < 2 or x + w > W - 2 or y + h > H - 2:
            continue
        z = c[y:y + h, x:x + w]
        u = (z > 150).astype(np.uint8)
        blanco = float(u.mean())
        if not .04 < blanco < .42:
            continue
        o = c[max(0, y - 2):y + h + 2, x:x + w] < 110
        m2 = int(.3 * o.shape[0])
        if max(o[:m2].mean(1)) < .86 or max(o[-m2:].mean(1)) < .86 or max(z[:, :max(2, int(.25 * h))].mean(0) < 110) < 1:      # letras enormes, una trama: arriba y abajo no hay un borde todo oscuro
            continue
        _, _, sp, _ = cv2.connectedComponentsWithStats(u, connectivity=8)
        letras = [p for p in sp[1:] if .22 * h < p[3] < .95 * h and p[2] < 1.6 * h and p[4] > 6]
        if len(letras) < 4 or sum(p[2] for p in letras) < .12 * w:
            continue
        X0, Y0, X1, Y1 = int(x / e), int(y / e), int((x + w) / e), int((y + h) / e)
        g[Y0:Y1, X0:X1] = 255 - g[Y0:Y1, X0:X1]
        veces += 1
    return veces


def trazos(rs, b, k, altura):
    """El grosor del trazo de cada palabra, en logaritmo y contra el tamaño de la letra de la hoja: [[medida o None] de cada renglón]."""
    alto = [max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]
    letras = [len(r['t']) for r in rs]
    if not sum(letras):
        return [[None] * len(r['l']) for r in rs]
    z0, out = float(np.median(np.repeat(alto, letras))), []
    for r, z in zip(rs, alto):
        z = z0 if .7 * z0 < z < 1.3 * z0 else z
        v = []
        for q in r['l']:
            n = len(cursiva.nuc(q[2]))
            y = altura(r['eje'], (q[0] + q[1]) / 2)
            c = b[max(0, int((y - .75 * z) * k)):int((y + .62 * z) * k) + 1, max(0, int(q[0] * k)):int(q[1] * k) + 1]
            if c.size and c.mean() > .5:                         # letra blanca sobre una franja oscura
                c = 1 - c
            s = grosor(c) / k / z0 if n and c.size else 0
            if not s or c.mean() > .5:
                v.append(None)
            else:
                w = [ch for ch in unicodedata.normalize('NFD', q[2]) if ch.isalnum()]
                v.append(float(np.log(s)) - sum(LETRA.get(ch, 0) for ch in w) / max(1, len(w)))
        out.append(v)
    return out


def negritas(rs, grosores, altura, hs=None):
    """{(renglón, palabra)} en negrita: el trazo de cada palabra (ver «trazos») contra el de las palabras de alrededor que son de su tamaño.
    «hs»: el alto de la letra de cada renglón (ver «letra»)."""
    med, lug, ren, zs, xy, g0, ant = [], [], [], [], [], 0, None
    alto = [max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]
    letras = [len(r['t']) for r in rs]
    if not sum(letras):
        return set()
    z0 = float(np.median(np.repeat(alto, letras)))
    con = [i for i, h in enumerate(hs or ()) if h]
    h0 = float(np.median(np.repeat([hs[i] for i in con], [letras[i] for i in con]))) if con else 0
    for i, r in enumerate(rs):
        z = alto[i]
        if h0 and hs[i] and abs(np.log(hs[i] / h0) - np.log(z / z0)) < .36:
            z = z0 * hs[i] / h0
        else:
            z = z0 if .82 * z0 < z < 1.22 * z0 else z            # la medida del alto de un renglón baila un poco
        if ant and (ant['b'] != r['b'] or not -.3 * z < r['y0'] - ant['y0'] < 2.8 * z or min(ant['x1'], r['x1']) < max(ant['x0'], r['x0'])):
            g0 += 1
        ant = r
        for j, (q, s) in enumerate(zip(r['l'], grosores[i])):
            med.append((0.0, 0.0) if s is None else (s, min(2.6, .55 * len(cursiva.nuc(q[2])) ** .7 + .25)))
            lug.append((i, j))
            ren.append(g0)
            zs.append(z)
            xy.append(((q[0] + q[1]) / 2, altura(r['eje'], (q[0] + q[1]) / 2)))
    m, p, zs, xy = np.array([a for a, _ in med]), np.array([a for _, a in med]), np.array(zs), np.array(xy)
    t = np.log(zs / z0)                                          # el tamaño, contra el del texto
    cuerpo = (p > 0) & (np.abs(t) < .08)
    if (cuerpo & (p >= 1)).sum() < 12:
        cuerpo = (p > 0) & (np.abs(t) < .3)
        if (cuerpo & (p >= 1)).sum() < 12:
            return set()

    def centro(v, w, q):
        o = np.argsort(v)
        a = np.cumsum(w[o])
        return float(v[o][min(len(v) - 1, np.searchsorted(a, q * a[-1]))])

    def dos(c):
        """¿Las medidas forman dos montones separados, el de la letra común y el de la negrita? Devuelve el centro de cada uno."""
        v, w = m[c], p[c]
        a, d = centro(v, w, .12), centro(v, w, .88)
        for _ in range(12):
            g = v > (a + d) / 2
            if not g.any() or g.all():
                return None
            a, d = float(np.average(v[~g], weights=w[~g])), float(np.average(v[g], weights=w[g]))
        g = v > (a + d) / 2
        s = float(np.sqrt((np.average((v[~g] - a) ** 2, weights=w[~g]) * w[~g].sum() + np.average((v[g] - d) ** 2, weights=w[g]) * w[g].sum()) / w.sum()))
        return (a, d) if d - a > .125 and d - a > 3.3 * s and min(w[g].sum(), w[~g].sum()) > .14 * w.sum() else None

    def comun(c):
        a, f = centro(m[c], p[c], .5), centro(m[c], p[c], .2)
        u = dos(c) if c.sum() > 30 else None
        if u and a > (u[0] + u[1]) / 2 - .02:
            return u[0]                                          # más de la mitad en negrita: lo común es lo más fino
        return f if a - f > .2 else a
    texto = comun(cuerpo)
    mitad = centro(m[cuerpo], p[cuerpo], .5) - texto > .05       # lo de alrededor de una palabra puede ser todo negrita: no sirve para comparar
    rel, grupos = np.zeros(len(m)), {}
    for a in np.flatnonzero(p > 0):
        q = round(float(t[a]) / .04)
        if q not in grupos:                                      # las palabras de su mismo tamaño, si son muchas (el texto, las notas al pie)
            g = (p > 0) & (np.abs(t - q * .04) < .08)
            grupos[q] = (g, comun(g)) if abs(q) <= 2 or (g & (p >= 1)).sum() > max(40, .12 * (p >= 1).sum()) else None
        if grupos[q]:
            g, base = grupos[q]
            corr = 0.0
        else:                                                    # un título en letra más grande tiene el trazo más grueso sin estar en negrita; en la chica, no tanto más fino
            if t[a] < -.35:                                      # pocas palabras muy chicas: no hay con qué compararlas
                p[a] = 0
                continue
            g, base, corr = cuerpo, texto, float(t[a]) * (.95 if t[a] > 0 else 0 if rs[lug[a][0]]['l'][lug[a][1]][2].isupper() else .4)
        c = np.flatnonzero(g & (np.abs(xy[:, 1] - xy[a, 1]) < 10 * z0) & (np.abs(xy[:, 0] - xy[a, 0]) < 14 * z0))
        c = c[c != a]
        rel[a] = m[a] - corr - (min(base + (.03 if mitad else .1), max(base - .25, centro(m[c], p[c], .42))) if len(c) > 7 else base)
    entra, sale = [3.2] * len(m), [3.2] * len(m)
    for a, (i, j) in enumerate(lug):                             # un título corrido: empieza con el párrafo, después de una viñeta o una raya, y termina en un punto
        l = rs[i]['l']
        if j == 0 and (a == 0 or ren[a - 1] != ren[a] or FIN.search(rs[i - 1]['t']) or rs[i]['x0'] > rs[i - 1]['x0'] + .8 * z0) or j == 1 and not cursiva.nuc(l[0][2]) or j == 1 and len(l[0][2]) == 1:
            entra[a] = 1.8
        if re.search(r'[.:—–]$', l[j][2]) or j + 1 < len(l) and re.match(r'^[—–-]', l[j + 1][2]) or j + 1 == len(l) and (a + 1 == len(lug) or ren[a + 1] != ren[a] or rs[i]['x1'] < rs[lug[a + 1][0]]['x1'] - 3 * z0):
            sale[a] = 1.8
    si = _tramo([(float(a), float(w)) for a, w in zip(rel, p)], ren, .125, entra=entra, sale=sale)
    a = 0
    while a < len(si):                                           # dónde empieza y dónde termina cada tramo
        if not si[a]:
            a += 1
            continue
        e = a
        while e + 1 < len(si) and si[e + 1] and ren[e + 1] == ren[a]:
            e += 1
        medio = float((rel[a:e + 1] * p[a:e + 1]).sum() / max(.01, p[a:e + 1].sum()))
        (i, j), (i2, j2) = lug[a], lug[e]
        sigue = a and ren[a - 1] == ren[a] and j == 0 and rs[i]['x0'] < rs[i - 1]['x0'] + .6 * z0 and rs[i - 1]['x1'] > max(r['x1'] for r in rs[max(0, i - 6):i + 7] if min(r['x1'], rs[i]['x1']) > max(r['x0'], rs[i]['x0'])) - 2.5 * z0 and not FIN.search(rs[i - 1]['t'])
        sigue = sigue or j and j >= len(rs[i]['l']) - 2 and i2 > i and not FIN.search(rs[i]['l'][j - 1][2])      # o con la última palabra de un renglón
        largo = sum(sum(ch.isalpha() for ch in rs[u]['l'][v][2]) for u, v in lug[a:e + 1])
        todo = a == 0 or lug[a][1] == 0 and (e + 1 == len(si) or lug[e + 1][0] != lug[e][0])
        if sigue and medio < .24 or medio < (.13 if largo > 13 else .2 if largo > 4 else .3) or largo < 5 and not todo or not largo:      # empieza justo con un renglón que sigue la oración del de arriba: es la fotocopia, más oscura ahí
            si[a:e + 1] = [False] * (e + 1 - a)
        else:
            while e > a and (rel[e] < .06 and p[e] > 1 or re.match(r'^\W*$', rs[lug[e][0]]['l'][lug[e][1]][2])):      # lo que quedó pegado en las puntas
                si[e] = False
                e -= 1
            while a < e and rel[a] < .06 and p[a] > 1:
                si[a] = False
                a += 1
            o = a - 1                                            # y lo que quedó afuera por poco
            while o >= 0 and ren[o] == ren[a] and lug[o][0] >= lug[a][0] - 1 and rel[o] > .5 * medio and p[o] and (lug[o][0] == lug[a][0] or p[o] > 1.5):
                si[o] = True
                o -= 1
            while e + 1 < len(si) and ren[e + 1] == ren[a] and lug[e + 1][0] == lug[e][0] and rel[e + 1] > .5 * medio and p[e + 1] and sale[e] > 2:
                e += 1
                si[e] = True
        a = e + 1
    ok = {lug[a] for a in range(len(si)) if si[a]}
    if len(ok) > .8 * (p > 0).sum():                             # toda la hoja: la letra es así
        return set()
    return ok


def letra(b, r, k, altura):
    """El alto de la «x» de un renglón, en puntos: de donde el renglón se llena de tinta a donde se vacía."""
    z = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
    n = int(1.15 * z * k)
    filas = np.zeros(2 * n + 1)
    largo = 0
    for q in r['l']:
        x0, x1 = int(q[0] * k), int(q[1] * k)
        if x1 - x0 < 3 or not cursiva.nuc(q[2]):
            continue
        for x in range(x0, x1, max(8, int(z * k))):              # de a pedazos: el renglón puede estar torcido
            e = min(x1, x + max(8, int(z * k)))
            y = int(round(altura(r['eje'], (x + e) / 2 / k) * k))
            a, d = y - n, y + n + 1
            v = b[max(0, a):d, x:e]
            if v.shape[0]:
                filas[max(0, -a):max(0, -a) + v.shape[0]] += v.sum(1)
                largo += e - x
    if largo < .8 * z * k:
        return 0.0
    f = filas / largo
    a = max(1, int(.07 * z * k))
    f = np.convolve(f, np.ones(2 * a + 1) / (2 * a + 1), 'same')
    d = f[2 * a:] - f[:-2 * a]                                   # d[i]: lo que cambia alrededor de la fila i + a
    arriba, abajo = d[:n - a], d[n - a:]
    if not len(arriba) or not len(abajo) or arriba.max() < .03 or abajo.min() > -.03:
        return 0.0
    h = (int(abajo.argmin()) + n - int(arriba.argmax()) - a) / k
    v = [ch for ch in r['t'] if ch.isalnum()]
    altas = sum(1 for ch in v if ch.isupper() or ch.isdigit()) / max(1, len(v))
    if altas > .6:
        return h / 1.42
    if altas > .34:
        return 0.0
    if len(v) < 40:                                              # pocas letras: que lo confirme el alto de cada una
        import cv2
        hs = []
        for q in r['l']:
            y = altura(r['eje'], (q[0] + q[1]) / 2)
            t = (b[max(0, int((y - 1.1 * z) * k)):int((y + .8 * z) * k), max(0, int(q[0] * k)):int(q[1] * k) + 1] > .45).astype(np.uint8)
            if t.size:
                _, _, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
                hs += [s[3] / k for s in st[1:] if s[3] > .3 * h * k and s[4] > .05 * (h * k) ** 2]
        largas = sum(1 for ch in v if ch.isupper() or ch.isdigit() or ch in 'bdfhklijtpqgyñáéíóúü') / len(v)
        if len(hs) < .4 * len(v):
            return 0.0
        u = sorted(hs)[int(len(hs) * max(0.0, 1 - largas) / 2)]
        if abs(np.log(u / h)) > .14:
            return 0.0
    return h


def _rayas(b, k, z):
    """Las rayas horizontales finas de la hoja: [(x0, x1, a, c, torcida, grosor, desparejo)], en puntos; la altura en x es a + c·x."""
    import cv2
    t = (b > .42).astype(np.uint8)
    largo = max(18, int(1.5 * z * k))
    m = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((1, largo), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, max(5, int(.5 * z * k))), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, s = st[i]
        if w < 1.3 * z * k or h > max(.5 * z * k, .03 * w + .3 * z * k):
            continue
        c = lab[y:y + h, x:x + w] == i
        hay = np.flatnonzero(c.any(0))
        ys = (c * np.arange(h)[:, None]).sum(0)[hay] / c.sum(0)[hay]
        # el grosor, en la tinta de verdad
        y0, y1 = max(0, y - int(.25 * z * k)), y + h + int(.25 * z * k)
        v = b[y0:y1, x:x + w][:, hay]
        ejes = np.clip((ys + y - y0).round().astype(int), 0, v.shape[0] - 1)
        r = max(2, int(.16 * z * k))
        g = np.array([v[max(0, e - r):e + r + 1, q].sum() for q, e in enumerate(ejes)])
        g = np.minimum(g, 2 * r + 1)
        a = np.polyfit(hay, ys, 1) if len(hay) > 8 else (0.0, float(ys.mean()))
        torc = float(np.abs(ys - np.polyval(a, hay)).mean())
        med = float(np.median(g))
        out.append((x / k, (x + w) / k, (y + a[1]) / k - a[0] * x / k, float(a[0]), torc / k, med / k, float(np.median(np.abs(g - med)) / max(.5, med))))
    return out


def dibujo(g, k, rs):
    """Las rayas de la hoja, para armar después los cuadros: {'h': [[x0, x1, y en x0, y en x1, grosor]], 'v': [[x arriba, x abajo, y0, y1, grosor]]}, en puntos."""
    import cv2
    z = float(np.median([max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs])) if rs else 8.0
    b = tinta(g)
    H = [[x0, x1, a + c * x0, a + c * x1, gr] for x0, x1, a, c, torc, gr, desp in _rayas(b, k, z) if x1 - x0 > 1.8 * z and torc < .12 * z]
    t = (b > .42).astype(np.uint8)
    m = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((max(18, int(2.1 * z * k)), 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(5, int(.5 * z * k)), 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    V = []
    for i in range(1, n):
        x, y, w, h, s = (int(v) for v in st[i])
        if h < 2 * z * k or w > max(.4 * z * k, .03 * h + .25 * z * k):
            continue
        c = lab[y:y + h, x:x + w] == i
        filas = np.flatnonzero(c.any(1))
        xs = (c * np.arange(w)[None, :]).sum(1)[filas] / c.sum(1)[filas]
        a = np.polyfit(filas, xs, 1) if len(filas) > 8 else (0.0, float(xs.mean()))
        V.append([(x + a[1]) / k, (x + a[1] + a[0] * h) / k, y / k, (y + h) / k, s / max(1, len(filas)) / k])
    return {'h': sorted(H, key=lambda v: v[2])[:600], 'v': sorted(V, key=lambda v: v[0])[:600]}


def sin_rayas(b, k, z):
    """La hoja sin las rayas horizontales largas (subrayados, filetes, cuadros), para medir solo las letras."""
    import cv2
    t = (b > .35).astype(np.uint8)
    m = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((1, max(18, int(1.9 * z * k))), np.uint8))
    gruesa = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, int(.32 * z * k)), 1), np.uint8))      # una franja oscura o el borde de la fotocopia no es una raya
    m = cv2.dilate(m & ~gruesa, np.ones((3, 3), np.uint8))
    return np.where(m > 0, 0, b) if m.any() else b


def subrayadas(rs, b, k, altura):
    """{(renglón, palabra)} con una raya impresa debajo."""
    zs = [r.get('tam') or (r['y1'] - r['y0']) for r in rs]
    if not zs:
        return set()
    z0 = float(np.median(zs))
    ok, todas, de = set(), 0, {}
    for s in _rayas(b, k, z0):
        x0, x1, a, c = s[:4]
        mejor = None
        for i, r in enumerate(rs):
            if min(x1, r['x1']) - max(x0, r['x0']) < .5 * (x1 - x0):
                continue
            z, x = zs[i], (max(x0, r['x0']) + min(x1, r['x1'])) / 2
            d = (a + c * x - altura(r['eje'], x)) / z
            if .3 < d < 1.02 and (mejor is None or d < mejor[0]):
                mejor = (d, i)
        if mejor and mejor[0] > .46:                             # más arriba es el pie de una «L»
            de.setdefault(mejor[1], []).append((x0, x1, mejor[0], s))
    for i, v in de.items():
        r, z = rs[i], zs[i]
        g = []
        for x0, x1, d, s in sorted(v):                           # la raya puede venir cortada en pedazos
            todas += 1
            if s[4] > .045 * z or s[5] > .2 * z or s[6] > .36:
                continue
            if g and x0 - g[-1][1] < 1.5 * z and abs(d - g[-1][2]) < .1:
                g[-1] = (g[-1][0], x1, d, g[-1][3] + [s])
            else:
                g.append((x0, x1, d, [s]))
        for x0, x1, d, ss in g:
            js = [j for j, q in enumerate(r['l']) if x0 - .25 * z < (q[0] + q[1]) / 2 < x1 + .25 * z]
            if not js or not any(len(cursiva.nuc(r['l'][j][2])) > 1 for j in js):
                continue
            izq, der = x0 - r['l'][js[0]][0], x1 - r['l'][js[-1]][1]
            e = [altura(r['eje'], r['l'][js[0]][0]), altura(r['eje'], r['l'][js[-1]][1])]
            pend = (e[1] - e[0]) / max(1.0, r['l'][js[-1]][1] - r['l'][js[0]][0])
            if not -.55 * z < izq < .5 * z or not -.6 * z < der < .8 * z or any(abs(s[3] - pend) > .014 + .12 * z / max(z, s[1] - s[0]) for s in ss):
                continue
            alto, borde = int(1.1 * z * k), False                # el borde de un cuadro: tiene una raya vertical en la punta
            for x, s in ((x0, ss[0]), (x1, ss[-1])):
                y = (s[2] + s[3] * x) * k
                w = b[max(0, int(y - alto)):int(y + alto), max(0, int(x * k) - int(.5 * z * k)):int(x * k) + int(.5 * z * k)]
                if w.size and max((w > .4).mean(0), default=0) > .85:
                    borde = True
            if not borde:
                ok |= {(i, j) for j in js}
    n = sum(len(r['l']) for r in rs)
    if len({i for i, _ in ok}) > max(6, .35 * len(rs)) or todas > 3 * max(1, len({i for i, _ in ok})) and todas > 5 or len(ok) > .4 * n:
        return set()                                             # media hoja subrayada, o casi todas las rayas torcidas: las hizo un lector
    return ok


MAL_LEIDA = re.compile(r'^[eoacO0*«»¢©®°·•.\-–—+■□▪●◦¿"\'~=>]{1,2}$')


def vinetas(rs, b, k, altura):
    """{renglón: (x0, x1, ¿la primera palabra es la viñeta mal leída?)}."""
    import cv2
    t = (b > .5).astype(np.uint8)
    cand = []
    for i, r in enumerate(rs):
        if not r['l']:
            continue
        z = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
        sep = len(r['l']) > 1 and r['l'][1][0] - r['l'][0][1] > .18 * z
        mala = bool(MAL_LEIDA.match(r['l'][0][2])) and sep
        letra_ = not mala and sep and len(r['l'][0][2]) == 1     # «E Sensiología»: un cuadradito negro leído como una letra
        mala = mala or letra_
        x1 = r['l'][1][0] if mala else r['l'][0][0]
        y = altura(r['eje'], r['l'][0][0])
        X0, X1, Y0, Y1 = max(0, int((x1 - 5.5 * z) * k)), int((x1 - .12 * z) * k), max(0, int((y - .75 * z) * k)), int((y + .75 * z) * k)
        if X1 - X0 < 4:
            continue
        c = t[Y0:Y1, X0:X1]
        if not c.any():
            continue
        n, _, st, ce = cv2.connectedComponentsWithStats(c, connectivity=8)
        v = []
        for q in range(1, n):
            x, yy, w, h, s = (int(a) for a in st[q])
            if s < .006 * (z * k) ** 2 or x == 0 and w > .8 * z * k:                  # una mota; lo que entra cortado por la izquierda es otra cosa
                continue
            w_, h_ = w / k / z, h / k / z
            d, g = (Y0 + ce[q][1]) / k - y, (x1 - (X0 + x + w) / k) / z
            si = .15 < w_ < .68 and .15 < h_ < .68 and .66 < w_ / h_ < 1.5 and s > (.8 if letra_ else .5) * w * h and abs(d) < .34 * z and g > .16
            v.append((si, s, x, w, max(w_, h_), s / (w * h), g))
        buenas = [a for a in v if a[0]]
        if len(buenas) != 1 or any(a[1] > .3 * buenas[0][1] and .22 < a[6] < 2.5 + buenas[0][6] for a in v if not a[0]):
            continue
        _, s, x, w, tam, lleno, _ = buenas[0]
        cand.append((i, (X0 + x) / k, (X0 + x + w) / k, mala, tam, lleno, z, x1))
    out = {}
    for c in cand:
        i, x0, x1, mala, tam, lleno, z, tx = c
        par = [q for q in cand if q is not c and abs(q[1] - x0) < .7 * z and .68 < q[4] / tam < 1.47]
        sigue = [r for j, r in enumerate(rs) if j != i and r['l'] and 0 < r['y0'] - rs[i]['y0'] < 2.4 * z and abs(r['x0'] - tx) < .5 * z]
        if len(par) > 1 or par and lleno > .58 or sigue and lleno > .68 and tam > .24:
            out[i] = (x0, x1, mala, tx)
    return out


def inicial_perdida(rs, g, k, altura):
    """La letra enorme con que empieza un capítulo, si la red no la vio («abitualmente la interconsulta…»): está a la izquierda de los primeros
    renglones, que le dejan el lugar. Se recorta, se achica al tamaño de una letra común y se lee sola. Cambia el renglón y devuelve la letra."""
    import cv2

    from . import base_md, red
    if len(rs) < 4 or not red.hay():
        return None
    zs = [max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]
    z = float(np.median(np.repeat(zs, [len(r['t']) for r in rs])))
    y = [altura(r['eje'], r['x0']) for r in rs]
    hechas = None
    for i, r in enumerate(rs):
        if not r['l'] or not re.match(r'^[A-ZÁÉÍÓÚÑa-záéíóúñ]', r['t']) or len(r['t']) < 18:
            continue
        abajo = sorted((j for j in range(len(rs)) if j != i and 0 < y[j] - y[i] < 7 * 1.7 * z and min(rs[j]['x1'], r['x1']) - max(rs[j]['x0'], r['x0']) > .5 * (r['x1'] - r['x0'])), key=lambda j: y[j])
        n, xl, ult = 1, None, i
        for j in abajo:
            if abs(rs[j]['x0'] - r['x0']) < .7 * z:
                n, ult = n + 1, j
            elif rs[j]['x0'] < r['x0'] - 1.1 * z:
                xl = rs[j]['x0']
                break
            else:
                break
        if xl is None or n > 6 or y[ult] - y[i] < .6 * z or not 1.1 * z < r['x0'] - xl < 7.5 * z:
            continue
        if any(s is not r and s['x1'] > xl - z and s['x0'] < r['x0'] - .5 * z and y[i] - z < altura(s['eje'], s['x0']) < y[ult] + .5 * z for s in rs):
            continue                                             # ahí ya se leyó algo
        if any(0 < y[i] - y[j] < 1.6 * z and abs(rs[j]['x0'] - r['x0']) < .7 * z for j in range(len(rs)) if j != i):
            continue                                             # no es el primero de los que dejan lugar
        X0, X1, Y0, Y1 = int((xl - .7 * z) * k), int((r['x0'] + .15 * z) * k), int((y[i] - 1.5 * z) * k), int((y[ult] + .95 * z) * k)
        X0, Y0 = max(0, X0), max(0, Y0)
        v = g[Y0:Y1, X0:X1]
        if v.size < 100:
            continue
        um, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = (v < min(um, 170)).astype(np.uint8)
        t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        m, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
        if m < 2:
            continue
        o = 1 + int(np.argmax([s[4] for s in st[1:]]))
        x0, y0, w, h, s = (int(a) for a in st[o])
        if h < 1.45 * z * k or w < .25 * z * k or w > 1.7 * h or x0 + w >= v.shape[1] or s < .6 * t.sum():
            continue
        alto = red.ALTO / (red.SUBE + red.BAJA)
        q = np.where(lab == o, v, int(np.percentile(v, 95)))[y0:y0 + h, x0:x0 + w].astype(np.uint8)
        q = cv2.resize(q, (max(3, round(w * alto / h)), round(alto)), interpolation=cv2.INTER_AREA)
        hueco, tira = int(.9 * alto), np.full((red.ALTO, 4 * int(.9 * alto) + 3 * q.shape[1]), int(np.percentile(v, 95)), np.uint8)
        yb = int(round(red.SUBE * alto)) - q.shape[0] + 1
        for c_ in range(3):
            x = hueco * (c_ + 1) + q.shape[1] * c_
            tira[max(0, yb):max(0, yb) + q.shape[0], x:x + q.shape[1]] = q
        leido = ''.join(ch for w_ in red.modelo().leer(tira) for ch in w_[0] if ch.isalpha())
        letra_ = next((ch for ch in leido.upper() if leido.upper().count(ch) >= 2), None)
        if not letra_ or not re.match(r'[A-ZÁÉÍÓÚÑÀÈÉÇ]', letra_):
            continue
        a = r['l'][0]
        pal = re.match(r'^[^\W\d_]*', a[2]).group()
        conoce = base_md.palabras().conocida
        sola = letra_ in 'AOYEÀÉ' and len(pal) > 1 and conoce(pal.lower()) and not conoce((letra_ + pal).lower())      # «A partir de…»
        if sola:
            r['l'].insert(0, (x0 / k + X0 / k, a[0], letra_, *a[3:]))
        else:
            r['l'][0] = (a[0], a[1], letra_ + a[2], *a[3:])
        r['t'] = letra_ + (' ' if sola else '') + r['t']
        for s in rs:                                             # los renglones que la rodean empiezan en el margen, como los demás
            if abs(s['x0'] - r['x0']) < .7 * z and y[i] - .5 * z < altura(s['eje'], s['x0']) < y[ult] + .5 * z and s is not r:
                s['x0'] = xl
        r['x0'] = xl
        hechas = letra_
    return hechas


def capitular(rs, altura):
    """La primera letra de un capítulo, muy grande y leída aparte: «P» «ara situarnos…». Vuelve a su palabra."""
    zs = [max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]
    if len(rs) < 4:
        return
    z0 = float(np.median(np.repeat(zs, [len(r['t']) for r in rs])))
    for a, z in list(zip(rs, zs)):
        if z < 1.7 * z0 or not re.fullmatch(r'[¿¡«“"]?[A-ZÁÉÍÓÚÑ]', a['t']):
            continue
        medio = altura(a['eje'], a['x1'])
        al_lado = [r for r in rs if r is not a and r['l'] and -.4 * z0 < r['x0'] - a['x1'] < 2 * z0 and abs(altura(r['eje'], r['x0']) - medio) < .75 * z + .5 * z0]
        al_lado.sort(key=lambda r: altura(r['eje'], r['x0']))
        if len(al_lado) < 2 or not re.match(r'^[a-záéíóúüñA-ZÁÉÍÓÚÑ]', al_lado[0]['t']):
            continue
        r = al_lado[0]
        q = r['l'][0]
        r['l'][0] = (q[0], q[1], a['t'] + q[2], *q[3:])
        r['t'] = a['t'] + r['t']
        for s in al_lado:                                        # los renglones que la rodean empiezan en el margen, como los demás
            s['x0'] = min(s['x0'], a['x0'])
        rs[:] = [s for s in rs if s is not a]
        return


def en_hoja(rs, hoja, altura):
    """Anota en los renglones de una hoja escaneada lo que se ve en la imagen: negritas (4) y subrayados (2) por palabra, las viñetas y el
    alto de la letra."""
    if not hoja or not rs:
        return
    g, k = hoja
    b = tinta(g)
    z = float(np.median([max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]))
    limpia = sin_rayas(b, k, z)
    hs = [letra(limpia, r, k, altura) for r in rs]
    import cv2
    lisa = np.clip((cv2.GaussianBlur(limpia, (0, 0), .03 * z * k) - .1) / .9, 0, 1)       # un escaneo en blanco y negro con motitas: el trazo queda picado y parece fino
    G = [trazos(rs, limpia, k, altura), trazos(rs, lisa, k, altura)]
    N = negritas(rs, G[0], altura, hs) | negritas(rs, G[1], altura, hs)
    for r, a, c in zip(rs, *G):                                  # las medidas quedan guardadas, por si hay que decidir de nuevo
        r['mg'] = [[None if x is None else round(100 * x) for x in v] for v in (a, c)]
    S = subrayadas(rs, b, k, altura)
    V = vinetas(rs, b, k, altura)
    zs = [max(3.0, r.get('tam') or (r['y1'] - r['y0'])) for r in rs]
    w = [len(r['t']) for r in rs]
    con = [i for i, h in enumerate(hs) if h]
    h0 = float(np.median(np.repeat([hs[i] for i in con], [w[i] for i in con]))) if con else 0
    z0 = float(np.median(np.repeat(zs, w))) if sum(w) else 1
    for i, r in enumerate(rs):
        for j, q in enumerate(r['l']):
            bits = (int(q[4]) if len(q) > 4 else 0) & 1 | 2 * ((i, j) in S) | 4 * ((i, j) in N)
            r['l'][j] = (q[0], q[1], q[2], q[3] if len(q) > 3 else False, bits, *q[5:])
        con = [int(q[4]) for q in r['l'] if cursiva.nuc(q[2])]
        if con:
            r['n'] = all(c & 4 for c in con)
            m = sum(1 for c in con if c & 2)
            r['su'] = 0 if not m else 2 if m >= len(con) - (len(con) > 6) else 1
        # el alto de la letra: se confía en la medida si el tamaño que vio la red va para el mismo lado
        if h0 and hs[i] and abs(np.log(hs[i] / h0) - np.log(zs[i] / z0)) < .36:
            r['h'] = hs[i]
        if i in V:
            x0, x1, mala, tx = V[i]
            r['l'] = [(x0, x1, '•', False, 0)] + r['l'][1 if mala else 0:]
            r['t'] = '• ' + (r['t'].split(' ', 1)[1] if mala and ' ' in r['t'] else r['t'])
            r['x0'], r['tx'] = min(r['x0'], x0), tx
