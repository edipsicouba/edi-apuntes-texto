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


def negritas(rs, b, k, altura, hs=None):
    """{(renglón, palabra)} en negrita: el trazo de cada palabra contra el de las palabras de alrededor que son de su tamaño. «hs»: el alto
    de la letra de cada renglón (ver «letra»)."""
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
        for j, q in enumerate(r['l']):
            n = len(cursiva.nuc(q[2]))
            y = altura(r['eje'], (q[0] + q[1]) / 2)
            c = b[max(0, int((y - .75 * z) * k)):int((y + .62 * z) * k) + 1, max(0, int(q[0] * k)):int(q[1] * k) + 1]
            if c.size and c.mean() > .5:                         # letra blanca sobre una franja oscura
                c = 1 - c
            s = grosor(c) / k / z0 if n and c.size else 0
            if not s or c.mean() > .5:
                med.append((0.0, 0.0))
            else:
                v = [ch for ch in unicodedata.normalize('NFD', q[2]) if ch.isalnum()]
                med.append((float(np.log(s)) - sum(LETRA.get(ch, 0) for ch in v) / max(1, len(v)), min(2.6, .55 * n ** .7 + .25)))
            lug.append((i, j))
            ren.append(g0)
            zs.append(z)
            xy.append(((q[0] + q[1]) / 2, y))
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

    def comun(c):
        a, f = centro(m[c], p[c], .5), centro(m[c], p[c], .2)
        return f if a - f > .2 else a                            # más de la mitad en negrita: lo común es lo más fino
    texto = comun(cuerpo)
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
        rel[a] = m[a] - corr - (min(base + .1, max(base - .25, centro(m[c], p[c], .42))) if len(c) > 7 else base)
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
    return h / 1.42 if altas > .6 else h if altas < .34 else 0.0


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
    N = negritas(rs, limpia, k, altura, hs) | negritas(rs, lisa, k, altura, hs)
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
