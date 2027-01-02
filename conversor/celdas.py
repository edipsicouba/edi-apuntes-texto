"""Las celdas de un cuadro dibujado que ninguna lectura leyó («III», «H», «FAM 1», «/»): en una hoja entera, tan poca letra suelta entre rayas se toma por
ruido o por otra raya. Acá cada una se recorta sin las rayas, se pega tres veces seguidas en una tira (así hay de qué agarrarse) y se lee aparte."""
import collections
import os
import re

import numpy as np

from . import consenso, rasgos, red, tablas

MAX_CELDAS = 150
PALITOS = re.compile(r'^[Il1|!iíÍ]{1,3}$')


def _unir(v, z, hueco):
    """Las rayas cortadas por la fotocopia: [(medio, desde, hasta)]."""
    out = []
    for m, d, h in sorted(v, key=lambda t: (round(t[0] / 3), t[1])):
        o = next((o for o in out[-12:] if abs(o[0] - m) < .32 * z and d - o[2] < hueco and h > o[1] - 2), None)
        if o:
            o[1], o[2] = min(o[1], d), max(o[2], h)
        else:
            out.append([m, d, h])
    return out


def grillas(rs, rayas, z, ancho, alto):
    """(los cuadros dibujados, con la hoja enderezada; cómo ir de la hoja a la grilla; y cómo volver)."""
    alt = consenso._altura
    pend = sorted((alt(r['eje'], r['x1']) - alt(r['eje'], r['x0'])) / (r['x1'] - r['x0']) for r in rs if r.get('eje') and r['x1'] - r['x0'] > 12 * z)
    a = pend[len(pend) // 2] if len(pend) >= 3 else 0.0
    cx, cy = ancho / 2, alto / 2
    ida = lambda x, y: (x + a * (y - cy), y - a * (x - cx))
    vuelta = lambda x, y: (x - a * (y - cy), y + a * (x - cx))
    H = _unir([((ida(x0, ya)[1] + ida(x1, yb)[1]) / 2, ida(x0, ya)[0], ida(x1, yb)[0]) for x0, x1, ya, yb, g in rayas['h'] if g < .8 * z], z, 1.6 * z)
    V = _unir([((ida(xa, y0)[0] + ida(xb, y1)[0]) / 2, ida(xa, y0)[1], ida(xb, y1)[1]) for xa, xb, y0, y1, g in rayas['v'] if g < .8 * z], z, 1.2 * z)
    return tablas.con_lineas([(d - .25 * z, h + .25 * z, m, 1) for m, d, h in H], [(m, d - .25 * z, h + .25 * z) for m, d, h in V]), ida, vuelta


def _letras(t, zp):
    """Lo que hay adentro del recorte de una celda, sin los restos de las rayas: (máscara de las letras, caja, ¿es un guion?) o None. zp: la letra, en píxeles."""
    import cv2
    alto, ancho = t.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    grandes, chicas = [], []
    for i in range(1, n):
        x, y, w, h, s = (int(v) for v in st[i])
        borde = x <= 1 or y <= 1 or x + w >= ancho - 1 or y + h >= alto - 1
        if borde and (h > .8 * alto and w < .35 * zp or w > .5 * ancho and h < .35 * zp or h > 1.5 * zp and w < .3 * zp):
            continue                                             # lo que quedó de una raya
        if .36 * zp <= h <= 1.5 * zp and w <= 8 * zp and s > .012 * zp * zp:
            grandes.append((x, y, w, h, i))
        elif w < 1.9 * zp and h < .5 * zp and s > .004 * zp * zp:
            chicas.append((x, y, w, h, i))
    if not grandes:
        g = [c for c in chicas if c[2] > .2 * zp and c[2] > 2 * c[3] and c[3] < .24 * zp]
        if len(g) == 1 and len(chicas) == 1 and .15 * alto < g[0][1] < .85 * alto:
            x, y, w, h, i = g[0]
            return None, (x, y, x + w, y + h), '—' if w > .75 * zp else '-', []
        return None
    cerca = [c for c in chicas if any(c[0] < q[0] + q[2] + .6 * zp and c[0] + c[2] > q[0] - .6 * zp and c[1] < q[1] + q[3] + .5 * zp and c[1] + c[3] > q[1] - .5 * zp for q in grandes)]
    todas = grandes + cerca
    m = np.isin(lab, [c[4] for c in todas])
    return m, (min(c[0] for c in todas), min(c[1] for c in todas), max(c[0] + c[2] for c in todas), max(c[1] + c[3] for c in todas)), None, sorted((c[0], c[0] + c[2]) for c in grandes)


def sin_leer(rs, g, k, rayas, tmp, idioma='spa'):
    """Agrega a «rs» un renglón por cada línea de las celdas que tienen letra y nadie leyó. Devuelve cuántas celdas completó."""
    import cv2
    if not rayas or len(rayas.get('h') or ()) < 2 or len(rayas.get('v') or ()) < 2 or not rs:
        return 0
    z = float(np.median([max(3.0, r.get('tam') or r['c']) for r in rs]))
    zp, (alto, ancho) = z * k, (v / k for v in g.shape[:2])
    cus, ida, vuelta = grillas(rs, rayas, z, ancho, alto)
    cus = [c for c in cus if 4 <= c.cuantas <= 900]
    if not cus:
        return 0
    alt = consenso._altura
    centros = [ida((q[0] + q[1]) / 2, alt(r['eje'], (q[0] + q[1]) / 2)) for r in rs for q in r['l']]
    t = (rasgos.tinta(g) > .42).astype(np.uint8)
    faltan, vistas = [], []
    for cu in cus:
        lugar = collections.defaultdict(list)
        for n, r in enumerate(cu.de):
            lugar[r].append((n // cu.nx, n % cu.nx))
        adentro = [c for c in centros if cu.caja[0] < c[0] < cu.caja[2] and cu.caja[1] < c[1] < cu.caja[3]]
        con = {cu.celda(*c) for c in adentro}
        if len(con) < 2 or len(con) < .15 * cu.cuantas:          # un dibujo, no un cuadro con texto
            continue
        for r, cs in lugar.items():
            i0, i1, j0, j1 = min(i for i, _ in cs), max(i for i, _ in cs), min(j for _, j in cs), max(j for _, j in cs)
            x0, y0, x1, y1 = cu.xs[j0], cu.ys[i0], cu.xs[j1 + 1], cu.ys[i1 + 1]
            if cu.lugar[r] in con or x1 - x0 < .7 * z or y1 - y0 < .8 * z or (x1 - x0) * (y1 - y0) > .2 * ancho * alto or any(abs(x0 - u[0]) < z and abs(y0 - u[1]) < z and abs(x1 - u[2]) < z for u in vistas):
                continue
            vistas.append((x0, y0, x1, y1))
            a, b = vuelta(x0, (y0 + y1) / 2)[0], vuelta(x1, (y0 + y1) / 2)[0]
            c, d = vuelta((x0 + x1) / 2, y0)[1], vuelta((x0 + x1) / 2, y1)[1]
            m = .16 * z
            X0, X1, Y0, Y1 = (int(round(v * k)) for v in (a + m, b - m, c + m, d - m))
            X0, Y0 = max(0, X0), max(0, Y0)
            if X1 - X0 < .5 * zp or Y1 - Y0 < .5 * zp:
                continue
            q = _letras(t[Y0:Y1, X0:X1], zp)
            if q:
                faltan.append((X0, Y0, X1, Y1) + q)
    if not faltan or len(faltan) > MAX_CELDAS:
        return 0
    guiones = [f for f in faltan if f[6]]
    letras = [f for f in faltan if not f[6]]
    nuevos = [(f[0] + f[5][0], f[1] + f[5][1], f[0] + f[5][2], f[1] + f[5][3], [(f[0] + f[5][0], f[0] + f[5][2], f[6])], False) for f in guiones if len(guiones) < .6 * sum(c.cuantas for c in cus)]
    if letras:                                                   # la tira: cada celda, tres veces
        filas, y = [], int(1.2 * zp)
        margen, sep = int(1.5 * zp), int(1.1 * zp)
        for f in letras:
            w, h = f[5][2] - f[5][0], f[5][3] - f[5][1]
            veces = 3 if w < 9 * zp and h < 1.7 * zp else 1
            filas.append((y, h, w, veces))
            y += h + int(1.3 * zp)
        M = np.full((y + int(zp), margen * 2 + max(v * (w + sep) for _, _, w, v in filas)), 255, np.uint8)
        for f, (y, h, w, veces) in zip(letras, filas):
            x0, y0, x1, y1 = f[5]
            im = g[f[1] + y0:f[1] + y1, f[0] + x0:f[0] + x1].copy()
            masc = cv2.dilate(f[4][y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8))
            im[masc == 0] = 255
            for n in range(veces):
                x = margen + n * (w + sep)
                M[y:y + h, x:x + w] = im
        ruta = os.path.join(tmp, f'celdas{os.getpid()}.pgm')
        lecturas = []
        try:
            for modelo, esc in (('fino', 1.0), ('rapido', 1.0), ('fino', .75)):
                N = M if esc == 1 else cv2.resize(M, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
                cv2.imwrite(ruta, N)
                lecturas.append([[v * 300 / 72 / esc for v in w[:4]] + [w[4]] for w in consenso.leer(ruta, modelo, 300, [], idioma, '6')])
            if red.hay():
                lecturas.append([[v * k for v in w[:4]] + [w[4]] for w in red.leer(M.copy(), k)])
        finally:
            if os.path.exists(ruta):
                os.remove(ruta)
        for f, (y, h, w, veces) in zip(letras, filas):
            votos = collections.Counter()
            como = {}
            for l in lecturas:
                mias = [q for q in l if y - .5 * zp < (q[1] + q[3]) / 2 < y + h + .5 * zp]
                for n in range(veces):
                    a = margen + n * (w + sep)
                    u = sorted((q for q in mias if a - .5 * sep < (q[0] + q[2]) / 2 < a + w + .5 * sep), key=lambda q: (round((q[1] + q[3]) / 2 / zp) if h > 1.7 * zp else 0, q[0]))
                    s = ' '.join(q[4] for q in u).strip()
                    s = re.sub(r'^[_.,·~\'"‘’“”]+\s*(?=\w)|(?<=\w)\s*[_·~\'"‘’“”]+$', '', s)
                    if s:
                        votos[s] += 1
                        como.setdefault(s, [(f[0] + f[5][0] + q[0] - a, f[0] + f[5][0] + q[2] - a, q[4], (q[1] + q[3]) / 2 - y) for q in u])
            if not votos:
                continue
            pal = collections.Counter()
            for s, n in votos.items():                           # «III», «Ill», «lll», «111»: los palitos del número romano
                if PALITOS.match(s):
                    pal[len(s)] += n
            s, n = votos.most_common(1)[0]
            total = sum(votos.values())
            if pal and sum(pal.values()) >= .5 * total:
                largo, n = pal.most_common(1)[0]
                unos = sum(c for x, c in votos.items() if PALITOS.match(x) and len(x) == largo and '1' in x and not re.search('[Il|]', x))
                s = ('1' if unos > .5 * n else 'I') * largo
                como[s] = [(f[0] + f[5][0], f[0] + f[5][2], s, h / 2)]
            if not re.search(r'[\w/+*✓✗×=%-]', s):
                continue
            if ' ' not in s and len(s) > 2 and len(f[7]) == len(s):      # «FAM1»: el blanco, que a la lectura se le pasó
                h_ = [b[0] - a[1] for a, b in zip(f[7], f[7][1:])]
                med = sorted(h_)[len(h_) // 2]
                cortes = [i + 1 for i, x in enumerate(h_) if x > max(.24 * zp, 2.2 * max(1, med))]
                if len(cortes) == 1 and (s in como and len(como[s]) == 1):
                    i, (a, b, _, yy) = cortes[0], como[s][0]
                    como[s] = [(a, f[0] + f[7][i - 1][1], s[:i], yy), (f[0] + f[7][i][0], b, s[i:], yy)]
            ws = como[s] if s in como else [(f[0] + f[5][0], f[0] + f[5][2], s, h / 2)]
            lineas = collections.OrderedDict()
            for a, b, x, yy in ws:
                lineas.setdefault(round(yy / zp) if h > 1.7 * zp else 0, []).append((a, b, x))
            paso = h / max(1, len(lineas))
            for j, v in enumerate(lineas.values()):
                nuevos.append((min(a for a, _, _ in v), f[1] + f[5][1] + j * paso, max(b for _, b, _ in v), f[1] + f[5][1] + (j + 1) * paso, v, n < .5 * total or total < 3))
    base = max(rs, key=lambda r: len(r['l']))
    for j, (x0, y0, x1, y1, ws, duda) in enumerate(nuevos):
        x0, y0, x1, y1 = x0 / k, y0 / k, x1 / k, y1 / k
        yc = (y0 + y1) / 2
        rs.append(dict({c: v for c, v in base.items() if c in ('c', 'd', 'n', 'tam', 'b')}, x0=x0, y0=yc - .6 * z, x1=x1, y1=yc + .6 * z, t=' '.join(q[2] for q in ws), id=(9998, 0, j), b=(9998, j), c=z, tam=z,
                       l=[(a / k, b / k, x, duda) for a, b, x in ws], eje=[(x0, yc), (x1, yc)]))
    return len(nuevos)
