"""Cuadros y columnas (1/1/2027). Lo que en la hoja está en filas y columnas queda como tabla en el .md.

Tres casos: los cuadros con líneas (con_lineas), las columnas sin líneas (renglones seguidos cuyos pedazos caen en los mismos lugares) y un
renglón con una parte a cada lado de la hoja (sin_lineas). Mientras se trabaja el texto, cada tabla es un solo carácter de uso privado, en
el lugar donde va; sus celdas se arman aparte, con las mismas reglas que el resto de la página.

Lo que más cuidado lleva es no tomar por tabla una hoja escrita a dos columnas: ahí el texto sigue de un renglón al otro en cada columna."""
import bisect
import collections
import re

import numpy as np

from . import notas

CERO = 0x100400
CARACTER = re.compile('[\U00100400-\U001007ff]')
MAX_CELDA = 1400                                         # una celda más larga que esto es una página armada en columnas, no un cuadro
FIN = re.compile(r'[.:;!?…»”")\]]$')
CUELGA = re.compile(r'(?:^|\s)(?:de|del|la|el|los|las|lo|y|e|o|u|en|al|a|por|con|para|que|se|un|una|su|sus|sobre|entre|como|sin|desde|hasta|según|no|es|son|the|of|and|to|in|for|with|or)$|[,-]$', re.I)
MARCA = re.compile(r'^(?:\(?\w{1,5}[.)\]:]-?|[A-ZÁÉÍÓÚÑ][\w.º°ª]{0,11}\s?\d{0,3}[.:)-]+|[•▪■●○►✓➢➔❖◆□*–—-]+)$')
RELLENO = re.compile(r'[.…_·\-–—\s]{4,}|[^\w]{1,3}')
NUMERO_EC = re.compile(r'\(\d{1,3}(?:[.-]\d+)*[a-z]?\)')  # el número de una ecuación


# ---------------------------------------------------------------- cuadros con líneas
def _racimos(v, tol=4.0):
    out = []
    for x in sorted(v):
        if out and x - out[-1][-1] <= tol:
            out[-1].append(x)
        else:
            out.append([x])
    return [sum(g) / len(g) for g in out]


def _tapa(tramos, a, b):
    """Qué parte de [a, b] cubren los tramos."""
    n, x = 0.0, a
    for c, d in sorted(tramos):
        c, d = max(c, x), min(d, b)
        if d > c:
            n += d - c
            x = d
    return n / max(1e-6, b - a)


class Cuadro:
    """Una grilla dibujada: las celdas son los huecos que dejan las rayas (una celda combinada es un hueco más grande)."""

    def __init__(self, hs, vs):
        self.xs = xs = _racimos([v[0] for v in vs] + [min(h[0] for h in hs), max(h[1] for h in hs)])
        self.ys = ys = _racimos([h[2] for h in hs] + [min(v[1] for v in vs), max(v[2] for v in vs)])
        self.caja = (xs[0], ys[0], xs[-1], ys[-1])
        nx, ny = len(xs) - 1, len(ys) - 1
        self.nx, self.ny = nx, ny
        if nx < 1 or ny < 1 or nx * ny > 2500:
            self.nx = self.ny = 0
            return
        quien = list(range(nx * ny))

        def raiz(i):
            while quien[i] != i:
                quien[i] = quien[quien[i]]
                i = quien[i]
            return i

        def unir(a, b):
            a, b = raiz(a), raiz(b)
            if a != b:
                quien[max(a, b)] = min(a, b)
        for j in range(1, nx):
            tr = [(v[1], v[2]) for v in vs if abs(v[0] - xs[j]) <= 4.2]
            for i in range(ny):
                if _tapa(tr, ys[i], ys[i + 1]) < .6:
                    unir(i * nx + j - 1, i * nx + j)
        for i in range(1, ny):
            tr = [(h[0], h[1]) for h in hs if abs(h[2] - ys[i]) <= 4.2]
            for j in range(nx):
                if _tapa(tr, xs[j], xs[j + 1]) < .6:
                    unir((i - 1) * nx + j, i * nx + j)
        self.de = [raiz(i) for i in range(nx * ny)]
        filas, cols = {}, {}
        for i, r in enumerate(self.de):
            filas[r] = min(filas.get(r, ny), i // nx)
            cols[r] = min(cols.get(r, nx), i % nx)
        self.lugar = {r: (filas[r], cols[r]) for r in filas}
        self.cuantas = len(self.lugar)

    def columnas(self, lugar):
        """Las columnas que ocupa la celda que empieza en ese lugar."""
        r = self.de[lugar[0] * self.nx + lugar[1]]
        return sorted({i % self.nx for i, q in enumerate(self.de) if q == r})

    def filas(self, lugar):
        """Las filas que ocupa la celda que empieza en ese lugar."""
        r = self.de[lugar[0] * self.nx + lugar[1]]
        return sorted({i // self.nx for i, q in enumerate(self.de) if q == r})

    def celda(self, x, y):
        """(fila, columna) de la celda que tiene ese punto, o None."""
        if not (self.caja[0] - 2 <= x <= self.caja[2] + 2 and self.caja[1] - 2 <= y <= self.caja[3] + 2):
            return None
        j = min(self.nx - 1, max(0, bisect.bisect_right(self.xs, x) - 1))
        i = min(self.ny - 1, max(0, bisect.bisect_right(self.ys, y) - 1))
        return self.lugar[self.de[i * self.nx + j]]


def recuadros(hor, ver):
    """Los rectángulos dibujados con rayas que no tienen divisiones adentro: [(x0, y0, x1, y1)]."""
    out = []
    v = _enteras(ver)
    for x, y0, y1 in v:
        if y1 - y0 < 10:
            continue
        for w, a, b in v:
            if w - x > 30 and abs(a - y0) < 4 and abs(b - y1) < 4 and sum(any(abs(h[2] - y) < 4 and h[0] < x + 4 and h[1] > w - 4 for h in hor) for y in (y0, y1)) == 2:
                out.append((x, y0, w, y1))
    return out[:60]


def _enteras(ver):
    """Las rayas verticales que el PDF dibuja de a tramos, uno por fila: las que siguen una de otra son una sola."""
    out = []
    for x, a, b in sorted(ver, key=lambda v: (round(v[0]), v[1])):
        o = next((o for o in out[-6:] if abs(o[0] - x) < 1.3 and a - o[2] < 3 and b > o[1]), None)
        if o:
            o[2] = max(o[2], b)
        else:
            out.append([x, a, b])
    return [tuple(o) for o in out]


def con_lineas(hor, ver, usadas=()):
    """Los cuadros dibujados de la página, del más chico al más grande. hor: [(x0, x1, y, grosor)]; ver: [(x, y0, y1)]; usadas: las que subrayan."""
    h = [x for x in hor if x[1] - x[0] > 12 and not any(abs(x[2] - u[2]) < .8 and abs(x[0] - u[0]) < 1.5 for u in usadas)]
    v = [x for x in _enteras(ver) if x[2] - x[1] > 6]
    if len(h) < 2 or not v or len(h) > 2500 or len(v) > 2500:
        return []
    H, V = np.array([x[:3] for x in h], float), np.array(v, float)
    T = (V[:, None, 0] >= H[None, :, 0] - 3) & (V[:, None, 0] <= H[None, :, 1] + 3) & (H[None, :, 2] >= V[:, None, 1] - 3) & (H[None, :, 2] <= V[:, None, 2] + 3)
    hv, vv, out = [False] * len(h), [False] * len(v), []
    for n in range(len(h)):
        if hv[n]:
            continue
        hv[n] = True
        gh, gv, pila = [n], [], [(0, n)]
        while pila:
            que, k = pila.pop()
            if que == 0:
                for m in np.flatnonzero(T[:, k]):
                    if not vv[m]:
                        vv[m] = True
                        gv.append(m)
                        pila.append((1, m))
            else:
                for m in np.flatnonzero(T[k]):
                    if not hv[m]:
                        hv[m] = True
                        gh.append(m)
                        pila.append((0, m))
        if len(gh) < 2 or not gv:
            continue
        c = Cuadro([h[i] for i in gh], [v[i] for i in gv])
        if c.nx and c.cuantas > 1:
            out.append(c)
    out.sort(key=lambda c: (c.caja[2] - c.caja[0]) * (c.caja[3] - c.caja[1]))
    return out


def repartir(bs, cuadro):
    """Los renglones de la página que caen adentro del cuadro, celda por celda: {(fila, columna): [(renglón, lo que va en esa celda), …]}.
    Un renglón que cruza de una celda a otra se parte por sus tramos."""
    dentro = collections.defaultdict(list)
    caja = cuadro.caja
    for b in bs:
        for l in b['lines']:
            q = l['bbox']
            if l['dir'][0] < .9 or not (caja[0] - 2 < (q[0] + q[2]) / 2 < caja[2] + 2 and caja[1] - 2 < (q[1] + q[3]) / 2 < caja[3] + 2):
                continue
            tr = collections.OrderedDict()
            for s in l['spans']:
                k = s['bbox']
                if s['text'].strip():
                    c = cuadro.celda((k[0] + k[2]) / 2, (k[1] + k[3]) / 2)
                else:
                    c = next(reversed(tr), None) if tr else None
                tr.setdefault(c, []).append(s)
            for c, sp in tr.items():
                v = [s['bbox'] for s in sp if s['text'].strip()]
                if v:
                    dentro[c].append((l, dict(l, spans=sp, bbox=(min(k[0] for k in v), min(k[1] for k in v), max(k[2] for k in v), max(k[3] for k in v)))))
    for c in [c for c in dentro if c is not None]:               # una celda que ocupa varias columnas: ¿las separa un blanco, sin raya?
        js = cuadro.columnas(c)
        if len(js) < 2 or len(dentro[c]) < 2:
            continue
        cortes = [cuadro.xs[j] for j in js[1:] if all(q['bbox'][2] < cuadro.xs[j] + 2.5 or q['bbox'][0] > cuadro.xs[j] - 2.5 for _, q in dentro[c])]
        v = collections.defaultdict(list)
        for l, q in dentro[c]:
            x = (q['bbox'][0] + q['bbox'][2]) / 2
            v[max([js[0]] + [j for j in js[1:] if cuadro.xs[j] in cortes and cuadro.xs[j] < x])].append((l, q))
        if len(v) > 1:
            del dentro[c]
            for j, k in v.items():
                dentro[c[0], j] += k
    return dentro


def _punta(l):
    """Dónde termina el renglón de verdad, sin los espacios del final."""
    x = l['bbox'][2]
    for s in reversed(l['spans']):
        if s['text'].strip():
            return min(x, s['bbox'][2]) - .25 * s['size'] * (len(s['text']) - len(s['text'].rstrip()))
    return x


def por_blancos(filas):
    """Un cuadro que solo tiene las rayas horizontales: las columnas son los blancos que bajan por todas las filas.
    filas: [[renglón, …] de cada fila] → las x donde se corta, o []."""
    iv = sorted((l['bbox'][0], _punta(l)) for f in filas for l in f)
    if len(filas) < 2 or len(iv) < 4:
        return []
    z = sorted(l['bbox'][3] - l['bbox'][1] for f in filas for l in f)[len(iv) // 2]
    cortes, fin = [], iv[0][1]
    for a, b in iv[1:]:
        if a - fin > .3 * z:
            x = (a + fin) / 2
            dos = sum(any(l['bbox'][2] < x + 2 or _punta(l) < x for l in f) and any(l['bbox'][0] > x for l in f) for f in filas)
            if dos >= max(2, (.5 if a - fin > .55 * z else .8) * len(filas)):
                cortes.append(x)
        fin = max(fin, b)
    return cortes


def compactar(filas):
    """filas: [[texto de cada celda]] → qué columnas del cuadro quedan: [[columnas que se juntan en una], …]. Las que nunca tienen texto en la
    misma fila que su vecina son una sola, partida por otra fila."""
    n = max(len(f) for f in filas)
    llena = [[bool(f[j].strip()) if j < len(f) else False for f in filas] for j in range(n)]
    grupos = []
    for j in range(n):
        if grupos and (not any(llena[j]) or not any(a and any(llena[k][i] for k in grupos[-1]) for i, a in enumerate(llena[j]))):
            grupos[-1].append(j)
        else:
            grupos.append([j])
    return [g for g in grupos if any(any(llena[j]) for j in g)] or [[0]]


# ---------------------------------------------------------------- cuadros de tres rayas
ROTULO = re.compile(r'^\W{0,3}(?:cuadro|tabla|figura|gráfico|grafico|esquema|table|figure|tableau|tabela|quadro)\s{0,2}(?:n[.°ºo]{0,2}\s?)?[\dIVXLl][\dIVXLl.\-–]{0,6}\b', re.I)


def de_reglas(hor, usadas, bs, cajas=(), tol=0):
    """Los cuadros de las revistas: una raya arriba, otra debajo del encabezado y otra al final, sin rayas verticales. Las columnas son los
    blancos que bajan de punta a punta. bs: los bloques de la página → [dict(caja, filas=[[[renglón, …] por columna], …], fuera={id}, titulo)]."""
    h = [x for x in hor if x[1] - x[0] > 90 and not any(abs(x[2] - u[2]) < .8 and abs(x[0] - u[0]) < 1.5 for u in usadas)]
    if len(h) < 2 or len(h) > 400:
        return []
    libre = lambda y0, y1, x0, x1: not any(min(y1, c[3]) - max(y0, c[1]) > 2 and min(x1, c[2]) - max(x0, c[0]) > 2 for c in cajas)
    grupos = []
    for x in sorted(h, key=lambda x: x[2]):
        g = next((g for g in grupos if abs(g[0][0] - x[0]) < 3.5 and abs(g[0][1] - x[1]) < 3.5), None) or tol and next((g for g in grupos if abs(g[0][0] - x[0]) < tol and abs(g[0][1] - x[1]) < tol), None)
        if not g:
            grupos.append([x])
        elif x[2] - g[-1][2] > 3:
            g.append(x)
    ls = [o for b in bs for l in b['lines'] if l['dir'][0] > .99 and not l.get('celda') and not l.get('form') for o in [pedazo(l)] if o and not CARACTER.search(o['t'])]
    out = []
    for g in grupos:
        x0, x1, ys = g[0][0], g[0][1], [x[2] for x in g]
        bandas = []
        for a, b in zip(ys, ys[1:]):
            v = [o for o in ls if a < o['y'] - .25 * o['z'] and o['y'] < b + 1 and x0 - 4 < (o['x0'] + o['x1']) / 2 < x1 + 4] if libre(a, b, x0, x1) else []
            bandas.append(dict(y0=a, y1=b, v=v, f=renglones_de(v)))
        # una banda en columnas: en casi todos sus renglones hay dos pedazos o más, separados y cortos
        col = [bool(b['f']) and sum(len(f) > 1 for f in b['f']) >= max(1, .45 * len(b['f'])) for b in bandas]
        if not any(col):
            continue
        # «Cuadro 11.2. …», entre la raya que cierra un cuadro y la que abre el otro; la fuente, al pie; un párrafo que va de lado a lado
        def ajena(b):
            f = b['f']
            solos = [x for x in f if len(x) == 1]
            if not f or not solos:
                return False
            if any(ROTULO.match(x[0]['t']) for x in solos) and not (len(f) > 4 and ROTULO.match(f[0][0]['t']) and sum(len(x) > 1 for x in f) > .6 * len(f) and len(b['v']) > 2 * len(f) - 4):
                return True
            if tol and len(solos) == len(f) <= 3 and b is not bandas[0] and b is not bandas[-1] and f[0][0]['t'][:1].islower():      # el final del rótulo del cuadro que sigue
                return True
            if len(solos) == len(f) and re.match(r'^\W{0,3}(?:fuente|nota|notas|source|note|elaboraci[oó]n propia|tomado de|adaptado de)\b', f[0][0]['t'], re.I):
                return True
            return sum(x[0]['x1'] - x[0]['x0'] > .72 * (x1 - x0) for x in solos) >= max(3, .4 * len(f))
        rotulo = [ajena(b) for b in bandas]
        col = [c and not r for c, r in zip(col, rotulo)]
        if not any(col):
            continue
        z = sorted(o['z'] for b in bandas for o in b['v'])[sum(len(b['v']) for b in bandas) // 2]
        calles = _calles([f for b, c in zip(bandas, col) if c for f in b['f']], x0, x1, z)
        if calles:                                               # y las que respetan sus mismos blancos, aunque tengan una sola celda escrita o listas de distinto largo
            for n, b in enumerate(bandas):
                if not col[n] and not rotulo[n] and b['f'] and len(b['f']) <= 14 and sorted(len(o['t']) for o in b['v'])[len(b['v']) // 2] < 70:
                    col[n] = not any(o['x0'] < x - 1 and o['x1'] > x + 1 for o in b['v'] for x in calles)
                    if not col[n]:                               # pasa apenas del medio del blanco: ¿queda la misma cantidad de blancos con ella?
                        ya = [f for q, c in zip(bandas, col) if c for f in q['f']]
                        col[n] = len(_blancos(ya + b['f'], z)) >= len(calles) and len({sum(x < (o['x0'] + o['x1']) / 2 for x in calles) for o in b['v']}) > 1
        def otro(n):                                             # el encabezado de otro cuadro: va marcado como el primero y sus columnas son otras
            if not (1 <= len(bandas[n]['f']) <= 4 and len(bandas[n]['v']) > 1 and _marcado(bandas[n]['v']) > .8 and len(bandas[n - 1]['f']) > 2 and _marcado(bandas[n - 1]['v']) < .4 and _marcado(bandas[0]['v']) > .8):
                return False
            b = [f for q in bandas[1:n] for f in q['f']]
            return any(o['x0'] < (x + y) / 2 - 2 and o['x1'] > (x + y) / 2 + 2 for o in bandas[n]['v'] for x, y in _bordes(b, [], _blancos(b, z), z))
        if bandas and bandas[-1]['f'] and len(bandas[-1]['f']) <= 4 and len(bandas[-1]['v']) > 1 and _marcado(bandas[-1]['v']) > .8 and (len(bandas) == 1 or otro(len(bandas) - 1)):
            b = _abierta(ls, ys[-1], x0, x1, z, [x for x in h if x[2] > ys[-1] + 3 and min(x[1], x1) - max(x[0], x0) > 30])
            if b and libre(b['y0'], b['y1'], x0, x1):            # un encabezado entre dos rayas y las filas abajo, sin raya que cierre: sigue en la otra hoja
                bandas.append(b)
                col.append(True)
        i = 0
        while i < len(bandas):
            j = i
            while j < len(bandas) and col[j] and not (j > i and otro(j)):
                j += 1
            if j > i:
                t = _tres_rayas(bandas[i:j], x0, x1, [x for x in h if x[0] > x0 - 3 and x[1] < x1 + 3 and x[1] - x[0] < .92 * (x1 - x0)])
                if t:
                    out.append(t)
            i = max(j, i + 1)
    return out


def _abierta(ls, y0, x0, x1, z, rayas):
    """Los renglones que siguen abajo de la última raya y respetan sus mismas columnas."""
    tope = min((r[2] for r in rayas), default=1e9)
    v, y = [], y0
    for o in sorted((o for o in ls if o['y'] > y0 + .5 * z and o['y'] < tope and x0 - 4 < (o['x0'] + o['x1']) / 2 < x1 + 4), key=lambda o: o['y']):
        if o['y'] - y > 3.4 * z or o['x1'] - o['x0'] > .7 * (x1 - x0):
            break
        v.append(o)
        y = max(y, o['y'])
    f = renglones_de(v)
    return dict(y0=y0, y1=y + .3 * z, v=v, f=f, abierta=True) if len(f) > 2 else None


def renglones_de(v):
    """Los pedazos que están a la misma altura, de izquierda a derecha: [[pedazo, …], …]."""
    filas = []
    for o in sorted(v, key=lambda o: (o['y'], o['x0'])):
        f = next((f for f in filas[-4:] if abs(f[0]['y'] - o['y']) < .3 * max(f[0]['z'], o['z'])), None)
        if f is None:
            filas.append([o])
        else:
            f.append(o)
    return [sorted(f, key=lambda o: o['x0']) for f in filas]


def _calles(filas, x0, x1, z):
    """Los blancos que bajan por todas las filas: [x de cada corte]."""
    usa = [f for f in filas if len(f) > 1]
    n = len(usa)
    if n < 2:
        return []
    puntas = sorted({round(o['x1'], 1) for f in usa for o in f} | {round(o['x0'], 1) for f in usa for o in f})
    cortes, act = [], None
    for a, b in zip(puntas, puntas[1:]):
        m = (a + b) / 2
        cruza = sum(any(o['x0'] < m < o['x1'] for o in f) for f in usa)
        if cruza <= (.06 * n if n > 12 else 0):
            act = [act[0], b] if act and act[1] >= a - .01 else [a, b]
            if not cortes or cortes[-1] is not act:
                if cortes and cortes[-1][0] == act[0]:
                    cortes[-1] = act
                else:
                    cortes.append(act)
        else:
            act = None
    sal = []
    for a, b in cortes:
        m = (a + b) / 2
        dos = sum(any(o['x1'] <= m + .5 for o in f) and any(o['x0'] >= m - .5 for o in f) for f in usa)
        if b - a > (.45 if n >= 6 else .8) * z and dos >= .5 * n:
            sal.append(m)
    return sal


def _sigue(a, b):
    """¿El renglón «b» de una columna sigue la oración de «a»?"""
    return bool(re.search(r'[A-Za-záéíóúüñ]-$', a) or CUELGA.search(a) or re.match(r'^[a-záéíóúüñ(,;)]', b) and not re.search(r'[.:;!?]$', a))


def _blancos(filas, z):
    """Los blancos que bajan de punta a punta por todos los renglones: [(desde, hasta)]. En un escaneo se miran las palabras, no los pedazos."""
    ev = []
    for f in filas:
        r = _corridas(f, z)
        ev += [(a, 1) for a, _ in r] + [(b, -1) for _, b in r]
    tol, out, n, ini = 0 if len(filas) < 14 else int(.03 * len(filas)), [], 0, None
    for x, d in sorted(ev):
        antes, n = n, n + d
        if antes > tol >= n:
            ini = x
        elif antes <= tol < n:
            if ini is not None and x - ini > .55 * z:
                out.append((ini, x))
            ini = None
    return out


def _corridas(f, z):
    """Lo escrito en un renglón, junto lo que no deja un blanco más ancho que un espacio: [[desde, hasta]]."""
    r = []
    for a, b in sorted((s['bbox'][0], s['bbox'][2]) for o in f for s in o['l']['spans'] if s['text'].strip()):
        if r and a - r[-1][1] < .62 * z:
            r[-1][1] = max(r[-1][1], b)
        else:
            r.append([a, b])
    return r


def _bordes(fs, ca, hs, z):
    """Las columnas que empiezan parejas aunque el blanco que las separa sea angosto: los blancos de «hs» y los que faltaban."""
    cor = [_corridas(f, z) for f in fs]
    ini = sorted([(a, 1) for r in cor for a, _ in r] + [(o['x0'], 1) for o in ca])
    grupos = []
    for a, _ in ini:
        if grupos and a - grupos[-1][0] < .5 * z:
            grupos[-1].append(a)
        else:
            grupos.append([a])
    out = list(hs)
    for g in sorted(grupos, key=len, reverse=True):
        x = g[0]
        if len(g) < max(3, .12 * len(fs)) or any(a - 1.2 * z < x < b + 1.2 * z for a, b in out):
            continue
        cruzan = sum(any(a < x - .5 * z and b > x + .35 * z for a, b in r) for r in cor)
        izq = [b for r in cor for a, b in r if b < x + .35 * z and a < x - 2 * z]
        antes = sum(any(a < x - .5 * z and b > x - 9 * z for a, b in r) for r in cor)
        if cruzan > .06 * len(fs) or len(izq) < 3 or antes < 3:
            continue
        izq = [b for b in izq if b < x]
        out.append((max(izq, default=x - .3 * z), x))
    return sorted(out)


def _cortar(o, cortes, z, hueco=.3):
    """Un pedazo que pasa por encima de un blanco, partido ahí: [(columna, pedazo)]; si va de corrido, queda entero en la primera."""
    g = collections.OrderedDict()
    for s in o['l']['spans']:
        if s['text'].strip():
            g.setdefault(sum(c < (s['bbox'][0] + s['bbox'][2]) / 2 for c in cortes), []).append(s)
    ks = sorted(g)
    if len(ks) < 2 or any(min(s['bbox'][0] for s in g[b]) - max(s['bbox'][2] for s in g[a]) < hueco * z for a, b in zip(ks, ks[1:])):
        return [(sum(c < (o['x0'] + o['x1']) / 2 for c in cortes) if len(ks) < 2 else ks[0], o)]
    out = []
    for k in ks:
        v = [s['bbox'] for s in g[k]]
        out.append((k, pedazo(dict(o['l'], spans=g[k], bbox=(min(b[0] for b in v), min(b[1] for b in v), max(b[2] for b in v), max(b[3] for b in v))))))
    return out


def _por_primera(cols, z):
    """Las filas que marca la primera columna: cada rótulo («L.1.», una fecha, un nombre) abre una, si a su altura las otras columnas también
    empiezan algo. cols: [[pedazo, …] de arriba abajo, por columna] → [[[pedazo, …] por columna], …] o None."""
    if len(cols) < 2 or len(cols[0]) < 2:
        return None
    dys = sorted(b['y'] - a['y'] for x in cols for a, b in zip(x, x[1:]) if b['y'] - a['y'] > .5 * z)
    if len(dys) < 4:
        return None
    paso = dys[int(.3 * len(dys))]
    ent = [cols[0][0]]
    guion = re.compile(r'^[-–—•▪■●○➢·*]\s*\S')
    for a, b in zip(cols[0], cols[0][1:]):
        if guion.match(b['t']) and (guion.match(a['t']) or a['t'].endswith(':')):
            continue                                             # «permitiendo: | - expresarse | - construir»
        if b['y'] - a['y'] > 1.4 * paso or b['y'] - a['y'] > .5 * z and not _sigue(a['t'], b['t']) and len(a['t']) < 14:
            ent.append(b)
    if len(ent) < 2 or sum(len(x) for x in cols[1:]) < 1.5 * len(ent) * (len(cols) - 1) * .7:
        return None
    ys, bien = [], 0
    for e in ent[1:]:
        hay = nuevos = 0
        for x in cols[1:]:
            k = next((n for n, o in enumerate(x) if abs(o['y'] - e['y']) < .5 * z), None)
            if k is None:
                continue
            hay += 1
            nuevos += k == 0 or bool(FIN.search(x[k - 1]['t'])) or x[k]['y'] - x[k - 1]['y'] > (1.25 if not _sigue(x[k - 1]['t'], x[k]['t']) else 1.36) * paso
        if hay and nuevos >= max(1, .5 * hay):
            ys.append(e['y'] - .5 * z)
    if len(ys) < max(1, .8 * (len(ent) - 1)):
        return None
    filas = [[[o for o in x if sum(y < o['y'] for y in ys) == n] for x in cols] for n in range(len(ys) + 1)]
    techo = ent[0]['y'] - .6 * z
    arriba = [[o for o in x if o['y'] < techo] for x in filas[0][1:]]
    if sum(bool(a) for a in arriba) >= max(1, .6 * len(arriba)) and all(len(a) <= 2 and sum(len(o['t']) for o in a) <= 50 for a in arriba) and all(len(x) > len(a) for x, a in zip(filas[0][1:], arriba) if a):
        filas[:1] = [[[]] + arriba, [filas[0][0]] + [[o for o in x if o['y'] >= techo] for x in filas[0][1:]]]      # los encabezados de las columnas
    return filas


def titulo_corrido(filas, z):
    """«Ejemplos de respuesta (continuación)», arriba de un cuadro: un renglón de corrido que los cortes de las columnas partieron. Devuelve sus renglones, que
    no son del cuadro, o []. filas: [[[pedazo, …] por columna], …]."""
    if len(filas) < 3 or len(filas[0]) < 2:
        return []
    todos = [o for c in filas[0] for o in c]
    if not todos:
        return []
    y = min(o['y'] for o in todos)
    fila = sorted((o for o in todos if o['y'] - y < .5 * z), key=lambda o: o['x0'])
    quedan = [o for o in todos if not any(o is f for f in fila)]
    if len(fila) < 2 or not quedan or any(b['x0'] - a['x1'] > .95 * z for a, b in zip(fila, fila[1:])) or min(o['y'] for o in quedan) - y < .8 * z:
        return []
    corridos = 0
    for j in range(1, len(filas[0])):
        col = sorted(o['x0'] for f in filas for o in f[j] if not any(o is x for x in fila))
        mio = [o for o in filas[0][j] if any(o is x for x in fila)]
        if mio and col:
            corridos += min(abs(mio[0]['x0'] - x) for x in col) > .7 * z
    return fila if corridos else []


def _sin_titulo(filas, todo, z):
    """Saca de las filas el título de corrido: (filas, los ids de sus renglones, hasta qué altura llega)."""
    tc = titulo_corrido(filas, z)
    if not tc:
        return filas, set(), None
    y = max(o['y'] for o in tc)
    filas = [[[o for o in c if not any(o is t for t in tc)] for c in filas[0]]] + filas[1:]
    suyos = {id(o['l']) for o in todo if any(abs(o['y'] - t['y']) < .3 * z and min(o['x1'], t['x1']) - max(o['x0'], t['x0']) > 0 for t in tc)}
    return (filas if any(filas[0]) else filas[1:]), suyos, y + .3 * z


def juntar_rotas(filas):
    """«Izquierda: aislamiento, regre- | …» y, en la fila de abajo, «sión, organicidad | …»: si los renglones de las celdas quedaron cada uno en su fila, las
    que siguen la de arriba se le suman. filas: [[[renglón, …] por columna], …]."""
    dice = lambda l: ''.join(s['text'] for s in l['spans']).strip()
    def par(a, b):                                               # 2: la palabra sigue abajo · 1: la frase sigue · 0: empieza otra cosa · None: no hay nada
        if not a or not b:
            return None
        x, y = dice(a[-1]), dice(b[0])
        if re.search(r'[a-záéíóúüñ]-$', x) and re.match(r'^[a-záéíóúüñ]', y):
            return 2
        return int(bool(_sigue(x, y)))
    if any(len(f) != len(filas[0]) for f in filas):
        return filas
    ps = [[par(a, b) for a, b in zip(f, g)] for f, g in zip(filas, filas[1:])]
    if sum(v == 2 for f in ps for v in f) < 4:
        return filas
    out = [[list(c) for c in filas[0]]]
    for f, v in zip(filas[1:], ps):
        v = [x for x in v if x is not None]
        if v and (2 in v and sum(v) >= .5 * len(v) or sum(x > 0 for x in v) > .5 * len(v)):
            for a, b in zip(out[-1], f):
                a += b
        else:
            out.append([list(c) for c in f])
    return out


def numeros_al_margen(celdas):
    """Un puntaje de la primera columna que quedó pegado, como si fuera la llamada de una nota, al texto de la segunda («⁵ Necesita ayuda»): vuelve a la suya."""
    n = 0
    for j in range(len(celdas[0]) - 1):
        col = [q['t'].strip() for f in celdas for q in f[j]]
        cifras = {t for t in col if re.fullmatch(r'\d{1,3}', t)}
        if len(cifras) < 2 or sum(t in cifras for t in col) < .6 * len(col):
            continue
        for f in celdas:
            for q in f[j + 1]:
                m = re.match(f'^([{notas.CIFRA}]{{1,3}})\\s+(?=\\S)', q['t'])
                y = q['rs'][0]['y0'] if q.get('rs') else None
                if not m or y is None or any(not re.fullmatch(r'\d{1,3}', x['t'].strip()) or not x.get('rs') for x in f[j]):
                    continue
                t = notas.numero(m[1])
                t = t if t in cifras else t[:-1] if t[:-1] in cifras and t[-1:] == '1' else t if len(t) < 3 else None      # «51»: el 5 y la raya
                if not t or any(abs(x['rs'][0]['y0'] - y) < .6 * (x['rs'][0]['y1'] - x['rs'][0]['y0']) for x in f[j]):
                    continue
                q['t'] = q['t'][m.end():]
                if q.get('it'):
                    q['it'] = [(re.sub(f'^[{notas.CIFRA}]{{1,3}}\\s*', '', q['it'][0][0]), *q['it'][0][1:])] + list(q['it'][1:])
                k = next((k for k, x in enumerate(f[j]) if x['rs'][0]['y0'] > y), len(f[j]))
                f[j].insert(k, dict(q, t=t, it=[(t, 0, False)], rs=[dict(q['rs'][0], t=t)]))
                n += 1
    return n


def completar_numeros(textos):
    """Los números de la primera columna que siguen una serie y a los que les falta uno en el medio («19.», «20.», «», «22.»): {fila: «21.»}."""
    out = {}
    con = [re.fullmatch(r'([^\w]*\s?)?([A-ZÁÉÍÓÚ]{1,3}[. ]?)(\d{1,2}|[lI|])([.,)]?)', t.strip()) for t in textos]      # «L.l,», «L.2.», «“ L.3.»: la lámina 1
    for k, x in enumerate(con):
        igual = [y for y in con if y and x and y is not x and y[2] == x[2] and y[3].isdigit()]
        if x and len(igual) >= (1 if x[3].isdigit() and sum(map(bool, con)) >= 3 else 2) and len({y[4] for y in igual}) == 1:
            num = x[3] if x[3].isdigit() else '1' if not any(y[3] == '1' for y in igual) else None
            nuevo = num and x[2] + num + igual[0][4]
            if nuevo and nuevo != textos[k].strip():
                out[k] = nuevo
    if out:
        return out
    m = [re.fullmatch(r'(\d{1,3})([.)°º]?)', t.strip()) for t in textos]
    n = [int(x[1]) if x else None for x in m]
    hay = [x for x in n if x is not None]
    if len(hay) < 3 or any(b <= a for a, b in zip(hay, hay[1:])):
        return {}
    out = {}
    for k in range(1, len(n) - 1):
        if not textos[k].strip() and n[k - 1] is not None and n[k + 1] == n[k - 1] + 2:
            out[k] = str(n[k - 1] + 1) + m[k - 1][2]
    return out


def _por_niveles(fila, z):
    """Una fila que guarda varias: las columnas de la derecha dicen algo corto, todas a las mismas alturas («NA | media | alta | baja»). Lo de la primera
    columna va con la altura que tiene al lado; lo que no tiene nada al lado es un rótulo («Probabilidad de:») o la otra parte de uno («Periodo temporal
    necesario / para realizarlo»). fila: [[pedazo, …] por columna] → [fila, …] o None."""
    der = [c for c in fila[1:] if c]
    if len(der) < 2 or len(der) < .6 * len(fila[1:]):
        return None
    ys = []
    for o in sorted((o for c in der for o in c), key=lambda o: o['y']):
        if ys and o['y'] - ys[-1][-1] < .45 * z:
            ys[-1].append(o['y'])
        else:
            ys.append([o['y']])
    niv = [sum(v) / len(v) for v in ys]
    if len(niv) < 2:
        return None
    en = lambda o: min(range(len(niv)), key=lambda k: abs(niv[k] - o['y']))
    hay = [len({n for n, c in enumerate(der) if any(en(o) == k for o in c)}) for k in range(len(niv))]
    largos = sorted(len(o['t'].strip()) for c in der for o in c)
    if min(hay) < max(2, .75 * len(der)) or largos[len(largos) // 2] > 14 or largos[-1] > 26 or any(re.search(r'(?:[a-záéíóúüñ]-|,)$', o['t'].strip()) for c in der for o in c):
        return None
    filas = [[[] for _ in fila] for _ in niv]
    for j, col in enumerate(fila[1:], 1):
        for o in col:
            filas[en(o)][j].append(o)
    antes, pend, ult = [[] for _ in niv], [], None               # antes: los rótulos que van en su propia fila, arriba de cada una
    for o in sorted(fila[0], key=lambda o: (o['y'], o['x0'])):
        k = en(o) if abs(niv[en(o)] - o['y']) < .5 * z else None
        minus = bool(re.match(r'^[a-záéíóúüñ(]', o['t'].strip()))
        if k is not None:
            if pend and minus and not re.search(r'[:.]$', pend[-1]['t'].strip()) and pend[-1]['y'] > (niv[k - 1] if k else -1e9):
                filas[k][0] += pend
            else:
                antes[k] += pend
            filas[k][0].append(o)
            pend, ult = [], k
        elif minus and ult is not None and not pend:
            filas[ult][0].append(o)
        else:
            pend.append(o)
    out = []
    for k, f in enumerate(filas):
        for o in antes[k]:
            out.append([[o]] + [[] for _ in fila[1:]])
        out.append(f)
    for o in pend:
        out.append([[o]] + [[] for _ in fila[1:]])
    return out


def _envuelto(cabeza, cuerpo, z, calle=False):
    """Los cuadros con celdas de varios renglones: las columnas son los blancos que bajan por todo el cuadro, y cada tramo entre rayas (o entre
    dos blancos parejos) es una fila. Devuelve (cortes, [[[pedazo, …] por columna] por fila]) o None si es un cuadro de un renglón por fila."""
    fs = [f for b in cuerpo for f in b['f']]
    if len(fs) < 3:
        return None
    ca = [o for f in cabeza['f'] for o in f] if cabeza else []
    hs = _bordes(fs, ca, _blancos(fs, z), z)
    if not hs:
        return None
    while True:                                                  # un corte vale si la columna de la derecha empieza pareja y las dos tienen texto
        cortes = [(a + b) / 2 for a, b in hs]
        lim = [-1e9] + cortes + [1e9]
        mal = None
        for n, (a, b) in enumerate(hs):
            izq = [f for f in fs if any(lim[n] < o['x0'] + 1 and o['x0'] < a for o in f)]
            der = [min(x for x in xs) for f in fs for xs in [[s['bbox'][0] for o in f for s in o['l']['spans'] if s['text'].strip() and cortes[n] < s['bbox'][0] < lim[n + 2]]] if xs]
            arriba = lambda u, v: any(u < (o['x0'] + o['x1']) / 2 < v for o in ca)
            parejos = max(sum(x - b < .7 * z for x in der), sum(abs(x - sorted(der)[len(der) // 2]) < .7 * z for x in der)) if der else 0      # la hoja puede estar torcida
            if not der or not izq or len(izq) < 2 and not arriba(lim[n], cortes[n]) or len(der) < 2 and not arriba(cortes[n], lim[n + 2]) or parejos < .45 * len(der) and b - a < 1.5 * z or b - a < .85 * z and len(der) + sum(abs(o['x0'] - b) < .6 * z for o in ca) < 3:
                mal = n
                break
        if mal is None:
            break
        del hs[mal]
        if not hs:
            return None
    k = len(cortes) + 1
    porcol = [[collections.defaultdict(list) for _ in range(k)] for _ in cuerpo]
    col = []
    for b in cuerpo:
        v = [[] for _ in range(k)]
        for f in b['f']:
            for o in f:
                for j, q in _cortar(o, cortes, z):
                    v[j].append(q)
        col.append([sorted(x, key=lambda o: (o['y'], o['x0'])) for x in v])
    pares, sig, dys = 0, 0, []
    letras = lambda t: len(re.findall(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]', t)) > 2
    todos = [o for v in col for x in v for o in x]
    if sum(not letras(o['t']) for o in todos) > .4 * len(todos):
        return None                                              # un cuadro de números: cada renglón es una fila
    for v in col:
        for x in v:
            for a, b in zip(x, x[1:]):
                if b['y'] - a['y'] > .5 * z:
                    dys.append(b['y'] - a['y'])
    if len(dys) < 3:
        return None
    paso = sorted(dys)[int(.3 * len(dys))]
    for v in col:
        for x in v:
            for a, b in zip(x, x[1:]):
                if .5 * z < b['y'] - a['y'] < 1.4 * paso and letras(a['t']) and letras(b['t']):
                    pares += 1
                    sig += a['t'] != b['t'] and _sigue(a['t'], b['t'])      # «Haga un círculo en», en todos los renglones: cada uno es una fila
    llenas = sum(len({j for o in f for j, _ in _cortar(o, cortes, z)}) for f in fs) / (len(fs) * k)
    w = sig / max(1, pares)
    if len(fs) >= 5 and llenas >= .85 and sum(len(o['t'].split()) <= 3 for o in todos) >= .9 * len(todos):
        if not calle:
            return None                                          # dos listas de una o dos palabras, a la misma altura: cada renglón es una fila
        filas = []
        for f in fs:
            filas.append([[] for _ in range(k)])
            for o in f:
                for j, q in _cortar(o, cortes, z):
                    filas[-1][j].append(q)
        return cortes, filas
    if pares < 4 or not (w >= .25 and llenas < .8 or w >= .55):
        return None
    filas = []
    for v in col:
        todo = sorted((o for x in v for o in x), key=lambda o: o['y'] - .72 * o['z'])
        if not todo:
            continue
        tope, cortesy = todo[0]['y'] + .22 * todo[0]['z'], []
        for o in todo[1:]:
            arr = o['y'] - .72 * o['z']
            if arr - tope > max(.18 * z, paso - .94 * z) + .28 * z:
                cortesy.append((tope + arr) / 2)
            tope = max(tope, o['y'] + .22 * o['z'])
        pri, desde = _por_primera(v, z), len(filas)
        bloques = [[[o for o in x if sum(y < o['y'] - .25 * o['z'] for y in cortesy) == n] for x in v] for n in range(len(cortesy) + 1)]
        ult = None
        for b in bloques:
            y = min(o['y'] for x in b for o in x)
            arriba = [j for j, x in enumerate(b) if x and x[0]['y'] - y < .45 * z]
            sigue = ult is not None and any(b[j] and ult[j] and _sigue(ult[j][-1]['t'], b[j][0]['t']) and not re.match(r'^[a-záéíóúüñ]', ult[j][0]['t']) for j in range(k))
            if ult is None or not sigue and (0 in arriba or len(arriba) >= max(2, .6 * k)):
                filas.append([list(x) for x in b])
                ult = filas[-1]
            else:
                for j, x in enumerate(b):
                    ult[j] += x
        if pri and len(pri) > len(filas) - desde:                # cada rótulo de la primera columna abre una fila
            filas[desde:] = pri
    if max(sum(len(o['t']) for o in x) for f in filas for x in f) > 900:
        return None
    if k == 2 and (len(filas) < 2 or not cabeza and len(cuerpo) < 3 and max(len(x) for f in filas for x in f) > 7):
        return None                                              # texto a dos columnas entre dos rayas
    return cortes, filas


def con_calle(ls):
    """En una hoja escaneada sin rayas: los renglones seguidos que dejan un mismo blanco en el medio y forman filas de celdas con varios renglones
    («L.1. | El tema principal … | Ídem en un 80 % …»). ls: pedazos → [dict(tipo, caja, filas, fuera)]."""
    fs = renglones_de(ls)
    if len(fs) < 4:
        return []
    z = sorted(o['z'] for o in ls)[len(ls) // 2]
    izq, der = min(o['x0'] for o in ls), max(o['x1'] for o in ls)
    out, i, intentos, hasta = [], 0, 0, 0
    largo = lambda c: sum(len(o['t']) for o in c)

    def sirve(filas):                                            # no es una lista numerada, ni dos columnas de texto de corrido
        k = len(filas[0])
        if k == 2 and sum(not f[0] or bool(MARCA.match(' '.join(o['t'] for o in f[0]).strip())) for f in filas) >= .7 * len(filas):
            return False
        if k == 2 and len(filas) <= 3 and any(largo(f[0]) >= 130 and largo(f[1]) >= 130 for f in filas) and not (
                largo(filas[0][0]) <= 60 and largo(filas[0][1]) <= 60 and not any(re.search(r'\d', o['t']) for c in filas[0] for o in c)):
            return False
        for c in filas[0]:                                       # la primera fila empieza con una frase cortada: viene de antes
            p = c[0]['t'].strip() if c else ''
            if largo(c) > 60 and p[:1].islower():
                return False
        if len(filas) == 2 and sum(bool(c) for c in filas[1]) < 2:
            return False
        med = [sorted(largo(f[j]) for f in filas if f[j])[sum(bool(f[j]) for f in filas) // 2] for j in range(k) if any(f[j] for f in filas)]
        cabeza = all(largo(c) <= (60 if k < 4 else 120) for c in filas[0]) and sum(largo(c) for c in filas[0]) <= 70 * k and sum(bool(c) for c in filas[0]) >= max(2, .6 * k)
        return cabeza or sum(m >= 130 for m in med) < 2 or len(filas) >= 3 and max(med) < 400 and bool(filas[0][0]) and largo(filas[0][0]) < 40
    while i < len(fs):
        if i < hasta and intentos > 2:                           # ya se probó desde los tres primeros renglones de esta tira
            i, intentos = hasta, 0
            continue
        if len(fs[i]) < 2 or max(b['x0'] - a['x1'] for a, b in zip(fs[i], fs[i][1:])) < 1.25 * z:
            i += 1
            continue
        j, hs = i + 1, _blancos([fs[i]], z)
        while j < len(fs):                                       # hasta donde siga el mismo blanco
            if fs[j][0]['y'] - fs[j - 1][0]['y'] > 4 * z:
                break
            q = [(max(a, c), min(b, d)) for a, b in hs for s, e in [(min(o['x0'] for o in fs[j]), max(o['x1'] for o in fs[j]))] for c, d in _blancos([fs[j]], z) + [(izq - 1, s), (e, der + 1)] if min(b, d) - max(a, c) > .7 * z]
            if not q:
                break
            hs = q
            j += 1
        intentos, hasta = intentos + 1 if i < hasta else 1, max(hasta, j)
        v = fs[i:j]
        while len(v) > 4 and (all(re.fullmatch(r'[\d\W]{1,6}', o['t']) for o in v[-1]) and v[-1][0]['y'] - v[-2][0]['y'] > 1.5 * z or len(v[-1]) == 1 and re.fullmatch(r'[\d\W]{1,6}', v[-1][0]['t']) or v[-1][0]['y'] - v[-2][0]['y'] > 2.6 * z and len(v[-1]) == 1):
            v.pop()
            j -= 1
        dobles = sum(len(f) > 1 for f in v)
        if len(v) >= 4 and dobles >= max(3, .3 * len(v)):
            env = _envuelto(None, [dict(f=v, v=[o for f in v for o in f])], z, True)
            listas = env and len(env[1]) == 1 and len(env[0]) >= 2 and all(len(x) >= 3 and sum(len(o['t']) for o in x) < 30 * len(x) for x in env[1][0])      # una figura con tres o más listas, una al lado de la otra
            if env and (listas or len(env[1]) >= 2 and sirve(env[1]) and sum(bool(x) for f in env[1] for x in f) >= .6 * len(env[1]) * (len(env[0]) + 1)):
                todo = [o for f in v for o in f]
                orden = lambda c: [o['l'] for o in sorted(c, key=lambda o: (round(o['y'] / 3), o['x0']))]
                filas, suyos, _ = _sin_titulo(env[1], todo, z)
                out.append(dict(tipo='cuadro', caja=_caja([o for o in todo if id(o['l']) not in suyos]), filas=[[orden(c) for c in f] for f in filas], fuera={id(o['l']) for o in todo} - suyos))
                i = j
                continue
        i += 1
    return out


def _marcado(v):
    """Qué parte de lo escrito va en negrita o en cursiva."""
    n = m = 0
    for o in v:
        for s in o['l']['spans']:
            k = len(s['text'].strip())
            w = s.get('w')
            n += k
            m += k * bool(int(w[4]) & 5 if w and len(w) > 4 else s.get('flags', 0) & 18 or re.search(r'bold|ital|obli|black|heavy', s.get('font') or '', re.I))
    return m / max(1, n)


def _encabezado(cabeza, cortas, cortes, z):
    """Las filas del encabezado: una, o una por cada piso si tiene rayas cortas adentro. Lo que tapa varias columnas va en la primera."""
    k = len(cortes) + 1
    pisos = sorted({round(h[2]) for h in cortas if cabeza['y0'] + 3 < h[2] < cabeza['y1'] - 3})
    out = []
    for p in range(len(pisos) + 1):
        f = [[] for _ in range(k)]
        for o in cabeza['v']:
            if sum(q < o['y'] - .25 * o['z'] for q in pisos) == p:
                for j, q in _cortar(o, cortes, z, .62):
                    f[j].append(q)
        if any(f):
            out.append(f)
    return out


def _tres_rayas(bandas, x0, x1, cortas):
    """Una tira de bandas entre rayas del mismo largo → la tabla, o None."""
    todo = [o for b in bandas for o in b['v']]
    z = sorted(o['z'] for o in todo)[len(todo) // 2]
    cabeza = bandas[0] if len(bandas) > 1 and len(bandas[0]['f']) <= 6 else None
    cuerpo = bandas[1:] if cabeza else bandas
    fc = [f for b in cuerpo for f in b['f']]
    if len(fc) < (2 if cabeza else 3) or len(todo) < 6:
        return None
    ce = cabeza if cabeza and len(cabeza['f']) <= 4 and (_marcado(cabeza['v']) > .8 or sum(len(o['t']) for o in cabeza['v']) < .5 * sum(len(o['t']) for b in cuerpo for o in b['v']) / len(cuerpo)) else None
    env = _envuelto(ce, cuerpo if ce else bandas, z)             # si la primera banda no es un encabezado, el cuadro viene de la hoja anterior
    if env:
        cortes, filas = env
        filas = [g for f in filas for g in (_por_niveles(f, z) or [f])]
        nc = len(filas)
        if ce:
            filas = _encabezado(ce, cortas, cortes, z) + filas
        if len(filas) < 2:
            return None
        nc = len(filas) - nc
        filas, suyos, hasta = _sin_titulo(filas, todo, z)
        orden = lambda c: [o['l'] for o in sorted(c, key=lambda o: (round(o['y'] / 3), o['x0']))]
        return dict(caja=(x0, hasta or bandas[0]['y0'], x1, bandas[-1]['y1']), filas=[[orden(c) for c in f] for f in filas], fuera={id(o['l']) for o in todo} - suyos, titulo=nc >= 1)
    cortes = _calles(fc, x0, x1, z) if len(fc) > 2 else _calles(fc + (cabeza['f'] if cabeza else []), x0, x1, z)
    if not cortes:
        return None
    if cabeza:                                                   # un corte que atraviesa todo lo del encabezado no es un corte
        ca = [o for f in cabeza['f'] for o in f]
        firmes = [c for c in cortes if sum(o['x0'] < c - 1.5 and o['x1'] > c + 1.5 for o in ca) < max(1, len(ca))]
        cortes = firmes or cortes
    k = len(cortes) + 1
    col = lambda o: sum(c < (o['x0'] + o['x1']) / 2 for c in cortes)
    largo = lambda f: max(len(o['t']) for o in f)
    sigue = sum(1 for c in range(k) for a, b in zip(fc, fc[1:]) for u in [[o for o in a if col(o) == c]] for w in [[o for o in b if col(o) == c]] if u and w and len(u[-1]['t']) > 25 and re.match(r'^[a-záéíóúüñ]', w[0]['t']) and not FIN.search(u[-1]['t']))
    pares = sum(1 for f in fc if len(f) > 1)
    if len(cuerpo) >= 4:                                         # una raya por fila: lo que cuenta es que cada banda tenga más de una celda
        pares = len(fc) if sum(len({col(o) for o in b['v']}) > 1 for b in cuerpo) >= .5 * len(cuerpo) else pares
    if k == 2 and sigue > .25 * len(fc) and len(bandas) < 4 or len(bandas) < 3 and sorted(largo(f) for f in fc)[len(fc) // 2] > 60 or pares < .5 * len(fc):
        return None                                              # texto en columnas entre dos rayas
    filas = []

    def celdas(v):
        out = [[] for _ in range(k)]
        for o in v:
            c = [n for n, x in enumerate(cortes) if min(x - o['x0'], o['x1'] - x) > max(1.5, .9 * o['z'])]
            out[c[0] if c else col(o)].append(o)                 # lo que tapa varias columnas va en la primera
        return out
    if cabeza:                                                   # el encabezado es una fila; si tiene rayas cortas adentro, una por cada piso
        pisos = sorted({round(h[2]) for h in cortas if cabeza['y0'] + 3 < h[2] < cabeza['y1'] - 3 and not any(min(h[1], c[1]) - max(h[0], c[0]) < 0 and False for c in cortas)})
        de = lambda o: sum(p < o['y'] - .25 * o['z'] for p in pisos)
        for p in range(len(pisos) + 1):
            v = [o for o in cabeza['v'] if de(o) == p]
            if v:
                filas.append(celdas(v))
    nc = len(filas)
    if cabeza and nc == 1 and len(cuerpo) >= 2 and all(len(b['f']) == 1 for b in cuerpo) and _marcado(cabeza['v']) <= .8:
        numero = lambda o: bool(re.fullmatch(r'[\d.,%()±<>=\s*/–-]+', o['t']))
        abajo = [[o for b in cuerpo for o in b['v'] if col(o) == c] for c in range(k)]
        arriba = [[o for o in cabeza['v'] if col(o) == c] for c in range(k)]
        distinta = any(a and b and not any(map(numero, a)) and sum(map(numero, b)) > .6 * len(b) for a, b in zip(arriba, abajo))
        mayus = lambda v: bool(v) and ''.join(o['t'] for o in v).isupper()
        if not distinta and not (mayus(cabeza['v']) and not any(mayus(b['v']) for b in cuerpo)):
            nc = 0
    enteras = len(cuerpo) >= 3 and sum(len(b['f']) for b in cuerpo) <= 4 * len(cuerpo) and sum(len(b['f']) > 1 for b in cuerpo) > .3 * len(cuerpo) or len(cuerpo) >= 4 and (sum(len(b['f']) <= 3 for b in cuerpo) >= .5 * len(cuerpo) or sum(len(b['f']) == 1 for b in cuerpo) >= 3)      # una raya por fila: cada banda es una fila
    for b in cuerpo:
        if enteras:
            filas.append(celdas(b['v']))
            continue
        ant = None
        for f in b['f']:
            c = celdas(f)
            hay = [n for n, x in enumerate(c) if x]
            junto = False
            if ant is not None:
                otras = [n for n, x in enumerate(ant) if x]
                cerca = f[0]['y'] - max(o['y'] for x in ant for o in x) < 1.75 * z
                ancho = any(o['x0'] < x - 1.5 and o['x1'] > x + 1.5 for o in f for x in cortes)      # «b. 84 adultos normales, de 18 a 59 años»: un subtítulo, de columna a columna
                if cerca and not ancho and len(hay) < max(2, .6 * len(otras)) and all(ant[n] for n in hay) and not any(re.fullmatch(r'[\d.,%()±<>=\s*-]+', o['t']) for o in f):
                    u, w = ant[hay[0]][-1]['t'], f[0]['t']
                    junto = hay[0] > 0 or bool(re.match(r'^[a-záéíóúüñ(]', w)) or bool(CUELGA.search(u))
                elif cerca and not ancho and hay and hay[0] > 0 and len(f) > 1 and all(ant[n] for n in hay) and all(re.fullmatch(r'\([\d.,%±=\s-]+\)', o['t']) for o in f):
                    junto = True                                 # los desvíos, entre paréntesis abajo de cada número
            if junto:
                for n in hay:
                    ant[n] += c[n]
            else:
                filas.append(c)
                ant = c
    llenas = sum(bool(c) for f in filas for c in f)
    if len(filas) < 3 or llenas < .45 * len(filas) * k:
        return None
    fuera = {id(o['l']) for o in todo}
    for o in todo:                                               # una raya corta adentro de una celda la divide en partes
        n = sum(1 for h in cortas if bandas[0]['y0'] < h[2] < o['y'] - .25 * o['z'] and h[0] < (o['x0'] + o['x1']) / 2 < h[1])
        if n:
            o['l'] = dict(o['l'], celda=('piso', n))
    orden = lambda c: [o['l'] for o in sorted(c, key=lambda o: (round(o['y'] / 3), o['x0']))]
    return dict(caja=(x0, bandas[0]['y0'], x1, bandas[-1]['y1']), filas=[[orden(c) for c in f] for f in filas], fuera=fuera, titulo=nc >= 1)


# ---------------------------------------------------------------- renglones y pedazos
def pedazo(l):
    """Un renglón del PDF, con lo que hace falta para buscar columnas."""
    sp = [s for s in l['spans'] if s['text'].strip()]
    if not sp:
        return None
    m = max(sp, key=lambda s: len(s['text'].strip()))
    return dict(x0=min(s['bbox'][0] for s in sp), x1=max(s['bbox'][2] for s in sp), y=m['origin'][1], z=max(4.0, m['size']), t=''.join(s['text'] for s in sp).strip(), l=l)


def subfilas(celdas):
    """Una fila de un cuadro que guarda adentro varias filas, separadas por la altura de los renglones."""
    f = _subfilas(celdas)
    if len(f) == 1 and not any(CARACTER.search(s['text']) for c in celdas for l in c for s in l['spans']):
        f = _parejas(celdas) or f
        if len(f) == 1:
            ps = [sorted((o for o in map(pedazo, c) if o), key=lambda o: (o['y'], o['x0'])) for c in celdas]
            hay = [n for n, v in enumerate(ps) if v]
            z = sorted(o['z'] for v in ps for o in v)[sum(map(len, ps)) // 2] if hay else 0
            pri = _por_primera([ps[n] for n in hay], z) if len(hay) > 1 else None
            if pri:
                f = []
                for q in pri:
                    v = [[] for _ in celdas]
                    for n, x in zip(hay, q):
                        v[n] = [o['l'] for o in x]
                    f.append(v)
    return f


def _subfilas(celdas):
    """Una fila de un cuadro que solo tiene rayas verticales guarda adentro varias filas: se separan por la altura de los renglones.
    celdas: [[renglón, …] por columna] → [[[renglón, …] por columna], …]."""
    if sum(len(c) >= 3 for c in celdas) < 2:
        return [celdas]
    ps = [[o for o in map(pedazo, c) if o] for c in celdas]
    if any(CARACTER.search(o['t']) for v in ps for o in v):
        return [celdas]
    lista = re.compile(r'^(?:[-–—•▪■●○►✓➢·*]|\(?\w{1,2}[.)])\s*\S')
    if sum(len(v) >= 3 and sum(bool(lista.match(o['t'])) for o in v) >= .5 * len(v) for v in ps) >= 2:
        return [celdas]                                          # dos listas, cada una en su celda
    cols, todo = [], []
    for v in ps:
        for o in v:
            todo.append(o)
        cols.append([min((o['x0'] for o in v), default=0), max((o['x1'] for o in v), default=0)])
    k = [n for n, v in enumerate(ps) if v]
    grupo = filas_de(todo)
    if any(len(f) > len(k) for f in grupo) or any(a[1] > b[0] for a, b in zip([cols[n] for n in k], [cols[n] for n in k][1:])):
        return [celdas]
    try:
        fs, choques, dudas = _en_filas(grupo, [cols[n] for n in k], cols[k[-1]][1])
    except StopIteration:
        return [celdas]
    dobles = sum(sum(bool(c) for c in f) > 1 for f in fs)
    if len(fs) < 3 or choques > .1 or dudas > .2 or dobles < .8 * len(fs):
        return [celdas]
    out = []
    for f in fs:
        v = [[] for _ in celdas]
        for n, c in zip(k, f):
            v[n] = [l for s in c for l in s['ls']]
        out.append(v)
    return out


def _parejas(celdas):
    """Una celda por columna, con una lista de números o de palabras sueltas a la misma altura en varias de ellas: cada altura es una fila."""
    ps = [[o for o in map(pedazo, c) if o] for c in celdas]
    niveles = []
    for v in ps:
        f = []
        for o in sorted(v, key=lambda o: o['y']):
            if f and o['y'] - f[-1]['y'] < .4 * o['z']:
                f[-1]['t'] += ' ' + o['t']
            else:
                f.append(dict(y=o['y'], t=o['t'], z=o['z']))
        niveles.append(f)
    cortas = [f for f in niveles if len(f) >= 3 and sorted(len(x['t']) for x in f)[len(f) // 2] <= 12 and not any(re.search(r'[a-záéíóúüñ]-$', x['t']) for x in f)]
    mejor = []
    for r in cortas:
        ig = [f for f in cortas if len(f) == len(r) and all(abs(a['y'] - b['y']) < .5 * a['z'] for a, b in zip(f, r))]
        if (len(ig), len(r)) > (len(mejor), len(mejor[0]) if mejor else 0):
            mejor = ig
    if len(mejor) < (2 if len([f for f in niveles if f]) < 5 else 3):
        return None
    ys = [sum(f[n]['y'] for f in mejor) / len(mejor) for n in range(len(mejor[0]))]
    medio = [(a + b) / 2 for a, b in zip(ys, ys[1:])]
    out = [[[] for _ in celdas] for _ in ys]
    corta = junta = 0
    for j, v in enumerate(ps):
        v = sorted(v, key=lambda o: (o['y'], o['x0']))
        for a, b in zip(v, v[1:]):
            if b['y'] - a['y'] > .5 * a['z']:
                junta += 1
                corta += _sigue(a['t'], b['t']) and bisect.bisect(medio, a['y']) != bisect.bisect(medio, b['y'])
        for o in v:
            out[bisect.bisect(medio, o['y'])][j].append(o['l'])
    return out if corta <= .08 * max(1, junta) else None


def filas_de(ls):
    """ls: [dict(x0, x1, y, z, t, l)] → filas de la hoja, cada una con sus pedazos bien separados: [[pedazo, …]]; un pedazo: dict(x0, x1, y, z, t, ls)."""
    filas = []
    for o in sorted(ls, key=lambda o: (o['y'], o['x0'])):
        f = next((f for f in filas[-4:] if abs(f['y'] - o['y']) < .3 * max(f['z'], o['z'])), None)
        if f is None:
            filas.append(dict(y=o['y'], z=o['z'], v=[o]))
        else:
            f['v'].append(o)
            f['z'] = max(f['z'], o['z'])
    out = []
    for f in filas:
        segs = []
        muchos = sum(_cifra(o['t']) for o in f['v']) >= 4        # una fila de números: cada uno es una celda, aunque estén cerca
        iguales = collections.Counter(o['t'] for o in f['v'])    # «años | años | años | años»
        for o in sorted(f['v'], key=lambda o: o['x0']):
            a = segs[-1] if segs else None
            if a and o['x0'] - a['x1'] < (.8 if muchos and _cifra(o['t']) and _cifra(a['t']) or iguales[o['t']] >= 4 else 1.8) * max(a['z'], o['z']):
                a['x1'], a['t'] = max(a['x1'], o['x1']), a['t'] + ' ' + o['t']
                a['ls'].append(o['l'])
            else:
                segs.append(dict(x0=o['x0'], x1=o['x1'], y=o['y'], z=o['z'], t=o['t'], ls=[o['l']]))
        out.append(segs)
    return out


def _calle(ls):
    """Hoja escrita a dos columnas: (x del blanco que las separa, desde qué altura, hasta cuál), o None."""
    if len(ls) < 16:
        return None
    izq, der = min(o['x0'] for o in ls), max(o['x1'] for o in ls)
    W = der - izq
    c = collections.Counter(round(o['x0'] / 3) for o in ls if izq + .28 * W < o['x0'] < izq + .72 * W)
    for k, n in c.most_common(3):
        if n + c[k - 1] + c[k + 1] < 6:
            break
        x = min(o['x0'] for o in ls if abs(round(o['x0'] / 3) - k) <= 1) - 1
        L, R = [o for o in ls if o['x1'] < x + .6 * o['z'] and o['x0'] < x - o['z']], [o for o in ls if o['x0'] >= x - .2 * o['z']]
        if len(L) < 7 or len(R) < 7:
            continue
        y0, y1 = max(min(o['y'] for o in v) for v in (L, R)), min(max(o['y'] for o in v) for v in (L, R))
        # puede faltarle un renglón a una columna arriba o abajo
        z = sorted(o['z'] for o in ls)[len(ls) // 2]
        y0, y1 = y0 - 1.2 * z, y1 + 1.2 * z
        l, r = [o for o in L if y0 <= o['y'] <= y1], [o for o in R if y0 <= o['y'] <= y1]
        cruzan = sum(1 for o in ls if y0 <= o['y'] <= y1 and o['x0'] < x - 2 * z and o['x1'] > x + 2 * z)
        if len(l) < 7 or len(r) < 7 or cruzan > .12 * (len(l) + len(r)):
            continue
        ancho = lambda v: sorted(o['x1'] - o['x0'] for o in v)[len(v) // 2]
        if ancho(l) > .58 * (x - izq) and ancho(r) > .58 * (der - x):
            return x, y0, y1
    return None


def sin_lineas(ls, hondo=0):
    """Las columnas sin líneas y los renglones con una parte a cada lado: [dict(tipo, caja, filas=[[[renglón del PDF, …] por columna], …], der=[…])]."""
    if len(ls) < 2:
        return []
    c = _calle(ls) if hondo < 3 else None
    if c:                                                        # cada columna de la hoja, por su lado
        x, y0, y1 = c
        arriba, abajo = [o for o in ls if o['y'] < y0], [o for o in ls if o['y'] > y1]
        medio = [o for o in ls if y0 <= o['y'] <= y1]
        izq = [o for o in medio if (o['x0'] + o['x1']) / 2 < x and o['x1'] < x + 2 * o['z']]
        der = [o for o in medio if o['x0'] > x - 2 * o['z']]
        return [t for v in (arriba, izq, der, abajo) if len(v) < len(ls) for t in sin_lineas(v, hondo + 1)]
    return _tramo(ls)


def _columnas(filas, i):
    """Desde la fila «i», las filas seguidas cuyos pedazos entran en las mismas columnas: (filas, columnas, dónde sigue)."""
    cols, j, ult, grupo = [], i, None, []
    while j < len(filas):
        f = filas[j]
        z = max(s['z'] for s in f)
        if ult is not None and f[0]['y'] - ult > 2.9 * z:
            break
        if len(f) == 1 and not any(c[0] - .8 * z < f[0]['x0'] and f[0]['x1'] < c[1] + .8 * z for c in cols):
            break
        nuevas = [list(c) for c in cols]
        for s in f:
            toca = [c for c in nuevas if min(c[1], s['x1']) - max(c[0], s['x0']) > -.3 * z]
            if not toca:
                nuevas.append([s['x0'], s['x1']])
            else:
                c = toca[0]
                c[0], c[1] = min([s['x0']] + [q[0] for q in toca]), max([s['x1']] + [q[1] for q in toca])
                nuevas = [q for q in nuevas if q is c or not any(q is k for k in toca)]
        if len(nuevas) < 2 or cols and len(nuevas) < len(cols):
            break
        nuevas.sort()
        lugar = [next(k for k, c in enumerate(nuevas) if c[0] - 1 <= s['x0'] and s['x1'] <= c[1] + 1) for s in f]
        if len(set(lugar)) < len(lugar):
            break
        cols = nuevas
        grupo.append(f)
        ult = f[0]['y']
        j += 1
    while len(grupo) > 1 and len(grupo[-1]) == 1:                # los renglones sueltos del final son de lo que sigue
        a = next((s for f in reversed(grupo[:-1]) for s in f if abs(s['x0'] - grupo[-1][0]['x0']) < 1.5 * s['z']), None)
        r = grupo[-1][0]
        if a and r['y'] - a['y'] < 1.9 * r['z'] and (re.match(r'^[a-záéíóúüñ(]', r['t']) or a['t'].endswith('-')) and not re.search(r'[.:;]$', a['t']):
            break
        grupo.pop()
        j -= 1
    return grupo, sorted(cols), j


CIFRA = re.compile(r'\s*[-–—+±<>=(]{0,2}[\d.,%\ue000-\ue00a]*[\d\ue000-\ue009][\d.,%\ue000-\ue00a]*[)*]{0,2}(?<![,;])\s*')      # un número suelto en una celda, también con una llamada a nota


def _cifra(t):
    return bool(CIFRA.fullmatch(re.sub(r'\s+(?=[.,]\d)|(?<=\d[.,])\s+', '', t)))      # «3 ,30»


def _en_filas(grupo, cols, der):
    """Los renglones del grupo, en filas de la tabla: una celda puede ocupar varios renglones. Devuelve (filas, choques): un choque es una
    columna donde el texto sigue mientras en la otra empieza algo nuevo."""
    k = len(cols)
    lugar = lambda s: next(n for n, c in enumerate(cols) if c[0] - 1 <= s['x0'] and s['x1'] <= c[1] + 1)
    porcol = [[] for _ in cols]
    for f in grupo:
        for s in f:
            s['col'] = lugar(s)
            porcol[s['col']].append(s)
    dys = sorted(b['y'] - a['y'] for v in porcol for a, b in zip(v, v[1:]))
    paso = dys[len(dys) // 5] if dys else 0
    lim = []
    for n, v in enumerate(porcol):
        z = max(s['z'] for s in v)
        tope = cols[n + 1][0] - 1.2 * z if n + 1 < k else der
        fin = max(s['x1'] for s in v)
        cerca = sum(s['x1'] > fin - 2.5 * z for s in v)
        lim.append((tope, fin if cerca >= 3 and cerca > .25 * len(v) else tope))

    numericas = set() if k < 3 else {n for n, v in enumerate(porcol) if len(v) >= 3 and all(len(s['t']) < 9 for s in v) and sum(_cifra(s['t']) for s in v) >= .6 * len(v)}

    def estado(a, s):                                            # S empieza algo nuevo · C sigue lo de arriba · D no se sabe
        z = max(a['z'], s['z'])
        if s['y'] - a['y'] > 1.3 * paso + 1:
            return 'S'
        if s['col'] in numericas:                                # «26» y abajo «24»: un número no sigue en el renglón de abajo
            return 'S'
        tope = lim[s['col']][0] if a['x1'] - a['x0'] < 6 * z else min(lim[s['col']])
        w = (s['x1'] - s['x0']) * (len(s['t'].split(' ')[0]) + 1) / max(1, len(s['t']))
        if a['x1'] + w < tope - .2 * z and not a['t'].endswith('-'):
            return 'S'
        if re.search(r'[A-Za-záéíóúüñ]-$', a['t']) or CUELGA.search(a['t']) or re.match(r'^[a-záéíóúüñ(,;)]', s['t']) and not re.search(r'[.:;!?]$', a['t']):
            return 'C'
        return 'D'
    filas, ant, choques, dobles, dudas, solas = [], [None] * k, 0, 0, 0, set()
    for f in grupo:
        es = [estado(ant[s['col']], s) if ant[s['col']] else 'S' for s in f]
        if len(f) > 1 and filas:
            dobles += 1
            choques += 'C' in es and 'S' in es
        nueva = not filas or 'C' not in es and (f[0]['col'] == 0 or len(f) > 1)
        sola = not nueva and len(f) == 1 and es == ['S'] and len(filas) >= 3 and ant[f[0]['col']] and abs(f[0]['y'] - ant[f[0]['col']]['y'] - paso) < .25 * paso and all(len(x) == 1 for g in filas[-3:] for x in g if x) and sum(all(g) for g in filas) >= .6 * len(filas)
        if sola:                                                 # «21 de abril | el embarque…», «« | el gran diálogo»: una fila con la primera celda vacía
            nueva = True
            solas.add(len(filas))
        if nueva:
            if filas:
                dudas += any(e == 'D' and not FIN.search(ant[s['col']]['t']) for e, s in zip(es, f))
            filas.append([[] for _ in cols])
        for s in f:
            filas[-1][s['col']].append(s)
            ant[s['col']] = s
    juntas = []
    for i, f in enumerate(filas):
        hay = [n for n, x in enumerate(f) if x]
        a = juntas[-1] if juntas else None
        if a and i not in solas and len(hay) == 1 and a[hay[0]] and re.match(r'^[a-záéíóúüñ]{2}', f[hay[0]][0]['t']) and not FIN.search(a[hay[0]][-1]['t']):
            a[hay[0]] += f[hay[0]]
        else:
            juntas.append(f)
    filas = juntas
    if len(numericas) < 3 and _torcidas(grupo):                  # tres columnas de números no son dos listas
        return filas, 1.0, 1.0
    return filas, choques / max(1, dobles), dudas / max(1, len(filas))


def _torcidas(grupo):
    """Dos listas una al lado de la otra no son una tabla: en una tabla, los renglones de una fila están siempre a la misma altura."""
    d = collections.defaultdict(list)
    for f in grupo:
        for s in f[1:]:
            d[f[0]['col'], s['col']].append((s['y'] - f[0]['y']) / max(s['z'], f[0]['z']))
    malas = todas = 0
    for v in d.values():
        m = sorted(v)[len(v) // 2]
        todas += len(v)
        malas += sum(abs(x - m) > .055 or abs(m) > .25 for x in v) if len(v) > 2 else sum(abs(x) > .1 for x in v)
    return malas > .25 * todas


def _es_tabla(filas, k, choques, dudas):
    """¿De verdad es una tabla?"""
    n = len(filas)
    llenas = [sum(bool(c) for c in f) for f in filas]
    dobles = sum(x > 1 for x in llenas)
    if choques > .3 or dudas > .34 and n < 8 or dudas > .5:
        return False
    largo = lambda c: sum(len(s['t']) for s in c)
    if max(largo(c) for f in filas for c in f) > 900:
        return False
    if sum(llenas) < .55 * n * k or dobles < .5 * n:
        return False
    ref = re.compile(r'^(?:[•\-–—]\s*)?[A-ZÁÉÍÓÚÑ][^()]{2,140}\((?:19|20)\d\d|^[A-ZÁÉÍÓÚÑ][\w\'’-]+, [A-Z]\.')
    if k == 2 and all(sum(bool(ref.match(' '.join(s['t'] for s in f[j]).strip())) for f in filas) >= max(1, .5 * sum(bool(f[j]) for f in filas)) for j in range(2)):
        return False                                             # una bibliografía a dos columnas
    marcas = sum(1 for f in filas if f[0] and MARCA.match(' '.join(s['t'] for s in f[0]).strip()))
    if marcas > .6 * n and k == 2:
        return False
    relleno = sum(1 for f in filas for c in f if c and RELLENO.fullmatch(' '.join(s['t'] for s in c)))
    if relleno > .3 * sum(llenas):
        return False
    if any(sum(bool(f[j]) for f in filas) < max(2, .25 * n) for j in range(k)):
        return False
    if k == 2 and n == 2:
        hueco = min(f[1][0]['x0'] - max(s['x1'] for s in f[0]) for f in filas if all(f)) if dobles == 2 else 0
        return dobles == 2 and hueco > 3.5 * filas[0][0][0]['z'] and max(largo(c) for f in filas for c in f) < 120
    return dobles >= (3 if k == 2 else 2)


def _caja(segs):
    return (min(s['x0'] for s in segs), min(s['y'] - s['z'] for s in segs), max(s['x1'] for s in segs), max(s['y'] + .3 * s['z'] for s in segs))


def _cabeza_de_numeros(filas, i, cols, fs):
    """El encabezado de un cuadro de números sin rayas, en los renglones de arriba: «Frecuencias | Porcentaje | válido | acumulado» y, más arriba, «| | Porcentaje |
    Porcentaje». Cada palabra va en la columna que tiene abajo. Devuelve (celdas, renglones usados, pedazos) o None."""
    k = len(cols)
    numericas = sum(sum(bool(f[n]) and all(_cifra(s['t']) for s in f[n]) for f in fs) >= .6 * sum(bool(f[n]) for f in fs) for n in range(k))
    if k < 3 or numericas < 2 or numericas < k - 2:
        return None
    cortes = [(a[1] + b[0]) / 2 for a, b in zip(cols, cols[1:])]
    celdas, usados, segs, n = [[] for _ in cols], set(), [], i - 1
    while n >= 0 and i - n <= 4:
        f = filas[n]
        z = max(s['z'] for s in f)
        if filas[n + 1][0]['y'] - f[0]['y'] > 2.8 * z or sum(_cifra(s['t']) for s in f) > .6 * len(f) and len(f) < k - 2:
            break
        piezas = [x for s in f for l in s['ls'] for o in [pedazo(l)] if o for x in _cortar(o, cortes, z, .55)]
        cabe = all(o['x0'] > (cortes[c - 1] if c else -1e9) - .8 * z and o['x1'] < (cortes[c] if c < k - 1 else 1e9) + .8 * z for c, o in piezas)
        if not cabe or len({c for c, _ in piezas}) < 2 and not (usados and len(piezas) == 1 and piezas[0][0] and celdas[piezas[0][0]]) or max(len(o['t']) for _, o in piezas) > 45:
            break
        for c in {c for c, _ in piezas}:
            celdas[c] = [o['l'] for q, o in piezas if q == c] + celdas[c]
        usados |= {id(l) for s in f for l in s['ls']}
        segs += f
        n -= 1
    return (celdas, usados, segs) if sum(map(bool, celdas)) >= max(2, k - 2) else None


def _tramo(ls):
    """Las tablas de una parte de la hoja donde el texto va en una sola columna."""
    filas = filas_de(ls)
    if not any(len(f) > 1 for f in filas):
        return []
    izq, der = min(o['x0'] for o in ls), max(o['x1'] for o in ls)
    W = max(1.0, der - izq)
    out, i, sueltas = [], 0, []
    while i < len(filas):
        if len(filas[i]) < 2:
            i += 1
            continue
        grupo, cols, j = _columnas(filas, i)
        if len(grupo) > 1 and len(cols) > 1:
            fs, choques, dudas = _en_filas(grupo, cols, der)
            solas = len(fs) > 2 or len(cols) > 2 or not any(abs(filas[n][0]['y'] - y) < 2.3 * filas[n][0]['z'] for n, y in ((i - 1, grupo[0][0]['y']), (j, grupo[-1][0]['y'])) if 0 <= n < len(filas))
            if solas and _es_tabla(fs, len(cols), choques, dudas) and not _en_parrafo(filas, i, j, izq, der):
                out.append(dict(tipo='columnas', filas=[[[l for s in c for l in s['ls']] for c in f] for f in fs], caja=_caja([s for f in grupo for s in f])))
                cab = _cabeza_de_numeros(filas, i, cols, fs)
                if cab:
                    out[-1]['filas'].insert(0, cab[0])
                    out[-1].update(titulo=True, fuera=cab[1], caja=_caja([s for f in grupo for s in f] + cab[2]))
                i = j
                continue
        if len(filas[i]) in (2, 3):
            sueltas.append(i)
        i += 1
    # un renglón con una parte a cada lado
    x0s = [(s['x0'], n) for n, f in enumerate(filas) for s in f]
    puntas = []
    for i in sueltas:
        f = filas[i]
        z = max(s['z'] for s in f)
        u = f[-1]
        llega = u['x1'] > der - 2.5 * z
        hueco = min(b['x0'] - a['x1'] for a, b in zip(f, f[1:]))
        if f[0]['x0'] > izq + .25 * W or hueco < (3.5 if llega else 6) * z or not llega and (len(f) > 2 or abs(f[0]['x0'] - izq) > 1.5 * z):
            continue
        if MARCA.match(f[0]['t'].strip()) or any(RELLENO.fullmatch(s['t']) for s in f) or NUMERO_EC.fullmatch(u['t'].strip()) or re.fullmatch(r'(?:[\d.,%]+\s+){3,}[\d.,%]+', u['t']):
            continue
        if sum(1 for x, n in x0s if abs(x - u['x0']) < 2.5 and n != i and abs(n - i) < 12 and n not in sueltas) >= (2 if llega else 1) or sum(1 for x, n in x0s if abs(x - u['x0']) < 2.5 and abs(n - i) < 12 and n != i) >= 3:
            continue                                             # la parte derecha es un renglón de otra columna
        if _en_parrafo(filas, i, i + 1, izq, der) or max(s['y'] for s in f) - min(s['y'] for s in f) > .16 * z:
            continue
        # la parte derecha (o la izquierda) es un renglón de un recuadro o de una columna: tiene otros pegados arriba o abajo
        pegados = [s for n, g in enumerate(filas) if n != i and n not in sueltas and abs(g[0]['y'] - f[0]['y']) < 1.9 * z for s in g]
        toca = lambda s, o: min(s['x1'], o['x1']) - max(s['x0'], o['x0']) > .3 * min(s['x1'] - s['x0'], o['x1'] - o['x0'])
        if sum(1 for n, g in enumerate(filas) if n != i and abs(g[0]['y'] - f[0]['y']) < 6 * z and any(toca(s, u) and s['x0'] > f[-2]['x1'] - z and s['x1'] - s['x0'] > .4 * (u['x1'] - u['x0']) for s in g)) >= 3:
            continue
        if any(toca(s, u) and s['x0'] > f[-2]['x1'] - z for s in pegados) or any(toca(s, f[0]) and s['x1'] < u['x0'] and abs(s['x0'] - f[0]['x0']) > .8 * z for s in pegados):
            continue
        puntas.append((i, f, llega))
    for n, (i, f, llega) in enumerate(puntas):
        a = out[-1] if out and out[-1]['tipo'] == 'puntas' and out[-1]['i'] == i - 1 and len(out[-1]['filas'][0]) == len(f) and filas[i][0]['y'] - filas[i - 1][0]['y'] < 2.2 * f[0]['z'] else None
        if a:
            a['filas'].append([s['ls'] for s in f])
            a['i'], a['llega'] = i, a['llega'] and llega
            a['segs'] += f
            a['caja'] = _caja(a['segs'])
        else:
            out.append(dict(tipo='puntas', filas=[[s['ls'] for s in f]], caja=_caja(f), segs=list(f), i=i, llega=llega))
    return out


def _en_parrafo(filas, i, j, izq, der):
    """¿Las filas i…j-1 son parte de un párrafo justificado, con las palabras muy separadas?"""
    f, g = filas[i], filas[j - 1]
    z = max(s['z'] for s in f)
    a = filas[i - 1] if i else None
    if a and f[0]['y'] - a[0]['y'] < 1.7 * z and len(a) == 1 and a[0]['x1'] > der - 1.5 * z and a[0]['x0'] < izq + 4 * z and not re.search(r'[.:;!?…»”")]$', a[0]['t']):
        return True
    b = filas[j] if j < len(filas) else None
    return bool(b and b[0]['y'] - g[0]['y'] < 1.7 * z and len(b) == 1 and b[0]['x0'] < izq + 4 * z and re.match(r'^(?:[a-záéíóúüñ(]|https?:|www\.)', b[0]['t']) and not re.search(r'[.:;!?]$', g[-1]['t']))


# ---------------------------------------------------------------- lo que va adentro de una celda
def medidas(filas, der=None, bordes=None):
    """De cada columna, hasta dónde llega lo escrito y hasta dónde podría llegar; y la distancia normal entre dos renglones: ([(fin, tope)], paso).
    filas: [[[renglón del PDF, …] por columna], …]; bordes: la raya de la derecha de cada columna, si está dibujada."""
    n = max(map(len, filas), default=0)
    cols = [[l for f in filas if j < len(f) for l in f[j] if not CARACTER.search(''.join(s['text'] for s in l['spans']))] for j in range(n)]
    ini = [min((l['bbox'][0] for l in v), default=None) for v in cols]
    fin = [max((_punta(l) for l in v), default=0) for v in cols]
    lim, dys = [], []
    for j in range(n):
        sig = next((x for x in ini[j + 1:] if x is not None and x > fin[j]), der or fin[j])
        tope = bordes[j] - 5 if bordes and j < len(bordes) else sig - 6
        lim.append((fin[j], max(fin[j], tope), len(cols[j]), _sangria_francesa(cols[j])))
    for f in filas:
        for c in f:
            ys = sorted(l['spans'][0]['origin'][1] for l in c)
            dys += [b - a for a, b in zip(ys, ys[1:]) if b - a > 3]
    return lim, sorted(dys)[int(.2 * len(dys))] if len(dys) > 3 else None


def _sangria_francesa(ls):
    """¿En esta columna cada cosa empieza contra el margen y lo que sigue va más adentro? Devuelve la x que los separa, o None."""
    v = [(p['x0'], p['z'], bool(re.match(r'^[«“"(¿¡]*[A-ZÁÉÍÓÚÜÑ]', p['t']))) for p in map(pedazo, ls) if p and re.search(r'\w', p['t'])]
    if len(v) < 5:
        return None
    z, x = sorted(q[1] for q in v)[len(v) // 2], min(q[0] for q in v)
    fuera, dentro = [q for q in v if q[0] < x + .5 * z], [q for q in v if x + .7 * z < q[0] < x + 3.5 * z]
    if len(fuera) < 2 or len(dentro) < 2 or len(fuera) + len(dentro) < .85 * len(v):
        return None
    return x + .6 * z if sum(q[2] for q in fuera) >= .8 * len(fuera) and sum(not q[2] for q in dentro) >= .55 * len(dentro) else None


def por_items(ls, lim, paso):
    """Los renglones de una celda (ya de arriba abajo), separados en lo que va en renglones distintos: [[renglón, …], …]. Dos renglones son de lo
    mismo si la primera palabra del segundo no entraba en el primero."""
    if len(ls) < 2:
        return [ls]
    ps = [pedazo(l) for l in ls]
    if any(p is None or CARACTER.search(p['t']) for p in ps):
        return [ls]
    fin, tope, n, francesa = lim
    gritan = not re.search(r'[a-záéíóúüñ]', ' '.join(p['t'] for p in ps))      # todo en mayúsculas: que empiece con mayúscula no dice nada
    mayus = lambda t: not gritan and bool(re.match(r'^[«“"(¿¡]*[A-ZÁÉÍÓÚÜÑ]', t))
    nombres = all(mayus(p['t']) and len(p['t'].split()) <= 3 and not re.search(r'[,;:\-]$', p['t']) and not CUELGA.search(p['t']) for p in ps)
    out = [[ls[0]]]
    for a, b, l in zip(ps, ps[1:], ls[1:]):
        z, dy = max(a['z'], b['z']), b['y'] - a['y']
        pal = b['t'].split(' ')[0]
        w = (b['x1'] - b['x0']) * (len(pal) + 1) / max(1, len(b['t']))
        corre = max(0.0, b['x0'] - a['x0']) if b['x0'] - a['x0'] < 4 * z else 0.0
        if dy < .4 * z or re.search(r'[A-Za-záéíóúüñ]-$', a['t']):
            nuevo = False
        elif francesa is not None and mayus(b['t']) == (b['x0'] < francesa):
            nuevo = b['x0'] < francesa
        elif paso and dy > 1.3 * paso and not (_sigue(a['t'], b['t']) and dy < 1.9 * paso):
            nuevo = True
        elif CUELGA.search(a['t']) and not mayus(b['t']):
            nuevo = False
        elif n >= 4 and a['x1'] + w < fin - .5 * z - corre:
            nuevo = True
        else:
            nuevo = nombres or mayus(b['t']) and not CUELGA.search(a['t']) and a['x1'] + w < tope - .5 * z - corre
        if nuevo:
            out.append([l])
        else:
            out[-1].append(l)
    return out


# ---------------------------------------------------------------- escribirlas
def _celda(ps, md):
    return '<br>'.join(x for x in (md(q).replace('|', '\\|').replace('\n', ' ') for q in ps) if x.strip())


def _html(c):
    c = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', c)
    return re.sub(r'(?<![\\*])\*([^*]+)\*', r'<em>\1</em>', c).replace('\\*', '*').replace('\\|', '|')


def escribir(t, md):
    """La tabla en Markdown. t: dict(tipo, filas=[[[párrafo, …] por columna], …], titulo=¿la primera fila es un encabezado?); md: cómo se escribe un párrafo."""
    filas = [[_celda(c, md) for c in f] for f in t['filas']]
    if t['tipo'] == 'puntas':
        n = len(filas[0])
        al = ['', ' align="right"'] if n == 2 else ['', ' align="center"', ' align="right"']
        if not t.get('llega', True):
            al = [''] * n
        return '<table width="100%">' + ''.join('<tr>' + ''.join(f'<td{a}>{_html(c)}</td>' for a, c in zip(al, f)) + '</tr>' for f in filas) + '</table>'
    n = max(len(f) for f in filas)
    filas = [f + [''] * (n - len(f)) for f in filas]
    if t.get('abarca'):                                          # un encabezado que tapa varias columnas: el .md no lo sabe escribir; va como tabla HTML, que se lee igual
        out = []
        for f, ab in zip(filas, t['abarca']):
            cel = ''
            for c, a in zip(f, ab):
                if a is not None:
                    cel += '<td' + (f' colspan="{a[0]}"' if a[0] > 1 else '') + (f' rowspan="{a[1]}"' if a[1] > 1 else '') + f'>{_html(c)}</td>'
            out.append(f'<tr>{cel}</tr>')
        return '<table>\n' + '\n'.join(out) + '\n</table>'
    linea = lambda f: '| ' + ' | '.join(c or ' ' for c in f) + ' |'
    raya = '|' + ' --- |' * n
    if t.get('titulo') and len(filas) > 1:
        return '\n'.join([linea(filas[0]), raya] + [linea(f) for f in filas[1:]])
    return '\n'.join([linea([''] * n), raya] + [linea(f) for f in filas])


def texto(t):
    """Lo que dice, de corrido, para contar y revisar palabras."""
    return ' ¶ '.join(q['t'] for f in t['filas'] for c in f for q in c)
