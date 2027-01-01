"""Cuadros y columnas (1/1/2027). Lo que en la hoja está en filas y columnas queda como tabla en el .md.

Tres casos: los cuadros con líneas (con_lineas), las columnas sin líneas (renglones seguidos cuyos pedazos caen en los mismos lugares) y un
renglón con una parte a cada lado de la hoja (sin_lineas). Mientras se trabaja el texto, cada tabla es un solo carácter de uso privado, en
el lugar donde va; sus celdas se arman aparte, con las mismas reglas que el resto de la página.

Lo que más cuidado lleva es no tomar por tabla una hoja escrita a dos columnas: ahí el texto sigue de un renglón al otro en cada columna."""
import bisect
import collections
import re

import numpy as np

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

    def celda(self, x, y):
        """(fila, columna) de la celda que tiene ese punto, o None."""
        if not (self.caja[0] - 2 <= x <= self.caja[2] + 2 and self.caja[1] - 2 <= y <= self.caja[3] + 2):
            return None
        j = min(self.nx - 1, max(0, bisect.bisect_right(self.xs, x) - 1))
        i = min(self.ny - 1, max(0, bisect.bisect_right(self.ys, y) - 1))
        return self.lugar[self.de[i * self.nx + j]]


def con_lineas(hor, ver, usadas=()):
    """Los cuadros dibujados de la página, del más chico al más grande. hor: [(x0, x1, y, grosor)]; ver: [(x, y0, y1)]; usadas: las que subrayan."""
    h = [x for x in hor if x[1] - x[0] > 12 and not any(abs(x[2] - u[2]) < .8 and abs(x[0] - u[0]) < 1.5 for u in usadas)]
    v = [x for x in ver if x[2] - x[1] > 6]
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


# ---------------------------------------------------------------- renglones y pedazos
def pedazo(l):
    """Un renglón del PDF, con lo que hace falta para buscar columnas."""
    sp = [s for s in l['spans'] if s['text'].strip()]
    if not sp:
        return None
    m = max(sp, key=lambda s: len(s['text'].strip()))
    return dict(x0=min(s['bbox'][0] for s in sp), x1=max(s['bbox'][2] for s in sp), y=m['origin'][1], z=max(4.0, m['size']), t=''.join(s['text'] for s in sp).strip(), l=l)


def subfilas(celdas):
    """Una fila de un cuadro que solo tiene rayas verticales guarda adentro varias filas: se separan por la altura de los renglones.
    celdas: [[renglón, …] por columna] → [[[renglón, …] por columna], …]."""
    if sum(len(c) >= 3 for c in celdas) < 2:
        return [celdas]
    ps = [[o for o in map(pedazo, c) if o] for c in celdas]
    if any(CARACTER.search(o['t']) for v in ps for o in v):
        return [celdas]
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
        for o in sorted(f['v'], key=lambda o: o['x0']):
            a = segs[-1] if segs else None
            if a and o['x0'] - a['x1'] < 1.8 * max(a['z'], o['z']):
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

    def estado(a, s):                                            # S empieza algo nuevo · C sigue lo de arriba · D no se sabe
        z = max(a['z'], s['z'])
        if s['y'] - a['y'] > 1.3 * paso + 1:
            return 'S'
        tope = lim[s['col']][0] if a['x1'] - a['x0'] < 6 * z else min(lim[s['col']])
        w = (s['x1'] - s['x0']) * (len(s['t'].split(' ')[0]) + 1) / max(1, len(s['t']))
        if a['x1'] + w < tope - .2 * z and not a['t'].endswith('-'):
            return 'S'
        if re.search(r'[A-Za-záéíóúüñ]-$', a['t']) or CUELGA.search(a['t']) or re.match(r'^[a-záéíóúüñ(,;)]', s['t']) and not re.search(r'[.:;!?]$', a['t']):
            return 'C'
        return 'D'
    filas, ant, choques, dobles, dudas = [], [None] * k, 0, 0, 0
    for f in grupo:
        es = [estado(ant[s['col']], s) if ant[s['col']] else 'S' for s in f]
        if len(f) > 1 and filas:
            dobles += 1
            choques += 'C' in es and 'S' in es
        nueva = not filas or 'C' not in es and (f[0]['col'] == 0 or len(f) > 1)
        if nueva:
            if filas:
                dudas += any(e == 'D' and not FIN.search(ant[s['col']]['t']) for e, s in zip(es, f))
            filas.append([[] for _ in cols])
        for s in f:
            filas[-1][s['col']].append(s)
            ant[s['col']] = s
    if _torcidas(grupo):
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
    linea = lambda f: '| ' + ' | '.join(c or ' ' for c in f) + ' |'
    raya = '|' + ' --- |' * n
    if t.get('titulo') and len(filas) > 1:
        return '\n'.join([linea(filas[0]), raya] + [linea(f) for f in filas[1:]])
    return '\n'.join([linea([''] * n), raya] + [linea(f) for f in filas])


def texto(t):
    """Lo que dice, de corrido, para contar y revisar palabras."""
    return ' ¶ '.join(q['t'] for f in t['filas'] for c in f for q in c)
