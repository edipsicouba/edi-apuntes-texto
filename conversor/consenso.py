"""Lectura por consenso de una página escaneada (31/12/2026, modo «md»).

Cada página se lee varias veces, con dos modelos de Tesseract y a distintos tamaños, y se compara palabra por palabra
en el mismo lugar de la hoja. Las lecturas se equivocan en palabras distintas, así que casi siempre alcanza con votar:
gana lo que leyeron más, y entre dos parecidas gana la que existe. Lo que ninguna lectura resuelve queda contado como
palabra dudosa: ese número dice si la página se lee perfecto."""
import collections
import gzip
import json
import os
import re
import subprocess

from . import sentido

L = "A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÂÃÇÈÊËÌÎÏÒÔÕÖÙÛŸŒÆÄàâãçèêëìîïòôõöùûÿœæäßåøºª"
NUC = re.compile(rf"^[^\w{L}]*(.*?)[^\w{L}]*$", re.S)
DATOS = os.environ.get('TESSDATA_EDI', '')
# (modelo, puntos por pulgada, opciones)
LECTURAS = [('fino', 220, []), ('rapido', 400, []), ('fino', 300, ['-c', 'thresholding_method=2'])]


def leer(png, modelo, dpi, extra, idioma='spa', psm='3'):
    """Palabras de una imagen: [x0, y0, x1, y1 (en puntos), texto, confianza, renglón]."""
    l = {'rapido': idioma, 'fino': idioma + '_fino'}[modelo]
    if modelo == 'fino' and not os.path.exists(os.path.join(DATOS, l + '.traineddata')):
        l = idioma
    r = subprocess.run(['tesseract', png, '-', '-l', l] + (['--tessdata-dir', DATOS] if DATOS else []) +
                       ['--psm', psm, '--dpi', str(dpi)] + extra + ['tsv'], capture_output=True, text=True, timeout=300)
    k, out = 72 / dpi, []
    for f in r.stdout.splitlines()[1:]:
        f = f.split('\t')
        if len(f) < 12 or f[0] != '5' or not f[11].strip():
            continue
        x, y, w, h = (int(v) for v in f[6:10])
        t = f[11].strip().replace('ﬁ', 'fi').replace('ﬂ', 'fl')
        out.append([x * k, y * k, (x + w) * k, (y + h) * k, t, max(0.0, float(f[10])), (int(f[2]), int(f[3]), int(f[4]))])
    return out


def renglones(ws):
    """Palabras → renglones en el orden de la lectura: [{'w': [...], x0, y0, x1, y1, 'b': bloque}]."""
    d, o = {}, []
    for w in ws:
        if w[6] not in d:
            d[w[6]] = []
            o.append(w[6])
        d[w[6]].append(w)
    out = []
    for k in o:
        v = sorted(d[k], key=lambda w: w[0])
        out.append(dict(w=v, x0=min(w[0] for w in v), y0=min(w[1] for w in v), x1=max(w[2] for w in v), y1=max(w[3] for w in v), b=k[:2]))
    return out


def nucleo(t):
    return ' '.join(x for x in (NUC.match(p).group(1) for p in t.split()) if x)


class Voto:
    """Reglas para elegir entre lecturas. «P» es la lista de palabras que existen."""

    def __init__(self, P, X=None):
        self.P, self.X = P, X
        self.cache = {}
        self.arreglos = 0
        self.pide = 0                                            # lugares donde haría falta otra lectura para decidir

    def conocida(self, w):
        return self.X.existe(w) if self.X else self.P.conocida(w)

    def arreglar(self, cs):
        """Cada lectura con sus palabras arregladas (solo lo que no deja dudas) antes de votar."""
        if not self.X:
            return cs
        firme = len({t for t, _, _ in cs}) == 1 and min(c for _, c, _ in cs) > 80
        out = []
        for t, c, p in cs:
            v = [self.X.ficha(x, firme) for x in t.split()]
            out.append((' '.join(a for a, _ in v), c - (6 if any(b for _, b in v) else 0), p))
        return out

    def existe(self, s):
        """1 si todas las palabras existen; 0 si alguna no; -1 si trae basura (letras y números mezclados, signos)."""
        r = self.cache.get(s)
        if r is None:
            r = 1
            ps = re.split(r"[\s\-–—/]+", s)
            for p in ps:
                if not p or p.isdigit():
                    continue
                if re.fullmatch(rf"[{L}]{{2,}}[.,:;]+[{L}]{{2,}}", p):
                    if any(not self.conocida(q) for q in re.split(r'[.,:;]+', p)):
                        r = min(r, 0)
                    continue
                if re.fullmatch(rf"[{L}]+(?:['’][{L}]+)?", p):
                    if len(p) == 1:
                        if p.lower() not in 'aeouyñ' and not p.isupper():
                            r = min(r, 0)
                    elif not self.conocida(p):
                        r = min(r, 0)
                elif re.fullmatch(rf"\d+(?:[.,:°ºª]\d*)*|\(?\d+\)?|[{L}]\)|\d+[ºª°]|[{L}](?:\.[{L}])+\.?", p):
                    continue
                else:
                    r = -1
            self.cache[s] = r
        return r

    def elegir(self, cs, ant, sig):
        """cs: [(texto, confianza, peso)] de las lecturas que vieron algo ahí; ant y sig: vecinas ya elegidas o probables.
        Devuelve (texto, dudosa)."""
        antes = [t for t, _, _ in cs]
        cs = self.arreglar(cs)
        g = collections.OrderedDict()
        for t, c, p in cs:
            n = nucleo(t)
            a = g.setdefault(n, dict(v=0, p=0.0, t=collections.Counter()))
            a['v'] += 1
            a['p'] += p * (.55 + .45 * c / 100)
            a['t'][t] += 1 + c / 1000
        if len(g) == 1:
            n, a = next(iter(g.items()))
            t = a['t'].most_common(1)[0][0]
            self.arreglos += t not in antes
            return t, (n != '' and a['v'] == 1 and self.existe(n) < 1)
        _, imp = sentido.pares()
        pts = {}
        for n, a in g.items():
            e = self.existe(n) if n else 0
            s = a['p'] + (1.15 if e == 1 and n else 0) - (.7 if e == -1 else 0) - (.35 if not n else 0)
            if e == 1 and n and self.X:                          # entre dos que existen pesa un poco cuál se usa más
                s += .13 * min(self.X.z.get(q, 2.0) for q in re.split(r"[^\w]+", n.lower()) if q)
            x = n.lower().split()
            if x:
                if ant and (ant, x[0]) in imp:
                    s -= .8
                if sig and (x[-1], sig) in imp:
                    s -= .8
                if any((u, v) in imp for u, v in zip(x, x[1:])):
                    s -= 1.0
            pts[n] = s
        o = sorted(g, key=lambda n: -pts[n])
        n, a = o[0], g[o[0]]
        tot = sum(b['v'] for b in g.values())
        conf = {k: max((c for t, c, _ in cs if nucleo(t) == k), default=0) for k in g}
        dud = False
        if n and re.search(rf"[{L}]", n) and '@' not in n:
            if self.existe(n) < 1:                               # no existe: la tienen que haber visto igual dos lecturas
                dud = a['v'] < 2 and not (conf[n] >= 90 and n[:1].isupper()) or a['v'] * 2 < tot
            else:                                                # existe: hay duda si otra que también existe junta los mismos votos
                for m in o[1:]:
                    if m.lower().translate(ACENTOS) == n.lower().translate(ACENTOS):
                        continue
                    if self.X and ' ' not in m + n and self.X.z.get(n.lower(), 0) - self.X.z.get(m.lower(), 0) >= 1.5:
                        continue
                    if self.existe(m) == 1 and re.search(rf"[{L}]", m) and g[m]['v'] >= a['v'] and m.lower() not in n.lower():
                        self.pide += 1
                        if conf[m] > conf[n] - 6 and pts[n] - pts[m] < .5:
                            dud = True
        elif not n:                                              # gana «no hay nada», pero alguna vio una palabra con seguridad
            dud = any(self.existe(k) == 1 and len(k) > 3 and conf[k] >= 85 for k in g if k)
        t = a['t'].most_common(1)[0][0]
        self.arreglos += t not in antes
        return t, dud


def _sol(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _por_columnas(rs):
    """Los mismos renglones, partidos donde hay un blanco grande y ordenados columna por columna."""
    tr = []
    for r in rs:
        al, act = max(1, r['y1'] - r['y0']), None
        for w in r['w']:
            if act and w[0] - act['x1'] < 1.8 * al:
                act['w'].append(w)
                act['x1'], act['y0'], act['y1'] = max(act['x1'], w[2]), min(act['y0'], w[1]), max(act['y1'], w[3])
            else:
                act = dict(w=[w], x0=w[0], y0=w[1], x1=w[2], y1=w[3], b=r['b'])
                tr.append(act)
    for t in tr:
        t['t'] = ' '.join(w[4] for w in t['w'])
    out = []
    for i, g in enumerate(sentido.ordenar(tr)):
        for r in g:
            r = dict(r)
            r['b'] = (i, r['b'][0], r['b'][1])
            out.append(r)
    return out


def _saltos(rs):
    """Renglones que en el orden de la lectura vienen después de otro que está más abajo en la misma columna."""
    n = 0
    for a, b in zip(rs, rs[1:]):
        al = max(1, min(a['y1'] - a['y0'], b['y1'] - b['y0']))
        if _sol(a['x0'], a['x1'], b['x0'], b['x1']) > .5 * min(a['x1'] - a['x0'], b['x1'] - b['x0']) and b['y0'] < a['y0'] - .6 * al:
            n += 1
    return n


def _base(lecturas, V):
    """Qué lectura manda en el orden de los renglones, tal cual o por columnas: la que tiene más palabras que existen y
    menos saltos sin sentido. Devuelve (número de lectura, renglones)."""
    mejor = None
    for j, ws in enumerate(lecturas):
        if not ws:
            continue
        ok = sum(1 for w in ws if len(w[4]) > 2 and V.existe(nucleo(w[4])) == 1)
        rs = renglones(ws)
        d = sentido.desorden(' '.join(w[4] for r in rs for w in r['w'])) + _saltos(rs)
        if d:
            r2 = _por_columnas(rs)
            d2 = sentido.desorden(' '.join(w[4] for r in r2 for w in r['w'])) + _saltos(r2)
            if d2 < d:
                rs, d = r2, d2
        p = ok - 5 * d
        if mejor is None or p > mejor[0] * 1.004 + 2:
            mejor = (p, j, rs)
    return mejor[1:] if mejor else (0, [])


def _faltantes(base, sueltas, V):
    """Renglones que la lectura base no vio y al menos otras dos sí: se agregan en su lugar."""
    por = {}
    for k, w in sueltas:
        por.setdefault((k, w[6]), []).append(w)
    hechos = []
    for (k, _), v in sorted(por.items(), key=lambda x: -len(x[1])):
        y0, y1, x0, x1 = min(w[1] for w in v), max(w[3] for w in v), min(w[0] for w in v), max(w[2] for w in v)
        if sum(1 for w in v if V.existe(nucleo(w[4])) == 1 and len(nucleo(w[4])) > 2) < max(2, .5 * len(v)):
            continue
        if any(_sol(y0, y1, a[0], a[1]) > .5 * (y1 - y0) and _sol(x0, x1, a[2], a[3]) > 0 for a in hechos):
            continue
        o = [[] for _ in base[0]['o']] if base else None
        if o is None:
            return
        for j, w in sueltas:
            if _sol(w[1], w[3], y0, y1) > .5 * min(w[3] - w[1], y1 - y0) and _sol(w[0], w[2], x0 - 3, x1 + 3) > 0:
                o[j].append(w)
        if sum(1 for u in o if u) < 2:
            continue
        hechos.append((y0, y1, x0, x1))
        arriba = [i for i, r in enumerate(base) if r['y1'] <= y0 + .5 * (y1 - y0) and _sol(r['x0'], r['x1'], x0, x1) > 0]
        i = max(arriba, key=lambda i: base[i]['y1']) + 1 if arriba else 0
        b = base[i - 1]['b'] if i else (base[0]['b'] if base else (0, 0))
        base.insert(i, dict(w=v, x0=x0, y0=y0, x1=x1, y1=y1, b=b, o=o))


def votar(lecturas, P, pesos=None, X=None):
    """lecturas: listas de palabras (la primera manda en el orden de los renglones). Devuelve (renglones, dudosas, palabras):
    cada renglón es {'t', x0, y0, x1, y1, 'b', 'd' (dudosas)}."""
    V = Voto(P, X)
    pesos = list(pesos or [1.0] * len(lecturas))
    lecturas = list(lecturas)
    i, base = _base(lecturas, V)
    if i:
        lecturas.insert(0, lecturas.pop(i))
        pesos.insert(0, pesos.pop(i))
    for r in base:
        r['o'] = [r['w']] + [[] for _ in lecturas[1:]]
    # a qué renglón de la base cae cada palabra de las otras lecturas: el de centro más cercano, y si hay dos cerca, el que
    # eligió la mayoría de las palabras de su mismo renglón (el subrayado agranda las cajas y confunde renglones vecinos)
    med = lambda v: sorted(v)[len(v) // 2]
    for r in base:
        r['cy'], r['al'] = med([(w[1] + w[3]) / 2 for w in r['w']]), max(1, med([w[3] - w[1] for w in r['w']]))
    ys = sorted(range(len(base)), key=lambda i: base[i]['cy'])
    sueltas = []
    for k, ws in enumerate(lecturas[1:], 1):
        grupos = {}
        for w in ws:
            grupos.setdefault(w[6], []).append(w)
        for v in grupos.values():
            cand = []
            hm = max(1, med([w[3] - w[1] for w in v]))
            for w in v:
                cw, c = (w[1] + w[3]) / 2, {}
                for i in ys:
                    r = base[i]
                    tope = .75 * max(r['al'], hm)
                    if r['cy'] < cw - tope:
                        continue
                    if r['cy'] > cw + tope:
                        break
                    h = _sol(w[0], w[2], r['x0'], r['x1'])
                    if h < -2.2 * r['al']:
                        continue
                    c[i] = abs(cw - r['cy']) / r['al'] + (0 if h > 0 else -h / (4 * r['al']))
                cand.append(c)
            moda = collections.Counter(min(c, key=c.get) for c in cand if c)
            for w, c in zip(v, cand):
                if not c:
                    sueltas.append((k, w))
                    continue
                i = max(c, key=lambda j: (moda[j] - 1.5 * c[j], -c[j])) if len(c) > 1 else next(iter(c))
                base[i]['o'][k].append(w)
    _faltantes(base, sueltas, V)
    out, dud, n = [], 0, 0
    for r in base:
        vieron = [k for k, v in enumerate(r['o']) if v]
        if len(vieron) == 1 and len(lecturas) > 2:               # lo vio una sola lectura: rayas, sellos, letra manuscrita
            v = r['o'][vieron[0]]
            b = sum(1 for w in v if V.existe(nucleo(w[4])) == 1 and len(nucleo(w[4])) > 2)
            if b < .6 * len(v) or sum(w[5] for w in v) / len(v) < 60:
                continue
        cel = []                                                 # celdas: lo que cada lectura vio en el mismo tramo del renglón
        todas = sorted((w[0], w[2], k, w) for k, v in enumerate(r['o']) for w in v)
        for x0, x1, k, w in todas:
            if cel:
                c = cel[-1]
                s = _sol(x0, x1, c['x0'], c['x1'])
                # ¿pisa a una palabra de otra lectura de esta celda?
                toca = any(j != k and _sol(x0, x1, u[0], u[2]) > .34 * min(x1 - x0, u[2] - u[0]) for j, v in c['v'].items() for u in v)
                if toca and s > 0:
                    c['v'].setdefault(k, []).append(w)
                    c['x1'] = max(c['x1'], x1)
                    continue
            cel.append(dict(x0=x0, x1=x1, v={k: [w]}))
        prob = []
        for c in cel:
            cs = [(' '.join(w[4] for w in c['v'][k]), sum(w[5] for w in c['v'][k]) / len(c['v'][k]), pesos[k]) if k in c['v'] else ('', 60.0, pesos[k])
                  for k in vieron]
            prob.append(cs)
        rap = []
        for cs in prob:
            m = collections.Counter(nucleo(t) for t, _, _ in cs).most_common(1)[0][0]
            rap.append(m.lower().split())
        sal, lug, ds, ant = [], [], 0, ''
        for i, cs in enumerate(prob):
            sig = rap[i + 1][0] if i + 1 < len(rap) and rap[i + 1] else ''
            t, d = V.elegir(cs, ant, sig)
            if t:
                sal.append(t)
                lug.append((cel[i]['x0'], cel[i]['x1'], t))
                q = nucleo(t).lower().split()
                ant = q[-1] if q and not re.search(r'[.,;:!?)»”"]$', t) else ''
                n += len(q)
            ds += d
        buenas = sum(1 for x in sal if len(nucleo(x)) > 2 and V.existe(nucleo(x)) == 1)
        cf = [c for cs in prob for t, c, _ in cs if t]
        if buenas < 2 and (not cf or sum(cf) / len(cf) < 72):
            lug = [x for x in lug if V.existe(nucleo(x[2])) == 1 and len(nucleo(x[2])) > 3] if buenas else []
            sal, ds = [x[2] for x in lug], 0
        t = ' '.join(sal)
        if t:
            out.append(dict(t=t, x0=r['x0'], y0=r['y0'], x1=r['x1'], y1=r['y1'], b=r['b'], d=ds, c=r['y1'] - r['y0'], n=False, l=lug))
            dud += ds
    return out, dud, n, V.arreglos, V.pide


def en_bloques(rs):
    out, ult = [], None
    for r in rs:
        if r['b'] != ult:
            out.append([])
            ult = r['b']
        out[-1].append(r)
    return out


# ---------------------------------------------------------------- arreglos que no dejan dudas
CONF = [('rn', 'm'), ('m', 'rn'), ('in', 'm'), ('ni', 'm'), ('cl', 'd'), ('d', 'cl'), ('li', 'h'), ('h', 'li'), ('b', 'h'), ('h', 'b'),
        ('c', 'e'), ('e', 'c'), ('o', 'e'), ('e', 'o'), ('c', 'o'), ('o', 'c'), ('l', 'i'), ('i', 'l'), ('l', 't'), ('t', 'l'), ('f', 't'),
        ('t', 'f'), ('i', 'j'), ('j', 'i'), ('u', 'n'), ('n', 'u'), ('v', 'y'), ('y', 'v'), ('g', 'q'), ('q', 'g'), ('h', 'fi'), ('n', 'fi'),
        ('ii', 'n'), ('ii', 'u'), ('r', 'n'), ('n', 'r'), ('a', 'o'), ('o', 'a'), ('s', 'a'), ('í', 'f'), ('f', 'í'), ('i', 'r'), ('r', 'i'),
        ('t', 'i'), ('i', 't'), ('ti', 'u'), ('l', 'f'), ('f', 'l'), ('vv', 'w'), ('nn', 'm'), ('m', 'nn'), ('im', 'un'), ('un', 'im'),
        ('ri', 'n'), ('n', 'ri'), ('tr', 'u'), ('ll', 'u'), ('íl', 'ñ'), ('fl', 'ñ'), ('ff', 'ñ'), ('h', 'fl'), ('1', 'l'), ('1', 'i'), ('0', 'o'),
        ('5', 's'), ('8', 'a'), ('6', 'ó'), ('é', 'e'), ('ç', 'e'), ('u', 'ti'), ('u', 'li'), ('y', 'g'), ('p', 'g'), ('z', 'r'), ('x', 'n')]
CORTAS_SP = set('''a e o y u el la lo los las un una de del al en con por sin su sus se que qué no ni si es son fue más muy ya le les nos
    me mi tu te ha han hay era este esta esto ese esa eso como cuando para pero sobre entre desde hasta todo toda todos todas otro otra
    cada según ser está están'''.split())
ACENTOS = str.maketrans('áéíóúüàèìòùâêîôûäëïö', 'aeiouuaeiouaeiouaeio')


class Lexico:
    """Palabras del castellano con su frecuencia y el vocabulario técnico de los textos digitales, para arreglar lo que no
    deja dudas: una tilde de más por una mota («déseo»), una letra confundida de las típicas («cfectiva»), una raya pegada
    («JOtro») o dos palabras juntas («mediode»). Solo se tocan palabras que no existen."""

    def __init__(self, P):
        import math
        import wordfreq
        self.P = P
        self.z = {w: 9 + math.log10(f) for w, f in wordfreq.get_frequency_dict('es', wordlist='best').items() if f >= 1e-7 and w.isalpha()}
        with gzip.open(os.path.join(os.path.dirname(__file__), 'vocabulario.json.gz'), 'rt', encoding='utf-8') as f:
            self.v = set(json.load(f))
        for w in self.v:
            if self.z.get(w, 0) < 2.6:
                self.z[w] = 2.6
        self.esq = {}
        for w, z in self.z.items():
            if len(w) >= 3 and z >= 2.0 and (z >= 3.2 or P.conocida(w) or w in self.v):
                k = w.translate(ACENTOS)
                if k not in self.esq or z > self.z[self.esq[k]]:
                    self.esq[k] = w
        self.vec = {}
        for k, w in self.esq.items():
            if len(k) >= 8 and self.z[w] >= 2.6:
                for i in range(len(k)):
                    self.vec.setdefault(k[:i] + k[i + 1:], set()).add(k)
        self.cache = {}

    def existe(self, w):
        return self.P.conocida(w) or w.lower() in self.v

    def _forma(self, de, a):
        if de.isupper() and len(de) > 1:
            return a.upper()
        return a[:1].upper() + a[1:] if de[:1].isupper() else a

    def nucleo(self, c, firme=False):
        """Palabra arreglada (o la misma). «firme»: todas las lecturas vieron lo mismo; solo se arregla lo evidente."""
        k = (c, firme)
        if k not in self.cache:
            self.cache[k] = self._nucleo(c, firme)
        return self.cache[k]

    def _nucleo(self, c, firme):
        if len(c) < 3:
            return c
        m = re.match(r'^[JIlTPF1|]([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)$', c)       # una raya del margen pegada a la mayúscula
        if m and self.existe(m.group(1)) and not (c[0] in 'TPF' and len(m.group(1)) < 3):
            return m.group(1)
        if self.existe(c):
            return c
        x = c.lower()
        letras = c.isalpha()
        if letras:
            b = self.esq.get(x.translate(ACENTOS)) or ('ñ' in x and self.esq.get(x.translate(ACENTOS).replace('ñ', 'n')))
            if b:
                return self._forma(c, b)
        if c.isupper() and len(c) <= 5:
            return c
        if not re.fullmatch(rf"[{L}0-9]+", c) or not re.search(r'[a-záéíóúñ]{2}', c):
            return c
        if len(x) >= 5 or not letras:
            best, bz = None, 0
            for a, b in CONF:
                i = x.find(a)
                while i >= 0:
                    y = self.esq.get((x[:i] + b + x[i + len(a):]).translate(ACENTOS))
                    if y and self.z[y] >= (2.6 if len(x) >= 7 else 3.0) and self.z[y] > bz and len(y) >= 4:
                        best, bz = y, self.z[y]
                    i = x.find(a, i + 1)
            if best and (letras is False or len(x) >= 6 or bz >= 4):
                return self._forma(c, best)
        if letras and len(x) >= 5 and not (c[:1].isupper() and len(x) < 8):
            for i in range(1, len(x)):
                a, b = x[:i], x[i:]
                if (a in CORTAS_SP and self.z.get(b, 0) >= 3.6 and len(b) >= 4) or (b in CORTAS_SP and len(b) >= 2 and self.z.get(a, 0) >= 3.6 and len(a) >= 4):
                    return self._forma(c, a) + ' ' + b
        if letras and not firme and len(x) >= 8:
            s = x.translate(ACENTOS)
            cand = set(self.vec.get(s, ()))
            for i in range(len(s)):
                d = s[:i] + s[i + 1:]
                if d in self.esq and self.z[self.esq[d]] >= 2.6:
                    cand.add(d)
                cand |= {q for q in self.vec.get(d, ()) if len(q) == len(s) and sum(u != v for u, v in zip(q, s)) == 1}
            if cand:
                q = max(cand, key=lambda k: self.z[self.esq[k]])
                if q[:len(s) - 2] != s[:len(s) - 2]:                      # si solo cambia el final puede ser otra forma de la palabra
                    return self._forma(c, self.esq[q])
        return c

    def ficha(self, t, firme=False):
        """Una ficha con sus signos: («(déseo,» → «(deseo,», si cambió)."""
        m = re.match(rf"^([^\w]*)(.*?)([^\w]*)$", t, re.S)
        a, c, z = m.groups()
        if not c:
            return t, False
        if '_' in c:                                                     # el subrayado leído como parte de la palabra
            return a + ' '.join(p for p in c.split('_') if p) + z, True
        m = re.fullmatch(rf"([{L}]{{3,}})([.,:;]+)([{L}]{{2,}})", c)      # falta el espacio después del signo
        if m:
            u, v = self.nucleo(m.group(1), firme), self.nucleo(m.group(3), firme)
            if self.existe(u) and self.existe(v):
                return a + u + m.group(2) + ' ' + v + z, True
        d = self.nucleo(c, firme) if re.fullmatch(rf"[{L}0-9]+", c) else c
        return a + d + z, d != c


def tramos(rs):
    """Renglones partidos donde hay un blanco grande (dos columnas leídas como una sola línea)."""
    out = []
    for r in rs:
        al = max(1, r['y1'] - r['y0'])
        act = None
        for x0, x1, t in r['l']:
            if act and x0 - act['x1'] < 1.5 * al:
                act['t'] += ' ' + t
                act['x1'] = max(act['x1'], x1)
            else:
                act = dict(t=t, x0=x0, y0=r['y0'], x1=x1, y1=r['y1'], c=r['c'], n=False)
                out.append(act)
    return out
