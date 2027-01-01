"""Lectura por consenso de una página escaneada (31/12/2026, modo «md»).

Cada página se lee varias veces, con dos modelos de Tesseract y a distintos tamaños, y se compara palabra por palabra
en el mismo lugar de la hoja. Las lecturas se equivocan en palabras distintas, así que casi siempre alcanza con votar:
gana lo que leyeron más, y entre dos parecidas gana la que existe. Lo que ninguna lectura resuelve queda contado como
palabra dudosa: ese número dice si la página se lee perfecto."""
import bisect
import collections
import difflib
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
        if h > 2.2 * w and sum(c.isalnum() for c in t) >= 3:     # una palabra de costado, o una raya: no es de este renglón
            continue
        out.append([x * k, y * k, (x + w) * k, (y + h) * k, t, max(0.0, float(f[10])), (int(f[2]), int(f[3]), int(f[4]))])
    return sin_paradas(out)


def sin_paradas(ws):
    """Las palabras, sin las que están escritas de costado en el margen: son altas y les toca la mitad del ancho por letra."""
    v = [w for w in ws if sum(c.isalnum() for c in w[4]) >= 4]
    if len(v) < 12:
        return ws
    ancho = sorted((w[2] - w[0]) / len(w[4]) for w in v)[len(v) // 2]
    alto = sorted(w[3] - w[1] for w in v)[len(v) // 2]
    return [w for w in ws if not (sum(c.isalnum() for c in w[4]) >= 3 and (w[2] - w[0]) / len(w[4]) < .52 * ancho and w[3] - w[1] > 1.1 * alto)]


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


FECHA = re.compile(r'^\W*(?:1[6-9]|20)\d\d[a-k]\W*$')
FECHA5 = re.compile(r'^\W*(?:1[6-9]|20)\d\d\d\W*$')
PARTES = re.compile(rf"^([^\w{L}]*)(.*?)([^\w{L}]*)$", re.S)
PUNTOS = re.compile(r"[.·•…_\-=—]{5,}|(?:[.·•…=—] ?){7,}")


# Tildes de la ortografía de antes, que los libros traen y el diccionario no: «se rió», «ésa», «construído». No se tocan.
VIEJAS = set('''rió lió fió pió guió crió frió ciñó riñó guión truhán ión huí huís fié lié rié crié guié vió dió fué fuí ví dí ésa ésas ése ésos
    ésta éstas éste éstos aquél aquélla aquéllas aquéllos sólo jesuíta jesuítas jesuítico oíd reír'''.split())
UIDO = re.compile(r'\w+uíd[oa]s?')
NUNCA = {'ésto': 'esto', 'éso': 'eso', 'aquéllo': 'aquello'}       # estas no llevaron tilde nunca: es una mota
NOMBRES = '''barbara baron vera millon latin hare angel angeles leon salmon carbon alem parr guardian rie lei implico abarco intentare
    defini citara efectuo actue cubito pharmakon defusion ecrits principe'''.split()        # «Millon», «Hare», «Vera»: apellidos y otros idiomas


class Voto:
    """Reglas para elegir entre lecturas. «P» es la lista de palabras que existen."""

    def __init__(self, P, X=None):
        self.P, self.X = P, X
        self.cache = {}
        self.arreglos = 0
        self.pide = 0                                            # lugares donde haría falta otra lectura para decidir
        self.distintas = 0                                       # palabras que Tesseract y la red leyeron distinto
        self.castellano = True                                   # el renglón que se está leyendo
        self.peso_red = None
        self._fuerte = 1.0

    def conocida(self, w):
        return self.X.existe(w) if self.X else self.P.conocida(w)

    def arreglar(self, cs):
        """Cada lectura con sus palabras arregladas (solo lo que no deja dudas) antes de votar. Lo que dos lecturas vieron igual
        se toca apenas; y una palabra arreglada pesa menos que una que ya estaba bien."""
        if not self.X or not self.castellano:
            return cs
        n = collections.Counter(t for t, _, _ in cs if t)
        out = []
        for t, c, p in cs:
            firme = n[t] >= 2 or len(n) == 1 and c > 80
            v = [self.X.ficha(x, firme) for x in t.split()]
            if any(b for _, b in v):
                r = ' '.join(a for a, _ in v)
                solo_tilde = r.translate(ACENTOS) == t.translate(ACENTOS)
                t, c, p = r, c - (2 if solo_tilde else 6), p * (1.0 if solo_tilde else .6)
            out.append((t, c, p))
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

    def elegir(self, cs, ant, sig, empieza=False, resto=None, sigue=False):
        """cs: [(texto, confianza, peso)] de las lecturas que vieron algo ahí; ant y sig: vecinas ya elegidas o probables;
        empieza: puede ir con mayúscula; resto: el pedazo que quedó en el renglón de arriba («ra» de «ra-zón»); sigue: la
        palabra se corta acá. Devuelve (texto, dudosa)."""
        antes = [t for t, _, _ in cs]
        if any(FECHA5.match(t) for t in antes):                  # «(1908b)», la segunda obra de ese año, leído «(19085)»
            v = [x for x in cs if FECHA.match(x[0])]
            if v:
                return max(v, key=lambda x: (sum(y[0] == x[0] for y in v), x[1]))[0], False
        if any(t[-1:] == '!' for t in antes):                    # «de!»: la ele final tomada por un signo
            cs = [(t[:-1] + 'l', c, p) if t[-1:] == '!' and any(u.rstrip('.,;:)') == t[:-1] + 'l' for u in antes) else (t, c, p) for t, c, p in cs]
            antes = [t for t, _, _ in cs]
        if sum(1 for t in antes if PUNTOS.search(t)) * 2 >= len([t for t in antes if t]) > 0:   # los puntos de un índice
            for t, c, _ in sorted(cs, key=lambda x: -x[1]):
                m = re.match(rf'^([{L}][{L}.,;:]*)\s*[.·•…_\-=]{{4,}}', t)
                if m and self.existe(nucleo(m.group(1))) == 1:
                    return m.group(1) + ' …', False
            return '…', False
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
            t = self._signos(a['t'].most_common(1)[0][0], cs, sigue)
            self.arreglos += t not in antes
            return t, (n != '' and a['v'] == 1 and self.existe(n) < 1)
        _, imp = sentido.pares()
        pts = {}
        largo = max((sum(c.isalnum() for c in n) for n, a in g.items() if n and self.existe(n) == 1 and a['p'] >= .6 * self._fuerte), default=0)
        for n, a in g.items():
            e = self.existe(n) if n else 0
            if n and resto and ' ' not in n:                     # ¿completa la palabra que empezó arriba?
                e = 1 if self.conocida(resto + n) else min(e, 0)
            elif n and sigue:
                e = max(e, 0) if ' ' not in n else e
            s = a['p'] + (1.15 if e == 1 and n else 0) - (.7 if e == -1 else 0) - (.35 if not n else 0)
            if e == 1 and n and self.X:                          # entre dos que existen pesa un poco cuál se usa más
                s += .13 * min(self.X.z.get(q, 2.0) for q in re.split(r"[^\w]+", n.lower()) if q)
            if n and self.peso_red and sum(c.isalnum() for c in n) < .62 * largo:   # perdió un pedazo («para» por «paradójico»)
                s -= 1.0
            if '-' in n and any(m != n and m.replace(' ', '-') == n for m in g):    # «El-tema»: una mota entre dos palabras
                s -= .7
            x = n.lower().split()
            if x and self.castellano:                            # y cuál va mejor con las vecinas
                s += .15 * ((sentido.sigue(ant, x[0]) if ant else 0) + (sentido.sigue(x[-1], sig) if sig else 0))
            if x:
                if ant and (ant, x[0]) in imp:
                    s -= .8
                if sig and (x[-1], sig) in imp:
                    s -= .8
                if any((u, v) in imp for u, v in zip(x, x[1:])):
                    s -= 1.0
            pts[n] = s
        o = sorted(g, key=lambda n: -pts[n])
        if self.X and not resto and not sigue and ' ' not in o[0] and self.X.z.get(o[0].lower(), 0) < 3.3:
            for m in o[1:]:
                if ' ' not in m and self.X.z.get(m.lower(), 0) - self.X.z.get(o[0].lower(), 0) >= 2.2 and self.X.z.get(m.lower(), 0) >= 5 and (
                        difflib.SequenceMatcher(None, m.lower(), o[0].lower()).ratio() >= .5):
                    o.remove(m)
                    o.insert(0, m)
                    break
        if self.peso_red and len(o) > 1:
            o = self._parecidas(o, g, cs, pts, ant, sig)
            if not empieza and o[0][:1] in 'CKMOPSUVWXYZ' and not o[0][1:2].isupper():   # «Y sus»: letras que se dibujan igual; si alguna la vio minúscula
                b = next((m for m in o[1:] if m == o[0][:1].lower() + o[0][1:]), None)
                if b:
                    o = [b] + [m for m in o if m != b]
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
        t = self._signos(a['t'].most_common(1)[0][0], cs, sigue)
        self.arreglos += t not in antes
        return t, dud

    def _signos(self, t, cs, sigue=False):
        """Los signos que van pegados a la palabra, como los vio la red: con fotocopias malas, Tesseract toma motas por puntos y
        confunde puntos con comas cinco veces más (medido con textos conocidos). De Tesseract quedan las comillas curvas y las rayas largas."""
        if not self.peso_red or not nucleo(t) or ' ' in t:
            return t
        r = next((x for x, _, p in cs if p == self.peso_red and x and nucleo(x)), None)
        if r is None or ' ' in r:
            return t
        a, b = PARTES.match(t), PARTES.match(r)
        if self.existe(b.group(2)) == -1 or difflib.SequenceMatcher(None, a.group(2).lower(), b.group(2).lower()).ratio() < .5:
            return t
        out = []
        for x, y in ((a.group(1), b.group(1)), (a.group(3), b.group(3))):
            if x == y:
                out.append(y)
                continue
            u = [w for w in x if w in '“”‘’„«»']                 # la misma comilla, mejor dibujada
            v = [w for w in y if w in '"\'']
            if len(u) == len(v) and u:
                it = iter(u)
                y = ''.join(next(it) if w in '"\'' else w for w in y)
            if not sigue and '-' in y and re.search('[—–]', x):       # la raya larga, que la red dibuja como guion
                y = y.replace('-', re.search('[—–]', x).group(), 1)
            out.append(y)
        return out[0] + a.group(2) + out[1]

    def _parecidas(self, o, g, cs, pts, ant, sig):
        """Confusiones conocidas de cada programa: la red pierde la tilde de la «í» y una de dos letras iguales seguidas («lama»);
        Tesseract lee «m» donde dice «rn» («permitimos» por «permitirnos») y «H» o «M» donde dice «ll» («Hamar»)."""
        c = {}
        for t in {nucleo(t) for t, _, _ in cs} - {''}:
            for a in ('H', 'M', 'l', 'U', 'tl', 'il', 'Il', 'ti', 'll'):
                if t.startswith(a) and self.X and self.X.z.get('ll' + t[len(a):], 0) >= 3.8:
                    c.setdefault('ll' + t[len(a):], set()).add(t)
        for y, v in c.items():
            if len(v) >= 2 and nucleo(o[0]) in v and o[0] != y:
                g.setdefault(y, dict(v=len(v), p=1.0, t=collections.Counter({y: 1})))
                pts.setdefault(y, 0)
                return [y] + [x for x in o if x != y]
        n = o[0]
        if self.existe(n) == 1:
            for t, _, p in cs:
                m = nucleo(t)
                if p == self.peso_red and m != n and 'rn' in m and m.replace('rn', 'm') == n and self.existe(m) == 1:
                    return [m] + [x for x in o if x != m]
        if ' ' in n or not n:
            return o
        ns = n.lower().translate(ACENTOS)
        for m in o[1:]:
            if ' ' in m or not m or self.existe(m) != 1:
                continue
            ms = m.lower().translate(ACENTOS)
            otra = [c for t, c, p in cs if nucleo(t) == m and p != self.peso_red]
            de_red = any(nucleo(t) == n and p == self.peso_red for t, c, p in cs)
            if ms == ns and m.lower() != n.lower() and self.castellano and self.X:
                def vale(w):                                     # quién la vio (la red vale menos), cuánto se usa y qué tiene al lado
                    v = sum((.6 if p == self.peso_red else 1.0) * (.55 + .45 * c / 100) for t, c, p in cs if nucleo(t).lower() == w)
                    return (v + .35 * self.X.z.get(w, 2.0) + .3 * ((sentido.sigue(ant, w) if ant else 0) + (sentido.sigue(w, sig) if sig else 0)) -
                            (2 if self.existe(w) < 1 else 0))
                if vale(m.lower()) > vale(n.lower()):
                    o = [m] + [x for x in o if x != m]
                    n, ns = m, ms
            elif len(m) == len(n) + 1 and de_red and otra and max(otra) >= 55 and re.sub(r'(.)\1', r'\1', ms) == re.sub(r'(.)\1', r'\1', ns):
                o = [m] + [x for x in o if x != m]
                n, ns = m, ms
        return o


def _sol(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def registrar(ws, ref):
    """Corre y estira las palabras de «ws» para que caigan sobre las de «ref». Devuelve (palabras, desvío que queda) o (ws, None)."""
    pos = {}
    for w in ref:
        pos.setdefault(w[4], []).append(w)
    par = []
    for w in ws:
        if len(w[4]) > 3 and w[4] in pos:
            q = min(pos[w[4]], key=lambda q: abs(w[0] - q[0]) + abs(w[1] - q[1]))
            if abs(w[0] - q[0]) + abs(w[1] - q[1]) < 25:
                par.append((w, q))
    if len(par) < 6:
        return ws, None
    med = lambda v: sorted(v)[len(v) // 2]
    dx, dy = med([q[0] - w[0] for w, q in par]), med([q[1] - w[1] for w, q in par])
    par = [(w, q) for w, q in par if abs(q[0] - w[0] - dx) < 9 and abs(q[1] - w[1] - dy) < 9]

    def recta(i):
        import numpy as np
        a = np.array([[w[i], q[i]] for w, q in par], float)
        if len(a) < 12 or np.ptp(a[:, 0]) < 120:
            return 1.0, med([q[i] - w[i] for w, q in par])
        m, b = np.polyfit(a[:, 0], a[:, 1], 1)
        r = np.abs(a[:, 1] - m * a[:, 0] - b)
        a = a[r <= max(1.0, 2.5 * np.median(r))]
        if len(a) >= 10:
            m, b = np.polyfit(a[:, 0], a[:, 1], 1)
        return (m, b) if .97 < m < 1.03 else (1.0, med([q[i] - w[i] for w, q in par]))
    if not par:
        return ws, None
    (ax, bx), (ay, by) = recta(0), recta(1)
    out = [[w[0] * ax + bx, w[1] * ay + by, w[2] * ax + bx, w[3] * ay + by] + list(w[4:]) for w in ws]
    res = med([abs(w[0] * ax + bx - q[0]) + abs(w[1] * ay + by - q[1]) for w, q in par])
    return out, res


def _trozos(rs):
    """Renglones partidos donde hay un blanco grande."""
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
    return tr


def _por_columnas(rs):
    """Los mismos renglones, partidos donde hay un blanco grande y ordenados columna por columna."""
    out = []
    for i, g in enumerate(sentido.ordenar(_trozos(rs))):
        for r in _por_filas(g):                                  # adentro de cada columna, los pedazos de un renglón van juntos
            r['b'] = (i, r['b'][1])
            out.append(r)
    return out


def _por_filas(rs):
    """Los mismos renglones, leídos de margen a margen: para cuando una raya del escaneo parte la hoja en dos falsas columnas."""
    med = lambda v: sorted(v)[len(v) // 2]
    tr = [dict(r) for r in rs]
    for t in tr:
        t['cy'], t['al'] = med([(w[1] + w[3]) / 2 for w in t['w']]), max(1, med([w[3] - w[1] for w in t['w']]))
    filas = []
    for t in sorted(tr, key=lambda t: t['cy']):
        for f in filas[-4:]:
            if abs(f['cy'] - t['cy']) < .5 * min(f['al'], t['al']) and all(_sol(t['x0'], t['x1'], q[0], q[1]) < .3 * min(t['x1'] - t['x0'], q[1] - q[0]) for q in f['q']):
                f['w'] += t['w']
                f['q'].append((t['x0'], t['x1']))
                f['x0'], f['x1'], f['y0'], f['y1'] = min(f['x0'], t['x0']), max(f['x1'], t['x1']), min(f['y0'], t['y0']), max(f['y1'], t['y1'])
                break
        else:
            filas.append(dict(w=list(t['w']), q=[(t['x0'], t['x1'])], x0=t['x0'], x1=t['x1'], y0=t['y0'], y1=t['y1'], cy=t['cy'], al=t['al']))
    out, b = [], 0
    for i, f in enumerate(filas):
        if i and f['cy'] - filas[i - 1]['cy'] > 2.1 * med([q['al'] for q in filas]):
            b += 1
        out.append(dict(w=sorted(f['w'], key=lambda w: w[0]), x0=f['x0'], y0=f['y0'], x1=f['x1'], y1=f['y1'], b=('f', b)))
    return out


def _saltos(rs):
    """Renglones que en el orden de la lectura vienen después de otro que está más abajo en la misma columna."""
    n = 0
    for a, b in zip(rs, rs[1:]):
        al = max(1, min(a['y1'] - a['y0'], b['y1'] - b['y0']))
        if _sol(a['x0'], a['x1'], b['x0'], b['x1']) > .5 * min(a['x1'] - a['x0'], b['x1'] - b['x0']) and b['y0'] < a['y0'] - .6 * al:
            n += 1
    return n


def _base(lecturas, V, red=None):
    """Qué lectura manda en el orden de los renglones, y si va tal cual, por columnas o de margen a margen: la que tiene más
    palabras que existen y en la que los renglones se siguen mejor. La de la red neuronal lleva ventaja: encuentra mejor los
    renglones torcidos, doblados o sucios. Devuelve (número de lectura, renglones)."""
    mejor = None
    for j, ws in enumerate(lecturas):
        if not ws:
            continue
        ok = sum(1 for w in ws if len(w[4]) > 2 and V.existe(nucleo(w[4])) == 1)
        rs = renglones(ws)
        for k, cand in enumerate((rs, _por_columnas(rs), _por_filas(rs))):
            t = ' '.join(w[4] for r in cand for w in r['w'])
            p = ok + .8 * sentido.fluidez(t)[1] - 2 * sentido.mayusculas(t) - 2 * _saltos(cand) - (0, 1, 3)[k]
            if j == red:
                p += 4 + .1 * ok
            if mejor is None or p > mejor[0] + 1:
                mejor = (p, j, cand)
    return mejor[1:] if mejor else (0, [])


def _eje(ws, al):
    """Por dónde pasa el centro de un renglón: puntos (x, y), suavizados con las palabras vecinas."""
    p = sorted(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[2] - w[0]) for w in ws)
    out = []
    for i, (x, _, _) in enumerate(p):
        v = [q for q in p[max(0, i - 2):i + 3] if abs(q[0] - x) < 9 * al]
        t = sum(q[2] for q in v) or 1
        out.append((sum(q[0] * q[2] for q in v) / t, sum(q[1] * q[2] for q in v) / t))
    return out


def _altura(eje, x):
    """La altura del renglón en «x»; más allá de las puntas, sigue la inclinación del último tramo (hasta un poco)."""
    if len(eje) == 1:
        return eje[0][1]
    i = bisect.bisect(eje, (x, 0))
    i = min(max(i, 1), len(eje) - 1)
    (x0, y0), (x1, y1) = eje[i - 1], eje[i]
    if x1 - x0 < 1:
        return (y0 + y1) / 2
    t = (x - x0) / (x1 - x0)
    return y0 + min(max(t, -1.5), 2.5) * (y1 - y0)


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
        al = max(1, sorted(w[3] - w[1] for w in v)[len(v) // 2])
        base.insert(i, dict(w=v, x0=x0, y0=y0, x1=x1, y1=y1, b=b, o=o, cy=(y0 + y1) / 2, al=al))


def _iguales(a, b, al):
    """¿Dos celdas seguidas, leídas por lecturas distintas, son la misma palabra? Porque el texto se parece o porque se pisan."""
    if b['x0'] - a['x1'] > .9 * al:
        return False
    t = lambda c: {nucleo(' '.join(w[4] for w in v)).lower() for v in c['v'].values()} - {''}
    u, v = t(a), t(b)
    if any(difflib.SequenceMatcher(None, x, y).ratio() >= .6 for x in u for y in v):
        return True
    return _sol(a['x0'], a['x1'], b['x0'], b['x1']) > .25 * min(a['x1'] - a['x0'], b['x1'] - b['x0'])


def _cero(t, ant, empieza):
    """Un cero suelto entre palabras es la «o»."""
    return ('O' if empieza else 'o') if t == '0' and (ant and not ant.isdigit() or empieza) else t


def _mancha(c, V, firme):
    """Una celda que la red neuronal no vio: ¿es suciedad de la hoja? Vale como palabra si existe, tiene al menos tres letras y
    la vio una lectura firme con seguridad, o dos de las otras."""
    v = {k: (nucleo(' '.join(w[4] for w in ws)), sum(w[5] for w in ws) / len(ws)) for k, ws in c['v'].items()}
    if any(firme[k] and re.fullmatch(r'\d{1,4}', n) and cf >= 75 for k, (n, cf) in v.items()):
        return False                                             # números de página y llamadas al pie
    buenas = [(k, cf) for k, (n, cf) in v.items() if len(n) >= 3 and V.existe(n) == 1]
    return not (any(firme[k] and cf >= 60 for k, cf in buenas) or len(buenas) >= 2)


def votar(lecturas, P, pesos=None, X=None, red=None, firmes=2):
    """lecturas: listas de palabras (la primera manda en el orden de los renglones). Devuelve (renglones, dudosas, palabras):
    cada renglón es {'t', x0, y0, x1, y1, 'b', 'd' (dudosas)}. «red»: cuál es la de la red neuronal, si está; entonces las
    primeras «firmes» deciden qué hay en la hoja, y las que siguen solo ayudan a elegir."""
    V = Voto(P, X)
    pesos = list(pesos or [1.0] * len(lecturas))
    lecturas = list(lecturas)
    firme = [red is None or k < firmes for k in range(len(lecturas))]
    es_red = [k == red for k in range(len(lecturas))]
    i, base = _base([l if f else [] for l, f in zip(lecturas, firme)], V, red)
    if i:
        for v in (lecturas, pesos, firme, es_red):
            v.insert(0, v.pop(i))
    red = es_red.index(True) if True in es_red else None
    V.peso_red = pesos[red] if red is not None else None
    V._fuerte = max(pesos)
    otro = next((k for k, f in enumerate(firme) if f and k != red), None)
    for r in base:
        r['o'] = [r['w']] + [[] for _ in lecturas[1:]]
    # a qué renglón de la base cae cada palabra de las otras lecturas: el de centro más cercano a esa altura de la hoja (los
    # renglones pueden venir torcidos o doblados), y si hay dos cerca, el que eligió la mayoría de las palabras de su mismo
    # renglón (el subrayado agranda las cajas y confunde renglones vecinos)
    med = lambda v: sorted(v)[len(v) // 2]
    for r in base:
        r['cy'], r['al'] = med([(w[1] + w[3]) / 2 for w in r['w']]), max(1, med([w[3] - w[1] for w in r['w']]))
        r['eje'] = _eje(r['w'], r['al'])
        r['ymin'], r['ymax'] = min(y for _, y in r['eje']), max(y for _, y in r['eje'])
    sueltas = []
    for k, ws in enumerate(lecturas[1:], 1):
        grupos = {}
        for w in ws:
            grupos.setdefault(w[6], []).append(w)
        for v in grupos.values():
            cand = []
            hm = max(1, med([w[3] - w[1] for w in v]))
            for w in v:
                cw, xw, c = (w[1] + w[3]) / 2, (w[0] + w[2]) / 2, {}
                for i, r in enumerate(base):
                    tope = .75 * max(r['al'], hm)
                    if not r['ymin'] - 2 * tope < cw < r['ymax'] + 2 * tope:
                        continue
                    h = _sol(w[0], w[2], r['x0'], r['x1'])
                    if h < -2.2 * r['al']:
                        continue
                    dy = abs(cw - _altura(r['eje'], xw))
                    if dy <= tope:
                        c[i] = dy / r['al'] + (0 if h > 0 else 9 - h / (4 * r['al']))
                if c and min(c.values()) < 9:                    # si pisa algún renglón, los que están al costado no cuentan
                    c = {i: v for i, v in c.items() if v < 9}
                cand.append(c)
            moda = collections.Counter(min(c, key=c.get) for c in cand if c)
            for w, c in zip(v, cand):
                if not c:
                    sueltas.append((k, w))
                    continue
                o = sorted(c, key=c.get)
                if len(o) > 1 and c[o[1]] - c[o[0]] < .3:
                    o = sorted(c, key=lambda j: (-(moda[j] - 1.5 * c[j]), c[j]))
                base[o[0]]['o'][k].append(w)
    _faltantes(base, sueltas, V)
    out, dud, n, cast, corte, fin = [], 0, 0, True, '', True
    for r in base:
        vieron = [k for k, v in enumerate(r['o']) if v]
        if len(vieron) == 1 and (len(lecturas) > 2 or red is not None) and vieron[0] != red:   # lo vio una sola lectura: rayas, sellos, letra manuscrita
            v = r['o'][vieron[0]]
            b = sum(1 for w in v if V.existe(nucleo(w[4])) == 1 and len(nucleo(w[4])) > 2)
            if b < .6 * len(v) or sum(w[5] for w in v) / len(v) < 60:
                continue
        cel = []                                                 # celdas: lo que cada lectura vio en el mismo tramo del renglón
        ref = r['o'][0] or max(r['o'], key=len)
        corr = []
        for v in r['o']:
            ds = sorted(q[0] - w[0] for w in v for q in ref if q[4] == w[4] and abs(q[0] - w[0]) < 1.2 * r['al']) if v and v is not ref else []
            corr.append(ds[len(ds) // 2] if len(ds) >= 2 else 0.0)
        todas = sorted((w[0] + corr[k], w[2] + corr[k], k, w) for k, v in enumerate(r['o']) for w in v)
        for x0, x1, k, w in todas:
            if cel:
                c = cel[-1]
                s = _sol(x0, x1, c['x0'], c['x1'])
                # ¿pisa a una palabra de otra lectura de esta celda?
                toca = any(j != k and _sol(x0, x1, u[0] + corr[j], u[2] + corr[j]) > .34 * min(x1 - x0, u[2] - u[0]) for j, v in c['v'].items() for u in v)
                if toca and s > 0:
                    c['v'].setdefault(k, []).append(w)
                    c['x1'] = max(c['x1'], x1)
                    continue
            cel.append(dict(x0=x0, x1=x1, v={k: [w]}))
        i = 0
        while i + 1 < len(cel):                                  # la misma palabra, corrida, vista por lecturas distintas
            a, b = cel[i], cel[i + 1]
            if not set(a['v']) & set(b['v']) and _iguales(a, b, r['al']):
                a['v'].update(b['v'])
                a['x0'], a['x1'] = min(a['x0'], b['x0']), max(a['x1'], b['x1'])
                del cel[i + 1]
                continue
            i += 1
        prob = []
        if red is not None and red in vieron:                    # manchitas que Tesseract toma por letras y la red no vio
            cel = [c for c in cel if red in c['v'] or not _mancha(c, V, firme)]
        for c in cel:
            cs = [(' '.join(w[4] for w in c['v'][k]), sum(w[5] for w in c['v'][k]) / len(c['v'][k]), pesos[k]) if k in c['v'] else ('', 60.0, pesos[k])
                  for k in vieron]
            prob.append(cs)
        rap = []
        for cs in prob:
            m = collections.Counter(nucleo(t) for t, _, _ in cs).most_common(1)[0][0]
            rap.append(m.lower().split())
        cast = sentido.en_castellano([w for m in rap for w in m], cast)
        if red is not None and red in vieron and otro in vieron:
            for c in cel:
                u, v = (nucleo(' '.join(w[4] for w in c['v'].get(k, ()))).lower() for k in (red, otro))
                V.distintas += u != v
        difieren = []
        if red is not None and red in vieron and otro in vieron:
            difieren = [nucleo(' '.join(w[4] for w in c['v'].get(red, ()))).lower() != nucleo(' '.join(w[4] for w in c['v'].get(otro, ()))).lower() for c in cel]
        sal, lug, ds, ant, empieza = [], [], 0, '', fin
        for i, cs in enumerate(prob):
            sig = rap[i + 1][0] if i + 1 < len(rap) and rap[i + 1] else ''
            # el pedazo de una palabra cortada al final del renglón no se arregla: se mira cuando está entera
            sigue = i == len(prob) - 1 and sum(t.endswith(('-', '¬')) for t, _, _ in cs) * 2 >= len(cs)
            V.castellano = cast and not sigue and not (corte and i == 0)
            t, d = V.elegir([(_cero(t, ant, empieza), c, p) for t, c, p in cs], ant, sig, empieza, corte if i == 0 else None, sigue)
            if t:
                sal.append(t)
                como = dict(cs=[(_cero(u, ant, empieza), c, p) for u, c, p in cs], ant=ant, sig=sig, empieza=empieza, resto=corte if i == 0 else None,
                            sigue=sigue, cast=V.castellano, dud=bool(d))      # por si hay que volver a votarla (tercero.py)
                lug.append((cel[i]['x0'], cel[i]['x1'], t, bool(d or difieren and difieren[i]), como))
                q = nucleo(t).lower().split()
                ant = q[-1] if q and not re.search(r'[.,;:!?)»”"]$', t) else ''
                empieza = bool(re.search(r'[.:!?…"“«”»(\-–—]$', t)) or not q
                n += len(q)
            ds += d
        buenas = sum(1 for x in sal if len(nucleo(x)) > 2 and V.existe(nucleo(x)) == 1)
        cf = [c for cs in prob for (t, c, _), k in zip(cs, vieron) if t and firme[k]]      # las lecturas de ayuda, a otro tamaño, suelen venir con confianza cero
        # «xionistas.», el final de «cone-»: un renglón de un solo pedazo, que no está en el diccionario; o lo que dos lecturas vieron igual
        igual = lambda x: len(nucleo(x[2])) > 2 and sum(nucleo(u).lower() == nucleo(x[2]).lower() for u, _, _ in x[4]['cs']) >= 2
        sirve = lug and (corte and V.conocida(corte + nucleo(lug[0][2])) or sum(map(igual, lug)) > .6 * len(lug))
        if buenas < 2 and (not cf or sum(cf) / len(cf) < 72) and not sirve:
            iguales = lambda x: nucleo(x[2]) and sum(nucleo(u).lower() == nucleo(x[2]).lower() for u, _, _ in x[4]['cs']) >= 2      # «EN CONTEXTO», «J. Vallejo»
            lug = [x for x in lug if V.existe(nucleo(x[2])) == 1 and len(nucleo(x[2])) > 3 or iguales(x)] if buenas else []
            sal, ds = [x[2] for x in lug], 0
        if r['b'][1:2] == (9,):                                  # en el margen: lo que no se entiende es una anotación a mano
            q = [nucleo(x) for x in sal if len(nucleo(x)) > 1]
            if sum(1 for x in q if V.existe(x) == 1) < max(1, .7 * len(q)):
                sal, ds = [], 0
        t = ' '.join(sal)
        if t:
            m = re.search(rf'([{L}]+)-$', t)
            corte, fin = m.group(1) if m else '', bool(re.search(r'[.:!?…»”")]$', t))
            out.append(dict(t=t, x0=r['x0'], y0=r['y0'], x1=r['x1'], y1=r['y1'], b=r['b'], d=ds, c=r['y1'] - r['y0'], n=False, l=lug,
                            eje=r.get('eje') or [(r['x0'], (r['y0'] + r['y1']) / 2), (r['x1'], (r['y0'] + r['y1']) / 2)], id=r['w'][0][6] if r['w'] else None))
            dud += ds
    return out, dud, n, V.arreglos, V.pide, V.distintas, V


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
        with gzip.open(os.path.join(os.path.dirname(__file__), 'tildes.json.gz'), 'rt', encoding='utf-8') as f:
            self.til = json.load(f)                                      # palabras que en los textos digitales van siempre con tilde
        self.til.update(titulo='título')
        for w in NOMBRES:
            self.til.pop(w, None)
        self.dic = {}
        self.vec = {}
        for k, w in self.esq.items():
            if len(k) >= 8 and self.z[w] >= 2.6:
                for i in range(len(k)):
                    self.vec.setdefault(k[:i] + k[i + 1:], set()).add(k)
        self.cache = {}

    def existe(self, w):
        return self.P.conocida(w) or w.lower() in self.v

    def es(self, w):
        """¿Está en el diccionario de castellano?"""
        r = self.dic.get(w)
        if r is None:
            try:
                r = self.P.dic.dic[0][1].lookup(w)
            except Exception:
                r = True
            self.dic[w] = r
        return r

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
        if c.lower() in VIEJAS or UIDO.fullmatch(c.lower()):
            return c
        if c.lower() in NUNCA:
            return self._forma(c, NUNCA[c.lower()])
        if re.search(r'[a-záéíóúñ]I(?=[a-záéíóúñ]|$)', c):               # «VictorIa»
            for q in 'il':
                d = re.sub(r'(?<=[a-záéíóúñ])I(?=[a-záéíóúñ]|$)', q, c)
                if self.existe(d):
                    return d
        m = re.match(r'^[JIlTPF1|]([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)$', c)       # una raya del margen pegada a la mayúscula
        if m and self.existe(m.group(1)) and not (c[0] in 'TPF' and len(m.group(1)) < 3):
            return m.group(1)
        x = c.lower()
        if x in self.til and not c.isupper():                            # «psicologia»: solo le falta la tilde
            return self._forma(c, self.til[x])
        if c.isalpha() and len(x) >= 4 and not c.isupper():
            k = x.translate(ACENTOS)
            b = self.esq.get(k)
            if k != x and not self.es(x) and (self.es(k) or b == k):      # «casí»: le sobra
                return self._forma(c, k)
            if k == x and b and b != x and self.z[b] >= 2.6 and c.islower() and not self.es(x) and self.es(b) and self.z.get(x, 0) < self.z[b] - .5:
                return self._forma(c, b)
        if self.existe(c):
            return c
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
                    if a in 'aoes' and b in 'aoes' and i >= len(x) - 2:   # «eugenésica» y «eugenésico»: otra forma, no un error
                        break
                    y = self.esq.get((x[:i] + b + x[i + len(a):]).translate(ACENTOS))
                    if y and self.z[y] >= (2.6 if len(x) >= 7 else 3.0) and self.z[y] > bz and len(y) >= 4:
                        best, bz = y, self.z[y]
                    i = x.find(a, i + 1)
            if best and (letras is False or len(x) >= 6 or bz >= 4) and (bz >= 4 or not c[:1].isupper()):
                return self._forma(c, best)
        if letras and len(x) >= 5 and not (c[:1].isupper() and len(x) < 8):
            for i in range(1, len(x)):
                a, b = x[:i], x[i:]
                if (a in CORTAS_SP and self.z.get(b, 0) >= 3.6 and len(b) >= 4) or (b in CORTAS_SP and len(b) >= 2 and self.z.get(a, 0) >= 3.6 and len(a) >= 4):
                    return self._forma(c, a) + ' ' + b
        if letras and not firme and len(x) >= 8 and not c[:1].isupper():     # un apellido no se cambia por una palabra parecida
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
        m = re.fullmatch(rf"([{L}]{{2,}})[.,:;'’`´·]([{L}]{{3,}})", c)     # «Se'realizó», «de:que»: una mota entre dos palabras
        if m and m.group(1).lower() not in ('qu', 'jusqu', 'lorsqu', 'puisqu', 'dell', 'all', 'sull', 'nell', 'dall') and self.es(m.group(1).lower()) and self.es(m.group(2).lower()):
            return a + m.group(1) + (' ' if c[len(m.group(1))] in "'’`´·" else c[len(m.group(1))] + ' ') + m.group(2) + z, True
        d = self.nucleo(c, firme) if re.fullmatch(rf"[{L}0-9]+", c) else c
        return a + d + z, d != c


def tramos(rs):
    """Renglones partidos donde hay un blanco grande (dos columnas leídas como una sola línea)."""
    out = []
    for r in rs:
        al = max(1, r['y1'] - r['y0'])
        act = None
        for x0, x1, t, *k in r['l']:
            if act and x0 - act['x1'] < 1.5 * al:
                act['t'] += ' ' + t
                act['x1'] = max(act['x1'], x1)
                act['l'].append((x0, x1, t, *k))
            else:
                act = dict(t=t, x0=x0, y0=r['y0'], x1=x1, y1=r['y1'], c=r['c'], n=False, l=[(x0, x1, t, *k)])
                for k_ in ('tam', 'h'):
                    if r.get(k_):
                        act[k_] = r[k_]
                if r.get('tx') and t == '•':
                    act['tx'] = r['tx']
                out.append(act)
    for r in out:                                                # negritas y subrayados, del pedazo
        con = [int(q[4]) for q in r['l'] if len(q) > 4 and any(ch.isalnum() for ch in q[2])]
        if con:
            m = sum(1 for v in con if v & 2)
            r['n'], r['su'] = all(v & 4 for v in con), 0 if not m else 2 if m >= len(con) - (len(con) > 6) else 1
    return out
