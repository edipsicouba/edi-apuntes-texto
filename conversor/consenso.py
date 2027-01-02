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

import numpy as np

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


def pendiente(ws):
    """Lo torcida que está la hoja: cuánto bajan los renglones largos por cada punto que avanzan. 0 si no se ponen de acuerdo."""
    v = []
    for r in renglones(ws):
        g = [w for w in r['w'] if sum(c.isalnum() for c in w[4]) > 2]
        if len(g) >= 4 and r['x1'] - r['x0'] > 110:
            x, y = np.array([(w[0] + w[2]) / 2 for w in g]), np.array([(w[1] + w[3]) / 2 for w in g])
            v.append(float(np.polyfit(x, y, 1)[0]))
    if len(v) < 6:
        return 0.0
    v.sort()
    s, disp = v[len(v) // 2], v[3 * len(v) // 4] - v[len(v) // 4]
    return s if disp < .35 * abs(s) + .008 and abs(s) < .25 else 0.0


def nucleo(t):
    return ' '.join(x for x in (NUC.match(p).group(1) for p in t.split()) if x)


FECHA = re.compile(r'^\W*(?:1[6-9]|20)\d\d[a-k]\W*$')
FECHA5 = re.compile(r'^\W*(?:1[6-9]|20)\d\d\d\W*$')
GRIEGA = re.compile(r'(?:nom|log|graf|pat|fil|fob|metr|gon|scop|iatr|tom|trof|erg|sof|plej|ples|algi|crac)ías?$')      # «heteronomía»: lleva tilde aunque no esté en el diccionario
CORREO = re.compile(r'[\w.+-]{2,}@[\w-]{2,}(?:\.[\w-]{2,})+')
ABRE_ADM, ABRE_PRE = '\ue0a1', '\ue0bf'
DIRECCION = re.compile(r'(?:https?://|www\.)[\w./%?=&#~+:-]{6,}|[\w-]{3,}\.(?:com|org|gov|gob|edu|net|es|ar|br|mx|cl|co|uk|fr)(?:\.[a-z]{2})?(?:/[\w./%?=&#~+:-]*)?$', re.I)
ORDINAL = re.compile(r'^[(«“"]*(\d{1,3})\.?[º°ª][.,;:)»”"]*$')
PARTES = re.compile(rf"^([^\w{L}]*)(.*?)([^\w{L}]*)$", re.S)
PUNTOS = re.compile(r"[.·•…_\-=—]{5,}|(?:[.·•…=—] ?){7,}")


# Tildes de la ortografía de antes, que los libros traen y el diccionario no: «se rió», «ésa», «construído». No se tocan.
VIEJAS = set('''rió lió fió pió guió crió frió ciñó riñó guión truhán ión huí huís fié lié rié crié guié vió dió fué fuí ví dí ésa ésas ése ésos
    ésta éstas éste éstos aquél aquélla aquéllas aquéllos sólo jesuíta jesuítas jesuítico oíd reír'''.split())
UIDO = re.compile(r'\w+uíd[oa]s?')
NUNCA = {'ésto': 'esto', 'éso': 'eso', 'aquéllo': 'aquello', 'alres': 'aires'}       # estas no llevaron tilde nunca: es una mota
FRAGMENTOS = set('''ción ciones cion sión siones tación taciones dación daciones nación­ miente­ mento mentos dades idad idades tado tada tados tadas ciente cientes tante tantes
    guna gunas guno gunos cuen tros aque tien siste deci cias cios ble bles tivo tiva tivos tivas bilidad bilidades mientras­ enel enla dela delas delos quela quelos
    porla conla porel conel sobrela parala paralos ellos­ cuan­ tambié despué'''.replace('\n', ' ').split()) - set()      # pedazos de palabras cortadas y palabras pegadas, que de tanto aparecer en la web figuran en las listas
OTRAS_LENGUAS = set('ius sic quo vis lex rei res lac nec sui pro per cum ens vox ego ipso ipsa mens corpus modus opus dies'.split())
FRAGMENTOS = {w for w in FRAGMENTOS if '\u00ad' not in w}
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
        v = [x for x in cs if CORREO.fullmatch(x[0].strip('.,;:()<>')) and x[1] >= 60] if any('@' in t for t in antes) else ()
        if v:                                                    # «contacto@editorial.com», leído «contacto 6 editorial.com»
            return max(v, key=lambda x: (x[2], x[1]))[0], False
        if self.peso_red and any(t[-1:] in 'º°ª' or ORDINAL.match(t) for t in antes):      # «1º», «33ª»: la red los ve; Tesseract lee «1?», «1%»
            v = [(x, ORDINAL.match(x[0])) for x in cs]
            v = [(x, m) for x, m in v if m]
            if v:
                x, m = max(v, key=lambda u: (u[0][2], u[0][1]))
                if all(not t or re.match(rf'^\W*{m.group(1)}(?:[^\d\s]{{0,2}}|[09])\W*$', t) for t in antes):
                    return x[0], False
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
            if ' ' in n and e == 1 and any(len(q) == 1 for q in n.split()) and any(     # «de o» por «debo»: una letra que no se ve
                    ' ' not in m and 0 <= len(m) - len(n.replace(' ', '')) <= 2 and self.existe(m) == 1 and self._adentro(n.replace(' ', ''), m) for m in g if m):
                s -= .9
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
            elif empieza == 2 and o[0][:1] in 'ickmopsuvwxyz':       # «2. Introduciendo»: y al revés, después de un punto, si la red la vio mayúscula
                b = next((m for m in o[1:] if m == o[0][:1].upper() + o[0][1:] and any(nucleo(t) == m and p == self.peso_red for t, _, p in cs)), None)
                if b:
                    o = [b] + [m for m in o if m != b]
            if len(o[0]) == 1 and o[0].isalpha() and not (o[0] == 'y' or o[0] in 'aeouAO'):      # «AE, 7» leído «AE, Y»
                b = next((m for m in o[1:] if m.isdigit() and any(nucleo(t) == m and p == self.peso_red and k >= 88 for t, k, p in cs)), None)
                if b:
                    o = [b] + [m for m in o if m != b]
            b = next((m for m in o[1:] if re.search('[äöüÄÖÜ]', m) and m.translate(ACENTOS).lower() == o[0].translate(ACENTOS).lower() and m != o[0]), None)
            if b and any(nucleo(t) == b and p == self.peso_red and k >= 80 for t, k, p in cs) and (self.existe(o[0]) < 1 or not self.X or self.X.z.get(o[0].lower(), 0) < 3.2):
                o = [b] + [m for m in o if m != b]               # «Über», que el modelo de castellano escribe «Uber»
            b = next((m for m in o[1:] if len(m) > 2 and DE_AFUERA.search(m) and m.translate(ACENTOS).lower() == o[0].translate(ACENTOS).lower()), None) if self.X else None
            if b and self.X.de_afuera(o[0]) and any(nucleo(t) == b and p == self.peso_red and k >= 80 for t, k, p in cs):
                o = [b] + [m for m in o if m != b]               # «Molière», «Collège», «São»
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

    @staticmethod
    def _adentro(a, b):
        """¿Están las letras de «a», en orden, adentro de «b»?"""
        it = iter(b.lower())
        return all(x in it for x in a.lower())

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
        for s in '¡¿' if self.X else '':                         # la red no los conoce a todos: «¡Qué» le queda «Qué»
            v = [c for x, c, p in cs if p != self.peso_red and s in PARTES.match(x).group(1) and nucleo(x)]
            if s not in out[0] and v and (len(v) > 1 or max(v) >= 80):
                out[0] = out[0].rstrip('!¡i') + {'¡': ABRE_ADM, '¿': ABRE_PRE}[s]      # queda si después aparece el que cierra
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


def _sin_dobles(ws):
    """Con un renglón torcido o subrayado, Tesseract lo lee a veces dos veces, en dos renglones («al hombre hombre»): queda lo que leyó mejor."""
    if len(ws) < 8:
        return ws
    alt = sorted(w[3] - w[1] for w in ws)[len(ws) // 2]
    ren = {}
    for w in ws:
        ren.setdefault(w[6], []).append(w[5])
    vale = lambda w: .5 * w[5] + .5 * sum(ren[w[6]]) / len(ren[w[6]])
    o, fuera = sorted(range(len(ws)), key=lambda i: ws[i][0]), set()
    for a, i in enumerate(o):
        if i in fuera:
            continue
        u = ws[i]
        for j in o[a + 1:]:
            v = ws[j]
            if v[0] >= u[2]:
                break
            if j in fuera or v[6] == u[6] or abs((u[1] + u[3]) - (v[1] + v[3])) / 2 > .42 * alt:
                continue
            if min(u[2], v[2]) - v[0] > .6 * min(u[2] - u[0], v[2] - v[0]):
                fuera.add(j if vale(u) >= vale(v) else i)
                if i in fuera:
                    break
    return [w for i, w in enumerate(ws) if i not in fuera]


TERMINA = re.compile(r'(?:^\(?\w{1,2}|\w{5,})[.!?…]$')         # terminó una oración, o es el número de un ítem
NUMERO = re.compile(r'^[(<>]?\d{1,4}(?:[.,:]\d+)?(?:[-–/]\d{1,4}(?:[.,:]\d+)?)?[.,;)%*]*$')
SUELTA = re.compile(NUMERO.pattern + r'|^(?=[IVX]{2})[IVX]{2,5}(?:-[A-Z]{1,2})?[.)]?$')      # o un número romano: «III», «IV-TR»


def _de_columna(base):
    """Las letras sueltas que forman la primera columna de un cuadro («R», «I», «S»: los tipos de Holland): de a una por renglón, unas debajo de
    otras, y cada una vista igual por dos lecturas. {id del renglón: qué es ahí un palito solo, «I» o «1»}. Una marca a mano en el margen está sola, o no la leen igual."""
    al = sorted(r['al'] for r in base)[len(base) // 2] if base else 1
    una = lambda v: nucleo(v[0][4]) if len(v) == 1 else ''
    firmes_, flojas = [], []
    for r in base:
        ts = [una(v) for v in r['o'] if v]
        if not any(ts) or sum(len(v) > 1 for v in r['o']) > sum(len(v) == 1 for v in r['o']) or min(w[2] for v in r['o'] for w in v) - r['x0'] > 3 * al or r['x1'] - r['x0'] > 3 * al:
            continue
        m, n = collections.Counter(t for t in ts if re.fullmatch(r'[A-ZÁÉÍÓÚÑ]|[IVX]{2,4}|\d{1,2}', t)).most_common(1)[0] if any(re.fullmatch(r'[A-ZÁÉÍÓÚÑ]|[IVX]{2,4}|\d{1,2}', t) for t in ts) else ('', 0)
        (firmes_ if n >= 2 else flojas).append((r, m))
    ids = {}
    for r, m in firmes_:
        col = [(q, t) for q, t in firmes_ if abs(q['x0'] - r['x0']) < 1.3 * al]
        if len(col) >= 3 and sum(t.isalpha() for _, t in col) >= 2 and len({t for _, t in col}) >= 2:
            palo = 'I' if sum(t.isalpha() for _, t in col) > .5 * len(col) else '1'      # en una columna de números, es un uno
            ids |= {id(q): palo for q, _ in col}
            ids |= {id(q): palo for q, m in flojas if abs(q['x0'] - r['x0']) < 1.3 * al and (sum(len(v) == 1 and len(v[0][4].strip()) == 1 for v in q['o'] if v) >= 2 or
                    len(m) == 1 and m.isalpha() and sum(nucleo(v[0][4]).upper().startswith(m) and len(v[0][4]) < 3 for v in q['o'] if v) >= 2)}
    return ids


def _huecos_de_columna(lecturas, base, ids):
    """Una letra de esa columna que ningún renglón tiene: dos lecturas vieron un solo signo en el mismo lugar, con texto al costado."""
    col = [r for r in base if id(r) in ids]
    uno = collections.Counter(ids.values()).most_common(1)[0][0]
    al = sorted(r['al'] for r in col)[len(col) // 2]
    hay = []
    for k, ws in enumerate(lecturas):
        for w in ws:
            cy = (w[1] + w[3]) / 2
            if len(w[4].strip()) != 1 or w[2] - w[0] > 1.5 * al or not any(abs(w[0] - r['x0']) < 1.3 * al for r in col) or any(
                    abs(cy - _altura(r['eje'], (w[0] + w[2]) / 2)) < .7 * al and _sol(w[0], w[2], r['x0'], r['x1']) > -.6 * al for r in base):
                continue
            if any(r['x0'] > w[2] + al and abs(cy - _altura(r['eje'], r['x0'])) < .7 * al for r in base):
                hay.append((k, w))
    out, ya, n = {}, set(), 10_000
    for i, (k, w) in enumerate(hay):
        otras = [(j, u) for j, u in hay[i + 1:] if j != k and id(u) not in ya and abs((u[1] + u[3]) - (w[1] + w[3])) / 2 < .6 * al and abs(u[0] - w[0]) < al]
        if id(w) in ya or not otras:
            continue
        n += 1
        g = [(k, w)] + otras
        ya |= {id(u) for _, u in g}
        palo = any(u[4].strip() in ('I', 'l', '1', '|', 'í', 'i', '!', '¡', 'Í') for _, u in g)
        for j, u in g:
            q = list(u)
            if palo:
                q[4] = uno
            out[id(q)] = (n, j, q)
    antes = {id(r) for r in base}
    _poner_solas(base, out, len(lecturas))
    return {id(r): uno for r in base if id(r) not in antes}


def _solas(lecturas, base):
    """Números de un cuadro que ningún renglón de la base pisa y que dos lecturas firmes vieron igual en el mismo lugar: {id de la palabra:
    número de celda}. Sin esto se perdían, o iban a parar al renglón de la columna de al lado (a veces, a los dos)."""
    hay = []
    for k, ws in enumerate(lecturas[1:], 1):
        for w in ws:
            if not SUELTA.match(w[4]) or w[5] < 70:
                continue
            cy, al = (w[1] + w[3]) / 2, max(1, w[3] - w[1])
            if any(r['ymin'] - r['al'] < cy < r['ymax'] + r['al'] and _sol(w[0], w[2], r['x0'], r['x1']) > -.6 * r['al'] and
                   abs(cy - _altura(r['eje'], (w[0] + w[2]) / 2)) <= .75 * max(r['al'], al) for r in base):
                continue
            hay.append((k, w))
    out, n = {}, 0
    for i, (k, w) in enumerate(hay):
        if id(w) in out:
            continue
        otras = [(j, u) for j, u in hay[i + 1:] if j != k and id(u) not in out and nucleo(u[4]) == nucleo(w[4]) and
                 _sol(w[0], w[2], u[0], u[2]) > .5 * min(w[2] - w[0], u[2] - u[0]) and _sol(w[1], w[3], u[1], u[3]) > .4 * min(w[3] - w[1], u[3] - u[1])]
        if otras:
            n += 1
            for j, u in [(k, w)] + otras:
                out[id(u)] = (n, j, u)
    return out


def _poner_solas(base, celdas, cuantas):
    """Esos números, cada uno como un renglón más, al lado del que está a su altura."""
    por = {}
    for n, k, w in celdas.values():
        por.setdefault(n, []).append((k, w))
    for v in por.values():
        k, w = v[0]
        o = [[] for _ in range(cuantas)]
        for j, u in v:
            o[j].append(u)
        cy, al = (w[1] + w[3]) / 2, max(1, w[3] - w[1])
        izq = [i for i, r in enumerate(base) if r['x1'] <= w[0] + 1 and abs(r['cy'] - cy) < .75 * max(al, r['al'])]
        arr = [i for i, r in enumerate(base) if r['cy'] <= cy + .3 * al and _sol(r['x0'], r['x1'], w[0], w[2]) > 0]
        i = max(izq, key=lambda i: base[i]['x1']) + 1 if izq else max(arr, key=lambda i: base[i]['cy']) + 1 if arr else 0
        b = base[i - 1]['b'] if i else (base[0]['b'] if base else (0, 0))
        base.insert(i, dict(w=[w], x0=w[0], y0=w[1], x1=w[2], y1=w[3], b=b, o=o, cy=cy, al=al, eje=_eje([w], al), ymin=cy, ymax=cy))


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


def _romano(cel, i, r, firme):
    """Un número romano solo en su casilla («II», «III») que la red no vio: está lejos de las otras palabras, es del alto de la letra y se leyó con seguridad."""
    c = cel[i]
    ws = [w for k, v in c['v'].items() if firme[k] for w in v]
    if len(ws) != 1 or not re.fullmatch(r'[IVX]{2,4}', nucleo(ws[0][4])) or ws[0][5] < 80 or not .55 * r['al'] < ws[0][3] - ws[0][1] < 1.3 * r['al']:
        return False
    return all(not 0 <= j < len(cel) or min(abs(cel[j]['x1'] - c['x0']), abs(c['x1'] - cel[j]['x0'])) > 1.5 * r['al'] for j in (i - 1, i + 1))


def votar(lecturas, P, pesos=None, X=None, red=None, firmes=2):
    """lecturas: listas de palabras (la primera manda en el orden de los renglones). Devuelve (renglones, dudosas, palabras):
    cada renglón es {'t', x0, y0, x1, y1, 'b', 'd' (dudosas)}. «red»: cuál es la de la red neuronal, si está; entonces las
    primeras «firmes» deciden qué hay en la hoja, y las que siguen solo ayudan a elegir."""
    V = Voto(P, X)
    pesos = list(pesos or [1.0] * len(lecturas))
    lecturas = [l if k == red else _sin_dobles(l) for k, l in enumerate(lecturas)]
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
    celdas = _solas(lecturas, base)                              # «16» en la quinta columna de un cuadro: la red no marcó ese renglón, otras dos lo leyeron igual
    for k, ws in enumerate(lecturas[1:], 1):
        grupos = {}
        for w in ws:
            if id(w) not in celdas:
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
    _poner_solas(base, celdas, len(lecturas))
    columna = _de_columna(base)
    if columna:                                                  # la «I», que cada lectura ve distinta («1», «í», «|»), en la misma columna
        columna |= _huecos_de_columna(lecturas, base, columna)
    out, dud, n, cast, corte, fin = [], 0, 0, True, '', True
    for r in base:
        vieron = [k for k, v in enumerate(r['o']) if v]
        if id(r) not in columna and len(vieron) == 1 and (len(lecturas) > 2 or red is not None) and vieron[0] != red:   # lo vio una sola lectura: rayas, sellos, letra manuscrita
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
            cel = [c for i, c in enumerate(cel) if red in c['v'] or not _mancha(c, V, firme) or _romano(cel, i, r, firme)]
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
                if empieza and TERMINA.search(t):
                    empieza = 2
                n += len(q)
            ds += d
        if id(r) in columna and len(lug) == 1:                   # «Cc», «c», «1»: es la «C», la «I»
            v = collections.Counter()
            for cs in prob:
                for t, _, p in cs:
                    if re.fullmatch(r'[A-ZÁÉÍÓÚÑ]|[IVX]{2,4}|\d{1,2}', nucleo(t)):
                        v[columna[id(r)] if nucleo(t) in ('1', 'I') else nucleo(t)] += p
            if v:
                sal = [v.most_common(1)[0][0]]
                lug = [lug[0][:2] + (sal[0],) + lug[0][3:]]
        buenas = sum(1 for x in sal if len(nucleo(x)) > 2 and V.existe(nucleo(x)) == 1)
        cf = [c for cs in prob for (t, c, _), k in zip(cs, vieron) if t and firme[k]]      # las lecturas de ayuda, a otro tamaño, suelen venir con confianza cero
        # «xionistas.», el final de «cone-»: un renglón de un solo pedazo, que no está en el diccionario; o lo que dos lecturas vieron igual
        igual = lambda x: bool(len(nucleo(x[2])) > 2 or SUELTA.match(x[2])) and sum(nucleo(u).lower() == nucleo(x[2]).lower() for u, _, _ in x[4]['cs']) >= 2
        sirve = id(r) in columna or lug and (corte and V.conocida(corte + nucleo(lug[0][2])) or sum(map(igual, lug)) > .6 * len(lug))
        if red is not None and red in vieron and not sirve:       # una dirección de internet, o lo que Tesseract no pudo leer y la red vio con toda seguridad
            k = vieron.index(red)
            v = [(nucleo(cs[k][0]), cs[k][0], cs[k][1]) for cs in prob if cs[k][0]]
            sirve = any(DIRECCION.match(t) and c >= 85 for _, t, c in v) or sum(len(u) for u, _, _ in v) >= 5 and min(c for _, _, c in v) >= 94 and all(re.fullmatch(rf'[{L}]{{2,}}|[A-ZÁÉÍÓÚÑ]', u) for u, _, _ in v)
        if buenas < 2 and (not cf or sum(cf) / len(cf) < 72) and not sirve:
            iguales = lambda x: nucleo(x[2]) and sum(nucleo(u).lower() == nucleo(x[2]).lower() for u, _, _ in x[4]['cs']) >= 2      # «EN CONTEXTO», «J. Vallejo»
            lug = [x for x in lug if V.existe(nucleo(x[2])) == 1 and len(nucleo(x[2])) > 3 or iguales(x)] if buenas else [x for x in lug if SUELTA.match(x[2]) and iguales(x)]
            sal, ds = [x[2] for x in lug], 0
        if r['b'][1:2] == (9,) and id(r) not in columna:         # en el margen: lo que no se entiende es una anotación a mano
            q = [nucleo(x) for x in sal if len(nucleo(x)) > 1]
            if sum(1 for x in q if V.existe(x) == 1) < max(1, .7 * len(q)):
                sal, ds = [], 0
        t = ' '.join(sal)
        if t:
            m = re.search(rf'([{L}]+)-$', t)
            corte, fin = m.group(1) if m else '', 2 if TERMINA.search(t) else bool(re.search(r'[.:!?…»”")]$', t))
            out.append(dict(t=t, x0=r['x0'], y0=r['y0'], x1=r['x1'], y1=r['y1'], b=r['b'], d=ds, c=r['y1'] - r['y0'], n=False, l=lug,
                            eje=r.get('eje') or [(r['x0'], (r['y0'] + r['y1']) / 2), (r['x1'], (r['y0'] + r['y1']) / 2)], id=r['w'][0][6] if r['w'] else None))
            dud += ds
    _cerrar_signos(out)
    if V.X:
        _minusculas(out)
        _puntos(out, V)
    return out, dud, n, V.arreglos, V.pide, V.distintas, V


ABREV = set('''etc pág pag págs pags cf cfr vol vols cap caps art arts núm núms num ed eds edit trad trads comp comps coord coords op cit obra loc ejs
    fig figs dra dres sra sres srta prof lic ing mag aprox máx mín max ibíd ibid íd ídem idem ant post esp ss sig sigs sgte sgtes tít tit ref refs intr
    introd supl reimp impr univ dept dpto depto inst avda tel ext int séc secc secs seg párr parr inc col cols lám láms anón apud vid circa colab colabs
    abr mar may jun jul ago sep set sept oct nov dic ene feb hrs kcal dir dirs gral prov res cát cat asoc arg nac rev bol cient adm mod orig vers
    bibl bibliogr fac psic psicol psiq neurol med educ soc lat gr fr ingl alem ital cast esp port núcl obs nota fols fol'''.split())


def _puntos(rs, V):
    """«un lago. y otros»: después de un punto no sigue una minúscula. Si alguna lectura vio una coma, es una coma; si las demás no vieron nada,
    es una mota; si todas vieron un punto, una coma mal impresa."""
    for k, r in enumerate(rs):
        l = r['l']
        for j, w in enumerate(l):
            t = w[2]
            if not re.search(rf'[{L}][»”"’)]?\.$', t):
                continue
            q, i = (r, j + 1) if j + 1 < len(l) else (rs[k + 1], 0) if k + 1 < len(rs) else (None, 0)
            if q is None or q is not r and not (q['b'] == r['b'] and 0 < q['y0'] - r['y0'] < 2.4 * r['c'] and _sol(q['x0'], q['x1'], r['x0'], r['x1']) > .5 * (q['x1'] - q['x0']) and r['x1'] > q['x1'] - 6 * r['c']):
                continue
            s = q['l'][i][2]
            a, b = nucleo(t).lower(), nucleo(s)
            if len(a) < 4 or a in ABREV or not a.isalpha() or not re.match(r'^[a-záéíóúüñ]', s) or re.match(r'^\w{1,3}[.)\]]', s) or not b.isalpha() or b != b.lower():
                continue
            if V.X.z.get(a, 0) < 3 or not V.X.existe(a) or not (b in 'yoeua' or len(b) > 1 and V.X.z.get(b, 0) >= 3.4):
                continue
            fin = [re.search(r'[^\w»”"’)]*$', u).group() for u, _, _ in w[4].get('cs', ()) if nucleo(u).lower()[-4:] == a[-4:]]
            como = {nucleo(u) for u, _, _ in q['l'][i][4].get('cs', ()) if nucleo(u)}
            if fin and all('.' in f for f in fin) and como and b not in como:      # el punto es seguro y la que sigue se leyó de varias maneras: «escucha. tuego», «(uego»: «Luego»
                v = q['l'][i]
                q['l'][i] = tuple(v[:2]) + (v[2].replace(b, b[:1].upper() + b[1:], 1),) + tuple(v[3:])
                q['t'] = ' '.join(x[2] for x in q['l'])
                continue
            n = ',' if any(',' in f for f in fin) or not any(f == '' for f in fin) else '' if sum(f == '' for f in fin) >= sum('.' in f for f in fin) else ','
            l[j] = tuple(w[:2]) + (t[:-1] + n,) + tuple(w[3:])
            r['t'] = ' '.join(x[2] for x in l)


def _minusculas(rs):
    """«tan Inaceptable»: la «i» con el punto empastado parece una «I». En medio de una oración, si alguna lectura la vio minúscula."""
    for r in rs:
        l = r['l']
        for j, w in enumerate(l):
            a = nucleo(w[2])
            if j and re.match(r'^I[a-záéíóúñ]{3,}$', a) and re.match(r'^[a-záéíóúñ]+$', l[j - 1][2]) and any(nucleo(u) == 'i' + a[1:] for u, _, _ in w[4].get('cs', ())):
                l[j] = tuple(w[:2]) + (w[2].replace('I', 'i', 1),) + tuple(w[3:])
                r['t'] = ' '.join(x[2] for x in l)


def _cerrar_signos(rs):
    """Un «¡» o un «¿» que la red no vio queda solo si más adelante está el que lo cierra."""
    todo = [(r, j) for r in rs for j in range(len(r['l']))]
    for k, (r, j) in enumerate(todo):
        t = r['l'][j][2]
        for s, abre, cierra in ((ABRE_ADM, '¡', '!'), (ABRE_PRE, '¿', '?')):
            if s not in t:
                continue
            bien, n = False, 0
            for q, i in todo[k:k + 90]:
                u = q['l'][i][2]
                u = u[u.index(s) + 1:] if (q, i) == (r, j) or q is r and i == j else u
                n += len(u) + 1
                p = u.find(cierra)
                if p >= 0:
                    bien = not re.search(f'[{abre}{s}]', u[:p])
                    break
                if re.search(f'[{abre}{s}]', u) or n > 420:
                    break
            t = t.replace(s, abre if bien else '')
        if t != r['l'][j][2]:
            w = r['l'][j]
            r['l'][j] = tuple(w[:2]) + (t,) + tuple(w[3:])
            r['t'] = ' '.join(x[2] for x in r['l'])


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
        ('t', 'r'), ('r', 't'), ('ri', 'n'), ('n', 'ri'), ('tr', 'u'), ('ll', 'u'), ('íl', 'ñ'), ('fl', 'ñ'), ('ff', 'ñ'), ('h', 'fl'), ('1', 'l'), ('1', 'i'), ('0', 'o'),
        ('5', 's'), ('8', 'a'), ('6', 'ó'), ('é', 'e'), ('ç', 'e'), ('u', 'ti'), ('u', 'li'), ('y', 'g'), ('p', 'g'), ('z', 'r'), ('x', 'n')]
CORTAS_SP = set('''a e o y u el la lo los las un una de del al en con por sin su sus se que qué no ni si es son fue más muy ya le les nos
    me mi tu te ha han hay era este esta esto ese esa eso como cuando para pero sobre entre desde hasta todo toda todos todas otro otra
    cada según ser está están'''.split())
PREFIJOS = set('semi mini maxi pre post pos sub super re des in im co ex vice cuasi neo proto pseudo seudo tele tri bi uni ultra archi mega nano eco geo agro psico neuro socio auto inter sobre contra anti multi pluri macro micro super ultra extra intra infra trans meta video audio radio foto hetero homo mono poli semi hiper hipo etno electro cardio foro euro bien medio'.split())
ACENTOS = str.maketrans('áéíóúüàèìòùâêîôûäëïöãõçÁÉÍÓÚÜÀÈÌÒÙÂÊÎÔÛÄËÏÖÃÕÇ', 'aeiouuaeiouaeiouaeioaocAEIOUUAEIOUAEIOUAEIOAOC')
ESDRUJULA = re.compile('[áéíóú][a-zñ]{1,3}(?:[iu][a-z]{1,2})?[aoe]s?$|[áéíóú]n$')
DE_AFUERA = re.compile('[àèìòùâêîôûëïãõçÀÈÌÒÙÂÊÎÔÛËÏÃÕÇ]')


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
        orden = lambda w: (self.z[w], bool(re.search('[áéíóúü]', w)) - bool(DE_AFUERA.search(w)), w)      # a igual uso, la que lleva tilde: «edípica»
        for w, z in self.z.items():
            if len(w) >= 3 and z >= 2.0 and (z >= 3.2 or P.conocida(w) or w in self.v):
                k = w.translate(ACENTOS)
                if k not in self.esq or orden(w) > orden(self.esq[k]):
                    self.esq[k] = w
        with gzip.open(os.path.join(os.path.dirname(__file__), 'tildes.json.gz'), 'rt', encoding='utf-8') as f:
            self.til = json.load(f)                                      # palabras que en los textos digitales van siempre con tilde
        self.til.update(titulo='título')
        with gzip.open(os.path.join(os.path.dirname(__file__), 'nombres.json.gz'), 'rt', encoding='utf-8') as f:
            self.nombres = set(json.load(f))                             # apellidos y lugares que se repiten en los textos digitales y en los títulos
        for w in NOMBRES:
            self.til.pop(w, None)
        self.dic = {}
        self.vec = {}
        for k, w in self.esq.items():
            if len(k) >= 8 and self.z[w] >= 2.6:
                for i in range(len(k)):
                    self.vec.setdefault(k[:i] + k[i + 1:], set()).add(k)
        self.cache = {}
        self.pegadas = dict(lus='los', loque='lo que', losque='los que', laque='la que', lasque='las que', alque='al que', delque='del que')      # «dela», «loque»
        for a in 'de en por con que y se no si'.split():
            for b in 'el la lo los las que se un una su sus'.split():
                j = a + b
                if len(j) > 2 and not self.es(j) and self.z.get(j, 0) < 3.7 and j not in self.v:
                    self.pegadas.setdefault(j, a + ' ' + b)
        for a in 'entre sobre desde hasta hacia para sin según durante mediante contra ante bajo tras a al del es'.split():      # «entrelos», «hastala», «alos»
            for b in 'el la lo los las que un una su sus'.split():
                j = a + b
                if j not in ('ala', 'alas', 'ale', 'esa', 'alla') and not self.es(j) and self.z.get(j, 0) < 3.7 and j not in self.v:
                    self.pegadas.setdefault(j, a + ' ' + b)
        for j in '''a_través a_menudo por_eso por_ello en_tanto es_más a_todos a_todas a_todo de_ellas de_ellos de_ella a_veces a_partir a_pesar sin_embargo en_cambio por_lo por_qué
                 no_se se_va se_le se_les no_le no_les no_me lo_que de_esta de_este de_esto de_estos de_estas en_este en_esta a_este a_esta de_cada en_cada'''.split():
            k = j.replace('_', '')
            if not self.es(k) and self.z.get(k, 0) < 3.7:
                self.pegadas.setdefault(k, j.replace('_', ' '))

    def existe(self, w):
        return self.P.conocida(w) or w.lower() in self.v or w in self.nombres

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

    def de_afuera(self, w):
        """¿No es de castellano, con tildes o sin ellas?"""
        k = w.lower().translate(ACENTOS)
        b = self.esq.get(k) or k
        if DE_AFUERA.search(b):
            return True
        if b in self.v and ESDRUJULA.search(b):                  # «autoerótica»: está en los textos digitales
            return False
        return not self.es(k) and not self.es(b) and not self.es(w.lower()) and (b == k or self.z.get(b, 0) < 3.5)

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
        if len(c) < 3 or c in self.nombres:
            return c
        if c.lower() in VIEJAS or UIDO.fullmatch(c.lower()):
            return c
        if c.lower() in NUNCA:
            return self._forma(c, NUNCA[c.lower()])
        if c.lower() in FRAGMENTOS and c.lower() not in self.pegadas:
            return c
        if c.lower() in self.pegadas and not c.isupper():
            return self._forma(c, self.pegadas[c.lower()])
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
            if re.search('[äöü]', x) and self.z.get(b or k, 0) < 3.5 or DE_AFUERA.search(x) and (x in self.v or self.de_afuera(c)):      # «nachträglich»: alemán
                return c
            if DE_AFUERA.search(x) and b and (self.es(b) and self.z[b] >= 3 or b in self.v and ESDRUJULA.search(b)):      # «tambièn»
                return self._forma(c, b)
            if k != x and not self.es(x) and (self.es(k) or b == k) and not (GRIEGA.search(x) and not self.es(k)):      # «casí»: le sobra
                return self._forma(c, k)
            if k == x and b and b != x and self.z[b] >= 2.6 and c.islower() and not self.es(x) and self.es(b) and self.z.get(x, 0) < self.z[b] - .5:
                return self._forma(c, b)
        if c.islower() and c.isalpha() and 3 <= len(x) <= 14 and not self.es(x) and x not in self.v and self.z.get(x, 0) < (3.7 if len(x) == 3 else 2.6):
            y = self._confundida(x)                                      # «desco» figura en las listas de otro idioma, pero acá es «deseo»
            if y:
                return y
        if self.existe(c):
            return c
        if c.isalpha() and len(x) >= 6 and x[-1] == 'y' and self.z.get(x[:-1], 0) >= 3 and self.es(x[:-1]):      # «descubriry aprender»
            return c[:-1] + ' ' + c[-1].lower()
        if c[:1].isupper() and c[1:].islower() and len(c) >= 6:
            y = self._apellido(c)
            if y:
                return y
        nombre = firme and c[:1].isupper() and c[1:].islower() and 3 < len(c) < 9      # un nombre que todos leyeron igual no se cambia por una palabra que además lleva otra tilde («Panecio», «Pareció»)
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
                    if nombre and (len(x) < 6 or y != x[:i] + b + x[i + len(a):]):
                        y = None
                    if y and self.z[y] >= (2.6 if len(x) >= 7 else 3.0) and self.z[y] > bz and len(y) >= 4:
                        best, bz = y, self.z[y]
                    i = x.find(a, i + 1)
            if best and (letras is False or len(x) >= 6 or bz >= 4) and (bz >= 4 or not c[:1].isupper()):
                return self._forma(c, best)
        if letras and len(x) >= 5 and not (c[:1].isupper() and len(x) < 8):
            for i in range(1, len(x)):
                a, b = x[:i], x[i:]
                if (a in CORTAS_SP and self.z.get(b, 0) >= 3.6 and len(b) >= 4) or (b in CORTAS_SP and len(b) >= 2 and self.z.get(a, 0) >= 3.6 and len(a) >= 4):
                    return self.nucleo(self._forma(c, a), True) + ' ' + self.nucleo(b, True)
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
        if letras and len(x) >= 8:
            v = self.partir(x)
            if v and not (c[:1].isupper() and len(v) < 3):
                return ' '.join([self._forma(c, v[0])] + v[1:])
        return c

    def _apellido(self, c):
        """«Bleichrnar» → «Bleichmar»: el único apellido conocido que se dibuja casi igual."""
        y, ig = set(), [('rn', 'm'), ('m', 'rn'), ('h', 'b'), ('b', 'h'), ('u', 'n'), ('n', 'u'), ('i', 'l'), ('l', 'i'), ('c', 'e'), ('e', 'c'), ('l', 'f'), ('cl', 'd')]
        for a, b in ig + (CONF if len(c) >= 8 else []):
            if a in 'aoe' and b in 'aoe' and len(c) < 10:        # «Longley» y «Langley» son dos apellidos
                continue
            i = c.find(a, 1)
            while i >= 1:
                if a in 'aoes' and b in 'aoes' and i >= len(c) - 2:
                    break
                d = c[:i] + b + c[i + len(a):]
                if d in self.nombres:
                    y.add(d)
                i = c.find(a, i + 1)
        return y.pop() if len(y) == 1 else None

    def _confundida(self, x):
        """La palabra muy usada que se dibuja casi igual que una que casi no se usa."""
        if x in FRAGMENTOS or x in OTRAS_LENGUAS:
            return None
        m, mz = None, max(5.4 if len(x) == 3 else 4.2, self.z.get(x, 0) + 1.7)
        for a, b in (('c', 'e'), ('e', 'c'), ('l', 'i'), ('i', 'l'), ('rn', 'm'), ('m', 'rn'), ('u', 'n'), ('n', 'u'), ('h', 'b'), ('b', 'h'), ('f', 't'), ('t', 'f'), ('o', 'c'), ('c', 'o'), ('i', 't'), ('t', 'i'), ('l', 't'), ('t', 'l')):
            i = x.find(a)
            while i >= 0:
                y = x[:i] + b + x[i + len(a):]
                y = y if self.es(y) else self.esq.get(y.translate(ACENTOS))
                if y and y != x and self.z.get(y, 0) >= mz and self.es(y):
                    m, mz = y, self.z[y]
                i = x.find(a, i + 1)
        return m

    def partir(self, x):
        """Varias palabras pegadas («elnúmeroirracional»): el reparto más verosímil, si todas son palabras usuales. None: no lo es."""
        n = len(x)
        mejor = [(0.0, None)] + [(-1e9, None)] * n
        for j in range(1, n + 1):
            for i in range(max(0, j - 18), j):
                w = x[i:j]
                z = self.z.get(w, 0)
                if w in CORTAS_SP or len(w) >= 4 and z >= (4.2 if len(w) == 4 else 3.9 if len(w) < 7 else 3.6 if len(w) == 7 else 3.0):
                    s = mejor[i][0] + max(z, 3.0) - 9
                    if s > mejor[j][0]:
                        mejor[j] = (s, i)
        if mejor[n][1] is None:
            return None
        v, j = [], n
        while j:
            i = mejor[j][1]
            v.insert(0, x[i:j])
            j = i
        largas = [w for w in v if w not in CORTAS_SP]
        if not 2 <= len(v) <= 7 or not largas or max(map(len, largas)) < 5:
            return None
        if len(largas) == len(v) and (min(self.z[w] for w in v) < 4.3 or min(map(len, v)) < 5 or v[0] in PREFIJOS):
            return None
        if sum(len(w) for w in v if len(w) >= 4) < .66 * n or any(len(w) == 1 and not (0 < i < len(v) - 1 and len(v[i - 1]) >= 4 and len(v[i + 1]) >= 4) for i, w in enumerate(v)):
            return None                                          # «simultánenmence» no es «si multa ni a»
        if any(x.startswith(p) and len(x) - len(p) >= 4 and self.existe(x[len(p):]) for p in PREFIJOS) or any(sentido.sigue(a, b) < -.3 for a, b in zip(v, v[1:])):
            return None                                          # «semisalvajes», «minitrabajos»
        return v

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
        act, suyos = None, []
        for j, (x0, x1, t, *k) in enumerate(r['l']):
            if act and x0 - act['x1'] < 1.5 * al:
                act['t'] += ' ' + t
                act['x1'] = max(act['x1'], x1)
                act['l'].append((x0, x1, t, *k))
                suyos[-1][1].append(j)
            else:
                act = dict(t=t, x0=x0, y0=r['y0'], x1=x1, y1=r['y1'], c=r['c'], n=False, l=[(x0, x1, t, *k)])
                suyos.append((act, [j]))
                for k_ in ('tam', 'h'):
                    if r.get(k_):
                        act[k_] = r[k_]
                if r.get('tx') and t == '•':
                    act['tx'] = r['tx']
                out.append(act)
        n = len(r['l'])                                          # lo que se midió de cada palabra (el grueso, la inclinación) va con ella
        for act, js in suyos:
            if r.get('mg') and len(r['mg'][0]) == n:
                act['mg'] = [[v[j] for j in js] for v in r['mg']]
            if r.get('mi') and len(r['mi']) == n:
                act['mi'] = [r['mi'][j] for j in js]
            for k_ in ('eje', 'orig') if len(suyos) == 1 else ('eje',):
                if r.get(k_):
                    act[k_] = r[k_]
    for r in out:                                                # negritas y subrayados, del pedazo
        con = [int(q[4]) for q in r['l'] if len(q) > 4 and any(ch.isalnum() for ch in q[2])]
        if con:
            m = sum(1 for v in con if v & 2)
            r['n'], r['su'] = all(v & 4 for v in con), 0 if not m else 2 if m >= len(con) - (len(con) > 6) else 1
    return out
