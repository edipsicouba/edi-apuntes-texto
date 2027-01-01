"""Cursivas (1/1/2027). En un PDF digital lo dice la letra; en un escaneo se mide cuánto se inclina cada palabra.

Una palabra derecha tiene los trazos verticales: si se suma la tinta columna por columna, las sumas dan picos altos. En una
cursiva esos picos aparecen recién cuando se endereza la palabra 10 o 15 grados. Cada palabra sola es una medida floja: se
decide junto con las vecinas, porque las cursivas vienen de a tramos («La gestión de los riesgos»)."""
import difflib
import re
import unicodedata

import numpy as np

GRADOS = np.arange(-8, 25, 1.0)
TAN = np.tan(np.radians(GRADOS))
BORRON = 1.2                                             # suavizado de la imagen, en puntos
ESCALON = .3                                             # y, si es una foto chica agrandada, según el tamaño de sus escalones
CAMBIO = 2.6                                             # lo que cuesta pasar de derecha a cursiva entre dos palabras
ES = re.compile(r'ital|obli|kursiv|slant|cursiv|(?:^|[-,])(?:it|bi|boldit|medit|lightit|semiboldit)(?:$|[-,\d])', re.I)
_NUC = re.compile(r'[^\w]')
PALOS = re.compile(r'[bdfghijklmnpqrtuáíúñüBDEFHIJKLMNPRTUÉÍÚÑ0-9]')         # letras con un trazo derecho: «yo» no dice nada, y «SV» parece inclinada


def nuc(w):
    w = unicodedata.normalize('NFKD', w.lower())
    return _NUC.sub('', ''.join(c for c in w if not unicodedata.combining(c)))


def es_cursiva(span):
    return bool(span['flags'] & 2 or ES.search(span['font'].split('+')[-1]))


def energia(t):
    """t: tinta de una palabra (0 a 1 en cada punto). Para cada inclinación, qué tan en columnas queda la tinta."""
    ys, xs = np.nonzero(t > .12)
    if len(ys) < 40:
        return None
    w = t[ys, xs]
    h = t.shape[0]
    col = xs[None] + TAN[:, None] * (ys - h / 2)[None]
    col -= col.min()
    a = col.astype(np.int32)
    f = col - a                                                  # cada punto se reparte entre las dos columnas que toca
    n = a.max() + 2
    k = np.arange(len(TAN))[:, None] * n
    s = np.bincount((a + k).ravel(), ((1 - f) * w).ravel(), n * len(TAN)) + np.bincount((a + 1 + k).ravel(), (f * w).ravel(), n * len(TAN))
    return (np.diff(s.reshape(len(TAN), n), axis=1, prepend=0) ** 2).sum(1) / w.sum()


def medir(g, cajas):
    """g: página gris; cajas: [(x0, y0, x1, y1, texto)] en píxeles. Inclinación de cada palabra: [(diferencia, peso)] donde
    la diferencia es > 0 si se ve cursiva."""
    import cv2
    um, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    papel, tinta = float(np.median(g[g > um])) if (g > um).any() else 255.0, float(np.median(g[g <= um]))
    # una foto chica agrandada trae escalones que parecen trazos derechos: se borronean según su tamaño
    escalon = 1 / max(.1, float((g[:, 1:] != g[:, :-1]).any(0).mean()))
    f = np.clip((papel - cv2.GaussianBlur(g, (0, 0), max(BORRON, ESCALON * escalon)).astype(np.float32)) / max(20.0, papel - tinta), 0, 1)
    E = []
    for x0, y0, x1, y1, t in cajas:
        letras = len(nuc(t))
        b = f[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
        E.append(energia(b) if letras >= 2 and b.size else None)
    hay = [e for e in E if e is not None]
    if len(hay) < 8:
        return [(0.0, 0.0)] * len(cajas)
    # lo derecho de esta hoja: puede estar apenas girada
    der = float(np.median([GRADOS[int(np.argmax(e))] for e in hay]))
    der = der if abs(der) <= 4 else 0.0
    a, c = np.abs(GRADOS - der) <= 3.1, (GRADOS - der >= 8) & (GRADOS - der <= 20)
    out = []
    for e, q in zip(E, cajas):
        if e is None:
            out.append((0.0, 0.0))
            continue
        out.append((float(np.log(e[c].max() / e[a].max())), min(3.0, 1.15 * len(PALOS.findall(q[4])) ** .5)))
    return out


def decidir(med, renglones, k=6.0, piso=-.08, textos=None):
    """Por tramo de renglones seguidos, el reparto más verosímil entre palabras derechas y cursivas (Viterbi). Una palabra sola
    en cursiva («el *input*») alcanza cuando se despega de todas las derechas de la hoja."""
    out = [False] * len(med)
    v = sorted(m for m, p in med if p >= 1.6)
    centro = v[len(v) // 2] if v else -.25
    ancho = max(.06, 1.48 * sorted(abs(m - centro) for m in v)[len(v) // 2]) if v else .1
    firme = max(.1, centro + 4.2 * ancho)
    i = 0
    while i < len(med):
        j = i
        while j < len(med) and renglones[j] == renglones[i]:
            j += 1
        D, C, tr = 0.0, -CAMBIO, []
        for m, p in med[i:j]:
            v = max(-7.0, min(12.0 if m >= firme else 4.0, k * (m - piso) * p * 2))
            d2, c2 = max((D, 0), (C - CAMBIO, 1)), max((C, 1), (D - CAMBIO, 0))
            tr.append((d2[1], c2[1]))
            D, C = d2[0] - v / 2, c2[0] + v / 2
        e = 1 if C > D else 0
        for q in range(j - 1, i - 1, -1):
            out[q] = bool(e)
            e = tr[q - i][e]
        q = i
        while q < j:                                             # «*acting out* es»: en la punta de un tramo, las que no dicen nada van derechas
            z = q
            while z < j and out[z]:
                z += 1
            for lado in (range(q, z), range(z - 1, q - 1, -1)):
                for w in lado:                                   # un número solo tampoco: «*Anuario*, 12»
                    if med[w][1] > 0 and (not textos or any(x.isalpha() for x in textos[w])):
                        break
                    out[w] = False
            q = max(z, q + 1)
        i = j
    return out


# ---------------------------------------------------------------- en el texto
def de_tramos(sp):
    """Renglón digital: [(palabra, ¿cursiva?, ())] según la letra de cada tramo."""
    if not any(es_cursiva(s) for s in sp):
        return [(w, False, ()) for w in ''.join(s['text'] for s in sp).split()]
    out, w, n = [], '', 0
    for s in sp:
        c = es_cursiva(s)
        for x in s['text']:
            if x.isspace():
                if w:
                    out.append((w, n > len(w) / 2, ()))
                w, n = '', 0
            else:
                w += x
                n += c
    if w:
        out.append((w, n > len(w) / 2, ()))
    return out


def en_hoja(rs, tess, hoja, altura):
    """Mide las palabras de una página leída de la imagen y anota en cada renglón cuáles están en cursiva. «tess»: las palabras
    con su caja, que dicen dónde empieza y termina cada una; donde Tesseract no vio nada se usa la altura del renglón."""
    if not hoja:
        return
    g, k = hoja
    caj = {}
    for w in tess:
        caj.setdefault(int((w[1] + w[3]) / 2 // 12), []).append(w)
    cajas, ren, lug, g0, ant = [], [], [], 0, None                # «ren»: el tramo de renglones seguidos, porque una cursiva sigue abajo
    for i, r in enumerate(rs):
        if not r.get('l') or isinstance(r.get('b'), tuple) and r['b'][1:2] == (9,):
            continue
        al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
        if ant and (ant['b'] != r['b'] or not -.3 * al < r['y0'] - ant['y0'] < 2.6 * al or min(ant['x1'], r['x1']) < max(ant['x0'], r['x0'])):
            g0 += 1
        ant = r
        for j, q in enumerate(r['l']):
            x0, x1, t = q[:3]
            yc = altura(r['eje'], (x0 + x1) / 2)
            y0, y1 = yc - .62 * al, yc + .62 * al
            m = None
            for f in range(int((yc - 8) // 12), int((yc + 8) // 12) + 1):
                for w in caj.get(f, ()):
                    s = min(x1, w[2]) - max(x0, w[0])
                    if s > .6 * max(x1 - x0, w[2] - w[0]) and abs((w[1] + w[3]) / 2 - yc) < .6 * al and w[3] - w[1] < 2.2 * al and (m is None or s > m[0]):
                        m = (s, w)
            if m:
                x0, y0, x1, y1 = m[1][:4]
            cajas.append((x0 * k, y0 * k, x1 * k, y1 * k, t))
            ren.append(g0)
            lug.append((i, j))
    if len(cajas) < 8:
        return
    si = decidir(medir(g, cajas), ren, textos=[c[4] for c in cajas])
    if sum(si) > .75 * len(si) and len(si) > 60:                 # toda la hoja inclinada: es la letra del libro, o una foto torcida
        si = [False] * len(si)
    n = len(si)
    for a in range(n):                                           # las letras sueltas no se pueden medir: en la punta de un tramo, no son
        if si[a] and len(nuc(cajas[a][4])) < 2:
            ini, fin = a == 0 or ren[a - 1] != ren[a], a == n - 1 or ren[a + 1] != ren[a]
            antes, des = not ini and si[a - 1], not fin and si[a + 1]
            if not antes and re.match(r'[A-ZÁÉÍÓÚÑ]\.', cajas[a][4]) or not des:
                si[a] = False
    for (i, j), c in zip(lug, si):
        q = rs[i]['l'][j]
        rs[i]['l'][j] = (q[0], q[1], q[2], q[3] if len(q) > 3 else False, c, *q[5:])


def de_renglon(r):
    """[(palabra, ¿cursiva?, (número de palabra en duda,) o ())] de un renglón."""
    if r.get('l'):
        return [(p, bool(q[4]) if len(q) > 4 else False, tuple(q[5:6]) if n == 0 else ()) for q in r['l'] for n, p in enumerate(q[2].split())]
    return list(r.get('it') or ())


BORDE = re.compile(r'^([^\w]*)(.*?)([^\w]*)$', re.S)


def _enteras(it):
    """Las palabras de los renglones, con las cortadas por el guion ya unidas: [(letras, ¿cursiva?, dudas)]."""
    src = []
    for w, c, d in it:
        if src and re.search(r'\w[-¬]$', src[-1][0]) and w[:1].islower():
            src[-1] = (src[-1][0][:-1] + w, src[-1][1] or c, src[-1][2] + d)
        else:
            src.append((w, c, d))
    return [(n, c, d) for n, c, d in ((nuc(w), c, d) for w, c, d in src) if n]


def _lugar(ws, src):
    """A qué palabra de los renglones corresponde cada palabra del párrafo terminado: {lugar en el párrafo: lugar en src}."""
    idx = [i for i, w in enumerate(ws) if nuc(w)]
    u, v = [nuc(ws[i]) for i in idx], [x[0] for x in src]
    if u == v:
        return dict(zip(idx, range(len(src))))
    de = {}
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, u, v, autojunk=False).get_opcodes():
        for n, a in enumerate(range(a0, a1)):
            if b1 > b0:
                de[idx[a]] = b0 + n if op == 'equal' else b0 + min(b1 - b0 - 1, n * (b1 - b0) // (a1 - a0))
    return de


def dudas(t, it):
    """Dónde quedó cada palabra en duda: {número de la duda: lugar de la palabra en el párrafo}."""
    if not any(d for _, _, d in it):
        return {}
    src, out = _enteras(it), {}
    for i, j in _lugar(t.split(' '), src).items():
        for d in src[j][2]:
            out.setdefault(d, i)
    return out


def poner(t, it):
    """El párrafo con sus cursivas entre asteriscos. «it»: las palabras como estaban en los renglones, con su letra; el texto ya
    pasó por arreglos (guiones unidos, tildes), así que se busca a cuál corresponde cada una."""
    if not any(c for _, c, _ in it):
        return t
    src, ws = _enteras(it), t.split(' ')
    si = {i: src[j][1] for i, j in _lugar(ws, src).items()}
    for i, w in enumerate(ws):                                   # rayas y signos sueltos: cursivos si están entre cursivas
        if i not in si:
            si[i] = bool(w) and si.get(i - 1, False) and any(si.get(j, False) for j in range(i + 1, min(len(ws), i + 2)))
    out, i = [], 0
    while i < len(ws):
        if not si[i] or not nuc(ws[i]):
            out.append(ws[i])
            i += 1
            continue
        j = i
        while j + 1 < len(ws) and si[j + 1]:
            j += 1
        while not nuc(ws[j]):
            j -= 1
        x = ' '.join(ws[i:j + 1])
        a, m, z = BORDE.match(x).groups()
        m2 = re.match(r'^[)\]»”"’]+', z)                         # lo que se abrió adentro se cierra adentro
        if m2 and any(c in m for c in '([«“'):
            m, z = m + m2.group(), z[m2.end():]
        out.append(f'{a}*{m}*{z}' if m else x)
        i = j + 1
    return ' '.join(out)
