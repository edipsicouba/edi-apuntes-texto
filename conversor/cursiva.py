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
NEGRA = re.compile(r'bold|black|heavy|negrit|semibold|extrabd|demi(?!light)|(?:^|[-,_ ])(?:bd|blk|hv|sb|xbd|bdcn|blkcn|bdit|blkit|b|bi|bo|boldmt)(?:$|[-,_ \d]|cn|it|mt|ps)', re.I)
CLARA = re.compile(r'light|regular|roman|book|normal|medium|thin', re.I)
_NUC = re.compile(r'[^\w]')
PALOS = re.compile(r'[bdfghijklmnpqrtuáíúñüBDEFHIJKLMNPRTUÉÍÚÑ0-9]')         # letras con un trazo derecho: «yo» no dice nada, y «SV» parece inclinada


def nuc(w):
    w = unicodedata.normalize('NFKD', w.lower())
    return _NUC.sub('', ''.join(c for c in w if not unicodedata.combining(c)))


def es_cursiva(span):
    return bool(span['flags'] & 2 or ES.search(span['font'].split('+')[-1]))


def es_negrita(span):
    """Por la letra, o porque el programa la simuló repasándole el borde (rellena y con borde a la vez)."""
    f = span['font'].split('+')[-1]
    return bool(span['flags'] & 16 or NEGRA.search(f) and not (CLARA.search(f) and not re.search('bold|black|negrit', f, re.I)) or (span.get('char_flags') or 0) & 48 == 48)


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
    """Renglón digital: [(palabra, letra, ())] según cada tramo. Letra, sumando: 1 cursiva, 2 subrayada, 4 negrita."""
    if not any(es_cursiva(s) or s.get('sub') or es_negrita(s) for s in sp):
        return [(w, 0, ()) for w in ''.join(s['text'] for s in sp).split()]
    out, w, v = [], '', []
    cierra = lambda: out.append((w, sum(k * (sum(bool(x & k) for x in v) > len(v) / 2) for k in (1, 2, 4)), ()))
    for s in sp:
        k = es_cursiva(s) + 2 * bool(s.get('sub')) + 4 * es_negrita(s)
        for x in s['text']:
            if x.isspace():
                if w:
                    if not v:
                        v = [z for _, z in todas]
                    cierra()
                w, v, todas = '', [], []
            else:
                if not w:
                    todas = []
                w += x
                todas.append((x, k))
                if x.isalnum():                                  # los signos no cuentan: «**2**.» es un 2 en negrita
                    v.append(k)
    if w:
        v = v or [z for _, z in todas]
        cierra()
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
    med = medir(g, cajas)
    for (i, j), (m, peso) in zip(lug, med):                      # la medida queda guardada, por si hay que decidir de nuevo
        rs[i].setdefault('mi', [None] * len(rs[i]['l']))[j] = round(100 * m) if peso else None
    si = decidir(med, ren, textos=[c[4] for c in cajas])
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
        rs[i]['l'][j] = (q[0], q[1], q[2], q[3] if len(q) > 3 else False, int(c) | (int(q[4]) & 2 if len(q) > 4 else 0), *q[5:])


def de_renglon(r):
    """[(palabra, letra, (número de palabra en duda,) o ())] de un renglón."""
    if r.get('l'):
        return [(p, int(q[4]) if len(q) > 4 else 0, tuple(q[5:6]) if n == 0 else ()) for q in r['l'] for n, p in enumerate(q[2].split())]
    return list(r.get('it') or ())


BORDE = re.compile(r'^([^\w]*)(.*?)([^\w]*)$', re.S)


FUNCION = set('de del la el los las lo un una unos unas en al con por para sin sobre entre the of and in to an for on with from le les des du et der die das und von'.split())


def completar(it, ficha=False):
    """La cursiva de un título que se corta en una palabra que no termina nada («*formación del* especialista.») sigue hasta el signo que viene.
    ficha: es una entrada de bibliografía; en el texto de corrido, sigue una palabra nada más."""
    v = list(it)
    si = [bool(int(x[1]) & 1) for x in v]
    fin = re.compile(r'[.,;:)\]»”"?!]$')
    k = 0
    while k < len(v):
        if not si[k]:
            k += 1
            continue
        e = k
        while e + 1 < len(v) and si[e + 1]:
            e += 1
        sig = e + 1
        if e - k >= 2:
            if nuc(v[e][0]).lower() in FUNCION and re.search(r'[.,;:)»”?!]$', v[e - 1][0]):      # «…*pertinentes. Los* terapeutas»: ya es otra cosa
                v[e] = (v[e][0], int(v[e][1]) & ~1) + tuple(v[e][2:])
            elif nuc(v[e][0]).lower() in FUNCION and not fin.search(v[e][0]) and (ficha or e - k >= 4 or any(si[e + 2:e + 3])):
                j = e + 1
                while j < len(v) and j - e <= (5 if ficha else 1) and re.match(r'^[^\W\d_]', v[j][0]):
                    j += 1
                    if fin.search(v[j - 1][0]):
                        break
                if j > e + 1 and (not ficha or fin.search(v[j - 1][0])):
                    for a in range(e + 1, j):
                        v[a] = (v[a][0], int(v[a][1]) | 1) + tuple(v[a][2:])
                    sig = j
            if ficha and k and not fin.search(v[k - 1][0]) and v[k][0][:1].isalpha():      # «(2011) Sistema *Interactivo Multimedia*»
                j = k - 1
                while j > 0 and k - j < 2 and not fin.search(v[j - 1][0]):
                    j -= 1
                if j > 0 and re.search(r'(?:\)|\d)[.:,]?$|[.:”]$', v[j - 1][0]) and re.match(r'^[A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,}', v[j][0]) and not re.match(r'^[A-Z]\.$', v[j - 1][0]) and not any(
                        nuc(v[a][0]).lower() in ('en', 'in', 'rev', 'ver', 'trad', 'véase', 'véanse', 'cf', 'cfr', 'seminario', 'revista', 'diario', 'tesis', 'libro', 'clase', 'traducción', 'diccionario', 'the', 'journal', 'editorial', 'ed') for a in range(j, k)):
                    for a in range(j, k):
                        v[a] = (v[a][0], int(v[a][1]) | 1) + tuple(v[a][2:])
        k = sig
    return v


def _enteras(it):
    """Las palabras de los renglones, con las cortadas por el guion ya unidas: [(letras, ¿cursiva?, dudas)]."""
    src = []
    for w, c, d in it:
        if src and re.search(r'\w[-¬]$', src[-1][0]) and w[:1].islower():
            src[-1] = (src[-1][0][:-1] + w, src[-1][1] | c, src[-1][2] + d)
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


def _envolver(ws, si, bit, limites, abre, cierra, borde):
    """Pone «abre» y «cierra» alrededor de cada tramo de palabras con ese «bit». Un tramo se corta donde cambia alguno de los «limites»: las
    marcas van siempre una adentro de la otra. «borde»: los signos de las puntas quedan afuera."""
    i = 0
    while i < len(ws):
        if not si[i] & bit or not nuc(ws[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(ws) and si[j + 1] & bit and si[j + 1] & limites == si[i] & limites:
            j += 1
        while not nuc(ws[j]):
            j -= 1
        if borde:
            a, m, z = BORDE.match(' '.join(ws[i:j + 1])).groups()
            m2 = re.match(r'^[)\]»”"’]+', z)                     # lo que se abrió adentro se cierra adentro
            if m2 and any(c in m for c in '([«“'):
                z = z[m2.end():]
            if i == 0 and j == len(ws) - 1:                      # todo el párrafo: con su punto
                z = ''
            if m:
                ws[i] = a + abre + ws[i][len(a):]
                ws[j] = ws[j][:len(ws[j]) - len(z)] + cierra + z
        else:
            ws[i] = abre + ws[i]
            ws[j] += cierra
        i = j + 1


def poner(t, it, sin=0, html=False):
    """El párrafo con sus cursivas entre asteriscos, sus negritas entre dos asteriscos y lo subrayado entre <u> y </u>. «it»: las palabras
    como estaban en los renglones, con su letra; el texto ya pasó por arreglos (guiones unidos, tildes), así que se busca a cuál corresponde
    cada una. «sin»: letras que no se marcan (en un título, la negrita). «html»: adentro de una etiqueta los asteriscos no valen."""
    C, D, N, M = ('<em>', '</em>', '<strong>', '</strong>') if html else ('*', '*', '**', '**')
    if not any(int(c) & ~sin for _, c, _ in it):
        return t
    src, ws = _enteras(it), t.split(' ')
    si = {i: int(src[j][1]) & ~sin for i, j in _lugar(ws, src).items()}
    for i, w in enumerate(ws):                                   # rayas y signos sueltos: como las palabras que tienen a los costados
        if i not in si:
            si[i] = si.get(i - 1, 0) & si.get(i + 1, 0) if w else 0
    # la viñeta y los guiones del principio no llevan marca
    _envolver(ws, si, 1, 6, C, D, True)
    # BORDE no reconoce los asteriscos ya puestos como parte de la palabra: la negrita se pone por palabras enteras, sin los signos del final
    i = 0
    while i < len(ws):
        if not si[i] & 4 or not nuc(ws[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(ws) and si[j + 1] & 4 and si[j + 1] & 2 == si[i] & 2:
            j += 1
        while not nuc(ws[j]):
            j -= 1
        a = re.match(r'^[(\[«“"¿¡‘]*', ws[i]).group()
        z = re.search(r'[.,;:)\]»”"’…]*$', ws[j]).group()
        m2 = re.match(r'^[)\]»”"’]+', z)
        if m2 and any(c in ' '.join(ws[i:j + 1])[len(a):] for c in '([«“'):
            z = z[m2.end():]
        if j == len(ws) - 1:
            z = ''
        elif z[:1] == ':' or z[:1] == '.' and i <= 1:            # «**Objetivo:** …»: los dos puntos de un título van con él
            z = z[1:]
        ws[i] = a + N + ws[i][len(a):]
        ws[j] = ws[j][:len(ws[j]) - len(z)] + M + z
        i = j + 1
    _envolver(ws, si, 2, 0, '<u>', '</u>', False)
    return ' '.join(ws)
