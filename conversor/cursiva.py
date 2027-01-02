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


def _mediana(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def _poner_bit(r, j, si=True):
    w = r['l'][j]
    b = int(w[4]) if len(w) > 4 else 0
    r['l'][j] = tuple(w[:3]) + (w[3] if len(w) > 3 else False, b | 1 if si else b & ~1) + tuple(w[5:])


def por_texto(pags, es=None):
    """Con todo el texto a la vista se sabe cuánto se inclina su letra derecha y cuánto su cursiva. Con eso: la hoja, el epígrafe o el renglón
    entero en cursiva, que mirando una hoja sola parece «la letra del libro», y la palabra suelta que se despega («en *Logos*», «la acción *enlacen*»).
    es: ¿es una palabra castellana? Devuelve cuántas palabras cambió."""
    rs = []
    for p, q in enumerate(pags):
        if q.get('k') == 'c':
            for b in q['bs']:
                for r in b:
                    if r.get('l') and r.get('mi') and len(r['mi']) == len(r['l']):
                        v = []
                        for w, m in zip(r['l'], r['mi']):
                            n = nuc(w[2])
                            baja = bool(re.search(r'[a-zà-ÿ]{2}', w[2]))
                            v.append((m if m is not None and len(n) >= 4 and baja else None, bool(len(w) > 4 and int(w[4]) & 1), n))
                        rs.append((p, r, v))
    rom = [m for _, _, v in rs for m, it, _ in v if m is not None and not it]
    ita = [m for _, _, v in rs for m, it, _ in v if m is not None and it]
    if len(rom) < 300:
        return 0
    r0 = _mediana(rom)
    s = max(5.0, 1.48 * _mediana([abs(m - r0) for m in rom]))
    i0 = _mediana(ita) if len(ita) >= 12 else None
    if i0 is None or i0 < r0 + 25:
        i0 = r0 + max(45, 5.5 * s)                               # casi no hay cursiva: solo lo que no deja dudas
        firme = 1.0
    else:
        firme = .75
    if s > .3 * (i0 - r0):                                       # las medidas bailan demasiado: una fotocopia mala
        return 0
    f = lambda m: (m - r0) / (i0 - r0)
    n = 0
    torcida = {}                                                 # hojas combadas, con muchas palabras a medio camino
    for p, _, v in rs:
        a = torcida.setdefault(p, [0, 0])
        a[0] += sum(m is not None for m, _, _ in v)
        a[1] += sum(m is not None and not it and .3 < f(m) < .62 and m - r0 > 2.5 * s for m, it, _ in v)
    enteros = set()
    for k, (p, r, v) in enumerate(rs):
        g = [f(m) for m, _, _ in v if m is not None]
        if sum(it for m, it, _ in v if m is not None) > .4 * len(g):
            continue                                             # ya la tiene marcada: lo que falta son los nombres y los números de al lado, que no son
        if len(g) >= 3 and .62 <= _mediana(g) < 1.8 and sum(x > .5 for x in g) >= .75 * len(g) or len(g) == 2 and min(g) >= .8 and max(g) < 1.8:
            enteros.add(k)
    for k, (p, r, v) in enumerate(rs):
        if k not in enteros and {k - 1, k + 1} <= enteros and all(f(m) > .45 for m, _, _ in v if m is not None) and not any(it for _, it, _ in v):
            enteros.add(k)                                       # un renglón corto entre dos en cursiva
    for k in sorted(enteros):
        p, r, v = rs[k]
        if all(it for _, it, x in v if x):
            continue
        der = [j for j, (m, _, x) in enumerate(v) if m is not None and len(x) >= 5 and f(m) < .25]      # «*La interpretación de los sueños*, Buenos Aires»: lo que está derecho queda derecho
        fin = len(v)
        if der and len(v) - der[0] <= 4 and all(j in der or v[j][0] is None for j in range(der[0], len(v))):
            fin = der[0]
        elif der:
            continue
        for j in range(fin):
            if not v[j][1] and v[j][2]:
                _poner_bit(r, j)
                n += 1
    for k, (p, r, v) in enumerate(rs):
        if k in enteros or torcida[p][0] >= 40 and torcida[p][1] > .04 * torcida[p][0] + 2:
            continue
        for j, (m, it, x) in enumerate(v):
            if it or not x:
                continue
            w = r['l'][j][2]
            junto = j and v[j - 1][1] or j + 1 < len(v) and v[j + 1][1]
            if m is None:                                        # «*Curso 1975-1976*»: un número, con la palabra de al lado en cursiva
                a = r['mi'][j]
                if a is not None and junto and re.search(r'\d{3}', x) and not re.search(r'[a-z]', x) and j and v[j - 1][1] and not re.search(r'[,;:.)]$', r['l'][j - 1][2]) and f(a) >= .9:
                    _poner_bit(r, j)
                    n += 1
                continue
            cerca = [f(u) for u, z, _ in v[max(0, j - 2):j] + v[j + 1:j + 3] if u is not None and not z]
            if not cerca and not junto or any(u > .5 for u in cerca):
                continue
            z = (m - r0) / s
            aparte = bool(re.match(r'^[«“"(\[{‘]', w) and re.search(r'[»”")\]}’][.,;:]*$', w)) or junto or bool(es) and len(x) >= 5 and not w[:1].isupper() and not es(re.sub(r'^\W+|\W+$', '', w).lower())
            if f(m) >= firme + (.1 if x[:1] in 'fj' else 0) and z >= 4 or aparte and firme < 1 and f(m) >= .6 and z >= 3.5:
                _poner_bit(r, j)
                n += 1
    return n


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


def llaves(ps, es):
    """La palabra del original entre llaves, «{*Regression*}», que va siempre en cursiva: si en el texto casi todas lo están, las otras también.
    es: ¿es una palabra castellana?"""
    g = []
    for x in ps:
        it = x.get('it') or []
        for i, q in enumerate(it):
            if '{' in q[0]:
                j = next((j for j in range(i, min(len(it), i + 4)) if '}' in it[j][0]), None)
                if j is not None:
                    ws = [nuc(it[k][0]) for k in range(i, j + 1)]
                    if all(ws) and not any(es(re.sub(r'[^\w]', '', it[k][0]).lower()) for k in range(i, j + 1)):
                        g.append((x, i, j, sum(int(it[k][1]) & 1 for k in range(i, j + 1)) * 2 > j - i + 1))
    if len(g) < 4 or sum(s for *_, s in g) < .5 * len(g):
        return 0
    for x, i, j, _ in g:
        x['it'] = list(x['it'])
        for k in range(i, j + 1):
            x['it'][k] = (x['it'][k][0], int(x['it'][k][1]) | 1) + tuple(x['it'][k][2:])
    return sum(not s for *_, s in g)


SIGLAS = re.compile(r'^[\[(«]?(GW|GS|SA|SE|AE|EA|BN|SR|RP|SKSN|CP)[,.]?$')
SISTEMAS = re.compile(r'^[\[(«]?(?:Icc|Prcc|Cc|P-Cc|Mn|P|Hz)[)\]».,;:]*$')
ANIO_LETRA = re.compile(r'^[(\[]?1[89]\d\d[a-z][)\],.;:]*$')


def amorrortu(ps):
    """La edición de Amorrortu de las obras de Freud: «[Cf. «Lo ominoso» (1919*h*), *AE*, **17**, pág. 241.]». Las siglas y la letra del año van siempre en cursiva, el tomo en negrita."""
    todo = ' '.join(x['t'] for x in ps)
    return len(re.findall(r'\bAE, \d{1,2}, págs?\.', todo)) >= 3 and bool(re.search(r'\{[^{}]{2,60}\}|Strachey|Nota agregada', todo))


def de_amorrortu(ps):
    n = 0
    its = [(x, x.get('it') or []) for x in ps]
    marcas = sum(int(q[1]) & 1 for _, it in its for q in it if SIGLAS.match(q[0]))
    if not marcas or not amorrortu(ps):
        return 0
    sis = [int(q[1]) & 1 for _, it in its for q in it if SISTEMAS.match(q[0]) and not re.match(r'^\W*P\W*$', q[0])]
    sis = sum(sis) >= 3 and sum(sis) >= .1 * len(sis)
    for x, it in its:
        t = re.sub(r'(?<=\d{4}, )(\d) (?=ed\.)', r'\1ª ', x['t']) if 'ª ed.' in x['t'] else x['t']
        if 'Advertencia sobre la edición en castellano»' in t:
            t = re.sub(r'^(?=\{Cf\. la)', '* ', re.sub(r'(?<= y )(?:7|1|n|ñ|m|r)\.? (?=\d{1,2}\.\})', 'n. ', t))
        if t != x['t']:
            x['t'] = t
            n += 1
        cam = {}
        for i, q in enumerate(it):
            b = int(q[1])
            sig = it[i + 1][0] if i + 1 < len(it) else ''
            if SIGLAS.match(q[0]) and (re.match(r'^\d{1,2}[,.;]?$', sig) or sig.startswith('(') and i + 3 < len(it) and it[i + 2][0].startswith('vol')):
                cam[i] = b | 1
                k = i + 1 if sig[:1].isdigit() else i + 3
                if k < len(it) and re.match(r'^\d{1,2}[,.;]?$', it[k][0]) and (k + 1 >= len(it) or re.match(r'^(?:págs?|n[°º]|parte|cap)', it[k + 1][0]) or it[k][0].endswith(',')):
                    cam[k] = (int(it[k][1]) | 4) & ~1
            elif ANIO_LETRA.match(q[0]) and not (b & 1 and 0 < i < len(it) - 1 and int(it[i - 1][1]) & int(it[i + 1][1]) & 1 and not re.match(r'^[(\[]', q[0])):
                cam[i] = (b | 8) & ~1
            elif re.fullmatch(r'\W*(?:supra|infra)\W*', q[0]) or re.fullmatch(r'\[(?:Agregado|Nota)', q[0]) and re.fullmatch(r'en|agregada', sig) or q[0] == 'agregada' and i and it[i - 1][0] == '[Nota':
                cam[i] = b | 1                                   # «[*Agregado* en 1915:]», «cf. *supra*, pág. 41»
            elif i >= 2 and ANIO.match('(' + it[0][0].strip('()') + ')') and re.fullmatch(r'\d{1,2},', q[0]) and re.match(r'^(?:págs?\.|n[°º])', sig) and it[i - 1][0].endswith(','):
                cam[i] = (b | 4) & ~1                            # «1894 *Neurol. Zbl.*, **13**, nº 10, págs. 362-4»
            elif sis and SISTEMAS.match(q[0]) and not (0 < i < len(it) - 1 and int(it[i - 1][1]) & int(it[i + 1][1]) & 1):
                if not re.match(r'^\W*P\W*$', q[0]) or i and re.fullmatch(r'(?:sistemas?|de|del|la|las|el|los|y|entre|a|al)', it[i - 1][0]) and not re.match(r'^[A-Z]\.', sig):
                    cam[i] = b | 1
        for i, b in cam.items():
            if b != int(it[i][1]):
                if x['it'] is it:
                    x['it'] = list(it)
                x['it'][i] = (it[i][0], b) + tuple(it[i][2:])
                n += 1
    return n


def siglas(ps):
    """«*GW*, **8**»: las siglas de las ediciones de Freud van en cursiva; si en casi todo el texto lo están, las que quedaron sin marcar también."""
    g = []
    for x in ps:
        it = x.get('it') or []
        for i, q in enumerate(it):
            if SIGLAS.match(q[0]) and i + 1 < len(it) and (re.match(r'^\d{1,2}[,.;]?$', it[i + 1][0]) or it[i + 1][0].startswith('(') and i + 3 < len(it) and it[i + 2][0].startswith('vol')):
                g.append((x, i, int(q[1]) & 1))
    if len(g) < 4 or sum(s for *_, s in g) < .5 * len(g):
        return 0
    for x, i, s in g:
        if not s:
            x['it'] = list(x['it'])
            x['it'][i] = (x['it'][i][0], int(x['it'][i][1]) | 1) + tuple(x['it'][i][2:])
    return sum(not s for *_, s in g)


ANIO = re.compile(r'^[(\[](?:1[89]|20)\d\d[a-z]?[)\]][.,;:]*$')
SIN_LUGAR = set('la las los el un una unos unas su sus lo le les mi tu este esta estos estas ese esa esos cada todo toda todos todas otro otra otros otras qué que quien quién cualquier nuestro nuestra algún alguna ningún ninguna dicho dicha partir través pesar menudo veces'.split())


def anios(ps):
    """«*Tres ensayos de teoría sexual* (1905d), *AE*, **7**»: el año entre paréntesis no es parte del título."""
    n = 0
    for x in ps:
        it = x.get('it') or []
        si = [int(q[1]) & 1 for q in it]
        if sum(si) < 2 or sum(si) > .8 * len(si):
            continue
        for i, q in enumerate(it):
            if si[i] and ANIO.match(q[0]) and i and si[i - 1]:
                x['it'] = list(x['it'])
                x['it'][i] = (q[0], int(q[1]) & ~1) + tuple(q[2:])
                n += 1
    return n


def objeto_a(ps):
    """El objeto *a* de Lacan: una letra sola no alcanza para medirle la inclinación, pero la frase no deja dudas («el objeto a», «el a imaginario», «i(a)»)."""
    todo = ' '.join(x['t'] for x in ps)
    if len(re.findall(r'\b[Oo]bjetos? a\b(?! (?:la|las|los|el|un|una|su|sus)\b)', todo)) + len(re.findall(r"\bi'?\(a\)|\(a\)|\b(?:el|del|un) a\b", todo)) < 3 or len(re.findall(r'Lacan|\b(?:del|al|el|gran) Otro\b', todo)) < 5:
        return 0
    n = 0
    for x in ps:
        it = x.get('it') or []
        for i, q in enumerate(it):
            if q[0].strip('.,;:)»”"(«“\'’') != 'a' or int(q[1]) & 1 or not i:
                continue
            ant, sig = nuc(it[i - 1][0]), nuc(it[i + 1][0]) if i + 1 < len(it) else ''
            fin = not re.search(r'[a-z]$', q[0])
            if it[i - 1][0][-1:] in '.,;:' or not fin and (sig in SIN_LUGAR or re.search(r'(?:ar|er|ir|arse|erse|irse|arlo|arla|erlo|erla)$', sig)):
                continue
            if ant in ('objeto', 'objetos', 'pequeño', 'petit') or ant in ('el', 'del', 'un', 'al') and sig not in ('priori', 'posteriori') or ant == 'como' and sig in ('imaginario', 'minúscula'):
                x['it'] = list(x['it'])
                x['it'][i] = (q[0], int(q[1]) | 1) + tuple(q[2:])
                n += 1
    return n


CIUDAD = re.compile(r'^(?:Madrid|Barcelona|Buenos|Bs|México|Mexico|London|Londres|París|Paris|Bogotá|Lima|Caracas|Montevideo|Rosario|Córdoba|Bilbao|Valencia|Sevilla'
                    r'|Washington|Boston|Chicago|Cambridge|Oxford|Berlin|Berlín|Leipzig|Wien|Viena|Roma|Milán|Milano|Ginebra|Nueva|New|San|La|Santiago|Filadelfia|Philadelphia'
                    r'|Siglo|Paidós|Paidos|Amorrortu|Gedisa|Kairós|Herder|Manantial|FCE|Eudeba|EUDEBA|Alianza|Taurus|Grijalbo|Morata|Losada|Jossey-Bass|Wiley|Guilford|Routledge'
                    r'|Springer|Biblioteca|Fondo)[,.:;]?$')
DE_A_DOS = {'Siglo': 'XX', 'Biblioteca': 'Nueva', 'Fondo': 'de', 'Buenos': 'Aires', 'Bs': 'As', 'Nueva': 'York', 'New': 'York', 'San': 'Francisco', 'La': 'Plata'}


def sin_cola(ps):
    """La cursiva de un título no sigue en el número de página, en el año ni en la ciudad: «*Ibid.*, pág. 128», «*Los crímenes de la paz*, México, Siglo XXI»."""
    n = 0
    for x in ps:
        it = x.get('it') or ()
        if len(it) < 3 or not any(int(w[1]) & 1 for w in it) or all(int(w[1]) & 1 for w in it if nuc(w[0])):
            continue
        k, nuevo = 0, None
        while k < len(it):
            if not int(it[k][1]) & 1:
                k += 1
                continue
            e = k
            while e + 1 < len(it) and int(it[e + 1][1]) & 1:
                e += 1
            corte, num = None, 0
            for j in range(k + 1, e + 1):
                w, a = it[j][0], it[j - 1][0]
                resto = [z[0] for z in it[j:e + 1]]
                if re.fullmatch(r'[(\[]?(?:[Pp]ágs?|[Pp]ags?|pp?)\.?', w) and (j == e or re.match(r'^[\dIVXLCivxlc]+', it[j + 1][0])) or re.fullmatch(r'pp?\.\d+.*|págs?\.\d+.*', w):
                    corte = j
                elif re.match(r'^\d', w) and all(re.fullmatch(r'[(\[]?\d[\d.,;:()/–-]*', z) for z in resto):      # «Family Process, 18, 3-28, 1979»: el tomo puede ir en cursiva; lo demás, no
                    corte = j + (1 if re.search(r'[^\W\d][,.]?$', a) and not re.fullmatch(r'[(\[]?(?:1[5-9]|20)\d\d\D*', w) and len(resto) > 1 else 0) if len(resto) > 1 or re.fullmatch(r'(?:1[5-9]|20)\d\d\D*', w) and re.search(r'[,.]$', a) else None
                elif re.search(r'[,.:]["”»]?$', a) and CIUDAD.match(w) and len(resto) <= 9 and j - k >= 2:
                    c0 = re.sub(r'\W', '', w)
                    if c0 not in DE_A_DOS or j < e and re.match(DE_A_DOS[c0], it[j + 1][0]):
                        corte = j
                if corte is not None:
                    break
            if corte is not None and corte <= e:
                nuevo = nuevo or list(it)
                for j in range(corte, e + 1):
                    nuevo[j] = (nuevo[j][0], int(nuevo[j][1]) & ~1) + tuple(nuevo[j][2:])
                n += 1
            k = e + 1
        if nuevo:
            x['it'] = nuevo
    return n


NO_TITULO = set("""En De Del Por Para Con Según Como Cf Cfr Véase Ver Y E Pero Al A Desde Sobre Entre Hacia Ya No Si Es Son Dice Trad Traducción Trans Vol Tomo Cap Pág In And Und Et Op Ibid Idem
    Apud También Asimismo Además Artículo Libro Revista Texto""".split())
NUMERADOS = set('Escritos Seminario Seminarios Libro Tomo Parte Volumen Estudios Lecturas Conferencias Ensayos Cuadernos Écrits Séminaire Livre'.split())
VACIAS = set('y o e u a de del la el los las un una en por para con sin que se su sus lo al es no ni si tanto como más pero ya es decir esto eso'.split())


_pela = lambda w: re.sub(r'^\W+|\W+$', '', w)


def titulos(ps):
    """Los títulos de la bibliografía van en cursiva enteros: «El yo y *la realidad en la teoría psicoanalítica*», «*Entre París y Buenos* Aires», «en *Escritos* 1.»,
    «[Vigilar y *castigar*, México». Y una negrita que solo toma «4 y, por tanto,» es una mancha."""
    n = 0
    for x in ps:
        it = x.get('it') or ()
        if len(it) < 4:
            continue
        nuevo, t = None, ' '.join(w[0] for w in it)
        ref = bool(re.match(r"^(?:[-•*–]\s*|\[?\d{1,3}[\].)]\s*)?(?:[A-ZÁÉÍÓÚÑ]\. ?)*[A-ZÁÉÍÓÚÑ][\w’'-]+,? ", t)) and bool(re.search(r'(?:1[5-9]|20)\d\d', t) or re.match(r'^\d{1,3}\. (?:[A-ZÁÉÍÓÚÑ]\.|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+ [A-ZÁÉÍÓÚÑ])', t)) and len(it) < 90
        k = 0
        while k < len(it):
            if not int(it[k][1]) & 1:
                k += 1
                continue
            e = k
            while e + 1 < len(it) and int(it[e + 1][1]) & 1:
                e += 1
            reales = sum(bool(nuc(w[0])) for w in it[k:e + 1])
            pone = []
            if e > k and e + 1 < len(it) and _pela(it[e][0]) + ' ' + _pela(it[e + 1][0]) in ('New York', 'New Haven', 'New Jersey', 'Buenos Aires', 'Nueva York', 'La Plata', 'La Habana', 'San Pablo', 'Río de', 'Los Angeles', 'Los Ángeles', 'San Francisco') and re.search(r'[.,:;]["”»]?$', it[e - 1][0]):
                nuevo = nuevo or list(it)                        # «*Diffusion of Innovations. New* York: Free Press»
                nuevo[e] = (nuevo[e][0], int(nuevo[e][1]) & ~1) + tuple(nuevo[e][2:])
                n += 1
                k = e + 1
                continue
            # el final
            if e + 1 < len(it) and not re.search(r'[.,;:)»”?!\]]$', it[e][0]):
                w = it[e + 1][0]
                if _pela(it[e][0]) in NUMERADOS and re.fullmatch(r'\d{1,2}[.,;:)]?', w):
                    pone.append(e + 1)
                elif ref and reales >= 3 and re.match(r'^[^\W\d_]', w) and not CIUDAD.match(w) and _pela(w) not in NO_TITULO and _pela(w).lower() not in ('en', 'in', 'ed', 'eds', 'trad', 'vol', 'op', 'pp', 'pág', 'págs', 'por', 'y', 'and'):
                    if re.search(r'[.,;:?!]$', w) or e + 2 == len(it):
                        pone.append(e + 1)
                    elif _pela(w).lower() in VACIAS and e + 2 < len(it) and re.fullmatch(r'[a-záéíóúñü]+[.,;:?!]', it[e + 2][0]):
                        pone += [e + 1, e + 2]
            # el principio
            if (ref or k and '[' in ''.join(w[0] for w in it[max(0, k - 3):k])) and reales >= (3 if ref else 1) and re.match(r'^[a-záéíóúñ]', it[k][0]):
                j, v = k - 1, []
                while j >= 0 and len(v) < 4 and not re.search(r'[.,:;)»”\]]$', it[j][0]) and nuc(it[j][0]) and not re.search(r'\d', it[j][0]):
                    v.append(j)
                    if re.match(r'^[\[«“(]', it[j][0]):
                        break
                    j -= 1
                if 0 < len(v) < 4 and j >= 0 and re.match(r'^[\[¿¡«“(]*[A-ZÁÉÍÓÚÑ]', it[v[-1]][0]) and _pela(it[v[-1]][0]) not in NO_TITULO and not re.match(r'^[«“(]', it[v[-1]][0]) and (ref or it[v[-1]][0][:1] == '[') and not re.search(r'\]$', it[v[-1]][0]):
                    pone += v
            if pone:
                nuevo = nuevo or list(it)
                for j in pone:
                    nuevo[j] = (nuevo[j][0], int(nuevo[j][1]) | 1) + tuple(nuevo[j][2:])
                n += 1
            k = e + 1
        it = nuevo or it
        fuertes = [bool(int(w[1]) & 4) for w in it]
        if any(fuertes) and sum(fuertes) < .3 * len(it):
            k = 0
            while k < len(it):
                e = k
                while e < len(it) and fuertes[e]:
                    e += 1
                if k < e <= k + 6 and k and not re.search(r'[.:!?…][)»”]*$', it[k - 1][0]) and not any(w[0] != w[0].lower() for w in it[k:e]) and all(_pela(w[0]).lower() in VACIAS or re.fullmatch(r'\W*\d{0,2}\W*', w[0]) for w in it[k:e]) and any(_pela(w[0]).lower() in VACIAS for w in it[k:e]):
                    nuevo = nuevo or list(it)
                    for j in range(k, e):
                        nuevo[j] = (nuevo[j][0], int(nuevo[j][1]) & ~4) + tuple(nuevo[j][2:])
                    n += 1
                k = max(e, k + 1)
        if nuevo:
            x['it'] = nuevo
    return n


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
        while j + 1 < len(ws) and si[j + 1] & bit and si[j + 1] & limites == si[i] & limites and not (borde and ws[j + 1][:1] == '{'):      # «*de reflujo* {*rückläufig*}»
            j += 1
        while not nuc(ws[j]):
            j -= 1
        if borde:
            a, m, z = BORDE.match(' '.join(ws[i:j + 1])).groups()
            m2 = re.match(r'^[)\]»”"’]+', z)                     # lo que se abrió adentro se cierra adentro
            if m2 and any(c in m for c in '([«“'):
                z = z[m2.end():]
            if i == 0 and j == len(ws) - 1 and not (a[-1:] == '(' and z[:1] == ')'):      # todo el párrafo: con su punto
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
    for i, w in enumerate(ws):                                   # «(1905*d*)»: la letra del año, en Amorrortu
        if si[i] & 8 and not si[i] & 5:
            ws[i] = re.sub(r'(\d{4})([a-z])(?![a-z])', lambda m: m[1] + C + m[2] + D, w, count=1)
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
