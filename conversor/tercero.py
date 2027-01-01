"""Más lectores para las palabras en duda (1/1/2027, programa 6).

Tesseract y la red neuronal leen igual casi todas las palabras. Las que no, y las que los dos leyeron igual pero no existen, se
muestran a otros lectores (docTR: CRNN, PARSeq y ViTSTR, redes abiertas con licencia Apache 2.0), que miran la palabra sola,
recortada de la hoja. Si los dos primeros la confirman no hace falta el tercero. Lo que dicen sirve para dos cosas, medidas con textos conocidos que se ensuciaron a propósito:

  · saber cuáles están bien: si confirman la palabra elegida, está mal 3 de cada 1.000 veces; si no la confirma
    ninguno, 4 de cada 10;
  · corregir: votan junto con los de siempre, y la palabra cambia si así lo deciden ellos, el diccionario y las vecinas.

Estos lectores no conocen las tildes del castellano (se entrenaron con inglés y francés): de ellos se toman las letras, y la
tilde la ponen los otros dos o el diccionario."""
import collections
import difflib
import os
import random
import re
import threading

import numpy as np

from . import red, sentido
from .consenso import CONF, CORREO, ORDINAL
from .cursiva import nuc

LECTORES = (('rapido.onnx', 'ctc'), ('parseq.onnx', 'corrido'), ('vitstr.onnx', 'corrido'))      # el primero tarda diez veces menos que los otros
LETRAS = ('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~°£€¥¢฿'
          'àâéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ')
MEDIA = np.array([.694, .695, .693], np.float32).reshape(3, 1, 1)
DESVIO = np.array([.299, .296, .301], np.float32).reshape(3, 1, 1)
HILOS = int(os.environ.get('HILOS_LECTORES', '1'))
PESO = .5                                                # lo que vale el voto de cada uno al lado del de Tesseract
BORDES = re.compile(r'^([^\w]*)(.*?)([^\w]*)$', re.S)


def hay():
    return bool(red.DIR) and all(os.path.exists(os.path.join(red.DIR, f)) for f, _ in LECTORES)


_M, _C = None, threading.Lock()


def _modelos():
    global _M
    if _M is None:
        with _C:
            if _M is None:
                import onnxruntime as ort                        # OpenVINO no abre dos de estos tres modelos
                o = ort.SessionOptions()
                o.enable_cpu_mem_arena = o.enable_mem_pattern = False    # de a pocas palabras: que no se guarde memoria
                o.intra_op_num_threads = HILOS
                o.inter_op_num_threads = 1
                _M = [(ort.InferenceSession(os.path.join(red.DIR, f), o, providers=['CPUExecutionProvider']), t) for f, t in LECTORES]
    return _M


def _caja(im, alto=32, ancho=128):
    """La palabra, a 32 píxeles de alto, sin deformarla."""
    import cv2
    h, w = im.shape
    k = min(alto / h, ancho / w)
    nh, nw = max(1, min(alto, round(h * k))), max(1, min(ancho, round(w * k)))
    o = np.zeros((alto, ancho), np.float32)
    o[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR).astype(np.float32) / 255
    return (o[None] - MEDIA) / DESVIO


def _texto(l, tipo):
    """(texto, seguridad 0-100) de lo que devuelve una red para una palabra."""
    p = np.exp(l - l.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    a, c = p.argmax(-1), p.max(-1)
    t, q = [], []
    for k, j in enumerate(a):
        if tipo == 'ctc':
            if j < len(LETRAS) and (k == 0 or a[k - 1] != j):
                t.append(LETRAS[j])
                q.append(c[k])
        else:
            if j >= len(LETRAS):
                break
            t.append(LETRAS[j])
            q.append(c[k])
    return ''.join(t), 100 * float(np.mean(q)) if q else 0.0


def leer(ims, basta=None, lote=16):
    """Para cada recorte gris, lo que vio cada lector: [[(texto, seguridad), …], …]. «basta(i, lecturas)»: si con los dos
    primeros ya alcanza para la palabra i."""
    todas = [_caja(im) for im in ims]
    out = [[] for _ in ims]
    for v, (m, tipo) in enumerate(_modelos()):
        cuales = [i for i in range(len(ims)) if v < 2 or not basta or not basta(i, out[i])]
        x = [todas[i] for i in cuales]
        for i in range(0, len(x), lote):
            y = m.run(None, {m.get_inputs()[0].name: np.stack(x[i:i + lote]).astype(np.float32)})[0]
            for k in range(len(y)):
                out[cuales[i + k]].append(_texto(np.asarray(y[k]), tipo))
    return out


def _con_tilde(t, cs, X):
    """La lectura de un lector nuevo, escrita como la vio uno de los de siempre o como está en el diccionario."""
    a, c, z = BORDES.match(t).groups()
    s = nuc(c)
    if not s:
        return t
    for x in cs:
        y = BORDES.match(x).group(2)
        if y and ' ' not in y and nuc(y) == s:
            return a + y + z
    b = X.esq.get(s) if X and c.isalpha() else None
    return a + (X._forma(c, b) if b else c) + z


PARES = {(a, b) for a, b in CONF} | {(b, a) for a, b in CONF} | {('b', 'h'), ('h', 'b'), ('j', 'l'), ('l', 'j'), ('1', 'l'), ('l', '1'), ('c', 'o'), ('o', 'c'), ('ii', 'u'), ('u', 'ii'), ('n', 'm'), ('m', 'n'), ('ll', 'h'), ('h', 'll'), ('fi', 'h'), ('tt', 'n'), ('s', 'e'), ('e', 's')}


def confundible(x, y):
    """¿«desco» puede ser «deseo» mal impreso? Solo letras que se dibujan parecido, y a lo sumo dos."""
    n = 0
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if op == 'equal':
            continue
        u, v = x[a0:a1], y[b0:b1]
        if op != 'replace' or (u, v) not in PARES and not (len(u) == len(v) and all((p, q) in PARES or p == q for p, q in zip(u, v))):
            return False
        n += 1
    return 0 < n <= 2


def recorte(g, k, r, x0, x1, altura, alto=36):
    """La palabra con las que tiene al lado, subrayada, para que alguien la lea."""
    import cv2
    al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
    yc = altura(r['eje'], (x0 + x1) / 2)
    a, b = int(max(0, (yc - .95 * al) * k)), int(min(g.shape[0], (yc + .95 * al) * k + 1))
    u, v = max(0, (x0 - 5 * al) * k), min(g.shape[1], (x1 + 5 * al) * k + 1)
    im = g[a:b, int(u):int(v)]
    e = alto / max(1, im.shape[0])
    im = cv2.resize(im, (max(8, min(620, round(im.shape[1] * e))), alto), interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    o = np.full((alto + 6, im.shape[1]), 255, np.uint8)
    o[:alto] = im
    e = im.shape[1] / max(1, int(v) - int(u))
    o[alto + 2:alto + 5, int(max(0, (x0 * k - u) * e)):int((x1 * k - u) * e) + 1] = 0
    return o


def _recorte_de(g, k, yc, al, x0, x1, margen=.18, alto=.72, blando=False):
    import cv2
    a, b = int(max(0, (yc - alto * al) * k)), int(min(g.shape[0], (yc + alto * al) * k + 1))
    c, d = int(max(0, (x0 - margen * al) * k)), int(min(g.shape[1], (x1 + margen * al) * k + 1))
    if b - a < 6 or d - c < 4:
        return None
    im = g[a:b, c:d]
    return cv2.GaussianBlur(im, (0, 0), max(.8, .05 * al * k)) if blando else im


def _partes(g, k, yc, al, x0, x1, ps):
    """Dónde empieza y termina cada una de las palabras que hay entre x0 y x1: los huecos más anchos, cerca de donde tocan."""
    im = _recorte_de(g, k, yc, al, x0, x1, 0, .6)
    if im is None:
        return None
    corte = (float(np.percentile(im, 3)) + float(np.percentile(im, 90))) / 2
    tinta = (im < corte).sum(0)
    vacia, huecos, ini = tinta <= max(0, .04 * im.shape[0]), [], None
    for n in range(len(vacia) + 1):
        if n < len(vacia) and vacia[n]:
            ini = n if ini is None else ini
        elif ini is not None:
            if ini > 0 and n < len(vacia):
                huecos.append((ini, n))
            ini = None
    largo = [len(p) + .6 for p in ps]
    total, cortes, acum = sum(largo), [], 0.0
    for p in largo[:-1]:
        acum += p
        toca = (acum - .3) / total * im.shape[1]                 # donde caería el espacio si todas las letras midieran igual
        v = [(1.4 * (b - a) - .5 * abs((a + b) / 2 - toca), a, b) for a, b in huecos if (not cortes or a > cortes[-1][1]) and abs((a + b) / 2 - toca) < 1.6 * al * k and b - a > .1 * al * k]
        if not v:
            return None
        cortes.append(max(v)[1:])
    bordes = [0] + [n for a, b in cortes for n in (a, b)] + [im.shape[1]]
    return [(x0 + bordes[2 * n] / k, x0 + bordes[2 * n + 1] / k) for n in range(len(ps))]


# «(1918b)», la segunda obra de ese año: los lectores nuevos leen «19186». Con qué se puede confundir cada letra.
FECHA = re.compile(r'(?:1[6-9]|20)\d\d[a-k]')
DIBUJO = dict(a='a4eo0', b='b6h8', c='ceo0', d='d4ao0', e='ec6o', f='ft1', g='g9q8', h='hb6', i='i1lj', j='ji1y', k='kh')


def _casa(v, w, antes, sigue, t):
    """¿Esta lectura es la palabra? 1: sí; .7: sí, pero el recorte trae una punta de la de al lado o un paréntesis leído como «1»."""
    if v == w:
        return 1.0
    if FECHA.fullmatch(w) and len(v) >= 5 and v[:4] == w[:4] and v[4] in DIBUJO[w[4]] and (len(v) == 5 or v[5:] in ('1', 'l', 'i', 'j')):
        return 1.0
    i = v.find(w) if len(w) > 1 or w.isdigit() else -1
    if i < 0:
        return 0.0
    a, z = v[:i], v[i + len(w):]
    ok = (not a or len(a) <= 3 and (antes.endswith(a) or t[:1] in '([«“"¿¡' and a in ('1', 'l', 'i', 'c', 't', 'f', '11', '6', 'k', 'cc'))) and \
         (not z or len(z) <= 4 and (sigue.startswith(z) or t[-1:] in '.,;:' and len(w) > 3 and z in ('1', 'l', 'i', 'j') or t[-1:] in ')]»”"?!' and z in ('1', 'l', 'i', 'j', 't', 'ii', '11', 'll', 'y', '7', 'p')))
    return .7 if ok else 0.0


AJENAS = re.compile('[àâäæçèêëîïôöœøùûÿåã]', re.I)          # letras que el castellano no tiene
ELISION = re.compile(r"^(?:[dlcjmnst]|qu)['’](?=.{3})", re.I)       # «d'architecture»


def con_acentos(t, base, vio):
    """«Barres» → «Barrès», «Joél» → «Joël»: los acentos de otros idiomas, si los vieron la red y por lo menos otro lector.
    Tesseract, que lee con el modelo de castellano, casi nunca los pone."""
    a, c, z = BORDES.match(t).groups()
    if len(c) < 3 or ' ' in c:
        return t
    de_base = [y for x in base for y in [BORDES.match(x).group(2)] if nuc(y) == nuc(c)]
    f = collections.Counter(y.lower() for y in de_base + [BORDES.match(x).group(2) for x in vio] if nuc(y) == nuc(c))
    v = [(n, y) for y, n in f.items() if n >= 2 and AJENAS.search(y) and any(y == x.lower() for x in de_base)]
    if not v or max(v)[1] == c.lower() or len(max(v)[1]) != len(c):
        return t
    return a + ''.join(q.upper() if p.isupper() else q for p, q in zip(c, max(v)[1])) + z


def usada_afuera(w, V):
    """¿Es una palabra de las que se usan mucho en otro idioma?"""
    w = ELISION.sub('', w.lower())
    return len(w) >= 5 and V.P.z.get(w, 'es') != 'es'


def la_que_existe(t, base, vio, V):
    """De todo lo que vieron los lectores existe una sola, y las demás se dibujan casi igual: «Wohnen», leída «Wobnen»."""
    c = BORDES.match(t).group(2)
    if len(c) < 5 or ' ' in c or V.existe(c) == 1 or not V.X:
        return None
    ok = {}
    for x in base:
        y = BORDES.match(x).group(2)
        if len(y) >= 5 and re.fullmatch(r"[^\W\d_]+(?:['’][^\W\d_]+)?", y) and V.existe(y) == 1 and (V.X.z.get(y.lower(), 0) >= 2.6 or usada_afuera(y, V)):
            ok.setdefault(nuc(y), y)
    if len(ok) != 1:
        return None
    s, y = next(iter(ok.items()))
    return con_signos(t, y, {}) if all(nuc(v) == s or confundible(nuc(v), s) for v in list(base) + list(vio) if len(nuc(v)) > 2) else None


VARIANTES = ((.18, .72, True), (.1, .95, False), (0.0, .72, False), (.35, .85, False))      # margen, alto, desenfocada
# Para controlar después a ojo, en textos de verdad, cuántas de las que se dan por buenas están mal: una de cada tantas se guarda con su
# recorte. 12 y 13: las confirmaron dos o tres lectores; 14: el diccionario; 16: las comunes, que el lector rápido vio igual. Las que salieron de
# quince lecturas (15) se guardan todas.
MUESTRA = {12: 800, 13: 800, 14: 600, 16: 8000}
if os.environ.get('MUESTRA_TODO'):                       # pruebas: muchas más
    MUESTRA = {12: 8, 13: 8, 14: 8, 16: 60}
SEGURAS, MUCHAS = 7, 40                                  # confirmaciones de 15 que alcanzan; palabras por hoja que se miran tantas veces


def revisar(rs, g, k, V, altura, X, completa=False):
    """rs: renglones recién votados, cada palabra con «como» se votó (consenso.votar). g: la hoja en gris, k píxeles por punto.
    completa: un lector más mira todas las palabras de la hoja, no solo las marcadas (hojas difíciles).

    Cambia las que corresponda, deja la marca de duda solo en las que no quedaron confirmadas y devuelve (cuántas palabras
    revisadas confirmaron 0, 1, 2 y 3 lectores, cuántas el diccionario y cuántas las lecturas repetidas; las no confirmadas: qué
    vio cada uno y un recorte para mirarlas). El diccionario confirma cuando la elegida existe y lo que vieron los nuevos no
    existe y se dibuja casi igual («deseo», y los tres leen «desco»: la letra está rota). A las que siguen en duda se las vuelve a
    mostrar con otros cuatro recortes: quince lecturas de la misma palabra."""
    import cv2
    casos, ims, sin = [], [], []
    az = random.Random(len(rs) * 7919 + sum(len(r['l']) for r in rs))

    def guardar(r, j, n, vio, ex, lect=(), c=0.0, listo=False):
        """La palabra con su recorte y lo que vio cada uno; el número queda anotado en «como»."""
        x0, x1, t, _, como = r['l'][j]
        ws = [q[2] for q in r['l']]
        como['duda'] = len(sin)
        sin.append(dict(n=n, vio=vio, ex=ex, lect=list(lect), c=round(c, 1), antes=' '.join(ws[max(0, j - 4):j]), sigue=' '.join(ws[j + 1:j + 5]),
                        im=recorte(g, k, r, x0, x1, altura), **(dict(listo=True) if listo else {})))

    for r in rs:                                                 # «afectiva; Sobre ella» en una sola pieza: palabra por palabra
        al, l = max(3.0, r.get('tam') or (r['y1'] - r['y0'])), []
        for q in r['l']:
            ps = q[2].split(' ') if q[3] and ' ' in q[2] and 'cs' in q[4] else ()
            cj = _partes(g, k, altura(r['eje'], (q[0] + q[1]) / 2), al, q[0], q[1], ps) if len(ps) > 1 and all(ps) else None
            if not cj:
                l.append(q)
                continue
            for n, (p, (a, b)) in enumerate(zip(ps, cj)):
                l.append((a, b, p, True, dict(q[4], cs=[(p, 90.0, 1.0)], ant=ps[n - 1] if n else q[4]['ant'], sig=ps[n + 1] if n + 1 < len(ps) else q[4]['sig'],
                                              empieza=q[4]['empieza'] and not n, resto=q[4]['resto'] if not n else '', sigue=q[4]['sigue'] and n + 1 == len(ps))))
        r['l'] = l
    control = []
    for r in rs:
        al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
        for j, q in enumerate(r['l']):
            x0, x1, t, marca, como = q
            if 'cs' not in como:                                 # una fórmula
                continue
            n = BORDES.match(t).group(2)
            if not re.search(r'[^\W\d_]{2}|\d', n) or ' ' in n and not marca or ORDINAL.match(t) or CORREO.search(t):      # «33ª» no la ve ningún otro lector
                continue
            rara = not marca and n.isalpha() and (len(n) >= 4 and V.existe(n) < 1 or dudosa(n, V))
            if not marca and not rara and not completa:
                continue
            im = _recorte_de(g, k, altura(r['eje'], (x0 + x1) / 2), al, x0, x1)
            if im is None:
                continue
            if marca or rara:
                casos.append((r, j))
                ims.append(im)
            else:
                control.append((r, j, im))
    cv2.setNumThreads(1)
    cuenta = [0, 0, 0, 0, 0, 0]
    vecina = lambda r, j: nuc(r['l'][j][2].split(' ')[-1 if j < 0 else 0]) if 0 <= j < len(r['l']) else ''
    antes_de = lambda r, j: nuc(r['l'][j - 1][2].split(' ')[-1]) if j > 0 else ''
    if control:                                                  # a las que el lector rápido no ve igual las miran los otros dos
        for (r, j, im), (v, _) in zip(control, leer_uno([im for _, _, im in control], 0)):
            if not _casa(nuc(v), nuc(r['l'][j][2]), antes_de(r, j), vecina(r, j + 1), r['l'][j][2]):
                casos.append((r, j))
                ims.append(im)
            elif not az.randrange(MUESTRA[16]):
                guardar(r, j, 16, [], [v], listo=True)
    if not casos:
        return cuenta, sin
    casa = lambda i, v: _casa(nuc(v), nuc(casos[i][0]['l'][casos[i][1]][2]), antes_de(*casos[i]), vecina(casos[i][0], casos[i][1] + 1), casos[i][0]['l'][casos[i][1]][2])
    vistas = leer(ims, lambda i, v: all(casa(i, t) for t, _ in v))
    faltan = []

    def diccionario(t, como, vio, n):
        if como['sigue']:
            return False
        s1, c = nuc(t), BORDES.match(t).group(2)
        if como['resto']:                                        # el final de una palabra cortada vale con lo que quedó arriba
            existe = V.conocida(como['resto'] + c)
        else:
            existe = V.existe(c) == 1 and V.X and (V.X.z.get(c.lower(), 0) >= 2.8 or usada_afuera(c, V))
        if not existe or len(s1) < 2:
            return False
        usada = lambda w: V.X.z.get(w.lower(), 0) if V.X else 0  # «desco» está en algún diccionario, pero nadie la usa
        rotas = sum(1 for v in vio for u in [BORDES.match(v).group(2)] if nuc(u) != s1 and confundible(nuc(u), s1) and
                    (V.existe(u) < 1 or usada(c) - usada(u) >= 2 and not usada_afuera(u, V)))
        return rotas + n >= len(vio)
    for i, ((r, j), vio) in enumerate(zip(casos, vistas)):
        x0, x1, t, marca, como = r['l'][j]
        base = [c for c, _, _ in como['cs'] if c]
        ex = [(_con_tilde(v, base + [t], X), s, PESO) for v, s in vio]
        n = sum(casa(i, v) > 0 for v, _ in vio) + (len(vio) == 2)   # las dos que se leyeron la confirman: vale como tres
        if n < 2:
            V.castellano = como['cast']
            q, _ = V.elegir(como['cs'] + ex, como['ant'], como['sig'], como['empieza'], como['resto'], como['sigue'])
            m = sum(nuc(v) == nuc(q) for v, _, _ in ex) if q else 0
            if q and nuc(q) != nuc(t) and m > n and V.existe(BORDES.match(q).group(2)) == 1:
                t, n = q, m
                como['cambio'] = True
        if n < 2 and not como['sigue'] and not como['resto']:
            u = la_que_existe(t, base, [v for v, _ in vio], V)
            if u:
                t, n = u, sum(nuc(v) == nuc(u) for v, _ in vio)
                como['cambio'] = True
        u = con_acentos(t, base, [v for v, _ in vio])
        if u != t:
            t = u
            como['cambio'] = True
        if n >= 2 and not como['sigue'] and not como['resto']:
            propio = BORDES.match(t).group(2)
            u = otra_mas_usada(propio, V)
            if not u and como['cast'] and len(propio) >= 7 and propio[1:].islower() and (propio.islower() or como['empieza']) and V.existe(propio) < 1:
                u = (comun(propio, V, 3.6, .6) or (None,))[0]    # «parricipar», y todos lo ven igual
                como['comun'] = bool(u)
            if u:
                t = con_signos(t, u, {})
                como['cambio'] = True
        dic = n < 2 and diccionario(t, como, [v for v, _ in vio], n)
        r['l'][j] = (x0, x1, t, n < 2 and not dic, como)
        como['n'], como['dic'], como['vio'] = n, dic, [v for v, _ in vio]
        if n < 2 and not dic:
            faltan.append((i, base, [v for v, _ in vio]))
        else:
            cuenta[4 if dic else min(3, n)] += 1
            cat = 14 if dic else 10 + min(3, n)
            if como.get('comun') or not az.randrange(MUESTRA[cat]):
                guardar(r, j, 15 if como.get('comun') else cat, base, [v for v, _ in vio], listo=True)
    mirar = faltan[:MUCHAS]
    if mirar:                                                    # otra vez, con otros recortes
        otras, de = [], []
        for i, _, _ in mirar:
            r, j = casos[i]
            al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
            x0, x1 = r['l'][j][:2]
            for m, a, b in VARIANTES:
                im = _recorte_de(g, k, altura(r['eje'], (x0 + x1) / 2), al, x0, x1, m, a, b)
                if im is not None:
                    otras.append(im)
                    de.append(i)
        mas = collections.defaultdict(list)
        for i, v in zip(de, leer(otras)):
            mas[i] += [t for t, _ in v]
    for i, base, vio in faltan:
        r, j = casos[i]
        x0, x1, t, marca, como = r['l'][j]
        todas = vio + (mas[i] if mirar else [])
        c = sum(casa(i, v) for v in todas)
        n, formas = como['n'], collections.defaultdict(collections.Counter)
        for v in todas:
            if nuc(v):
                formas[nuc(v)][v] += 1
        orden = sorted(formas, key=lambda q: -sum(formas[q].values()))
        lect = [[q, sum(formas[q].values()), formas[q].most_common(1)[0][0]] for q in orden[:5]]
        como['todas'] = todas
        listo, mejor = None, t
        signo = collections.Counter(v for v in todas if re.fullmatch(r'[#&%$@§=+<>]', v)).most_common(1)
        if signo and signo[0][1] >= .8 * len(todas) and signo[0][0] in base and len(nuc(t)) < 2:
            listo = signo[0][0]                                  # «(célula # 3)»: Tesseract leyó «4»
        elif len(todas) > 6:
            d = descifrar(t, como, todas, V, X, antes_de(r, j), ''.join(nuc(q[2]) for q in r['l'][j + 1:j + 5]))
            q = orden[0] if orden else ''
            m = sum(formas[q].values()) if q else 0
            de_base, propio = {nuc(x) for x in base}, BORDES.match(t).group(2)
            numero = q.isdigit() and re.search(r'\d', t) and propio.isalnum() and not FECHA.fullmatch(nuc(t))
            if q and q != nuc(t) and m >= 11 and (numero or ROMANO.fullmatch(q) and ROMANO.fullmatch(nuc(t))):
                listo = con_signos(t, q if q.isdigit() else q.upper(), formas)      # «XII,» y trece de quince leen «XIII»; «19983» y todos leen «1983»
            elif q and q != nuc(t) and numero and m >= 8 and q in de_base:
                mejor = con_signos(t, q, formas)
            elif d and d[0][1:].islower() and V.existe(d[0]) < 1 and (d[0].islower() or como['empieza']) and comun(d[0], V):
                # todos leyeron una palabra que no existe, a una letra borrosa de una muy usada: «parricipar». Quince lecturas del mismo borrón no valen más que una
                f, z, k = comun(d[0], V)
                if z >= 3.6 and len(f) >= 7 or nuc(f) == nuc(t) and z >= 3.2 or nuc(f) in de_base:
                    listo = con_signos(t, f, formas)
                else:
                    mejor = con_signos(t, f, formas)
            elif d:
                nueva = t if nuc(d[0]) == nuc(t) else con_signos(t, d[0], formas)
                s1 = nuc(d[0])
                vista = s1 in de_base or sum(formas[s1].values()) >= 2
                leida = BORDES.match(formas[q].most_common(1)[0][0]).group(2) if q else ''
                if d[1] >= 3 and not vista and q in de_base and m >= 9 and not (V.existe(leida) < 1 and V.X and V.X.z.get(d[0].lower(), 0) >= 3.2):
                    mejor = con_signos(t, next(y for x in base for y in [BORDES.match(x).group(2)] if nuc(y) == q), formas)   # «uránico»: lo leyeron todos, y el diccionario decía «tiránico»
                elif d[1] >= 3:
                    listo = nueva
                elif d[1] >= .5:
                    mejor = nueva                                # no alcanza para darla por buena, pero es la más probable
            elif c >= SEGURAS or compuesta(t, todas, V):
                listo = t
            unanime = de_base == {nuc(t)} and len(base) >= 2     # Tesseract y la red vieron lo mismo
            if listo is None and unanime and c >= 5 and len(propio) > 2 and V.existe(propio) == 1 and (not V.X or V.X.z.get(propio.lower(), 0) >= 2.6 or usada_afuera(propio, V)):
                listo = t
            raro = bool(re.search(r'[a-záéíóúñ][A-ZÁÉÍÓÚÑ]{2}|[A-ZÁÉÍÓÚÑ]{2}[a-záéíóúñ][A-ZÁÉÍÓÚÑ]', propio))
            if listo is None and q and len(q) >= 4 and q != nuc(t) and q in de_base and m >= 10 and not propio.isupper() and propio.isalpha() and (
                    sum(n for x, n in formas[q].items() if BORDES.match(x).group(2).isupper()) >= .8 * m):
                listo = con_signos(t, q.upper() if q.isalpha() else propio, formas)      # «Fasta» en la bibliografía: «FASLA», en versalitas
            if listo is None and q and len(q) >= 3 and q != nuc(t) and mejor is t and q.isalpha() and V.existe(propio) < 1 and ' ' not in propio and (raro or not unanime):
                # un apellido o una palabra rara: vale lo que leyeron casi todos. «MaRrcELLI», en versalitas, es «MARCELLI»
                leida = BORDES.match(formas[q].most_common(1)[0][0]).group(2)
                if m >= 12 and (q in de_base or raro and _costo(q, nuc(t)) <= 1.2):
                    listo = con_signos(t, leida, formas)
                elif m >= 8 and (q in de_base or _costo(q, nuc(t)) <= (1.2 if raro else .6)):
                    mejor = con_signos(t, leida, formas)
        if listo is not None and nuc(listo) != nuc(t) or listo is None and nuc(mejor) != nuc(t):
            como['cambio'] = True
        if listo is not None:
            cuenta[5] += 1
            como['n'], como['tta'] = 2, True
            r['l'][j] = (x0, x1, listo, False, como)
            guardar(r, j, 15, list(dict.fromkeys(base)), vio, lect, c, listo=True)
            continue
        cuenta[min(1, n)] += 1
        t = mejor
        r['l'][j] = (x0, x1, t, True, como)
        guardar(r, j, min(1, n), list(dict.fromkeys(base)), vio, lect, c)
    cortadas(rs, V, cuenta, sin)
    for r in rs:                                                 # «interno-extemo»: cada parte por separado
        for j, q in enumerate(r['l']):
            if '-' in q[2] and 'cs' in q[4] and len(q[2]) > 9:
                t = re.sub(r'(?<![^\W\d_])[^\W\d_]{5,}(?![^\W\d_])', lambda m: otra_mas_usada(m.group(), V) or m.group(), q[2])
                if t != q[2]:
                    r['l'][j] = (q[0], q[1], t) + tuple(q[3:])
    for r in rs:
        r['t'] = ' '.join(q[2] for q in r['l'])
    return cuenta, sin


def cortadas(rs, V, cuenta, sin):
    """«llamati-» y «vas.»: cada pedazo no dice nada, pero la palabra entera existe o no. Si hay una sola manera de que exista con lo que
    vieron los lectores, es esa."""
    if not V.X:
        return
    vale = lambda w: V.conocida(w) and (V.X.es(w.lower()) or V.X.z.get(w.lower(), 0) >= 2.6 or usada_afuera(w, V))

    def formas(q):
        como, v = q[4], collections.Counter()
        for x in [q[2]] + [x for x, _, _ in como['cs'] if x] + list(como.get('todas') or como.get('vio') or ()):
            y = BORDES.match(x).group(2)
            if y.isalpha():
                v[y] += 1
        return v

    for r, r2 in zip(rs, rs[1:]):
        if not r['l'] or not r2['l']:
            continue
        A, B = r['l'][-1], r2['l'][0]
        if 'cs' not in A[4] or 'cs' not in B[4] or not A[4]['sigue'] or not B[4].get('resto') or not (A[3] or B[3]):
            continue
        a, b = BORDES.match(A[2]).groups(), BORDES.match(B[2]).groups()
        if not a[1].isalpha() or not b[1].isalpha() or len(a[1] + b[1]) < 5:
            continue
        if vale(a[1] + b[1]):
            va, vb, segura = a[1], b[1], V.X.z.get((a[1] + b[1]).lower(), 0) >= 2.6
        else:
            hay = {}
            for x, n in formas(A).items():
                for y, m in formas(B).items():
                    if vale(x + y) and _costo(nuc(x), nuc(a[1])) <= 2 and _costo(nuc(y), nuc(b[1])) <= 2:
                        k = nuc(x + y)
                        if k not in hay or n + m > hay[k][0]:
                            hay[k] = (n + m, x, y)
            if not hay:
                continue
            _, va, vb = max(hay.values())
            segura = len(hay) == 1 and V.X.z.get((va + vb).lower(), 0) >= 3
        for fila, i, q, v, p in ((r, len(r['l']) - 1, A, va, a), (r2, 0, B, vb, b)):
            como = q[4]
            if v != p[1]:
                como['cambio'] = True
            duda = q[3] and not segura
            fila['l'][i] = (q[0], q[1], p[0] + v + p[2], duda, como)
            if q[3] and segura and 'duda' in como:
                u = sin[como['duda']]
                cuenta[min(1, u['n'])] -= 1
                cuenta[5] += 1
                u['listo'], u['n'] = True, 15


# ---------- descifrar una palabra con todas sus lecturas ----------
_UNO, _DOS = {}, {}                                      # lo que cuesta tomar una letra (o un par) por otra: poco si se dibujan parecido
for _p, _c in (('c e', .35), ('c o', .45), ('o e', .5), ('a o', .5), ('l i', .3), ('l t', .45), ('i t', .5), ('f t', .4), ('f l', .45), ('i j', .35), ('u n', .4), ('v y', .5),
               ('g q', .4), ('h b', .35), ('s a', .7), ('s e', .65), ('r n', .6), ('i r', .5), ('r t', .6), ('z r', .7), ('x n', .7), ('k h', .6), ('y g', .6), ('p g', .8), ('e a', .6),
               ('u o', .6), ('j l', .5), ('b o', .7), ('d a', .7), ('f r', .6), ('f i', .6), ('m n', .6), ('u v', .5), ('h n', .55), ('h k', .6), ('z s', .8), ('b d', .9)):
    _a, _b = _p.split()
    _UNO[_a, _b] = _UNO[_b, _a] = _c
for _p, _c in (('rn m', .12), ('nn m', .35), ('ni m', .35), ('in m', .35), ('cl d', .25), ('ci a', .5), ('li h', .4), ('ll h', .45), ('il h', .45), ('fi h', .5), ('ii u', .3), ('ii n', .35),
               ('ti u', .4), ('ri n', .4), ('ir n', .5), ('vv w', .2), ('fi n', .5), ('tl d', .5), ('cl a', .5), ('nt m', .6), ('ta a', .7), ('ll u', .5), ('ti n', .5), ('lo b', .6)):
    _a, _b = _p.split()
    _DOS[_a, _b] = _DOS[_b, _a] = _c
ABC = 'abcdefghijklmnopqrstuvwxyz'


def _costo(v, c, borde=.45, tope=2.5):
    """Cuánto cuesta leer «v» donde dice «c». borde: lo que cuesta que falte la primera o la última letra, que el recorte pudo cortar."""
    n, m = len(v), len(c)
    if abs(n - m) > 4:
        return tope
    a2, a1 = None, [0.0] + [0.0] * m
    for j in range(1, m + 1):
        a1[j] = a1[j - 1] + (.45 if j > 1 and c[j - 1] == c[j - 2] else borde if j == 1 and m > 1 else 1.0)
    for i in range(1, n + 1):
        b = [a1[0] + (.45 if i > 1 and v[i - 1] == v[i - 2] else 1.0)] + [0.0] * m
        x = v[i - 1]
        for j in range(1, m + 1):
            y = c[j - 1]
            k = a1[j - 1] + (0.0 if x == y else _UNO.get((x, y), 1.0))
            k = min(k, a1[j] + (.45 if i > 1 and x == v[i - 2] else 1.0), b[j - 1] + (.45 if j > 1 and y == c[j - 2] else borde if j == m and i == n and m > 2 else 1.0))
            if i > 1:
                k = min(k, a2[j - 1] + _DOS.get((v[i - 2:i], y), 9))
            if j > 1:
                k = min(k, a1[j - 2] + _DOS.get((x, c[j - 2:j]), 9))
            b[j] = k
        a2, a1 = a1, b
    return min(tope, a1[m])


def _costo_con_vecinas(v, c, antes, sigue, borde=.45):
    """Lo mismo, perdonando la punta de la palabra de al lado que haya entrado en el recorte."""
    k = _costo(v, c, borde)
    if k > .1 and len(v) > 1:
        for i in range(0, min(4, len(v))):
            if i and not antes.endswith(v[:i]):
                continue
            for j in range(0, min(12, len(v) - i)):
                if (i or j) and (not j or sigue.startswith(v[len(v) - j:])) and len(v) - i - j >= max(1, len(c) - 2):
                    k = min(k, .1 + _costo(v[i:len(v) - j], c, borde))
    return k


def _vecinas(v, X, V=None):
    """Palabras del castellano que se escriben casi como lo leído."""
    out = {v} if v in X.esq else set()
    variantes = {v}
    for (a, b) in list(_DOS) + [q for q, c in _UNO.items() if c <= .5]:
        i = v.find(a)
        while i >= 0:
            variantes.add(v[:i] + b + v[i + len(a):])
            i = v.find(a, i + 1)
    out |= {w for w in variantes if w in X.esq}
    if V:                                                        # formas de verbos y otras que solo están en el diccionario: hasta dos letras cambiadas
        dos = set()
        if len(v) >= 6:
            for w in variantes:
                for (a, b), c in list(_DOS.items()) + list(_UNO.items()):
                    if c <= .5:
                        i = w.find(a)
                        while i >= 0:
                            dos.add(w[:i] + b + w[i + len(a):])
                            i = w.find(a, i + 1)
        out |= {w for w in dos if w in X.esq}
        if not any(w in X.esq for w in variantes):
            out |= {w for w in list(variantes)[:400] if len(w) > 4 and w not in X.esq and V.existe(w) == 1}
    for w in (variantes if len(v) >= 8 else {v}):
        n = len(w)
        if n >= 8:                                               # las largas, por el índice de las que les falta una letra
            for i in range(n):
                q = w[:i] + w[i + 1:]
                out |= X.vec.get(q, set())
                if q in X.esq:
                    out.add(q)
            out |= X.vec.get(w, set())
        else:
            for i in range(n + 1):
                for l in ABC:
                    q = w[:i] + l + w[i:]
                    if q in X.esq:
                        out.add(q)
                    if i < n:
                        q = w[:i] + l + w[i + 1:]
                        if q in X.esq:
                            out.add(q)
                if i < n and w[:i] + w[i + 1:] in X.esq:
                    out.add(w[:i] + w[i + 1:])
    return out


def comun(w, V, minimo=3.2, tope=.65):
    """La palabra de todos los días que se escribe como «w» cambiando una sola letra de las que se dibujan parecido: «parricipar» →
    (participar, cuánto se usa, lo que cuesta el cambio). Si hay dos posibles, ninguna."""
    s, X = nuc(w), V.X
    if not X or len(s) < 6 or not s.isalpha():
        return None
    v = []
    for c in _vecinas(s, X, None):
        k, z = _costo(s, c), X.z.get(X.esq.get(c, ''), 0)
        if c != s and 0 < k <= tope and z >= minimo - 1.5:
            v.append((z - 2 * k, c, z, k))
    v.sort(reverse=True)
    if not v or v[0][2] < minimo or len(v) > 1 and v[0][0] - v[1][0] < 1:
        return None
    return X._forma(w, X.esq[v[0][1]]), v[0][2], v[0][3]


PARAMS = dict(peso=.3, base=1.8, letras=1.6, uso=1.0, vecinas=.5, rara=.8, otra=2.6, borde=.9)      # ajustados con páginas conocidas: con 3 de ventaja, 2 mal de cada 100


def descifrar(t, como, todas, V, X, antes, sigue, sabe=None, P=PARAMS):
    """La palabra que mejor explica todo lo que se leyó, contando cuánto se usa y qué tiene al lado. todas: lo que vieron los lectores
    nuevos en cada recorte; como['cs']: lo que vieron los de siempre; sabe: las del mismo texto que se leyeron bien.
    Devuelve (palabra, ventaja sobre la segunda, costo medio de las lecturas) o None si no se puede decir."""
    if not X or not como.get('cast', True) or como['sigue'] or como['resto']:
        return None
    nucleo = BORDES.match(t).group(2)
    if not nucleo.isalpha() or len(nucleo) < 2:
        return None
    if sum(1 for v in todas if not nuc(v)) > .4 * len(todas):    # casi ninguno vio letras: el recorte no cae sobre la palabra
        return None
    R = collections.Counter()
    for v in todas:
        if nuc(v):
            R[nuc(v)] += P['peso']
    formas = {nuc(nucleo): nucleo}
    for x, c, p in como['cs']:
        c0 = BORDES.match(x).group(2) if x else ''
        if c0 and ' ' not in c0 and nuc(c0):
            R[nuc(c0)] += P['base'] * p * (.5 + .5 * c / 100)
            formas.setdefault(nuc(c0), c0)
    for v in todas:
        if nuc(v):
            formas.setdefault(nuc(v), BORDES.match(v).group(2))
    top = [v for v, _ in R.most_common(5)]
    cand = {nuc(nucleo)} | set(top) | {k for k in formas if k in X.esq}
    for v in [nuc(nucleo)] + top[:4]:
        cand |= _vecinas(v, X, V)
    if sabe:
        cand |= {k for k in sabe if abs(len(k) - len(top[0])) < 3 and _costo(top[0], k) < 1.6} if top else set()
    cand = {c for c in cand if len(c) > 1}
    lecturas = R.most_common(8)
    total = sum(p for _, p in lecturas) or 1
    notas = []
    ant, sig = como.get('ant'), como.get('sig')
    for c in cand:
        f = X.esq.get(c)
        z = X.z.get(f, 0) if f else 0
        if not f:
            g = formas.get(c, c)
            z = P['otra'] if V.existe(g) == 1 else P['rara']
        if sabe and sabe.get(c, 0) >= 2:
            z = max(z, 4.0)
        k = sum(p * _costo_con_vecinas(v, c, antes, sigue, P['borde']) for v, p in lecturas)
        s0 = P['uso'] * (z - 3) - P['letras'] * k
        if f:
            s0 += P['vecinas'] * ((sentido.sigue(ant, f) if ant else 0) + (sentido.sigue(f, sig) if sig else 0))
        notas.append((s0, c, f or formas.get(c, c), k / total))
    notas.sort(reverse=True)
    s1, c, f, k = notas[0]
    if c == nuc(nucleo):
        f = nucleo
    else:
        f = X._forma(nucleo if nucleo[:1].isupper() == formas.get(top[0], nucleo)[:1].isupper() else formas.get(top[0], nucleo), f) if c in X.esq else f
    return f, s1 - notas[1][0] if len(notas) > 1 else 9.0, k


ROMANO = re.compile(r'(?=[ivxlc])(?:x{0,3}|x?l|l?x{0,3}|c)(?:ix|iv|v?i{0,3})')


def con_signos(t, palabra, formas):
    """La palabra nueva, con los signos que tenía alrededor la de antes."""
    a, _, z = BORDES.match(t).groups()
    if a[:1] in ('¿', '¡') and '?' not in z and '!' not in z:    # «¿Eats,» era «Kaës,»: la K leída como un signo
        a = ''
    return a + palabra + z


def compuesta(t, todas, V):
    """«determinante-determinado,»: no entra entera en la mirada de los lectores, pero sus partes existen y lo leído se le parece."""
    ps = [p for p in re.split(r'[-–—/]', BORDES.match(t).group(2)) if p]
    s = nuc(t)
    if len(ps) < 2 or len(s) < 10 or not all(p.isalpha() and len(p) > 2 and V.existe(p) == 1 for p in ps):
        return False
    r = sorted(difflib.SequenceMatcher(None, nuc(v), s).ratio() for v in todas)
    return r[len(r) // 2] >= .68


def leer_uno(ims, cual, lote=32):
    """Un solo lector para muchas palabras: [(texto, seguridad)]."""
    m, tipo = _modelos()[cual]
    out = []
    for i in range(0, len(ims), lote):
        y = m.run(None, {m.get_inputs()[0].name: np.stack([_caja(im) for im in ims[i:i + lote]]).astype(np.float32)})[0]
        out += [_texto(np.asarray(q), tipo) for q in y]
    return out


def dudosa(n, V):
    """Una palabra que existe, pero que mal leída puede ser otra que se usa mucho más: «extemo» (externo), «encama» (encarna)."""
    if not V.X or len(n) < 4 or not n.islower():
        return False
    u = V.X.z.get(n, 0)
    if u >= 4:
        return False
    for a, b in (('m', 'rn'), ('rn', 'm'), ('cl', 'd'), ('d', 'cl'), ('li', 'h'), ('h', 'li'), ('ni', 'm'), ('m', 'in'), ('ii', 'n'), ('e', 'c'), ('c', 'e')):
        i = n.find(a)
        while i >= 0:
            if V.X.z.get(n[:i] + b + n[i + len(a):], 0) >= u + 1.2:
                return True
            i = n.find(a, i + 1)
    return False


def otra_mas_usada(n, V):
    """«extemo» → «externo»: pegadas, la r y la n se dibujan como una m, y eso lo leen mal todos los lectores. Solo si la otra se usa
    cien veces más."""
    if not V.X or not V.castellano or len(n) < 5 or not (n.islower() or n[1:].islower()):
        return None
    w, mejor = n.lower(), None
    u = V.X.z.get(w, 0)
    if u <= 2.6 and w in V.X.v and not V.X.es(w):                # solo está en textos digitales que también se leyeron mal
        u = 0
    for a, b in (('m', 'rn'), ('rn', 'm')):
        i = w.find(a)
        while i >= 0:
            q = w[:i] + b + w[i + len(a):]
            z = V.X.z.get(q, 0)
            if z >= max(2.3, u + 2) and (mejor is None or z > mejor[0]):
                mejor = (z, q)
            i = w.find(a, i + 1)
    return V.X._forma(n, mejor[1]) if mejor else None


def con_el_texto(pags):
    """Con todas las hojas leídas: una palabra en duda que en otra parte del mismo texto se leyó bien (un apellido, un término que se
    repite) se confirma o se corrige con esa. Devuelve cuántas quedaron confirmadas así."""
    sabe, hechas = collections.defaultdict(collections.Counter), 0
    for q in pags:
        for b in q.get('bs') or ():
            for r in b:
                for w in r.get('l') or ():
                    buena = len(w) < 6 or w[5][1] < len(q.get('sin') or ()) and q['sin'][w[5][1]].get('listo')
                    if buena and ' ' not in w[2]:
                        c = BORDES.match(w[2]).group(2)
                        if len(c) > 3 and c.isalpha():
                            sabe[nuc(c)][c] += 1
    for q in pags:
        if not q.get('sin') or not q.get('conf'):
            continue
        for b in q['bs']:
            for r in b:
                cambio = False
                for j, w in enumerate(r.get('l') or ()):
                    if len(w) < 6:
                        continue
                    u = q['sin'][w[5][1]] if w[5][1] < len(q['sin']) else None
                    if not u or u.get('listo'):
                        continue
                    a, c, z = BORDES.match(w[2]).groups()
                    vistas = {k: n for k, n, _ in u.get('lect') or ()}
                    propia = vistas.get(nuc(c), 0)
                    nueva = None
                    if sum(sabe[nuc(c)].values()) >= 2 and len(nuc(c)) > 3 and (propia or u['n']):
                        nueva = w[2]                             # aparece igual en otras hojas, sin dudas
                    else:
                        v = sorted(((n, sum(sabe[k].values()), k) for k, n in vistas.items() if k != nuc(c) and len(k) > 3 and sum(sabe[k].values()) >= 2), reverse=True)
                        v += [(1, sum(sabe[nuc(x)].values()), nuc(x)) for x in u['vio'] if nuc(x) != nuc(c) and len(nuc(x)) > 3 and sum(sabe[nuc(x)].values()) >= 3]
                        if v and v[0][0] + min(3, v[0][1]) >= 5 and sum(sabe[nuc(c)].values()) == 0:
                            f = sabe[v[0][2]].most_common(1)[0][0]
                            nueva = ('' if a[:1] in ('¿', '¡') and '?' not in z and '!' not in z else a) + (f[0].upper() + f[1:] if c[:1].isupper() else f) + z
                    if nueva is None:
                        continue
                    r['l'][j] = (w[0], w[1], nueva, False) + tuple(w[4:6])
                    q['conf'][min(1, u['n'])] -= 1
                    q['conf'][5] += 1
                    u['listo'], u['n'] = True, 15
                    hechas += 1
                    cambio = True
                if cambio:
                    r['t'] = ' '.join(x[2] for x in r['l'])
    return hechas
