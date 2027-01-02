"""Orden de lectura y elección de la mejor versión de cada página (31/12/2026, modo «md»).

MuPDF junta en un mismo bloque los renglones de dos columnas cuando el PDF los guarda intercalados, y así salían mezclados.
Acá se buscan las calles blancas entre columnas y se lee cada columna entera. Además se mide si una página «tiene
sentido» (pares de palabras muy comunes que nunca van juntos, palabras que no existen, mayúsculas en mitad de la oración)
para quedarse con la versión que mejor se lee: la que trae el PDF, la ordenada por columnas o una lectura nueva (OCR)."""
import base64
import gzip
import json
import os
import re

L = "A-Za-zÁÉÍÓÚÜÑáéíóúüñàèìòùâêîôûäëïöçœæãõ"
TOK = re.compile(rf"[{L}]+(?:[-–’'·./][{L}]+)*|\d+|[^\w\s]")
_P = None


def pares():
    global _P
    if _P is None:
        with gzip.open(os.path.join(os.path.dirname(__file__), 'pares.json.gz'), 'rt', encoding='utf-8') as f:
            d = json.load(f)
        _P = (set(d['comunes']), {tuple(x.split(' ')) for x in d['imposibles']})
    return _P


def fichas(t):
    """Fichas en minúscula; '' lo que no es una palabra común: números, signos, siglas, compuestos con guion, «objeto a»."""
    w, o = TOK.findall(t), []
    for i, x in enumerate(w):
        if not x.isalpha():
            o.append('')
            continue
        if x.isupper() and len(x) > 1:
            v = [y for y in w[max(0, i - 1):i] + w[i + 1:i + 2] if y.isalpha()]
            if not (v and all(y.isupper() and len(y) > 2 for y in v)):
                o.append('')
                continue
        if len(x) == 1 and x.isupper() and i and w[i - 1] not in '.¶:;?!»':
            o.append('')
            continue
        y = x.lower()
        if y == 'a' and i and (w[i - 1].lower() in ('objeto', 'objetos', 'pequeño', 'letra', 'el', 'del', 'al', 'un', 'minúscula', 'menos', 'plus')
                               or not w[i - 1].isalpha() and w[i - 1] not in ',;.¶:'):
            y = ''
        o.append(y)
    return o


def sin_sentido(t):
    """(pares imposibles, pares de palabras comunes que se miraron)."""
    com, imp = pares()
    w, n, m = fichas(t), 0, 0
    for x, y in zip(w, w[1:]):
        if x in com and y in com:
            n += 1
            m += (x, y) in imp
    return m, n


COMUNES = set('''el la los las un una lo al del de en con por para sin sobre entre desde hasta según y e o u ni que como
cuando donde mientras si no se es son era está este esta estos estas ese esa su sus pero sino aunque porque pues también'''.split())


def mayusculas(texto):
    """Palabra común con mayúscula después de una en minúscula y sin punto: huella de renglones mezclados."""
    toks = texto.split()
    return sum(1 for a, b in zip(toks, toks[1:])
               if re.fullmatch(r'[a-záéíóúüñ]{2,}', a) and b[:1].isupper() and b.lower() in COMUNES and b[1:].islower())


def desorden(t):
    return sin_sentido(t)[0] + mayusculas(t)


_F = None


def fluidez(t):
    """Cuánto se siguen entre sí las palabras comunes: (pares mirados, suma). En un texto bien escrito cada par vale en
    promedio +1,6; en palabras puestas al azar, −1,8. Sirve para saber si los renglones están en el orden correcto."""
    global _F
    if _F is None:
        import numpy as np
        with gzip.open(os.path.join(os.path.dirname(__file__), 'fluidez.json.gz'), 'rt', encoding='utf-8') as f:
            d = json.load(f)
        n = len(d['palabras'])
        _F = ({w: i for i, w in enumerate(d['palabras'])},
              (np.frombuffer(base64.b64decode(d['tabla']), np.int8).reshape(n, n) / 30).tolist())
    ix, q = _F
    w, n, z = fichas(t), 0, 0.0
    for x, y in zip(w, w[1:]):
        if x and y:
            i, j = ix.get(x), ix.get(y)
            if i is not None and j is not None:
                n += 1
                z += q[i][j]
    return n, round(z, 1)


def sigue(a, b):
    """Cuánto va la palabra «b» después de «a» (de −4 a +4), si las dos son de las 700 más comunes; si no, 0."""
    if _F is None:
        fluidez('')
    ix, q = _F
    i, j = ix.get(a), ix.get(b)
    return q[i][j] if i is not None and j is not None else 0.0


FUNCION = {
    'es': set('el los las una con por para como pero más del que se su sus este esta entre también sin sobre cuando muy ya y en es al lo no'.split()),
    'en': set('the and of to in is that for with as are was this which from be not have has their they but his were an or it by on at we'.split()),
    'fr': set('le les des et est dans une qui pour pas sur au plus par ce avec sont cette mais ses aux nous leur être du ne il'.split()),
    'pt': set('o os uma em não com dos das ao são mais seu sua pelo pela também já foi ser quando muito e da do'.split()),
    'it': set('il gli di che non della sono più nel alla anche dei questo delle si ha è e degli dal'.split()),
}


def en_castellano(ws, antes=True):
    """¿Estas palabras están en castellano? Si no hay de qué agarrarse, lo mismo que el renglón de antes."""
    ws = [w.lower().strip('.,;:()«»"“”¿?¡!') for w in ws]
    n = {l: sum(1 for w in ws if w in v) for l, v in FUNCION.items()}
    otro = max(v for l, v in n.items() if l != 'es')
    if max(n['es'], otro) < 2 or n['es'] == otro:
        return antes
    return n['es'] > otro


# ---------------------------------------------------------------- columnas
def _calle(rs, x0, x1, alto_linea):
    """Mejor calle vertical entre x0 y x1: (posición, renglones que la cruzan) o None si no hay dos columnas."""
    ancho = x1 - x0
    if len(rs) < 6 or ancho < 12 * alto_linea:
        return None
    mejor, buenas = None, []
    paso = max(1.0, ancho / 160)
    x = x0 + .18 * ancho
    while x <= x1 - .18 * ancho:
        g = .35 * alto_linea                                     # la calle tiene que tener algo de ancho
        cruzan = [r for r in rs if r['x0'] < x - g and r['x1'] > x + g]
        izq = [r for r in rs if r['x1'] <= x + g and r not in cruzan]
        der = [r for r in rs if r['x0'] >= x - g and r not in cruzan]
        if len(izq) >= 4 and len(der) >= 4 and len(cruzan) <= .45 * len(rs):
            # los dos lados tienen que estar uno al lado del otro y ser columnas de texto, no una lista con números
            a0, a1 = min(r['y0'] for r in izq), max(r['y1'] for r in izq)
            b0, b1 = min(r['y0'] for r in der), max(r['y1'] for r in der)
            comun = min(a1, b1) - max(a0, b0)
            pl = lambda v: sum(len(r['t'].split()) for r in v) / len(v)
            an = lambda v: sorted(r['x1'] - r['x0'] for r in v)[min(len(v) - 1, int(.72 * len(v)))]      # de un lado puede haber un gráfico, con sus números, arriba del texto
            if comun > .4 * min(a1 - a0, b1 - b0) and pl(izq) >= 2.5 and pl(der) >= 2.5 and an(izq) > .16 * ancho and an(der) > .16 * ancho:
                p = (len(cruzan), -min(len(izq), len(der)), abs(x - (x0 + x1) / 2))
                buenas.append((x, p[:2]))
                if mejor is None or p < mejor[0]:
                    mejor = (p, x, g)
        x += paso
    if not mejor:
        return None
    a = b = mejor[1]                                             # en el medio del blanco, no pegada a una de las columnas
    iguales = [x for x, p in buenas if p == mejor[0][:2]]
    for x in sorted(x for x in iguales if x > b):
        if x - b > 1.5 * paso:
            break
        b = x
    for x in sorted((x for x in iguales if x < a), reverse=True):
        if a - x > 1.5 * paso:
            break
        a = x
    return (a + b) / 2, mejor[2]


def por_renglon(rs):
    """Ordena de arriba abajo y, los que están a la misma altura, de izquierda a derecha."""
    filas = []
    for r in sorted(rs, key=lambda r: (r['y0'] + r['y1']) / 2):
        c, al = (r['y0'] + r['y1']) / 2, max(1, r['y1'] - r['y0'])
        for f in filas[-3:]:
            if abs(f[0] - c) < .5 * min(f[1], al) and all(min(r['x1'], q['x1']) - max(r['x0'], q['x0']) < .3 * min(r['x1'] - r['x0'], q['x1'] - q['x0']) for q in f[2]):
                f[2].append(r)
                break
        else:
            filas.append((c, al, [r]))
    return [r for f in filas for r in sorted(f[2], key=lambda r: r['x0'])]


def _franja(rs, ancho, al):
    """De dónde a dónde de la hoja hay dos renglones largos uno al lado del otro, con la calle siempre en el mismo lugar. None: no hay."""
    v, arriba, abajo = _franjas(rs, ancho, al)
    m = max(v, key=lambda f: f[0], default=None)
    return None if not m or m[1] <= arriba and m[2] >= abajo else m[1:3]


def _franjas(rs, ancho, al):
    """Todas: ([(renglones, desde, hasta, izquierda de la calle, derecha)], altura del primer renglón de la hoja, altura del último)."""
    if len(rs) < 12 or ancho < 12 * al:
        return [], 0, 0
    filas = []
    for r in rs:                                                 # vienen de arriba abajo
        c = (r['y0'] + r['y1']) / 2
        if filas and abs(filas[-1][0] - c) < .5 * al:
            filas[-1][1].append(r)
        else:
            filas.append((c, [r]))
    calle = []
    for c, f in filas:
        f = sorted(f, key=lambda r: r['x0'])
        si = len(f) == 2 and all(.28 * ancho < r['x1'] - r['x0'] < .6 * ancho and len(r['t'].split()) >= 3 for r in f) and f[1]['x0'] - f[0]['x1'] > .5 * al
        calle.append((f[0]['x1'], f[1]['x0']) if si else None)
    todas = []
    i = 0
    while i < len(filas):
        if not calle[i]:
            i += 1
            continue
        a, d, j, n = *calle[i], i, 1
        for k in range(i + 1, len(filas)):
            if calle[k] and max(a, calle[k][0]) < min(d, calle[k][1]) - .4 * al:
                a, d, j, n = max(a, calle[k][0]), min(d, calle[k][1]), k, n + 1
            elif k - j > 2 or any(r['x0'] < a - al and r['x1'] > d + al for r in filas[k][1]):
                break
        if n >= 5:
            # el último renglón de un párrafo queda solo de su lado: también es de la franja
            while j + 1 < len(filas) and len(filas[j + 1][1]) <= 2 and all(r['x1'] < (a + d) / 2 or r['x0'] > (a + d) / 2 for r in filas[j + 1][1]) and filas[j + 1][0] - filas[j][0] < 1.9 * (filas[j][0] - filas[i][0]) / max(1, j - i) and \
                    any(r['x1'] - r['x0'] > .2 * ancho for r in filas[j + 1][1]):
                j += 1
            while i and len(filas[i - 1][1]) <= 2 and all(r['x1'] < (a + d) / 2 or r['x0'] > (a + d) / 2 for r in filas[i - 1][1]) and filas[i][0] - filas[i - 1][0] < 1.9 * (filas[j][0] - filas[i][0]) / max(1, j - i) and \
                    any(r['x1'] - r['x0'] > .2 * ancho for r in filas[i - 1][1]):
                i -= 1
            todas.append((n, filas[i][0] - .4 * al, filas[j][0] + .4 * al, a, d))
        i = j + 1
    return todas, filas[0][0], filas[-1][0]


def franjas_mezcladas(bs):
    """Debajo de un cuadro, o arriba de una figura, dos columnas de texto que quedaron renglón de una y renglón de la otra: en esa franja, y nada más que ahí,
    primero la izquierda y después la derecha. Tiene que leerse mejor así. Lo que sigue arriba y abajo con la misma calle (un recuadro al lado del texto), también."""
    rs = [r for b in bs for r in b]
    if len(rs) < 12 or not all(r.get('l') for r in rs):
        return None
    al = sorted(r['y1'] - r['y0'] for r in rs)[len(rs) // 2] or 10
    x0, x1 = min(r['x0'] for r in rs), max(r['x1'] for r in rs)
    m = lambda r: (r['y0'] + r['y1']) / 2
    junta = lambda w: re.sub(r'(?<=[a-záéíóúñ])- (?=[a-záéíóúñ])', '', ' '.join(r['t'] for r in w))
    hecho = False

    def corre(v):                                                # una oración que baja de renglón en renglón
        v = sorted(v, key=m)
        return len(v) > 3 and sum(bool(re.match(r'^[a-záéíóúñ(]', b['t'])) and not re.search(r'[.:;]$', a['t']) for a, b in zip(v, v[1:])) / (len(v) - 1)

    def separar(bs, v, x, firme):
        lado = [(r['x0'] + r['x1']) / 2 > x for r in v]
        nuevo = [sorted((r for r, s in zip(v, lado) if s == k), key=m) for k in (False, True)]
        if min(map(len, nuevo)) < 3 or sum(p != q for p, q in zip(lado, lado[1:])) < (4 if firme else 3):
            return None
        if not firme:                                            # acá no hay renglones largos de los dos lados: que no sea un cuadro
            d = sorted(min(abs(m(r) - m(q)) for q in nuevo[1]) / al for r in nuevo[0] if m(nuevo[1][0]) - al < m(r) < m(nuevo[1][-1]) + al)
            if len(d) < 3 or max(map(corre, nuevo)) < .5 or d[len(d) // 2] <= .12 and min(map(corre, nuevo)) < .4:
                return None
        if fluidez(junta(nuevo[0] + nuevo[1]))[1] < fluidez(junta(v))[1] + (1.5 if firme else 0):
            return None
        fuera, out, puesto = {id(r) for r in v}, [], False
        for b in bs:
            act = []
            for r in b:
                if id(r) in fuera:
                    if act:
                        out.append(act)
                        act = []
                    if not puesto:
                        out += [c for w in nuevo for c in en_bloques(w)]
                        puesto = True
                else:
                    act.append(r)
            if act:
                out.append(act)
        return out
    for _, y0, y1, a, d in _franjas(por_renglon(rs), x1 - x0, al)[0]:
        x = (a + d) / 2
        cruza = lambda r: r['x0'] < x - .3 * al and r['x1'] > x + .3 * al
        for zona in (0, 1, -1):
            todos = [r for b in bs for r in b]
            if not zona:
                v = [r for r in todos if y0 <= m(r) <= y1]
                if any(map(cruza, v)):
                    break
            else:
                k, fin = [], y1 if zona > 0 else y0
                for r in sorted((r for r in todos if (m(r) - fin) * zona > 0), key=lambda r: m(r) * zona):
                    if cruza(r) or abs(m(r) - fin) > 5 * al:
                        break
                    k.append(r)
                    fin = m(r)
                k = {id(r) for r in k}
                v = [r for r in todos if id(r) in k]
            nb = separar(bs, v, x, not zona) if len(v) >= 6 else None
            if nb:
                bs, hecho = nb, True
    return bs if hecho else None


BAJADAS = [0]                                                    # cuántas veces empezó una figura debajo de dos columnas


def ordenar(rs, prof=0):
    """Renglones sueltos → grupos en orden de lectura. Donde hay columnas, primero la izquierda entera y después la derecha;
    los títulos y notas que cruzan toda la hoja cortan la página en franjas."""
    if not rs:
        return []
    rs = por_renglon(rs)
    al = sorted(r['y1'] - r['y0'] for r in rs)[len(rs) // 2] or 10
    x0, x1 = min(r['x0'] for r in rs), max(r['x1'] for r in rs)
    c = _calle(rs, x0, x1, al) if prof < 4 else None
    f = _franja(rs, x1 - x0, al) if prof < 3 else None           # dos columnas solo en una parte de la hoja: abajo hay un cuadro, por ejemplo
    if c and f:                                                  # la calle es la del cuadro: las columnas del texto la cruzan
        v = [r for r in rs if f[0] <= (r['y0'] + r['y1']) / 2 <= f[1]]
        if sum(r['x0'] < c[0] - c[1] and r['x1'] > c[0] + c[1] for r in v) >= .35 * len(v):
            c = None
    if not c:
        if f:
            arriba, medio, abajo = [r for r in rs if (r['y0'] + r['y1']) / 2 < f[0]], [r for r in rs if f[0] <= (r['y0'] + r['y1']) / 2 <= f[1]], [r for r in rs if (r['y0'] + r['y1']) / 2 > f[1]]
            return [g for p in (arriba, medio, abajo) if p for g in ordenar(p, prof + (1 if p is medio else 2))]
        return [rs]
    x, g = c
    out, izq, der = [], [], []
    if prof == 0 and len(rs) >= 12:                              # el encabezado de la hoja, arriba de la segunda columna: va primero, no entre las dos
        v = sorted(rs, key=lambda q: q['y0'])
        k = next((k for k in (1, 2) if v[k]['y0'] - max(q['y1'] for q in v[:k]) > 1.1 * al), None)
        if k and all(q['x0'] >= x - g and len(q['t']) < 90 for q in v[:k]) and sum(q['x1'] <= x + g for q in v[k:k + 8]) >= 2 and sum(q['x0'] >= x - g for q in v[k:k + 8]) >= 2:
            BAJADAS[0] += 1
            fuera = {id(q) for q in v[:k]}
            cab = sorted(v[:k], key=lambda q: q['x0']) if k == 2 and abs(v[0]['y0'] - v[1]['y0']) < .6 * al else v[:k]
            return [cab] + ordenar([q for q in rs if id(q) not in fuera], prof)

    def soltar():
        med = lambda v, f: sorted(map(f, v))[len(v) // 2]
        an, le = lambda r: r['x1'] - r['x0'], lambda r: r.get('tam') or r['y1'] - r['y0']
        notas_ = len(izq) >= 4 and len(der) >= 4 and med(izq, an) < .5 * med(der, an) and med(izq, le) < .93 * med(der, le)      # notas en el margen izquierdo, en letra más chica: van después del texto
        for lado in (der, izq) if notas_ else (izq, der):
            if lado:
                out.extend(ordenar(list(lado), prof + 1))
        izq.clear()
        der.clear()

    def de_abajo(r):
        """Debajo de las dos columnas empieza una figura, y su título o su primer rótulo no cruzan la calle: son de la franja que viene, no el final de una columna."""
        if len(izq) < 4 or len(der) < 4:
            return []
        cola = []                                                # de cada columna, los renglones del final que tienen un blanco grande arriba
        for lado in (izq, der):
            v = sorted(lado, key=lambda q: q['y0'])
            k = next((k for k in range(max(3, len(v) - 4), len(v)) if v[k]['y0'] - max(q['y1'] for q in v[:k]) > 1.25 * al), None)
            cola.append(v[k:] if k is not None else [])
        while cola[0] or cola[1]:                                # y que están más abajo que todo lo demás
            fuera = {id(q) for v in cola for q in v}
            fin = max(q['y1'] for q in izq + der if id(q) not in fuera)
            malos = [v for v in cola if v and v[0]['y0'] < fin - .6 * al]
            if not malos:
                break
            for v in malos:
                v.clear()
        v = sorted(cola[0] + cola[1], key=lambda q: q['y0'])
        if not v or r['y0'] - max(q['y1'] for q in v) > 2.5 * al:
            return []
        return v

    def figura(y):
        """Lo que hay desde esa altura hasta donde vuelven las dos columnas: se lee renglón por renglón, de izquierda a derecha."""
        v = sorted((q for q in rs if q['y0'] >= y - .1 * al), key=lambda q: q['y0'])
        cruza = lambda q: q['x0'] < x - g and q['x1'] > x + g
        for k in range(1, len(v)):
            if v[k]['y0'] - max(q['y1'] for q in v[:k]) > 1.5 * al and not any(cruza(q) for q in v[k:k + 8]) and sum(q['x1'] <= x + g for q in v[k:k + 12]) >= 4 and sum(q['x0'] >= x - g for q in v[k:k + 12]) >= 4:
                v = v[:k]
                break
        if sum(cruza(q) for q in v) < 2 or len(v) > 40:
            return []
        out_, usado = [], set()
        for q in v:                                              # los que están a la misma altura, de izquierda a derecha
            if id(q) in usado:
                continue
            m = (q['y0'] + q['y1']) / 2
            f = sorted((z for z in v if id(z) not in usado and abs((z['y0'] + z['y1']) / 2 - m) < .5 * al), key=lambda z: z['x0'])
            usado |= {id(z) for z in f}
            out_ += f
        return out_
    hechos = set()
    for r in rs:
        if id(r) in hechos:
            continue
        if r['x0'] < x - g and r['x1'] > x + g:                  # cruza: cierra la franja, salvo que caiga suelto adentro
            resto = de_abajo(r)
            if resto:
                BAJADAS[0] += 1
                fuera = {id(q) for q in resto}
                izq[:], der[:] = [q for q in izq if id(q) not in fuera], [q for q in der if id(q) not in fuera]
                toda = figura(min(q['y0'] for q in resto))
                if toda:
                    soltar()
                    out.append(toda)
                    hechos |= {id(q) for q in toda}
                    continue
            soltar()
            if resto:
                out.append(resto)
            if out and out[-1][-1].get('cruza') and r['y0'] - out[-1][-1]['y1'] < 1.2 * al:
                out[-1].append(dict(r, cruza=1))
            else:
                out.append([dict(r, cruza=1)])
        elif r['x1'] <= x + g:
            izq.append(r)
        else:
            der.append(r)
    soltar()
    return out


def _corte_de_calle(r, b, al, conocida=None):
    """Dónde partir un renglón que cruza la calle, si lo que sigue empieza en «b»: (puntos, palabra, lugar adentro de la palabra o None).
    Los puntos dicen cuánto se parece a dos pedazos sueltos: empieza justo en la columna, el blanco es más grande que los demás, corta una palabra."""
    l = r['l']
    bl = sorted(y[0] - x[1] for x, y in zip(l, l[1:])) or [0]
    normal = max(.12 * al, bl[len(bl) // 2])
    limpia = lambda w: w[2].strip('.,;:()«»“”"¿?¡!*').lower()
    letra = lambda w: any(ch.isalnum() for ch in w[2])
    mejor = None
    for j in range(1, len(l)):
        d = abs(l[j][0] - b)
        if d > .8 * al or not letra(l[j]) and j + 1 < len(l) and abs(l[j + 1][0] - b) < .8 * al:
            continue
        k = j - 1
        while k > 0 and not letra(l[k]) and len(l[k][2]) == 1:   # una manchita suelta en la calle
            k -= 1
        g = l[j][0] - l[k][1]
        p = 1.8 if d < .4 * al else .5
        p += 2.0 if g > 1.9 * normal else .8 if g > 1.35 * normal else -.4 if g < .8 * normal else 0
        a, z = l[k][2], limpia(l[j])
        if re.search(r'[a-záéíóúñü]-$', a):
            p += 3
        elif re.search(r'[.:;?!]$', a) and l[j][2][:1].islower():
            p += .7
        else:
            s = sigue(limpia(l[k]), z)
            p += -1.2 if s > 1.5 else .6 if s < -1 else 0
        if conocida and len(z) > 2 and z.isalpha() and l[j][2][:1].islower() and not conocida(z):
            p += 1.5                                             # «fascículo | canismos»: es la segunda mitad de una palabra
        if mejor is None or p > mejor[0]:
            mejor = (p, j, None)
    for j, w in enumerate(l):                                    # «variacio-El»: las dos columnas pegadas en una sola palabra
        m = re.match(r'([^\W\d_]{2,}-)([^\W\d_]\w*.*)$', w[2])
        if m and w[0] + .6 * al < b < w[1] - .3 * al:
            x = w[0] + (w[1] - w[0]) * len(m[1]) / len(w[2])
            p = 3.2 - (0 if abs(x - b) < .8 * al else 2)
            if mejor is None or p > mejor[0]:
                mejor = (p, j, len(m[1]))
    return mejor


def partir_en_calles(rs, conocida=None):
    """Renglones que cruzan de una columna a la otra por una calle angosta («incluyen patolo- | tancia que los pacientes»): se parten donde, en varios renglones
    seguidos, hay un blanco en el mismo lugar y lo que sigue empieza a la misma altura de la hoja. Devuelve (renglones, cuántos se partieron)."""
    rs = [r for r in rs if r.get('l')]
    if len(rs) < 8:
        return rs, 0
    med = lambda v: sorted(v)[len(v) // 2]
    al = med([min(r['y1'] - r['y0'], 1.35 * (r.get('tam') or 99)) for r in rs]) or 10
    izq, der = min(r['x0'] for r in rs), max(r['x1'] for r in rs)

    def altura(r, x):
        """A qué altura pasa el renglón por ese lugar (las hojas vienen torcidas)."""
        e = r.get('eje') or ()
        if len(e) < 2 or e[-1][0] - e[0][0] < 1:
            return (r['y0'] + r['y1']) / 2
        x = min(max(x, e[0][0]), e[-1][0])
        k = next((k for k in range(1, len(e)) if e[k][0] >= x), len(e) - 1)
        (a, c), (b, d) = e[k - 1], e[k]
        return c + (d - c) * (x - a) / (b - a) if b - a > .01 else d
    orden = sorted(rs, key=lambda r: (r['y0'] + r['y1']) / 2)
    blancos = [[(a[1], b[0]) for a, b in zip(r['l'], r['l'][1:]) if b[0] - a[1] > .6 * al and izq + .15 * (der - izq) < b[0] < izq + .9 * (der - izq)] for r in orden]
    usados, partir = set(), {}
    while True:
        mejor = None
        for x in sorted({round(g1) for k, v in enumerate(blancos) if k not in usados for _, g1 in v}):
            run = []                                             # [índice, blanco o None]
            for k, r in enumerate(orden + [None]):
                e = None
                if r is not None and k not in usados:
                    g = next(((a, b) for a, b in blancos[k] if abs(b - x) < .9 * al), None)
                    if g:
                        e = (k, g)
                    elif r['x1'] < x - .3 * al or r['x0'] > x - .9 * al:
                        e = (k, None)
                if e:
                    run.append(e)
                    continue
                n = sum(g is not None for _, g in run)
                if n >= 4 and n + sum(g is None and orden[k]['x0'] > x - .9 * al for k, g in run) >= .3 * len(run):
                    # del lado derecho tienen que empezar todos en el mismo lugar, y del izquierdo no pasarse
                    ini = sorted([g[1] for _, g in run if g] + [orden[k]['x0'] for k, g in run if g is None and orden[k]['x0'] > x - .9 * al])
                    fin = [g[0] for _, g in run if g]
                    m = ini[len(ini) // 2]
                    parejos = sum(abs(v - m) < .55 * al for v in ini) / len(ini)
                    texto = sum(len(w[2]) for k, g in run if g for w in orden[k]['l'])
                    if parejos >= .7 and max(fin) < m and texto > 40 * n and (mejor is None or n > mejor[0]):
                        mejor = (n, x, list(run))
                run = []
        if not mejor:
            break
        run = mejor[2]
        for k, g in run:
            usados.add(k)
            if g:
                partir[id(orden[k])] = (next(j for j, w in enumerate(orden[k]['l']) if abs(w[0] - g[1]) < .01), None)
        # la calle sigue para arriba y para abajo, aunque el blanco sea más chico: por dónde pasa (derecha o torcida) lo dicen los que ya se partieron
        pts = [(altura(orden[k], g[1]), g[1]) for k, g in run if g] + [(altura(orden[k], orden[k]['x0']), orden[k]['x0']) for k, g in run if g is None and abs(orden[k]['x0'] - mejor[1]) < .9 * al]
        ym, xm = sum(y for y, _ in pts) / len(pts), med([x for _, x in pts])
        pend = [(x2 - x1) / (y2 - y1) for n1, (y1, x1) in enumerate(pts) for y2, x2 in pts[n1 + 1:] if abs(y2 - y1) > 4 * al]
        m = max(-.06, min(.06, med(pend))) if len(pend) >= 3 else 0
        calle = lambda y: xm + m * (y - ym)
        for paso, k in ((-1, run[0][0]), (1, run[-1][0])):
            suma, tope, fijos, dudosos = 0.0, 0.0, [], []
            while True:
                k += paso
                if not 0 <= k < len(orden) or k in usados:
                    break
                r = orden[k]
                b = calle(altura(r, xm))
                if r['x1'] < b - .3 * al or r['x0'] > b - .9 * al:
                    if len([1 for q in dudosos if q[1] is None]) > 8:
                        break
                    dudosos.append((k, None))
                    continue
                v = _corte_de_calle(r, b, al, conocida)
                if not v:
                    break
                suma += v[0] - 1.2
                dudosos.append((k, v[1:]))
                if suma < tope - 2:
                    break
                if suma > tope + .3:
                    tope = suma
                    fijos += dudosos
                    dudosos = []
            if tope >= 1.5:
                for k, v in fijos:
                    usados.add(k)
                    if v:
                        partir[id(orden[k])] = v
    if not partir:
        return rs, 0
    out = []
    for r in rs:
        if id(r) not in partir:
            out.append(r)
            continue
        j, h = partir[id(r)]
        l, mg = list(r['l']), [list(v) for v in r['mg']] if r.get('mg') and len(r['mg'][0]) == len(r['l']) else None
        if h:                                                    # se parte la palabra que quedó pegada
            w = l[j]
            x = w[0] + (w[1] - w[0]) * h / len(w[2])
            l[j:j + 1] = [(w[0], x - .5, w[2][:h], *w[3:]), (x + .5, w[1], w[2][h:], *w[3:])]
            if mg:
                for v in mg:
                    v.insert(j, v[j])
            j += 1
        alto = min(r['y1'] - r['y0'], 1.35 * (r.get('tam') or 99))
        for izquierda, t in ((True, l[:j]), (False, l[j:])):
            q = dict(r, l=list(t), t=' '.join(w[2] for w in t), x0=t[0][0], x1=t[-1][1])
            if len(r.get('eje') or ()) > 1:
                cy = altura(r, (q['x0'] + q['x1']) / 2)
                q['y0'], q['y1'] = cy - alto / 2, cy + alto / 2
            if mg:
                q['mg'] = [v[:j] if izquierda else v[j:] for v in mg]
            con = [int(w[4]) for w in t if len(w) > 4 and any(ch.isalnum() for ch in w[2])]
            m = sum(1 for v in con if v & 2)
            q['n'], q['su'] = bool(con) and all(v & 4 for v in con), 0 if not m else 2 if m >= len(con) - (len(con) > 6) else 1
            out.append(q)
    return out, len(partir)


def mezcladas(rs):
    """¿Están intercalados los renglones de dos columnas que no tienen nada que ver (las notas al margen y el texto)? Se ve en el lugar, sin
    entender lo que dicen: cambian de lado a cada rato y los de un lado no están a la altura de los del otro, como sí pasa en un cuadro."""
    if len(rs) < 10:
        return False
    al = sorted(r['y1'] - r['y0'] for r in rs)[len(rs) // 2] or 10
    c = _calle(por_renglon(rs), min(r['x0'] for r in rs), max(r['x1'] for r in rs), al)
    if not c:
        return False
    x, g = c
    lado = [0 if r['x1'] <= x + g else 1 if r['x0'] >= x - g else None for r in rs]
    v = [s for s in lado if s is not None]
    if sum(a != b for a, b in zip(v, v[1:])) < 6:
        return False
    cy = [[(r['y0'] + r['y1']) / 2 for r, s in zip(rs, lado) if s == k] for k in (0, 1)]
    a, b = sorted(cy, key=len)
    d = sorted(min(abs(y - z) for z in b) / al for y in a if min(b) - al < y < max(b) + al)
    return len(d) >= 4 and d[len(d) // 2] > .17


def en_bloques(grupo):
    """Un grupo de renglones ya ordenados → bloques, cortando donde hay un blanco grande."""
    out = []
    for r in grupo:
        if out:
            a = out[-1][-1]
            al = max(1, min(a['y1'] - a['y0'], r['y1'] - r['y0']))
            sol = min(a['y1'], r['y1']) - max(a['y0'], r['y0'])
            if sol > .6 * al and r['x0'] >= a['x1'] - 2:            # el mismo renglón partido por un espacio
                a['t'] += ' ' + r['t']
                a['x1'], a['y0'], a['y1'] = max(a['x1'], r['x1']), min(a['y0'], r['y0']), max(a['y1'], r['y1'])
                for k in ('l', 'it', 'mat', 'mi'):
                    if k in a and k in r:
                        a[k] = a[k] + r[k]
                if a.get('mg') and r.get('mg'):
                    a['mg'] = [list(u) + list(v) for u, v in zip(a['mg'], r['mg'])]
                for k in ('mi', 'mg'):
                    if k in a and k not in r:
                        del a[k]
                continue
            if r['y0'] - a['y1'] < .75 * al and r['y0'] >= a['y0'] - .3 * al:
                out[-1].append(dict(r))
                continue
        out.append([dict(r)])
    return out


# ---------------------------------------------------------------- tildes guardadas con otro código
def de_mac(t):
    sal = []
    for ch in t:
        if ord(ch) < 128:
            sal.append(ch)
            continue
        try:
            sal.append(ch.encode('mac_roman').decode('cp1252'))
        except (UnicodeEncodeError, UnicodeDecodeError):
            sal.append(ch)
    return ''.join(sal)


def tildes(t):
    """«teorÌa», «sÛlo», «espaÒol»: letras del castellano guardadas con la tabla de Mac. Devuelve (veces, si es así)."""
    n = len(re.findall(r'[a-z][ÌÛÒ˙]|[a-z]·[a-z]|[ÌÛÒ][a-z]', t))
    b = len(re.findall(r'[a-z][áéíóúñ]|[áéíóúñ][a-z]', t))
    return n, n >= 5 and n > b


def dos_paginas(rs, ancho, alto):
    """Una hoja apaisada con dos páginas de un libro: la x del lomo, o None. Una de las dos tiene que ser texto corrido de lado a lado; la otra puede ser una figura,
    con pedazos sueltos que si no se meten entre los renglones de la primera."""
    if ancho < 1.15 * alto or len(rs) < 14:
        return None
    al = sorted(r['y1'] - r['y0'] for r in rs)[len(rs) // 2]
    mejor = None
    for x in range(int(.36 * ancho), int(.64 * ancho), 2):
        cruzan = sum(r['x0'] < x < r['x1'] for r in rs)
        if cruzan > 1:
            continue
        a = max((r['x1'] for r in rs if r['x1'] <= x), default=0)
        b = min((r['x0'] for r in rs if r['x0'] >= x), default=ancho)
        if b - a > 1.5 * al and (mejor is None or (cruzan, a - b) < mejor[0]):
            mejor = ((cruzan, a - b), (a + b) / 2)
    if not mejor:
        return None
    x = mejor[1]
    lados = [[r for r in rs if r['x1'] <= x], [r for r in rs if r['x0'] >= x]]

    def corrido(v):                                              # ¿renglones llenos, parejos de los dos lados?
        if len(v) < 10:
            return False
        W = sorted(r['x1'] - r['x0'] for r in v)[int(.8 * len(v))]
        ll = [r for r in v if r['x1'] - r['x0'] > .9 * W]
        if W < .25 * ancho or len(ll) < .5 * len(v):
            return False
        x0, x1 = sorted(r['x0'] for r in ll)[len(ll) // 2], sorted(r['x1'] for r in ll)[len(ll) // 2]
        return sum(abs(r['x0'] - x0) < 2.5 * al and abs(r['x1'] - x1) < 1.5 * al for r in ll) >= .8 * len(ll)
    c = [corrido(v) for v in lados]
    return x if any(c) and all(len(v) >= 2 for v in lados) else None
