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
    mejor = None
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
            an = lambda v: sorted(r['x1'] - r['x0'] for r in v)[len(v) // 2]
            if comun > .4 * min(a1 - a0, b1 - b0) and pl(izq) >= 2.5 and pl(der) >= 2.5 and an(izq) > .16 * ancho and an(der) > .16 * ancho:
                p = (len(cruzan), -min(len(izq), len(der)), abs(x - (x0 + x1) / 2))
                if mejor is None or p < mejor[0]:
                    mejor = (p, x, g)
        x += paso
    return mejor and (mejor[1], mejor[2])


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


def ordenar(rs, prof=0):
    """Renglones sueltos → grupos en orden de lectura. Donde hay columnas, primero la izquierda entera y después la derecha;
    los títulos y notas que cruzan toda la hoja cortan la página en franjas."""
    if not rs:
        return []
    rs = por_renglon(rs)
    al = sorted(r['y1'] - r['y0'] for r in rs)[len(rs) // 2] or 10
    x0, x1 = min(r['x0'] for r in rs), max(r['x1'] for r in rs)
    c = _calle(rs, x0, x1, al) if prof < 4 else None
    if not c:
        return [rs]
    x, g = c
    out, izq, der = [], [], []

    def soltar():
        for lado in (izq, der):
            if lado:
                out.extend(ordenar(list(lado), prof + 1))
        izq.clear()
        der.clear()
    for r in rs:
        if r['x0'] < x - g and r['x1'] > x + g:                  # cruza: cierra la franja, salvo que caiga suelto adentro
            soltar()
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
                for k in ('l', 'it', 'mat'):
                    if k in a and k in r:
                        a[k] = a[k] + r[k]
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
