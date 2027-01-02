"""Repaso de una hoja escaneada, con los renglones ya leídos y antes de armar los párrafos (1/1/2027). Trabaja con lo que quedó guardado de cada
palabra (su lugar y el grosor de su trazo), así que se puede repetir sin leer de nuevo la imagen:

- la viñeta que se leyó como una letra («e Mesosistema»), por su lugar, debajo de las otras;
- el rótulo que va en el margen, al lado del texto («un tan- La angustia. to grandilocuentes»);
- la negrita que no es negrita, sino la fotocopia más oscura en esa parte de la hoja;
- el punto que es una coma («un río o un lago. y otros»);
- la raya de un inciso, que a veces sale como guion («-como ya hemos visto—»);
- el número que abre una nota al pie, leído como uno común («16 [El libro de Maxwell»)."""
import collections
import re

import numpy as np

from . import consenso, cursiva, notas, red, sentido, simbolos, tablas

LETRA = 'A-Za-zÁÉÍÓÚÜÑáéíóúüñàèìòùâêîôûäëïöçÇ'
FIN = re.compile(r'[.:;?!…»”"\')\]]\d{0,3}$')


def _poner(r, j, t):
    w = r['l'][j]
    r['l'][j] = tuple(w[:2]) + (t,) + tuple(w[3:])
    r['t'] = ' '.join(x[2] for x in r['l'])


def _alto(rs):
    v = sorted(r.get('tam') or r['y1'] - r['y0'] for r in rs)
    return max(3.0, v[len(v) // 2]) if v else 10.0


def _medio(r):
    e = r.get('eje')
    return (e[0][1] + e[-1][1]) / 2 if e else (r['y0'] + r['y1']) / 2


# ---------------------------------------------------------------- viñetas
RARA = re.compile(r'^(?:[eo0*+.·°º¢©®~=]|[«»"\'“”‘’][.]?|[e*][.,])$')
CONJUNCION = re.compile(r'^(?:[iíhyIÍHY])')


def vinetas(rs, al):
    """La viñeta leída como otra cosa. Vale si está debajo de una viñeta segura, o si hay varias así, una debajo de otra."""
    con = [r for r in rs if r.get('l') and len(r['l']) > 1]
    hay = [r['l'][0][0] for r in con if r['l'][0][2] in tuple(simbolos.VINETA)]

    def puede(r):
        a, b = r['l'][0], r['l'][1]
        if not RARA.match(a[2]) or b[0] - a[1] < .1 * al or a[1] - a[0] > 1.3 * al or not re.match(rf'^[¿¡«“"(\']*[{LETRA}\d]', b[2]):
            return False
        if a[2] in 'eo0' and len(a[2]) == 1:                     # «e» solo va delante de «i»; «o», de cualquier cosa
            return not CONJUNCION.match(b[2]) if a[2] == 'e' else b[2][:1].isupper()
        return True
    can = [r for r in con if puede(r)]
    n = 0
    # «* Es el piloto que…» / «* Lo importante…»: dos o más asteriscos que abren renglón, en la letra del texto, son viñetas (una sola, al pie, es una nota)
    ast = [r for r in con if r['l'][0][2] in ('*', '*.', '«') and r['l'][0][2] != '«' and re.match(r'^[¿¡«“"(\']*[A-ZÁÉÍÓÚÑ]', r['l'][1][2]) and r['l'][1][0] - r['l'][0][1] > .1 * al and (r.get('tam') or al) > .9 * al]
    abajo = max((r['y1'] for r in rs), default=0) - .2 * (max((r['y1'] for r in rs), default=0) - min((r['y0'] for r in rs), default=0))
    if len(ast) >= 2 and any(r['y0'] < abajo for r in ast) or ast and len(hay) + sum(puede(r) for r in con) >= 2 and all(r['y0'] < abajo for r in ast):
        for r in ast:
            _poner(r, 0, '•')
            hay.append(r['l'][0][0])
            n += 1
    serie = [r for r in con if r['l'][0][2] in ('•', '*', '•.', '-', '–') and r['l'][1][0] - r['l'][0][1] > .1 * al]
    for r in con:                                                # «* padeciendo…; * aun teniendo…; o luche contra…»: debajo de otras, con la misma sangría
        if r['l'][0][2] in ('o', 'e', '0', '°', 'º', '»', '«', '+', '¢', '>', '.') and len(r['l']) > 1 and r not in can and re.match(rf'^[¿¡«“"(\']*[{LETRA}]', r['l'][1][2]):
            g = [s for s in serie if abs(s['l'][0][0] - r['l'][0][0]) < .5 * al and abs(s['l'][1][0] - r['l'][1][0]) < .6 * al]
            arriba = [s for s in rs if 0 < _medio(r) - _medio(s) < 2.6 * al and min(s['x1'], r['x1']) > max(s['x0'], r['x0'])]
            if len(g) >= 2 and (not arriba or re.search(r'[.;:,?!]$', max(arriba, key=_medio)['t'])):
                _poner(r, 0, g[0]['l'][0][2])
                n += 1
    for r in can:
        x = r['l'][0][0]
        junto = any(abs(x - h) < .6 * al for h in hay)
        if not junto and not hay:
            pares = [q for q in can if abs(q['l'][0][0] - x) < .5 * al]
            junto = len(pares) >= 2 and any(q['l'][0][2] in 'e+°º¢©®.·' for q in pares) and sum(q['l'][1][2][:1].isupper() for q in pares) >= .7 * len(pares)
        if junto:
            _poner(r, 0, '•')
            r['tx'] = r['l'][1][0]
            n += 1
    return n


def tildes(rs, al):
    """Una lista con tildes («✓») en lugar de viñetas: cada una se leyó «Y», «V» o «y», separada de su texto, unas debajo de otras."""
    can = []
    for r in rs:
        if not r.get('l') or r['l'][0][2] not in ('Y', 'y', 'V', 'v', '√', '✓', '✔', 'Y.', 'V.'):
            continue
        q = None if len(r['l']) > 1 else _al_lado(rs, r, al, True)
        if (r['l'][1][0] if len(r['l']) > 1 else q['x0'] if q else -1e9) - r['l'][0][1] > .6 * al:
            can.append((r, r['l'][1][2] if len(r['l']) > 1 else q['t']))
    n = 0
    for r, _ in can:
        col = [(q, t) for q, t in can if abs(q['x0'] - r['x0']) < .6 * al]
        if len(col) >= 3 and sum(bool(re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ\d]', t)) for _, t in col) >= .7 * len(col):
            _poner(r, 0, '•')
            n += 1
    return n


def vinetas_de_mas(rs, al):
    """Una manchita delante de la otra mitad de una palabra cortada («pode-» / «• mos aquí entrar») no es una viñeta."""
    n = 0
    for a, r in zip(rs, rs[1:]):
        if not (a.get('l') and r.get('l') and len(r['l']) > 1 and r['l'][0][2] in ('•', '*', '-', '–', '—', '·', '“', '"', '.') and re.match(r'^[a-záéíóúüñ]', r['l'][1][2]) and 0 < _medio(r) - _medio(a) < 2.4 * al):
            continue
        aire = r['l'][1][0] - r['l'][0][1]                       # un agujero de la hoja, lejos del texto: «…problemas dentro de la» / «•      sociedad en cuanto»
        lejos = aire > 2.2 * al and -.8 * al < a['l'][0][0] - r['l'][1][0] < 3 * al and abs(a['x1'] - r['x1']) < 1.5 * al and re.search(rf'[{LETRA},]$', a['t']) and sum(abs(s['x0'] - r['l'][1][0]) < .35 * al for s in rs) >= 4
        if re.search(rf'[{LETRA}]-$', a['t']) or lejos:
            r['l'] = list(r['l'][1:])
            if r.get('mg'):
                r['mg'] = [x[1:] for x in r['mg']]
            r.update(t=' '.join(w[2] for w in r['l']), x0=r['l'][0][0])
            n += 1
    return n


def la_letra_a(rs, al):
    """Un solo punto en toda la hoja, en el borde del texto corrido y a mitad de una frase («inestimable; • Sandra Bartky por su trabajo»): es la «a»."""
    con = [r for r in rs if r.get('l') and len(r['l']) > 1 and r['l'][0][2] in ('•', '*')]
    if len(con) != 1 or any(w[2] in ('•', '*') for r in rs for w in (r.get('l') or ())[1:]):
        return 0
    r, w = con[0], con[0]['l'][0]
    col = sorted((s for s in rs if s is not r and abs(s['x0'] - w[0]) < .35 * al and s['x1'] - s['x0'] > 12 * al), key=_medio)
    arriba = [s for s in col if 0 < _medio(r) - _medio(s) < 2.4 * al]
    if len(col) < 6 or not arriba or not w[3] and r['l'][1][0] - w[1] > 1.2 * al:
        return 0
    u, borde = arriba[-1], sorted(s['x1'] for s in col)[int(.6 * len(col))]
    if u['x1'] < borde - al or not re.search(rf'[{LETRA}][;,]?$', u['t']) or not re.match(r'^(?:[«“"]?[A-ZÁÉÍÓÚÑ]|la|las|los|él|ella|una?|su|sus|est|través|partir|pesar)', r['l'][1][2]):
        return 0
    _poner(r, 0, 'a')
    return 1


def vinetas_perdidas(rs, al):
    """Entre dos ítems con viñeta, un renglón que empieza donde empieza el texto de los otros, con mayúscula, después de un punto y con más aire que
    entre los renglones de un ítem: la viñeta está en la hoja, pero ninguna lectura la vio."""
    con = [r for r in rs if r.get('l') and len(r['l']) > 1 and r['l'][0][2] == '•']
    n = 0
    estrellas = [r for r in rs if r.get('l') and len(r['l']) > 1 and r['l'][0][2] in ('•', '*') and r['l'][1][0] - r['l'][0][1] > .1 * al]
    for r in rs:                                                 # el renglón empieza donde están las viñetas de los otros, pero su primera palabra, más adentro: la viñeta no se leyó
        if r.get('l') and r not in estrellas and r['l'][0][0] - r['x0'] > .5 * al and re.match(rf'^[¿¡«“"(\']*[{LETRA}]', r['l'][0][2]):
            g = [s for s in estrellas if abs(s['l'][0][0] - r['x0']) < .35 * al and abs(s['l'][1][0] - r['l'][0][0]) < .5 * al]
            arriba = [s for s in rs if 0 < _medio(r) - _medio(s) < 3.2 * al and min(s['x1'], r['x1']) > max(s['x0'], r['x0'])]
            if len(g) >= 2 and min(abs(_medio(s) - _medio(r)) for s in g) < 12 * al and (not arriba or re.search(r'[.;:?!]$', max(arriba, key=_medio)['t'])):
                v = g[0]['l'][0]
                r['l'] = [(v[0], v[1], v[2], False, 0)] + list(r['l'])
                if r.get('mg'):
                    r['mg'] = [[0] + list(x) for x in r['mg']]
                r.update(t=v[2] + ' ' + r['t'], tx=r['l'][1][0])
                n += 1
    for a in con:
        g = [r for r in con if abs(r['l'][0][0] - a['l'][0][0]) < .6 * al and abs(r['l'][1][0] - a['l'][1][0]) < .7 * al]
        if len(g) < 3 or a is not g[0]:
            continue
        X, b0, b1 = sorted(r['l'][1][0] for r in g)[len(g) // 2], a['l'][0][0], a['l'][0][1]
        y0, y1 = min(_medio(r) for r in g), max(_medio(r) for r in g)
        col = sorted((r for r in rs if r.get('l') and y0 <= _medio(r) <= y1 + .1 and (r in g or abs(r['x0'] - X) < .8 * al)), key=_medio)
        dys = sorted(_medio(v) - _medio(u) for u, v in zip(col, col[1:]) if v not in g)
        if not dys:
            continue
        paso = dys[len(dys) // 3]
        for u, v in zip(col, col[1:]):
            if v not in g and re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ]', v['t']) and re.search(r'[.;:?!]$', u['t']) and _medio(v) - _medio(u) > 1.12 * paso:
                w = v['l'][0]
                v['l'] = [(b0, b1, '•', False, 0)] + list(v['l'])
                if v.get('mg'):
                    v['mg'] = [[0] + list(x) for x in v['mg']]
                v.update(t='• ' + v['t'], x0=b0, tx=w[0])
                n += 1
    return n


# ---------------------------------------------------------------- lo que quedó separado de su renglón
MARCA = re.compile(r'^\(?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,4})(?:[+-]?[.)]{1,2}|[º°][.)]?)[-–—]?$|^[•—–]$')


def _junta(a, b, en_medio=()):
    """El renglón «a», con las palabras de «b» a la derecha."""
    if a.get('mg') and b.get('mg') and not en_medio:
        a['mg'] = [list(x) + list(y) for x, y in zip(a['mg'], b['mg'])]
    else:
        a.pop('mg', None)
    a['l'] = list(a['l']) + list(en_medio) + list(b['l'])
    a['t'] = ' '.join(w[2] for w in a['l'])
    a['x0'], a['x1'], a['y0'], a['y1'] = min(a['x0'], b['x0']), max(a['x1'], b['x1']), min(a['y0'], b['y0']), max(a['y1'], b['y1'])


def _al_lado(rs, r, al, derecha, menos=()):
    m, z = _medio(r), max(al, .7 * (r['y1'] - r['y0']))
    v = [q for q in rs if q is not r and id(q) not in menos and abs(_medio(q) - m) < .55 * z and (q['x0'] > r['x1'] - 1 if derecha else q['x1'] < r['x0'] + 1)]
    return min(v, key=lambda q: q['x0'] - r['x1'] if derecha else r['x0'] - q['x1'], default=None)


def _sin(bs, sacar):
    bs[:] = [b for b in ([r for r in b if id(r) not in sacar] for b in bs) if b]


ANIO = re.compile(r'^\(?(?:1[5-9]|20)\d\d[),.]?$')


def anios(bs, al):
    """Una lista de ediciones o una cronología: el año en una columna y lo demás en otra («1908   Neue Revue, 1, nº 10»). Cada año abre su renglón, y
    los que siguen, a la altura del texto, son del mismo. Cambia los bloques."""
    rs = [r for b in bs for r in b if r.get('l')]
    E, sacar = [], set()
    for r in rs:
        if not ANIO.match(r['l'][0][2]):
            continue
        k = 1
        while k < len(r['l']) and re.fullmatch(r'\(?\?\)?|[-–—]|[)(]', r['l'][k][2]):
            k += 1
        if k < len(r['l']):
            E.append([r, r['l'][k][0], r['l'][k][0] - r['l'][k - 1][1], k > 1, None])
        else:
            q = _al_lado(rs, r, al, True)
            if q and q['x0'] - r['x1'] < 5 * al and not ANIO.match(q['l'][0][2]):
                E.append([r, q['x0'], q['x0'] - r['x1'], k > 1, q])
    def fila(v):                                                 # los que empiezan en el mismo lugar y tienen el texto en el mismo lugar
        m, c = np.median([e[0]['x0'] for e in v]), np.median([e[1] for e in v if not e[3]] or [0])
        return [e for e in v if abs(e[0]['x0'] - m) < 1.3 * al and (e[3] or abs(e[1] - c) < 1.1 * al)], float(c)
    if len(E) < 3:
        return 0
    E, col = fila(E)
    if len(E) < 3 or sum(e[2] > .55 * al for e in E) < .6 * len(E):
        return 0
    lado = [r for r in rs if abs(r['x0'] - col) < 1.1 * al]
    for r, _, _, _, q in E:
        if q is not None:
            _junta(r, q)
            sacar.add(id(q))
        r['abre'] = True
        a = r
        while True:                                              # los renglones de abajo, a la altura del texto
            v = [s for s in lado if id(s) not in sacar and .5 * al < _medio(s) - _medio(a) < 1.9 * al]
            if not v:
                break
            a = min(v, key=_medio)
            a['sigue'] = True
    if sacar:
        _sin(bs, sacar)
    return len(E)


ENTRADA_DE_INDICE = re.compile(r'[^\W\d].*[,.;:]\s?\d{1,4}(?:\s?[,;–—-]\s?\d{1,4})*[nfs]{0,2}[.,]?$')


def indice_alfabetico(bs):
    """El índice del final de un libro («Receptores olfatorios, 288»), en una, dos o tres columnas: cada entrada en su renglón, no es un cuadro."""
    rs = [r for b in bs for r in b if r.get('l') and re.search(r'\w', r['t'])]
    if len(rs) < 15:
        return False
    si = [bool(ENTRADA_DE_INDICE.search(r['t'])) for r in rs]
    largos = sorted(len(r['t']) for r in rs)
    if sum(si) < .62 * len(rs) or largos[len(largos) // 2] > 55 or sum(bool(re.search(r'\(?(?:1[89]|20)\d\d\)?[.,]?$', r['t'])) for r in rs) > .2 * len(rs):
        return False
    for b in bs:
        for k, r in enumerate(b):
            sigue = k > 0 and (re.match(r'^[\d\W]+$', r['t']) or re.search(r'[a-záéíóúñ]-$', b[k - 1]['t']) or not si_entrada(b[k - 1]['t']) and r['t'][:1].islower() and b[k - 1]['x0'] < r['x0'] and len(b[k - 1]['t']) > .75 * max(len(x['t']) for x in b))
            r['sigue' if sigue else 'abre'] = True
    return True


def si_entrada(t):
    return bool(ENTRADA_DE_INDICE.search(t))


def letras_de_nota(rs, al):
    """Las notas de un cuadro: «ᵃ Si es prospectivo.» / «ᵇ Si es de base poblacional.», leídas «a Si…» / «P Si…»."""
    OTRA = ['aª?23', 'bPp6h5»”', 'cCe€', 'dD4', 'eE', 'fF']
    def abajo(r):
        v = [q for q in rs if q is not r and abs(q['x0'] - r['x0']) < .8 * al and .5 * al < _medio(q) - _medio(r) < 2.6 * al and len(q['l']) > 1]
        return min(v, key=_medio, default=None)
    n = 0
    for r in rs:
        if len(r['l']) < 2 or r['l'][0][2] not in OTRA[0] or not re.match(r'^[A-ZÁÉÍÓÚÑ]', r['l'][1][2]) or r.get('abre'):
            continue
        v, q = [r], abajo(r)
        while q and len(v) < 6 and len(q['l'][0][2]) == 1 and q['l'][0][2] in OTRA[len(v)] and re.match(r'^[A-ZÁÉÍÓÚÑ]', q['l'][1][2]):
            v.append(q)
            q = abajo(q)
        if len(v) < 2:
            continue
        for k, q in enumerate(v):
            w = q['l'][0]
            q['l'] = [tuple(w[:2]) + ('ᵃᵇᶜᵈᵉᶠ'[k], False) + tuple(w[4:])] + list(q['l'][1:])
            q.update(t=' '.join(z[2] for z in q['l']), abre=True)
            n += 1
        antes = [q for q in rs if .5 * al < _medio(r) - _medio(q) < 2.6 * al and q['t'].endswith(',')]
        for q in antes:                                          # «no es adecuado para ese propósito,»: era un punto
            w = q['l'][-1]
            q['l'] = list(q['l'][:-1]) + [tuple(w[:2]) + (w[2][:-1] + '.',) + tuple(w[3:])]
            q['t'] = ' '.join(z[2] for z in q['l'])
    return n


def numeros_de_nota(bs, al):
    """Las notas del final con su número en una columna aparte, a la izquierda: «23» / «Hollingshead, A. y Redlich, F. C.: …». Cada número vuelve al
    comienzo de su nota. Solo si van seguidos y lo de al lado es un renglón de texto (la primera columna de un cuadro no)."""
    rs = [r for b in bs for r in b if r.get('l')]
    ancho = max((r['x1'] - r['x0'] for r in rs), default=0)
    V, ya = [], []
    for r in rs:
        t = notas.numero(r['t']) if re.fullmatch(f'[{notas.CIFRA}]{{1,3}}', r['t']) else r['t'] if re.fullmatch(r'\d{1,3}', r['t']) else ''
        if len(r['l']) == 1 and t and t != '*':
            q = _al_lado(rs, r, al, True)
            if q and q['x0'] - r['x1'] < 2.2 * al and q['x1'] - q['x0'] > .4 * ancho and re.search(rf'[{LETRA}]{{2}}', q['t']):
                V.append((r, q, int(t)))
        else:
            m = re.match(f'^([{notas.CIFRA}]{{1,3}}|\\d{{1,3}}(?= \\D))', r['t'])
            if m and '*' not in notas.numero(m.group(1)):
                ya.append((r, None, int(notas.numero(m.group(1)) or m.group(1))))
    if not V:
        return 0
    x = np.median([r['x0'] for r, _, _ in V])
    V = [v for v in V if abs(v[0]['x0'] - x) < 1.2 * al]
    serie = sorted(V + [v for v in ya if abs(v[0]['x0'] - x) < 3 * al], key=lambda v: v[0]['y0'])
    pasos = [b[2] - a[2] for a, b in zip(serie, serie[1:])]
    if len(V) < 2 or len(serie) < 3 or sum(p in (1, 2) for p in pasos) < .7 * len(pasos):
        return 0
    alzada = any(v[0]['t'][0] >= chr(notas.CERO) and v[0]['t'][0] <= chr(notas.CERO + 10) for v in serie) or np.median([r['y1'] - r['y0'] for r, _, _ in V]) < .85 * np.median([q['y1'] - q['y0'] for _, q, _ in V])
    sacar = set()
    for r, q, n in V:
        w = r['l'][0]
        q['l'] = [(w[0], w[1], notas.propio(str(n)) if alzada else str(n)) + tuple(w[3:])] + list(q['l'])
        q.pop('mg', None)
        q.update(t=' '.join(z[2] for z in q['l']), x0=r['x0'], abre=True)
        sacar.add(id(r))
    _sin(bs, sacar)
    return len(sacar)


def items(bs, al):
    """El número de un ítem que quedó lejos de su texto: «3+)     Me gustaría ser álamo». Cambia los bloques."""
    rs = [r for b in bs for r in b]
    sacar = set()
    marcas = [r for r in rs if r['l'] and MARCA.match(r['l'][0][2])]
    def lista(r, q):                                             # hay otra marca debajo, o el renglón que sigue empieza donde el texto del ítem
        if r['t'] in '•—–' or any(k is not r and abs(k['x0'] - r['x0']) < .7 * al and k['l'][0][2][-1] == r['t'][-1] for k in marcas):
            return True
        v = [k for k in rs if .7 * al < _medio(k) - _medio(q) < 2.6 * al and min(k['x1'], q['x1']) > max(k['x0'], q['x0'])]
        return bool(v) and abs(min(v, key=_medio)['x0'] - q['x0']) < .6 * al
    for r in rs:
        if len(r['l']) == 1 and MARCA.match(r['t']):
            q = _al_lado(rs, r, al, True, sacar)
            if q and q['x0'] - r['x1'] < 7 * al and not MARCA.match(q['t']) and re.search(rf'[{LETRA}]{{2}}', q['t']):
                resto, es = dict(r), lista(r, q)
                _junta(resto, q)
                q.update(l=resto['l'], t=resto['t'], x0=resto['x0'], y0=resto['y0'], y1=resto['y1'], mg=resto.get('mg'), abre=es)
                sacar.add(id(r))
    if sacar:
        _sin(bs, sacar)
    return len(sacar)


TIRA_FINAL = re.compile(r'(?:[.…·_]{3,}|…|(?:[.·_]\s?){3,}|[.o·]{4,})$')


def indice(bs, al):
    """El número de página de un índice, al final de su renglón: «Introducción … 13»."""
    rs = [r for b in bs for r in b if r.get('l')]
    for r in rs:                                                 # los puntos que llevan al número, leídos como letras: «nena. 19», «..96»
        m = re.fullmatch(r'(?:[a-zñé.·…]{1,6}[.·…]?\s)?[.·…]{0,4}(\d{1,3})', r['t']) if len(r['l']) < 3 and not r['t'].isdigit() else None
        if m and not (len(r['l']) == 2 and re.fullmatch(r'(?:p|pp|pág|págs|n|nº|cap|vol|art|de|en|a|y|o|al|del|la|el|los|las)\.?', r['l'][0][2])):
            q = _al_lado(rs, r, al, False)
            misma = sum(k is not r and k['t'].isdigit() and abs(k['x1'] - r['x1']) < 1.5 * al for k in rs)
            if q and (TIRA_FINAL.search(q['t']) and r['x0'] - q['x1'] < 6 * al or misma >= 3 and len(re.findall(rf'[{LETRA}]', q['t'])) >= 4):
                w = r['l'][-1]
                r['l'] = [(w[1] - min(w[1] - w[0], .62 * al * len(m.group(1))), w[1], m.group(1)) + tuple(w[3:])]
                r.update(t=m.group(1), x0=r['l'][0][0])
                r.pop('mg', None)
    num = [(r, _al_lado(rs, r, al, False)) for r in rs if len(r['l']) == 1 and re.fullmatch(r'\d{1,3}', r['t'])]
    if num:                                                      # dos páginas en una hoja: el número no es de un renglón de la otra
        a, z = min(r['x0'] for r in rs), max(r['x1'] for r in rs)
        m = (a + z) / 2
        if z - a > 60 * al and sum(r['x0'] < m - al and r['x1'] > m + al for r in rs) <= .05 * len(rs) and sum(r['x1'] < m + al for r in rs) >= 6 and sum(r['x0'] > m - al and len(r['t']) > 11 for r in rs) >= 4:
            num = [(r, q) for r, q in num if not q or (q['x0'] > m - al) == (r['x0'] > m - al)]
    num = [(r, q) for r, q in num if q and len(re.findall(rf'[{LETRA}]', q['t'])) >= 4 and not re.search(r'\d$', q['t'])]
    de = {id(r): k for k, b in enumerate(bs) for r in b}
    sueltos = [(r, int(r['l'][0][2])) for r in rs if re.fullmatch(r'\d{1,2}', r['l'][0][2])]
    for r, q in list(num):                                       # «1   Salgo algunos días»: el texto está pegado, a la derecha, en su mismo bloque; es un ítem, no la página de lo que hay en la otra columna
        d = _al_lado(rs, r, al, True)
        serie = any(k is not r and abs(n - int(r['t'])) == 1 and abs(k['x0'] - r['x0']) < 1.2 * al and abs(_medio(k) - _medio(r)) < 14 * al for k, n in sueltos)      # «0», «1», «2», «3»
        if serie and d and de[id(d)] == de[id(r)] != de[id(q)] and d['x0'] - r['x1'] < min(5 * al, .8 * (r['x0'] - q['x1'])) and len(re.findall(rf'[{LETRA}]', d['t'])) >= 4:
            num.remove((r, q))
    sacar = set()
    for r, q in num:                                             # los números terminan todos en el mismo lugar, y van creciendo
        col = [(a, b) for a, b in num if abs(a['x1'] - r['x1']) < .9 * al]
        v = [int(a['t']) for a, _ in sorted(col, key=lambda x: x[0]['y0'])]
        ini = sorted(b['x0'] for _, b in col)[len(col) // 2] if col else 0
        if q['x0'] < ini - .35 * (r['x1'] - ini):                # dos páginas en una hoja: ese renglón es de la otra
            continue
        if len(col) >= 3 and sum(a <= b for a, b in zip(v, v[1:])) >= .8 * (len(v) - 1) and v[-1] > v[0]:
            w = q['l'][-1]
            t = re.sub(r'(?<=\w)[)»”"]?[.…·_ ]{2,}$|^[.…·_ ]+$', lambda m: m.group()[:1] if m.group()[:1] in ')»”"' else '', w[2])
            q['l'] = list(q['l'][:-1]) + ([tuple(w[:2]) + (t,) + tuple(w[3:])] if t else [])
            if not t and q.get('mg'):
                q['mg'] = [x[:-1] for x in q['mg']]
            _junta(q, r, [(q['l'][-1][1] if q['l'] else q['x1'], r['x0'], '…') + tuple(r['l'][0][3:])])
            q['cierra'] = True
            sacar.add(id(r))
    if len(sacar) >= 4:                                          # una hoja de índice: un renglón corto que no lleva número también termina ahí
        tope = min(r['x0'] for r in rs if id(r) in sacar) - 4 * al
        for b in bs:
            for a, k in zip(b, b[1:]):
                if not a.get('cierra') and id(k) not in sacar and a['x1'] < tope and not NO_TERMINA.search(a['t']) and re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ\d]', k['t']):
                    a['cierra'] = True
    if sacar:
        _sin(bs, sacar)
    return len(sacar)


TIRA = re.compile(r'[.…·_]{5,}$')
NO_TERMINA = re.compile(r'(?:^|\s)(?:de|del|la|el|los|las|lo|y|e|o|u|en|al|a|por|con|para|que|se|un|una|su|sus|como|sin|no|es|the|of|and|to|in|for|with|or)$|[,-]$', re.I)


def puntos_leidos(bs, al):
    """Los puntos que llevan al número de la página, en un índice, leídos como palabras: «las urgencias … ee arce tiene 109»."""
    rs = [r for b in bs for r in b]
    sacar = set()
    for r in rs:
        letras = [w for w in r['l'] if re.search(f'[{LETRA}]', w[2])]
        if not letras or len(letras) > 8 or sum(bool(w[3]) for w in letras if len(w) > 3) < .6 * len(letras):
            continue
        m = _medio(r)
        if any(q is not r and abs(_medio(q) - m) < .6 * al and any(w[0] - 2 <= r['x0'] and w[1] + 2 >= r['x1'] and w[1] - w[0] > 1.5 * (r['x1'] - r['x0']) for w in q['l']) for q in rs):
            sacar.add(id(r))                                     # está adentro de la caja de otra palabra: «urgencias............»
            continue
        a, b = _al_lado(rs, r, al, False, sacar), _al_lado(rs, r, al, True, sacar)
        if a and b and TIRA_FINAL.search(a['t']) and re.search(r'(?:^|\s)[.·…]{0,4}\d{1,3}$', b['t']) and len(b['l']) <= 2:
            sacar.add(id(r))
    if sacar:
        _sin(bs, sacar)
    return len(sacar)


def vinetas_por_lugar(rs, al):
    """«• Un primer aspecto…» y, más abajo, «Lo Feigley (1984) estableció…»: en el lugar del punto de la lista y del mismo ancho, es otro punto."""
    marcas = [r for r in rs if len(r['l']) > 2 and r['l'][0][2] in simbolos.VINETA and len(r['l'][0][2]) == 1]
    if sum(r['l'][0][2] == '*' for r in marcas) < 2:             # un solo «*» es la llamada de una nota, no el punto de una lista
        marcas = [r for r in marcas if r['l'][0][2] != '*']
    n = 0
    for r in rs:
        l = r['l']
        if len(l) < 3 or r in marcas or len(l[0][2]) > 3 or re.fullmatch(r'\(?\w{1,3}[.)]|\?|\d+', l[0][2]) or not re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ0-9]', l[1][2]):
            continue
        for m in marcas:
            a, b = m['l'][0], m['l'][1]
            if abs((a[0] + a[1]) / 2 - (l[0][0] + l[0][1]) / 2) < .35 * al and abs(b[0] - l[1][0]) < .4 * al and l[0][1] - l[0][0] < a[1] - a[0] + .25 * al and (len(l[0]) > 3 and l[0][3] or not re.search(f'[{LETRA}]', l[0][2])):
                _poner(r, 0, a[2])
                r['abre'] = True
                n += 1
                break
    return n


MARCA_SUELTA = ('•', '*', '·', '-', '–')


def vinetas_en_medio(rs, al):
    """Un punto al principio de un renglón, en mitad de una frase («situaciones que obligan» / «• representar nuestro papel»): si está en el margen, es una «a»;
    si está afuera y el texto empieza en el margen, es un agujero o una mancha de la hoja. En una lista de verdad hay otros puntos al lado que no cortan una frase."""
    def arriba(r):
        v = [s for s in rs if s is not r and 0 < _medio(r) - _medio(s) < 2.2 * al and min(s['x1'], r['x1']) - max(s['x0'], r['x0']) > .4 * min(r['x1'] - r['x0'], s['x1'] - s['x0'])]
        return max(v, key=_medio) if v else None
    con = [r for r in rs if len(r['l']) > 2 and r['l'][0][2] in MARCA_SUELTA]
    if not con:
        return 0
    def columna(r):
        x = r['l'][1][0]
        v = [s for s in rs if s not in con and s['x1'] - s['x0'] > 12 * al and abs(s['x0'] - x) < 2.4 * al]
        if len(v) < 4:
            return None
        m = sorted(s['x0'] for s in v)[len(v) // 2]
        v = [s for s in v if abs(s['x0'] - m) < .6 * al]
        return (m, sorted(s['x1'] for s in v)[int(.6 * len(v))]) if len(v) >= 3 else None
    def medio(r):                                                # ¿corta una frase?
        a, c = arriba(r), columna(r)
        return bool(a and c and re.match(r'^[a-záéíóúüñ]', r['l'][1][2]) and re.search(r'[a-záéíóúüñ,-]$', a['t']) and a['x1'] > c[1] - 1.8 * al and (a['l'][0][2] not in MARCA_SUELTA or a['t'][-1] == '-' or len(a['l']) > 5 and a['x1'] - a['x0'] > 25 * al))
    n, cambia = 0, []
    for r in con:
        c, w = columna(r), r['l'][0]
        if not c or not re.match(r'^[a-záéíóúüñ]', r['l'][1][2]):
            continue
        if not medio(r):
            bajo = [s for s in rs if 0 < _medio(s) - _medio(r) < 2.2 * al and abs(s['x0'] - w[0]) < .4 * al]      # el primer renglón de la otra columna
            if arriba(r) or not bajo or w[2] not in '•*' or abs(w[0] - c[0]) > .5 * al or any(s is not r and abs(s['l'][0][0] - w[0]) < .5 * al for s in con):
                continue
        if any(s is not r and abs(s['l'][0][0] - w[0]) < .6 * al and abs(_medio(s) - _medio(r)) < 12 * al and not medio(s) for s in con):
            continue                                             # una lista
        lejos = r['l'][1][0] - c[0]
        if w[2] in '•*·' and abs(w[0] - c[0]) < .5 * al and .45 * al < lejos < 1.7 * al:
            a, b = arriba(r), r['l'][1][2]
            a = re.sub(r'\W+$', '', a['l'][-1][2]) if a else ''
            cambia.append((r, 'o' if b in ('el', 'del', 'al') else 'e' if re.match(r'h?i[^aeou]', b) and len(a) > 4 and a[-3:] == re.sub(r'\W+$', '', b)[-3:] else 'a'))      # «superiores e inferiores»
        elif w[0] < c[0] - .45 * al and abs(lejos) < .4 * al and medio(r):
            cambia.append((r, None))
    for r, x in cambia:
        if x:
            _poner(r, 0, x)
        else:
            r['l'] = list(r['l'][1:])
            if r.get('mg'):
                r['mg'] = [y[1:] for y in r['mg']]
            r.update(t=' '.join(y[2] for y in r['l']), x0=r['l'][0][0])
        r.pop('abre', None)
        n += 1
    return n


CREDITOS = re.compile(r'ISBN|[Dd]erechos|©|[Cc]opyright|[Dd]ep[óo]sito que|[Pp]rohibida|[Ii]mpreso en|[Ee]ditorial|EDITORIAL|S\.\s?A\.|S\.\s?R\.\s?L')


def creditos(rs):
    """La página de créditos: «O 2014 UNSAM EDITA»: «© 2014»."""
    v = [r for r in rs if len(r['l']) > 2 and re.fullmatch(r'[O0oóÓeE€@QGC6]|\([cCeoO]\)|[OQ0]\)?|©', r['l'][0][2]) and re.fullmatch(r'(?:1[89]|20)\d\d[,.;]?', r['l'][1][2])]
    if not v or not CREDITOS.search(' '.join(r['t'] for r in rs)):
        return 0
    for r in v:
        _poner(r, 0, '©')
        r['abre'] = True
    return len(v)


def basura(bs, X):
    """El borde de la fotocopia leído como letras, arriba de todo o abajo de todo: «PAN ED As ANAL DIA EE a DIA a E NEIRA». La red no midió ninguna letra ahí."""
    rs = [r for b in bs for r in b]
    buenos = [r for r in rs if r.get('tam')]
    if len(buenos) < 8 or len(buenos) < .6 * len(rs):
        return 0
    arriba, abajo = min(r['y0'] for r in buenos), max(r['y1'] for r in buenos)
    sacar = set()
    for r in rs:
        if r.get('tam') or not (r['y1'] < arriba + 3 or r['y0'] > abajo - 3) or len(r['l']) < 3:
            continue
        ws = re.findall(f'[{LETRA}]+', r['t'])
        todas = sum(map(len, ws))
        if sum(len(w) for w in ws if len(w) > 3 and X is not None and X.es(w.lower())) < .4 * max(1, todas) and todas / max(1, len(ws)) < 4.2:
            sacar.add(id(r))
    if sacar:
        _sin(bs, sacar)
    return len(sacar)


def _de_numeros(ws):
    """¿Una fila de un cuadro de números («90 9 10 12 13 20 21 24»)? Los de un índice («12, 45, 67-69,») van con coma y no cuentan."""
    num = rf'[\d{notas.CIFRA}.,%<>±+=()*–—-]*[\d{notas.CIFRA}][\d{notas.CIFRA}.,%<>±+=()*–—-]*'
    return len(ws) >= 5 and sum(bool(re.fullmatch(num, w)) for w in ws) >= .75 * len(ws) and sum(w[-1] in ',;' for w in ws) <= .2 * len(ws)


def filas_de_numeros(bs, al):
    """Un cuadro de números sin rayas que nadie reconoció: por lo menos, cada fila en su renglón."""
    n = 0
    for b in bs:
        filas = []
        for r in b:                                              # cada número puede ser un pedazo aparte
            if filas and r.get('l') and abs(_medio(r) - _medio(filas[-1][-1])) < .45 * al and r['x0'] > filas[-1][-1]['x1'] - 1:
                filas[-1].append(r)
            elif r.get('l'):
                filas.append([r])
        es = [_de_numeros([w[2].strip() for r in f for w in r['l'] if w[2].strip()]) for f in filas]
        for k, f in enumerate(filas):
            if es[k] and (k and es[k - 1] or k + 1 < len(filas) and es[k + 1]):
                f[0]['abre'] = f[-1]['cierra'] = True
                n += 1
                for r in f:
                    r['de_fila'] = n
    return n


def unir_filas(bs):
    """Las filas de números que no terminaron en un cuadro: cada una, un solo renglón."""
    for b in bs:
        k = 1
        while k < len(b):
            a, r = b[k - 1], b[k]
            if r.get('de_fila') and a.get('de_fila') == r['de_fila'] and r.get('l') and a.get('l'):
                _junta(a, r)
                a['cierra'] = r.get('cierra')
                del b[k]
            else:
                k += 1


def cortos(bs, al):
    """Cada renglón por su lado: los que terminan en una tira de puntos para completar («Anemia ............»), y las listas sin viñeta, de tres
    renglones cortos o más, donde la primera palabra de uno entraba de sobra en el de arriba."""
    n = 0
    todos = [r for b in bs for r in b]
    for r in todos:
        w = r['l'][-1]
        if TIRA.search(w[2]) or len(r['l']) > 3 and all(re.fullmatch(r'[.…·]+', x[2]) for x in r['l'][-3:]) or re.fullmatch(r'[.…·_]+', w[2]) and w[1] - w[0] > 4 * al:
            r['cierra'] = True
            n += 1
    for b in bs:
        i = 0
        while i < len(b):
            j = i + 1
            while j < len(b) and abs(b[j]['x0'] - b[i]['x0']) < .8 * al and .7 * al < _medio(b[j]) - _medio(b[j - 1]) < 2.8 * al and not b[j].get('celda'):
                j += 1
            v = b[i:j]
            i = j
            if len(v) < 3 or any(not r.get('l') or r['l'] and r['l'][0][2] in tuple(simbolos.VINETA) for r in v):
                continue
            x0, der = v[0]['x0'], max(r['x1'] for r in v)
            ancho = max((r['x1'] - x0 for r in todos if r['x0'] < x0 + 2 * al and r['x1'] > x0), default=0)
            if der - x0 > .6 * ancho or sum(len(r['l']) for r in v) > 6 * len(v) or sum((r.get('tam') or al) > 1.18 * al for r in v) > .5 * len(v):
                continue
            entra = [a['x1'] + .3 * al + (k['l'][0][1] - k['l'][0][0]) < der - .3 * al for a, k in zip(v, v[1:])]
            if sum(entra) >= max(1, .3 * (len(v) - 1)) and sum(bool(NO_TERMINA.search(r['t'])) for r in v) <= .1 * len(v):
                minus = [bool(re.match(r'(?!www|http)[a-záéíóúüñ]', r['t'])) for r in v]
                for a, e, m in zip(v, entra, minus[1:]):
                    if e or not m or all(minus[1:]):             # «Capacidad de responder / con un símbolo.» es una sola cosa
                        a['cierra'] = True
                        n += 1
                v[-1]['cierra'] = True
    return n


def opciones(q, al):
    """Las respuestas de un cuestionario, numeradas sin punto: «0 No salgo nunca» / «1 Salgo a veces» / «2 Salgo todos los días». Cada una
    en su renglón, con su número aunque se haya leído aparte. Cambia los bloques. Devuelve cuántas series hay."""
    rs = [r for b in q['bs'] for r in b if r.get('l')]
    v = []
    for r in rs:
        if not re.fullmatch(r'\d{1,2}', r['l'][0][2]):
            continue
        if len(r['l']) == 1:
            d = _al_lado(rs, r, al, True)
            if d and d['x0'] - r['x1'] < 5 * al and len(re.findall(rf'[{LETRA}]', d['t'])) >= 4 and not d['l'][0][2].isdigit():
                v.append((r, int(r['t']), d['x0'], d))
        elif re.search(rf'[{LETRA}]{{2}}', r['t']) and r['l'][1][0] - r['l'][0][1] > .45 * al:
            v.append((r, int(r['l'][0][2]), r['l'][1][0], None))
    v.sort(key=lambda x: x[0]['y0'])
    usados, series = set(), []
    for i in range(len(v)):
        if i in usados:
            continue
        s = [i]
        for j in range(i + 1, len(v)):
            a, u = v[j], v[s[-1]]
            if j not in usados and a[1] == u[1] + 1 and abs(a[0]['x0'] - u[0]['x0']) < 1.2 * al and abs(a[2] - u[2]) < 1.5 * al and .5 * al < a[0]['y0'] - u[0]['y0'] < 14 * al:
                s.append(j)
        if len(s) >= 3:
            usados.update(s)
            series.append([v[j] for j in s])
    if not series:
        return 0
    ver = (q.get('rayas') or {}).get('v') or ()
    sacar = set()
    for s in series:
        for r, n, x, d in s:
            if d is None:
                r['abre'] = True
            elif id(d) not in sacar and not any(r['x1'] - 1 < k[0] < d['x0'] + 1 and k[1] < _medio(r) < k[3] for k in ver):
                resto = dict(r)
                _junta(resto, d)
                d.update(l=resto['l'], t=resto['t'], x0=resto['x0'], y0=resto['y0'], y1=resto['y1'], mg=resto.get('mg'), abre=True)
                sacar.add(id(r))
    if sacar:
        _sin(q['bs'], sacar)
    # un cuestionario: la mitad de los números no se leyeron, pero las respuestas están, una debajo de otra, donde empieza el texto de la primera
    primeros = collections.Counter(s[0][1] for s in series if s[0][1] < 2)
    if sum(primeros.values()) >= 2:
        cero = primeros.most_common(1)[0][0]
        todas = [s[0][2] for s in series] + [r['l'][1][0] for b in q['bs'] for r in b if len(r.get('l') or ()) > 2 and r['l'][0][2] == str(cero) and r['l'][1][0] - r['l'][0][1] > .45 * al]
        for b in q['bs']:
            x = None
            for a, r in zip([None] + b[:-1], b):
                if not r.get('l'):
                    continue
                if x is None and a and a.get('l') and r['x0'] - a['x0'] > 1.5 * al and re.match(r'^[A-ZÁÉÍÓÚÑ¿¡]', r['t']) and any(abs(r['x0'] - k) < 1.2 * al for k in todas) and re.match(r'^\d{1,2}[.)]', a['t']):
                    x = r['x0']                                  # «2. Paseos» y abajo, corrida, la primera respuesta, sin su número
                    r['abre'] = True
                    continue
                if r['l'][0][2] == str(cero) and len(r['l']) > 2 and r['l'][1][0] - r['l'][0][1] > .45 * al:
                    x = r['l'][1][0]
                    r['abre'] = True
                elif x is not None and re.fullmatch(r'\d', r['l'][0][2]) and len(r['l']) > 2 and abs(r['l'][1][0] - x) < 1.5 * al:
                    r['abre'] = True
                elif x is not None and abs(r['x0'] - x) < 1.2 * al:
                    if re.search(r'[.?!]$', a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ¿¡]', r['t']):
                        r['abre'] = True
                else:
                    x = None
    return len(series)


# ---------------------------------------------------------------- notas al pie
CIFRAS = re.compile(f'[{notas.CIFRA}]{{1,3}}')


def al_pie(rs, al):
    """«16 [El libro de Maxwell»: el número que abre una nota, leído como uno común. Es de una nota si en la hoja hay una llamada con ese número,
    o si sigue la serie de otra que sí se vio levantada; y si de ahí para abajo la letra no vuelve a ser más grande."""
    llam, abre = {}, {}
    for r in rs:
        for j, w in enumerate(r['l']):
            for m in CIFRAS.finditer(w[2]):
                n = notas.numero(m.group())
                if n.isdigit():
                    (abre if not j and not m.start() else llam).setdefault(int(n), r)
    if not llam and not abre:
        return 0
    can = {}
    for r in rs:
        l = r['l']
        if len(l) > 2 and re.fullmatch(r'[1-9]\d{0,2}', l[0][2]) and re.match(r'^[«"“‘\'¿¡(\[{*]*[A-ZÁÉÍÓÚÑÜ]|^[\[{(«"“]', l[1][2]) and .1 * al < l[1][0] - l[0][1] < 2.5 * al:
            can.setdefault(int(l[0][2]), r)
    z = lambda r: r.get('tam') or r['y1'] - r['y0']
    def abajo(r):                                                # ¿de ahí para abajo está todo en letra de nota?
        v = [q for q in rs if _medio(q) > _medio(r) + .5 * al and min(q['x1'], r['x1']) > max(q['x0'], r['x0']) and len(q['l']) > 3]
        return sum(z(q) > 1.09 * z(r) for q in v) <= max(1, .1 * len(v))
    n, cambio = 0, True
    while cambio:
        cambio = False
        for k, r in sorted(can.items()):
            if k in abre:
                continue
            d = llam.get(k)
            serie = [abre[x] for x in (k - 1, k + 1) if x in abre]
            if not (d and _medio(d) < _medio(r) - .5 * al or any(abs(z(q) - z(r)) < .12 * z(r) and min(q['x1'], r['x1']) > max(q['x0'], r['x0']) for q in serie)) or not abajo(r):
                continue
            a, b = r['l'][:2]
            r['l'][:2] = [(a[0], b[1], notas.propio(str(k)) + ' ' + b[2]) + tuple(b[3:])]
            if r.get('mg'):
                r['mg'] = [x[1:] for x in r['mg']]
            r['t'] = ' '.join(w[2] for w in r['l'])
            abre[k], cambio = r, True
            n += 1
    return n


# ---------------------------------------------------------------- lo que va en el margen
def _recta(v, w):
    """Por dónde pasa el borde del texto, que puede estar torcido: (pendiente, lugar), sin los que se salen."""
    y, x = np.array(v, float), np.array(w, float)
    a, b = 0.0, float(np.median(x))
    if len(v) >= 8 and np.ptp(y) > 1:
        for _ in range(3):
            d = np.abs(x - (a * y + b))
            ok = d <= max(1.0, 2 * np.median(d))
            if ok.sum() < 6:
                break
            a, b = (float(q) for q in np.polyfit(y[ok], x[ok], 1))
    return a, b


def _calle(b, al):
    """Dos columnas angostas que quedaron en un mismo bloque, renglón de una y renglón de la otra («A pesar de la» | «Se rompe la ho-»): ([izquierda],
    [derecha]) o None. En las dos tiene que haber una oración que baja de renglón en renglón."""
    v = [r for r in b if r.get('l')]
    if len(v) < 8 or len(v) < len(b):
        return None

    def corre(s):
        s = sorted(s, key=_medio)
        m = sorted(r['x0'] for r in s)[len(s) // 2]
        if sum(abs(r['x0'] - m) < 1.3 * al for r in s) < .6 * len(s) or sum(len(re.findall(rf'[{LETRA}]', r['t'])) for r in s) < 7 * len(s):
            return 0
        return sum(bool(re.match(r'^[a-záéíóúñ(]', k['t'])) and not re.search(r'[.:;]$', a['t']) for a, k in zip(s, s[1:])) / (len(s) - 1)
    mejor = None
    for x in sorted({r['x0'] for r in v})[1:]:
        izq, der = [r for r in v if r['x1'] < x - .15 * al], [r for r in v if r['x0'] >= x]
        if len(izq) + len(der) < len(v) or min(len(izq), len(der)) < 4:
            continue
        g = min(r['x0'] for r in der) - max(r['x1'] for r in izq)
        if g < .3 * al or mejor and g <= mejor[0]:
            continue
        k1, k2 = (sum(any(abs(_medio(a) - _medio(c)) < .8 * al for c in o) for a in u) for u, o in ((izq, der), (der, izq)))
        if min(k1, k2) >= 4 and (k1 >= .5 * len(izq) or k2 >= .5 * len(der)) and corre(izq) >= .4 and corre(der) >= .4:
            mejor = (g, izq, der)
    return mejor and (sorted(mejor[1], key=_medio), sorted(mejor[2], key=_medio))


def calles(bs, al):
    n = 0
    for k in range(len(bs) - 1, -1, -1):
        p = _calle(bs[k], al)
        if p:
            bs[k:k + 1] = list(p)
            n += 1
    return n


def al_margen(bs, al):
    """Separa del texto las palabras que están afuera de la columna: (bloques, [renglones de afuera]). Solo en hojas de una columna."""
    rs = [r for b in bs for r in b if r.get('l')]
    if len(rs) < 10:
        return bs, []
    # el ancho de la columna: el del pedazo largo de cada renglón (sin lo que quedó después de un blanco grande)
    def cuerpo(r):
        p, act = [], [r['l'][0]]
        for w in r['l'][1:]:
            if w[0] - act[-1][1] > 1.1 * al:
                p.append(act)
                act = []
            act.append(w)
        p.append(act)
        m = max(p, key=lambda v: v[-1][1] - v[0][0])
        return m[0][0], m[-1][1]
    c = [cuerpo(r) for r in rs]
    an = np.array([b - a for a, b in c])
    W = float(np.percentile(an, 75))
    lar = [i for i in range(len(rs)) if an[i] > .88 * W]
    if len(lar) < max(8, .45 * len(rs)) or W < 14 * al:
        return bs, []
    xi, xd = np.array([c[i][0] for i in lar]), np.array([c[i][1] for i in lar])
    if np.percentile(xi, 85) - np.percentile(xi, 15) > 3 * al or np.percentile(xd, 85) - np.percentile(xd, 15) > 3 * al:
        return bs, []                                            # dos columnas, o la hoja muy torcida
    y = [_medio(rs[i]) for i in lar]
    (a0, b0), (a1, b1) = _recta(y, xi), _recta(y, xd)
    ys = np.array(y)
    quedan, sale = {}, {}                                        # de cada renglón, las partes que quedan y las que salen
    for r in rs:
        m = _medio(r)
        L, R = a0 * m + b0, a1 * m + b1
        lado = [1 if w[0] > R + .45 * al else -1 if w[1] < L - .45 * al else 0 for w in r['l']]
        if not any(lado) or ys.min() - 4 * al > m or ys.max() + 4 * al < m:
            continue
        partes = []
        for w, s in zip(r['l'], lado):
            if partes and partes[-1][0] == s:
                partes[-1][1].append(w)
            else:
                partes.append((s, [w]))
        z = r.get('tam') or al
        junto = any(b[0][0] - a[-1][1] < 1.1 * max(al, z) for (_, a), (_, b) in zip(partes, partes[1:]))      # sigue en el renglón, sin un blanco: la columna está mal medida
        marca = any(s < 0 and re.fullmatch(r'\(?\w{1,4}[.):\]°º–—-]+|[^\w\s]+', ' '.join(w[2] for w in ws)) for s, ws in partes)      # «a.», «M.» (quién habla): son del renglón
        if sum(1 for s, _ in partes if not s) > 1 or junto or marca or z > 1.25 * al:
            continue
        solo = len(partes) == 1 and not any(abs(_medio(q) - m) < .6 * al and q is not r and min(q['x1'], R) - max(q['x0'], L) > .3 * (R - L) for q in rs)      # no tiene texto al lado
        v = []
        for s, ws in partes:
            q = dict(r, l=ws, t=' '.join(w[2] for w in ws), x0=ws[0][0], x1=ws[-1][1]) if len(partes) > 1 else r
            if len(partes) > 1 and r.get('mg') and len(r['mg'][0]) == len(r['l']):
                k = r['l'].index(ws[0])
                q['mg'] = [x[k:k + len(ws)] for x in r['mg']]
            if not s:
                quedan[id(r)] = q
            elif re.search(r'\w', q['t']) and q['x1'] - q['x0'] >= .6 * W:
                return bs, []                                    # tan largo no es un rótulo: es el texto de al lado, o el pie de una figura
            elif re.search(r'\w', q['t']):
                v.append(dict(q, lado=s, solo=solo, b=(r['b'][0] if isinstance(r.get('b'), tuple) else 0, red.MARGEN), tx=None))
        sale[id(r)] = v
    todos = [q for v in sale.values() for q in v]
    firmes = [q for q in todos if not q['solo']]
    for q in todos:                                              # el segundo renglón de un rótulo puede no tener texto al lado
        q['solo'] = q['solo'] and not any(f['lado'] == q['lado'] and abs(_medio(f) - _medio(q)) < 2.3 * al and min(f['x1'], q['x1']) > max(f['x0'], q['x0']) - 2 * al for f in firmes)
    fuera = [q for q in todos if not q['solo']]
    letras = lambda v: sum(len(q['t']) for q in v)
    if not fuera or letras(fuera) > .1 * letras(rs):             # tanto no es un rótulo: es otra columna
        return bs, []
    sal = []
    for b in bs:
        nb = []
        for r in b:
            v = sale.get(id(r))
            if v is None or any(q['solo'] for q in v):
                nb.append(r)
            elif id(r) in quedan:
                nb.append(quedan[id(r)])
        if nb:
            sal.append(nb)
    grupos = []                                                  # un rótulo de varios renglones es uno solo
    for r in sorted(fuera, key=lambda r: (r['lado'], _medio(r))):
        if grupos and grupos[-1][-1]['lado'] == r['lado'] and _medio(r) - _medio(grupos[-1][-1]) < 1.9 * al and not re.fullmatch(r'\W*\w{1,4}\W*', r['t']):
            grupos[-1].append(r)
        else:
            grupos.append([r])
    return sal, grupos


def ubicar(ps, rotulos):
    """Cada rótulo del margen, antes del párrafo que tiene al lado; si está más abajo del comienzo, después."""
    for q in rotulos:
        m = (q['y0'] + q['y1']) / 2
        k = next((i for i, p in enumerate(ps) if not p.get('mar') and p['y0'] - 2 <= m <= p['y1'] + 2), None)
        if k is None:
            k = sum(1 for p in ps if p['y0'] < m)
        else:
            p = ps[k]
            k += m > p['y0'] + 1.6 * (p['y1'] - p['y0']) / max(1, p.get('ren') or 1)
        ps.insert(k, q)
    return ps


# ---------------------------------------------------------------- la negrita que es fotocopia oscura
PRUEBA = None                                                    # para mirar qué tramos se sacan


FICHA = re.compile(r"^(?:\W{0,2}\d{1,3}[.)\]-]*\s+)?(?:(?:de|del|de la|von|van|di|da) )?[A-ZÁÉÍÓÚÑ][\w'’-]{2,}[,.;:]?\s.{0,110}?\(?(?:1[89]|20)\d\d[a-z]?\b")


def media_hoja_oscura(rs, al):
    """La foto de una hoja de dos columnas, con un lado en sombra: casi toda la columna de la izquierda en negrita y la otra no. No hay negrita, salvo lo que es
    más grueso que el resto de su columna."""
    v = [r for r in rs if r.get('l')]
    if len(v) < 24:
        return 0
    a, d = min(r['x0'] for r in v), max(r['x1'] for r in v)
    mejor = min((sum(r['x0'] < x - .3 * al and r['x1'] > x + .3 * al for r in v), abs(x - (a + d) / 2), x) for x in np.arange(a + .3 * (d - a), a + .7 * (d - a), .5 * al))
    if mejor[0] > .08 * len(v):
        return 0
    lados = [[r for r in v if (r['x0'] + r['x1']) / 2 < mejor[2]], [r for r in v if (r['x0'] + r['x1']) / 2 >= mejor[2]]]
    negra = lambda w: len(w) > 4 and bool(int(w[4]) & 4)
    parte = []
    for g in lados:
        ws = [(len(cursiva.nuc(w[2])), negra(w)) for r in g if len(r['l']) >= 3 for w in r['l']]
        n = sum(x for x, _ in ws)
        parte.append((n, sum(x for x, b in ws if b) / max(1, n)))
    for k in (0, 1):
        (n, p), (m, q) = parte[k], parte[1 - k]
        if n < 250 or m < 250 or p < .8 or q > .35:
            continue
        g = lados[k]
        peso = lambda r, js: [r['mg'][0][j] for j in js if r.get('mg') and len(r['mg'][0]) == len(r['l']) and r['mg'][0][j]]
        todos = sorted(x for r in g for x in peso(r, range(len(r['l']))))
        medio = todos[len(todos) // 2] if todos else None
        cambio = 0
        for r in g:
            js = [j for j, w in enumerate(r['l']) if negra(w)]
            x = peso(r, js)
            if not js or medio is not None and x and sorted(x)[len(x) // 2] > medio + 15 and len(js) == len(r['l']):
                continue
            r['l'] = [tuple(w[:4]) + (int(w[4]) & ~4,) + tuple(w[5:]) if negra(w) else w for w in r['l']]
            if r.get('n'):
                r['n'] = False
            cambio += 1
        return cambio
    return 0


def negritas(rs, al):
    """Saca la negrita de los tramos que están más oscuros solo porque esa parte de la hoja lo está. Se ve comparando cada palabra con las que
    tiene arriba y abajo. Un tramo que empieza y termina como un título («Microsistema:») no se toca."""
    P = []
    for i, r in enumerate(rs):
        m = (r.get('mg') or [None])[0]
        if not r.get('l') or not m or len(m) != len(r['l']):
            continue
        y = _medio(r)
        for j, w in enumerate(r['l']):
            n = len(cursiva.nuc(w[2]))
            P.append((i, j, (w[0] + w[1]) / 2, y, (m[j] or 0) / 100, min(8, n) if m[j] else 0, bool(len(w) > 4 and int(w[4]) & 4)))
    if not any(p[6] for p in P) or len(P) < 20:
        return 0
    X, Y, S, N, B = (np.array([p[k] for p in P], float) for k in (2, 3, 4, 5, 6))
    B = B > 0
    ok = N > 0
    if (ok & ~B).sum() < 12:
        return 0

    def centro(m, q=.5):
        o = np.argsort(S[m])
        a = np.cumsum(N[m][o])
        return float(S[m][o][min(len(o) - 1, np.searchsorted(a, q * a[-1]))])
    base = centro(ok & ~B)
    tramos, k = [], 0
    while k < len(P):
        if not B[k]:
            k += 1
            continue
        e = k
        while e + 1 < len(P) and B[e + 1] and (P[e + 1][0] == P[e][0] or P[e + 1][0] == P[e][0] + 1 and P[e + 1][1] == 0):
            e += 1
        tramos.append((k, e))
        k = e + 1
    agregadas = {}
    for t_, (k, e) in enumerate(tramos):                         # «…(grupo de edad, 40 a 69 años), 1975»: lo que falta hasta el final del renglón, si es casi igual de grueso
        v = [x for x in range(k, e + 1) if ok[x]]
        if len(v) < 4:
            continue
        medio, f = float(np.average(S[v] - base, weights=N[v])), e
        while f + 1 < len(P) and P[f + 1][0] == P[e][0] and not B[f + 1] and f - e < 3 and medio > .12 and (S[f + 1] - base > .5 * medio if ok[f + 1] else not cursiva.nuc(rs[P[f + 1][0]]['l'][P[f + 1][1]][2])):
            f += 1
        if f > e and (f + 1 == len(P) or P[f + 1][0] != P[e][0]):
            agregadas[k] = (e, f)
            tramos[t_] = (k, f)
    datos, sacadas = [], 0
    ys = [_medio(r) for r in rs]
    dys = sorted(b - a for a, b in zip(ys, ys[1:]) if .7 * al < b - a < 4 * al)
    paso = dys[len(dys) // 2] if dys else 1.5 * al

    def corto(r):                                                # no llega al margen de la derecha
        v = [q['x1'] for q in rs if q['x0'] < r['x1'] and q['x1'] > r['x0'] and abs(q['x0'] - r['x0']) < 14 * al]
        return r['x1'] < sorted(v)[int(.9 * (len(v) - 1))] - 2.5 * al if len(v) > 3 else True
    for k, e in tramos:
        (i, j), (i2, j2) = P[k][:2], P[e][:2]
        l, l2 = rs[i]['l'], rs[i2]['l']
        antes = l[j - 1][2] if j else (rs[i - 1]['t'] if i and abs(_medio(rs[i]) - _medio(rs[i - 1])) < 2.2 * al else '')
        empieza = not antes or bool(FIN.search(antes)) or not re.search(r'\w{2}', antes) or j == 0 and rs[i]['x0'] > rs[i - 1]['x0'] + .8 * al
        sigue = l2[j2 + 1][2] if j2 + 1 < len(l2) else ''
        termina = bool(re.search(r'[.:;)»”…—–-]$', l2[j2][2])) and not re.search(rf'[{LETRA}]-$', l2[j2][2]) or bool(re.match(r'^[—–(-]', sigue)) or not sigue and j == 0 and (
            i2 + 1 >= len(rs) or not re.match(r'^[a-záéíóúüñ]', rs[i2 + 1]['t']))
        suelto = j == 0 and not sigue and i2 - i < 3             # un título por el lugar: renglones enteros, con aire arriba o abajo, que no llegan al margen
        if suelto and i and not empieza and re.match(r'^[^\w]*[A-ZÁÉÍÓÚÑ\d]', l[0][2]) and corto(rs[i - 1]):      # una lista de renglones cortos: cada uno es una cosa
            empieza = True
        suelto = suelto and corto(rs[i2]) and not re.search(r'[.,;-]$', l2[j2][2]) and bool(re.match(r'^[^\w]*[A-ZÁÉÍÓÚÑ\d]', l[0][2])) and (
            i == 0 or not 0 < ys[i] - ys[i - 1] < 1.4 * paso or i2 + 1 < len(rs) and not 0 < ys[i2 + 1] - ys[i2] < 1.4 * paso)
        v = np.arange(k, e + 1)
        v = v[ok[v]]
        if not len(v):
            continue
        medio = float(np.average(S[v] - base, weights=N[v]))
        ws = [rs[a]['l'][b][2] for a, b in (P[x][:2] for x in range(k, e + 1))]
        entero = j == 0 and not sigue                            # renglones enteros
        adentro = any(re.search(r'[.?!]$', a) and len(a) > 3 and re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ]', b) for a, b in zip(ws[1:-1], ws[2:]))      # pasa de una oración a otra
        # lo que tiene justo al lado, en el mismo renglón: en una negrita, la fuerza cae de golpe
        lado = [x for x in range(max(0, k - 3), k) if P[x][0] == i and ok[x]] + [x for x in range(e + 1, min(len(P), e + 4)) if P[x][0] == i2 and ok[x]]
        cae = (medio - float(np.average(S[lado] - base, weights=N[lado]))) / max(.05, medio) if len(lado) and N[lado].sum() >= 6 else None
        campo = []
        for a in v:                                              # lo que tiene arriba y abajo, en el mismo lugar del renglón
            c = ok & (np.abs(X - X[a]) < 4.5 * al) & (np.abs(Y - Y[a]) < 7.5 * al) & (np.abs(Y - Y[a]) > .6 * al)
            campo.append(centro(c, .45) - base if N[c].sum() > 14 else 0.0)
        limpio = float(np.average(S[v] - base - np.array(campo), weights=N[v]))
        datos.append(dict(k=k, e=e, empieza=empieza, termina=termina, medio=medio, entero=entero, adentro=adentro, cae=cae, limpio=limpio, n=len(ws), titulo=suelto, alta=bool(re.match(r'^[^\w]*[A-ZÁÉÍÓÚÑ\d]', ws[0]))))
    # una lista de bibliografía: los apellidos en versalitas son más gruesos. O van todos en negrita, o ninguno
    ent = [i for i, r in enumerate(rs) if FICHA.match(r['t'])]
    bib = set()
    if len(ent) >= 5:
        pri = [d for d in datos if P[d['k']][0] in ent and P[d['k']][1] <= 1]
        otros = [d for d in datos if ent[0] <= P[d['k']][0] <= ent[-1] + 2 and not d['entero'] and not (P[d['k']][0] in ent and P[d['k']][1] <= 1)]
        if len(pri) < .75 * len(ent):
            bib |= {id(d) for d in pri if not d['entero']}
        if len(otros) < .5 * len(ent):
            bib |= {id(d) for d in otros if d['n'] <= 6}
    sueltos_ = [d for d in datos if not (d['empieza'] and d['termina'])]
    ruido = len(sueltos_) >= 3 and len(sueltos_) >= .4 * len(datos)      # una hoja con pedacitos en negrita por todos lados: es la fotocopia
    dudosos = []
    for d in datos:
        bien = d['empieza'] and d['termina']
        if id(d) in bib:
            dudosos.append((d['k'], d['e']))
            continue
        if d['titulo'] and d['n'] <= 20 and max(d['medio'], d['limpio']) > -.03 and (not ruido or max(d['medio'], d['limpio']) >= .08):
            continue
        if ruido and not (bien and (d['medio'] >= .34 or d['entero'] and d['medio'] >= .2 and d['alta'] and (d['n'] <= 14 or d['n'] <= 45 and d['limpio'] >= .28))) or \
                not bien and (d['adentro'] or d['limpio'] < max(.1, .55 * d['medio']) or d['medio'] < (.3 if d['cae'] is None or d['cae'] < .75 else .17)) or \
                bien and (d['medio'] < .1 or d['adentro'] and d['medio'] < .25 and d['limpio'] < .15 or d['cae'] is not None and d['cae'] < .5 and d['medio'] < .3 or d['n'] > 60 and d['limpio'] < .1):
            dudosos.append((d['k'], d['e']))
    if PRUEBA is not None:
        PRUEBA.extend((rs, P, d, (d['k'], d['e']) in dudosos) for d in datos)
    sacan = {k for k, _ in dudosos}
    for k, (e, f) in agregadas.items():
        for a in range(e + 1, f + 1) if k not in sacan else ():
            i, j = P[a][:2]
            w = rs[i]['l'][j]
            rs[i]['l'][j] = tuple(w[:4]) + ((int(w[4]) if len(w) > 4 else 0) | 4,) + tuple(w[5:])
            con = [int(w[4]) for w in rs[i]['l'] if len(w) > 4 and cursiva.nuc(w[2])]
            rs[i]['n'] = bool(con) and all(c & 4 for c in con)
    for k, e in dudosos:
        for a in range(k, e + 1):
            i, j = P[a][:2]
            w = rs[i]['l'][j]
            rs[i]['l'][j] = tuple(w[:4]) + (int(w[4]) & ~4,) + tuple(w[5:])
            sacadas += 1
        for i in {P[a][0] for a in range(k, e + 1)}:
            con = [int(w[4]) for w in rs[i]['l'] if len(w) > 4 and cursiva.nuc(w[2])]
            rs[i]['n'] = bool(con) and all(c & 4 for c in con)
    return sacadas


def negrita_de_cuadro(rs, rayas):
    """Adentro de un cuadro dibujado, cada celda es cortita y la negrita se ve menos («SF», «VIV», «Total»). Si los trazos de la hoja forman dos montones bien
    separados, el fino y el grueso, cada celda va con el suyo."""
    if not rayas or len(rayas.get('h') or ()) < 3 or len(rayas.get('v') or ()) < 2:
        return 0
    x0, x1 = min(min(v[0], v[1]) for v in rayas['v']), max(max(v[0], v[1]) for v in rayas['v'])
    y0, y1 = min(v[2] for v in rayas['v']), max(v[3] for v in rayas['v'])
    con = [r for r in rs if r.get('l') and (r.get('mg') or [None])[0] and len(r['mg'][0]) == len(r['l'])]
    val = [(m, min(8, len(re.sub(r'\W', '', w[2])))) for r in con for m, w in zip(r['mg'][0], r['l']) if m and re.search(r'\w', w[2])]
    if len(val) < 12:
        return 0
    m, p = np.array([a for a, _ in val], float), np.array([b for _, b in val], float)
    o = np.argsort(m)
    ac = np.cumsum(p[o])
    a, d = (float(m[o][min(len(m) - 1, np.searchsorted(ac, f * ac[-1]))]) for f in (.15, .9))
    for _ in range(12):
        g = m > (a + d) / 2
        if not g.any() or g.all():
            return 0
        a, d = float(np.average(m[~g], weights=p[~g])), float(np.average(m[g], weights=p[g]))
    g = m > (a + d) / 2
    s = float(np.sqrt((np.average((m[~g] - a) ** 2, weights=p[~g]) * p[~g].sum() + np.average((m[g] - d) ** 2, weights=p[g]) * p[g].sum()) / p.sum()))
    if d - a < 32 or d - a < 4 * s or g.sum() < 3 or (~g).sum() < 5 or p[g].sum() > .6 * p.sum():      # casi todo «grueso»: lo fino son unos renglones en letra más chica
        return 0
    medio, n = (a + d) / 2, 0
    for r in con:
        if not (x0 - 2 < (r['x0'] + r['x1']) / 2 < x1 + 2 and y0 - 2 < _medio(r) < y1 + 2) or len(r['l']) > 12:
            continue
        v = [(x > medio, abs(x - medio) > .15 * (d - a)) for x, w in zip(r['mg'][0], r['l']) if x and re.search(r'\w', w[2])]
        if not v or not any(c for _, c in v) or not (all(b for b, _ in v) or not any(b for b, _ in v)):
            continue
        gruesa = v[0][0]
        if any(len(w) > 4 and bool(int(w[4]) & 4) != gruesa for w in r['l']):
            r['l'] = [tuple(w[:4]) + ((int(w[4]) | 4) if gruesa else int(w[4]) & ~4,) + tuple(w[5:]) if len(w) > 4 else w for w in r['l']]
            r['n'] = gruesa
            n += 1
    return n


def etiquetas(rs):
    """Una serie de rótulos al empezar cada cosa («Independiente: capaz de…», «Necesita ayuda: por…») que, medidos todos juntos, son más gruesos que lo
    que les sigue: van en negrita los que se marcaron y los que no."""
    L = []
    for r in rs:
        l, mg = r.get('l') or (), (r.get('mg') or [None])[0]
        if not mg or len(mg) != len(l):
            continue
        k = next((k for k, w in enumerate(l[:6]) if re.search(r'\w\)?:$', w[2])), None)
        if k is None or len(l) - k - 1 < 2 or not re.match(rf'^[{notas.CIFRA}\s«“"(]*[A-ZÁÉÍÓÚÑ]', l[0][2]):
            continue
        u, v = ([(mg[i], len(l[i][2])) for i in ix if mg[i] and len(re.sub(r'\W', '', l[i][2])) > 1] for ix in (range(k + 1), range(k + 1, min(len(l), k + 7))))
        if u and v:
            media = lambda s: sum(a * b for a, b in s) / sum(b for _, b in s)
            L.append((media(u) - media(v), r, k))
    if len(L) < 4:
        return 0
    d = sorted(x[0] for x in L)
    if d[len(d) // 2] < 15 or sum(x > 6 for x in d) < .8 * len(d):
        return 0
    n = 0
    for x, r, k in L:
        if x > 4:
            r['l'] = [tuple(w[:4]) + ((int(w[4]) | 4) if i <= k else int(w[4]) & ~4,) + tuple(w[5:]) if len(w) > 4 else w for i, w in enumerate(r['l'])]
            r['n'] = False
            n += 1
    return n


def negrita_de_un_renglon(bs):
    """Un renglón entero (o dos) en negrita en medio de una frase que empieza antes y sigue después, los dos sin negrita: es la tinta de la fotocopia."""
    n = 0
    for b in bs:
        marca = []
        for r in b:
            con = [int(w[4]) & 4 for w in r.get('l') or () if len(w) > 4 and cursiva.nuc(w[2])]
            marca.append(1 if len(con) >= 3 and sum(map(bool, con)) >= .8 * len(con) else -1 if con and not any(con) else 0)
        k = 0
        while k < len(b) - 1:
            if marca[k] != 1:
                k += 1
                continue
            e = k
            while e + 1 < len(b) and marca[e + 1] == 1:
                e += 1
            u, v = b[k - 1] if k else None, b[e + 1] if e + 1 < len(b) else None
            fin = lambda r, j: bool(len(r['l'][j]) > 4 and int(r['l'][j][4]) & 4)
            partida = e - k < 2 and v and v.get('l') and not fin(v, 0) and re.search(rf'[{LETRA}]{{2}}-$', b[e]['t']) and re.match(r'^[a-záéíóúñ]', v['t']) and not (u and u.get('l') and fin(u, -1) and not FIN.search(u['t']))
            if partida or u and e - k < 2 and v and u.get('l') and v.get('l') and not fin(u, -1) and not fin(v, 0) and not re.search(r'[.:;?!…»”"—–]\W*$', u['t']) and not re.search(r'[.:?!…]\W*$', b[e]['t']) and re.match(
                    r'^[^\w]*[a-záéíóúñ]', v['t']) and (re.match(r'^[^\w]*[a-záéíóúñ]', b[k]['t']) or u['t'].endswith('-')):
                for r in b[k:e + 1]:
                    r['l'] = [tuple(w[:4]) + (int(w[4]) & ~4,) + tuple(w[5:]) if len(w) > 4 else w for w in r['l']]
                    r['n'] = False
                    n += 1
            k = e + 1
    return n


ENE = re.compile(r'[«“"(]?N[*\'"º°]\.?\d+[.,;)]*')
TOMO = re.compile(r'^[\[(«{]*(?:AE|A\.E|GW|G\.W|SE|S\.E|EA|BN|SR|GS|SA|RP|IZ|vols?|supra|infra|ib[ií]d(?:em)?|tomo|t)[.)]*,?$', re.I)


def tomos(rs):
    """El número de tomo en negrita («*AE*, **7**, pág. 29»): una o dos cifras no alcanzan para medir una negrita, pero el trazo se ve mucho más grueso que el
    del resto del renglón."""
    n, ant = 0, ''
    for r in rs:
        l, m = r.get('l') or (), (r.get('mg') or [None])[0]
        if m and len(m) == len(l):
            v = sorted(x for x in m if x)
            base = v[len(v) // 2] if len(v) >= 4 else None
            for j, w in enumerate(l):
                if base is None or not m[j] or len(w) < 5 or int(w[4]) & 4 or not re.fullmatch(r'\d{1,3}[.,;:]?', w[2]):
                    continue
                a, s = l[j - 1][2] if j else ant, l[j + 1][2] if j + 1 < len(l) else ''
                cerca = bool(TOMO.match(a) or re.match(r'(?:p[áa]gs?|pp?)\.', s) and re.search(r',$|\.$', a))
                if (m[j] - base) / 100 >= (.2 if cerca else .4) and (j or cerca):
                    l[j] = tuple(w[:4]) + (int(w[4]) | 4,) + tuple(w[5:])
                    if j and re.fullmatch(r'[\[(«{]*(?:AE|GW|SE|EA),', a) and len(l[j - 1]) > 4:      # la sigla va en cursiva
                        l[j - 1] = tuple(l[j - 1][:4]) + (int(l[j - 1][4]) | 1,) + tuple(l[j - 1][5:])
                    n += 1
        ant = l[-1][2] if l else ''
    return n


# ---------------------------------------------------------------- puntos y comas
NO_CIERRA = set('''nuestro nuestra nuestros nuestras vuestro vuestra este esta estos estas aquel aquella aquellos aquellas cada como desde hasta hacia para entre sobre según ante bajo contra
    puede pueden debe deben podría podrían debería deberían suele suelen pero porque aunque cuando donde quien quienes cuyo cuya cuyos cuyas sino también algún alguna algunos algunas ningún ninguna
    todo toda todos todas otro otra otros otras muchos muchas pocos pocas varios varias fueron eran será serán había habían están estaba estaban sería serían'''.split())
ADJ = re.compile(r'(?:iv[oa]|ic[oa]|ari[oa]|ori[oa]|os[oa]|ad[oa]|id[oa]|al|ar|il|ante|ente|able|ible)(?:e?s)?$')


def _concuerdan(a, b):
    """¿«b» es un adjetivo que va con «a»? («zonas» «prefrontales», «identificación» «proyectiva»; no «síntoma» «clínicos»)"""
    if len(b) < 6 or not ADJ.search(b) or a.endswith(('s', 'x')) != b.endswith('s') or ADJ.search(a) and not a.endswith(('idad', 'dades')):
        return False
    a_, b_ = (w[:-2] if re.search(r'(?:[dlrnz]|ion)es$', w) else w[:-1] if w.endswith('s') else w for w in (a, b))
    fem = a_.endswith(('a', 'ción', 'cion', 'sión', 'sion', 'dad', 'tad', 'tud', 'ez', 'umbre'))
    return not (b_.endswith('o') and fem and not a_.endswith(('ma', 'ta')) or b_.endswith('a') and a_.endswith('o'))


def comas(rs, X, al):
    """«un río o un lago. y otros»: después de un punto no sigue una minúscula; lo que se leyó como punto era una coma."""
    n = 0
    for k, r in enumerate(rs):
        l = r.get('l') or ()
        for j, w in enumerate(l):
            t = w[2]
            if not re.search(rf'[{LETRA}][»”"’\')]?\.$', t):
                continue
            if j + 1 < len(l):
                s = l[j + 1][2]
            elif k + 1 < len(rs) and rs[k + 1].get('l') and rs[k + 1].get('b') == r.get('b') and .4 * al < _medio(rs[k + 1]) - _medio(r) < 2.4 * al and r['x1'] > rs[k + 1]['x0'] + .6 * (rs[k + 1]['x1'] - rs[k + 1]['x0']):
                s = rs[k + 1]['l'][0][2]
            else:
                continue
            a, b = cursiva.nuc(t).lower(), cursiva.nuc(s)
            if re.match(r'^\w{1,3}[.)\]]', s) or len(a) < 4 or a in consenso.ABREV or not a.isalpha() or not re.match(r'^[a-záéíóúüñ]', s) or not b.isalpha() or b != b.lower():
                continue
            if not (X.z.get(a, 0) >= 3 and X.existe(a) or len(a) > 7 and X.existe(a)) or not (b in 'yoeua' or len(b) > 1 and X.z.get(b, 0) >= 3.4 or len(b) > 4 and X.existe(b)):
                continue
            if re.search(r'\.\w', t):
                continue                                         # «en EE.UU. del»: es una abreviatura
            luego = l[j + 2][2] if j + 2 < len(l) else rs[k + 1]['l'][1][2] if j + 1 == len(l) and k + 1 < len(rs) and len(rs[k + 1].get('l') or ()) > 1 else ''
            if len(b) == 1 and re.match(r'^[«“"(¿¡]*[A-ZÁÉÍÓÚÑ]', luego):
                continue                                         # «de la comida. e Sigue una rutina»: la «e» es un punto de lista
            antes = [cursiva.nuc(x[2]) for x in l[max(0, j - 2):j]]
            mota = b in ('de', 'del') and a != 'decir' and not (antes and (antes[-1] in ('de', 'del') or len(antes) > 1 and antes[0] in ('de', 'del') and antes[1] in ('la', 'las', 'los', 'un', 'una', 'su', 'sus')))
            mota = mota or a in NO_CIERRA or b.endswith('mente') and len(b) > 7 or _concuerdan(a, b)      # «nuestro. inconciente», «la identificación. proyectiva»
            _poner(r, j, t[:-1] + ('' if mota else ','))          # «el cambio. de pañales»: una mota; «de la conciencia. de la observación»: una lista
            n += 1
    return n


# ---------------------------------------------------------------- rayas de inciso
ABRE_RAYA = re.compile(rf'^([«“"(¿¡]*)([-–—])(?=[«“"(¿¡]*[{LETRA}])')
CIERRA_RAYA = re.compile(rf'(?<=[{LETRA}\d»”")?!.])([-–—])(?=[.,;:)]*$)')


def _roles(rs):
    """Las rayas que abren o cierran un inciso o un diálogo (no el guion de una palabra partida ni el de un ítem)."""
    for r in rs:
        l = r.get('l') or ()
        for j, w in enumerate(l):
            m = ABRE_RAYA.match(w[2])
            if m:
                yield r, j, m.start(2)
            m = CIERRA_RAYA.search(w[2])
            if m and (j + 1 < len(l) or m.end() < len(w[2])) and not re.fullmatch(r'\d+[-–—]', w[2]):
                yield r, j, m.start(1)


def contar_rayas(pags):
    return collections.Counter(r['l'][j][2][k] for q in pags if q['k'] == 'c' for r, j, k in _roles([r for b in q['bs'] for r in b]))


def rayas(rs, c):
    """Todas las rayas de inciso del texto, con el mismo dibujo; un guion, solo si abre y cierra un inciso. c: cuántas hay de cada una en todo el texto."""
    largas = c['–'] + c['—']
    if not largas or largas < .15 * c['-']:
        return 0
    s = '—' if c['—'] >= c['–'] else '–'
    lugar = {(id(r), j): n for n, (r, j) in enumerate((r, j) for r in rs for j in range(len(r.get('l') or ())))}
    roles = [(lugar[id(r), j], r, j, k, k == ABRE_RAYA.match(r['l'][j][2]).start(2) if ABRE_RAYA.match(r['l'][j][2]) else False) for r, j, k in _roles(rs)]
    cambia, abierta = set(), None
    for a, (n, r, j, k, abre) in enumerate(roles):
        if r['l'][j][2][k] != '-':
            cambia.add(a)
        if abre:
            abierta = a
        elif abierta is not None:
            if n - roles[abierta][0] <= 60:                      # el inciso entero
                cambia |= {abierta, a}
            abierta = None
    n = 0
    for a in cambia:
        _, r, j, k, _ = roles[a]
        t = r['l'][j][2]
        if t[k] != s:
            _poner(r, j, t[:k] + s + t[k + 1:])
            n += 1
    return n


# ---------------------------------------------------------------- el párrafo ya armado
CORTITAS = {'nn': 'un', 'uu': 'un', 'nna': 'una', 'uua': 'una', 'nnos': 'unos', 'nnas': 'unas', 'dell': 'del', 'all': 'al', 'sii': 'su', 'eri': 'en', 'siis': 'sus', 'cl': 'el', 'cn': 'en', 'quc': 'que', 'cs': 'es', 'csa': 'esa', 'csc': 'ese', 'cse': 'ese', 'cste': 'este', 'csta': 'esta', 'cstá': 'está', 'csto': 'esto', 'cso': 'eso', 'dcl': 'del', 'dc': 'de', 'sc': 'se',
            'lcs': 'les', 'clla': 'ella', 'cllo': 'ello', 'cllos': 'ellos', 'cllas': 'ellas', 'cra': 'era', 'ticne': 'tiene', 'pucde': 'puede', 'cada.': 'cada', 'ai': 'al', 'dei': 'del', 'ei': 'el', 'ios': 'los', 'ias': 'las',
            'ia': 'la', 'cuai': 'cual', 'ias.': 'las', 'eu': 'en', 'uu': 'un', 'uua': 'una', 'cou': 'con', 'qne': 'que', 'snjeto': 'sujeto', 'esc': 'ese', 'cntre': 'entre', 'cada,': 'cada', 'corno': 'como', 'vcz': 'vez', 'scr': 'ser'}
REPETIDAS = set('de del la el los las que en al con por un una se su sus'.split())
DETERMINANTES = set('un una unos unas su sus mi mis tu tus nuestro nuestra nuestros nuestras este esta estos estas ese esa esos esas aquel aquella cada cualquier dicho dicha dichos dichas'.split())
ARTICULOS = set('el la los las del al'.split())
FUNCIONAN = consenso.CORTAS_SP | set('muy más cada para este esta estos estas ese esa esos esas como nos lo le les sin sobre entre hacia desde cuando donde si tan cuyo cuya cuyos cuyas nuestro nuestra mi tu según aunque porque pues ante bajo contra tras durante mediante'.split())
SIN_PUNTO = set('muy más poco poca pocos pocas casi incluso tan algún alguna algunos algunas cada para este esta estos estas ese esa esos esas como nos lo le les sin sobre entre hacia desde tan cuyo cuya cuyos cuyas mi tu según aunque porque de del la el los las en con por un una al su sus se que y o e u a ante bajo contra tras durante mediante cuando donde si ni'.split())
PREFIJAN = set('pro re des sub com dis trans pre per in im ex inter'.split())
ADJETIVO = re.compile(r'(?:iv|al|ar|os|ic|ad|id|ant|ent|bl|ari|orm|ern|esc|eri|ori|ual|tim)(?:os|as|es)$')
CAMELLO = re.compile(r"^[a-z]{1,2}[A-Z]{2,}[a-z]?$|^(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+){2,}$|^(?:Mc|Mac|De|Di|Du|Le|La|Van|Von|O['’]|D['’]|L['’])[A-ZÁÉÍÓÚÑ]+$|^[A-Z]{2,}s$|^[a-z][A-Z][a-z]+$|^[A-Z]{2,}[a-z]$|^(?:PhD|MSc|Psyc[A-Z]+|UBACyT|FONCyT|SECyT|ANPCyT|CyT|PhDs|kHz)$")


def _sabida(w, X, P):
    return P.conocida(w) or X.existe(w)


def _entera(a, s, b, otra, antes, X, P, castellano):
    """La palabra entera, si «a» y «b» son sus dos mitades; None si no. s: el signo que quedó en el medio; otra: la segunda ya traía un guion."""
    j, f = a + b, consenso.FRAGMENTOS
    if len(j) < 5 or not castellano and s[:1] != '-' or a[:1].isupper() and a[1:].isupper() or b in consenso.CORTAS_SP and not (s[:1] == '-' and not _sabida(a, X, P)):
        return None
    sa, sb = _sabida(a, X, P) and a.lower() not in f, _sabida(b, X, P) and b not in f
    x = a.lower()
    if x in ('tic', 'res'):
        return None
    pegada = x in ('con', 'de', 'en', 'a', 'por') and (antes in DETERMINANTES or antes in ARTICULOS and x in ('con', 'por', 'a'))      # «sus con secuencias»
    if sa and sb and not (s and s != ',') and not otra and not pegada:
        return None
    if not _sabida(j, X, P):
        y = X.nucleo(j) if len(j) >= 8 and x not in FUNCIONAN else j
        llano = lambda w: w.lower().translate(consenso.ACENTOS)
        if y == j or ' ' in y or not X.existe(y) or (sa or sb) and not (len(a) > 2 and llano(y).startswith(llano(a)[:-1]) and llano(y)[-3:] == llano(b)[-3:]):
            return None
        j = y
    z = X.z.get(j.lower(), 0)
    if x in FUNCIONAN and not sb and not s:                      # «la res judicata», «de von Bertalanffy»
        return j if b in f or z >= 4 and len(b) >= 4 else None
    if s in ('', '-', '--') and not otra:
        if not sa and len(a) > 1 and z >= 2.2 or not sa and len(a) == 1 and x not in 'aeouy' and z >= 4.5 or not sb and len(b) > 1 and z >= 2.2:
            return j
        if s:
            return j if z >= 3 and (len(a) < 4 or len(b) < 4) and x not in consenso.PREFIJOS else None
        return j if pegada and len(b) >= 4 and z >= 3.4 else None
    if otra or s[:1] == '-':
        return j if not sa and z >= 2.6 else None
    if x in consenso.ABREV or s[:1] == ',' and (sa or len(a) < 3):
        return None
    if x in PREFIJAN and z >= 2.8 and s[0] != ',':
        return j                                                 # «me pro. pongo»
    if not sa:
        return j if len(a) > 1 and z >= 2.6 and not (s[0] == '.' and len(a) < 3 and z < 4) else None
    return j if z >= 3.3 and z > min(X.z.get(x, 0), X.z.get(b, 0)) + 1 and x not in FUNCIONAN else None      # «honora. ríos»


def _normal(c, altas, X, P):
    """Una versalita a medio leer, entera en mayúsculas o con la primera («LEvINSON»)."""
    todo = sum(x.isupper() for x in c) / len(c)
    b = c.lower()
    m = re.match(r'^([A-ZÁÉÍÓÚÑ]{2,})([a-záéíóúñü]{2,})$', c)
    if m and (len(m.group(2)) >= 4 and _sabida(m.group(2), X, P) and not _sabida(b, X, P) or not (todo >= .5 or altas)):
        return c                                                 # «UBApsicología»
    if c[:1].islower() and todo < .5:
        return c
    b = 'figura' if b in ('ficura', 'flgura', 'fioura') else b
    if not (_sabida(b, X, P) or c.capitalize() in X.nombres or X.existe(c.capitalize())) and len(c) <= 7 and re.match(r'^[A-Z][a-z][A-Z]{2,}s?$|^[A-Z]{2,}[a-z][A-Z]+s?$', c):
        return c                                                 # «CeSAC», «CyMAT»
    return b.upper() if todo >= .4 or altas else b.capitalize()


def reponer(ps):
    """Dos o más notas al pie («4. Jaspers…», «5. El gran lingüista…») y una sin llamada: entre las llamadas de sus vecinas hay un solo «*» suelto, y es ese."""
    pie = {}
    for k, x in enumerate(ps):
        m = re.match(r'^(\d{1,3})[.)]?\s+(?=[«“"¿¡(\[*]*[A-ZÁÉÍÓÚÑ])', x['t']) or re.match(rf'^([{notas.CIFRA}]{{1,3}})\s?\S', x['t'])
        s = (notas.numero(m[1]) if notas.VOLADA.search(m[1]) else m[1]) if m else ''
        if s.isdigit() and k and not x.get('tabla'):
            pie[int(s)] = k
    if len(pie) < 2 or max(pie) - min(pie) > len(pie) + 1:
        return 0
    n, cuerpo = 0, ps[:min(pie.values())]
    for s in sorted(pie):
        lug = {int(notas.numero(m.group())): (i, m.start()) for i, x in enumerate(cuerpo) if not x.get('tabla') for m in re.finditer(f'[{notas.CIFRA}]{{1,3}}', x['t']) if notas.numero(m.group()).isdigit()}
        if s in lug or not lug:
            continue
        desde, hasta = max((v for k, v in lug.items() if k < s), default=(-1, 0)), min((v for k, v in lug.items() if k > s), default=(10 ** 6, 0))
        can = [(i, m) for i, x in enumerate(cuerpo) if not x.get('tabla') for m in re.finditer(r'(?<=[\w.,;:»”"\')])\s?\*(?=\s|$|[.,;:])', x['t']) if desde < (i, m.start()) < hasta]
        if len(can) == 1:
            i, m = can[0]
            t = cuerpo[i]['t']
            cuerpo[i]['t'] = t[:m.start()] + ''.join(chr(notas.CERO + int(c)) for c in str(s)) + t[m.end():]
            n += 1
    return n


def volados(ps):
    """Las llamadas a nota que quedaron como un número común («humana. 4 Nadie», «los idiomas. 5»), cuando al pie está esa nota («4. Jaspers ha señalado…»)."""
    pie = {}
    for k in range(len(ps) - 1, 0, -1):
        x = ps[k]
        m = re.match(r'^(\d{1,3})[.)]?\s+(?=[«“"¿¡(\[*]*[A-ZÁÉÍÓÚÑ])', x['t'])
        if m and not x.get('tabla'):
            pie[int(m[1])] = k
    if not pie:
        return 0
    ns = sorted(pie)
    primera = min(pie.values())
    if primera < 1 or any(pie[a] > pie[b] for a, b in zip(ns, ns[1:])) or ns[-1] - ns[0] >= len(ns) + 1:
        return 0
    cuerpo, hechas = ps[:primera], {}
    if any(notas.VOLADA.search(x['t']) for x in cuerpo):
        return 0
    for s in ns:
        lug = [(x, m) for x in cuerpo if not x.get('tabla') for m in re.finditer(rf'(?<=[{LETRA}»”"’)\]][.,;:?!])(["”»)]?) ?{s}(?=$| [«“"¿¡(]*[A-ZÁÉÍÓÚÑ])|(?<=[{LETRA}][»”)]) ?{s}(?=$|[.,;:]| )', x['t'])]
        if len(lug) != 1:
            return 0
        hechas[s] = lug[0]
    orden = [next(i for i, x in enumerate(cuerpo) if x is hechas[s][0]) * 10 ** 6 + hechas[s][1].start() for s in ns]
    if orden != sorted(orden):
        return 0
    for s in reversed(ns):
        x, m = hechas[s]
        x['t'] = x['t'][:m.start()] + (m[1] or '') + ''.join(chr(notas.CERO + int(c)) for c in str(s)) + x['t'][m.end():]
    return len(ns)                                               # el número de la nota, al pie, queda como está impreso


def llamadas(ps):
    """Una sola nota al pie en la hoja, y en el texto, ninguna llamada pero sí un «*» o un signo suelto que no se entiende: es la llamada, mal leída."""
    V = notas.VOLADA
    volados(ps)
    reponer(ps)
    pie = []
    for x in ps[-6:]:
        m = re.match(rf'^([{notas.CIFRA}]{{1,3}})\s?[^\s]', x['t']) or re.match(r'^(\d{1,3})[.)]?\s+[«“"¿¡(\[]*[A-ZÁÉÍÓÚÑ]', x['t'])
        if m and x is not ps[0]:
            pie.append((x, m.group(1)))
    if len(pie) != 1:
        return 0
    nota, num = pie[0]
    n = notas.numero(num) if V.search(num) else num
    if not n.isdigit() or nota['t'].startswith('*'):
        return 0
    cuerpo = ps[:next(i for i, x in enumerate(ps) if x is nota)]
    if any(V.search(x['t']) for x in cuerpo):
        return 0
    lug = [(x, m) for x in cuerpo if not x.get('tabla') for m in re.finditer(r'(?<=[\w.,;:»”"\')])(?:\s?\*)(?=\s|$|[.,;:])|(?<=[\w.»”])\s[*](?=\s)', x['t'])]
    if len(lug) != 1:
        return 0
    x, m = lug[0]
    x['t'] = x['t'][:m.start()] + ''.join(chr(notas.CERO + int(c)) for c in n) + x['t'][m.end():]
    return 1


def coma_final(ps):
    """Un párrafo de varios renglones que termina en «,» antes del margen, y después otro que empieza con mayúscula: es un punto mal leído."""
    n = 0
    for a, b in zip(ps, ps[1:]):
        if any(x.get('tabla') or x.get('tit') or x.get('mar') or not x.get('rs') for x in (a, b)) or (a.get('ren') or 1) < 3 or (b.get('ren') or 1) < 2:
            continue
        m = re.search(rf'[a-záéíóúñ)”»\]][{notas.CIFRA}]{{0,3}}(,)[{notas.CIFRA}]{{0,3}}$', a['t'])
        if not m or not re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]* [a-záéíóúñ]', b['t']) or abs(a['c'] - b['c']) > .07 * max(a['c'], b['c']):
            continue
        u, der = a['rs'][-1], sorted(r['x1'] for r in a['rs'][:-1])[len(a['rs'][:-1]) // 2]
        if u['x1'] < der - 2.5 * u['c'] and b['rs'][0]['y0'] > u['y0']:
            a['t'] = a['t'][:m.start(1)] + '.' + a['t'][m.end(1):]
            if a.get('it'):
                w = a['it'][-1]
                a['it'] = list(a['it'][:-1]) + [(re.sub(r',(?=\W*$)', '.', w[0]),) + tuple(w[1:])]
            n += 1
    return n


LLAVES = [False]                                                 # ¿el texto usa llaves para las notas del traductor? («{Regression}»)
ALEMAN = set('den die das der dem des einen eine einem einer ein einige neurotische infantile weibliche libidinöse wilde fausse psychotherapie psychoanalyse deckerinnerungen coca hysterie'.split())
NO_ES_MAS = set('no si he también esto ello cuando como tampoco nunca nosotros yo ya ¿cómo ¿qué ¿por aun aunque todo'.split())
GRIEGO = {'Aóyos': 'Λόγος', 'Aóyoc': 'Λόγος', 'Λóyos': 'Λόγος', 'Λόyoς': 'Λόγος', 'Aóyoç': 'Λόγος', 'Aoyos': 'Λόγος', 'Aváyxn': 'Ανάγκη', 'Aváyxη': 'Ανάγκη', 'Aváyxy': 'Ανάγκη', 'Aváyxq': 'Ανάγκη', 'Aváykn': 'Ανάγκη'}
UMLAUT = dict(zip('aouáóúAOUÁÓÚ', 'äöüäöüÄÖÜÄÖÜ'))
SIN_ACENTO = str.maketrans('àèìòùâêîôûÀÈÌÒÙÂÊÎÔÛ', 'aeiouaeiouAEIOUAEIOU')
SIN_ACENTO_ = consenso.ACENTOS
AGUDO = str.maketrans('àèìòùâêîôûÀÈÌÒÙÂÊÎÔÛ', 'áéíóúáéíóúÁÉÍÓÚÁÉÍÓÚ')
ABREN, CIERRAN = '([{', ')]}'


CITA_ENTRE_LLAVES = re.compile(r"1?(?:1[89]|20)\d\d[a-z]?(?:[,:;].*)?|[A-ZÁÉÍÓÚÑ][\w’'-]+(?:[ ,&.]+(?:y|e|and|et|al|[A-ZÁÉÍÓÚÑ][\w’'-]*))*[ ,]+(?:1[89]|20)\d\d[a-z]?(?:[,:;].*)?")


def llaves_de_cita(rs):
    """«{Miller y Rollnick, 2002}», «Borg, B. {1991}»: una cita no va entre llaves; eran paréntesis (o corchetes, si la hoja escribe así los años)."""
    todo = [(r, j) for r in rs for j in range(len(r.get('l') or ()))]
    junto = ' '.join(r['l'][j][2] for r, j in todo)
    que = '[]' if len(re.findall(r'\[(?:1[89]|20)\d\d', junto)) > len(re.findall(r'\((?:1[89]|20)\d\d', junto)) else '()'
    n = 0
    for k, (r, j) in enumerate(todo):
        w = r['l'][j][2]
        if '{' not in w:
            continue
        for h in range(k, min(len(todo), k + 9)):
            z = todo[h][0]['l'][todo[h][1]][2]
            if '}' in z or h > k and '{' in z:
                break
        else:
            continue
        if '}' not in z:
            continue
        dentro = ' '.join(a['l'][b][2] for a, b in todo[k:h + 1])
        dentro = dentro[dentro.index('{') + 1:dentro.rindex('}')]
        if not CITA_ENTRE_LLAVES.fullmatch(dentro):
            continue
        for (a, b), x, y in (((r, j), '{', que[0]), (todo[h], '}', que[1])):
            _poner(a, b, a['l'][b][2].replace(x, y))
        if re.fullmatch(r'1(?:1[89]|20)\d\d[a-z]?', dentro):      # «{11978}»
            _poner(r, j, r['l'][j][2].replace(que[0] + '1', que[0], 1))
        n += 1
    return n


def pares(v):
    """«{progredient)»: se abrió con una llave y se leyó que cerraba con un paréntesis."""
    pila = []
    for k, w in enumerate(v):
        for i, c in enumerate(w):
            if c in ABREN:
                pila.append((k, i, c))
            elif c in CIERRAN and pila:
                a, j, b = pila.pop()
                if CIERRAN[ABREN.index(b)] == c or k - a > 7:
                    continue
                if not LLAVES[0] and {b, c} in ({'(', '}'}, {'{', ')'}) and re.search(r'(?:1[89]|20)\d\d', ' '.join(v[a:k + 1])):      # «(Miller, 2002}»
                    v[a] = v[a][:j] + '(' + v[a][j + 1:]
                    v[k] = v[k][:i] + ')' + v[k][i + 1:]
                    w = v[k]
                    continue
                cual = '{' if '{' in (b,) or c == '}' or LLAVES[0] and {b, c} in ({'[', ')'}, {'(', ']'}) and not re.search(r'\d', ' '.join(v[a:k + 1])) else None
                if cual:
                    v[a] = v[a][:j] + '{' + v[a][j + 1:]
                    v[k] = v[k][:i] + '}' + v[k][i + 1:]
                    w = v[k]
    return v


SEPARABLES = ('mit', 'aus', 'weg', 'an', 'auf', 'ab', 'zu', 'vor', 'ein', 'hin', 'her', 'nach', 'zurück', 'zusammen', 'ver', 'be', 'ent', 'er', 'ge', 'über', 'unter', 'um', 'durch', 'wieder', 'nieder')


def aleman(w, P):
    """¿Es una palabra alemana? Los verbos con prefijo no están en la lista: «mitsprechen» = «mit» + «sprechen»."""
    x = w.lower()
    return P.z.get(x) == 'de' or any(x.startswith(p) and len(x) - len(p) >= 5 and P.z.get(x[len(p):]) == 'de' for p in SEPARABLES)


def extranas(v, X, P, castellano):
    """Palabras de otro idioma con una letra mal leída: «riickläufig», «Uber den», «Aóyos», «Psychôlogical»; y «Mas no por ello», que no es «más»."""
    adentro = False                                              # entre llaves, la palabra del original: en alemán
    for k, w in enumerate(v):
        aca = adentro or '{' in w
        adentro = (adentro or '{' in w) and '}' not in w
        m = re.fullmatch(rf"([^\w]*)([\w’']+?)([^\w]*)", w)
        if not m:
            continue
        c, s = m.group(2), v[k + 1] if k + 1 < len(v) else ''
        n = None
        if aca and LLAVES[0] and len(c) >= 4 and c.isalpha() and P.z.get(c.lower()) != 'de' and not X.es(c.lower()):
            c2 = re.sub(r'(?<=[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ])ii(?=[a-zäöß])', 'ü', c)
            can = {c2} | {c2[:i] + UMLAUT[x] + c2[i + 1:] for i, x in enumerate(c2) if x in UMLAUT} | {c2[:i] + 'h' + c2[i + 1:] for i, x in enumerate(c2) if x == 'b' and i}
            bien = [x for x in can if aleman(x, P)] or ([c[1:]] if len(c) >= 8 and aleman(c[1:], P) else [])      # «amitsprechen»
            n = bien[0] if len(bien) == 1 else c2.translate(str.maketrans('áóúÁÓÚ', 'äöüÄÖÜ'))
            if n != c:
                v[k] = m.group(1) + n + m.group(3)
            continue
        if LLAVES[0] and len(c) >= 8 and c.isalpha() and c.islower() and not P.conocida(c) and not X.es(c) and not aleman(c, P) and aleman(c[1:], P):
            v[k] = m.group(1) + c[1:] + m.group(3)               # «amitsprechen»
            continue
        if c in ('fiir', 'Fiir', 'iiber', 'Iiber'):
            n = {'fiir': 'für', 'Fiir': 'Für', 'iiber': 'über', 'Iiber': 'Über'}[c]
        elif castellano and c == 'ler' and re.match(r'(?:año|nivel|cuatr|d[ií]a|sem|grado|trim|premio|congreso|lugar|paso|momento|encuentro|acto|cuerpo|piso|parcial)', s.lower()):
            n = '1er'
        elif c in GRIEGO or c.lstrip("'’") in GRIEGO:
            n = GRIEGO.get(c) or '’' + GRIEGO[c.lstrip("'’")]
        elif c in ('Uber', 'uber') and re.sub(r'\W', '', s).lower() in ALEMAN:
            n = 'Ü' + c[1:] if c[0] == 'U' else 'ü' + c[1:]
        elif len(c) >= 5 and re.search(r'(?<=[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ])ii(?=[a-zäöß]{2})', c) and not P.conocida(c) and not X.es(c.lower()) and c not in X.nombres and not re.match(
                r'(?i)(?:anti|semi|multi|pluri|mini|hipi|tri|poli|chi|ti)i', c):
            n = re.sub(r'(?<=[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ])ii(?=[a-zäöß]{2})', 'ü', c)
        elif re.search(r'[àèìòùâêîôûÀÈÌÒÙÂÊÎÔÛ]', c) and not P.conocida(c) and not X.es(c.lower()):
            a, b = c.translate(AGUDO), c.translate(SIN_ACENTO)
            n = a if X.es(a.lower()) and not X.es(b.lower()) else b if X.es(b.lower()) or P.conocida(b) else None
        elif castellano and c in ('vistà', 'dé', 'Dé') and c != 'vistà' and not (k and re.sub(r'\W', '', v[k - 1]).lower() in (
                'que', 'se', 'le', 'les', 'lo', 'la', 'los', 'las', 'me', 'te', 'nos', 'no', 'quien', 'quienes', 'cuando', 'aunque', 'ojalá', 'y', 'o', 'nunca', 'donde', 'como', 'él', 'ella', 'uno', 'usted', 'cual', 'esto', 'eso', 'tal', 'vez', 'quizá', 'quizás')) and k and not re.search(
                r'[.,;:!?]$', v[k - 1]) and X.es(re.sub(r'\W', '', v[k - 1]).lower()):
            n = 'de' if c == 'dé' else None
        elif castellano and c in ('Más', 'más') and re.sub(r'[.,;:]$', '', s).lower() in NO_ES_MAS and not m.group(3):
            ant = v[k - 1] if k else ''
            if c == 'Más' and (not k or re.search(r'[.?!»”]$', ant)) or c == 'más' and ant.endswith((',', ';')) and s.lower() == 'no':
                n = c[0] + 'as'
        if n:
            v[k] = m.group(1) + n + m.group(3)
    return v


RUIDO = r"[.,:;'’‘“”\"/*•·~_=]"


def mitades(v, X, P):
    """Las dos mitades de una palabra, con una mancha en el medio o sin el guion: «interven- “ciones», «condición-. nes», «varia. ción», «pode- “ mos».
    La segunda no es una palabra; las dos juntas, sí."""
    llano = lambda w: w.lower().translate(consenso.ACENTOS)
    k = 1
    while k < len(v):
        m = re.fullmatch(rf'([^\w]*)([{LETRA}]{{2,}})(-?)({RUIDO}{{0,2}})', v[k - 1])
        sola = k + 1 < len(v) and re.fullmatch(rf'(?:{RUIDO}|[-–—|])', v[k])
        n = re.fullmatch(rf'({RUIDO}{{0,2}}|-)([a-záéíóúüñ]{{2,}})([^\w]*(?:[{notas.CIFRA}]*)[^\w]*)', v[k + 1] if sola else v[k])
        if m and n and (m.group(3) or not sola) and not (m.group(1).endswith('(') and ')' in m.group(4)):
            a, b, guion = m.group(2), n.group(2), bool(m.group(3))
            frag = not X.es(b) and not (P.conocida(b) and X.z.get(b, 0) > 4.2) or b in consenso.FRAGMENTOS
            if frag and (len(a) > 2 or guion) and not (not guion and (n.group(1) or re.search(r'[“”"/*•]', m.group(4)))):
                j = a + b
                e = X.esq.get(llano(j)) if not X.es(j.lower()) else None
                if e and X.es(e):
                    j = e if j.islower() else e.capitalize()
                elif not X.es(j.lower()) and not P.conocida(j):
                    y = X.nucleo(j) if len(j) >= 9 and j.islower() else None
                    j = y if y and ' ' not in y and y != j and X.es(y) and llano(y)[-2:] == llano(b)[-2:] else None
                if j and (guion or not X.es(a.lower()) or X.z.get(j.lower(), 0) >= 2.9):
                    v[k - 1:k + 2 if sola else k + 1] = [m.group(1) + j + n.group(3)]
                    continue
        k += 1
    return v


ESCALA = re.compile(r'(?<![^\s|])(?:[A-Z]{1,3}\s*\|?\s*){3,5}[A-Z]{1,3}(?![^\s|])')
PEGADAS = re.compile(r'(?<![\w*/.@-])([a-záéíóúñü]{4,})([A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,})(?![\w/@])')


NOMBRA_LETRA = set('siglo siglos capítulo capítulos letra letras variable variables vitamina inciso punto punto tomo libro parte título ley factor tipo clase grupo línea columna fila prueba puntuación puntuaciones puntaje puntajes valor'.split())


def letra_sola(v, P):
    """Una palabra de una letra leída como otra: «simbolizable v simbolizado», «ansiosa c indecisa», «de un extremo d otro», «los canales d calcio»."""
    comun = lambda w: bool(re.fullmatch(r'[a-záéíóúñü]{2,}', w)) and P.conocida(w)
    sola = [k for k in range(1, len(v) - 1) if v[k] in ('v', 'c', 'd', 'n') and comun(re.sub(r'[,;]$', '', v[k - 1])) and comun(re.sub(r'[.,;:)»”]+$', '', v[k + 1]))]
    for k in sola:
        w, a, b = v[k], re.sub(r'[,;]$', '', v[k - 1]), re.sub(r'[.,;:)»”]+$', '', v[k + 1])
        if a in NOMBRA_LETRA or b in NOMBRA_LETRA or v.count(w) > 2:
            continue
        cand = {'v': ['y'], 'c': ['e'] if re.match(r'^h?i(?![ae])', b) else [], 'd': ['de', 'a'], 'n': ['a']}[w]
        vale = lambda x: sentido.fluidez(f'{a} {x} {b}')
        mejor = max(cand, key=lambda x: vale(x)[1], default=None)
        if mejor and (w == 'v' or w == 'c' or vale(mejor)[0] and vale(mejor)[1] >= (.8 if w == 'd' else 1.6)):
            v[k] = mejor
    return v


def signos_sueltos(t, P, castellano=True):
    """Comillas y apóstrofos que quedaron mal: «en una 'desmezcla de pulsiones”», «por' parte», «un“síndrome», «no ” desconoció»; y dos rótulos pegados
    («consecuenciasSistema»)."""
    L = LETRA
    if '“' in t or '”' in t:
        t = re.sub(rf'(?<=[{L}]{{2}})“(?=[{L}¿¡]{{2}})', ' “', t)
        t = re.sub(rf'(?<=[{L}.,;:]{{2}})”(?=[a-záéíóúñ]{{2}})', '” ', t)
        t = re.sub(r"(?<![^\s(¿¡«])['‘]([^'‘’“”\"]{3,140})”", lambda m: '“' + m[1] + '”' if t[:m.start()].count('“') <= t[:m.start()].count('”') else m[0], t)
        t = re.sub(r"“([^'‘’“”\"]{3,140})['’](?=[\s.,;:)?!]|$)(?![^“”]{0,80}”)", r'“\1”', t)
    if "'" in t or '’' in t or '‘' in t:
        t = re.sub(r"(?<=\S) ['’‘`´](?= [^\s\d])", '', t)         # «Barcelona, ' 1977» no: puede ser un año
        if castellano:
            abre = lambda k: bool(re.search(r"(?<![^\s(¿¡«“\"])['‘][^'‘’]{0,160}$", t[:k]))
            t = re.sub(rf"(?<=[a-záéíóúñ]{{2}})['’](?= [a-záéíóúñ])", lambda m: m[0] if abre(m.start()) else '', t)
        cierra = lambda k: bool(re.match(rf"['’‘][^'‘’]{{1,160}}['’](?![{L}])", t[k:]))
        t = re.sub(rf"(?<= )['’‘](?=[a-záéíóúñ]{{3}})", lambda m: m[0] if cierra(m.start()) else '', t)
    for s, abre_ in (('”', '“'), ('»', '«')):                    # «no ” desconoció esta problemática»: un signo solo, que no cierra nada
        if f' {s} ' in t:
            t = re.sub(rf'(?<=\S) {s}(?= [^\s])', lambda m: m[0][1:] if t[:m.start()].count(abre_) > t[:m.start()].count(s) else '', t)
    if '|' in t:
        t = ESCALA.sub(lambda m: ' | '.join(re.findall(r'[A-Z]{1,3}', m[0])) if '|' in m[0] and len(re.findall(r'[A-Z]{1,3}', m[0])) >= 4 else m[0], t)      # «TD| D N A | TA»
    def uno_solo(m):                                             # «en cuenta;. una mujer», «para protección,.»: uno de los dos es una mota
        w, s, sig = m[1], m[3], m[4] or ''
        if s == '..' or sig.isdigit() or s[0] == '.' and (len(w) < 5 or not P.conocida(w.lower())):
            return m[0]
        return w + m[2] + ('.' if '.' in s and not sig.islower() else ',' if ',' in s else ';' if ';' in s else ':' if ':' in s else s[0])
    t = re.sub(rf'([{L}]{{2,}})([)»”*]*)([.,;:]{{2}})(?=\s+[«“"(¿¡*]*(\w)|\s*$)', uno_solo, t)
    return PEGADAS.sub(lambda m: m[1] + ' ' + m[2] if P.conocida(m[1]) and P.conocida(m[2].lower()) and not P.conocida(m[0]) else m[0], t)


def parrafo(t, X, P, castellano=True):
    """Lo que solo se ve con la oración entera: palabras que quedaron en dos pedazos («repercu: tir», «la pobla ción»), confusiones de las palabras
    cortas («cl hombre»), puntos que eran comas o motas, y versalitas a medio leer («LEvINSON»)."""
    v = t.split(' ')
    if len(v) > 1:                                               # «|», un resto del borde
        v = [w for w in v if not re.fullmatch(r'[|¦]+', w)] or v
    limpia = lambda w: w.lower().strip('.,;:()«»“”"?¿!¡')
    k = 1
    while k < len(v):                                            # una coma suelta es de la palabra de antes: «jesuítica”² , de»
        if re.fullmatch(r'[,.;:]', v[k]) and re.search(rf'[\w»”")\]{notas.CIFRA}]$', v[k - 1]):
            v[k - 1:k + 1] = [v[k - 1] + v[k]]
            continue
        k += 1
    v = ' '.join(v).replace('.. .', '...').replace('. ..', '...').split(' ') if '.. .' in t or '. ..' in t else v
    if castellano:
        v = mitades(v, X, P)
    v = extranas(pares(v), X, P, castellano)
    for k, w in enumerate(v):
        if '≤' in w or '≥' in w:                                 # «≤www.sitio.org≥»
            v[k] = w = re.sub(r'^([^\w]*)≤(?=(?:https?:|www\.|[\w-]+(?:\.[\w-]+)+/))', r'\1<', re.sub(r'(?<=[\w/])≥([^\w]*)$', r'>\1', w)) if re.search(r'https?:|www\.|\.(?:com|org|net|gov|edu|html?)', w) else w
        elif w.endswith(('=', '=.', '=,', '=;', '=)')) and re.search(r'(?:https?:|www\.)\S*\.(?:html?|php|pdf|aspx?|com|org|net|edu|ar|es|uk|int)/?=[.,;)]*$', w):      # «www.sitio.com/a.html=.»
            v[k] = w = re.sub(r'=([.,;)]*)$', r'>\1', w if '<' in w else re.sub(r'(https?:|www\.)', r'<\1', w, count=1))
        elif k == 0 and len(v) < 16 and w in ('O', '0', 'Q', '@', '€', 'o', 'O.') and len(v) > 1 and re.match(r'(?:19|20)\d\d\b', v[1]):      # «O 2016 Hogrefe Publishing»
            v[k] = '©'
        elif ENE.fullmatch(w) or w in ('N*', "N'", 'N"') and k + 1 < len(v) and re.match(r'\d', v[k + 1]):      # «N*13»
            v[k] = re.sub(r'N[*\'"º°]', 'N°', w)
        elif re.search(r'\d%\.?ed', w):                          # «(2%.ed.)»
            v[k] = re.sub(r'(\d)%(\.?ed)', r'\1ª\2', w)
        elif w in ('PP.', '(PP.') and k + 1 < len(v) and re.match(r'\d', v[k + 1]) and t.upper() != t:
            v[k] = w.lower()
        elif LLAVES[0] and k and v[k - 1] == 'pág.' and re.fullmatch(r'[1-7]\d\d1\.?\]?\.?', w) and int(w[:4]) > 1100 and re.search(r'(?:Cf\.|cf\.|supra\*?,|infra\*?,|véase|también|y)$', v[k - 2] if k > 1 else ''):
            v[k] = w[:3] + 'n' + w[4:]                           # «[Cf. pág. 187n.]»: la nota de la página 187
        elif w == '€' and k + 1 < len(v) and (re.match(r'(?:19|20)\d\d\b|by$|Copyright', v[k + 1]) or ' '.join(v[k + 1:k + 3]) in ('de esta', 'de la', 'de los', 'de las') and re.search(r'edici|traducc|editorial|herederos|autor', ' '.join(v[k + 1:k + 8]).lower())):
            v[k] = '©'
    for k, w in enumerate(v) if castellano else ():              # «físico-biológico»: cada parte lleva su tilde
        m = re.fullmatch(r'([^\w]*)([a-záéíóúñ]{4,})-([a-záéíóúñ]{4,})([^\w]*)', w)
        if m:
            a, b = (x if X.es(x) or x != x.translate(SIN_ACENTO_) else X.esq.get(x, x) if X.z.get(X.esq.get(x, x), 0) >= 2.6 else x for x in (m[2], m[3]))
            if (a, b) != (m[2], m[3]):
                v[k] = f'{m[1]}{a}-{b}{m[4]}'
    for k in range(1, len(v)) if castellano else ():             # «no es que se médica a niños»: después de «se» va el verbo
        a = re.fullmatch(r'(médic|práctic|crític|públic|diagnóstic|pronóstic|específic|explícit|fábric|cálcul|óper|términ|límit|depósit|tránsit|hábit|vómit|ánim|sílab|equívoc|próxim|íntim|solícit|legítim|incóg)([aoe]n?)([^\w]*)', v[k])
        if a and limpia(v[k - 1]) in ('se', 'me', 'te', 'nos') and not re.search(r'[.,;:]$', v[k - 1]):
            j = a.group(1).translate(consenso.ACENTOS) + ('ó' if a.group(2) == 'o' else a.group(2))      # «se término ayer»: terminó
            if X.es(j) and (a.group(2) != 'o' or limpia(v[k - 1]) == 'se'):
                v[k] = j + a.group(3)
    k = 1
    while k < len(v) and castellano:                             # «y que tiene -que que ser»: la misma palabrita, leída dos veces en el corte del renglón
        a = re.fullmatch(r'-?([a-z]{2,3})', v[k - 1])
        if a and a.group(1) in REPETIDAS and v[k] in (a.group(1), '-' + a.group(1)) and (k < 2 or not re.search(r'[«“"]$', v[k - 2])):
            v[k - 1:k + 1] = [a.group(1)]
            continue
        k += 1
    k = 1
    while k < len(v) and castellano:                             # «dina- 1 mica»: una mota entre las dos mitades; «in conscientemente»
        a, b = re.fullmatch(rf'([^\w]*)([{LETRA}]{{2,}})-', v[k - 1]), re.fullmatch(rf'([a-záéíóúüñ]+)([^\w]*)', v[k + 1]) if k + 1 < len(v) else None
        if a and b and re.fullmatch(r"[\d.,·'’|•–-]", v[k]) and P.conocida((a.group(2) + b.group(1)).lower()):
            j = a.group(2) + b.group(1)
            e = X.esq.get(j.lower().translate(consenso.ACENTOS), j)
            v[k - 1:k + 2] = [a.group(1) + (e if j.islower() and not X.es(j) and X.es(e) else j) + b.group(2)]
            continue
        a, b = re.fullmatch(r'([«“"(]?)([Ii]n|[Ii]m)', v[k - 1]), re.fullmatch(r'([a-záéíóúüñ]{5,})([^\w]*)', v[k])
        if a and b and b.group(1) not in ('extenso', 'fraganti', 'solidum', 'terminis') and X.es((a.group(2) + b.group(1)).lower()) and X.es(b.group(1)) and (k < 2 or X.es(limpia(v[k - 2])) or not limpia(v[k - 2])) and (
                k + 1 >= len(v) or X.es(limpia(v[k + 1])) or not limpia(v[k + 1]).isalpha()):
            v[k - 1:k + 1] = [a.group(1) + a.group(2) + b.group(1) + b.group(2)]
            continue
        k += 1
    for k, w in enumerate(v) if castellano else ():
        a = re.fullmatch(r'([«“"(¿¡‘]*)([a-záéíóúñ]+)([)»”"’,;:?!]*)', w)
        if a and a.group(2) in CORTITAS:
            u, x = limpia(v[k - 1]) if k else '', limpia(v[k + 1]) if k + 1 < len(v) else ''
            if (not u or X.es(u) or u.isdigit()) and (X.es(x) if x else bool(u and X.es(u))) and (u or x) and not (
                    a.group(2) in ('ia', 'cs', 'sc', 'dc', 'eu', 'ai', 'ei') and not (u and x and X.z.get(u, 0) > 3.5 and X.z.get(x, 0) > 3.5)):
                v[k] = a.group(1) + CORTITAS[a.group(2)] + a.group(3)
    k = 0
    while k + 1 < len(v):
        m, n = re.fullmatch(rf'([^\w]*)([{LETRA}]+)([-.:;,·~=_]{{0,2}})', v[k]), re.fullmatch(rf'([-–]?)([a-záéíóúüñ]+)([^\w]*(?:[{notas.CIFRA}]*)[^\w]*)', v[k + 1])
        if m and n and not n.group(3).startswith('-'):
            j = _entera(m.group(2), m.group(3), n.group(2), bool(n.group(1)), v[k - 1].lower().strip('«“"(¿¡') if k else '', X, P, castellano)
            if j:
                v[k:k + 2] = [m.group(1) + j + n.group(3)]
                continue
        k += 1
    for k in range(len(v) - 1) if castellano else ():            # «un río o un lago. y otros»: una coma; «los lóbulos. frontales»: una mota
        m, n = re.fullmatch(rf'[^\w]*([{LETRA}]+)([»”"’)]?)[.]', v[k]), re.fullmatch(r'([«“"(]?)([a-záéíóúüñ]+)([^\w]*)', v[k + 1])
        if not m or not n or re.fullmatch(r'[a-z][.)]', v[k + 1]) or k and re.search(r'(?:^|\W)[a-zA-Z]\.$', v[k - 1]):
            continue
        a, b = m.group(1).lower(), n.group(2)
        if len(a) == 1 and m.group(1).isupper():                 # «E. y Gómez» es una inicial; «A. menudo», no
            if a == 'a' and b in ('menudo', 'su', 'partir', 'pesar', 'través', 'veces', 'fin', 'diferencia', 'continuación', 'lo', 'la', 'los', 'las', 'este', 'esta', 'esto', 'medida', 'propósito', 'cada', 'mi', 'nivel', 'modo'):
                v[k] = v[k][:-1]
            continue
        if a in consenso.ABREV or not X.es(a) or not X.es(b) or not (b in 'yoeua' or len(b) > 1) or X.z.get(b, 0) < 2.6 or len(a) < 3 and a not in SIN_PUNTO or len(a) == 3 and X.z.get(a, 0) < 4.5:
            continue
        if b in consenso.ABREV and v[k + 1].endswith('.'):       # «de la personalidad. (ej. …)», «de Freud. op. cit.»
            junto = n.group(1) == '('
        elif a in ('y', 'o', 'e', 'u', 'pero', 'que'):           # «y. en consecuencia, …»
            junto = not any(w.endswith(',') for w in v[k + 1:k + 4])
        elif n.group(1):
            junto = n.group(1) == '('
        else:
            junto = not m.group(2) and (a in SIN_PUNTO or b in ('de', 'del') and len(a) > 4 and a not in ('decir', 'entonces', 'parte', 'embargo', 'ejemplo', 'lugar', 'luego', 'además', 'manera', 'después', 'antes') or
                                        len(a) > 4 and a.endswith('s') and not re.search(r'(?:mos|áis|éis)$', a) and bool(ADJETIVO.search(b)))
        v[k] = v[k][:-1] + ('' if junto else ',')
    for k in range(1, len(v) - 1):                               # el latín no lleva tildes: «perinde ac cadaver»
        if v[k] == 'ac' and v[k + 1].startswith('cadáver'):
            v[k + 1] = 'cadaver' + v[k + 1][7:]
    con = [w for w in v if len(re.findall(rf'[{LETRA}]', w)) >= 3]      # versalitas a medio leer
    altas = sum(1 for w in con if re.sub(r'[\W\d_]', '', w).isupper())
    for k, w in enumerate(v):
        m = re.fullmatch(rf'([^\w]*)([{LETRA}]{{2,}})([^\w]*(?:[{notas.CIFRA}]*)[^\w]*)', w)
        if not m:
            continue
        c = m.group(2)
        p = re.fullmatch(r'(de|en|y|el|la|con|del|que|los|las|por|según)([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{3,})', c)
        if p and castellano and c not in X.nombres and (p.group(2) in X.nombres or X.z.get(p.group(2).lower(), 0) > 3.5) and not P.conocida(c.lower()):
            v[k] = m.group(1) + p.group(1) + ' ' + p.group(2) + m.group(3)      # «deLacan»
            continue
        p = re.fullmatch(r'([a-záéíóúñ]{2,})([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,})', c)
        if p and castellano and len(c) >= 8 and X.es(p.group(1)) and X.z.get(p.group(1), 0) > 2.5 and (X.es(p.group(2).lower()) and X.z.get(p.group(2).lower(), 0) > 3 or p.group(2) in X.nombres) and not P.conocida(c.lower()) and not X.es(c.lower()):
            v[k] = m.group(1) + p.group(1) + ' ' + p.group(2) + m.group(3)      # «relevanteSobre»
            continue
        p = re.fullmatch(r'(de|en|a|y|el|la|con|del|que|los|las|por)([A-Z]{2,})', c)
        if p:                                                    # «deDC»
            v[k] = m.group(1) + p.group(1) + ' ' + p.group(2) + m.group(3)
        elif re.search(r'[a-záéíóúñü][A-ZÁÉÍÓÚÑ]', c) and len(c) >= 4 and (not CAMELLO.match(c) or len(re.findall('[A-ZÁÉÍÓÚÑ]', c)) == 2 and c.capitalize() in X.nombres and c not in X.nombres and not re.match(r'(?:La|Le|De|Di|Du|Van|Mc|Mac|Fitz|El|San)[A-Z]', c)) or re.match(
                r'^[A-ZÁÉÍÓÚÑ]{2,}[a-záéíóúñü]{2,}$', c) and len(c) >= 5:
            v[k] = m.group(1) + _normal(c, altas > .6 * len(con), X, P) + m.group(3)
        elif len(con) >= (3 if k else 5) and altas >= len(con) - 1 and re.fullmatch(r'(?:El|La|Los|Las|De|Del|En|Y|Un|Una|Por|Con|Al|Para|Que)', c) and sum(1 for w in v if re.match(r'^[A-Z][a-z]', w)) <= 2:
            v[k] = m.group(1) + c.upper() + m.group(3)           # «EL DESARROLLO DE La VIDA»
    return signos_sueltos(' '.join(letra_sola(v, P) if castellano else v), P, castellano)


ETIQUETA = re.compile(r'^(?:[•·●○◦■□▪►§¶–—-]|\*{1,3}|\(?\d{1,3}[+-]?[.,:)°ºª-]{0,2}|\[\d{1,3}\]|\(?[a-zA-Z][.,):]|[A-Z][a-z\d]:|\(?[ivxIVX]{1,5}[.)]|[%s]{1,3})$' % notas.CIFRA)


def _sacar_palabras(r, quedan):
    """Deja en el renglón solo esas palabras."""
    n = len(r['l'])
    if r.get('mg') and len(r['mg'][0]) == n:
        r['mg'] = [[v[j] for j in quedan] for v in r['mg']]
    r['l'] = [r['l'][j] for j in quedan]
    r['t'] = ' '.join(w[2] for w in r['l'])
    r['x0'], r['x1'] = r['l'][0][0], r['l'][-1][1]


def ejes(q):
    """Los números de los ejes de un gráfico («800, 700, 600…» uno abajo del otro y «1 2 5 20 30…» abajo de todo): no son texto. Quedan en la ficha, como lo que
    no pasa al .md."""
    rs = [r for b in q['bs'] for r in b]
    if not rs or not all(r.get('l') for r in rs):
        return 0
    al = _alto(rs)
    num = lambda t: float(t.replace(',', '.').strip('.-–%')) if re.fullmatch(r'[-–]?\d{1,4}(?:[.,]\d{1,3})?%?[.-]?', t) else None
    pri = [(r, num(r['l'][0][2])) for r in rs if len(r['l']) <= 2 and num(r['l'][0][2]) is not None]
    sacar = set()
    for r, _ in pri:
        g = sorted((x for x in pri if abs(x[0]['l'][0][1] - r['l'][0][1]) < .7 * al), key=lambda x: _medio(x[0]))
        if len(g) < 4 or g[0][0] is not r or any(a[1] <= b[1] for a, b in zip(g, g[1:])):      # de arriba para abajo, cada vez menos
            continue
        y0, y1, x = _medio(g[0][0]), _medio(g[-1][0]), r['l'][0][1]
        if y1 - y0 < 5 * al or any(len(s['l']) > 4 and y0 - al < _medio(s) < y1 + al and s['x1'] > r['x0'] - 3 * al for s in rs):
            continue
        if sum(1 for s in rs if y0 - .5 * al < _medio(s) < y1 + .5 * al and s['x1'] < r['l'][0][0] and re.search(rf'[{LETRA}]{{3}}', s['t'])) >= 2:
            continue                                             # tiene rótulos a la izquierda: es una columna de un cuadro
        sacar |= {id(s) for s, _ in g if len(s['l']) == 1}
        for s, _ in g:
            if len(s['l']) == 2:
                _sacar_palabras(s, [1])
        for s in rs:                                             # el de abajo
            v = [num(w[2]) for w in s['l']]
            if 0 < _medio(s) - y1 < 14 * al and s['x0'] > x - 2 * al and len(v) >= 4 and sum(a is not None for a in v) >= .85 * len(v):
                sacar.add(id(s))
                sacar |= {id(u) for u in rs if abs(_medio(u) - _medio(s)) < 1.6 * al and all(num(w[2]) is not None for w in u['l'])}
    if sacar:
        q['mano'] = list(q.get('mano') or ()) + [r for r in rs if id(r) in sacar]
        q['bs'] = [x for x in ([r for r in b if id(r) not in sacar] for b in q['bs']) if x]
    return len(sacar)


def manuscrito(q, P, X=None, ver=False):
    """Lo anotado a mano en el margen de una fotocopia («ave + distinción freudiana», «40800» al costado): se saca. Es lo que queda afuera del borde parejo
    del texto, donde no hay nada más escrito, y se leyó con dudas o no es una palabra; un número, una viñeta o un rótulo impreso se queda."""
    rs = [r for b in q['bs'] for r in b]
    if len(rs) < 12 or not all(r.get('l') for r in rs):
        return []
    al = _alto(rs)
    for r in rs:                                                 # «+ distinción», en una sola palabra: el garabato va aparte
        for k in range(min(3, len(r['l']) - 1)):
            w = r['l'][k]
            m = re.match(r'^([+|*~=_\\/<>^·.,-]{1,2}) (\w.*)$', w[2])
            if m:
                x = w[0] + (w[1] - w[0]) * (len(m[1]) + 1) / len(w[2])
                if r.get('mg') and len(r['mg'][0]) == len(r['l']):
                    r['mg'] = [list(v[:k + 1]) + list(v[k:]) for v in r['mg']]
                r['l'][k:k + 1] = [(w[0], x - 1, m[1], True, *w[4:]), (x, w[1], m[2], *w[3:])]
                r['t'] = ' '.join(w[2] for w in r['l'])
                break
    largos = sorted((r for r in rs if len(r['l']) >= 5), key=_medio)
    if len(largos) < 8:
        return []
    limpia = lambda w: re.sub(r'^\W+|\W+$', '', w[2])
    existe = lambda w: (lambda t: len(t) > 1 and (P.conocida(t) or bool(X) and (X.es(t) or t in X.nombres)) or t.lower() in ('a', 'y', 'o', 'e'))(limpia(w))
    buena = lambda w: not w[3] and existe(w)
    visto, sacar = [], set()

    def borde(r, lado):
        """Dónde empieza (o termina) el texto a esa altura: lo que dicen los renglones largos de arriba y de abajo."""
        v = [s for s in largos if s is not r and min(s['x1'], r['x1']) - max(s['x0'], r['x0']) > -6 * al]
        v.sort(key=lambda s: abs(_medio(s) - _medio(r)))
        v = v[:12]
        if len(v) < 7:
            return None
        xs = sorted(s[lado] for s in v)
        b = xs[len(xs) // 2] if lado == 'x0' else xs[int(.7 * len(xs))]
        return b if sum(abs(x - b) < .5 * al for x in xs) >= (.5 if lado == 'x0' else .6) * len(xs) else None

    def hay_texto(x, izquierda):
        """¿Hay algo impreso más allá del borde, en otros renglones?"""
        n = 0
        for r in rs:
            w = next((w for w in (r['l'] if izquierda else reversed(r['l'])) if any(ch.isalnum() for ch in w[2])), None)
            if w and len(limpia(w)) > 1 and buena(w) and (w[1] < x + .2 * al if izquierda else w[0] > x + .25 * al):
                n += 1
        return n > max(2, .05 * len(rs))
    puntas = [(r, r['l'][0]) for r in rs if len(r['l']) > 2 and re.fullmatch(r'[>»<«¤¢°*·.]{1,2}', r['l'][0][2])]
    for r, w in puntas:                                          # «> No ser capaz…», «< Totalmente…»: la viñeta de una lista
        if sum(abs(x[0] - w[0]) < .8 * al for _, x in puntas) >= 3 and not ver:
            r['l'][0] = (w[0], w[1], '•', *w[3:])
            r['t'] = ' '.join(x[2] for x in r['l'])
    rotulo = [w for r in rs for w in r['l'][:1] if ETIQUETA.match(w[2])]
    cuenta = {int(m[1]) for r in rs for w in r['l'][:2] for m in [re.match(r'\(?(\d{1,3})[.,)]', w[2])] if m}

    def en_serie(w):
        """Un número, una letra o una viñeta que tiene otros iguales abajo o arriba."""
        if not ETIQUETA.match(w[2]):
            return False
        m = re.match(r'\(?(\d{1,3})[.,)]', w[2])
        return sum(abs(z[0] - w[0]) < .8 * al for z in rotulo) >= 2 or bool(m) and (int(m[1]) - 1 in cuenta or int(m[1]) + 1 in cuenta)
    lleno, antes = {}, None
    ys = sorted(_medio(r) for r in largos)
    for r in rs:
        l, previo, antes = r['l'], antes, r
        if (_medio(r) < ys[0] - .5 * al or _medio(r) > ys[-1] - .5 * al) and (r.get('tam') or 0) > 1.45 * al and len(l) > 1 and sum(w[3] for w in l) >= .5 * len(l) and sum(not buena(w) for w in l) >= .6 * len(l) and sum(not existe(w) for w in l) >= 2:
            visto.append(('grande', r['t']))                     # lo que se anotó arriba o abajo de la hoja
            sacar.add(id(r))
            continue
        if len(l) <= 2 and (r.get('tam') or 9) < .6 * al and all(w[3] for w in l) and not re.search(r'\d', r['t']) and (_medio(r) < ys[0] - al or _medio(r) > ys[-1] + al):
            visto.append(('chico', r['t']))                      # una guarda o una franja de adorno, leída como letras
            sacar.add(id(r))
            continue
        if re.search(r'\.indd\s+\d+\s*$', r['t']):             # la marca del archivo de la imprenta
            visto.append(('fila', r['t']))
            sacar.add(id(r))
            continue
        for izquierda in (True, False):
            b = borde(r, 'x0' if izquierda else 'x1')
            if b is None:
                continue
            k = 0
            orden = l if izquierda else l[::-1]
            while k < len(l) and (orden[k][1] < b + .2 * al if izquierda else orden[k][0] > b + .25 * al):
                k += 1
            if not k:
                continue
            v = orden[:k] if izquierda else orden[:k][::-1]
            if k > 5 or k == 1 and ETIQUETA.match(v[0][2]) and (not v[0][3] or en_serie(v[0]) or re.search(r'\w[.)]$', v[0][2]) and len(l) == 1) or any(len(limpia(w)) > 3 and buena(w) for w in v) or not (any(w[3] for w in v) or not any(buena(w) for w in v)) or \
                    re.fullmatch(r"\d+,\d+|['’]s|\d{1,2}[ªº°]", v[-1][2]):
                continue
            larga = any(len(re.sub(rf'[^{LETRA}]', '', w[2])) >= 4 for w in v)
            if any(notas.VOLADA.search(w[2]) for w in v):         # el número de una nota
                continue
            basura = (any(not existe(w) for w in v) or len(v) > 1 and all(w[3] for w in v)) and not larga      # una palabra entera solo se saca si está separada del texto
            clave = (round(b / al), izquierda)
            if clave not in lleno:
                lleno[clave] = hay_texto(b, izquierda)
            if lleno[clave]:
                continue
            if k == len(l):                                      # un renglón entero en el margen
                if (r['x1'] < b - .1 * al if izquierda else r['x0'] > b + .4 * al) and sum(not buena(w) for w in v) >= .6 * k and any(w[3] for w in v):
                    visto.append(('fila', r['t']))
                    sacar.add(id(r))
                break
            if izquierda:
                sigue = orden[k]
                if sigue[0] < b - .9 * al or len(l) - k < 2 or en_serie(v[0]) or not basura and sigue[0] - v[-1][1] < .9 * al:
                    continue
                if re.match(r'^[A-Z]\.,?', sigue[2]) and re.match(r'^[A-ZÁÉÍÓÚÑÄÖÜ]', v[-1][2]) or v[-1][2].endswith(',') and re.match(r'\d', sigue[2]) or re.match(r'(?:19|20)\d\d\b|Copyright', sigue[2]):
                    continue                                     # «Lidz, T.», «3, 4, 5 y 6», «© 1965»
                if sigue[0] > b + .6 * al and not re.match(r'^\W*[A-ZÁÉÍÓÚÑ]', sigue[2]):      # el texto no empieza en el borde: lo de la izquierda es parte del renglón
                    continue
                if previo and previo['t'].endswith('-'):         # es lo que falta de la palabra cortada en el renglón de arriba
                    m = re.search(rf'([{LETRA}]+)-$', previo['t'])
                    if m and P.conocida(m[1] + limpia(v[0])):
                        continue
                visto.append(('izquierda', ' '.join(w[2] for w in v) + ' ‖ ' + ' '.join(w[2] for w in l[k:k + 6])))
                if not ver:
                    _sacar_palabras(r, range(k, len(l)))
            else:
                if re.search(rf'[{LETRA}]-$', v[-1][2]) or len(l) - k < 2 or not basura and v[0][0] - orden[k][1] < 1.2 * al:
                    continue
                visto.append(('derecha', ' '.join(w[2] for w in l[max(0, len(l) - k - 5):len(l) - k]) + ' ‖ ' + ' '.join(w[2] for w in v)))
                if not ver:
                    _sacar_palabras(r, range(len(l) - k))
            l = r['l']
    if sacar and not ver:
        q['mano'] = list(q.get('mano') or ()) + [r for r in rs if id(r) in sacar]
        q['bs'] = [x for x in ([r for r in b if id(r) not in sacar] for b in q['bs']) if x]
    return visto


def separadas(rs):
    """Dos palabras que una lectura devolvió como una sola («* Es», «( como»): cada una por su lado, repartido el ancho por las letras."""
    n = 0
    for r in rs:
        if not any(' ' in w[2].strip() for w in r['l']):
            continue
        l, deja = [], []
        for k, w in enumerate(r['l']):
            ps = w[2].split()
            if len(ps) == 2 and re.fullmatch(r'[–—-]', ps[0]) and re.fullmatch(r'\d{1,3}(?:[.,]\d+)+', ps[1]) and len(r['l']) == 1:      # «— 6.530», en la celda de un cuadro: un número negativo
                ps = [ps[0] + ps[1]]
                w = tuple(w[:2]) + (ps[0],) + tuple(w[3:])
                n += 1
            if len(ps) < 2:
                l.append(w)
                deja.append(k)
                continue
            tot, x = sum(map(len, ps)) + .6 * (len(ps) - 1), w[0]
            for p in ps:
                an = (w[1] - w[0]) * len(p) / tot
                l.append((x, x + an, p) + tuple(w[3:]))
                deja.append(k)
                x += an + .6 * (w[1] - w[0]) / tot
            n += 1
        for c in ('mg',):
            if r.get(c) and all(len(x) == len(r['l']) for x in r[c]):
                r[c] = [[x[k] for k in deja] for x in r[c]]
            else:
                r.pop(c, None)
        if r.get('mi') and len(r['mi']) == len(r['l']):
            r['mi'] = [r['mi'][k] for k in deja]
        r['l'] = l
        r['t'] = ' '.join(w[2] for w in l)
    return n


def hoja(q, X=None, castellano=True, cuantas=None):
    """Todo lo de arriba, menos los rótulos del margen, que se sacan cuando ya se sabe si la hoja tiene columnas o cuadros."""
    rs = [r for b in q['bs'] for r in b]
    if not rs or not all(r.get('l') for r in rs):
        return
    if basura(q['bs'], X):
        rs = [r for b in q['bs'] for r in b]
    separadas(rs)
    llaves_de_cita(rs)
    al = _alto(rs)
    if calles(q['bs'], al):
        rs = [r for b in q['bs'] for r in b]
    tildes(rs, al)
    creditos(rs)
    vinetas_en_medio(rs, al)
    vinetas_por_lugar(rs, al)
    if puntos_leidos(q['bs'], al) + items(q['bs'], al):
        rs = [r for b in q['bs'] for r in b]
    if anios(q['bs'], al) + numeros_de_nota(q['bs'], al):
        rs = [r for b in q['bs'] for r in b]
    letras_de_nota(rs, al)
    al_pie(rs, al)
    if opciones(q, al):
        rs = [r for b in q['bs'] for r in b]
    vinetas(rs, al)
    vinetas_de_mas(rs, al)
    vinetas_perdidas(rs, al)
    la_letra_a(rs, al)
    filas_de_numeros(q['bs'], al)
    cortos(q['bs'], al)
    media_hoja_oscura(rs, al)
    negritas(rs, al)
    negrita_de_un_renglon(q['bs'])
    etiquetas(rs)
    negrita_de_cuadro(rs, q.get('rayas'))
    tomos(rs)
    if cuantas:
        rayas(rs, cuantas)
    if castellano and X:
        comas(rs, X, al)


def repetidos(q):
    """Un pedazo de renglón leído dos veces, solo y adentro del renglón entero («D N A» y «TD D N A TA», en el mismo lugar): queda el entero."""
    rs = sorted((r for b in q['bs'] for r in b if r.get('l')), key=_medio)
    dice = lambda w: w[2].strip('.,;:|').lower()
    sacar = set()
    for i, r in enumerate(rs):
        al, n = max(1.0, r['y1'] - r['y0']), len(r['l'])
        for k in range(max(0, i - 14), min(len(rs), i + 15)):
            s = rs[k]
            if k == i or id(s) in sacar or len(s['l']) < n or len(s['l']) == n and k > i or abs(_medio(s) - _medio(r)) > .55 * max(al, s['y1'] - s['y0']):
                continue
            if all(any(dice(w) == dice(v) and min(w[1], v[1]) - max(w[0], v[0]) > .5 * max(.1, min(w[1] - w[0], v[1] - v[0])) for v in s['l']) for w in r['l']):
                sacar.add(id(r))
                break
    if sacar:
        _sin(q['bs'], sacar)
        q['bs'] = [b for b in q['bs'] if b]
    return len(sacar)


NO_CIERRA_ETIQUETA = re.compile(r'(?:^|\s)(?:de|del|la|el|los|las|lo|y|e|o|u|en|al|a|por|con|para|que|se|un|una|su|sus|sobre|entre|como|sin|desde|hasta|según)$|[a-záéíóúñ]-$', re.I)


def etiquetas_de_figura(q):
    """En un esquema hay carteles uno al lado del otro: «Equipo de» | «Desvíos del», y abajo «Tierra» | «Vuelo». Leídos de lado a lado dan «Equipo de Desvíos del Tierra
    Vuelo». Cada cartel se lee entero, de arriba abajo, si así las palabras se siguen mejor que de costado."""
    todos = [r for b in q['bs'] for r in b]
    rs = [r for r in todos if r.get('l') and not tablas.CARACTER.search(r['t'])]
    if len(rs) < 3:
        return 0
    al = _alto(rs)
    W = max(r['x1'] for r in rs) - min(r['x0'] for r in rs)
    ps = [dict(p, de=id(r)) for r in rs for p in consenso.tramos([r])]
    filas = []
    for p in sorted(ps, key=_medio):
        if filas and _medio(p) - filas[-1][0] < .5 * al and all(min(p['x1'], k['x1']) - max(p['x0'], k['x0']) < .3 * min(p['x1'] - p['x0'], k['x1'] - k['x0']) for k in filas[-1][1]):
            filas[-1][1].append(p)
        else:
            filas.append((_medio(p), [p]))
    filas = [sorted(f, key=lambda p: p['x0']) for _, f in filas]
    corta = lambda p: p['x1'] - p['x0'] < .42 * W and len(p['l']) <= 7
    varias = [len(f) > 1 and all(map(corta, f)) and all(b['x0'] - a['x1'] > 1.5 * al for a, b in zip(f, f[1:])) for f in filas]
    regiones, i = [], 0
    while i < len(filas):
        if not varias[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(filas) and all(p['x1'] - p['x0'] < .5 * W for p in filas[j + 1]) and min(map(_medio, filas[j + 1])) - max(map(_medio, filas[j])) < 5 * al and not any(b['x0'] - a['x1'] < 1.5 * al for a, b in zip(filas[j + 1], filas[j + 1][1:])):
            j += 1
        while i > (regiones[-1][1] + 1 if regiones else 0) and all(map(corta, filas[i - 1])) and min(map(_medio, filas[i])) - max(map(_medio, filas[i - 1])) < 3 * al:
            i -= 1
        regiones.append((i, j))
        i = j + 1
    hechas = 0
    minus = lambda t: bool(re.match(r'^[(«“"]?[a-záéíóúüñ]', t))
    for i, j in regiones:
        zona = [p for f in filas[i:j + 1] for p in f]
        if j - i < 1 or sum(varias[i:j + 1]) < 1 or len(zona) < 4:
            continue
        padre, hijo = {}, {}
        for b in sorted(zona, key=_medio):
            ops = []
            for a in zona:
                h = b['y0'] - a['y1']
                if a is b or id(a) in hijo or not .5 * al < _medio(b) - _medio(a) < 1.75 * al or h > .8 * al:
                    continue
                junto = min(a['x1'], b['x1']) - max(a['x0'], b['x0'])
                centro = abs((a['x0'] + a['x1']) / 2 - (b['x0'] + b['x1']) / 2)
                if junto > .5 * min(a['x1'] - a['x0'], b['x1'] - b['x0']) and (centro < 1.3 * al or abs(a['x0'] - b['x0']) < .7 * al):
                    ops.append((min(centro, abs(a['x0'] - b['x0'])), id(a), a))
            if ops:
                a = min(ops, key=lambda o: o[:2])[2]
                padre[id(b)], hijo[id(a)] = a, b
        baja = sum(bool(NO_CIERRA_ETIQUETA.search(padre[id(b)]['t'])) or minus(b['t']) and not re.search(r'[.:;]$', padre[id(b)]['t']) for b in zona if id(b) in padre)
        cruza = sum(minus(b['t']) and id(b) not in padre or bool(NO_CIERRA_ETIQUETA.search(a['t'])) and id(a) not in hijo for f in filas[i:j + 1] for a, b in zip(f, f[1:]))
        if baja < 2 or baja <= 2 * cruza:
            continue
        grupos = []
        for p in zona:
            if id(p) not in padre:
                g = [p]
                while id(g[-1]) in hijo:
                    g.append(hijo[id(g[-1])])
                grupos.append(g)
        fila_de = {id(p): k for k, f in enumerate(filas) for p in f}
        grupos.sort(key=lambda g: (fila_de[id(g[0])], g[0]['x0']))
        if [id(p) for g in grupos for p in g] == [id(p) for p in zona] and len({p['de'] for p in zona}) == len(zona):
            continue                                             # ya venía así
        mios = {p['de'] for p in zona}
        for g in grupos:
            for k, p in enumerate(g):
                p.pop('de')
                p.update(b=('cartel', hechas, id(g[0])), id=None)
                p['sigue' if k else 'abre'] = True
            g[-1]['cierra'] = True
        out, puesto = [], False
        for b in q['bs']:
            act = []
            for r in b:
                if id(r) in mios:
                    if act:
                        out.append(act)
                        act = []
                    if not puesto:
                        out += grupos
                        puesto = True
                else:
                    act.append(r)
            if act:
                out.append(act)
        q['bs'] = out
        hechas += 1
    return hechas


def numeros_de_indice(q):
    rs = [r for b in q['bs'] for r in b if r.get('l')]
    return indice(q['bs'], _alto(rs)) if len(rs) > 3 else 0


def rotulos(q):
    """Saca de la hoja los rótulos del margen: [[renglón, …], …]."""
    rs = [r for b in q['bs'] for r in b]
    if q.get('tab') or not rs or not all(r.get('l') for r in rs):
        return []
    indice(q['bs'], _alto(rs))
    q['bs'], fuera = al_margen(q['bs'], _alto(rs))
    return fuera


# ---------------------------------------------------------------- con todo el texto a la vista
def comillas(ps):
    """Si el texto usa comillas curvas, las que quedaron rectas también lo son: «“algo somático"», «"hacer con”»."""
    todo = ' '.join(x['t'] for x in ps)
    rectas, curvas = todo.count('"'), todo.count('“') + todo.count('”')
    if not rectas or not curvas:
        return 0
    if curvas < max(4, .3 * (rectas + curvas)):                  # casi todas son rectas: las pocas curvas se leyeron mal
        if rectas >= 8:
            for x in ps:
                x['t'] = re.sub('[“”]', '"', x['t'])
        return 0
    n = 0
    for x in ps:
        t = x['t']
        if '"' not in t:
            continue
        out, abiertas = [], 0
        for i, ch in enumerate(t):
            if ch == '“':
                abiertas += 1
            elif ch == '”':
                abiertas = max(0, abiertas - 1)
            elif ch == '"':
                a, z = t[i - 1] if i else ' ', t[i + 1] if i + 1 < len(t) else ' '
                if (a.isspace() or a in '([{—–¿¡«‘/*') and not z.isspace() and not (abiertas and z in '.,;:)'):
                    ch = '“'
                elif z.isspace() or z in '.,;:)]}»?!—–*’' or notas.VOLADA.match(z):
                    ch = '”'
                else:
                    ch = '”' if abiertas else '“'
                if re.match(r'\d', a) and not abiertas:             # «5' 30"», pulgadas
                    ch = '"'
                abiertas = abiertas + 1 if ch == '“' else max(0, abiertas - 1) if ch == '”' else abiertas
                n += 1
            out.append(ch)
        x['t'] = ''.join(out)
    return n


CITA_CON_TITULO = re.compile(r'^(?:[^\W\d_][^“”]{2,160}?)(?:\((?:1[5-9]|20)\d\d[a-z]?\)[.,:;]?|(?<=[\w.)]):|(?<=[A-Z]\.),) (?=[«\'‘*¨^"]?[A-ZÁÉÍÓÚÑ¿¡])')


def comilla_perdida(ps):
    """«Nunnally, J.: The reliability of… analysis”, en…»: se ve el cierre y no la apertura. Va delante del título; si en su lugar se leyó otra
    cosa («*The…», «'La…»), se cambia."""
    n = 0
    for x in ps:
        t = x['t']
        if '”' not in t or len(t) > 900:
            continue
        ab, j = 0, None
        for i, ch in enumerate(t):
            if ch == '“':
                ab += 1
            elif ch == '”':
                if not ab:
                    j = i
                    break
                ab -= 1
        if j is None or t.count('”') != t.count('“') + 1:
            continue
        desde = t.rfind('”', 0, j) + 1
        m = None
        for m in re.finditer(r"(?<![^\s(\[])[\"*'‘¨^´`](?=[A-ZÁÉÍÓÚÑ¿¡a-záéíóúñ]{2})", t[desde:j]):
            break
        if m:
            k = desde + m.start()
            nuevo = t[:k] + '“' + t[k + 1:]
        else:
            m = CITA_CON_TITULO.match(t) if not desde else None
            if not m or m.end() >= j - 6:
                continue
            k = m.end()
            nuevo = t[:k] + '“' + t[k:]
        i = len(t[:k].split())                                   # la palabra que cambia
        pal = nuevo.split()
        if x.get('it'):
            if len(x['it']) != len(t.split()) or len(pal) != len(x['it']):
                continue
            x['it'] = list(x['it'])
            x['it'][i] = (pal[i],) + tuple(x['it'][i][1:])
        x['t'] = nuevo
        n += 1
    return n


def subrayados_ajenos(ps):
    """En una fotocopia, la raya debajo de unas palabras en medio de un párrafo es de quien la estudió. Se saca, salvo que el texto subraye sus títulos."""
    def tramos(it):
        k = 0
        while k < len(it):
            if int(it[k][1]) & 2:
                e = k
                while e + 1 < len(it) and int(it[e + 1][1]) & 2:
                    e += 1
                yield k, e
                k = e
            k += 1
    suyos, medio = 0, []
    for x in ps:
        it = x.get('it') or []
        for k, e in tramos(it):
            dice = ' '.join(w[0] for w in it[k:e + 1])
            if k <= 1 or e - k + 1 >= .8 * len(it) or x.get('al'):
                suyos += e - k + 1 >= .8 * len(it) or len(dice) >= 6
            elif re.search(r'https?:|www\.|@|\w\.\w{2,4}/|^\W*\d+\W*$', dice):
                continue
            else:
                medio.append((x, k, e, dice))
    n = 0
    for x, k, e, dice in medio:
        if suyos >= 3 and suyos >= .25 * len(medio) and len(cursiva.nuc(dice)) >= 6:
            continue
        x['it'] = list(x['it'])
        for i in range(k, e + 1):
            x['it'][i] = (x['it'][i][0], int(x['it'][i][1]) & ~2) + tuple(x['it'][i][2:])
        n += 1
    return n


PARECIDAS = ({'E', 'F'}, {'I', '1', 'L'}, {'O', '0', 'Q'})
DE_AUTOR = re.compile(r"([A-ZÁÉÍÓÚÑ][\w’'-]+), ([A-Z01])([.,])(?=[\s,&)])")


def iniciales(ps):
    """«Fariña, E, Carballal, A.» cuando más arriba está «Fariña, F.»: el punto y el palito de abajo se perdieron. Y «Loinaz, 1. (2011)» es una I."""
    bien, n = collections.Counter(), 0
    for x in ps:
        for m in DE_AUTOR.finditer(x['t']):
            if m[3] == '.' and m[2].isalpha():
                bien[m[1], m[2]] += 1

    def cambio(m):
        nonlocal n
        if m[3] == '.' and m[2].isalpha():
            return m.group()
        otras = [(k, i) for (ap, i), k in bien.items() if ap == m[1] and i != m[2] and any({i, m[2]} <= g for g in PARECIDAS)]
        if m[2].isalpha() and not otras:
            return m.group()
        if not m[2].isalpha() and not otras and m[3] != '.':
            return m.group()
        n += 1
        i = max(otras)[1] if otras else {'1': 'I', '0': 'O'}[m[2]]
        return f'{m[1]}, {i}.' + (',' if m[3] == ',' else '')
    for x in ps:
        if re.search(r'\b(?:1[89]|20)\d\d', x['t']):
            x['t'] = DE_AUTOR.sub(cambio, x['t'])
    return n
