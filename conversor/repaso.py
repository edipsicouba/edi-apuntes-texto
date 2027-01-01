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

from . import consenso, cursiva, notas, red, simbolos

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
            elif re.search(r'\w', q['t']) and q['x1'] - q['x0'] < .6 * W:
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
    dudosos, sacadas = [], 0
    for k, e in tramos:
        (i, j), (i2, j2) = P[k][:2], P[e][:2]
        l, l2 = rs[i]['l'], rs[i2]['l']
        antes = l[j - 1][2] if j else (rs[i - 1]['t'] if i and abs(_medio(rs[i]) - _medio(rs[i - 1])) < 2.2 * al else '')
        empieza = not antes or bool(FIN.search(antes)) or not re.search(r'\w{2}', antes) or j == 0 and rs[i]['x0'] > rs[i - 1]['x0'] + .8 * al
        sigue = l2[j2 + 1][2] if j2 + 1 < len(l2) else ''
        termina = bool(re.search(r'[.:;)»”…—–-]$', l2[j2][2])) and not re.search(rf'[{LETRA}]-$', l2[j2][2]) or bool(re.match(r'^[—–(-]', sigue)) or not sigue and j == 0 and (
            i2 + 1 >= len(rs) or not re.match(r'^[a-záéíóúüñ]', rs[i2 + 1]['t']))
        if empieza and termina:
            continue
        v = np.arange(k, e + 1)
        v = v[ok[v]]
        if not len(v):
            continue
        medio = float(np.average(S[v] - base, weights=N[v]))
        campo = []
        for a in v:                                              # lo que tiene arriba y abajo, en el mismo lugar del renglón
            c = ok & (np.abs(X - X[a]) < 4.5 * al) & (np.abs(Y - Y[a]) < 7.5 * al) & (np.abs(Y - Y[a]) > .6 * al)
            campo.append(centro(c, .45) - base if N[c].sum() > 14 else 0.0)
        limpio = float(np.average(S[v] - base - np.array(campo), weights=N[v]))
        if limpio < max(.1, .55 * medio):
            dudosos.append((k, e))
    if len(dudosos) >= 3:                                        # una hoja así: las que quedan sueltas en medio de una oración, tampoco
        pass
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


# ---------------------------------------------------------------- puntos y comas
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
            elif k + 1 < len(rs) and rs[k + 1].get('l') and rs[k + 1]['b'] == r['b'] and .4 * al < _medio(rs[k + 1]) - _medio(r) < 2.4 * al and r['x1'] > rs[k + 1]['x0'] + .6 * (rs[k + 1]['x1'] - rs[k + 1]['x0']):
                s = rs[k + 1]['l'][0][2]
            else:
                continue
            a, b = cursiva.nuc(t).lower(), cursiva.nuc(s)
            if re.match(r'^\w{1,3}[.)\]]', s) or len(a) < 4 or a in consenso.ABREV or not a.isalpha() or not re.match(r'^[a-záéíóúüñ]', s) or not b.isalpha() or b != b.lower():
                continue
            if X.z.get(a, 0) < 3 or not X.existe(a) or not (b in 'yoeua' or len(b) > 1 and X.z.get(b, 0) >= 3.4):
                continue
            _poner(r, j, t[:-1] + ',')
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


def hoja(q, X=None, castellano=True, cuantas=None):
    """Todo lo de arriba, menos los rótulos del margen, que se sacan cuando ya se sabe si la hoja tiene columnas o cuadros."""
    rs = [r for b in q['bs'] for r in b]
    if not rs or not all(r.get('l') for r in rs):
        return
    al = _alto(rs)
    al_pie(rs, al)
    vinetas(rs, al)
    negritas(rs, al)
    if cuantas:
        rayas(rs, cuantas)
    if castellano and X:
        comas(rs, X, al)


def rotulos(q):
    """Saca de la hoja los rótulos del margen: [[renglón, …], …]."""
    rs = [r for b in q['bs'] for r in b]
    if q.get('tab') or not rs or not all(r.get('l') for r in rs):
        return []
    q['bs'], fuera = al_margen(q['bs'], _alto(rs))
    return fuera
