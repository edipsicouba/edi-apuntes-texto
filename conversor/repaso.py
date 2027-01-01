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
    num = [(r, q) for r, q in num if q and len(re.findall(rf'[{LETRA}]', q['t'])) >= 4 and not re.search(r'\d$', q['t'])]
    sacar = set()
    for r, q in num:                                             # los números terminan todos en el mismo lugar, y van creciendo
        col = [(a, b) for a, b in num if abs(a['x1'] - r['x1']) < .9 * al]
        v = [int(a['t']) for a, _ in sorted(col, key=lambda x: x[0]['y0'])]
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
PRUEBA = None                                                    # para mirar qué tramos se sacan


FICHA = re.compile(r"^(?:\W{0,2}\d{1,3}[.)\]-]*\s+)?(?:(?:de|del|de la|von|van|di|da) )?[A-ZÁÉÍÓÚÑ][\w'’-]{2,}[,.;:]?\s.{0,110}?\(?(?:1[89]|20)\d\d[a-z]?\b")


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
        if ruido and not (bien and (d['medio'] >= .34 or d['entero'] and d['medio'] >= .2 and d['n'] <= 14 and d['alta'])) or \
                not bien and (d['adentro'] or d['limpio'] < max(.1, .55 * d['medio']) or d['medio'] < (.3 if d['cae'] is None or d['cae'] < .75 else .17)) or \
                bien and (d['medio'] < .1 or d['adentro'] and d['medio'] < .25 and d['limpio'] < .15 or d['cae'] is not None and d['cae'] < .5 and d['medio'] < .3 or d['n'] > 60 and d['limpio'] < .1):
            dudosos.append((d['k'], d['e']))
    if PRUEBA is not None:
        PRUEBA.extend((rs, P, d, (d['k'], d['e']) in dudosos) for d in datos)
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


# ---------------------------------------------------------------- el párrafo ya armado
CORTITAS = {'dell': 'del', 'cl': 'el', 'cn': 'en', 'quc': 'que', 'cs': 'es', 'csa': 'esa', 'csc': 'ese', 'cse': 'ese', 'cste': 'este', 'csta': 'esta', 'cstá': 'está', 'csto': 'esto', 'cso': 'eso', 'dcl': 'del', 'dc': 'de', 'sc': 'se',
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
    if x == 'tic':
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


def parrafo(t, X, P, castellano=True):
    """Lo que solo se ve con la oración entera: palabras que quedaron en dos pedazos («repercu: tir», «la pobla ción»), confusiones de las palabras
    cortas («cl hombre»), puntos que eran comas o motas, y versalitas a medio leer («LEvINSON»)."""
    v = t.split(' ')
    if len(v) > 1:                                               # «|», un resto del borde
        v = [w for w in v if not re.fullmatch(r'[|¦]+', w)] or v
    limpia = lambda w: w.lower().strip('.,;:()«»“”"?¿!¡')
    for k, w in enumerate(v):
        if '≤' in w or '≥' in w:                                 # «≤www.sitio.org≥»
            v[k] = w = re.sub(r'^([^\w]*)≤(?=(?:https?:|www\.|[\w-]+(?:\.[\w-]+)+/))', r'\1<', re.sub(r'(?<=[\w/])≥([^\w]*)$', r'>\1', w)) if re.search(r'https?:|www\.|\.(?:com|org|net|gov|edu|html?)', w) else w
        elif w.endswith(('=', '=.', '=,', '=;', '=)')) and re.search(r'(?:https?:|www\.)\S*\.(?:html?|php|pdf|aspx?|com|org|net|edu|ar|es|uk|int)/?=[.,;)]*$', w):      # «www.sitio.com/a.html=.»
            v[k] = w = re.sub(r'=([.,;)]*)$', r'>\1', w if '<' in w else re.sub(r'(https?:|www\.)', r'<\1', w, count=1))
        elif k == 0 and len(v) < 16 and w in ('O', '0', 'Q', '@', '€', 'o', 'O.') and len(v) > 1 and re.match(r'(?:19|20)\d\d\b', v[1]):      # «O 2016 Hogrefe Publishing»
            v[k] = '©'
        elif w in ('PP.', '(PP.') and k + 1 < len(v) and re.match(r'\d', v[k + 1]) and t.upper() != t:
            v[k] = w.lower()
        elif w == '€' and k + 1 < len(v) and (re.match(r'(?:19|20)\d\d\b|by$|Copyright', v[k + 1]) or ' '.join(v[k + 1:k + 3]) in ('de esta', 'de la', 'de los', 'de las') and re.search(r'edici|traducc|editorial|herederos|autor', ' '.join(v[k + 1:k + 8]).lower())):
            v[k] = '©'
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
    return ' '.join(v)


def hoja(q, X=None, castellano=True, cuantas=None):
    """Todo lo de arriba, menos los rótulos del margen, que se sacan cuando ya se sabe si la hoja tiene columnas o cuadros."""
    rs = [r for b in q['bs'] for r in b]
    if not rs or not all(r.get('l') for r in rs):
        return
    al = _alto(rs)
    if puntos_leidos(q['bs'], al) + items(q['bs'], al):
        rs = [r for b in q['bs'] for r in b]
    al_pie(rs, al)
    vinetas(rs, al)
    cortos(q['bs'], al)
    negritas(rs, al)
    if cuantas:
        rayas(rs, cuantas)
    if castellano and X:
        comas(rs, X, al)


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
