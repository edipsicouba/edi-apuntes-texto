"""Hojas armadas con recuadros (1/1/2027): esquemas, globos, cuadros de texto de Word o de una presentación.

El PDF guarda primero el texto corrido y después el de cada recuadro, en el orden en que se dibujaron: el título puede quedar después de lo que
titula. Acá cada recuadro es una unidad y las unidades se ordenan por el lugar que ocupan en la hoja. Solo se toca una hoja si el orden que trae
tiene saltos hacia arriba (algo que está más arriba, en la misma columna, y que viene después)."""


def recuadros(p):
    """Los recuadros y los globos dibujados en la hoja: [(x0, y0, x1, y1)]."""
    W, H = p.rect.width, p.rect.height
    out = []
    try:
        if len(p.read_contents() or b'') > 3e6:
            return []
        for d in p.get_cdrawings():
            x0, y0, x1, y1 = d['rect']
            an, al = x1 - x0, y1 - y0
            if an < 30 or al < 11 or an > .97 * W or al > .85 * H or an * al > .7 * W * H:
                continue
            if any(_parecidos((x0, y0, x1, y1), o) for o in out):
                continue
            out.append((x0, y0, x1, y1))
            if len(out) > 400:
                return []
    except Exception:
        return []
    return out


def _parecidos(a, b):
    """Uno es la sombra, el relleno o el borde del otro."""
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i > .75 * u


def unidades(p, bs, mas=()):
    """La hoja en unidades, en el orden del PDF: [dict(x0, y0, x1, y1, c=(número de recuadro o None), b=[bloque, …])]."""
    rs = recuadros(p)
    rs += [r for r in mas if not any(_parecidos(r, o) for o in rs)]
    adentro = lambda l, r: r[0] - 2 < l['bbox'][0] and l['bbox'][2] < r[2] + 2 and r[1] < (l['bbox'][1] + l['bbox'][3]) / 2 < r[3]
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    ls = [l for b in bs for l in b['lines'] if any(s['text'].strip() for s in l['spans'])]
    de = {}
    for l in ls:
        v = [i for i, r in enumerate(rs) if adentro(l, r)]
        de[id(l)] = min(v, key=lambda i: area(rs[i])) if v else None
    # un sombreado que tapa solo una parte de un bloque de texto no es un recuadro
    malos = set()
    for b in bs:
        k = [de.get(id(l)) for l in b['lines'] if id(l) in de]
        for i in set(k) - {None}:
            otros = [l for l in b['lines'] if id(l) in de and de[id(l)] != i]
            r = rs[i]
            if any(min(l['bbox'][2], r[2]) - max(l['bbox'][0], r[0]) > .6 * (l['bbox'][2] - l['bbox'][0]) and min(abs(l['bbox'][1] - r[3]), abs(r[1] - l['bbox'][3])) < 3 for l in otros) and r[3] - r[1] < 60:
                malos.add(i)
    for l in ls:                                                 # ni el que tapa un renglón de un párrafo que sigue afuera, pegado y en el mismo margen
        for m in ls:
            i, al = de[id(l)], l['bbox'][3] - l['bbox'][1]
            if i is not None and i != de[id(m)] and i not in malos and rs[i][3] - rs[i][1] < 60 and abs(l['bbox'][0] - m['bbox'][0]) < 1 and abs(abs(l['spans'][0]['origin'][1] - m['spans'][0]['origin'][1]) / max(1, l['spans'][0]['size']) - 1.35) < .45 and \
                    min(l['bbox'][2], m['bbox'][2]) - max(l['bbox'][0], m['bbox'][0]) > .8 * min(l['bbox'][2] - l['bbox'][0], m['bbox'][2] - m['bbox'][0]) and abs(l['spans'][0]['size'] - m['spans'][0]['size']) < .6 and not (rs[i][1] < l['bbox'][1] - .5 * al and rs[i][3] > l['bbox'][3] + .5 * al):
                malos.add(i)
    # el que tiene otros adentro es un marco: lo suyo va suelto
    usados = {i for i in de.values() if i is not None} - malos
    marcos = {i for i in usados for j in usados if i != j and rs[i][0] - 2 < rs[j][0] and rs[j][2] < rs[i][2] + 2 and rs[i][1] - 2 < rs[j][1] and rs[j][3] < rs[i][3] + 2}
    for k, i in de.items():
        if i in malos or i in marcos:
            de[k] = None
    us, caja = [], {}
    for b in bs:
        act, ant = None, None
        for l in b['lines']:
            if id(l) not in de:                                  # un renglón en blanco
                continue
            i, q = de[id(l)], l['bbox']
            if i is not None:
                if i not in caja:
                    caja[i] = dict(zip(('x0', 'y0', 'x1', 'y1'), rs[i]), c=i, b=[])
                    us.append(caja[i])
                u = caja[i]
                if u['b'] and u['b'][-1].get('de') == id(b):
                    u['b'][-1]['lines'].append(l)
                else:
                    u['b'].append(dict(b, lines=[l], de=id(b)))
                act = None
                continue
            z = max(4.0, q[3] - q[1])
            if act is None or ant is not None and (q[1] - ant[3] > 2.2 * z or q[3] < ant[1] or q[0] > act['x1'] + 2.2 * z or q[2] < act['x0'] - 2.2 * z):
                act = dict(x0=q[0], y0=q[1], x1=q[2], y1=q[3], c=None, b=[dict(b, lines=[])])
                us.append(act)
            act['b'][0]['lines'].append(l)
            act['x0'], act['y0'], act['x1'], act['y1'] = min(act['x0'], q[0]), min(act['y0'], q[1]), max(act['x1'], q[2]), max(act['y1'], q[3])
            ant = q
    return us


def saltos(us):
    """Cuántas veces viene después algo que está más arriba, en la misma columna."""
    n = 0
    for i, u in enumerate(us):
        for v in us[i + 1:]:
            if v['y1'] < u['y0'] + 3 and min(u['x1'], v['x1']) - max(u['x0'], v['x0']) > .5 * min(u['x1'] - u['x0'], v['x1'] - v['x0']):
                n += 1
    return n


def ordenar(us):
    """De arriba abajo y de izquierda a derecha, cortando la hoja por sus blancos."""
    if len(us) < 2:
        return list(us)
    mejor = {}
    for a, b in (('y0', 'y1'), ('x0', 'x1')):
        v = sorted(us, key=lambda u: (u[a], u[b]))
        fin = v[0][b]
        for i in range(1, len(v)):
            g = v[i][a] - fin
            if g > -1.5 and (a not in mejor or g > mejor[a][0]):
                mejor[a] = (g, v[:i], v[i:])
            fin = max(fin, v[i][b])
    h, v = mejor.get('y0'), mejor.get('x0')
    c = h if h and (h[0] >= max(14, .9 * v[0] if v else 0) or not v or v[0] < 6) else v or h
    if not c:
        return sorted(us, key=lambda u: (round(u['y0'] / 4), u['x0']))
    return ordenar(c[1]) + ordenar(c[2])


def _tablas_en_su_lugar(us, bs, costado):
    """Una hoja sin recuadros: el texto queda en el orden que trae y solo se mueven las tablas que el PDF guardó antes o después de su lugar."""
    es = lambda u: any(0x100400 <= ord(s['text'][:1] or ' ') <= 0x1007ff for b in u['b'] for l in b['lines'] for s in l['spans'])
    tablas = [u for u in us if es(u)]
    if not tablas:
        return bs + costado, False
    toca = lambda a, b: min(a['x1'], b['x1']) - max(a['x0'], b['x0']) > .3 * min(a['x1'] - a['x0'], b['x1'] - b['x0'])
    cambio = False
    for t in tablas:
        i = next(n for n, u in enumerate(us) if u is t)
        antes = [u for u in us[:i] if u is not t and toca(u, t) and u['y0'] > t['y1'] - 3]
        despues = [u for u in us[i + 1:] if toca(u, t) and u['y1'] < t['y0'] + 3]
        if not antes and not despues:
            continue
        resto = [u for u in us if u is not t]
        if despues:                                              # va después del último que tiene arriba
            n = max(n for n, u in enumerate(resto) if toca(u, t) and u['y1'] < t['y0'] + 3) + 1
        else:                                                    # o antes del primero que tiene abajo
            n = min(n for n, u in enumerate(resto) if toca(u, t) and u['y0'] > t['y1'] - 3)
        us, cambio = resto[:n] + [t] + resto[n:], True
    return ([b for u in us for b in u['b']] + costado, True) if cambio else (bs + costado, False)


def acomodar(p, bs, mas=()):
    """Los bloques de la hoja en el orden en que se leen, si el PDF los trae salteados: (bloques, ¿se cambió algo?)."""
    costado = [b for b in bs if b.get('costado')]
    bs = [b for b in bs if not b.get('costado')]
    if p.rotation or sum(len(b['lines']) for b in bs) < 4 or not all(l['dir'][0] > .99 for b in bs for l in b['lines']):
        return bs + costado, False
    us = unidades(p, bs, mas)
    hay = sum(1 for u in us if u['c'] is not None)
    if not hay:
        return _tablas_en_su_lugar(us, bs, costado)
    if not hay or len(us) < 3 or len(us) > 150:
        return bs + costado, False
    n = saltos(us)
    if not n:
        return bs + costado, False
    nu = ordenar(us)
    if saltos(nu) >= n:
        return bs + costado, False
    out = []
    for u in nu:
        for b in u['b']:
            if u['c'] is not None:
                for l in b['lines']:
                    l.setdefault('celda', ('recuadro', u['c']))
            out.append(b)
    return out + costado, True
