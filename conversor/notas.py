"""Llamadas de nota (31/12/2026): el numerito volado que va pegado a una palabra («siglo XVIII³») o que abre una nota al pie.

Tesseract y la red lo leen como un signo cualquiera («siglo XVII?», «Sorrentinos»), y en los PDF digitales queda pegado a la
palabra («siglo XVIII3»). Acá se lo busca por su lugar (chico y levantado de la línea de base), se lo lee aparte, agrandado y
sabiendo que es un número, y se lo borra de la imagen para que la palabra se lea limpia. Mientras se trabaja el texto, cada
cifra volada es un carácter propio que nadie toma por letra ni por número; al final se escribe como «³»."""
import re

import numpy as np

CERO = 0xE000
CIFRA = '\ue000-\ue00a'                                    # diez cifras y el asterisco
VISIBLE = {CERO + i: c for i, c in enumerate('⁰¹²³⁴⁵⁶⁷⁸⁹*')}
VOLADA = re.compile(f'[{CIFRA}]')
PALABRA = re.compile(r'^([^\w]*)(.*?)([^\w]*)$', re.S)
ABRE = re.compile(rf'^[{CIFRA}]{{1,3}}(?=\s*[^\Wa-záéíóúüñàèìòùâêîôûç\d_]|\s*[«"“¿¡(\[])')   # abre una nota: sigue una mayúscula
ABRE_MIN = re.compile(rf'^[{CIFRA}]{{1,3}}\s+[a-záéíóúüñ]')    # o una minúscula, si antes terminó la oración


def propio(t):
    """«12» → los mismos números, como cifras voladas."""
    return ''.join(chr(CERO + (10 if c == '*' else int(c))) for c in t)


def visible(t):
    return t.translate(VISIBLE)


def numero(t):
    """Las cifras voladas de un texto, como número común («12»)."""
    return ''.join('*' if ord(c) == CERO + 10 else str(ord(c) - CERO) for c in t if CERO <= ord(c) <= CERO + 10)


# ---------------------------------------------------------------- en la imagen
def buscar(t, base, alto):
    """t: tira gris de un renglón enderezado; base: fila de la línea de base; alto: el de una mayúscula, en píxeles. Devuelve
    [(x0, x1, y0, y1, abre el renglón, tiene un signo después, las cifras)]."""
    import cv2
    um, _ = cv2.threshold(t, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tinta = (t < um).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(tinta, connectivity=8)
    piezas = sorted((int(x), int(y), int(w), int(h), int(s)) for x, y, w, h, s in st[1:] if s >= 3)
    # una cifra rota en pedacitos se junta antes de mirarla (solo entre lo que está levantado)
    tope, alta = base - .27 * alto, []
    for p in [p for p in piezas if p[1] + p[3] <= tope]:
        x, y, w, h, s = p
        for q in alta[-3:][::-1]:
            if x - (q[0] + q[2]) <= 2 and max(y, q[1]) - min(y + h, q[1] + q[3]) <= 3 and max(x + w, q[0] + q[2]) - q[0] <= .8 * alto:
                q[4] += s
                q[2], q[3] = max(x + w, q[0] + q[2]) - q[0], max(y + h, q[1] + q[3]) - min(y, q[1])
                q[1] = min(y, q[1])
                break
        else:
            alta.append(list(p))
    piezas = sorted([tuple(p) for p in alta] + [p for p in piezas if p[1] + p[3] > tope])
    piezas = [p for p in piezas if p[4] >= 6 and p[3] >= 3]
    if not piezas:
        return []
    def volada(p):
        x, y, w, h, s = p
        return (y + h <= base - .27 * alto and .4 * alto <= h <= .92 * alto and .07 * alto <= w <= .85 * alto and y <= base - .72 * alto and
                s >= .16 * w * h and not tinta[y + h + 1:int(base + .1 * alto), x + 1:max(x + 2, x + w - 1)].mean() > .06)
    v, out, i = [volada(p) for p in piezas], [], 0
    while i < len(piezas):
        if not v[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(piezas) and v[j + 1] and piezas[j + 1][0] - (piezas[j][0] + piezas[j][2]) < .44 * alto and j - i < 2:
            j += 1
        while i < j and piezas[i][3] < .74 * max(p[3] for p in piezas[i:j + 1]):   # una comilla antes del número
            i += 1
        g = piezas[i:j + 1]
        x0, x1 = g[0][0], max(p[0] + p[2] for p in g)
        y0, y1 = min(p[1] for p in g), max(p[1] + p[3] for p in g)
        otras = [p for k, p in enumerate(piezas) if not i <= k <= j]
        izq = [x0 - (p[0] + p[2]) for p in otras if p[0] + p[2] / 2 < x0]
        der = sorted((p[0] - x1, p) for p in otras if p[0] + p[2] / 2 > x1)
        i = j + 1
        pega = izq and min(izq) < .55 * alto
        abre = not izq or min(izq) > 2.2 * alto and x0 < 3 * alto
        signo = bool(der) and der[0][0] < .3 * alto and der[0][1][1] > base - .42 * alto and der[0][1][3] < .62 * alto and der[0][1][2] < .4 * alto
        if signo:
            resto = der[1:]
            suelta = not resto or resto[0][0] > .3 * alto
        else:
            suelta = not der or der[0][0] > (.2 if abre else .24) * alto
        if not suelta or not (pega or abre and der and der[0][0] < 2.5 * alto):
            continue
        out.append((x0, x1, y0, y1, bool(abre), signo, [(p[0], p[0] + p[2]) for p in g]))
    return out


def recorte(t, m, base, alto, copias=3):
    """El numerito, agrandado al tamaño de una mayúscula y repetido, para que la red lo lea."""
    import cv2
    x0, x1, y0, y1 = m[:4]
    b = int(np.percentile(t, 92))
    r = t[max(0, y0 - 1):y1 + 1, max(0, x0 - 2):x1 + 2]
    e = alto / max(1, y1 - y0)
    r = cv2.resize(r, (max(4, round(r.shape[1] * e)), max(8, round(r.shape[0] * e))), interpolation=cv2.INTER_CUBIC)
    hueco = int(.62 * alto)
    W = hueco * (copias + 1) + r.shape[1] * copias
    s = np.full((t.shape[0], W), b, np.uint8)
    y = max(0, int(round(base)) - r.shape[0] + 1)
    r = r[:s.shape[0] - y]
    for c in range(copias):
        x = hueco * (c + 1) + r.shape[1] * c
        s[y:y + r.shape[0], x:x + r.shape[1]] = r
    return s


def borrar(t, m, aire=1):
    """Tapa el numerito con el color del papel que lo rodea (cambia la imagen)."""
    x0, x1, y0, y1 = (int(v) for v in m[:4])
    y0, y1, x0, x1 = max(0, y0 - aire), min(t.shape[0], y1 + aire), max(0, x0 - aire), min(t.shape[1], x1 + aire)
    if y1 > y0 and x1 > x0:
        z = t[max(0, y0 - 3 * aire):y1 + 3 * aire, max(0, x0 - 3 * aire):x1 + 3 * aire]
        t[y0:y1, x0:x1] = int(np.percentile(z, 85))


# ---------------------------------------------------------------- en el texto
def poner(rs, marcas, altura):
    """Pone cada llamada en su palabra. «rs»: renglones con «l» (lo que dice: [(x0, x1, texto)]); «altura(r, x)»: a qué altura
    de la hoja pasa el medio del renglón en ese lugar. Devuelve cuántas puso."""
    n = 0
    for m in sorted(marcas, key=lambda m: m['x0']):
        mejor = None
        for r in rs:
            if not r.get('l') or not r['x0'] - 3 * m['al'] < m['x0'] < r['x1'] + 3 * m['al']:
                continue
            d = abs(altura(r, m['x0']) + .38 * m['al'] - m['y'])
            if d < .8 * m['al'] and (mejor is None or d < mejor[0]):
                mejor = (d, r)
        if not mejor:
            continue
        r = mejor[1]
        c = propio(m['t'])
        if m['abre']:
            x0, x1, t, *k = r['l'][0]
            if x0 < m['x0'] - m['al']:
                continue
            r['l'][0] = (x0, x1, c + ' ' + t, *k)
        else:
            j = min(range(len(r['l'])), key=lambda j: (abs(r['l'][j][1] - m['x0']) if r['l'][j][0] < m['x0'] else 9e9))
            x0, x1, t, *k = r['l'][j]
            if x0 >= m['x0'] or abs(x1 - m['x0']) > 1.6 * m['al']:
                continue
            u, v = PALABRA.match(t), PALABRA.match(m.get('ant') or '')
            if u and v and u.group(2) and u.group(2) == v.group(2) and len(u.group(3)) > len(v.group(3)):
                t = u.group(1) + u.group(2) + v.group(3)         # lo que sobra es un resto del numerito
            s = re.search(r'[.,;:)\]]$', t) if m['signo'] else None
            r['l'][j] = (x0, x1, t[:s.start()] + c + t[s.start():] if s else t + c, *k)
        r['t'] = ' '.join(x[2] for x in r['l'])
        n += 1
    return n


def limpiar(ws, marcas):
    """Le saca a una lectura hecha sobre la imagen sin tapar (la capa vieja) lo que leyó en el lugar de cada llamada."""
    for m in marcas:
        x0, y0, x1, y1 = m['caja']
        for w in ws:
            if not (w[1] - .4 * m['al'] < (y0 + y1) / 2 < w[3] and w[0] < x1 and w[2] > x0 + .3 * (x1 - x0)):
                continue
            if m['abre']:
                if w[0] > x0 - .5 * m['al'] and w[2] < x1 + .6 * m['al']:
                    w[4] = ''
            elif w[2] < x1 + 1.2 * m['al']:
                w[4] = re.sub(r"(?<=[^\W\d_])([»”\").,;:]*)[\d*°ºª?!'’´`\"”“^~$&%#@§]{1,3}([.,;:)]?)$", r'\1\2', w[4])
    return [w for w in ws if w[4]]


def corregir(ns):
    """Las llamadas van de a una: la que rompe la serie entre dos vecinas que sí la siguen se leyó mal. ns: textos («7») en
    orden; devuelve la lista corregida."""
    v = [int(x) if x.isdigit() else None for x in ns]
    for i in range(1, len(v) - 1):
        a, b = v[i - 1], v[i + 1]
        if a is not None and b is not None and b - a == 2 and v[i] != a + 1:
            v[i] = a + 1
    return [str(b) if b is not None else a for a, b in zip(ns, v)]


SOBRA = re.compile(r'(?<=[^\W\d_])([»)]?)([”"’\'`´?!*°ºª&$§]{1,2})(?=[\s.,;:)»]|$)')
ABREN = {'”': '“"„', '"': '"“', '’': '‘', "'": "'‘", '`': '`', '´': '´', '?': '¿', '!': '¡'}


def _suelto(t, m):
    """¿El signo que cierra una palabra no cierra nada? («argumentaciones”» sin comillas que abran.)"""
    s, antes = m.group(2)[0], t[:m.start(2)]
    if s not in ABREN:
        return True
    if s in '?!':
        return antes.rfind(ABREN[s]) <= antes.rfind(s)
    if s in '"\'':                                               # la misma para abrir y cerrar: si van pares, esta sobra
        return sum(antes.count(x) for x in ABREN[s]) % 2 == 0 and not any(x in antes[-60:] for x in '“‘')
    return max(antes.rfind(x) for x in ABREN[s]) <= max(antes.rfind(s), antes.rfind('"') if antes.count('"') % 2 == 0 else -1)


def completar(ps):
    """ps: párrafos de una página ([{'t', …}]). Una nota al pie sin llamada en el texto: si entre las dos vecinas hay una sola
    palabra que termina en un signo que no cierra nada, ahí estaba. Devuelve cuántas repuso."""
    pie = [int(numero(m.group())) for q in ps for m in [ABRE.match(q['t'])] if m and numero(m.group()).isdigit()]
    if not pie:
        return 0
    n = 0
    for s in pie:
        lug = {}
        for i, q in enumerate(ps):
            if ABRE.match(q['t']):
                break
            for m in re.finditer(f'[{CIFRA}]{{1,3}}', q['t']):
                x = numero(m.group())
                if x.isdigit():
                    lug.setdefault(int(x), (i, m.start()))
        if s in lug or not lug and len(pie) > 1:
            continue
        desde = max((v for k, v in lug.items() if k < s), default=(0, -1))
        hasta = min((v for k, v in lug.items() if k > s), default=(10 ** 6, 0))
        cand = []
        for i, q in enumerate(ps):
            if ABRE.match(q['t']):
                break
            cand += [(i, m) for m in SOBRA.finditer(q['t']) if desde < (i, m.start()) < hasta and _suelto(q['t'], m)]
        if len(cand) == 1:
            i, m = cand[0]
            t = ps[i]['t']
            ps[i]['t'] = t[:m.start(2)] + propio(str(s)) + t[m.end(2):]
            n += 1
    return n
