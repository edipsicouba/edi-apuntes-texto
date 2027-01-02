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
ABRE = re.compile(rf'^[{CIFRA}]{{1,3}}(?=\s*(?:[—–-]\s?)?[^\Wa-záéíóúüñàèìòùâêîôûç\d_]|\s*[«"“¿¡(\[])')   # abre una nota: sigue una mayúscula
ABRE_MIN = re.compile(rf'^[{CIFRA}]{{1,3}}\s+[a-záéíóúüñ]')    # o una minúscula, si antes terminó la oración


def propio(t):
    """«12» → los mismos números, como cifras voladas; las comas de «2,8» quedan."""
    return ''.join(chr(CERO + (10 if c == '*' else int(c))) if c == '*' or c.isdigit() else c for c in t)


def visible(t):
    return t.translate(VISIBLE)


def numero(t):
    """Las cifras voladas de un texto, como número común («12»)."""
    return ''.join('*' if ord(c) == CERO + 10 else str(ord(c) - CERO) for c in t if CERO <= ord(c) <= CERO + 10)


# ---------------------------------------------------------------- en la imagen
def buscar(t, base, alto):
    """t: tira gris de un renglón enderezado; base: fila de la línea de base; alto: el de una mayúscula, en píxeles. Devuelve
    [(x0, x1, y0, y1, abre el renglón, tiene un signo después, las cifras, los que siguen)]; los que siguen, en «², ⁸,»: ([(signo, caja de cada
    número)], si queda una coma al final, caja de todo), o None."""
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
            if x >= q[0] + q[2] and y > q[1] + .6 * q[3] and y + h > q[1] + q[3] + .05 * alto and q[3] >= .4 * alto:      # la coma, pegada al número
                continue
            if x - (q[0] + q[2]) <= 2 and max(y, q[1]) - min(y + h, q[1] + q[3]) <= 3 and max(x + w, q[0] + q[2]) - q[0] <= .8 * alto:
                q[4] += s
                q[2], q[3] = max(x + w, q[0] + q[2]) - q[0], max(y + h, q[1] + q[3]) - min(y, q[1])
                q[1] = min(y, q[1])
                break
        else:
            alta.append(list(p))
    piezas = sorted([tuple(p) for p in alta] + [p for p in piezas if p[1] + p[3] > tope])
    piezas = [p for p in piezas if p[4] >= 6 and p[3] >= 3 and not (p[1] <= 1 and p[1] + p[3] <= base - .95 * alto)]      # restos del renglón de arriba, no
    if not piezas:
        return []
    def volada(p):
        x, y, w, h, s = p
        return (y + h <= base - .27 * alto and .4 * alto <= h <= .92 * alto and .07 * alto <= w <= .85 * alto and y <= base - .72 * alto and
                s >= .16 * w * h and not tinta[y + h + 1:int(base + .1 * alto), x + 1:max(x + 2, x + w - 1)].mean() > .06)
    def entre(p):                                                # la coma o el guion, también levantados, entre dos números: «², ⁸», «³⁻⁵»
        x, y, w, h, s = p
        if .2 * alto <= w <= .6 * alto and h <= .2 * alto and w > 1.5 * h and base - .85 * alto <= y + h / 2 <= base - .35 * alto:
            return '-'
        return ',' if w <= .34 * alto and h <= .48 * alto and y >= base - .8 * alto and base - .62 * alto <= y + h <= base - .08 * alto else ''
    caja = lambda g: (min(p[0] for p in g), max(p[0] + p[2] for p in g), min(p[1] for p in g), max(p[1] + p[3] for p in g))
    puntos = [q for q in piezas if q[3] <= .3 * alto and q[2] <= .34 * alto and abs(q[1] + q[3] - base) <= .13 * alto]
    def sin_punto(p):                                            # el de un «?» en cursiva queda abajo, corrido: no es un 2
        x, y, w, h, s = p
        return not any(q[1] >= y + h and min(x + w, q[0] + q[2]) - max(x, q[0]) >= .5 * q[2] and q[0] + q[2] / 2 < x + .75 * w for q in puntos)
    v, out, i = [volada(p) and sin_punto(p) for p in piezas], [], 0
    # el que está apenas levantado, chico, entre letras que sí apoyan: «lado¹¹», «ellas."¹²»
    for a, p in enumerate(piezas):
        x, y, w, h, s = p
        if v[a] or a < 2 or x - max(q[0] + q[2] for q in piezas[:a]) > .6 * alto or not (base - .27 * alto < y + h <= base - .12 * alto and .5 * alto <= h <= .76 * alto and .1 * alto <= w <= .7 * alto and y <= base - .78 * alto and s >= .2 * w * h):
            continue
        apoyo = sorted(q[1] + q[3] for q in piezas[max(0, a - 6):a] + piezas[a + 1:a + 7] if q[3] >= .5 * alto and not v[piezas.index(q)] and abs(q[1] + q[3] - base) < .3 * alto)
        if len(apoyo) >= 3 and apoyo[len(apoyo) // 2] - (y + h) >= .14 * alto and not tinta[y + h + 1:int(base + .1 * alto), x + 1:max(x + 2, x + w - 1)].mean() > .06:
            v[a] = 2 if sin_punto(p) else False
    k = 1                                                        # el numerito que abre una nota suele estar apenas levantado, y a veces roto: «² Cf. Ernest Jones»
    while k < len(piezas) and piezas[k][0] - caja(piezas[:k])[1] < .2 * alto:
        k += 1
    x0, x1, y0, y1 = caja([p for p in piezas[:k] if p[3] >= .16 * alto or p[2] >= .25 * alto] or piezas[:k])
    if k < len(piezas) and not any(v[:k]) and x0 < 3 * alto and .08 * alto < x1 - x0 < 1.3 * alto and .45 * alto <= y1 - y0 <= .84 * alto and \
            base - 1.3 * alto <= y0 <= base - .62 * alto and y1 <= base - .06 * alto and .22 * alto <= piezas[k][0] - x1 <= 2.5 * alto:
        out.append((x0, x1, y0, y1, True, False, [(x0, x1)], None))
        i = k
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
        x0, x1, y0, y1 = caja(g)
        sigue, cola, fin, k = [], False, x1, j + 1
        while k < len(piezas) and entre(piezas[k]) and piezas[k][0] - fin < .34 * alto:
            s, a = entre(piezas[k]), k + 1
            if a < len(piezas) and v[a] and piezas[a][0] - (piezas[k][0] + piezas[k][2]) < .75 * alto:
                b = a
                while b + 1 < len(piezas) and v[b + 1] and piezas[b + 1][0] - (piezas[b][0] + piezas[b][2]) < .3 * alto and b - a < 2:
                    b += 1
                sigue.append((s, caja(piezas[a:b + 1])))
                fin, k = sigue[-1][1][1], b + 1
                continue
            cola = s == ','
            fin, k = (piezas[k][0] + piezas[k][2], k + 1) if cola else (fin, k)
            break
        if sigue or cola:
            izq = [x0 - (p[0] + p[2]) for p in piezas[:i] if p[0] + p[2] / 2 < x0]
            der = [p[0] - fin for p in piezas[k:] if p[0] + p[2] / 2 > fin]
            if izq and min(izq) < .55 * alto and (not der or min(der) > .24 * alto):
                todo = [(x0, x1, y0, y1)] + [q for _, q in sigue]
                out.append((x0, x1, y0, y1, False, False, [], (sigue, cola, (x0, fin, min(q[2] for q in todo), max([q[3] for q in todo] + ([piezas[k - 1][1] + piezas[k - 1][3]] if cola else []))))))
                i = k
                continue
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
        out.append((x0, x1, y0, y1, bool(abre), signo, [(p[0], p[0] + p[2]) for p in g], None))
    return out


def bajito(m, base, alto):
    """¿Apenas levantado? (Solo vale si se lee sin dudas.)"""
    return m[3] > base - .27 * alto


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
            while j + 1 < len(r['l']) and (not re.search(r'\w', r['l'][j + 1][2]) or r['l'][j + 1][2].strip('.,;') == m['t']) and r['l'][j + 1][0] > m['x0'] - .2 * m['al'] and r['l'][j + 1][1] < m['x1'] + .2 * m['al']:
                del r['l'][j + 1]                                # lo que quedó del número tapado: «años¹⁵ - y»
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
        if a is not None and b is not None and b - a == 2 and v[i] != a + 1 and '*' not in ns[i]:      # un «*» es otra serie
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


PARECE = {'1': "1lIi!'’|t", '0': '0oOQ°º', '2': '2zZ?”', '3': '3s?°$', '4': '4aA', '5': '5sS$', '6': '6bG', '7': '7?/Y', '8': '8B&g', '9': '9gq?°º'}
MAL_ABRE = re.compile(r"^(?:[•*°ºª?!’‘'\"“”´`.,:;·»«|~^—–-]{1,2}|[oOeElIitsS0-9]{1,2}[.)]?)\s?(?=[«“\"(\[¿¡{]*[A-ZÁÉÍÓÚÑ])")


def _abre(q):
    m = ABRE.match(q['t']) or ABRE_MIN.match(q['t'])
    n = numero(re.match(f'^[{CIFRA}]*', q['t']).group()) if m else ''
    return int(n) if n.isdigit() else None


FIN_ = re.compile(r'[.:;?!…][»”")\]]*$')


def al_pie(ps):
    """Los números de las notas al pie que se perdieron o se leyeron mal: «• En el número 1 de la revista…», justo antes de «¹⁰ Paul Éluard…», es la ⁹; un
    «distintas.2» con un «2 No hay duda…» al pie son la llamada y su nota; y si el texto llama a la ¹² y abajo hay un párrafo en letra chica sin número, es esa.
    ps: los párrafos de una hoja."""
    txt = [q for q in ps if not q.get('tabla') and len(q['t']) > 3]
    if len(txt) < 2:
        return 0
    v = sorted((q['c'], len(q['t'])) for q in txt)
    tot, ac, cuerpo = sum(n for _, n in v), 0, v[-1][0]
    for c_, n in v:
        ac += n
        if ac >= .5 * tot:
            cuerpo = c_
            break
    n, abren = 0, {}
    for k, q in enumerate(ps):
        m = re.match(f'^(\\d{{1,2}})([{CIFRA}]{{1,3}})(?=\\s)', q['t'])
        if m and numero(m.group(2)).startswith(m.group(1)):      # «5⁵⁰ Este concepto…»
            q['t'] = q['t'][m.end(1):]
    for k, q in enumerate(ps):
        s = _abre(q)
        if s is not None and k:
            abren.setdefault(s, k)
    # la llamada y la nota, las dos como números comunes
    for k in range(1, len(ps)):
        q = ps[k]
        m = re.match(r'^(\d{1,3})[.)]?\s+(?=[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ])', q['t'])
        if not m or q.get('tabla') or q['c'] > .95 * cuerpo or int(m.group(1)) in abren or k < .3 * len(ps):
            continue
        s = m.group(1)
        lug = [(x, y) for x in ps[:k] if not x.get('tabla') for y in re.finditer(rf'(?<=[a-záéíóúñü»”"’)\]])([.,;:]?){s}(?=[\s.,;:)»]|$)', x['t'])]
        ya = [1 for x in ps[:k] for y in re.finditer(f'[{CIFRA}]{{1,3}}', x['t']) if numero(y.group()) == s]
        if len(lug) == 1 and not ya:
            x, y = lug[0]
            x['t'] = x['t'][:y.end(1)] + propio(s) + x['t'][y.end():]
            q['t'] = propio(s) + ' ' + q['t'][m.end():]
            abren[int(s)] = k
            n += 1
    # el comienzo de una nota, leído como otra cosa
    llama = []
    for k, q in enumerate(ps):
        if not q.get('tabla'):
            llama += [int(numero(m.group())) for m in re.finditer(f'[{CIFRA}]{{1,3}}', q['t']) if numero(m.group()).isdigit() and not (m.start() == 0 and _abre(q) is not None)]
    for s, k in sorted(abren.items()):
        a = ps[k - 1] if k else None
        m = a and not a.get('tabla') and _abre(a) is None and MAL_ABRE.match(a['t'])
        if m and k > 1 and s > 1 and s - 1 not in abren and abs(a['c'] - ps[k]['c']) < .1 * ps[k]['c'] and (s - 1 in llama or a['c'] < .95 * cuerpo):
            a['t'] = propio(str(s - 1)) + ' ' + a['t'][m.end():]
            abren[s - 1] = k - 1
            n += 1
    for s, k in sorted(abren.items()):                           # «³¹ Aquí, por supuesto…» / «La expresión “conocimiento de receta”…» / «³³ El término…»: la ³²
        if s + 2 in abren and s + 1 not in abren and abren[s + 2] == k + 2:
            q = ps[k + 1]
            if not q.get('tabla') and not q.get('mar') and re.match(r'^[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ]', q['t']) and abs(q['c'] - ps[k]['c']) < .1 * ps[k]['c']:
                q['t'] = propio(str(s + 1)) + ' ' + q['t']
                abren[s + 1] = k + 1
                n += 1
    # el número de la nota mal leído: «18 Véase…» justo después de la ¹⁵, cuando el texto llama a la ¹⁶
    for s in [s for s in dict.fromkeys(llama) if s not in abren and s - 1 in abren]:
        for j in range(abren[s - 1] + 1, len(ps)):
            q = ps[j]
            m = re.match(rf'^(\d{{1,3}}|[{CIFRA}]{{1,3}})[.)]?\s*(?=[«“"(\[¿¡{{]*[A-ZÁÉÍÓÚÑ])', q['t'])
            x = (m.group(1) if m.group(1)[0].isdigit() else numero(m.group(1))) if m else ''
            if m and x.isdigit() and int(x) + 1 in abren and int(x) > s and abren[int(x) + 1] > j:
                break                                            # «⁵¹ …», «⁵² …»: está bien leído; la que falta es otra
            if m and x.isdigit() and int(x) != s and int(x) not in llama and q['c'] < .95 * cuerpo and not q.get('tabla'):
                abren.pop(int(x), None)
                q['t'] = propio(str(s)) + ' ' + q['t'][m.end():]
                abren[s] = j
                n += 1
                break
            if _abre(q) is not None:
                break
    # una llamada sin nota, y al pie un párrafo en letra más chica, sin número, donde tendría que estar
    for s in [s for s in dict.fromkeys(llama) if s not in abren and not any(re.match(rf'^{s}[.)]\s', q['t']) for q in ps)]:
        donde = max(k for k, q in enumerate(ps) if propio(str(s)) in q['t'])
        antes, desp = max((k for x, k in abren.items() if x < s), default=donde), min((k for x, k in abren.items() if x > s), default=len(ps))
        can = [k for k in range(max(antes, donde) + 1, desp) if ps[k]['c'] < .93 * cuerpo and not ps[k].get('tabla') and not ps[k].get('mar') and len(ps[k]['t']) > 25 and re.match(r'^[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ]', ps[k]['t'])]
        chicas = [k for k in range(donde + 1, desp) if ps[k]['c'] < .93 * cuerpo and not ps[k].get('tabla')]
        if not (chicas and re.match(r'^[a-záéíóúñ]', ps[chicas[0]]['t'])):      # si al pie sigue una nota de la hoja anterior, no se sabe cuál de sus párrafos abre la otra
            can = [k for k in can if k == can[0] or ps[k - 1]['c'] >= .93 * cuerpo]
        sobra = [x for x in dict.fromkeys(llama) if x not in abren and x != s]
        if len(can) == 1 and not sobra and (can[0] == antes + 1 or ps[can[0] - 1]['c'] >= .93 * cuerpo or can[0] == desp - 1):
            ps[can[0]]['t'] = propio(str(s)) + ' ' + ps[can[0]]['t']
            abren[s] = can[0]
            n += 1
    # «Los datos* que se recogieron…» y al pie «Es importante aclarar que…», en letra más chica y sin su asterisco
    est = f'[*{propio("*")}]'
    lug = [k for k, q in enumerate(ps) if not q.get('tabla') for m in re.finditer(rf'(?<=[a-záéíóúñü»”"’)\]]){est}(?=[\s.,;:)»”]|$)', q['t'])]
    if len(lug) == 1 and not any(re.match(rf'^\W{{0,2}}{est}', q['t']) for q in ps):
        can = [k for k in range(lug[0] + 1, len(ps)) if ps[k]['c'] < .93 * cuerpo and not ps[k].get('tabla') and not ps[k].get('mar') and not ps[k].get('tit') and len(ps[k]['t']) > 25 and _abre(ps[k]) is None
               and re.match(r'^[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]* [a-záéíóúñ]', ps[k]['t']) and not re.match(r'^(?:Cuadro|Tabla|Figura|Fuente|Gráfico|Nota)\b', ps[k]['t'])]
        if len(can) == 1 and (ps[can[0]].get('ren') or 1) >= 1 and FIN_.search(ps[can[0]]['t']):
            ps[can[0]]['t'] = propio('*') + ' ' + ps[can[0]]['t']
            n += 1
    return n


def por_texto(hojas_):
    """La numeración de las notas al pie, con todo el texto a la vista: entre la 2 de la hoja anterior y la 4 de la que sigue está la 3, aunque se haya leído
    «2 En mi ensayo…». hojas_: [párrafos de cada hoja]. Devuelve cuántas corrigió; en esas hojas se vuelve a buscar la llamada."""
    L = []
    for i, ps in enumerate(hojas_):
        txt = [q for q in ps if not q.get('tabla') and len(q['t']) > 3]
        if len(txt) < 2:
            continue
        cuerpo = max(txt, key=lambda q: len(q['t']))['c'] if len(txt) < 4 else sorted(q['c'] for q in txt for _ in range(1 + len(q['t']) // 80))[sum(1 + len(q['t']) // 80 for q in txt) // 2]
        for k, q in enumerate(ps):
            if q.get('tabla') or not k:
                continue
            s = _abre(q)
            m = re.match(r'^(\d{1,3})[.)]?\s+(?=[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ])', q['t']) if s is None and q['c'] < .95 * cuerpo and k > .3 * len(ps) else None
            if s is not None or m:
                L.append([i, q, s if s is not None else int(m.group(1)), m])
    n, cambio = 0, set()
    for a, x, b in zip(L, L[1:], L[2:]):
        if b[2] - a[2] == 2 and x[2] != a[2] + 1 and b[0] - a[0] <= 6:
            x[2] = a[2] + 1
            q = x[1]
            q['t'] = propio(str(x[2])) + ' ' + (q['t'][x[3].end():] if x[3] else re.sub(f'^[{CIFRA}]{{1,3}}\\s*', '', q['t']))
            cambio.add(x[0])
            n += 1
    if sum(x[3] is None for x in L) >= 3:                        # «7 [Nota agregada en 1930:]» entre la ⁶ y la ⁸: en este texto los números van volados
        for k, x in enumerate(L):
            if x[3] is None or not x[1]['t'].startswith(x[3].group(1)):
                continue
            a, b = L[k - 1] if k else None, L[k + 1] if k + 1 < len(L) else None
            if a and a[3] is None and a[2] == x[2] - 1 and x[0] - a[0] <= 4 or b and b[3] is None and b[2] == x[2] + 1 and b[0] - x[0] <= 4 or \
                    a and b and a[3] is None and b[3] is None and 0 < x[2] - a[2] <= 3 and 0 < b[2] - x[2] <= 3 and x[0] - a[0] <= 4 and b[0] - x[0] <= 4:
                x[1]['t'] = propio(str(x[2])) + ' ' + x[1]['t'][x[3].end():]
                x[3] = None
                cambio.add(x[0])
                n += 1
    for i in cambio:
        completar(hojas_[i])
    return n


def _planas(ps):
    """Las notas al pie numeradas con cifras comunes («23. Se retoma esta cuestión…»): {posición del párrafo: número}. Tienen que ir en letra más chica, al final y de una en una."""
    txt = [q for q in ps if not q.get('tabla') and len(q['t']) > 3]
    if len(txt) < 3:
        return {}
    v = sorted((q['c'], len(q['t'])) for q in txt)
    tot, ac, cuerpo = sum(n for _, n in v), 0, v[-1][0]
    for c_, n in v:
        ac += n
        if ac >= .5 * tot:
            cuerpo = c_
            break
    out = {}
    for k, q in enumerate(ps):
        m = re.match(r'^(\d{1,3})[.)]\s+(?=[«“"(\[¿¡{]*[A-ZÁÉÍÓÚÑ])', q['t'])
        if m and k > .3 * len(ps) and not q.get('tabla') and q['c'] < .95 * cuerpo:
            out[k] = int(m.group(1))
    ns = list(out.values())
    return out if ns and all(b == a + 1 for a, b in zip(ns, ns[1:])) else {}


def _queda(q, m):
    """La comilla que cierra una cita abierta en la hoja anterior («…hasta el momento» / «en que encontraron […] de todos los males”⁶») no se saca."""
    return '”' if m.group(2)[:1] == '”' and q.get('viene') and not re.search('[“”]', q['t'][:m.start(2)]) else ''


def completar(ps):
    """ps: párrafos de una página ([{'t', …}]). Una nota al pie sin llamada en el texto: si entre las dos vecinas hay una sola
    palabra que termina en un signo que no cierra nada, ahí estaba. Devuelve cuántas repuso."""
    pie = [int(numero(m.group())) for q in ps for m in [ABRE.match(q['t'])] if m and numero(m.group()).isdigit()]
    hasta_ = next((k for k, q in enumerate(ps) if ABRE.match(q['t'])), len(ps))
    if not pie:
        planas = _planas(ps)
        hasta_ = min(planas, default=0)
        arriba = {int(numero(m.group())) for q in ps[:hasta_] for m in re.finditer(f'[{CIFRA}]{{1,3}}', q['t']) if numero(m.group()).isdigit()}
        pie = list(planas.values()) if arriba & set(planas.values()) else []
    if not pie:
        return 0
    ps = ps[:hasta_]
    n = 0
    lug = {}
    for i, q in enumerate(ps):
        if ABRE.match(q['t']):
            break
        for m in re.finditer(f'[{CIFRA}]{{1,3}}', q['t']):
            x = numero(m.group())
            if x.isdigit():
                lug.setdefault(int(x), (i, m.start()))
    faltan, corrida = [s for s in dict.fromkeys(pie) if s not in lug], []
    for s in faltan:                                             # «…que todo ser” … de influencia”»: dos seguidas que faltan y dos lugares, en ese orden
        if corrida and s == corrida[-1][-1] + 1:
            corrida[-1].append(s)
        else:
            corrida.append([s])
    for v in corrida:
        if len(v) < 2 or v[0] - 1 not in lug and v[-1] + 1 not in lug:
            continue
        desde = max((x for k, x in lug.items() if k < v[0]), default=(0, -1))
        hasta = min((x for k, x in lug.items() if k > v[-1]), default=(10 ** 6, 0))
        cand = [(i, m) for i, q in enumerate(ps) for m in SOBRA.finditer(q['t']) if desde < (i, m.start()) < hasta and _suelto(q['t'], m)]
        if len(cand) == len(v) and v[0] - 1 in lug and v[-1] + 1 in lug:
            for s, (i, m) in reversed(list(zip(v, cand))):
                ps[i]['t'] = ps[i]['t'][:m.start(2)] + _queda(ps[i], m) + propio(str(s)) + ps[i]['t'][m.end(2):]
                n += 1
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
        if not cand and lug:                                     # «funciones motoras 7. El complejo», «a los que dio lugar,® algo que»
            comun = re.compile(rf'(?<=[a-záéíóúñü»”)])([.,;:]?)( ?{s}[*?’°º]{{0,2}}|[®©@°ºª*])(?=[.,;:)]*(?:\s|$))')
            for i, q in enumerate(ps):
                if ABRE.match(q['t']):
                    break
                for m in comun.finditer(q['t']):
                    if desde < (i, m.start()) < hasta and not (m.group(2)[:1] == ' ' and re.search(r'(?:n[º°]|núm\.?|p?p\.|págs?\.|cap\.|fig\.|tabla|cuadro|figura|capítulo|parte|libro|tomo|vol\.|unidad|siglo|de|los|las|en|a|y|al)$', q['t'][:m.start(1)], re.I)):
                        cand.append((i, m))
        if not cand and s > 9:                                   # «Éluard,io que hubo de recoger»: la ¹⁰
            mal = re.compile(r'(?<=[^\W\d_][.,;:»”")])()(' + ''.join(f'[{re.escape(PARECE[d])}]' for d in str(s)) + r')(?=[\s.,;:)»]|$)')
            for i, q in enumerate(ps):
                if ABRE.match(q['t']):
                    break
                cand += [(i, m) for m in mal.finditer(q['t']) if desde < (i, m.start()) < hasta]
        if len(cand) == 1:
            i, m = cand[0]
            t = ps[i]['t']
            punto = '.' if m.group(2)[:1] in '?!' and re.search(r'[a-záéíóúñ]$', t[:m.start(2)]) and re.match(r'\s*$|\s+[«“"(\[¿¡]*[A-ZÁÉÍÓÚÑ]', t[m.end(2):]) else ''      # «infancia.³» leído «infancia?»
            ps[i]['t'] = t[:m.start(2)] + _queda(ps[i], m) + punto + propio(str(s)) + t[m.end(2):]
            n += 1
    return n
