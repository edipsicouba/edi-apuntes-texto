"""Lectura con una red neuronal de los renglones de una página escaneada (31/12/2026, modo «consenso»).

Es una lectura aparte de la de Tesseract, con PP-OCRv6 (redes neuronales abiertas, licencia Apache 2.0): una red chica
encuentra los renglones, cada uno se recorta de la imagen y se endereza, y la red mediana lo lee. Como los dos programas se
equivocan en cosas distintas, lo que leen igual está bien casi siempre, y lo que no coincide se vota (consenso.py).

Los modelos no están en el repositorio: el flujo los baja una vez, controla su sha256 y los deja en MODELOS_EDI."""
import collections
import os
import re
import threading
import unicodedata

import numpy as np

from . import notas, sentido

DIR = os.environ.get('MODELOS_EDI', '')
MODELO, DICC, BUSCADOR = 'v6m.onnx', 'v6_dicc.txt', 'v6s_det.onnx'
PAREJO = os.environ.get('PAREJO', '1') == '1'
MARGEN = 9                                               # segundo número del bloque de una nota al margen
ALTO = 48                                                # píxeles de alto con los que se entrenó el modelo
ESTIRA = float(os.environ.get('ESTIRA', '1.12'))          # cuánto se ensancha la tira: las letras angostas se leen mejor
SUBE, BAJA = 1.26, .56                                   # la tira va de 1,26 altos de mayúscula arriba de la línea de base a 0,56 abajo
ANCHAS = str.maketrans('，。、：；！？（）［］％－～＂＇／“”‘’', ',.,:;!?()[]%-~"\'/“”‘’')
OTRAS = re.compile(r'[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\u3040-\u30ff\U0001f000-\U0001ffff\u0e00-\u0e7f\u0600-\u06ff\u0900-\u097f]')


def hay():
    return bool(DIR) and all(os.path.exists(os.path.join(DIR, x)) for x in (MODELO, DICC, BUSCADOR))


class Motor:
    """Corre una red con OpenVINO (o, si no está, con ONNX Runtime). Cada hilo tiene su propio pedido."""

    def __init__(self, archivo, hilos):
        ruta = os.path.join(DIR, archivo)
        self.hilo = threading.local()
        try:
            import openvino as ov
            self.m = ov.Core().compile_model(ruta, 'CPU', {'INFERENCE_NUM_THREADS': hilos, 'NUM_STREAMS': hilos, 'ENABLE_CPU_PINNING': False})
            self.ov = True
        except ImportError:
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads = 1
            self.m = ort.InferenceSession(ruta, o, providers=['CPUExecutionProvider'])
            self.n = self.m.get_inputs()[0].name
            self.ov = False

    def __call__(self, x):
        if not self.ov:
            return self.m.run(None, {self.n: x})[0]
        r = getattr(self.hilo, 'r', None)
        if r is None:
            r = self.hilo.r = self.m.create_infer_request()
        r.infer({0: x})
        return r.get_output_tensor(0).data


class Modelo:
    def __init__(self, hilos=1):
        with open(os.path.join(DIR, DICC), encoding='utf-8') as f:
            c = f.read().split('\n')
        self.c = (c[:-1] if c[-1] == '' else c) + [' ']
        self.lector, self.buscador = Motor(MODELO, hilos), Motor(BUSCADOR, hilos)

    def manchas(self, g, lado):
        """Dónde ve renglones la red chica: (mapa 0-1, escala vertical, escala horizontal)."""
        import cv2
        H, W = g.shape
        e = lado / max(H, W)
        h, w = max(32, round(H * e / 32) * 32), max(32, round(W * e / 32) * 32)
        x = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR).astype(np.float32) / 255
        return self.buscador(np.stack([(x - .406) / .225, (x - .456) / .224, (x - .485) / .229])[None])[0, 0].copy(), h / H, w / W

    def cifras(self, tira, copias):
        """Lee un numerito suelto, repetido «copias» veces, sabiendo que solo puede ser un número o un asterisco. Devuelve
        (texto, seguridad 0-1, cuánto se parece a otra cosa: una comilla, una letra)."""
        if not hasattr(self, 'grupos'):
            v = collections.defaultdict(list)
            for i, c in enumerate(self.c[:-1]):
                n = unicodedata.normalize('NFKC', c)
                if i and len(n) == 1 and (n.isascii() and n.isdigit() or c in '*⁎∗'):
                    v['*' if c in '*⁎∗' else n].append(i)
                elif i and c and c not in 'lI|i!' and (c.isascii() or c in '“”‘’«»°ºª´`¨') and not c.isspace():
                    v['otro'].append(i)
            self.grupos = [(k, np.array(v[k])) for k in '0123456789*' if v[k]], np.array(v['otro'])
        w = tira.shape[1]
        W = (max(w, 32) + 31) // 32 * 32
        x = np.zeros((1, 3, ALTO, W), np.float32)
        x[0, :, :, :w] = tira.astype(np.float32) / 127.5 - 1
        y = self.lector(x)[0]
        ix = y.argmax(1)
        tr, ant = [], None                                       # tramos donde la red ve un carácter
        for t, i in enumerate(ix):
            if i and self.c[min(i, len(self.c) - 1)] not in (' ', '\u3000'):
                if ant == t - 1 and ix[t - 1] == i:
                    tr[-1].append(t)
                else:
                    tr.append([t])
                ant = t
        if not tr or len(tr) % copias:
            return '', 0.0, 0.0
        n, out, seg, otro = len(tr) // copias, '', 1.0, 0.0
        for j in range(n):
            q, r = np.zeros(len(self.grupos[0])), 0.0
            for c in range(copias):
                m = y[tr[c * n + j]].max(0)
                q += np.array([m[i].max() for _, i in self.grupos[0]]) + 1e-5
                r += float(m[self.grupos[1]].max())
            b = int(q.argmax())
            out += self.grupos[0][b][0]
            seg, otro = min(seg, float(q[b] / q.sum())), max(otro, r / copias if q[b] < r else 0.0)
        return out, seg, otro

    def leer(self, tira):
        """Tira gris de 48 píxeles de alto → [(palabra, x0, x1 (píxeles de la tira), confianza 0-100)]."""
        w = tira.shape[1]
        W = (max(w, 32) + 31) // 32 * 32
        x = np.zeros((1, 3, ALTO, W), np.float32)
        x[0, :, :, :w] = tira.astype(np.float32) / 127.5 - 1
        y = self.lector(x)[0]
        ix, pr, k = y.argmax(1), y.max(1), W / y.shape[0]
        pal, act, ant = [], None, 0
        for t in np.flatnonzero(ix):
            if ix[t] == ix[t - 1] and t and ant == t - 1:         # la misma letra, que sigue
                ant = t
                continue
            ant = t
            ch = self.c[ix[t]] if ix[t] < len(self.c) else ''
            if ch in (' ', '\u3000', ''):
                act = None
                continue
            if act is None:
                act = [[], [], []]
                pal.append(act)
            act[0].append(ch)
            act[1].append(t)
            act[2].append(float(pr[t]))
        pasos = [b - a for p in pal for a, b in zip(p[1], p[1][1:])]
        medio = .5 * (sorted(pasos)[len(pasos) // 2] if pasos else 2)
        out = []
        for ls, ts, ps in pal:
            s = unicodedata.normalize('NFC', ''.join(ls)).translate(ANCHAS)
            if OTRAS.search(s):
                continue
            out.append((s, max(0.0, (ts[0] - medio + .5) * k), min(w, (ts[-1] + medio + .5) * k), 50 * (sum(ps) / len(ps) + min(ps))))
        return out


_M, _C = None, threading.Lock()


def modelo():
    global _M
    if _M is None:
        with _C:
            if _M is None:
                _M = Modelo(min(4, os.cpu_count() or 1))
    return _M


def _med(v):
    v = sorted(v)
    return v[len(v) // 2]


def _y(f, x):
    """Altura de la línea de base en «x». «f» es un polinomio (tres números) o, si el renglón se dobla, una lista de puntos."""
    if len(f) == 3:
        return f[0] * x * x + f[1] * x + f[2]
    xs, ys = f
    y = np.interp(x, xs, ys)
    m0, m1 = (ys[1] - ys[0]) / (xs[1] - xs[0]), (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.where(x < xs[0], ys[0] + m0 * (x - xs[0]), np.where(x > xs[-1], ys[-1] + m1 * (x - xs[-1]), y))


def _curva(xs, yc, a):
    """Renglón que se dobla (hoja curvada contra el lomo): la línea que sigue el centro de la franja, suavizada."""
    paso = (xs[-1] - xs[0]) / max(1, len(xs) - 1)
    n = max(5, int(2.2 * a / paso))
    if len(xs) < 3 * n:
        return None
    m = n // 2
    p0, p1 = np.polyfit(xs[:n], yc[:n], 1), np.polyfit(xs[-n:], yc[-n:], 1)
    ex = np.concatenate([np.polyval(p0, xs[0] + paso * np.arange(-m, 0)), yc, np.polyval(p1, xs[-1] + paso * np.arange(1, m + 1))])
    s = np.convolve(ex, np.ones(2 * m + 1) / (2 * m + 1), 'valid')
    i = np.unique(np.linspace(0, len(xs) - 1, max(4, int((xs[-1] - xs[0]) / (1.5 * a)))).astype(int))
    return xs[i], s[i]


def tira(g, k, x0, x1, f, a):
    """Recorta el renglón de la imagen «g» (k píxeles por punto) y lo endereza. Devuelve (tira de 48 de alto, píxeles por punto
    a lo ancho)."""
    import cv2
    y = lambda x: _y(f, x)
    s = ALTO / ((SUBE + BAJA) * a)                               # píxeles de la tira por punto
    W = max(8, int(round((x1 - x0) * s * ESTIRA)))
    ys = y(np.linspace(x0, x1, 9))
    Y0, Y1 = int(np.floor((ys.min() - SUBE * a) * k)) - 2, int(np.ceil((ys.max() + BAJA * a) * k)) + 2
    X0, X1 = int(np.floor(x0 * k)), int(np.ceil(x1 * k))
    H, An = g.shape
    if Y1 <= 4 or Y0 >= H - 4 or X1 <= 4 or X0 >= An - 4:
        return None, s
    rec = g[max(0, Y0):min(H, Y1), max(0, X0):min(An, X1)]
    if Y0 < 0 or X0 < 0 or Y1 > H or X1 > An:
        rec = cv2.copyMakeBorder(rec, max(0, -Y0), max(0, Y1 - H), max(0, -X0), max(0, X1 - An), cv2.BORDER_REPLICATE)
    e = s / k
    r = cv2.resize(rec, (max(8, int(round(rec.shape[1] * e))), max(8, int(round(rec.shape[0] * e)))), interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC)
    xs = np.arange(W, dtype=np.float32)
    arriba = ((y(x0 + (xs + .5) / s / ESTIRA) - SUBE * a) * k - Y0) * e
    mx = np.repeat((xs / ESTIRA + (x0 * k - X0) * e)[None, :], ALTO, 0).astype(np.float32)
    my = (arriba[None, :] + np.arange(ALTO)[:, None]).astype(np.float32)
    return cv2.remap(r, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), s * ESTIRA


# ---------------------------------------------------------------- los renglones que encuentra la red
def encontrar(g, k):
    """Renglones de la página en gris «g» (k píxeles por punto): [(f, alto de una mayúscula, x0, x1)] en puntos. La red marca una
    franja en el medio de cada renglón: el alto de la mayúscula es 1,72 veces el de la franja, y la línea de base queda 0,39
    altos más abajo del centro (medido en 11 textos de letra distinta)."""
    import cv2
    M = modelo()
    for lado in (1280, 1920):
        P, ey, ex = M.manchas(g, lado)
        n, lab, st, _ = cv2.connectedComponentsWithStats((P > .3).astype(np.uint8), connectivity=8)
        vale = [i for i in range(1, n) if st[i, 4] >= 24 and st[i, 2] >= 5 and st[i, 3] >= 3]
        if lado == 1280 and len(vale) > 8 and _med([st[i, 4] / st[i, 2] for i in vale if st[i, 2] > 40] or [9]) >= 5.2:
            break
    franjas = []
    for i in vale:
        x, y, w, h, _ = st[i]
        m = lab[y:y + h, x:x + w] == i
        if P[y:y + h, x:x + w][m].mean() < .55:
            continue
        s = m.sum(0)
        c = np.flatnonzero(s)
        t = np.sort(s[c])
        t = float(t[len(t) // 8:len(t) - len(t) // 8].mean())
        if h > 2.2 * w and w < 3 * t:                            # una raya vertical o el borde de una foto
            continue
        a = 1.72 * t / ey / k
        if a < 2 or a > 120:
            continue
        franjas.append(dict(x=(c + x + .5) / ex / k, y=((m * np.arange(h)[:, None]).sum(0)[c] / s[c] + y + .5) / ey / k, a=a, n=len(c)))
    out, rs = [], _seguir(franjas, P, ey * k, ex * k)
    for q in rs:                                                 # la misma letra mide lo mismo en toda la hoja
        q['a2'] = _med([z['a'] for z in rs for _ in range(1 + z['n'] // 60) if .8 * q['a'] < z['a'] < 1.25 * q['a']]) if PAREJO else q['a']
    for q in rs:
        xs, yc, a, crudo = q['x'], q['y'], .5 * (q['a'] + q['a2']), q['a']
        ancho = xs[-1] - xs[0]
        if ancho > 6 * a:
            m1, b1 = np.polyfit(xs, yc, 1)
            r = np.abs(yc - m1 * xs - b1)
            f = (0.0, float(m1), float(b1))
            if ancho > 20 * a and r.mean() > .05 * a:
                q = np.polyfit(xs, yc, 2)
                r2 = np.abs(yc - np.polyval(q, xs))
                if r2.mean() < .75 * r.mean():
                    f, r = tuple(float(v) for v in q), r2
            if ancho > 10 * a and np.percentile(r, 95) > .13 * a:   # ni una recta ni una curva suave alcanzan
                f = _curva(xs, yc, a) or f
        elif len(xs) > 6 and ancho > 2.5 * a:
            m1, b1 = np.polyfit(xs, yc, 1)
            f = (0.0, float(m1), float(b1)) if abs(m1) > .08 else (0.0, 0.0, float(np.median(yc)))
        else:
            f = (0.0, 0.0, float(np.median(yc)))
        f = (f[0], f[1], f[2] + .39 * a) if len(f) == 3 else (f[0], f[1] + .39 * a)
        out.append((f, a, float(xs[0]) - .62 * a, float(xs[-1]) + .66 * a, crudo))
    return out


def _seguir(fs, P, ky, kx):
    """Junta los pedazos de un mismo renglón: donde la hoja se dobla, la franja se corta. Un pedazo sigue a otro si empieza donde
    termina el primero, a la altura a la que venía, y en el medio la red vio algo (así no se pegan dos columnas)."""
    def punta(q, fin):
        n = max(3, int(len(q['x']) * min(1, 6 * q['a'] / max(1e-6, q['x'][-1] - q['x'][0]))))
        x, y = (q['x'][-n:], q['y'][-n:]) if fin else (q['x'][:n], q['y'][:n])
        m = np.polyfit(x, y, 1)[0] if len(x) > 3 and x[-1] - x[0] > 1.5 * q['a'] else 0.0
        return (x[-1], y[-1], m) if fin else (x[0], y[0], m)
    fs = sorted(fs, key=lambda q: q['x'][0])
    der, izq = [punta(q, True) for q in fs], [punta(q, False) for q in fs]
    pares = []
    for i, p in enumerate(fs):
        for j, q in enumerate(fs):
            al = min(p['a'], q['a'])
            hueco = izq[j][0] - der[i][0]
            if i == j or not -1.5 * al < hueco < 5 * al or q['x'][-1] < p['x'][-1] or max(p['a'], q['a']) > 1.7 * al:
                continue
            xm = (izq[j][0] + der[i][0]) / 2
            yi, yj = der[i][1] + der[i][2] * (xm - der[i][0]), izq[j][1] + izq[j][2] * (xm - izq[j][0])
            if abs(yi - yj) > .55 * al:
                continue
            if hueco > 1.3 * al:                                 # ¿hay algo escrito en el medio?
                X = np.linspace(der[i][0], izq[j][0], 9)[1:-1]
                Y = der[i][1] + (izq[j][1] - der[i][1]) * (X - der[i][0]) / max(1e-6, hueco)
                if np.mean([P[min(P.shape[0] - 1, max(0, int(y * ky))), min(P.shape[1] - 1, max(0, int(x * kx)))] for x, y in zip(X, Y)]) < .06:
                    continue
            pares.append((abs(yi - yj) / al + .15 * max(0, hueco) / al, i, j))
    sig, ant = {}, {}
    for _, i, j in sorted(pares):
        if i not in sig and j not in ant:
            sig[i], ant[j] = j, i
    out = []
    for i in range(len(fs)):
        if i in ant:
            continue
        c = [i]
        while c[-1] in sig and sig[c[-1]] not in c:
            c.append(sig[c[-1]])
        if len(c) == 1:
            out.append(fs[i])
            continue
        x, y = np.concatenate([fs[u]['x'] for u in c]), np.concatenate([fs[u]['y'] for u in c])
        o = np.argsort(x, kind='stable')
        x, y = x[o], y[o]
        u, ix = np.unique(np.round(x, 3), return_index=True)
        out.append(dict(x=x[ix], y=y[ix], n=sum(fs[u]['n'] for u in c), a=sum(fs[u]['a'] * fs[u]['n'] for u in c) / sum(fs[u]['n'] for u in c)))
    return out


def _volados(M, t, w, x0, s, f, a):
    """Llamadas de nota del renglón: [dict(t (el número), abre, signo, x0, x1, y (línea de base), caja (en puntos))]. Las
    borra de la tira."""
    base, alto = SUBE / (SUBE + BAJA) * ALTO, ALTO / (SUBE + BAJA)
    out = []
    for m in notas.buscar(t, base, alto):
        if m[7]:                                                 # varios números seguidos, separados por comas también levantadas: «prosodia², ⁸,»
            sigue, cola, caja = m[7]
            v = [M.cifras(notas.recorte(t, q, base, alto), 3) for q in [m[:4]] + [q for _, q in sigue]]
            if all(q[0].isdigit() and q[0][:1] != '0' and q[1] >= .85 and q[2] < .12 for q in v):
                ant = ''.join(p for p, u, v_, _ in w if u < m[0] - 2 and v_ > m[0] - 1.2 * alto)
                if re.search(r'[^\W\d_]|[.,;:)\]»”"]$', ant):
                    ant = re.sub(r'[\d⁰¹²³⁴-⁹*]{1,3}([.,;:)]?)$', r'\1', ant)
                    e = ALTO / ((SUBE + BAJA) * a)
                    u, z = x0 + caja[0] / s, x0 + caja[1] / s
                    y = float(_y(f, (u + z) / 2))
                    out.append(dict(t=v[0][0] + ''.join(k + q[0] for (k, _), q in zip(sigue, v[1:])) + (',' if cola else ''), seg=min(q[1] for q in v), ant=ant, abre=False,
                                    signo=False, x0=u, x1=z, y=y, al=a, caja=(u, y + (caja[2] - base) / e, z, y + (caja[3] - base) / e)))
                    notas.borrar(t, caja)
            continue
        leido, seg, otro = M.cifras(notas.recorte(t, m, base, alto), 3)
        if not leido and m[1] - m[0] > .35 * alto:               # de a una cifra, si juntas no se entienden
            v = [M.cifras(notas.recorte(t, (u0, u1) + m[2:4], base, alto), 3) for u0, u1 in m[6]]
            if all(q[0] for q in v):
                leido, seg, otro = ''.join(q[0] for q in v), min(q[1] for q in v), max(q[2] for q in v)
        junto = ''                                               # lo que la red leyó ahí al pasar por el renglón entero
        for p, u, v, _ in w:
            if u - 3 <= m[0] and m[1] <= v + 4 or m[4] and abs(u - m[0]) < 6:
                q = re.match(r'^([\d⁰¹²³⁴-⁹*]{1,3})(?=\W|$)', p) if m[4] else re.search(r'(?:^|[^\W\d]|[^\w\s])([\d⁰¹²³⁴-⁹*]{1,3})[.,;:)]?$', p)
                if q:
                    junto = unicodedata.normalize('NFKC', q.group(1))
        ant = [(p, u, v) for p, u, v, _ in w if u < m[0] - 2 and v > m[0] - 1.2 * alto]
        if ant and not junto and leido.isdigit() and not m[4] and ant[-1][0].isdigit() and ant[-1][2] > m[0] + 2 and leido.startswith(ant[-1][0]) and seg >= .9:
            junto = leido                                        # «diecinueve años ¹⁵ y»: la red leyó «1», suelto, en ese lugar
            ant.pop()
        ant = ''.join(p for p, u, v in ant)
        if not junto and leido.isdigit() and not m[4]:           # «Castel.'», «décadasº», «objetivos1º.»: la red, al pasar por el renglón, tomó el número por otro signo
            q = re.search(r"""(?<=[^\W\d_]|[.,;:)\]»”"])(\d{0,2})(['’´`"”ºª°?!])([.,;:)]?)$""", ant)
            if q and q.group(1) == leido[:len(q.group(1))] and len(leido) == max(1, len(q.group(1)) + (1 if q.group(1) else 0)):
                sg, antes = q.group(2), ' '.join(p for p, u, v, _ in w if v < m[0]) + ' ' + ant[:q.start()]
                h = (m[3] - m[2]) / alto
                if sg in 'ºª°':
                    bien = seg >= .9 and otro < .1 and not re.search(r'(?<![^\W\d_])[^\W\d_]{1,2}\.?$', ant[:q.start()])
                elif sg in '?!':
                    bien = seg >= .97 and otro < .1 and {'?': '¿', '!': '¡'}[sg] not in antes
                else:
                    abiertas = antes.count('“') + antes.count('‘') - antes.count('”') - antes.count('’') if sg in '’”' else 0
                    bien = seg >= .97 and otro < .1 and h >= (.5 if sg in '”"' else .44) and abiertas <= 0 and not (sg in '\'"' and antes.count(sg) % 2)
                if bien:
                    junto, ant = leido, ant[:q.start()] + q.group(3)
        if junto:
            ant = re.sub(r'[\d⁰¹²³⁴-⁹*]{1,3}([.,;:)]?)$', r'\1', ant)
        if not m[4] and re.search(r'(?:\d|\b[nN][°ºª]?|\b[nN]r?os?[.°º]?)$', ant):
            continue                                             # «3º», «n°», una potencia
        if not m[4] and notas.bajito(m, base, alto):             # apenas levantado: solo si se lee sin dudas
            if not (leido.isdigit() and seg >= .97 and otro < .05 and re.search(r'[^\W\d_]{2}[.,;:)\]»”"’]*$|[\])»”"][^\W\d_]{0,2}[.,;:)]?$', ant)):
                continue
        elif len(junto) > len(leido) and leido in junto or junto and (not leido or seg < .75 and not (junto == '*' and len(leido) == 1)):
            leido, seg = junto, .7
        elif junto:                                              # la red suele tomar el 4 volado por un asterisco
            seg = max(seg, .6)
        elif not (seg >= .9 and otro < .1 and m[3] <= base - (.3 if m[4] else .36) * alto and (m[4] or seg >= .97) and
                  (m[3] - m[2] >= .55 * alto or set(leido) - set('196'))):   # «”» se parece a un 99
            continue                                             # sin que el renglón entero lo confirme, solo si no deja dudas
        if seg < .5 or not leido or len(leido) > 1 and '*' in leido or leido[:1] == '0':
            continue
        e = ALTO / ((SUBE + BAJA) * a)
        u, v = x0 + m[0] / s, x0 + m[1] / s
        y = float(_y(f, (u + v) / 2))
        out.append(dict(t=leido, seg=seg, ant=ant, abre=m[4], signo=m[5], x0=u, x1=v, y=y, al=a, caja=(u, y + (m[2] - base) / e, v, y + (m[3] - base) / e)))
        notas.borrar(t, m)
    return out


def leer(g, k, marcas=None, tam=None):
    """g: página en gris, k píxeles por punto. Devuelve palabras con la misma forma que consenso.leer: [x0, y0, x1, y1, texto,
    confianza, renglón], con los renglones en orden de lectura (por columnas) y numerados por bloque. En «marcas» (una lista)
    deja las llamadas de nota que encuentra, y entonces las palabras vienen sin ellas. En «tam» (un diccionario), el tamaño de la letra
    de cada renglón."""
    M, rs = modelo(), []
    for f, a, x0, x1, crudo in encontrar(g, k):
        t, s = tira(g, k, x0, x1, f, a)
        if t is None:
            continue
        ps, w = [], M.leer(t)
        if marcas is not None and w:
            v = _volados(M, t, w, x0, s, f, a)
            if v:
                marcas += v
                w = M.leer(t)
        for p, u, v, c in w:
            u, v = x0 + u / s, x0 + v / s
            y = float(_y(f, (u + v) / 2))
            ps.append([u, y - a, v, y + .2 * a, p, c])
        if ps:
            rs.append(dict(ps=ps, t=' '.join(p[4] for p in ps), x0=ps[0][0], x1=ps[-1][2], y0=min(p[1] for p in ps), y1=max(p[3] for p in ps), al=a, tam=crudo))
    out, b, n = [], 0, 0
    rs, notas_ = _margenes(rs)
    for col in sentido.ordenar(rs):
        ant = None
        for r in col:
            if ant is not None and not (r['y0'] - ant['y1'] < 1.1 * min(r['al'], ant['al']) and r['y0'] >= ant['y0'] - .4 * ant['al']):
                b += 1
            ant = r
            n += 1
            out += [p + [(b, 0, n)] for p in r['ps']]
            if tam is not None:
                tam[b, 0, n] = r['tam']
        b += 1
    ant = None
    for r in notas_:                                             # las notas al margen, al final y en su propio bloque
        if ant is not None and (r['y0'] - ant['y1'] > 1.1 * r['al'] or min(r['x1'], ant['x1']) < max(r['x0'], ant['x0'])):
            b += 1
        ant = r
        n += 1
        out += [p + [(b, MARGEN, n)] for p in r['ps']]
        if tam is not None:
            tam[b, MARGEN, n] = r['tam']
    return out


def _margenes(rs):
    """Separa lo que está escrito en el margen, al lado del texto (notas al costado, anotaciones a mano), para que no se meta
    entre los renglones."""
    if len(rs) < 9:
        return rs, []
    an = sorted(r['x1'] - r['x0'] for r in rs)[-max(1, len(rs) // 6)]
    cols = []                                                    # las columnas de texto, por sus renglones llenos
    for r in sorted((r for r in rs if r['x1'] - r['x0'] > .7 * an), key=lambda r: r['x0']):
        for c in cols:
            if min(r['x1'], c[-1]['x1']) - max(r['x0'], c[-1]['x0']) > .6 * min(r['x1'] - r['x0'], c[-1]['x1'] - c[-1]['x0']):
                c.append(r)
                break
        else:
            cols.append([r])
    cols = [(_med([r['x0'] for r in c]), _med([r['x1'] for r in c]), min(r['y0'] for r in c), max(r['y1'] for r in c), len(c)) for c in cols if len(c) >= 6]
    if not cols:
        return rs, []
    fuera = [r for r in rs if r['x1'] - r['x0'] < .5 * an and all(r['x1'] < c[0] + .2 * r['al'] or r['x0'] > c[1] - .2 * r['al'] for c in cols) and
             any(c[2] <= (r['y0'] + r['y1']) / 2 <= c[3] for c in cols)]
    if not fuera or len(fuera) > .6 * max(c[4] for c in cols):
        return rs, []
    def lugar(r):                                                # al lado de qué columna está, y de qué lado
        return min((max(c[0] - r['x1'], r['x0'] - c[1]), n, int(r['x0'] > c[0])) for n, c in enumerate(cols))[1:]
    f = {id(r) for r in fuera}
    return [r for r in rs if id(r) not in f], sorted(fuera, key=lambda r: (lugar(r), r['y0']))
