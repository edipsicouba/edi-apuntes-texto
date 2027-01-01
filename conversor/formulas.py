"""Fórmulas (1/1/2027, programa 6): en una fracción o una sumatoria las letras no van una al lado de la otra, y leídas de corrido
dan cualquier cosa («33 ,0 9 43 46 = − = d»). Una red mira la hoja y dice dónde hay fórmulas (PP-DocLayoutV4, PaddleOCR, Apache
2.0); otra lee cada una y la escribe en LaTeX (pix2text-mfr, BreezeDeus, MIT), que es como se escriben en un .md: «$d=\\frac{46-43}{9}=0,33$».

Mientras se lee la hoja, en el lugar de cada fórmula va una palabra de relleno, para que el renglón no se corte; cuando los lectores
terminan, el relleno se cambia por un carácter propio (CERO + número), que nadie toma por letra, y al final por la fórmula."""
import collections
import json
import os
import re
import threading

import numpy as np

from . import red

ARCHIVOS = ('hoja.onnx', 'formula_ojo.onnx', 'formula_mano.onnx', 'formula_letras.json')
CLASES = ('abstract algorithm aside_text chart content display_formula doc_title figure_title footer footer_image footnote formula_number '
          'header header_image image inline_formula number paragraph_title reference reference_content seal table text vertical_text '
          'vision_footnote').split()
CERO = 0x100000
CARACTER = re.compile('[\U00100000-\U001003ff]')
SEGURA = .93                                             # seguridad media desde la que una fórmula se da por bien leída
_M, _C = None, threading.Lock()


def hay():
    return bool(red.DIR) and all(os.path.exists(os.path.join(red.DIR, f)) for f in ARCHIVOS)


class _Modelos:
    def __init__(self):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = int(os.environ.get('HILOS_LECTORES', '1'))
        o.inter_op_num_threads = 1
        o.enable_cpu_mem_arena = o.enable_mem_pattern = False    # lee pedazos de tamaños muy distintos: sin guardar memoria para después
        self.hoja, self.ojo, self.mano = (ort.InferenceSession(os.path.join(red.DIR, f), o, providers=['CPUExecutionProvider']) for f in ARCHIVOS[:3])
        with open(os.path.join(red.DIR, ARCHIVOS[3]), encoding='utf-8') as f:
            self.letras = {i: w for w, i in json.load(f)['model']['vocab'].items()}


def _modelos():
    global _M
    if _M is None:
        with _C:
            if _M is None:
                _M = _Modelos()
    return _M


def buscar(g, corte=.45):
    """g: la hoja en gris. Dónde hay fórmulas: [(x0, y0, x1, y1, ¿sola en el renglón?, seguridad)] en píxeles."""
    import cv2
    h, w = g.shape
    x = cv2.resize(g, (800, 800), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    r = _modelos().hoja.run(None, {'im_shape': np.array([[800, 800]], np.float32), 'image': np.repeat(x[None, None], 3, 1),
                                   'scale_factor': np.array([[800 / h, 800 / w]], np.float32)})[0]
    v = []
    for b in r:
        c = CLASES[int(b[0])] if 0 <= int(b[0]) < len(CLASES) else ''
        if c in ('display_formula', 'inline_formula') and b[1] >= corte:
            v.append((float(min(b[2:10:2])), float(min(b[3:10:2])), float(max(b[2:10:2])), float(max(b[3:10:2])), c[0] == 'd', float(b[1])))
    v.sort(key=lambda q: -(q[2] - q[0]) * (q[3] - q[1]))         # de dos que se pisan queda la más grande
    out = []
    for q in v:
        a = max(1.0, (q[2] - q[0]) * (q[3] - q[1]))
        if all(max(0, min(q[2], u[2]) - max(q[0], u[0])) * max(0, min(q[3], u[3]) - max(q[1], u[1])) < .35 * a for u in out):
            out.append(q)
    return out


def leer(im, tope=260):
    """El recorte de una fórmula → (LaTeX, seguridad media, la menos segura)."""
    import cv2
    M = _modelos()
    x = (cv2.resize(im, (384, 384), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255 - .5) / .5
    h = M.ojo.run(None, {'pixel_values': np.repeat(x[None, None], 3, 1)})[0]
    ids, pr = [2], []
    for _ in range(tope):
        l = M.mano.run(['logits'], {'input_ids': np.array([ids], np.int64), 'encoder_hidden_states': h})[0][0, -1]
        l = np.exp(l - l.max())
        k = int(l.argmax())
        if k == 2:
            break
        ids.append(k)
        pr.append(float(l[k] / l.sum()))
    else:
        return '', 0.0, 0.0
    return limpiar(''.join(M.letras.get(i, '') for i in ids[1:]).replace('Ġ', ' ')), float(np.mean(pr)) if pr else 0.0, min(pr, default=0.0)


PIEZAS = re.compile(r'\\[a-zA-Z]+|\\.|[^\s]', re.S)
FUERA = {'\\' + x for x in ('! , ; : | big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr bigm Bigm displaystyle textstyle scriptstyle scriptscriptstyle ensuremath limits '
                            'nolimits quad qquad mathrm mathbf mathsf mathtt mathit mathnormal textup textrm textbf textsf textit text texttt textnormal boldsymbol bf rm sf it tt '
                            'mathfrak mathscr mathcal bm pmb mbox hbox em small large Large normalsize footnotesize tiny protect unboldmath boldmath enskip enspace thinspace medskip bigskip smallskip').split()} - {'\\|'} | {'\\ ', '\\\n', '~'}


ARGUMENTOS = {'frac': 2, 'dfrac': 2, 'tfrac': 2, 'binom': 2, 'overset': 2, 'underset': 2, 'stackrel': 2, 'begin': 2}
SIN_ARGUMENTOS = set('left right cdot times le ge leq geq lt gt neq ne in to pm infty sum prod int lim cos sen log ln max min exp tan sin approx sim dots ldots cdots prime circ cup cap vee wedge '
                     'Rightarrow rightarrow Leftrightarrow iff implies forall exists partial mid vert quad qquad nabla equiv cong mp div ast star bullet hline lor land neg emptyset subset '
                     'subseteq notin perp angle therefore'.split()) | set('alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega varDelta'.split())


def _llaves(ws):
    """Saca las llaves que no hacen falta: «f{(}g(x){)}» → «f(g(x))». ws: las piezas de la fórmula."""
    out, pila, faltan, opcion = [], [], 0, False                 # faltan: cuántos grupos que siguen son argumentos de la orden anterior
    for n, w in enumerate(ws):
        if w == '[' and n and ws[n - 1] == '\\sqrt':
            opcion = True                                        # «\\sqrt[3]{x}»
        if opcion:
            out.append(w)
            opcion = w != ']'
            continue
        if w == '{':
            queda = faltan > 0
            pila.append((queda, max(0, faltan - 1)))
            faltan = 0
            if queda:
                out.append(w)
        elif w == '}' and pila:
            queda, faltan = pila.pop()
            if queda:
                out.append(w)
        else:
            out.append(w)
            if w in '^_' and len(w) == 1:
                faltan = 1
            elif re.fullmatch(r'\\[a-zA-Z]+', w):
                faltan = 0 if w[1:] in SIN_ARGUMENTOS else ARGUMENTOS.get(w[1:], 1)
            else:
                faltan = 0
    return out if not pila else ws


def limpiar(t):
    """«P \\! \\left( \\frac { \\pi } { 2 } \\right)» → «P\\left(\\frac{\\pi}{2}\\right)»: sin tipos de letra, espacios finos ni llaves de más."""
    ws = _llaves([w for w in PIEZAS.findall(t) if w not in FUERA])
    for i, w in enumerate(ws):                                   # una «x» tomada por el signo de multiplicar: no tiene nada que multiplicar
        if w == '\\times':
            a, b = ws[i - 1] if i else '', ws[i + 1] if i + 1 < len(ws) else ''
            if a in ('', '(', '[', '=', '+', '-', '<', '>', ',', ';', '{', '\\int', '\\cos', '\\ln', '\\log', '\\left', '|', '\\Leftrightarrow', '\\cdot', '\\leq', '\\geq', '\\neq') or \
                    b in ('', ')', ']', '=', '+', '-', '<', '>', ',', ';', '}', '^', '_', '|', '\\right', '\\cdot', '\\leq', '\\geq', '\\neq', '\\in') or b == 'd' and i + 2 < len(ws) and ws[i + 2] in ('x', '\\times'):
                ws[i] = 'x'
    out = re.sub(r'(?<![a-zA-Z\\])S(?=en(?:[^a-zA-Z]|[a-zA-Z](?![a-zA-Z])))', 's', _juntar(ws))
    return re.sub(r'^[,;.]+', '', out.replace('{}', ''))


def tapar(g, cajas, k, al):
    """Pone la palabra de relleno en el lugar de cada fórmula. cajas en puntos; k píxeles por punto; al: alto de la letra, en puntos."""
    import cv2
    for x0, y0, x1, y1 in cajas:
        a, b, c, d = int(max(0, y0 * k - 1)), int(y1 * k + 2), int(max(0, x0 * k - 1)), int(x1 * k + 2)
        fondo = int(np.median(g[max(0, a - 3):b + 3, max(0, c - 3):d + 3])) if g[a:b, c:d].size else 255
        g[a:b, c:d] = max(fondo, 200)
        alto = .62 * al * k                                      # alto de una mayúscula
        e = alto / 21.0
        grueso = max(1, int(round(alto / 7)))
        una = cv2.getTextSize('M' * 10, cv2.FONT_HERSHEY_SIMPLEX, e, grueso)[0][0] / 10
        libre = (d - c) - .7 * alto                              # que no toque las palabras de al lado
        if libre < una * 2:                                      # una fórmula angosta: dos letras más chicas
            e *= max(.55, libre / (una * 2))
            una = cv2.getTextSize('M' * 10, cv2.FONT_HERSHEY_SIMPLEX, e, grueso)[0][0] / 10
        cuantas = max(2, int(libre / una))
        x = int(c + max(.1 * alto, (d - c - cuantas * una) / 2))
        cv2.putText(g, 'M' * cuantas, (x, int((a + b) / 2 + 10.5 * e)), cv2.FONT_HERSHEY_SIMPLEX, e, 0, grueso, cv2.LINE_AA)


RELLENO = re.compile(r'[MNW]*M{2,}[MNW]*|(?<!\w)M(?!\w)')


def poner(rs, cajas, altura, bloque):
    """Cambia en los renglones las palabras de relleno por el carácter de cada fórmula. cajas: [(x0, y0, x1, y1, sola)] en puntos.
    Los rellenos de un renglón y sus fórmulas van en el mismo orden, aunque el lector no diga bien dónde está cada palabra."""
    de = collections.defaultdict(list)                           # renglón → sus fórmulas
    for n, (x0, y0, x1, y1, sola) in enumerate(cajas):
        yc, mejor = (y0 + y1) / 2, None
        for i, r in enumerate(rs):
            if not r['l'] or not any(RELLENO.search(p[2]) for p in r['l']):
                continue
            al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
            if x1 < r['x0'] - 2 * al or x0 > r['x1'] + 2 * al:
                continue
            d = abs(altura(r['eje'], min(max((x0 + x1) / 2, r['x0']), r['x1'])) - yc)
            if d < .9 * al and (mejor is None or d < mejor[0]):
                mejor = (d, i)
        de[mejor[1] if mejor else None].append(n)
    for i, ns in de.items():
        if i is None:
            continue
        r = rs[i]
        ns.sort(key=lambda n: cajas[n][0])
        al = max(3.0, r.get('tam') or (r['y1'] - r['y0']))
        rell = [j for j, p in enumerate(r['l']) if RELLENO.search(p[2])]
        medio = lambda v: (v[0] + v[1]) / 2
        if len(rell) == len(ns):
            va = dict(zip(rell, [[n] for n in ns]))
        else:                                                    # dos rellenos leídos como uno, o uno partido: cada fórmula al más cercano
            va = collections.defaultdict(list)
            for n in ns:
                va[min(rell, key=lambda j: abs(medio(r['l'][j]) - (cajas[n][0] + cajas[n][2]) / 2))].append(n)
        out = []
        for j, p in enumerate(r['l']):
            if j not in rell:
                out.append(p)
                continue
            m = RELLENO.search(p[2])
            antes, despues = p[2][:m.start()], p[2][m.end():]
            if va.get(j):
                if re.search(r'\w', antes):                       # «esMMM»: la palabra quedó pegada
                    out.append((p[0], p[0], antes, False, {}))
                    antes = ''
                for z, n in enumerate(va[j]):
                    ultima = z == len(va[j]) - 1
                    out.append((cajas[n][0], cajas[n][2], (antes if not z else '') + chr(CERO + n) + (despues if ultima and not re.search(r'\w', despues) else ''), False, {}))
                if re.search(r'\w', despues):
                    out.append((p[1], p[1], despues, False, {}))
            elif not re.fullmatch(r'\W*[MNW]+\W*', p[2]):        # «MMPI»: no era un relleno
                out.append(p)
        r['l'] = [p for j, p in enumerate(out) if not (j and re.fullmatch(r'[mnMN]{1,2}[.,;]?', p[2]) and CARACTER.search(out[j - 1][2]))]      # la última «M» suelta
    for n in de.get(None, ()):                                   # nadie leyó el relleno: al renglón que pasa por ahí, o sola
        x0, y0, x1, y1, sola = cajas[n]
        c, yc = chr(CERO + n), (y0 + y1) / 2
        v = [(abs(altura(r['eje'], min(max((x0 + x1) / 2, r['x0']), r['x1'])) - yc), i) for i, r in enumerate(rs) if r['l']]
        d, i = min(v, default=(9e9, 0))
        al = max(3.0, rs[i].get('tam') or (rs[i]['y1'] - rs[i]['y0'])) if rs else 10.0
        if d < .8 * al and not sola:
            r = rs[i]
            j = sum(p[0] < x0 for p in r['l'])
            r['l'].insert(j, (x0, x1, c, False, {}))
            r['x0'], r['x1'] = min(r['x0'], x0), max(r['x1'], x1)
        else:
            i = sum((r['y0'] + r['y1']) / 2 < yc for r in rs)
            rs.insert(i, dict(t=c, x0=x0, y0=y0, x1=x1, y1=y1, b=bloque + (n,), d=0, c=y1 - y0, n=False, l=[(x0, x1, c, False, {})],
                              eje=[(x0, yc), (x1, yc)], id=None))
    for r in rs:
        r['t'] = ' '.join(p[2] for p in r['l'])
    rs[:] = [r for r in rs if r['l']]


def recorte(g, x0, y0, x1, y1):
    """La fórmula en imagen, para que alguien la mire."""
    import cv2
    im = g[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
    if im.size == 0:
        return None
    e = min(1.0, 110 / im.shape[0], 900 / im.shape[1])
    return cv2.resize(im, (max(4, round(im.shape[1] * e)), max(4, round(im.shape[0] * e))), interpolation=cv2.INTER_AREA) if e < 1 else im.copy()


PISOS = re.compile(r'\\(?:frac|sqrt|int|sum|prod|binom|begin)')
OPERACION = re.compile(r'[=<>+]|(?<=[\w)}])[-/](?=[\w(\\])|\\(?:leq?|geq?|neq?|approx|cdot|times|pm|in|cup|cap|to|sim|Leftrightarrow|iff|equiv|cong|infty)(?![a-z])')
ADEMAS = re.compile(r'[\^_]|\\(?:bar|hat|overline|vec|tilde|alpha|beta|gamma|delta|Delta|sigma|Sigma|mu|chi|pi|theta|lambda|rho|omega|epsilon|varepsilon|phi|eta|tau)(?![a-z])')


def de_verdad(t, mate):
    """¿Es una fórmula? La red a veces toma por fórmula una viñeta («$\\bullet$») o un guion. mate: el texto es de matemática."""
    if PISOS.search(t):
        return bool(re.search(r'\w', re.sub(r'\\[a-zA-Z]+', '', t)))
    if mate:
        return bool(OPERACION.search(t) or ADEMAS.search(t)) and bool(re.search(r'[a-zA-Z0-9]', re.sub(r'\\[a-zA-Z]+', '', t)) or ADEMAS.search(t))
    return bool(OPERACION.search(t) and ADEMAS.search(t))


def dudosa(l):
    return l[1] < SEGURA or l[2] < .35


def perdidas(antes, despues, leidas, conocida):
    """Cuántas palabras del texto se perdieron al leer la hoja con las fórmulas aparte."""
    cuenta = lambda t: collections.Counter(w.lower() for w in re.findall(r'[^\W\d_]+', t) if len(w) > 2 and es_texto(w, conocida) and conocida(w))
    de_formulas = ''.join(re.findall(r'[^\W\d_]', ' '.join(l[0] for l in leidas))).lower()
    falta = cuenta(antes) - cuenta(CARACTER.sub(' ', despues))
    return sum(n for w, n in falta.items() if w not in de_formulas)


def escribir(t, leidas):
    """El párrafo con sus fórmulas: «$…$»; una que ocupa todo el párrafo, «$$…$$»."""
    if not CARACTER.search(t):
        return t
    t = re.sub('([\U00100000-\U001003ff]) +(?=[.,;:)\\]?!])', r'\1', re.sub('(?<=[(\\[¿¡]) +(?=[\U00100000-\U001003ff])', '', t))
    leidas = [l[0] for l in leidas]
    sigue = lambda a, b: re.search(r'(?:[=+\-<>(,;]|\\(?:leq|geq|neq|cdot|Leftrightarrow|approx|to|in|cup|cap))$', a) or re.match(r'[=+\-<>]|\\(?:leq|geq|neq|cdot|Leftrightarrow|approx|cup|cap)(?![a-z])', b)
    while True:                                                  # «$f(x)=$ $\\sqrt{x}$»: es una sola
        m = next((m for m in re.finditer('([\U00100000-\U001003ff]) ?([\U00100000-\U001003ff])', t) for a, b in [[ord(c) - CERO for c in m.groups()]]
                  if max(a, b) < len(leidas) and leidas[a] and leidas[b] and sigue(leidas[a], leidas[b])), None)
        if not m:
            break
        a, b = (ord(c) - CERO for c in m.groups())
        leidas[a] = _juntar(PIEZAS.findall(leidas[a])) + (' ' if re.search(r'\\[a-zA-Z]+$', leidas[a]) and leidas[b][:1].isalpha() else '') + leidas[b]
        t = t[:m.start()] + m.group(1) + t[m.end():]
    sola = re.fullmatch('[\U00100000-\U001003ff][.,;]?', t.strip())

    def una(m):
        i = ord(m.group()) - CERO
        l = leidas[i] if i < len(leidas) else ''
        l, fin = re.match(r'(?s)(.*?)((?<!\\)[.,;:]*)$', l).groups()
        if t[m.end():m.end() + 1] in tuple('.,;:)]'):
            fin = ''
        if len(re.findall(r'=|\\sim|\\neq|<|>|\\leq|\\geq', l)) >= 2:          # «X₁ ~ N(μ₁, σ₁) y X₂ ~ N(μ₂, σ₂)»: esa «y» es una palabra
            l = re.sub(r'(?<=[)\]}\d])\s*y\s*(?=[A-Z\\])', lambda _: r'\text{ y }', l)
        return ('$$' + l + '$$' if sola else '$' + l + '$' + fin) if l else '…'
    return CARACTER.sub(una, t)


# ---------- las palabras que quedaron adentro de una fórmula ----------
FUNCIONES = set('sen cos tg tan ctg cotg cot sec cosec csc arcsen arcsin arccos arctg arctan sin log ln lim max min máx mín exp mod det dom im var cov sup inf'.split())
DOS = set('si es de la el lo un en se no al ya su le'.split())


def es_texto(t, conocida):
    """¿Es una palabra del texto, y no una letra o una función de la fórmula?"""
    w = t.strip('.,;:()[]«»“”"¿?¡!')
    if not w.isalpha() or w.lower() in FUNCIONES or len(w) < 2 or w[:-1].lower() in FUNCIONES:      # «sent»: seno de t
        return False
    if len(w) == 2:
        return w.lower() in DOS and not w.isupper()
    return len(w) >= 6 or conocida(w) and not (w.isupper() and len(w) < 5)


def partir(x0, x1, ws, al, conocida, todas=()):
    """Una caja que se comió palabras («… = 0, por lo que es sen 0 = …») se parte en las fórmulas que hay entre ellas.
    ws: [(desde, hasta, palabra)] del renglón principal, de izquierda a derecha; todas: [(desde, hasta)] de cada letra de la caja,
    también las chicas. Devuelve [(desde, hasta)]."""
    corte, abiertos = [], []
    dentro = set()
    for i, w in enumerate(ws):                                   # «P(Hombre)»: lo que está entre los paréntesis de una función es de la fórmula
        for c in w[2]:
            if c == '(':
                abiertos.append(i)
            elif c == ')' and abiertos:
                a = abiertos.pop()
                if w[2] != ')' or a and re.search(r'[A-Za-z]$', ws[a][2].split('(')[0] or ws[a - 1][2]):
                    dentro.update(range(a, i + 1))
    for i, (a, b, t) in enumerate(ws):
        if i and i + 1 < len(ws) and re.fullmatch('[a-h]', t) and ws[i + 1][2][:1] == ')' and ws[i + 1][0] - b < .1 * al and a - ws[i - 1][1] > .9 * al:
            corte.append((a, ws[i + 1][0] + .33 * al))           # «… b) …»: otro inciso
            continue
        suelta = t in ('y', 'o', 'e', 'u', 'ó', 'ú') and (not i or a - ws[i - 1][1] > .18 * al) and (i + 1 == len(ws) or ws[i + 1][0] - b > .18 * al) and not (
            i + 1 < len(ws) and ws[i + 1][2][:1] in '=<>≤≥≠+-−' and ws[i + 1][0] - b < .9 * al or i and ws[i - 1][2][-1:] in '=<>≤≥≠+-−' and a - ws[i - 1][1] < .9 * al)
        if suelta:                                               # «y» entre dos cuentas; no la «y» de «sen y dy» ni la «e» de «eˣ»
            pegada = any(a - .15 * al < q[1] <= a + .3 * al or b - .3 * al <= q[0] < b + .15 * al for q in todas)
            suelta = not pegada and not (i + 1 < len(ws) and re.fullmatch('d[a-z]?', ws[i + 1][2])) and not (i and ws[i - 1][2].lower() in FUNCIONES)
        if (es_texto(t, conocida) or suelta) and i not in dentro:
            while i + 1 < len(ws) and ws[i + 1][2] in tuple('.,;:)') and ws[i + 1][0] - b < .15 * al:
                i += 1                                           # «Hacemos:»
                b = ws[i][1]
            corte.append((a, b))
    out, ini = [], x0
    for a, b in corte:
        if a - ini > .45 * al:
            out.append((ini, a - .08 * al))
        ini = max(ini, b + .08 * al)
    if x1 - ini > .45 * al or not corte:
        out.append((ini, x1))
    return out


def con_espacios(t, filas, conocida):
    """Las palabras de una fórmula, separadas: «\\frac{Longituddelarco}{…}» → «\\frac{\\text{Longitud del arco}}{…}». filas: el texto de
    cada renglón de la fórmula."""
    for fila in filas:
        for m in re.finditer(r'[^\W\d_]+(?: +[^\W\d_]+)*', fila):
            ws = m.group().split()
            if not any(es_texto(w, conocida) and len(w) > 2 for w in ws):
                continue
            t = re.sub(r'(?<![\\a-zA-Z])' + re.escape(''.join(ws)) + r'(?![a-zA-Z])', lambda _: r'\text{' + ' '.join(ws) + '}', t)
    return funciones(t)


def funciones(t):
    """«sent=cost'» → «\\operatorname{sen}t=\\cos t'»"""
    t = re.sub(r'\\operatorname\{([a-zA-Z])\}', r'\1', t)
    t = re.sub(r'\\operatorname\{(cos|log|ln|lim|max|min|exp|sin|tan)\}', r'\\\1 ', t)
    t = re.sub(r'\\sin(?![a-zA-Z]) ?', r'\\operatorname{sen}', t)
    t = re.sub(r'(?<![\\a-zA-Z])(?<!\\operatorname\{)(arcsen|arctg|cosec|cotg|sen|tg)(?=[^a-zA-Z]|[a-zA-Z](?![a-zA-Z])|$)', r'\\operatorname{\1}', t)
    t = re.sub(r'(?<![\\a-zA-Z])(?<!\\text\{)(cos|log|ln|lim)(?=[^a-zA-Z]|[a-zA-Z](?![a-zA-Z])|$)', lambda m: '\\' + m.group(1) + ' ', t)
    return re.sub(r'(\\(?:cos|log|ln|lim|max|min|exp|tan)) +(?=[^a-zA-Z])', r'\1', t.replace('  ', ' '))


# ---------- en una página digital: las letras están, pero desarmadas ----------
GRIEGAS = dict(alpha='α', beta='β', gamma='γ', delta='δ', epsilon='ε', varepsilon='ε', zeta='ζ', eta='η', theta='θ', vartheta='θ', iota='ι', kappa='κ',
               nu='ν', xi='ξ', pi='π', rho='ρ', varrho='ρ', sigma='σ', varsigma='σ', tau='τ', upsilon='υ', phi='φ', varphi='φ', chi='χ', psi='ψ',
               omega='ω', mu='μ', Gamma='Γ', Delta='Δ', Theta='Θ', Xi='Ξ', Pi='Π', Sigma='Σ', Phi='Φ', Psi='Ψ', Omega='Ω', sum='Σ', prod='Π')
GRIEGAS['lambda'], GRIEGAS['Lambda'], GRIEGAS['varDelta'] = 'λ', 'Λ', 'Δ'
SIGNOS = {'prime': "'", 'Re': 'R', 'iff': '⇔', 'implies': '⇒', 'Longleftrightarrow': '⇔', 'longrightarrow': '→', 'ge': '≥', 'lt': '<', 'gt': '>', 'leq': '≤', 'le': '≤', 'geq': '≥', 'neq': '≠', 'ne': '≠', 'approx': '≈', 'pm': '±', 'infty': '∞', 'times': '×',
          'rightarrow': '→', 'to': '→', 'Rightarrow': '⇒', 'in': '∈', 'cup': '∪', 'cap': '∩', 'int': '∫', 'Longrightarrow': '⇒', 'Leftrightarrow': '⇔'}
SIN_LETRAS = {'frac', 'dfrac', 'tfrac', 'sqrt', 'left', 'right', 'bar', 'overline', 'hat', 'widehat', 'tilde', 'vec', 'overrightarrow', 'underline', 'begin', 'end',
              'cdot', 'dots', 'ldots', 'cdots', 'mid', 'vert', 'Vert', 'sim', 'cong', 'equiv', 'ast', 'star', 'circ', 'mathbb', 'mathcal', 'binom', 'overset',
              'underset', 'stackrel', 'dot', 'ddot', 'hline', 'quad', 'qquad', 'div', 'partial', 'underbrace', 'overbrace', 'operatorname', 'substack', 'displaylimits', 'lor', 'land', 'vee', 'wedge', 'neg', 'forall', 'exists',
              'hspace', 'vspace', 'subset', 'subseteq', 'notin', 'perp', 'angle', 'therefore', 'because', 'nabla', 'propto', 'simeq', 'mp', 'bullet', 'textbf', 'text', 'cr', 'nonumber'}


def letras_de(t):
    """Letras y cifras de una fórmula en LaTeX, sin contar cómo van puestas: para compararlas con las que guarda el PDF."""
    def una(m):
        w = m.group(1)
        return GRIEGAS.get(w) or SIGNOS.get(w) or ('' if w in SIN_LETRAS else w)
    t = re.sub(r'\\(?:begin|end)\{[a-z*]+\}(?:\{[lcr|]+\})?', ' ', t)
    return contar(re.sub(r'\\([a-zA-Z]+)', una, t))


def contar(t):
    import collections
    import unicodedata
    t = unicodedata.normalize('NFKC', re.sub('[º°ª]', '', t)).replace('⟺', '⇔').replace('⟹', '⇒').replace('⟶', '→').replace('µ', 'μ').replace('ϕ', 'φ').replace('ς', 'σ').replace('∑', 'Σ').replace('∏', 'Π').replace('∆', 'Δ').replace('ϵ', 'ε')
    c = collections.Counter(x for x in t if x.isalnum())
    return c, collections.Counter(x for x in t.replace("^{'}", "'").replace('’', "'").replace('′', "'").replace('´', "'") if x in "=<>≤≥≠≈±∞→⇒∈∪∩∫'")


def corregir(t, hay):
    """Si la fórmula leída tiene una letra cambiada («I» donde el PDF dice «X»), se la pone bien. None: no se sabe cuál es."""
    a = letras_de(t)[0]
    sobra, falta = a - hay[0], hay[0] - a
    if len(sobra) != 1 or len(falta) != 1:
        return None
    (x, n), (y, m) = next(iter(sobra.items())), next(iter(falta.items()))
    if n != m or a[x] != n:
        return None
    nombres = {v: '\\' + k for k, v in reversed(list(GRIEGAS.items())) if k not in ('sum', 'prod') and not k.startswith('var')}
    vieja, nueva = nombres.get(x, x), nombres.get(y, y)
    out = []
    for w in re.findall(r'\\[a-zA-Z]+|\\.|.', t):
        out.append(nueva if w == vieja else w)
    return _juntar(out)


def _juntar(ws):
    """Las piezas de una fórmula, con un espacio solo donde hace falta: «\\pi r»."""
    out, ant = '', ''
    for w in ws:
        if re.fullmatch(r'\\[a-zA-Z]+', ant) and w[0].isalpha():
            out += ' '
        out += w
        ant = w
    return out


def parecido(t, hay):
    """Qué tan lejos está la fórmula leída de las letras que guarda el PDF: (letras, signos). Una tabla donde no la había cuenta."""
    a, b = distancia(letras_de(t), hay)
    return a + ('\\begin' in t), b


def distancia(a, b):
    """Cuántas letras (y cuántos signos) tiene una que la otra no."""
    return sum(((a[0] - b[0]) + (b[0] - a[0])).values()), sum(((a[1] - b[1]) + (b[1] - a[1])).values())


def trazos(p):
    """Las rayas horizontales cortas de la página: [(x0, y, x1, raíz)]. Son rayas de fracción, techos de raíz y barras sobre una letra.
    raíz: None, o (x, y) de la punta de abajo del signo de raíz dibujado. Vacío si hay demasiadas: una tabla o un dibujo."""
    hor, puntas, ver = [], [], []
    try:
        for d in p.get_cdrawings():
            for it in d['items']:
                if it[0] == 'l':
                    (x0, y0), (x1, y1) = it[1], it[2]
                    if abs(y1 - y0) >= 1.6 and abs(x1 - x0) < 14:
                        puntas.append((x0, y0, x1, y1) if y0 < y1 else (x1, y1, x0, y0))   # de la punta de arriba a la de abajo
                elif it[0] == 're':
                    x0, y0, x1, y1 = it[1][:4]
                    if abs(x1 - x0) > 4 and abs(y1 - y0) > 7 and 's' in (d.get('type') or ''):      # un recuadro: sus costados
                        ver += [(x0, min(y0, y1), max(y0, y1)), (x1, min(y0, y1), max(y0, y1))]
                else:
                    continue
                if abs(y1 - y0) < 1.6 and 2.5 < abs(x1 - x0) < 320:
                    hor.append((min(x0, x1), (y0 + y1) / 2, max(x0, x1)))
                elif abs(x1 - x0) < 1.6 and abs(y1 - y0) > 7:
                    ver.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
            if len(hor) > 900:
                return []
    except Exception:
        return []
    unicas = []
    for h in sorted(set(hor)):
        if not any(abs(h[0] - o[0]) < .8 and abs(h[1] - o[1]) < .8 and abs(h[2] - o[2]) < .8 for o in unicas):
            unicas.append(h)
    out = []
    for h in unicas:
        if any(o is not h and abs(o[1] - h[1]) < .8 and (abs(o[0] - h[2]) < 1.2 or abs(o[2] - h[0]) < 1.2) for o in unicas):
            continue                                             # sigue en otra raya: es una línea de una tabla
        if any(min(abs(x - h[0]), abs(x - h[2])) < 2.2 and b - 1.6 < h[1] < c + 1.6 for x, b, c in ver) or h[2] - h[0] > 30 and any(
                o is not h and abs(o[0] - h[0]) < 2.5 and abs(o[2] - h[2]) < 2.5 and 6 < abs(o[1] - h[1]) < 90 for o in unicas):
            continue                                             # el borde de una celda o de un recuadro, o los renglones de una tabla sin costados
        pie = next(((c, d) for a, b, c, d in puntas if abs(a - h[0]) < .9 and abs(b - h[1]) < .9 and c < a - .1 * (d - b) and d - b > 4), None)
        out.append(h + (pie,))
    return out


def barras(p):
    """Las barras de «|x|», que los editores de fórmulas dibujan como rayas verticales: [(x, y0, y1)], siempre de a pares."""
    ver, hor = [], []
    try:
        for d in p.get_cdrawings():
            for it in d['items']:
                if it[0] == 'l':
                    (x0, y0), (x1, y1) = it[1], it[2]
                elif it[0] == 're':
                    x0, y0, x1, y1 = it[1][:4]
                else:
                    continue
                if abs(x1 - x0) < 1.3 and 6 < abs(y1 - y0) < 64:
                    ver.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
                elif abs(y1 - y0) < 1.3 and abs(x1 - x0) > 2:
                    hor.append((min(x0, x1), (y0 + y1) / 2, max(x0, x1)))
            if len(ver) > 400:
                return []
    except Exception:
        return []
    toca = lambda v: any(h[0] - 1.5 < v[0] < h[2] + 1.5 and min(abs(h[1] - v[1]), abs(h[1] - v[2])) < 1.5 for h in hor)      # el borde de una celda
    ver = [v for v in sorted(set(ver)) if not toca(v)]
    return [v for v in ver if any(o is not v and abs(o[1] - v[1]) < 1 and abs(o[2] - v[2]) < 1 and 2 < abs(o[0] - v[0]) < 160 for o in ver)]


def fracciones(rayas, lineas):
    """Rayas con letras centradas justo arriba y justo abajo, y raíces dibujadas: [(x0, y0, x1, y1)]. Es barato: sirve para saber qué
    páginas mirar, y para no perder una fracción de palabras («Longitud del arco / radio») o una raíz, que la red no toma por fórmula."""
    out = []
    for x0, y, x1, raiz in rayas:
        if raiz:
            if any(q[0] > x0 - 2 and q[2] < x1 + 4 and y - 1 < (q[1] + q[3]) / 2 < raiz[1] + 2 for q in lineas):
                out.append((raiz[0] - 2.5, y - 1, x1, raiz[1] + 1))
            continue
        if x1 - x0 > 220 or x1 - x0 < 4:
            continue
        arr, aba = [], []
        for q in lineas:
            a, b, c, d = q
            if a > x0 - 4 and c < x1 + 4:
                al = d - b
                if -.35 * al < y - d < .45 * al:
                    arr.append(q)
                if -.35 * al < b - y < .45 * al:
                    aba.append(q)
        junto = lambda v: v and abs((min(q[0] for q in v) + max(q[2] for q in v)) / 2 - (x0 + x1) / 2) < .2 * (x1 - x0) + 2
        if junto(arr) and junto(aba) and max(max(q[2] for q in v) - min(q[0] for q in v) for v in (arr, aba)) > .36 * (x1 - x0):
            out.append((x0, min(q[1] for q in arr), x1, max(q[3] for q in aba)))
    # una fracción adentro de una raíz: alcanza con la raíz
    return [a for a in out if not any(b is not a and b[0] - 1 < a[0] and a[2] < b[2] + 1 and b[1] - 1 < a[1] and a[3] < b[3] + 6 for b in out)]


# ---------- escribir la fórmula con lo que guarda el PDF ----------
A_LATEX = {v: '\\' + k for k, v in reversed(list(GRIEGAS.items())) if not k.startswith('var')}
A_LATEX.update({v: '\\' + k for k, v in reversed(list(SIGNOS.items())) if k not in ('lt', 'gt', 'prime', 'Re')})
A_LATEX.update({'≥': '\\geq', '≤': '\\leq', '→': '\\to', '−': '-', '–': '-', '⋅': '\\cdot', '·': '\\cdot', '∙': '\\cdot', '∑': '\\sum', '∏': '\\prod', '%': '\\%', '#': '\\#', '&': '\\&', '_': '\\_', '{': '\\{', '}': '\\}', '°': '^{\\circ}',
                'º': '^{\\circ}', '′': "'", '’': "'", '´': "'", '⇔': '\\Leftrightarrow', '⇒': '\\Rightarrow', '∂': '\\partial', '~': '\\sim', '∼': '\\sim', '∞': '\\infty', 'ℜ': '\\Re',
                '∀': '\\forall', '∃': '\\exists', '∅': '\\emptyset', '⊂': '\\subset', '∉': '\\notin', '∴': '\\therefore', '÷': '\\div', '…': '\\ldots', '|': '|', '∆': '\\Delta', 'µ': '\\mu',
                '⇐': '\\Leftarrow', '←': '\\leftarrow', '↔': '\\leftrightarrow', '≡': '\\equiv', '≅': '\\cong', '∗': '*', '⁄': '/', '∿': '\\sim', '≃': '\\simeq', '√': '\\surd', '∝': '\\propto', '±': '\\pm', '×': '\\times', '⊆': '\\subseteq', '∄': '\\nexists', '¬': '\\neg', '∧': '\\wedge', '∨': '\\vee', '∘': '\\circ', 'ℝ': '\\mathbb{R}', 'ℕ': '\\mathbb{N}', 'ℤ': '\\mathbb{Z}', 'ℚ': '\\mathbb{Q}', 'ℂ': '\\mathbb{C}', '⟺': '\\iff', '⟹': '\\implies', '⟶': '\\longrightarrow',
                '⋯': '\\cdots', '≪': '\\ll', '≫': '\\gg', '≠': '\\neq', '⊥': '\\perp', '∠': '\\angle', '≮': '\\nless', '≯': '\\ngtr', '⨯': '\\times', '⟶': '\\to', '∣': '|', '∖': '\\setminus', '⌀': '\\emptyset', '∙': '\\cdot'})
TAPAS = {'ˆ': 'hat', '˜': 'tilde', '¯': 'bar', '\u0305': 'overline', '\u0304': 'bar', '\u0302': 'hat', '\u0303': 'tilde', '\u20d7': 'vec', '¯': 'bar', '‾': 'overline'}


# «senx», «xsenx», «cosydy»: la función, con lo que tiene pegado
FUNCION = re.compile(r'([a-zA-Z]{0,2}?)(arcsen|arccos|arctg|cosec|cotg|sen|sec|cos|tg|log|ln|lim|(?<![a-z])(?:tan|exp|max|min)(?![a-z]))((?:[a-zA-Z]?d)?[a-zA-Z]?)')


class NoSe(Exception):
    """Esta fórmula no se puede armar con lo que guarda el PDF."""


def a_mano(cs, rayas, conocida):
    """LaTeX de una fórmula de un PDF digital, con sus propias letras: no hay nada que leer, solo ver cómo van puestas.
    cs: [(x0, x1, y0, y1, línea de base, tamaño, letra, ¿pedazo de paréntesis?)]; rayas: las de trazos()."""
    if not cs or len(cs) > 260:
        raise NoSe
    import unicodedata
    cs = [c[:6] + (unicodedata.normalize('NFKC', c[6]) if '\U0001d400' <= c[6][:1] <= '\U0001d7ff' or c[6] in 'ℎ' else c[6],) + c[7:] for c in cs]
    for c in [c for c in cs if c[6] in TAPAS and unicodedata.category(c[6]) in ('Mn', 'Lm', 'Sk')]:
        if unicodedata.category(c[6]) == 'Mn':                   # la barra de «x̅» va guardada después de la letra
            v = [q for q in cs if q is not c and q[6] not in TAPAS and abs(q[4] - c[4]) < .1 * c[5] and q[0] < c[0] + .2 and q[1] < c[1] + .3 * c[5]]
        else:                                                    # «p̂»: el sombrero es una letra más, encima de la otra
            m = (c[0] + c[1]) / 2
            v = [q for q in cs if q is not c and q[6] not in TAPAS and abs(q[4] - c[4]) < .6 * c[5] and q[0] - .2 * c[5] < m < q[1] + .2 * c[5]]
        if not v:
            raise NoSe('tapa sola')
        q = max(v, key=lambda q: q[1]) if unicodedata.category(c[6]) == 'Mn' else min(v, key=lambda q: abs((q[0] + q[1]) / 2 - m))
        cs[cs.index(q)] = q[:6] + ('\\' + TAPAS[c[6]].replace('overline', 'bar') + '{' + A_LATEX.get(q[6], q[6]) + '}',) + q[7:]
        cs.remove(c)
    t = _armar(list(cs), [r for r in rayas if min(c[0] for c in cs) - 6 < (r[0] + r[2]) / 2 < max(c[1] for c in cs) + 6], conocida, 0)
    if not t.strip() or t.count('{') - t.count('\\{') != t.count('}') - t.count('\\}'):
        raise NoSe
    return t


def _armar(cs, rayas, conocida, hondo, hechos=()):
    if hondo > 6:
        raise NoSe
    items, usadas = list(hechos), set()                          # items: (x0, x1, base o None, tamaño, LaTeX, clase, altura de la raya)
    libres = [c for c in cs if c[6].strip()]
    if not libres:
        return ''.join(q[4] for q in items)
    llave = [c for c in libres if c[6] == '{']
    if llave and not any(c[6] == '}' for c in libres):           # una función definida por partes
        x = min(c[0] for c in llave)
        ancho = max(c[1] for c in llave if abs(c[0] - x) < 1.5) if not any(c[7] for c in llave) else x + .3 * max(c[5] for c in llave)
        libres = [c for c in libres if not (c[7] and c[6] == '|' and abs(c[0] - x) < 2)]
        der = [c for c in libres if c[6] != '{' and c[0] > ancho - .15 * c[5]]
        filas = renglones(der, [r for r in rayas if r[0] > x], max([c[5] for c in der if not c[7]], default=10.0)) if der else []
        if len(filas) > 1 and not hechos:
            izq = [c for c in libres if c[6] != '{' and c not in der]
            return _armar(izq, [r for r in rayas if r[2] < x + 1], conocida, hondo + 1) + '\\begin{cases}' + '\\\\'.join(
                _armar(f, [r for r in rayas if r[0] > x and min(c[4] - 1.2 * c[5] for c in f) < r[1] < max(c[4] + .3 * c[5] for c in f)], conocida, hondo + 1) for f in filas) + '\\end{cases}'
    comunes = [c[5] for c in libres if not c[7] and c[6] not in '∫∑∏√'] or [c[5] for c in libres]
    grande = max(comunes)
    medio = lambda c: c[4] - .3 * c[5]                           # altura del medio de una letra
    alto_de = {}                                                 # «√»: hasta dónde baja
    for n, (x0, y, x1, raiz) in sorted(enumerate(rayas), key=lambda q: -(q[1][2] - q[1][0])):
        if n in usadas:
            continue
        ancho = [c for c in libres if x0 - 1.2 < (c[0] + c[1]) / 2 < x1 + 1.2]
        signo = next((c for c in libres if c[6] == '√' and abs(c[1] - x0) < .35 * c[5] and y - .4 * c[5] < c[3] and c[2] < y + 2.4 * c[5]), None)
        if raiz or signo:
            den = [c for c in ancho if medio(c) > y and c is not signo and not c[7]]
            if not den:
                continue
            bajo = 9e9 if signo else raiz[1] + .6 * grande       # el signo de Cambria Math no dice hasta dónde baja
            den = [c for c in den if medio(c) < bajo]
            if not den:
                continue
            sub = [i for i, r in enumerate(rayas) if i != n and i not in usadas and x0 - 1 < (r[0] + r[2]) / 2 < x1 + 1 and r[2] - r[0] <= x1 - x0 + .5 and y < r[1] < max(c[3] for c in den) + 1]
            dentro = _armar(den, [rayas[i] for i in sub], conocida, hondo + 1)
            usadas.update(sub)
            usadas.add(n)
            izq, cuerpo = signo[0] if signo else raiz[0] - 2, max(c[5] for c in den)
            pie = signo[4] if signo else raiz[1]
            ind = [c for c in libres if c is not signo and c not in den and not c[7] and c[5] < .9 * cuerpo and izq - .75 * c[5] < (c[0] + c[1]) / 2 < x0 + .1 * cuerpo and
                   c[1] > izq - .05 * cuerpo and c[4] < pie - .25 * cuerpo and c[6].isalnum()]      # «³√x»: el índice, sobre el signo
            fuera = set(map(id, den + ind)) | ({id(signo)} if signo else set())
            libres = [c for c in libres if id(c) not in fuera]
            b = collections.Counter(round(c[4], 1) for c in den if c[5] > .95 * cuerpo)
            items.append((izq, x1, None if sub or not b else b.most_common(1)[0][0], cuerpo, '\\sqrt' + ('[' + _armar(ind, [], conocida, hondo + 1) + ']' if ind else '') + '{' + dentro + '}', 'r', None))
            continue
        num = [c for c in ancho if medio(c) < y and not (c[7] and c[3] - c[2] > 0 and any(z[7] and z is not c and abs(z[0] - c[0]) < 1 and medio(z) > y for z in libres))]
        den = [c for c in ancho if medio(c) > y and not (c[7] and any(z[7] and z is not c and abs(z[0] - c[0]) < 1 and medio(z) < y for z in libres))]
        if not num and den and min(c[2] for c in den) < y + .5 * grande:      # barra sobre una letra
            cerca = [c for c in den if c[2] < y + .5 * grande and x0 - .6 < c[0] and c[1] < x1 + 1.5]
            if cerca and max(c[1] for c in cerca) - min(c[0] for c in cerca) > .55 * (x1 - x0):      # si es mucho más larga, es el borde de una tabla
                b = sorted(c[4] for c in cerca)[len(cerca) // 2]
                cerca = [c for c in cerca if abs(c[4] - b) < .3 * grande]
                dentro = _armar(cerca, [], conocida, hondo + 1)
                fuera = set(map(id, cerca))
                libres = [c for c in libres if id(c) not in fuera]
                items.append((min(c[0] for c in cerca), max(c[1] for c in cerca), b, max(c[5] for c in cerca), ('\\bar{' if len(dentro) == 1 else '\\overline{') + dentro + '}', 'l'))
                usadas.add(n)
            continue
        if not num or not den:
            continue
        cuerpo = max(c[5] for c in num + den)
        adentro = [r for i, r in enumerate(rayas) if i != n and i not in usadas and x0 - 1 < (r[0] + r[2]) / 2 < x1 + 1 and r[2] - r[0] <= x1 - x0 + .5]
        largo = max([max(c[1] for c in z) - min(c[0] for c in z) for z in (num, den)] + [r[2] - r[0] + (.5 * cuerpo if r[3] else 0) for r in adentro])
        if largo < .6 * (x1 - x0) - 1:
            continue                                             # la raya es mucho más larga que lo que tiene: el borde de una tabla
        if min(y - c[3] for c in num) > .9 * cuerpo or min(c[2] - y for c in den) > .9 * cuerpo:
            continue                                             # las letras están lejos: es un renglón de una tabla
        arr = [i for i, r in enumerate(rayas) if i != n and i not in usadas and x0 - 1 < (r[0] + r[2]) / 2 < x1 + 1 and r[2] - r[0] <= x1 - x0 + .5]
        a = _armar(num, [rayas[i] for i in arr if rayas[i][1] < y], conocida, hondo + 1)
        b = _armar(den, [rayas[i] for i in arr if rayas[i][1] > y], conocida, hondo + 1)
        usadas.update(arr)
        usadas.add(n)
        fuera = set(map(id, num + den))
        libres = [c for c in libres if id(c) not in fuera]
        items.append((x0, x1, None, cuerpo, '\\frac{' + a + '}{' + b + '}', 'f', y))
    if any(c[6] == '√' for c in libres):
        raise NoSe                                               # una raíz sin su techo
    for o in [c for c in libres if c[6] in '∫∑∏']:               # integral o sumatoria, con lo que lleva abajo y arriba
        if o not in libres:
            continue
        m, v = o[4] - .35 * o[5], {1: [], -1: []}
        for c in libres:
            if c is not o and not c[7] and c[5] < .87 * grande and o[0] - .9 * grande < (c[0] + c[1]) / 2 < o[1] + .35 * grande and abs(medio(c) - m) > .33 * o[5]:
                v[1 if medio(c) < m else -1].append(c)
        for lado in v:                                           # un límite largo sigue de corrido: «n = 1», «x → ∞»
            sigue = True
            while v[lado] and sigue:
                sigue = False
                for c in libres:
                    if c is not o and c not in v[lado] and not c[7] and c[5] < .87 * grande and abs(c[4] - v[lado][0][4]) < .15 * grande and any(
                            -.1 * grande < c[0] - z[1] < .28 * grande or -.1 * grande < z[0] - c[1] < .28 * grande for z in v[lado]):
                        v[lado].append(c)
                        sigue = True
        fuera = set(map(id, v[1] + v[-1])) | {id(o)}
        libres = [c for c in libres if id(c) not in fuera]
        abajo, arriba = _armar(v[-1], [], conocida, hondo + 1), _armar(v[1], [], conocida, hondo + 1)
        items.append((o[0], o[1], None, grande, {'∫': '\\int', '∑': '\\sum', '∏': '\\prod'}[o[6]] + ('_{' + abajo + '}' if abajo else '') + ('^{' + arriba + '}' if arriba else ''), 'g'))
    # los paréntesis altos, hechos de pedazos
    altos = {}
    for c in [c for c in libres if c[7]]:
        k = next((k for k in altos if abs(k[0] - c[0]) < 1.5 and k[1] == c[6]), (c[0], c[6]))
        altos.setdefault(k, []).append(c)
    libres = [c for c in libres if not c[7]]
    for (x, t), v in altos.items():
        if t not in '()[]{}|':
            raise NoSe
        items.append((min(c[0] for c in v), max(c[1] for c in v), None, grande, ('\\left' if t in '([{' else '\\right' if t in ')]}' else '') + ('\\' if t in '{}' else '') + t, 'p'))
    # la línea de base principal
    b0 = None
    if libres:
        cuenta = {}
        for c in libres:
            if c[5] > .8 * grande:
                k = next((k for k in cuenta if abs(k - c[4]) < .12 * grande), c[4])
                cuenta.setdefault(k, []).append(c)
        ejes = [i[6] + .3 * grande for i in items if i[5] == 'f']
        if not cuenta:
            b0 = libres[0][4]
        else:
            cerca = [k for k in cuenta if ejes and min(abs(k - e) for e in ejes) < .4 * grande]
            b0 = max(cerca or cuenta, key=lambda k: (sum(c[5] > .95 * grande for c in cuenta[k]), -min(c[0] for c in cuenta[k])))
            if not cerca and len(cuenta) > 1:                    # «x⁻¹» con el exponente del mismo tamaño: manda lo que está más a la izquierda
                b0 = min((k for k in cuenta if any(c[5] > .95 * grande for c in cuenta[k])), key=lambda k: min(c[0] for c in cuenta[k]))
        for k in cuenta:
            if abs(k - b0) > .95 * grande:                       # dos renglones: no es una sola fórmula
                raise NoSe('dos renglones')
    for c in libres:
        items.append((c[0], c[1], c[4], c[5], c[6], 'l', None))
    fila, arriba, abajo = [], [], []                             # lo que va en el renglón, los exponentes y los subíndices
    for q in items:
        x0, x1, base, tam, t, clase = q[:6]
        if b0 is None or clase in 'pg' or clase == 'r' and base is None:
            fila.append(q)
            continue
        d = base - b0 if base is not None else q[6] + .3 * grande - b0
        if clase == 'f':
            (arriba if d < -.4 * grande else abajo if d > .4 * grande else fila).append(q)
        elif d < -.17 * grande and (tam < .87 * grande or d < -.25 * grande):
            arriba.append(q)
        elif d > .09 * grande and tam < .87 * grande:
            abajo.append(q)
        elif abs(d) > .3 * grande:
            raise NoSe('fuera de renglón', t, round(d, 1))
        else:
            fila.append(q)
    fila.sort(key=lambda q: (round(q[0], 1), q[1]))
    if not fila:
        raise NoSe('sin renglón')
    for a, b in zip(fila, fila[1:]):
        if a[5] != 'p' and b[5] != 'p' and a[1] - b[0] > .55 * min(a[1] - a[0], b[1] - b[0]) + .8 and b[0] - a[0] < .13 * max(a[3], b[3]):
            raise NoSe((a[4], [round(z, 1) for z in a[:2]], b[4], [round(z, 1) for z in b[:2]]))     # dos cosas una encima de la otra
    sube, baja = {}, {}
    for v, d in ((arriba, sube), (abajo, baja)):                 # cada uno, pegado a lo que tiene a la izquierda
        for q in v:
            m = (q[0] + q[1]) / 2
            d.setdefault(max([i for i, z in enumerate(fila) if (z[0] + z[1]) / 2 < m], default=-1), []).append(q)

    def grupo(v):
        letras = [(q[0], q[1], q[2] - .75 * q[3], q[2] + .2 * q[3], q[2], q[3], q[4], False) for q in v if q[5] == 'l']
        return _armar(letras, [], conocida, hondo + 1, [q for q in v if q[5] != 'l'])
    indice = {}
    for i, v in list(sube.items()):                              # «³√x»: el índice de la raíz
        if i + 1 < len(fila) and fila[i + 1][5] == 'r' and max(q[1] for q in v) > fila[i + 1][0] - .05 * grande:
            indice[i + 1] = grupo(sube.pop(i))
    if -1 in sube or -1 in baja:
        raise NoSe('exponente sin base')
    out, palabra = [], []

    def soltar():
        w = ''.join(palabra)
        palabra.clear()
        if w:
            m = FUNCION.fullmatch(w)
            if m and not (len(w) > 4 and m.group(1) and conocida(w)):
                out.extend(m.group(1))
                out.append('\\operatorname{' + m.group(2) + '}' if m.group(2) in ('sen', 'tg', 'cotg', 'cosec', 'arcsen', 'arctg') else '\\' + m.group(2))
                out.extend(m.group(3))
            elif es_texto(w, conocida) and (len(w) > 2 or out and out[-1].startswith('\\text{')) or not w.isascii():
                out.append('\\text{' + w + '}')
            else:
                out.extend(w)
    ant = None
    for i, q in enumerate(fila):
        x0, x1, base, tam, t, clase = q[:6]
        if ant and x0 - max([ant[1]] + [z[1] for z in sube.get(i - 1, []) + baja.get(i - 1, [])]) > 1.15 * grande:
            soltar()
            out.append('\\quad')                                 # un hueco grande: «x²   si x < 1»
        if clase == 'l' and len(t) == 1 and (t.isalpha() and t not in A_LATEX and t.isascii() or t in 'áéíóúñÁÉÍÓÚÑ'):
            if palabra and ant and x0 - ant[1] > .14 * tam:
                soltar()
            palabra.append(t)
        else:
            soltar()
            if clase == 'l' and len(t) == 1 and ord(t) > 0x2000 and t not in A_LATEX and t not in '“”‘’—':
                raise NoSe('signo', t)                           # no sé cómo se escribe
            if i in indice:
                t = t.replace('\\sqrt{', '\\sqrt[' + indice[i] + ']{', 1)
            out.append(A_LATEX.get(t, t) if clase == 'l' and len(t) == 1 else t)
        if i in baja or i in sube:
            soltar()
            if i in baja:
                out.append('_{' + grupo(baja[i]) + '}')
            if i in sube:
                out.append('^{' + grupo(sube[i]) + '}')
        ant = q
    soltar()
    t = _juntar(out).replace('\\cos ec', '\\operatorname{cosec}')
    while re.search(r'\\text\{([^{}]*)\}\\text\{', t):
        t = re.sub(r'\\text\{([^{}]*)\}\\text\{', r'\\text{\1 ', t, count=1)
    t = re.sub(r'(?<=[\w)\]}])\\text\{(?=[^ ])', r'\\text{ ', re.sub(r'(\\text\{[^{}]*[^ {}])\}(?=[\w(\\])', r'\1 }', t))      # «0,15 bajo H»
    t = re.sub(r'\\frac\{\\text\{ ', r'\\frac{\\text{', re.sub(r'\}\{\\text\{ ', r'}{\\text{', t))
    if t.count('\\left') != t.count('\\right'):
        t = t.replace('\\left', '').replace('\\right', '')
    return t


def forma(t):
    """Cómo está armada una fórmula, sin sus letras: cuántas fracciones, raíces y barras."""
    return t.count('frac'), t.count('sqrt'), t.replace('\\vert', '|').replace('\\mid', '|').count('|')


def cerrada(t):
    """¿Están de a pares los paréntesis?"""
    return t.count('(') == t.count(')') and t.count('[') == t.count(']')


def normal(t):
    """Una fórmula sin adornos, para ver si dos lecturas dicen lo mismo."""
    t = re.sub(r'[.,;:]+$', '', funciones(t)).replace('^{\\prime}', "'").replace("^{'}", "'").replace("^{,}", "'")
    for a, b in (('geq', 'ge'), ('leq', 'le'), ('neq', 'ne'), ('lor', 'vee'), ('land', 'wedge'), ('iff', 'Leftrightarrow'), ('rightarrow', 'to'), ('implies', 'Rightarrow'), ('prime', "'")):
        t = re.sub(r'\\' + a + r'(?![a-zA-Z])', lambda _: '\\' + b, t)
    t = re.sub(r'\\(left|right|quad|,|;|!|:)(?![a-z])', '', t).replace('\\overline', '\\bar').replace('\\prime', "'").replace('^{\\circ}', '°').replace('\\varphi', '\\phi').replace('\\cdot', '.').replace('\\vert', '|')
    t = re.sub(r'\\(?:text|operatorname)\{([^{}]*)\}', r'\1', t)
    return re.sub(r'[{}\s]', '', t)


def renglones(v, rayas, al):
    """Separa en renglones las letras de una caja con varias líneas de cuentas. Devuelve las letras de cada uno, de arriba abajo."""
    tramos = []
    if any(q[6] == '{' for q in v) and not any(q[6] == '}' for q in v):
        return [v]                                               # una función por partes
    for n, (x0, y, x1, raiz) in enumerate(rayas):                # una fracción es una sola pieza
        t = [q for q in v if not q[7] and x0 - 1.2 < (q[0] + q[1]) / 2 < x1 + 1.2 and abs(q[4] - .3 * q[5] - y) < 1.25 * al]
        if not raiz and any(q[4] - .3 * q[5] < y for q in t) and any(q[4] - .3 * q[5] > y for q in t):
            tramos.append([min(q[4] - .68 * q[5] for q in t), max(q[4] for q in t)])
    for q in v:
        if not q[7]:
            baja = .2 if q[6] in 'gjpqy(),;[]{}|' else 0
            tramos.append([q[4] - (.68 if q[6] not in 'acemnorsuvwxz=+-−<>' else .48) * q[5], q[4] + baja * q[5] * .6])
    tramos.sort()
    filas = []
    for a, b in tramos:
        if filas and a < filas[-1][1] - .02 * al:
            filas[-1][1] = max(filas[-1][1], b)
        else:
            filas.append([a, b])
    if len(filas) < 2:
        return [v]
    out = [[] for _ in filas]
    for q in v:
        m = (q[2] + q[3]) / 2 if q[7] else q[4] - .3 * q[5]
        out[min(range(len(filas)), key=lambda i: 0 if filas[i][0] <= m <= filas[i][1] else min(abs(m - filas[i][0]), abs(m - filas[i][1])))].append(q)
    out = [f for f in out if f]
    # una raya sola, un exponente o un límite de sumatoria no son un renglón: cada renglón tiene letras del tamaño común
    if any(max(q[5] for q in f) < .8 * al for f in out) or any(q[6] in '∑∏∫√' for q in v):
        return [v]
    return out


OPERA = set('=<>≤≥≠≈±∞→⇒⇔∈∪∩∫√∑∏−+×÷⋅∘∧∨⟺⟹≡∼∂')


def sueltas(cs, vistas, rayas, conocida):
    """Renglones con cuentas que la red no marcó: [[x0, y0, x1, y1]]. cs: las letras de la página."""
    libres = [c for c in cs if c[6].strip() and not any(v[0] - 1 < (c[0] + c[1]) / 2 < v[2] + 1 and v[1] - 1 < (c[2] + c[3]) / 2 < v[3] + 1 for v in vistas)]
    filas = []
    for c in sorted((c for c in libres if not c[7]), key=lambda c: c[4]):
        f = next((f for f in filas[-4:] if abs(f[0][4] - c[4]) < .2 * c[5] and abs(f[0][5] - c[5]) < .15 * c[5]), None)
        if f is None:
            filas.append([c])
        else:
            f.append(c)
    out = []
    for f in filas:
        f.sort()
        al, palabras = f[0][5], []
        for c in f:                                              # en palabras, para saltear el texto común
            if palabras and c[0] - palabras[-1][1] < .14 * al and c[6].isalpha() == palabras[-1][2][-1].isalpha():
                palabras[-1][1], palabras[-1][2] = max(palabras[-1][1], c[1]), palabras[-1][2] + c[6]
            else:
                palabras.append([c[0], c[1], c[6]])
        tramo = []
        for w in palabras + [[9e9, 9e9, 'fin']]:
            if es_texto(w[2], conocida) or w[2] == 'fin' or tramo and w[0] - tramo[-1][1] > 3.2 * al:
                t = ''.join(z[2] for z in tramo)
                if len(t) > 2 and any(z in OPERA for z in t) and sum(z.isalnum() for z in t) >= 2:
                    x0, x1, b = tramo[0][0], max(z[1] for z in tramo), f[0][4]
                    q = [x0 - .5, b - .75 * al, x1 + .5, b + .25 * al]
                    for c in cs:                                 # con sus potencias, subíndices y fracciones
                        if x0 - .2 * al < (c[0] + c[1]) / 2 < x1 + .8 * al and abs(c[4] - .3 * c[5] - (b - .3 * al)) < .85 * al:
                            q[1], q[3] = min(q[1], c[4] - .75 * c[5]), max(q[3], c[4] + .22 * c[5])
                            q[2] = max(q[2], c[1] + .5)
                    out.append(q)
                tramo = [] if es_texto(w[2], conocida) else [w]
            else:
                tramo.append(w)
    return out
