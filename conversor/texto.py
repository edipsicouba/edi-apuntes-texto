# Pasa un PDF escaneado a texto limpio (Word y PDF "como escrito en Word").
# Gira, separa dobles páginas, endereza, OCR en castellano (tesseract), reconstruye párrafos, títulos,
# notas al pie y figuras, y marca dónde empieza cada página del original para poder citar.
import pymupdf, numpy as np, cv2, subprocess, tempfile, os, re, json, statistics, sys, shutil
from . import imagen as M
from . import orden as O
from .clasificar import es_escaneo
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
pymupdf.TOOLS.mupdf_display_errors(False)
from spellchecker import SpellChecker
DIC = SpellChecker(language='es').word_frequency
# Idioma del OCR: «spa» salvo los textos en francés (lista en idiomas.json), que van con «spa+fra».
# Se fija en cada convertir(); cada proceso convierte un archivo por vez, así que no se pisa entre archivos.
IDIOMA = 'spa'
_DIC_FR = None
def _en_dic(w):
    if w in DIC or (len(w) > 3 and w[:-1] in DIC): return True
    return _DIC_FR is not None and (w in _DIC_FR or (len(w) > 3 and w[:-1] in _DIC_FR))
def palabra_ok(t):
    w = re.sub(r'^[^\wáéíóúñüàâçèêëîïôùûœæ]+|[^\wáéíóúñüàâçèêëîïôùûœæ]+$', '', t.lower())
    return not w or any(c.isdigit() for c in w) or _en_dic(w)
def recortar(ws, lado):
    # saca palabras sueltas sin sentido en la punta del renglón que da al lomo (sombra leída como letras)
    if lado in ('der', None):
        while len(ws) > 1 and not palabra_ok(ws[0]['t']) and ws[0]['conf'] < (90 if lado else 70) and len(ws[0]['t']) <= 7: ws = ws[1:]
    if lado in ('izq', None):
        while len(ws) > 1 and not palabra_ok(ws[-1]['t']) and ws[-1]['conf'] < (90 if lado else 70) and len(ws[-1]['t']) <= 7: ws = ws[:-1]
    return ws
DPI = M.DPI
_NO_XML = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')
def limpio(t):
    # Word no acepta caracteres de control ni sustitutos sueltos (llegan en algunos PDF y, rara vez, del OCR)
    return _NO_XML.sub('', t or '')

def plano(p):
    # ilumina parejo sin endurecer: fondo blanco, tinta como está (entrada para el OCR y para las figuras)
    k = max(31, (min(p.shape) // 40) | 1)
    bg = cv2.morphologyEx(p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4)
    n = cv2.divide(p, bg, scale=255)
    t = np.percentile(n, 1.0)
    lut = np.clip((np.arange(256) - t) / max(1, 245 - t), 0, 1) ** (1.6 if t > 60 else 1.0) * 255
    return lut.astype(np.uint8)[n]

def preparar(g):
    # gira si está de costado y endereza; NO corta: la hoja doble se separa después por las palabras
    rot, conf = M.orientacion(g)
    if rot in (90, 270) and conf > 6: g = M.girar(g, rot)
    b = M.binaria(g)
    a = M.angulo(b)
    if abs(a) >= 0.15:
        R = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), a, 1)
        g = cv2.warpAffine(g, R, (g.shape[1], g.shape[0]), flags=cv2.INTER_CUBIC, borderValue=255)
        b = M.binaria(g)
    # los escaneos de 1 bit traen las sombras en puntitos: suavizados, el OCR lee las letras del lomo
    bitonal = np.isin(g[::5, ::5], [0, 255]).mean() > .7
    ocr_img = plano(cv2.GaussianBlur(g, (0, 0), 1.6)) if bitonal else plano(g)
    # rayas horizontales largas (subrayados a mano, filetes de cuadros): fuera de la imagen que lee el OCR,
    # porque le parten los renglones. La figura conserva todo. Se mide cuánto pesan: mucho subrayado = difícil.
    inv = (b < 128).astype(np.uint8)
    hor = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, g.shape[1] // 25), 1)))
    hor = cv2.dilate(hor, np.ones((5, 3), np.uint8))
    ocr_img = ocr_img.copy(); ocr_img[hor > 0] = 255
    k = max(40, g.shape[1] // 25)
    ver = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    tinta_total = max(1, int(inv.sum()))
    # subrayado a mano: mucha raya horizontal y casi nada vertical (un cuadro con filetes tiene las dos)
    subrayada = float(hor.sum()) / tinta_total > .06 and float(ver.sum()) / tinta_total < .01
    return (ocr_img, plano(g)), b, M.doble(g), subrayada

def lomo(pal, w):
    # columna con menos palabras encima cerca del centro: ahí se separan las dos páginas
    cob = np.zeros(w, np.int32)
    for p in pal: cob[p['x']:p['x'] + p['w']] += 1
    zona = np.arange(int(w * .35), int(w * .65))
    libre = zona[cob[zona] == 0]
    if len(libre):
        # el tramo libre más ancho
        cortes = np.split(libre, np.nonzero(np.diff(libre) > 1)[0] + 1)
        t = max(cortes, key=len); return int(t[len(t) // 2])
    return int(zona[np.argmin(cob[zona])])

def tinta(bb):
    # proporción de tinta en la hoja (sin los bordes, donde suele estar el canto del libro)
    h, w = bb.shape
    c = bb[int(h * .05):int(h * .95), int(w * .05):int(w * .95)]
    return float((c < 128).mean()) if c.size else 0.0

def hojas_de(imgs, b, x, diag=None):
    img, fig = imgs
    h, w = img.shape
    if x is None:
        return [(fig, b, [p for p in ocr(img) if p['conf'] > 10 or len(p['t']) > 2], None)]
    # cada página por separado, con un margen de solapamiento para no cortar palabras en el lomo
    ext = int(.03 * w)
    izq0 = [p for p in ocr(img[:, :x + ext]) if (p['conf'] > 10 or len(p['t']) > 2)]
    # si el corte pasa por el medio de renglones, no era una hoja doble: se lee entera
    cruzan = [p for p in izq0 if p['x'] < x - 3 and p['x'] + p['w'] > x + 3 and p['conf'] > 50 and len(p['t']) > 2]
    if len(cruzan) >= 3:
        if diag is not None: diag['dobles_descartadas'] = diag.get('dobles_descartadas', 0) + 1
        return [(fig, b, [p for p in ocr(img) if p['conf'] > 10 or len(p['t']) > 2], None)]
    izq = [p for p in izq0 if p['x'] + p['w'] / 2 < x]
    der = [dict(p, x=p['x'] - ext) for p in ocr(img[:, x - ext:]) if (p['conf'] > 10 or len(p['t']) > 2) and p['x'] + p['w'] / 2 >= ext]
    # basura del lomo: palabras dudosas pegadas al corte
    izq = [p for p in izq if not (p['conf'] < 50 and p['x'] + p['w'] > x - .06 * w)]
    der = [p for p in der if not (p['conf'] < 50 and p['x'] < .06 * w)]
    out = []
    for (im, bb, ps, lado) in ((fig[:, :x], b[:, :x], izq, 'izq'), (fig[:, x:], b[:, x:], der, 'der')):
        letras = sum(len(p['t']) for p in ps if p['conf'] > 50)
        if letras < 40 and tinta(bb) < .02: continue      # media hoja en blanco o canto
        out.append((im, bb, ps, lado))
    return out

def ocr(img):
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, 'p.png'); cv2.imwrite(f, img)
        r = subprocess.run(['tesseract', f, '-', '-l', IDIOMA, '--psm', '3', '--dpi', str(DPI), 'tsv'], capture_output=True, text=True)
    pal = []
    for l in r.stdout.splitlines()[1:]:
        c = l.split('\t')
        if len(c) < 12 or c[0] != '5' or not limpio(c[11]).strip(): continue
        pal.append(dict(b=int(c[2]), p=int(c[3]), l=int(c[4]), x=int(c[6]), y=int(c[7]), w=int(c[8]), h=int(c[9]), conf=float(c[10]), t=limpio(c[11])))
    return pal

def renglones(pal, lado=None):
    # los pedazos de un mismo renglón visual van juntos (el OCR los parte con los subrayados a mano)
    out = []
    for ln in O.fusionar(O.lineas(pal))[0]:
        k, ws = ln['k'], ln['ws']
        ws = recortar(ws, lado)
        x0 = min(p['x'] for p in ws); x1 = max(p['x'] + p['w'] for p in ws)
        y0 = min(p['y'] for p in ws); y1 = max(p['y'] + p['h'] for p in ws)
        xs = [p['h'] for p in ws if re.fullmatch(r'[acemnorsuvwxz]+[.,;:]?', p['t'])]
        alt = statistics.median(xs) * 1.45 if xs else statistics.median([p['h'] for p in ws if re.search(r'[a-záéíóúñ]', p['t'])] or [p['h'] for p in ws])
        huecos = [ws[i + 1]['x'] - (ws[i]['x'] + ws[i]['w']) for i in range(len(ws) - 1)]
        out.append(dict(k=k, ws=ws, x0=x0, x1=x1, y0=y0, y1=y1, alt=alt, huecos=huecos,
                        conf=sum(p['conf'] for p in ws) / len(ws), txt=' '.join(p['t'] for p in ws)))
    out.sort(key=lambda r: (r['y0'] + r['y1']) / 2)
    return out

def graficos(b):
    # trazos que no son letras: recuadros, flechas, rayas largas
    inv = (b < 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 8)
    h, w = b.shape; cajas = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        borde = x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3
        fina = (bh > .3 * h and bw < .04 * w) or (bw > .5 * w and bh < .02 * h)
        if borde or fina: continue                                 # canto del libro, raya del vidrio
        if (bw > .08 * w or bh > .05 * h) and a / (bw * bh) < .25 and a > 600:
            cajas.append([x, y, x + bw, y + bh])
    return cajas

def unir(c1, c2, m=0):
    return not (c1[2] + m < c2[0] or c2[2] + m < c1[0] or c1[3] + m < c2[1] or c2[3] + m < c1[1])

def pagina(img, b, pal, lado=None, caja=None):
    hh, ww = img.shape
    pal = [p for p in pal if not (p['conf'] < 45 and (p['x'] < .04 * ww or p['x'] + p['w'] > .96 * ww or p['y'] < .03 * hh or p['y'] + p['h'] > .97 * hh))]
    rs = [r for r in renglones(pal, lado) if len(re.sub(r'\W', '', r['txt'])) > 2 or r['conf'] > 70]
    if not rs: return dict(num=None, elems=[], conf=0, palabras=0)
    h, w = img.shape
    mh0 = statistics.median([r['alt'] for r in rs if len(r['ws']) >= 3] or [r['alt'] for r in rs])
    cuerpo0 = [r for r in rs if len(r['ws']) >= 5 and sum(1 for g in r['huecos'] if g > 2.2 * mh0) < 2 and r['conf'] > 70]
    if cuerpo0:
        pares = sorted((r['alt'], len(r['txt'])) for r in cuerpo0); tot = sum(c for _, c in pares); acc = 0
        for alt, c in pares:
            acc += c
            if acc >= tot / 2: mh = alt; break
    else: mh = mh0
    # número de página impreso y encabezado corrido (arriba o abajo, separados del cuerpo)
    num = None; fuera = set()
    for idx in (0, 1, len(rs) - 1, len(rs) - 2):
        if not (0 <= idx < len(rs)): continue
        r = rs[idx]
        if re.fullmatch(r'\d{1,4}', r['txt'].strip()) and (r['y1'] < .14 * h or r['y0'] > .82 * h):
            num = int(r['txt']); fuera.add(idx)
    for idx in (0, 1):
        if idx < len(rs) and idx not in fuera:
            r = rs[idx]
            sig = rs[idx + 1] if idx + 1 < len(rs) else None
            letras = re.sub(r'[^A-Za-zÁÉÍÓÚÑáéíóúñ]', '', r['txt'])
            mayus = letras and sum(c.isupper() for c in letras) / len(letras) > .8
            if r['y1'] < .12 * h and sig and sig['y0'] - r['y1'] > 1.2 * mh and (mayus or r['alt'] < .85 * mh) and len(r['ws']) <= 10:
                m = re.search(r'^\d{1,4}\b|\b\d{1,4}$', r['txt'])
                if m and num is None: num = int(m.group())
                fuera.add(idx)
    # figuras y tablas: trazos gráficos más renglones con columnas separadas o ilegibles
    zonas = [c + ['g'] for c in graficos(b)]
    if caja is not None:   # página a columnas: cada región se queda con las figuras que caen en ella
        zonas = [z for z in zonas if caja[0] <= (z[0] + z[2]) / 2 < caja[2] and caja[1] <= (z[1] + z[3]) / 2 < caja[3]]
    for i, r in enumerate(rs):
        if i in fuera: continue
        tabla = sum(1 for g in r['huecos'] if g > 2.2 * mh) >= 2
        basura = r['conf'] < 35 and len(r['txt']) < 40
        if tabla or (basura and r['x0'] > .05 * w and r['x1'] < .95 * w): zonas.append([r['x0'], r['y0'], r['x1'], r['y1'], 't'])
    fus = []
    for z in zonas:
        for f in fus:
            if unir(f, z, int(2.5 * mh)): f[:4] = [min(f[0], z[0]), min(f[1], z[1]), max(f[2], z[2]), max(f[3], z[3])]; f[4] = f[4] or z[4] == 'g'; break
        else: fus.append(list(z[:4]) + [z[4] == 'g'])
    cambio = True
    while cambio:
        cambio = False
        for i in range(len(fus)):
            for j in range(i + 1, len(fus)):
                if unir(fus[i], fus[j], int(2.5 * mh)):
                    a, c = fus[i], fus.pop(j); fus[i] = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3]), a[4] or c[4]]; cambio = True; break
            if cambio: break
    def normales(f):
        return sum(1 for i, r in enumerate(rs) if i not in fuera and r['conf'] >= 60 and sum(1 for g in r['huecos'] if g > 2.2 * mh) < 2
                   and f[0] <= (r['x0'] + r['x1']) / 2 <= f[2] and f[1] <= (r['y0'] + r['y1']) / 2 <= f[3])
    # figuras cercanas (recuadro, flechas, tabla debajo): una sola
    cambio = True
    while cambio:
        cambio = False
        for i in range(len(fus)):
            for j in range(i + 1, len(fus)):
                a, c = fus[i], fus[j]
                solapa = min(a[2], c[2]) - max(a[0], c[0]) > .5 * min(a[2] - a[0], c[2] - c[0])
                hueco = max(a[1], c[1]) - min(a[3], c[3])
                if solapa and hueco < 6 * mh and (a[4] or c[4]):
                    fus[i] = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3]), True]; fus.pop(j); cambio = True; break
            if cambio: break
    figs = [f[:4] for f in fus if (f[3] - f[1]) > 2.5 * mh and (f[2] - f[0]) > .1 * w and (f[4] or normales(f) <= 2) and normales(f) <= 6]
    # rótulos de la figura (palabras sueltas arriba, abajo o al costado)
    for _ in range(3):
        for f in figs:
            for i, r in enumerate(rs):
                if i in fuera or len(r['ws']) > 4: continue
                cerca_v = r['y1'] > f[1] - 2 * mh and r['y0'] < f[3] + 2 * mh
                cerca_h = r['x1'] > f[0] - 3 * mh and r['x0'] < f[2] + 3 * mh
                if cerca_v and cerca_h:
                    f[:] = [min(f[0], r['x0']), min(f[1], r['y0']), max(f[2], r['x1']), max(f[3], r['y1'])]
    def en_fig(r):
        cy = (r['y0'] + r['y1']) / 2; cx = (r['x0'] + r['x1']) / 2
        return any(f[0] - mh <= cx <= f[2] + mh and f[1] - mh <= cy <= f[3] + mh for f in figs)
    # cuerpo y notas al pie
    cuerpo = [r for i, r in enumerate(rs) if i not in fuera and not en_fig(r)]
    izq = np.percentile([r['x0'] for r in cuerpo], 10) if cuerpo else 0
    der = np.percentile([r['x1'] for r in cuerpo], 90) if cuerpo else w
    notas_desde = None
    for i in range(1, len(cuerpo)):
        hueco = cuerpo[i]['y0'] - cuerpo[i - 1]['y1']
        resto = cuerpo[i:]
        if cuerpo[i]['y0'] > .6 * h and hueco > 1.0 * mh and np.percentile([r['alt'] for r in resto], 85) < .9 * mh:
            notas_desde = i; break
    elems = []; par = None
    def cerrar():
        nonlocal par
        if par: elems.append(par); par = None
    for i, r in enumerate(cuerpo):
        nota = notas_desde is not None and i >= notas_desde
        txt = r['txt']
        letras = re.sub(r'[^A-Za-zÁÉÍÓÚÑáéíóúñ]', '', txt)
        sig = cuerpo[i + 1] if i + 1 < len(cuerpo) else None
        aislado = ((prev_ := cuerpo[i - 1] if i else None) is None or r['y0'] - prev_['y1'] > .9 * mh or re.search(r'[.:?!»”"]$', prev_['txt'])) and \
                  (sig is None or sig['y0'] - r['y1'] > .9 * mh or sig['x0'] - izq > 1.2 * mh)
        corto = len(r['ws']) <= 9 and (r['x1'] - r['x0']) < .7 * (der - izq) and not re.search(r'[.,;:]$', txt) and re.match(r'[A-ZÁÉÍÓÚÑ0-9¿]', txt)
        titulo = not nota and not re.search(r'[.,;:]$', txt) and ((r['alt'] > 1.5 * mh and 2 <= len(r['ws']) <= 12 and (r['x1'] - r['x0']) < .85 * (der - izq)) or (letras and len(letras) > 3 and sum(c.isupper() for c in letras) / len(letras) > .85 and len(r['ws']) <= 10)
                              or (corto and aislado and r['x0'] - izq < 1.2 * mh))
        prev = cuerpo[i - 1] if i else None
        nuevo = (par is None or titulo or (par and par['tipo'] == 'titulo') or nota != (par['tipo'] == 'nota')
                 or (r['x0'] - izq > 1.2 * mh and (r['x1'] - r['x0']) < (der - izq) * .97 and (prev is None or r['x0'] - prev['x0'] > 1.0 * mh))
                 or (prev and r['y0'] - prev['y1'] > 1.1 * mh)
                 or (prev and prev['x1'] < der - 3 * mh and re.search(r'[.:?!»”"]$', prev['txt']))
                 # renglón anterior corto y este empieza con mayúscula, número o viñeta: lista, opciones, diálogo
                 or (prev and prev['x1'] < der - 6 * mh and re.match(r'[A-ZÁÉÍÓÚÑ¿¡"“«(0-9•\-–]', txt)))
        # renglón que sigue al anterior: palabra cortada o empieza en minúscula sin punto antes
        if nuevo and par and par['tipo'] == 'parrafo' and not titulo and not nota and prev and prev['y0'] < r['y0'] and r['y0'] - prev['y1'] < 1.1 * mh:
            if re.search(r'[A-Za-zÁÉÍÓÚÑáéíóúñ][-¬]$', prev['txt']) or (re.match(r'[a-záéíóúñ(«“"]', txt) and not re.search(r'[.:?!»”"]$', prev['txt'])):
                nuevo = False
        if nuevo:
            cerrar(); par = dict(tipo='titulo' if titulo else ('nota' if nota else 'parrafo'), txt=txt, x0=r['x0'])
        else:
            a = par['txt']
            if re.search(r'[A-Za-zÁÉÍÓÚÑáéíóúñ][-¬]$', a) and re.match(r'[a-záéíóúñ]', txt): par['txt'] = a[:-1] + txt
            else: par['txt'] = a + ' ' + txt
    cerrar()
    # figuras en su lugar (por altura)
    for f in figs:
        pad = int(mh)
        x0, y0, x1, y1 = max(0, f[0] - pad), max(0, f[1] - pad), min(w, f[2] + pad), min(h, f[3] + pad)
        elems.append(dict(tipo='figura', img=img[y0:y1, x0:x1], y=y0))
    # orden por posición: los párrafos ya vienen ordenados; insertar figuras según y
    orden = []
    ys = {id(e): e.get('y', None) for e in elems}
    figs_e = sorted([e for e in elems if e['tipo'] == 'figura'], key=lambda e: e['y'])
    texto_e = [e for e in elems if e['tipo'] != 'figura']
    # posición vertical aproximada de cada párrafo: la del primer renglón que coincide
    pos = []
    for e in texto_e:
        r = next((r for r in cuerpo if e['txt'].startswith(r['txt'][:15])), None)
        pos.append(r['y0'] if r else 0)
    for e, y in zip(texto_e, pos):
        while figs_e and figs_e[0]['y'] < y and e['tipo'] != 'nota': orden.append(figs_e.pop(0))
        orden.append(e)
    notas_pos = [i for i, e in enumerate(orden) if e['tipo'] == 'nota']
    k = notas_pos[0] if notas_pos else len(orden)
    for j, f in enumerate(figs_e): orden.insert(k + j, f)
    confs = [p['conf'] for p in pal if p['conf'] >= 0]
    return dict(num=num, elems=orden, conf=sum(confs) / max(1, len(confs)), palabras=len(pal))

def pagina_digital(p):
    # página que ya tiene texto real (PDF mixto): se toma el texto tal cual, sin OCR
    dd = p.get_text('dict'); H = p.rect.height
    bloques = []
    for b in dd['blocks']:
        if b['type'] == 1:
            r = pymupdf.Rect(b['bbox'])
            if r.width * r.height > .08 * p.rect.width * H:
                pix = p.get_pixmap(dpi=200, clip=r, colorspace=pymupdf.csGRAY)
                img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
                bloques.append(dict(tipo='figura', img=img, y=r.y0, dpi=200))
            continue
        lineas, tams = [], []
        for l in b['lines']:
            t = limpio(''.join(sp['text'] for sp in l['spans'])).strip()
            if t: lineas.append(t); tams += [sp['size'] for sp in l['spans'] if sp['text'].strip()]
        if not lineas: continue
        txt = lineas[0]
        for t in lineas[1:]:
            txt = txt[:-1] + t if re.search(r'[A-Za-zÁÉÍÓÚÑáéíóúñ]-$', txt) and re.match(r'[a-záéíóúñ]', t) else txt + ' ' + t
        bloques.append(dict(tipo='texto', txt=txt, y=b['bbox'][1], y1=b['bbox'][3], tam=statistics.median(tams) if tams else 10))
    textos = [b for b in bloques if b['tipo'] == 'texto']
    if not textos: return dict(num=None, elems=bloques, conf=100, palabras=0)
    base = statistics.median([b['tam'] for b in textos for _ in range(max(1, len(b['txt']) // 80))])
    num = None; elems = []
    for b in bloques:
        if b['tipo'] == 'figura': elems.append(b); continue
        corto = len(b['txt']) < 80
        if corto and (b['y'] < .07 * H or b['y1'] > .93 * H):
            m = re.fullmatch(r'\D{0,40}?(\d{1,4})\D{0,40}', b['txt'])
            if m and num is None: num = int(m.group(1))
            continue                                    # encabezado o pie de página
        tipo = 'titulo' if (b['tam'] > 1.2 * base and len(b['txt'].split()) <= 14) else ('nota' if b['tam'] < .85 * base and b['y'] > .6 * H else 'parrafo')
        elems.append(dict(tipo=tipo, txt=b['txt']))
    return dict(num=num, elems=elems, conf=100, palabras=sum(len(b['txt'].split()) for b in textos), digital=True)

def convertir(origen, destino_docx, titulo, paginas=None, idioma='spa'):
    global IDIOMA, _DIC_FR
    IDIOMA = idioma or 'spa'
    if 'fra' in IDIOMA and _DIC_FR is None: _DIC_FR = SpellChecker(language='fr').word_frequency
    d = pymupdf.open(origen)
    hojas = []
    diag = dict(paginas_columnas=0, paginas_imagen=0, dobles_descartadas=0, paginas_subrayadas=0, paginas_escaneadas=0)
    for i in (paginas if paginas is not None else range(len(d))):
        if not es_escaneo(d[i]) and len(d[i].get_text().strip()) > 200:
            hojas.append(pagina_digital(d[i])); continue
        img, b, doble, rayas = preparar(M.render(d[i]))
        if rayas: diag['paginas_subrayadas'] += 1
        diag['paginas_escaneadas'] += 1
        for im, bb, ps, lado in hojas_de(img, b, doble, diag):
            H, W = im.shape
            regs = O.dividir(ps, W, H)
            if len(regs) > 1: diag['paginas_columnas'] += 1
            parte = []
            for k, (ws, caja, col) in enumerate(regs):
                hj = pagina(im, bb, ws, lado, caja if col else None)
                hj['misma'] = k > 0                   # sigue siendo la misma página del original (otra columna)
                parte.append(hj)
            # página que es casi toda imagen (lámina, foto, cuadro): va entera como figura, no se pierde
            if sum(hj['palabras'] for hj in parte) < 25 and tinta(bb) >= .02:
                rec = M.recorte(im)
                parte = [dict(num=None, elems=[dict(tipo='figura', img=rec if rec is not None else im, y=0)], conf=0, palabras=0, imagen=True, misma=False)]
                diag['paginas_imagen'] += 1
            hojas.extend(parte)
    # encabezados y pies que se repiten en muchas páginas (editorial, título del libro): fuera
    def clave(t): return re.sub(r'[^a-záéíóúñ]', '', t.lower())[:40]
    from collections import Counter
    rep = Counter(clave(e['txt']) for hj in hojas for e in hj['elems'] if e['tipo'] != 'figura' and len(e['txt']) < 70)
    for hj in hojas:
        hj['elems'] = [e for e in hj['elems'] if e['tipo'] == 'figura' or len(e['txt']) >= 70 or rep[clave(e['txt'])] < 3 or not clave(e['txt'])]
    # numeración del original: completa huecos a partir de los números detectados
    grupo, g = [], -1
    for hj in hojas:
        if not hj.get('misma'): g += 1
        grupo.append(g)
    por_grupo = {}
    for hj, gg in zip(hojas, grupo):
        if hj['num'] is not None and gg not in por_grupo: por_grupo[gg] = hj['num']
    gnums = [por_grupo.get(gg) for gg in range(g + 1)]
    for i, n in enumerate(gnums):
        if n is None:
            ant = next(((j, gnums[j]) for j in range(i - 1, -1, -1) if gnums[j] is not None), None)
            gnums[i] = ant[1] + (i - ant[0]) if ant else None
    nums = [gnums[gg] for gg in grupo]
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.3); sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(2.0)
    st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    pf = st.paragraph_format; pf.space_after = Pt(6); pf.line_spacing = 1.15
    enc = sec.header.paragraphs[0]; enc.text = 'Apuntes digitales · EDI Psicología UBA'
    enc.runs[0].font.size = Pt(8); enc.runs[0].font.color.rgb = RGBColor(0xFF, 0x66, 0x00)
    t = doc.add_paragraph(); r = t.add_run(limpio(titulo)); r.bold = True; r.font.size = Pt(16)
    av = doc.add_paragraph(); r = av.add_run('Versión en texto hecha a partir del escaneo. Los números entre corchetes indican dónde empieza cada página del original, para citar. Puede haber errores de reconocimiento: ante una duda, mirá el escaneo original.')
    r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    ultimo = None; notas = []
    def marca(p, n):
        r = p.add_run(f' [{n}] ' if n is not None else ' [·] '); r.font.size = Pt(8); r.font.color.rgb = RGBColor(0x6A, 0x32, 0xC9)
    for hj, n in zip(hojas, nums):
        primero = True
        marcar = not hj.get('misma')       # otra columna de la misma página: sin marca nueva
        for e in hj['elems']:
            if e['tipo'] == 'figura':
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f: cv2.imwrite(f.name, e['img'])
                ancho = min(16.4, e['img'].shape[1] / e.get('dpi', DPI) * 2.54)
                if primero and marcar: m = doc.add_paragraph(); marca(m, n)
                primero = False
                doc.add_picture(f.name, width=Cm(ancho)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                os.unlink(f.name); ultimo = None; continue
            if e['tipo'] == 'nota':
                notas.append((n, e['txt'])); continue
            sigue = (primero and ultimo is not None and e['tipo'] == 'parrafo' and re.match(r'[a-záéíóúñ,;]', e['txt'])
                     and not re.search(r'[.:?!»”"]$', ultimo.text.strip()))
            if sigue:
                corte = re.search(r'(\S+)[-¬]$', ultimo.text.strip())
                if corte and re.match(r'[a-záéíóúñ]', e['txt']):
                    frag = corte.group(1)
                    for run in reversed(ultimo.runs):
                        tt = run.text.rstrip()
                        if tt.endswith(frag + '-') or tt.endswith(frag + '¬'):
                            run.text = tt[:len(tt) - len(frag) - 1].rstrip() + ' '; break
                    if marcar: marca(ultimo, n)
                    else: ultimo.add_run(' ')
                    ultimo.add_run(frag + e['txt'])
                else:
                    if marcar: marca(ultimo, n)
                    else: ultimo.add_run(' ')
                    ultimo.add_run(e['txt'])
            else:
                if e['tipo'] == 'titulo':
                    p = doc.add_paragraph(); 
                    if primero and marcar: marca(p, n)
                    rr = p.add_run(e['txt']); rr.bold = True; rr.font.size = Pt(13)
                    p.paragraph_format.space_before = Pt(10); p.paragraph_format.keep_with_next = True
                else:
                    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    if primero and marcar: marca(p, n)
                    p.add_run(e['txt']); p.paragraph_format.first_line_indent = Cm(0.6)
                ultimo = p
            primero = False
        if primero and marcar:  # página sin texto reconocido
            m = doc.add_paragraph(); marca(m, n); ultimo = None
    if notas:
        doc.add_paragraph().add_run('Notas').bold = True
        for n, tx in notas:
            p = doc.add_paragraph(); rr = p.add_run(f'[{n}] ' if n else ''); rr.font.size = Pt(8); rr.font.color.rgb = RGBColor(0x6A, 0x32, 0xC9)
            r2 = p.add_run(tx); r2.font.size = Pt(10)
    doc.save(destino_docx)
    ocr = [hj for hj in hojas if not hj.get('digital') and hj['palabras'] >= 30]
    conf = sum(hj['conf'] * hj['palabras'] for hj in ocr) / max(1, sum(hj['palabras'] for hj in ocr)) if ocr else 100
    flojas = sum(1 for hj in ocr if hj['conf'] < 85) / max(1, len(ocr))
    subr = diag['paginas_subrayadas'] / max(1, diag['paginas_escaneadas'])
    # «blando»: algunas páginas flojas (con buena confianza general) o subrayados. No alcanza para dejar el escaneo:
    # decide el semáforo (si el texto sale verde, se sube). Confianza general < 88 sí deja el escaneo.
    motivo, blando = '', False
    if bool(ocr) and (conf < 88 or flojas > .25):
        motivo, blando = f'lectura floja: {int(flojas * 100)} % de páginas flojas', conf >= 88
    elif subr >= .35:
        motivo, blando = f'subrayados o marcas a mano en {int(subr * 100)} % de las páginas', True
    return dict(paginas_original=len(d), paginas_libro=g + 1, confianza=round(conf, 1), palabras=sum(hj['palabras'] for hj in hojas),
                numeradas=sum(1 for x in gnums if x is not None), flojas=round(flojas, 2),
                dificil=bool(motivo), blando=blando, motivo=motivo, **diag)

def a_pdf(docx, carpeta):
    # perfil propio de LibreOffice por proceso: varios a la vez no se pisan
    perfil = 'file://' + os.path.join(tempfile.gettempdir(), f'lo_{os.getpid()}')
    subprocess.run(['soffice', f'-env:UserInstallation={perfil}', '--headless', '--convert-to', 'pdf', '--outdir', carpeta, docx],
                   capture_output=True, timeout=900)

if __name__ == '__main__':
    o, dst, tit = sys.argv[1], sys.argv[2], sys.argv[3]
    pags = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
    print(json.dumps(convertir(o, dst, tit, pags), ensure_ascii=False))
    a_pdf(dst, os.path.dirname(os.path.abspath(dst)))
