# Mejora de escaneos: girar, separar dobles páginas, enderezar, limpiar fondo y bordes, OCR en castellano.
import pymupdf, numpy as np, cv2, subprocess, tempfile, os, sys, re, json, img2pdf
from PIL import Image
from skimage.filters import threshold_sauvola

def es_texto(im):
    # página de texto (va en blanco y negro) salvo que tenga zonas grandes de grises: fotos, gráficos
    h, w = im.shape; t = 150
    for y in range(0, h - t, t):
        for x in range(0, w - t, t):
            b = im[y:y + t, x:x + t]
            if ((b > 60) & (b < 200)).mean() > .45: return False
    return True
pymupdf.TOOLS.mupdf_display_errors(False)
DPI = 300

def render(p):
    # imagen de la página a 300 ppp en grises (si la página es un escaneo, se toma a su resolución real)
    pix = p.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()

def orientacion(g):
    small = g
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f: cv2.imwrite(f.name, small)
    r = subprocess.run(['tesseract', f.name, '-', '--psm', '0', '--dpi', str(DPI)], capture_output=True, text=True)
    os.unlink(f.name)
    m = re.search(r'Rotate: (\d+)', r.stdout); c = re.search(r'Orientation confidence: ([\d.]+)', r.stdout)
    return (int(m.group(1)) if m else 0), (float(c.group(1)) if c else 0)

def girar(g, rot):
    return {90: cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE), 180: cv2.rotate(g, cv2.ROTATE_180), 270: cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE)}.get(rot, g)

def fondo_parejo(g):
    # divide por el fondo estimado: saca sombras, manchas y amarillo del papel
    k = max(31, (min(g.shape) // 40) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4)
    n = cv2.divide(g, bg, scale=255)
    tinta = np.percentile(n, 1.5)
    lut = np.clip((np.arange(256) - tinta) / max(1, 235 - tinta), 0, 1) ** (2.0 if tinta > 60 else 1.35) * 255
    return lut.astype(np.uint8)[n]

def sin_bordes(g, orig):
    # pinta de blanco las zonas oscuras grandes pegadas al borde (bordes negros, sombra del lomo)
    osc = (cv2.GaussianBlur(orig, (0, 0), 8) < 110).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(osc, 8)
    h, w = g.shape; out = g.copy()
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        toca = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if toca and a > 0.002 * h * w and (bw < 0.25 * w or bh < 0.25 * h or a > 0.15 * h * w):
            out[cv2.dilate((lab == i).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 255
    return out

def sin_franjas(g):
    # franjas oscuras cerca de los bordes (lomo, canto del libro) que no llegan al borde
    h, w = g.shape; out = g.copy()
    osc = (g < 120)
    cols = osc.mean(0); filas = osc.mean(1)
    for xs, lado in ((range(0, int(w * .15)), 'i'), (range(w - 1, int(w * .85), -1), 'd')):
        ult = None
        for x in xs:
            if cols[x] > .35: ult = x
        if ult is not None:
            if lado == 'i': out[:, :ult + 8] = 255
            else: out[:, max(0, ult - 8):] = 255
    for ys, lado in ((range(0, int(h * .08)), 'a'), (range(h - 1, int(h * .92), -1), 'b')):
        ult = None
        for y in ys:
            if filas[y] > .35: ult = y
        if ult is not None:
            if lado == 'a': out[:ult + 8] = 255
            else: out[max(0, ult - 8):] = 255
    return out

def solo_contenido(g):
    # deja el texto y las figuras; blanquea manchas macizas (sombras del lomo, dedos, bordes) y lo de afuera
    h, w = g.shape
    b = (g < 150).astype(np.uint8)
    k = max(9, w // 120)
    m = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_RECT, (k * 2, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.full_like(g, 255); quedan = 0
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 40: continue
        tinta = b[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i].mean()
        borde = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        if tinta > .55 and (borde or bw < .06 * w or bh > .3 * h): continue     # mancha maciza
        if borde and (bw < .05 * w or bh < .05 * h) and tinta > .3: continue
        afuera_x = x + bw < .2 * w or x > .8 * w
        if bh > .2 * h and bw < .025 * w and afuera_x: continue                    # canto del libro, raya vertical
        if (x + bw < .05 * w or x > .95 * w or y + bh < .04 * h or y > .96 * h) and a < 2500: continue   # granulado en el borde
        zona = lab[y:y + bh, x:x + bw] == i
        out[y:y + bh, x:x + bw][zona] = g[y:y + bh, x:x + bw][zona]; quedan += 1
    return rayas(out)

def rayas(out):
    # rayas finas (canto del libro, borde del vidrio) cerca de los costados, aunque estén cortadas
    h, w = out.shape; out = out.copy()
    osc = out < 128
    cols = osc.mean(0)
    for lado in (range(0, int(w * .06)), range(int(w * .94), w)):
        grupo = []
        for x in list(lado) + [None]:
            if x is not None and cols[x] > .12: grupo.append(x); continue
            if grupo and len(grupo) <= 15: out[:, max(0, grupo[0] - 3):grupo[-1] + 4] = 255
            grupo = []
    return out

def binaria(p):
    # blanco y negro por umbral local (Sauvola): aguanta sombras del lomo y papel manchado
    g = cv2.medianBlur(p, 3)
    t = threshold_sauvola(g, window_size=41, k=0.25)
    b = (g < t) & (g < 200)
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    chicos = np.isin(lab, np.nonzero(st[:, 4] < 8)[0])
    b[chicos] = 0
    # puntitos sueltos (granulado de las sombras): se van si no tienen letras cerca
    peq = np.isin(lab, np.nonzero((st[:, 4] >= 8) & (st[:, 4] < 30))[0]) & (b > 0)
    grandes = ((b > 0) & ~peq).astype(np.uint8)
    cerca = cv2.dilate(grandes, np.ones((25, 25), np.uint8)) > 0
    b[peq & ~cerca] = 0
    return np.where(b > 0, 0, 255).astype(np.uint8)

def angulo(g):
    s = 1200 / max(g.shape)
    b = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) < 140).astype(np.uint8)
    if b.sum() < 300: return 0.0
    def score(a):
        M = cv2.getRotationMatrix2D((b.shape[1] / 2, b.shape[0] / 2), a, 1)
        p = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_NEAREST).sum(1).astype(float)
        return ((p[1:] - p[:-1]) ** 2).sum()
    gruesa = max(np.arange(-5, 5.01, .5), key=score)
    return float(max(np.arange(gruesa - .5, gruesa + .51, .1), key=score))

def enderezar(g):
    a = angulo(g)
    if abs(a) < 0.15: return g, 0.0
    M = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), a, 1)
    return cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_CUBIC, borderValue=255), a

def doble(g):
    # ¿dos páginas en una? busca el lomo: franja vertical central con poca tinta entre dos bloques de texto
    h, w = g.shape
    if w < h * 1.15: return None
    b = (binaria(g) == 0).astype(np.uint8)[int(h * .08):int(h * .92)]
    col = cv2.blur(b.sum(0).astype(np.float32).reshape(1, -1), (max(5, w // 100), 1)).ravel()
    zona = slice(int(w * .38), int(w * .62))
    x = int(np.argmin(col[zona])) + zona.start
    izq, der = col[int(w * .1):int(w * .35)].mean(), col[int(w * .65):int(w * .9)].mean()
    if izq > 2.5 * (col[x] + 1) and der > 2.5 * (col[x] + 1): return x
    if (izq > 0) != (der > 0) or min(izq, der) < 0.05 * max(izq, der): return x   # una mitad en blanco
    return None

def recorte(g, margen=0.04):
    b = (g < 160).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(b)
    if len(xs) < 500: return None
    x0, x1 = np.percentile(xs, [.2, 99.8]); y0, y1 = np.percentile(ys, [.2, 99.8])
    h, w = g.shape; m = int(margen * max(h, w))
    return g[max(0, int(y0) - m):min(h, int(y1) + m), max(0, int(x0) - m):min(w, int(x1) + m)]

def mejorar_pagina(g, informe, rot_doc=0):
    rot, conf = orientacion(g)
    if not (rot in (90, 270) and conf > 6): rot = 0   # 180°: tesseract se confunde con letra de impresora de puntos
    if rot: g = girar(g, rot); informe['girada'] = rot
    partes = [g]
    x = doble(g)
    if x is not None:
        partes = [g[:, :x], g[:, x:]]; informe['doble'] = True
    salida = []
    for p in partes:
        gris = fondo_parejo(p)
        foto = not es_texto(gris)
        tenue = np.percentile(p, 2) > 95          # tinta clara: se oscurece y se pasa a blanco y negro con umbral global
        if foto: base = gris
        elif tenue:
            t, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            base = np.where(gris < min(t + 10, 215), 0, 255).astype(np.uint8)
        else: base = binaria(p)
        limpio = solo_contenido(sin_franjas(sin_bordes(base, p)))
        limpio, a = enderezar(limpio)
        if not foto: limpio = np.where(limpio < 150, 0, 255).astype(np.uint8)
        if a: informe.setdefault('angulos', []).append(round(a, 2))
        c = recorte(limpio)
        if c is None: continue          # media página en blanco
        salida.append(c)
    return salida

def ocr_pdf(imgs, destino, tmp):
    pdfs = []
    for i, im in enumerate(imgs):
        f = os.path.join(tmp, f'p{i:04d}.png'); cv2.imwrite(f, im)
        subprocess.run(['tesseract', f, f[:-4], '-l', 'spa', '--dpi', str(DPI), '-c', 'textonly_pdf=0', 'pdf'], capture_output=True, check=True)
        pdfs.append(f[:-4] + '.pdf')
    return pdfs

def mejorar(origen, destino, paginas=None):
    d = pymupdf.open(origen); informe = {'paginas_antes': len(d)}
    imgs = []; inf_pag = []
    # orientación del documento: si la mayoría de las páginas está de costado, se gira todo igual
    rot_doc = 0
    for i in (paginas if paginas is not None else range(len(d))):
        inf = {}; imgs += mejorar_pagina(render(d[i]), inf, rot_doc); inf_pag.append(inf)
    informe['paginas_despues'] = len(imgs)
    informe['giradas'] = sum(1 for x in inf_pag if 'girada' in x)
    informe['dobles'] = sum(1 for x in inf_pag if x.get('doble'))
    informe['enderezadas'] = sum(1 for x in inf_pag if x.get('angulos'))
    # salida: gris limpio a 300 ppp en JPEG + capa de texto de tesseract (se arma con PyMuPDF)
    out = pymupdf.open()
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(imgs):
            f = os.path.join(tmp, f'p{i:04d}')
            cv2.imwrite(f + '.png', im)
            subprocess.run(['tesseract', f + '.png', f, '-l', 'spa', '--dpi', str(DPI), '-c', 'textonly_pdf=1', 'pdf'], capture_output=True, check=True)
            h, w = im.shape
            if set(np.unique(im[::7, ::7])) <= {0, 255}:
                Image.fromarray(np.where(im < 128, 0, 255).astype(np.uint8)).convert('1').save(f + '.tif', compression='group4', dpi=(DPI, DPI))
                img = f + '.tif'
            else:
                cv2.imwrite(f + '.jpg', cv2.resize(im, None, fx=2/3, fy=2/3, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 60])
                img = f + '.jpg'
            lay = img2pdf.get_fixed_dpi_layout_fun((DPI, DPI)) if img.endswith('.tif') else img2pdf.get_layout_fun((w * 72 / DPI, h * 72 / DPI))
            una = pymupdf.open('pdf', img2pdf.convert(img, layout_fun=lay))
            out.insert_pdf(una); pg = out[-1]
            capa = pymupdf.open(f + '.pdf')
            pg.show_pdf_page(pg.rect, capa, 0, overlay=True)
    out.save(destino, garbage=4, deflate=True)
    informe['kb_antes'] = os.path.getsize(origen) // 1024; informe['kb_despues'] = os.path.getsize(destino) // 1024
    return informe

if __name__ == '__main__':
    print(json.dumps(mejorar(sys.argv[1], sys.argv[2]), ensure_ascii=False))
