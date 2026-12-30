"""Programa 3 · «escaneo mejorado» (desde el 21/12/2026).

Para los escaneos. La página que se ve es la del original: nada se vuelve a tipear, así que no puede aparecer una
palabra mal leída. Cambia lo de afuera del texto: una página por hoja (las hojas dobles de un libro se separan por
el lomo), cada página derecha y al derecho, márgenes parejos, todas del mismo tamaño, sin páginas en blanco y,
debajo de la imagen, una capa de texto invisible para buscar, seleccionar y copiar.

Dos reglas:
  1. Ninguna operación borra tinta de adentro de la página. Solo se gira, se mueve y se recorta por afuera del
     contenido: la caja de contenido de cada página queda siempre entera.
  2. Si la hoja del original es una sola imagen (lo habitual en un escaneo), esa imagen NO se vuelve a comprimir:
     la página nueva muestra la misma imagen del archivo original, acomodada con una matriz (giro, corte, posición)
     y un recorte. Calidad idéntica y el archivo pesa casi lo mismo. Si no se puede (varias imágenes por hoja,
     texto visible encima, imagen espejada), la hoja se dibuja de nuevo.

Uso:  mejorar(origen, destino, idioma='spa', titulo='') -> dict con lo que se hizo (y 'problema' si no sirve).
"""
import concurrent.futures as cf
import math
import os
import re
import subprocess
import tempfile
import time

import cv2
import img2pdf
import numpy as np
import pymupdf
from PIL import Image

try:
    from . import semaforo
except ImportError:                                   # pruebas: escaneo.py importado suelto
    import semaforo

pymupdf.TOOLS.mupdf_display_errors(False)
DPI = 300
PROGRAMA = 3
MARCA = 'Apuntes digitales | EDI Psicología UBA'
NARANJA = (1, 0.27, 0)                     # #FF4500
MARGEN, ARRIBA = 75, 120                   # píxeles a 300 ppp: 6,4 mm a los costados y abajo, 10 mm arriba
UMBRAL_PARECIDO = 0.85                     # cada página terminada se compara con la que debía salir
UMBRAL_GENERAL = 0.945                     # o, si el detalle no alcanza, con el dibujo general de la página
PISO_GENERAL = 0.88                        # menos que esto en el dibujo general: falta o sobra un pedazo de página
HILOS = max(1, (os.cpu_count() or 2))


# ---------------------------------------------------------------- 1. cada hoja del PDF, tal como se ve
def _sello(pg, ims):
    """La propaganda «Escaneado con CamScanner» que esa aplicación agrega al pie como una segunda imagen: apaisada,
    chica, abajo y fuera de la foto. Devuelve (su xref, dónde está) o None. No es parte del texto."""
    if len(ims) != 2:
        return None
    try:
        lugar = {im[0]: pg.get_image_rects(im[0]) for im in ims}
        for im, otra in (ims, ims[::-1]):
            if len(lugar[im[0]]) != 1 or len(lugar[otra[0]]) != 1 or not 8.5 < im[2] / max(1, im[3]) < 10.5:
                continue
            r, foto = lugar[im[0]][0], lugar[otra[0]][0]
            hoja_ = pg.rect.get_area()
            if r.get_area() < .03 * hoja_ and foto.get_area() > .3 * hoja_ and (r & foto).get_area() < .3 * r.get_area():
                return im[0], r
    except Exception:
        pass
    return None


def _cuartos(pg, xref, minimo=.5):
    """Cuántos cuartos de vuelta (como np.rot90) lleva la imagen guardada para quedar como se ve la página, y el
    tamaño real de la imagen en puntos. Sale de la matriz con que el PDF ubica la imagen y del giro de la página.
    None si está espejada, torcida de más o no cubre la hoja."""
    r = pg.get_image_rects(xref, transform=True)
    if len(r) != 1:
        return None
    caja_, m = r[0]
    if m.a * m.d - m.b * m.c <= 0:                                             # espejada
        return None
    tot = (math.degrees(math.atan2(m.b, m.a)) + pg.rotation) % 360             # giro horario total
    q = int(round(tot / 90)) % 4
    if abs(((tot - q * 90 + 180) % 360) - 180) > 8:                            # no es un cuarto de vuelta
        return None
    c = pg.cropbox
    if (caja_ & c).get_area() < minimo * c.get_area():                        # una figura chica, no la hoja
        return None
    return {0: 0, 1: 3, 2: 2, 3: 1}[q], (math.hypot(m.a, m.b), math.hypot(m.c, m.d)), caja_


def _parecido(g, v):
    """Parecido entre dos vistas de la misma hoja, mirando los bloques (márgenes, párrafos): aguanta corrimientos."""
    c = cv2.GaussianBlur(cv2.resize(g, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 4)
    w = cv2.GaussianBlur(v.astype(np.float32), (0, 0), 4)
    a, b = c - c.mean(), w - w.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _letras(pg):
    """Letras visibles e invisibles (capa de OCR vieja) de la hoja."""
    vis = inv = 0
    try:
        for s in pg.get_texttrace():
            n = len(s.get('chars', ()))
            if s.get('type', 0) == 3 or s.get('opacity', 1) == 0:
                inv += n
            else:
                vis += n
    except Exception:
        pass
    return vis, inv


def _decodificar(d, xref):
    """La imagen guardada, en grises. Primero como viene (rápido); si no, con MuPDF (JBIG2, CCITT, JPX, CMYK…)."""
    try:
        g = cv2.imdecode(np.frombuffer(d.extract_image(xref)['image'], np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is not None and g.size:
            return g
    except Exception:
        pass
    try:
        pix = pymupdf.Pixmap(d, xref)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        if pix.n != 1:
            pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
    except Exception:
        return None


MARCAS = ('fill-text', 'stroke-text', 'fill-path', 'stroke-path', 'fill-image', 'fill-imgmask', 'fill-shade')


def _tapada(pg, sello=None):
    """¿Se ve algo más que la imagen? Algo dibujado después, encima (un cuadro blanco que tapa, un subrayado, texto),
    o antes pero fuera de la imagen y que no sea blanco. Entonces la hoja no se muestra con la imagen sola."""
    log = pg.get_bboxlog()
    if sello:
        log = [x for x in log if not (x[0] == 'fill-image' and abs(pymupdf.Rect(x[1]) - sello[1]) < 3)]
    k = next((i for i, (t, _) in enumerate(log) if t in ('fill-image', 'fill-imgmask')), None)
    if k is None:
        return True
    R = pymupdf.Rect(log[k][1])
    minimo = .0005 * max(1.0, pg.rect.get_area())
    for t, r in log[k + 1:]:
        if t in MARCAS and (pymupdf.Rect(r) & pg.rect).get_area() > minimo:
            return True
    for x in pg.get_drawings():
        if x['rect'] in R or (x['rect'] & pg.rect).get_area() <= minimo:
            continue
        blanco = x.get('fill') is not None and min(x['fill']) > .97 and x.get('color') is None
        if not blanco:
            return True
    return False


def hoja(d, i):
    """La hoja i (ver _hoja) y, si es una fotocopia en blanco y negro con trama, dónde está."""
    h = _hoja(d, i)
    h['trama'] = trama(h['img']) if h['bn'] and not h.get('oscura') else None
    return h


def _hoja(d, i):
    """La hoja i como imagen en grises a 300 ppp (0 = tinta), tal como se ve, y cómo se va a mostrar:
      'directa'  la imagen original de la hoja, sin recomprimir (y sin la capa de OCR vieja que tuviera);
      'forma'    la hoja original entera (varias imágenes, texto encima…), también sin recomprimir;
      'dibujada' la hoja dibujada de nuevo y comprimida (solo si trae una capa de OCR vieja y no es una sola imagen)."""
    pg = d[i]
    ims = pg.get_images(full=True)
    sello = _sello(pg, ims)
    if sello:
        ims = [im for im in ims if im[0] != sello[0]]
    vis, inv = _letras(pg)
    if len(ims) == 1 and not ims[0][1] and vis <= 40 and not _tapada(pg, sello):
        try:
            xref = ims[0][0]
            q = _cuartos(pg, xref, .3 if sello else .5)
            g = _decodificar(d, xref) if q else None
            if g is not None:
                k, (ancho_pt, alto_pt), caja_ = q
                Hs, Ws = g.shape
                zona = (caja_ * pg.rotation_matrix) & pg.rect                  # donde está la imagen, en la hoja
                pix = pg.get_pixmap(dpi=36, colorspace=pymupdf.csGRAY, clip=zona)
                v = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
                s1, s2 = _parecido(np.rot90(g, k), v), _parecido(np.rot90(g, k + 2), v)
                if abs(s1) + .05 >= abs(s2) and v.mean() > 90:
                    bn = d.xref_get_key(xref, 'BitsPerComponent')[1] == '1' or d.xref_get_key(xref, 'ImageMask')[1] == 'true'
                    directa = dict(Ws=Ws, Hs=Hs, k=k, esc=1.0, ox=0, oy=0, xref=xref)
                    g = np.ascontiguousarray(np.rot90(g, k))
                    dpi = (Ws / ancho_pt + Hs / alto_pt) * 36
                    if abs(dpi - DPI) > 6:                                     # el análisis se hace siempre a 300 ppp
                        f = DPI / dpi
                        directa['esc'] = f
                        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
                    # solo la parte de la imagen que se ve en la hoja (algunas imágenes se pasan del borde)
                    Ri = caja_ * pg.rotation_matrix
                    gH, gW = g.shape
                    sx, sy = gW / Ri.width, gH / Ri.height
                    x0, y0 = int(round(max(0, -Ri.x0) * sx)), int(round(max(0, -Ri.y0) * sy))
                    x1 = int(round(min(Ri.width, pg.rect.width - Ri.x0) * sx))
                    y1 = int(round(min(Ri.height, pg.rect.height - Ri.y0) * sy))
                    if x1 - x0 < gW * .5 or y1 - y0 < gH * .5:
                        raise ValueError('la imagen casi no se ve')
                    g = np.ascontiguousarray(g[y0:y1, x0:x1])
                    directa.update(ox=x0, oy=y0)
                    s1 = _parecido(g, v)
                    if abs(s1) < .5:
                        raise ValueError('no coincide con lo que se ve')
                    if s1 < 0:
                        g = 255 - g                                            # guardada al revés (se ve bien igual)
                    if bn:
                        g = np.where(g < 128, 0, 255).astype(np.uint8)
                    if (g < 128).mean() > .5:                                  # negativo de verdad: mejor de otra forma
                        raise ValueError('negativo')
                    return dict(img=g, bn=bn, directa=directa, modo='directa')
        except Exception:
            pass
    pix = pg.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
    oscura = bool(g.mean() < 110)                                              # una tapa con foto, un fondo negro
    bn = float(((g < 40) | (g > 215)).mean()) > .97
    if ims and not bn and vis <= 40:                                           # imágenes de 1 bit: es blanco y negro
        try:
            bn = all(d.xref_get_key(im[0], 'BitsPerComponent')[1] == '1' or d.xref_get_key(im[0], 'ImageMask')[1] == 'true'
                     for im in ims)
        except Exception:
            pass
    ppp = 0.0                                                                  # resolución de las imágenes de la hoja
    for im in ims:
        try:
            for r in pg.get_image_rects(im[0]):
                if r.width > 20:
                    ppp = max(ppp, im[2] / (r.width / 72))
        except Exception:
            pass
    return dict(img=np.where(g < 128, 0, 255).astype(np.uint8) if bn else g, bn=bn, directa=None, oscura=oscura,
                modo='dibujada' if inv > 40 else 'forma', pts=(pg.rect.width, pg.rect.height), ppp=round(ppp))


def trama(g):
    """En las fotocopias en blanco y negro, lo oscuro que rodea al libro (el vidrio sin tapar) queda como una trama de
    puntitos al azar, pareja y pegada al borde de la hoja. Devuelve dos máscaras (la mancha, y la mancha con 6 mm más
    alrededor) o None si no hay. Las fotos y los recuadros grises no cuentan: no llegan al borde o no son parejos.
    Sirve para medir (lomo, giro, recorte, página en blanco); la imagen que se muestra no se toca."""
    t = (g < 128).astype(np.uint8) * 255
    tam = (max(1, t.shape[1] // 72), max(1, t.shape[0] // 72))                 # ventanas de 6 mm
    achicar = lambda a: cv2.resize(a, tam, interpolation=cv2.INTER_AREA) / 255.0
    cx, cy, d = achicar(cv2.absdiff(t[:, 1:], t[:, :-1])), achicar(cv2.absdiff(t[1:], t[:-1])), achicar(t)
    segura = (np.minimum(cx, cy) > .18) & (d > .25) & (d < .7)
    if segura.mean() < .06:
        return None
    vecina = segura | ((cx + cy > .2) & (d > .3))                              # donde la trama tiene rayas; el texto tiene menos tinta
    n, lab, st, _ = cv2.connectedComponentsWithStats(vecina.astype(np.uint8), connectivity=8)
    m = np.zeros(vecina.shape, np.uint8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        zona = (lab == i) & segura
        if zona.sum() < .06 * m.size or not (x == 0 or y == 0 or x + bw == tam[0] or y + bh == tam[1]):
            continue
        if np.median(np.abs(d[zona] - np.median(d[zona]))) <= .05:             # pareja: no es una foto
            m[lab == i] = 1
    m = cv2.morphologyEx(cv2.copyMakeBorder(m, 3, 3, 3, 3, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))[3:-3, 3:-3]
    m = np.ascontiguousarray(m)
    if not m.any():
        return None
    grande = lambda a: cv2.resize(a, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return grande(m), grande(cv2.dilate(m, np.ones((3, 3), np.uint8)))


def _sin(g, mascara):
    if mascara is None:
        return g
    g = g.copy()
    g[mascara] = 255
    return g


# ---------------------------------------------------------------- 2. al derecho (páginas escaneadas giradas)
def _osd(g, dpi, tmp):
    f = os.path.join(tmp, f'osd_{os.getpid()}_{id(g)}_{dpi}.png')
    cv2.imwrite(f, g)
    try:
        r = subprocess.run(['tesseract', f, '-', '--psm', '0', '--dpi', str(dpi)], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return 0, 0.0
    finally:
        try:
            os.unlink(f)
        except OSError:
            pass
    m = re.search(r'Rotate: (\d+)', r.stdout)
    c = re.search(r'Orientation confidence: ([\d.]+)', r.stdout)
    return (int(m.group(1)) if m else 0), (float(c.group(1)) if c else 0.0)


def palabras_reales(g, dpi, tmp):
    """Cuántas palabras del diccionario lee Tesseract en la imagen. Una hoja al revés o de costado da casi ninguna."""
    f = os.path.join(tmp, f'pal_{os.getpid()}_{id(g)}_{dpi}.png')
    cv2.imwrite(f, g)
    try:
        r = subprocess.run(['tesseract', f, '-', '--psm', '3', '--dpi', str(dpi), '-l', 'spa'],
                           capture_output=True, text=True, timeout=240)
        texto = r.stdout
    except subprocess.TimeoutExpired:
        texto = ''
    finally:
        try:
            os.unlink(f)
        except OSError:
            pass
    dic = semaforo.diccionario()
    return sum(1 for w in re.findall(r'[a-záéíóúüñ]{4,}', texto) if dic.existe(w))


def se_lee_mejor(g, rot, dpi, tmp):
    """¿La hoja dada vuelta se lee claramente mejor que como está? Sirve para el «al revés» (180°): con algunas
    tipografías la orientación de Tesseract dice, muy segura, que una hoja derecha está al revés. (Para 90° y 270°
    no sirve: Tesseract lee igual los renglones de costado; ahí la orientación es confiable.)"""
    a = palabras_reales(g, dpi, tmp)
    b = palabras_reales(np.ascontiguousarray(np.rot90(g, CUARTOS[rot])), dpi, tmp)
    return b >= max(8, 1.5 * a)


DE_COSTADO = .6                               # una página al derecho da 1,3 o más; un renglón de costado, 0,3 a 0,45


def costado(g, dpi=DPI):
    """Cuánto más marcados están los renglones a lo ancho que a lo alto (alternancia de tinta y blanco, por franjas para
    que la inclinación no la borre). None si la página casi no tiene texto."""
    e = 72 / dpi
    p = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA) if e < .99 else g
    fondo = cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    tinta = (fondo.astype(np.int16) - p.astype(np.int16) > 40).astype(np.float32)
    if tinta.mean() < .01:
        return None

    def alternancia(t):
        v = []
        for k in range(12):
            f = t[:, k * t.shape[1] // 12:(k + 1) * t.shape[1] // 12]
            if f.size and f.mean() >= .02:
                q = f.mean(1)
                v.append(float(np.abs(np.diff(np.convolve(q, np.ones(3) / 3, 'same'))).sum() / (q.sum() + 1e-6)))
        return float(np.median(v)) if len(v) >= 3 else None
    a, b = alternancia(tinta), alternancia(tinta.T)
    return a / b if a is not None and b else None


def para_que_lado(g, tmp):
    """90 o 270: para dónde girar una hoja con los renglones de costado (al derecho se leen palabras; patas para arriba,
    casi ninguna). 0 si no se puede saber."""
    a, b = (palabras_reales(np.ascontiguousarray(np.rot90(g, CUARTOS[r])), DPI, tmp) for r in (90, 270))
    if max(a, b) < 12 or max(a, b) < 2.5 * min(a, b):
        return 0
    return 90 if a > b else 270


def orientacion_y_pista(g, tmp):
    """Como _orientacion; si esa lectura duda y los renglones van de costado, decide leyendo la hoja para los dos lados."""
    rot, pista, conf = _orientacion(g, tmp)
    if not rot:
        c = costado(g)
        if c is not None and c < DE_COSTADO:
            rot = para_que_lado(g, tmp)
            if rot:
                return rot, rot, max(conf, 4.0)
    return rot, pista, conf


def _orientacion(g, tmp):
    """(giro decidido, giro que sugiere la lectura a 150 ppp, su confianza). El giro decidido son los grados (sentido
    horario) que hay que girar la hoja para que el texto quede al derecho: 0, 90, 180 o 270. Solo se gira con mucha
    seguridad: dos lecturas de orientación (a 150 y a 300 ppp) tienen que coincidir y, si dice «al revés», además la
    hoja dada vuelta se tiene que leer mejor (más palabras que existen)."""
    if (g < 128).mean() < .004:
        return 0, 0, 0.0
    chica = cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    rot, conf = _osd(chica, DPI // 2, tmp)
    if rot not in (90, 180, 270) or conf < (6 if rot == 180 else 4):
        return 0, rot, conf
    rot2, conf2 = _osd(g, DPI, tmp)
    if rot2 != rot or conf2 < 2.5:
        return 0, rot, conf
    if rot == 180 and not se_lee_mejor(chica, rot, DPI // 2, tmp):
        return 0, rot, conf
    return rot, rot, conf


def orientacion(g, tmp):
    return orientacion_y_pista(g, tmp)[0]


CUARTOS = {0: 0, 90: 3, 180: 2, 270: 1}       # giro horario en grados -> cuartos de vuelta de np.rot90


# ---------------------------------------------------------------- 3. hoja doble: el lomo
def _franja(col, w):
    """Lomo ancho: una franja en el centro sin texto, blanca, con una raya fina (el canto) o con la sombra oscura
    del libro abierto. Devuelve (columna del medio de la franja o None, hay texto de los dos lados)."""
    z0, z1 = int(w * .33), int(w * .67)
    franja = (col[z0:z1] < .003) | (col[z0:z1] > .6)
    tramos, ini = [], None
    for k, b in enumerate(list(franja) + [False]):
        if b and ini is None:
            ini = k
        if not b and ini is not None:
            if k - ini > w * .006:
                tramos.append((z0 + ini, z0 + k))
            ini = None
    if not tramos:
        return None, False
    cand = []
    for a, b in zip(tramos, tramos[1:]):                                     # dos tramos separados por una raya fina
        if b[0] - a[1] < .015 * w:
            cand.append(((a[1] - a[0]) + (b[1] - b[0]), (a[0] + b[1]) // 2))
    for a in tramos:
        cand.append((a[1] - a[0], (a[0] + a[1]) // 2))
    ancho, x = max(cand)
    if ancho < .03 * w:
        return None, False
    izq, der = col[int(w * .05):x].mean(), col[x:int(w * .95)].mean()
    return x, min(izq, der) > .004


def _valle(col, w):
    """Lomo angosto (fotocopias recortadas justo: 2 a 4 % del ancho, a veces con la raya del canto en el medio):
    un valle de tinta cerca del centro mucho más claro que el texto de las dos páginas."""
    k = max(3, int(w * .015))
    s = np.convolve(col, np.ones(k) / k, mode='same')
    z0, z1 = int(w * .38), int(w * .62)
    x = z0 + int(np.argmin(s[z0:z1]))
    m = int(w * .04)
    izq, der = col[int(w * .08):max(int(w * .08) + 1, x - m)], col[min(x + m, int(w * .92) - 1):int(w * .92)]
    if not len(izq) or not len(der):
        return None, False
    texto = min(float(np.median(izq)), float(np.median(der)))
    if texto <= .004 or s[x] >= .2 * texto:
        return None, False
    a = b = x                                                                # el valle entero, para cortar por el medio
    while a > z0 - int(w * .05) and s[a - 1] < .5 * texto:
        a -= 1
    while b < z1 + int(w * .05) and s[b + 1] < .5 * texto:
        b += 1
    return (a + b) // 2, True


def _renglones(g, ancho=1100):
    """Tinta de las letras por columna, sin contar la sombra del lomo, las manchas ni las fotos grandes: píxeles
    bastante más oscuros que el fondo de su zona. Se mide en una copia chica; devuelve también su escala."""
    e = min(1.0, ancho / g.shape[1])
    p = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    k = max(7, int(round(p.shape[1] / 85)) | 1)
    fondo = cv2.GaussianBlur(cv2.morphologyEx(p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (0, 0), k / 3)
    letras = fondo.astype(np.float32) - p.astype(np.float32) > np.maximum(22, .18 * fondo)
    h = letras.shape[0]
    return letras[int(h * .1):int(h * .9)].mean(0), e


def lomo(g):
    """(columna por donde cortar una hoja doble o None, hay texto de los dos lados)."""
    h, w = g.shape
    if w < h * 1.15:
        return None, False
    col = (g[int(h * .08):int(h * .92)] < 128).mean(0)
    x, dos = _franja(col, w)
    if x is None:
        x, dos = _valle(col, w)
    if x is None:                                                            # la sombra del libro abierto lo tapa
        letras, e = _renglones(g)
        x, dos = _franja(letras, len(letras))
        if x is None:
            x, dos = _valle(letras, len(letras))
        x = None if x is None else int(round(x / e))
        if x is not None:
            x, pisa = _afinar(g, x)
            x, dos = (x, dos) if pisa < 3 else (None, False)
    elif dos:
        x = _afinar(g, x)[0]
    if x is None:
        x = _sombra(g)
        dos = x is not None
    return x, dos


def _sombra(g, medio=.5, margen=.08, tramo=20, veces=1.5):
    """Sin blanco entre las dos páginas: el lomo es una raya de sombra, de arriba abajo (a veces apenas inclinada) y
    más oscura que el texto. Se busca la recta con más sombra en su parte más clara (el percentil «tramo» de 20 pedazos
    de alto): una foto o un cuadro no llegan de punta a punta y no pasan por lomo. Devuelve la columna o None."""
    h, w = g.shape
    t = g[int(h * .08):int(h * .92)] < 128
    alto = len(t) // 20
    t = t[:alto * 20].reshape(20, alto, w).mean(1)
    texto = float(np.median(t.mean(0)[int(w * .1):int(w * .9)]))
    t = cv2.blur(t.astype(np.float32), (max(3, int(w * .006)), 1))
    xs = np.arange(int(w * (medio - margen)), int(w * (medio + margen)), max(1, w // 900))
    mejor, x, inc = 0.0, None, 0.0

    def oscura(columnas, inclinada):
        filas = np.clip(columnas[None, :] + np.linspace(-inclinada, inclinada, 20)[:, None], 0, w - 1).astype(int)
        return np.percentile(np.take_along_axis(t, filas, 1), tramo, axis=0)
    for inclinada in np.arange(-.015, .0151, .0025) * w:
        v = oscura(xs, inclinada)
        if v.max() > mejor:
            mejor, x, inc = float(v.max()), int(xs[int(np.argmax(v))]), inclinada
    if x is None or texto <= .004 or mejor < max(.14, veces * texto):
        return None
    costados = oscura(np.array([x - int(w * .07), x + int(w * .07)]), inc)
    return x if costados.max() < .8 * mejor else None                          # angosta: no es un cuadro sombreado


def _letras_cerca(g, x, ancho=.03):
    """Cuántas letras pisa cada columna cerca de x (manchas del tamaño de una letra, bastante más oscuras que el
    fondo de su zona) y en qué columna de la hoja empieza la cuenta."""
    h, w = g.shape
    m = int(w * ancho)
    a, b = max(0, x - m), min(w, x + m)
    z = g[:, a:b]
    c = cv2.resize(z, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    q = max(5, (max(9, w // 85) // 4) | 1)
    fondo = cv2.GaussianBlur(cv2.morphologyEx(c, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q, q))), (0, 0), 2)
    fondo = cv2.resize(fondo, (z.shape[1], z.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.int16)
    n, _, st, _ = cv2.connectedComponentsWithStats((fondo - z > np.maximum(40, fondo // 4)).astype(np.uint8), connectivity=8)
    x0, an, al, area = st[1:, 0], st[1:, 2], st[1:, 3], st[1:, 4]
    letra = (al > h * .0035) & (al < h * .03) & (an > w * .0008) & (an < w * .04) & (area > .12 * al * an)
    pisa = np.zeros(b - a + 1, int)
    for i, k in zip(x0[letra], an[letra]):
        pisa[i + 1:i + k] += 1
    return pisa[:-1], a


def _afinar(g, x):
    """Corre el corte lo justo para que no pise ninguna letra y le quede blanco de los dos lados. Devuelve también
    cuántas letras pisa."""
    pisa, a = _letras_cerca(g, x)
    k, tope = x - a, int(g.shape[1] * .012)
    huecos = np.flatnonzero(np.diff(np.concatenate([[0], (pisa == 0).astype(np.int8), [0]]))).reshape(-1, 2)
    if not len(huecos):
        return x, int(pisa[k])
    lejos = lambda p, q: 0 if p <= k < q else min(abs(p - k), abs(q - 1 - k))
    p, q = max(huecos, key=lambda r: min(r[1] - r[0], 2 * tope) - lejos(*r))
    aire = min(tope, (q - p) // 2)
    desde, hasta = p + (0 if p == 0 else aire), q - 1 - (0 if q == len(pisa) else aire)
    return a + int(min(max(k, desde), max(desde, hasta))), 0


def lomo_parejo(p1, imagen):
    """En un libro escaneado el lomo cae siempre más o menos en el mismo lugar. Las hojas donde no se encontró, o
    donde quedó lejos del de las demás (el blanco entre dos columnas de una tabla), se cortan en ese lugar si ahí
    se ve el lomo. imagen(i) da la hoja i ya derecha."""
    lugares = [r[1] / r[6] for r in p1 if r[3] and r[1] is not None and r[2]]
    if len(lugares) < 4:
        return
    medio = float(np.median(lugares))
    if np.mean([abs(v - medio) < .05 for v in lugares]) < .7:                 # hojas sueltas, no un libro
        return
    for i, r in enumerate(p1):
        if not r[3] or (r[1] is not None and abs(r[1] / r[6] - medio) < .035):
            continue
        g = imagen(i)
        x = _lomo_en(g, medio)
        if x is None:
            continue
        if r[1] is not None:
            pisa, a = _letras_cerca(g, x)
            if pisa[x - a] >= 3:                                              # ahí no se ve limpio: queda como estaba
                continue
        p1[i] = (r[0], x, True) + tuple(r[3:])


def _lomo_en(g, medio):
    """Dónde cortar una hoja de la que ya se sabe más o menos dónde tiene el lomo. None si ahí hay texto corrido."""
    w = g.shape[1]
    huecos_de = lambda libre: np.flatnonzero(np.diff(np.concatenate([[0], libre.astype(np.int8), [0]]))).reshape(-1, 2)
    letras, e = _renglones(g)                                                 # 1) el medio del blanco más ancho
    n = len(letras)
    k = max(3, int(n * .012))
    s = np.convolve(letras, np.ones(k) / k, mode='same')
    a, b = int(n * (medio - .05)), int(n * (medio + .05))
    texto = float(np.median(np.concatenate([letras[int(n * .1):a], letras[b:int(n * .9)]])))
    huecos = huecos_de(s[a:b] < .3 * texto) if texto > .004 else []
    if len(huecos):
        p, q = max(huecos, key=lambda t: t[1] - t[0])
        x, pisa = _afinar(g, int(round((a + (p + q) / 2) / e)))
        if pisa < 3:
            return x
    for tramo, veces in ((20, 1.5), (30, 1.65)):                              # 2) la sombra del libro abierto
        x = _sombra(g, medio, .05, tramo, veces)
        if x is not None:
            return x
    lados = [float(np.median(letras[int(n * z0):int(n * z1)])) for z0, z1 in ((.1, medio - .05), (medio + .05, .9))]
    if min(lados) < .002 < max(lados):                                        # una de las dos páginas está vacía
        x, pisa = _afinar(g, int(w * medio))
        return x if pisa < 3 else None
    pisa, a = _letras_cerca(g, int(w * medio), .04)                           # 3) un blanco finito entre dos textos
    huecos = [t for t in huecos_de(pisa == 0) if t[1] - t[0] >= .001 * w and t[0] > 0 and t[1] < len(pisa)]
    if not huecos or pisa.mean() < 3:
        return None
    p, q = max(huecos, key=lambda t: t[1] - t[0])
    return a + int(p + q) // 2


def angulo(g):
    s = 1200 / max(g.shape)
    b = (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) < 140).astype(np.uint8)
    if b.sum() < 300:
        return 0.0

    def puntaje(a):
        M = cv2.getRotationMatrix2D((b.shape[1] / 2, b.shape[0] / 2), a, 1)
        p = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_NEAREST).sum(1).astype(float)
        return ((p[1:] - p[:-1]) ** 2).sum()
    gruesa = max(np.arange(-5, 5.01, .5), key=puntaje)
    a = float(max(np.arange(gruesa - .5, gruesa + .51, .1), key=puntaje))
    return 0.0 if abs(a) < .15 or abs(a) > 4.9 else round(a, 2)


def matriz_giro(w, h, a):
    return cv2.getRotationMatrix2D((w / 2, h / 2), a, 1) if a else np.array([[1, 0, 0], [0, 1, 0]], float)


def girar(g, a, bn, blanco=255):
    if not a:
        return g
    r = cv2.warpAffine(g, matriz_giro(g.shape[1], g.shape[0], a), (g.shape[1], g.shape[0]), flags=cv2.INTER_CUBIC,
                       borderValue=blanco if g.ndim == 2 else (blanco,) * 3)
    return np.where(r < 128, 0, 255).astype(np.uint8) if bn else r


# ---------------------------------------------------------------- 5. caja de contenido y páginas en blanco
def caja(g):
    """Caja que encierra todo el contenido (texto, figuras, número de página). No cuentan las motas sueltas ni lo
    que está pegado al borde y es angosto y macizo: rayas del vidrio, sombra del lomo, bordes negros de fotocopia."""
    h, w = g.shape
    s = 4
    tinta = cv2.resize((g < 128).astype(np.uint8) * 255, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA) > 8
    m = cv2.dilate(tinta.astype(np.uint8), np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    x0 = y0 = 10 ** 9
    x1 = y1 = -1
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < .0003 * W * H:
            continue                                                          # mota
        cx = x + bw / 2
        if bh > .85 * H and bw < .2 * W and (cx < .3 * W or cx > .7 * W) and tinta[y:y + bh, x + 3:max(x + 4, x + bw - 3)].mean() > .7:
            continue                                                          # banda negra de punta a punta
        if bh > .3 * H and bw < .06 * W and (cx < .18 * W or cx > .82 * W):
            nucleo = tinta[y + 3:y + bh - 3, x + 3:x + bw - 3]
            if nucleo.size and nucleo.shape[1] >= 3 and nucleo.mean() > .6:
                continue                                                      # sombra del lomo o borde de la hoja
        if x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1:
            denso = tinta[y:y + bh, x:x + bw].mean() > .5
            if (bh > .3 * H and bw < .04 * W) or (bw > .3 * W and bh < .04 * H):
                continue                                                      # raya fina pegada al borde
            if denso and ((bh > .3 * H and bw < .12 * W) or (bw > .3 * W and bh < .12 * H)):
                continue                                                      # franja oscura pegada al borde
        x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + bw), max(y1, y + bh)
    if x1 < 0:
        return None
    return (int(max(0, x0 * s)), int(max(0, y0 * s)), int(min(w, x1 * s)), int(min(h, y1 * s)))


def en_blanco(g):
    """True si la página no tiene contenido: ni un arranque de palabra (tres letras seguidas en un renglón) ni una
    figura ni una letra grande. Las motas, las rayas del fotocopiado, las manchas sueltas y el marco negro que queda
    alrededor del libro no son contenido. Ante la duda la página se conserva."""
    t = (g < 128).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(t, 8)
    H, W = t.shape
    centro = lab[int(H * .06):int(H * .84), int(W * .15):int(W * .85)]
    dentro = np.bincount(centro.ravel(), minlength=k) > .002 * centro.size
    borde = (st[:, 0] <= 1) | (st[:, 1] <= 1) | (st[:, 0] + st[:, 2] >= W - 1) | (st[:, 1] + st[:, 3] >= H - 1)
    comp = st[1:][(dentro | ~borde)[1:]]                                      # lo que toca el borde y no llega al centro
    if any(a >= 3000 and w >= 40 and h >= 40 for x, y, w, h, a in comp):
        return False                                                          # figura
    if any(h >= 45 and a >= 300 and a / (w * h) >= .25 and w >= 12 for x, y, w, h, a in comp):
        return False                                                          # letra o número grande
    L = sorted((x, y, w, h) for x, y, w, h, a in comp if 10 <= h <= 200 and 3 <= w <= 400 and a >= 20 and a / (w * h) >= .15)
    if len(L) >= 12:
        return False
    for i, (x, y, w, h) in enumerate(L):
        seg, ux, uy, uw, uh = 1, x, y, w, h
        for (x2, y2, w2, h2) in L[i + 1:]:
            if x2 - (ux + uw) > 1.5 * max(uh, h2):
                break
            if min(uy + uh, y2 + h2) - max(uy, y2) >= .5 * min(uh, h2):
                seg, ux, uy, uw, uh = seg + 1, x2, y2, w2, h2
                if seg >= 3:
                    return False
    return True


def _claro(papel_):
    return int(round(255 * (.299 * papel_[0] + .587 * papel_[1] + .114 * papel_[2])))


def papel(pg, rot, xa, xb, ancho):
    """Color del papel de esta parte de la hoja (None si es blanco o no se puede saber)."""
    pix = pg.get_pixmap(dpi=36, colorspace=pymupdf.csRGB)
    im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    if rot:
        im = np.rot90(im, CUARTOS[rot])
    a, b = int(xa / ancho * im.shape[1]), int(xb / ancho * im.shape[1])
    im = im[:, a:max(a + 1, b)].reshape(-1, 3)
    if im.shape[0] < 100 or im.mean() < 120:
        return None
    c = np.percentile(im, 85, axis=0)                    # el papel es lo más claro (el texto, a esta escala, es gris)
    return None if c.min() >= 236 else tuple(round(float(x) / 255, 3) for x in c)


# ---------------------------------------------------------------- 6. primera y segunda pasada: la geometría
def _medible(d, i, entera=False):
    """La hoja sin la trama de los bordes, para buscar el lomo y la orientación (y la hoja entera, si tenía trama)."""
    h = hoja(d, i)
    g = _sin(h['img'], h['trama'][0]) if h['trama'] else h['img']
    return (g, h['img'] if h['trama'] else None) if entera else g


def _primera(vistas, tmp):
    g, entera = vistas
    rot, pista, conf = orientacion_y_pista(g, tmp)
    if not rot and entera is not None:                                        # quedó poco texto a la vista
        rot, pista, conf = max((rot, pista, conf), orientacion_y_pista(entera, tmp), key=lambda r: (r[0] in (90, 270), r[2]))
    dudosa = False                                                            # va de costado y no se sabe para qué lado
    if rot:
        g = np.rot90(g, CUARTOS[rot])
    else:
        c = costado(g)
        dudosa = c < DE_COSTADO if c is not None else entera is not None
    x, dos = lomo(g)
    return rot, x, dos, g.shape[1] >= g.shape[0] * 1.15, pista, conf, g.shape[1], dudosa


def _girar_recorte(d, q, visto):
    """La hoja se gira q cuartos de vuelta (como np.rot90): el lugar donde empieza la parte visible de la imagen
    (ox, oy) se mide en la imagen girada. Sin esto, una hoja de costado con la imagen recortada salía corrida."""
    k, e = d['k'], d['esc']
    W, H = (d['Ws'], d['Hs']) if k % 2 == 0 else (d['Hs'], d['Ws'])            # imagen entera, como se veía
    W, H = W * e, H * e
    ox, oy, (vw, vh) = d['ox'], d['oy'], visto
    d['ox'], d['oy'] = {0: (ox, oy), 1: (oy, W - ox - vw), 2: (W - ox - vw, H - oy - vh), 3: (H - oy - vh, ox)}[q % 4]
    d['k'] = (k + q) % 4


def medir(origen, tmp, hilos=HILOS):
    """Geometría de cada página nueva: de qué hoja sale, giro, corte, enderezado y caja de contenido. Guarda la
    caja recortada de cada página (en grises) para armar después la capa de texto y la comprobación."""
    d = pymupdf.open(origen)
    if d.needs_pass:
        raise ValueError('el PDF tiene contraseña')
    n = len(d)
    inf = dict(hojas=n, dobles=0, giradas=0, enderezadas=0, en_blanco=[], angulo_max=0.0, dibujadas=0)
    # pasada 1: al derecho y lomo, hoja por hoja (lo lento, el OCR de orientación, en paralelo)
    p1 = [None] * n
    with cf.ThreadPoolExecutor(hilos) as ex:
        vuelo = {}
        for i in range(n):
            vuelo[ex.submit(_primera, _medible(d, i, True), tmp)] = i
            if len(vuelo) >= hilos * 2:
                hecho, _ = cf.wait(list(vuelo), return_when=cf.FIRST_COMPLETED)
                for f in hecho:
                    p1[vuelo.pop(f)] = f.result()
        for f in cf.as_completed(list(vuelo)):
            p1[vuelo.pop(f)] = f.result()
    # escaneos de costado: si por lo menos dos hojas se giraron con seguridad 90° o 270°, las hojas dudosas (tapas,
    # hojas con gráficos) cuya lectura de orientación también dice 90° o 270° se giran para ese lado (cada una para el
    # suyo: hay escaneos que alternan el sentido). En hojas derechas esa lectura dice 0 (o 180), no 90 ni 270.
    if sum(1 for r in p1 if r[0] in (90, 270)) >= 2:
        for i, r in enumerate(p1):
            if r[0] == 0 and r[4] in (90, 270) and r[5] >= 1.0:
                g = np.rot90(_medible(d, i), CUARTOS[r[4]])
                x, dos = lomo(g)
                p1[i] = (r[4], x, dos, g.shape[1] >= g.shape[0] * 1.15, r[4], r[5], g.shape[1], False)
    # las que van de costado y tienen tan poco texto que no se puede leer para qué lado: como las demás de su forma, o
    # como las de al lado hoja por medio (hay quien da vuelta el libro en cada hoja)
    for i, r in enumerate(p1):
        if r[0] == 0 and r[7]:
            misma = lambda q: not q[7] and (q[3] != (q[0] in (90, 270))) == r[3]
            todas = [q[0] for q in p1 if misma(q)]
            cerca = [p1[j][0] for j in range(i - 8, i + 9, 2) if 0 <= j < n and j != i and misma(p1[j])]    # hoja por medio
            lado = next((x for v in (todas, cerca) for x in (90, 270) if v.count(x) >= max(3, .8 * len(v))), 0)
            if lado:
                g = np.rot90(_medible(d, i), CUARTOS[lado])
                x, dos = lomo(g)
                p1[i] = (lado, x, dos, g.shape[1] >= g.shape[0] * 1.15, lado, r[5], g.shape[1], False)
    lomo_parejo(p1, lambda i: np.ascontiguousarray(np.rot90(_medible(d, i), CUARTOS[p1[i][0]])) if p1[i][0] else _medible(d, i))
    apaisadas = sum(1 for r in p1 if r[3])
    con_lomo = sum(1 for r in p1 if r[1] is not None and r[2])                # lomo y texto de los dos lados
    dividir = con_lomo >= 1 and con_lomo >= .5 * apaisadas                    # un libro abierto, no unas diapositivas
    # pasada 2: cortar, enderezar y medir cada página
    pags, num = [], 0
    for i in range(n):
        rot, x = p1[i][0], p1[i][1]
        h = hoja(d, i)
        g = h['img']
        visto = (g.shape[1], g.shape[0])
        con_trama = [np.ascontiguousarray(np.rot90(m, CUARTOS[rot])) for m in h['trama']] if h['trama'] else None
        inf['con_trama'] = inf.get('con_trama', 0) + (con_trama is not None)
        if rot:
            g = np.ascontiguousarray(np.rot90(g, CUARTOS[rot]))
            inf['giradas'] += 1
            if h['directa']:
                _girar_recorte(h['directa'], CUARTOS[rot], visto)
        cortes = [(0, g.shape[1])] if (x is None or not dividir) else [(0, x), (x, g.shape[1])]
        inf['dobles'] += len(cortes) == 2
        for xa, xb in cortes:
            num += 1                                                          # número de página antes de quitar blancas
            p = limpia = vacia = np.ascontiguousarray(g[:, xa:xb])
            if con_trama:
                limpia, vacia = (_sin(p, m[:, xa:xb]) for m in con_trama)
            if h.get('oscura'):                                                # tapa: entera, sin enderezar
                a, c = 0.0, (0, 0, p.shape[1], p.shape[0])
            else:
                a = angulo(limpia)
                if con_trama:
                    limpia, vacia = girar(limpia, a, h['bn']), girar(vacia, a, h['bn'])
                    p = girar(p, a, h['bn'])
                else:
                    p = limpia = vacia = girar(p, a, h['bn'])
                c = caja(limpia)
            if c is None or (not h.get('oscura') and en_blanco(vacia)):
                inf['en_blanco'].append(num)
                continue
            if a:
                inf['enderezadas'] += 1
                inf['angulo_max'] = max(inf['angulo_max'], abs(a))
            fondo = None
            try:
                fondo = papel(d[i], rot, xa, xb, g.shape[1]) if h['modo'] != 'dibujada' else None
            except Exception:
                pass
            if fondo and a:
                afuera = girar(np.zeros(p.shape[:2], np.uint8), a, False) > 127
                p = p.copy()
                p[afuera] = _claro(fondo)
            rec = os.path.join(tmp, f'c{len(pags):05d}.png')
            cv2.imwrite(rec, p[c[1]:c[3], c[0]:c[2]])
            leer = rec
            if con_trama:                                                      # el buscador no lee la trama
                leer = os.path.join(tmp, f'l{len(pags):05d}.png')
                cv2.imwrite(leer, limpia[c[1]:c[3], c[0]:c[2]])
            de_costado = costado(limpia[c[1]:c[3], c[0]:c[2]])
            gira = para_que_lado(limpia[c[1]:c[3], c[0]:c[2]], tmp) if de_costado is not None and de_costado < DE_COSTADO else 0
            inf['giradas_solas'] = inf.get('giradas_solas', 0) + (gira != 0)
            pags.append(dict(n=num, hoja=i, rot=rot, xa=xa, xb=xb, alto=g.shape[0], ang=a, caja=c, bn=h['bn'],
                             directa=dict(h['directa']) if h['directa'] else None, modo=h['modo'], visto=visto,
                             pts=h.get('pts'), papel=fondo, rec=rec, leer=leer, ppp=h.get('ppp') or 0, gira=gira))
            inf['dibujadas'] += h['modo'] == 'dibujada'
            inf['formas'] = inf.get('formas', 0) + (h['modo'] == 'forma')
    d.close()
    return pags, inf


TOPE_ANCHO = 1.25                             # el ancho de la hoja nueva no pasa de 1,25 veces el de la página típica


def _medidas(ps):
    """(ancho del contenido, alto del contenido, arranque típico, cuánto puede crecer cada página) de un grupo.

    Un escaneo que mezcla hojas simples y dobles del mismo tamaño trae las páginas de las dobles a la mitad de escala:
    si la hoja nueva se midiera por las simples, el texto de las otras ocuparía media página. Por eso el ancho lo fija la
    página típica (las más anchas se achican, sin perder detalle) y, si las mitades son las menos, crecen ellas."""
    an = np.array([p['caja'][2] - p['caja'][0] for p in ps], float)
    al = np.array([p['caja'][3] - p['caja'][1] for p in ps], float)
    mitad = np.array([p['xb'] - p['xa'] < .8 * (p['visto'][1] if p['rot'] in (90, 270) else p['visto'][0]) for p in ps])
    crece = np.ones(len(ps))
    if mitad.sum() >= 2 and (~mitad).sum() > mitad.sum():
        r = float(np.median(an[~mitad]) / np.median(an[mitad]))
        if r > TOPE_ANCHO:
            crece[mitad] = min(1.8, r)
    an, al = an * crece, al * crece
    ancho = min(float(np.percentile(an, 97)), TOPE_ANCHO * float(np.median(an)))
    alto = float(np.percentile(al * np.minimum(1.0, ancho / an), 97))
    return int(ancho), int(alto), float(np.median([p['caja'][1] for p in ps])), crece


def lienzo(pags):
    """Todas las páginas del mismo tamaño (las tablas apaisadas que no entran, en una hoja acostada). El contenido va
    centrado a lo ancho y arriba; si en el original empezaba bastante más abajo (comienzo de capítulo), conserva
    esa bajada."""
    def grupo(p):                                    # apaisada: la hoja y lo que tiene adentro son más anchos que altos
        x0, y0, x1, y1 = p['caja']
        return 'L' if (p['xb'] - p['xa']) > p['alto'] * 1.15 and (x1 - x0) > (y1 - y0) else 'P'
    grupos = {}
    for p in pags:
        grupos.setdefault(grupo(p), []).append(p)
    medidas = {}
    for gr, ps in grupos.items():
        an, al, med, crece = _medidas(ps)
        medidas[gr] = (an + 2 * MARGEN, al + ARRIBA + MARGEN, med)
        for p, c in zip(ps, crece):
            p['crece'] = float(c)
    principal = max(grupos, key=lambda gr: len(grupos[gr]))
    for p in pags:
        W, H, med = medidas[grupo(p)]
        x0, y0, x1, y1 = p['caja']
        cw, ch = x1 - x0, y1 - y0
        f = min(p['crece'], (W - 2 * MARGEN) / cw, (H - ARRIBA - MARGEN) / ch)
        Wp, Hp = W, H
        if cw > ch and W < H:                                                 # contenido apaisado en hoja vertical
            f2 = min(p['crece'], (H - 2 * MARGEN) / cw, (W - ARRIBA - MARGEN) / ch)
            if f2 > f + .1:
                f, Wp, Hp = f2, H, W
        w, h = int(round(cw * f)), int(round(ch * f))
        baja = (y0 - med) * f if (Wp, Hp) == (W, H) else 0
        dy = ARRIBA + (int(baja) if baja > .04 * p['alto'] * f else 0)
        p.update(f=f, W=Wp, H=Hp, dx=(Wp - w) // 2, dy=max(ARRIBA, min(dy, Hp - MARGEN - h)), w=w, h=h)
    return medidas[principal][:2]


# ---------------------------------------------------------------- 7. el PDF
def _capa(png, base, idioma):
    subprocess.run(['tesseract', png, base, '-l', idioma, '--dpi', str(DPI), '-c', 'textonly_pdf=1', 'pdf'],
                   capture_output=True, check=True, timeout=600)
    return base + '.pdf'


def _fiel(out, pg, xref, p):
    """Muestra en la página nueva la imagen ORIGINAL (sin recomprimir): girada, cortada y ubicada con una matriz."""
    d = p['directa']
    Ws, Hs, k, e = d['Ws'], d['Hs'], d['k'], d['esc']
    s = 72 / DPI
    Hpt = p['H'] * s
    T = lambda x, y: np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)
    A1 = np.array([[Ws, 0, 0], [0, -Hs, Hs], [0, 0, 1]], float)                   # cuadrado unidad -> píxel guardado
    A2 = np.array({0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1: [[0, 1, 0], [-1, 0, Ws], [0, 0, 1]],
                   2: [[-1, 0, Ws], [0, -1, Hs], [0, 0, 1]], 3: [[0, -1, Hs], [1, 0, 0], [0, 0, 1]]}[k], float)  # -> como se ve
    A3 = np.array([[e, 0, -d.get('ox', 0)], [0, e, -d.get('oy', 0)], [0, 0, 1]], float)   # -> 300 ppp, solo lo visible
    A5 = np.vstack([matriz_giro(p['xb'] - p['xa'], p['alto'], p['ang']), [0, 0, 1]])
    x0, y0, x1, y1 = p['caja']
    B = (np.array([[s, 0, 0], [0, -s, Hpt], [0, 0, 1]], float) @ T(p['dx'], p['dy']) @ np.diag([p['f'], p['f'], 1.0])
         @ T(-x0, -y0) @ A5 @ T(-p['xa'], 0))
    A = B @ A3 @ A2 @ A1
    num = lambda v: ('%.5f' % v).rstrip('0').rstrip('.') or '0'
    q = [B @ np.array([x, y, 1.0]) for x, y in ((p['xa'], 0), (p['xb'], 0), (p['xb'], p['alto']), (p['xa'], p['alto']))]
    pg.insert_image(pg.rect, xref=xref)
    cx = pg.get_contents()[-1]
    nombre = re.search(rb'/(\S+)\s+Do', out.xref_stream(cx)).group(1).decode()
    cont = ('q %s %s %s %s re W n ' % (num(p['dx'] * s), num(Hpt - (p['dy'] + p['h']) * s), num(p['w'] * s), num(p['h'] * s))
            + ' '.join('%s %s %s' % (num(v[0]), num(v[1]), 'm' if j == 0 else 'l') for j, v in enumerate(q)) + ' h W n '
            + '0 g %s cm /%s Do Q' % (' '.join(num(v) for v in (A[0, 0], A[1, 0], A[0, 1], A[1, 1], A[0, 2], A[1, 2])), nombre))
    out.update_stream(cx, cont.encode())


def _matriz_final(p):
    """Matriz (para vectores columna) que lleva píxeles del análisis (hoja ya al derecho, 300 ppp) a la página nueva."""
    s = 72 / DPI
    T = lambda x, y: np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)
    A5 = np.vstack([matriz_giro(p['xb'] - p['xa'], p['alto'], p['ang']), [0, 0, 1]])
    x0, y0 = p['caja'][:2]
    return (np.array([[s, 0, 0], [0, -s, p['H'] * s], [0, 0, 1]], float) @ T(p['dx'], p['dy'])
            @ np.diag([p['f'], p['f'], 1.0]) @ T(-x0, -y0) @ A5 @ T(-p['xa'], 0))


def _cuarto(k, W, H):
    """Matriz de np.rot90(imagen, k) para una imagen de W x H."""
    return np.array({0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1: [[0, 1, 0], [-1, 0, W], [0, 0, 1]],
                     2: [[-1, 0, W], [0, -1, H], [0, 0, 1]], 3: [[0, -1, H], [1, 0, 0], [0, 0, 1]]}[k % 4], float)


def _recortes(p, B):
    """Recorte a la caja de contenido y a la mitad de la hoja que le toca a esta página (operadores PDF)."""
    s = 72 / DPI
    num = lambda v: ('%.5f' % v).rstrip('0').rstrip('.') or '0'
    q = [B @ np.array([x, y, 1.0]) for x, y in ((p['xa'], 0), (p['xb'], 0), (p['xb'], p['alto']), (p['xa'], p['alto']))]
    return ('q %s %s %s %s re W n ' % (num(p['dx'] * s), num(p['H'] * s - (p['dy'] + p['h']) * s), num(p['w'] * s), num(p['h'] * s))
            + ' '.join('%s %s %s' % (num(v[0]), num(v[1]), 'm' if j == 0 else 'l') for j, v in enumerate(q)) + ' h W n '), num


def _sin_giro(src, i, cache):
    """La hoja i en un documento aparte y sin su giro: show_pdf_page la reproduce exacta solo sin giro."""
    if i not in cache:
        t = pymupdf.open()
        t.insert_pdf(src, from_page=i, to_page=i)
        giro = t[0].rotation
        t[0].set_rotation(0)
        cache.clear()
        cache[i] = (t, giro, (t[0].rect.width, t[0].rect.height))
    return cache[i]


def _forma(out, pg, src, p, cache):
    """Muestra la hoja ORIGINAL entera (todas sus imágenes y trazos, sin recomprimir) como una forma, ubicada con
    una matriz. PyMuPDF la mete con show_pdf_page (sin giro) en un rectángulo proporcional; después se cambia el
    dibujo de la página por el propio: los recortes y la matriz que hace falta."""
    t_doc, giro, (Uw, Uh) = _sin_giro(src, p['hoja'], cache)
    t = min(1.0, pg.rect.width / Uw, pg.rect.height / Uh)
    pg.show_pdf_page(pymupdf.Rect(0, 0, Uw * t, Uh * t), t_doc, 0, keep_proportion=False)
    cx = pg.get_contents()[-1]
    nombre = re.search(rb'/(\S+)\s+Do', out.xref_stream(cx)).group(1).decode()
    Hf = pg.rect.height
    k = DPI / 72
    S_inv = np.array([[1 / t, 0, 0], [0, -1 / t, Hf / t], [0, 0, 1]], float)    # página nueva -> puntos sin giro
    P = _cuarto(CUARTOS[giro % 360], Uw * k, Uh * k) @ np.diag([k, k, 1.0])   # -> píxeles de la hoja vista
    R = _cuarto(CUARTOS[p['rot']], *p['visto'])                                    # al derecho
    B = _matriz_final(p)
    C = B @ R @ P @ S_inv
    rec, num = _recortes(p, B)
    out.update_stream(cx, (rec + '%s cm /%s Do Q' % (' '.join(num(v) for v in (C[0, 0], C[1, 0], C[0, 1], C[1, 1], C[0, 2], C[1, 2])), nombre)).encode())


def _dibujada(src, p, base, calidad):
    """Camino de reserva: la hoja se dibuja de nuevo (en color si tiene color) y se comprime. Devuelve el PDF de una página."""
    pg = src[p['hoja']]
    pix = pg.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB)
    im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    if p['rot']:
        im = np.rot90(im, CUARTOS[p['rot']])
    im = girar(np.ascontiguousarray(im[:, p['xa']:p['xb']]), p['ang'], False)
    x0, y0, x1, y1 = p['caja']
    rec = im[y0:y1, x0:x1]
    k = 1 / p['f']                                   # la página se arma a la escala del original: achicarla no le quita detalle
    W, H = int(round(p['W'] * k)), int(round(p['H'] * k))
    dx, dy = min(int(round(p['dx'] * k)), W - rec.shape[1]), min(int(round(p['dy'] * k)), H - rec.shape[0])
    lienzo_ = np.full((H, W, 3), 255, np.uint8)
    lienzo_[dy:dy + rec.shape[0], dx:dx + rec.shape[1]] = rec
    hsv = cv2.cvtColor(cv2.resize(rec, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    color = float((hsv[..., 1] > 60).mean()) > .02
    gris = cv2.cvtColor(lienzo_, cv2.COLOR_RGB2GRAY)
    if p['bn'] and not color:
        Image.fromarray(np.where(gris < 128, 0, 255).astype(np.uint8)).convert('1').save(base + '.tif', compression='group4', dpi=(DPI, DPI))
        img = base + '.tif'
    else:
        # no más resolución que la de las imágenes originales (un escaneo a 100 ppp no gana nada a 200)
        salida = int(min(200, max(110, 1.15 * p['ppp']))) if p.get('ppp') else 200
        esc = salida / DPI
        chica = cv2.resize(lienzo_ if color else gris, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        Image.fromarray(chica).save(base + '.jpg', quality=calidad, optimize=False, dpi=(salida, salida))
        img = base + '.jpg'
    tam = (p['W'] * 72 / DPI, p['H'] * 72 / DPI)
    return img2pdf.convert(img, layout_fun=img2pdf.get_layout_fun(tam))


def _pagina(p, recorte):
    """La página nueva como imagen a 300 ppp: el recorte en su lugar, sobre el color del papel."""
    rec = cv2.imread(recorte, cv2.IMREAD_GRAYSCALE)
    if (rec.shape[1], rec.shape[0]) != (p['w'], p['h']):
        rec = cv2.resize(rec, (p['w'], p['h']), interpolation=cv2.INTER_AREA if p['f'] < 1 else cv2.INTER_CUBIC)
        if p['bn']:
            rec = np.where(rec < 128, 0, 255).astype(np.uint8)
    im = np.full((p['H'], p['W']), _claro(p['papel']) if p.get('papel') else 255, np.uint8)
    im[p['dy']:p['dy'] + p['h'], p['dx']:p['dx'] + p['w']] = rec
    return im


def armar(origen, pags, destino, tmp, idioma='spa', titulo='', autor='', hilos=HILOS, calidad=70):
    src = pymupdf.open(origen)
    out = pymupdf.open()
    n0 = 0
    if any(p['modo'] == 'directa' for p in pags):
        out.insert_pdf(src)                                    # las hojas originales, con sus imágenes tal cual
        n0 = len(out)
    minis, capas, cache = [], [], {}
    with cf.ThreadPoolExecutor(hilos) as ex:
        for k, p in enumerate(pags):
            im = _pagina(p, p['rec'])
            base = os.path.join(tmp, f'p{k:05d}')
            para_leer = im if p['leer'] == p['rec'] else _pagina(p, p['leer'])
            cv2.imwrite(base + '.png', np.rot90(para_leer, CUARTOS[p['gira']]) if p.get('gira') else para_leer)
            capas.append(ex.submit(_capa, base + '.png', base, idioma) if idioma else None)
            minis.append(cv2.resize(im, (max(1, p['W'] // 8), max(1, p['H'] // 8)), interpolation=cv2.INTER_AREA))
            pg = out.new_page(width=p['W'] * 72 / DPI, height=p['H'] * 72 / DPI)
            if p.get('papel') and p['modo'] != 'dibujada':
                pg.draw_rect(pg.rect, color=None, fill=p['papel'], width=0)
            if p['modo'] == 'directa':
                ims = out[p['hoja']].get_images(full=True)
                sello = _sello(out[p['hoja']], ims)
                _fiel(out, pg, next(im[0] for im in ims if not sello or im[0] != sello[0]), p)
            elif p['modo'] == 'forma':
                _forma(out, pg, src, p, cache)
            else:
                una = pymupdf.open('pdf', _dibujada(src, p, base + 'd', calidad))
                pg.show_pdf_page(pg.rect, una, 0)
        palabras = []
        for k, t in enumerate(capas):
            pg = out[n0 + k]
            if t is not None:
                capa = pymupdf.open(t.result())
                palabras.append(len(capa[0].get_text('words')))
                pg.show_pdf_page(pg.rect, capa, 0, overlay=True, rotate=pags[k].get('gira', 0))
            else:
                palabras.append(0)
            pg.insert_text((MARGEN * 72 / DPI, 52 * 72 / DPI), MARCA, fontsize=7, fontname='helv', color=NARANJA)
            if pags[k].get('gira'):
                pg.set_rotation(pags[k]['gira'])
    if n0:
        out.delete_pages(0, n0 - 1)
    out.set_metadata({'title': titulo, 'author': autor, 'creator': 'EDI Psicología UBA - Apuntes digitales',
                      'producer': f'edi-apuntes-texto (programa {PROGRAMA}: escaneo mejorado)'})
    # marcadores del original, llevados a las páginas nuevas
    try:
        toc = src.get_toc()
        if toc:
            primera = {}
            for k, p in enumerate(pags):
                primera.setdefault(p['hoja'] + 1, k + 1)
            nuevo = []
            for niv, tit, pag in toc:
                destino_ = next((primera[h] for h in range(max(1, pag), len(src) + 1) if h in primera), None)
                if destino_:
                    nuevo.append([niv, tit, destino_])
            if nuevo and nuevo[0][0] == 1:
                out.set_toc(nuevo)
    except Exception:
        pass
    src.close()
    out.save(destino, garbage=4, deflate=True)
    out.close()
    return palabras, minis


def _igualdad(a, b):
    a, b = np.float64(a) - float(np.mean(a)), np.float64(b) - float(np.mean(b))
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def comprobar(destino, minis, tmp, muestra_osd=8):
    """Dibuja cada página del PDF terminado y la compara con la que debía salir; además mira con el OCR de
    orientación unas cuantas páginas con texto: ninguna tiene que haber quedado girada."""
    d = pymupdf.open(destino)
    peor, giradas, vistas = (1.0, 0), [], 0
    for k, m in enumerate(minis):
        z = DPI / 8 / 72
        giro = d[k].rotation
        d[k].set_rotation(0)
        pix = d[k].get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY)
        d[k].set_rotation(giro)
        v = cv2.resize(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        a, b = 255.0 - cv2.GaussianBlur(m, (5, 5), 0), 255.0 - cv2.GaussianBlur(v, (5, 5), 0)
        (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
        if abs(dx) <= 2 and abs(dy) <= 2:             # corrimientos de menos de 1,5 mm no cuentan (redondeos)
            b = cv2.warpAffine(b.astype(np.float32), np.float32([[1, 0, -dx], [0, 1, -dy]]), (b.shape[1], b.shape[0]),
                               borderMode=cv2.BORDER_REPLICATE)
        s = _igualdad(a, b)
        tinta = float((m < 160).mean())
        general = _igualdad(cv2.GaussianBlur(np.float32(a), (0, 0), 2.2), cv2.GaussianBlur(np.float32(b), (0, 0), 2.2))
        if .7 <= s < UMBRAL_PARECIDO and abs(dx) <= 2 and abs(dy) <= 2 and general >= UMBRAL_GENERAL:
            s = UMBRAL_PARECIDO
        elif tinta >= .02 and general < PISO_GENERAL:    # un párrafo de menos (o de más) casi no cambia el detalle
            s = min(s, general - .05)
        if tinta < .003:                                 # casi en blanco: no hay nada que comparar
            continue
        if tinta < .02:                                  # muy poca tinta: el parecido es inestable, más tolerancia
            s = min(1.0, s + .25)
        if s < peor[0]:
            peor = (round(s, 3), k + 1)
    paso = max(1, len(minis) // muestra_osd)
    for k in range(0, len(minis), paso):
        if vistas >= muestra_osd:
            break
        pix = d[k].get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
        if (g < 128).mean() < .02:
            continue
        vistas += 1
        if orientacion(g, tmp):                     # mismo criterio que al leer las hojas
            giradas.append(k + 1)
    d.close()
    return peor, giradas


def girar_sueltas(destino, giradas, tmp):
    """La comprobación encontró páginas giradas (una tapa o una lámina que en la hoja entera no se podía leer): se ponen
    al derecho con el giro de página. Se miran esas, las demás que parecen de costado y, si alguna está al revés, todas."""
    d = pymupdf.open(destino)

    def vista(k, dpi):
        pix = d[k].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    giros = {k - 1: orientacion(vista(k - 1, DPI), tmp) for k in giradas}
    for k in range(len(d)):
        if k not in giros and (180 in giros.values() or (costado(vista(k, 72), 72) or 9) < 1.1):
            giros[k] = orientacion(vista(k, DPI), tmp)
    n = 0
    for k, r in giros.items():
        if r:
            d[k].set_rotation((d[k].rotation + r) % 360)
            n += 1
    if n:
        d.save(destino + '.g', garbage=1, deflate=True)
        d.close()
        os.replace(destino + '.g', destino)
    else:
        d.close()
    return n


def _sin_anotaciones(origen, tmp):
    """Si alguna hoja tiene anotaciones (trazos, cuadros que tapan, notas), pasan a ser parte de la hoja: así el
    escaneo mejorado muestra lo mismo que el original, y no lo que las anotaciones tapan."""
    try:
        d = pymupdf.open(origen)
    except Exception:
        return origen
    try:
        if d.needs_pass or not any(pg.first_annot or pg.first_widget for pg in d):
            return origen
        d.bake(annots=True, widgets=True)
        ruta = os.path.join(tmp, 'con_anotaciones.pdf')
        d.save(ruta, garbage=1, deflate=True)
        return ruta
    except Exception:
        return origen
    finally:
        d.close()


def mejorar(origen, destino, idioma='spa', titulo='', autor='', hilos=HILOS):
    """Arma el escaneo mejorado. Devuelve lo que se hizo; si algo no está bien, 'problema' dice qué y el archivo
    nuevo no se tiene que usar."""
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        fuente = _sin_anotaciones(origen, tmp)
        pags, inf = medir(fuente, tmp, hilos)
        if not pags:
            return dict(inf, problema='todas las páginas parecen en blanco')
        lienzo(pags)
        palabras, minis = armar(fuente, pags, destino, tmp, idioma, titulo, autor, hilos)
        antes, despues = os.path.getsize(origen), os.path.getsize(destino)
        if inf['dibujadas'] and despues > 1.6 * antes and despues > 3 << 20:   # lo dibujado pesa de más: más comprimido
            palabras, minis = armar(fuente, pags, destino, tmp, idioma, titulo, autor, hilos, calidad=50)
            despues = os.path.getsize(destino)
        peor, giradas = comprobar(destino, minis, tmp)
        if giradas:
            inf['giradas_solas'] = inf.get('giradas_solas', 0) + girar_sueltas(destino, giradas, tmp)
            peor, giradas = comprobar(destino, minis, tmp)
    problema = ''
    if peor[0] < UMBRAL_PARECIDO:
        problema = f'la página {peor[1]} no salió como debía (parecido {peor[0]})'
    elif giradas:
        problema = 'quedaron páginas giradas: ' + ', '.join(map(str, giradas))
    elif despues > 2.2 * antes and despues > 5 << 20 and despues / max(1, len(pags)) > 120 << 10:
        # más del doble que el original y más de 120 KB por página (un libro escaneado liviano anda por 20 a 80 KB)
        problema = f'pesa demasiado: {despues >> 20} MB (el original, {antes >> 20} MB)'
    a = np.array([p['W'] for p in pags])
    inf.update(paginas=len(pags), quitadas_en_blanco=len(inf['en_blanco']), en_blanco=inf['en_blanco'][:30],
               sin_recomprimir=sum(1 for p in pags if p['modo'] != 'dibujada'), achicadas=sum(1 for p in pags if p['f'] < .999),
               acostadas=int((a != np.bincount(a).argmax()).sum()), sin_texto=sum(1 for n in palabras if n == 0),
               palabras=int(sum(palabras)), parecido_peor=peor[0], pagina_peor=peor[1], kb_antes=antes >> 10,
               kb_despues=despues >> 10, segundos=round(time.time() - t0, 1), problema=problema)
    return inf


def resumen(inf):
    """Una línea para la columna «Detalle»."""
    partes = [f"{inf.get('paginas', 0)} págs. de {inf.get('hojas', 0)} hojas"]
    if inf.get('dobles'):
        partes.append(f"{inf['dobles']} dobles separadas")
    if inf.get('giradas'):
        partes.append(f"{inf['giradas']} al derecho")
    if inf.get('enderezadas'):
        partes.append(f"{inf['enderezadas']} enderezadas")
    if inf.get('quitadas_en_blanco'):
        partes.append(f"{inf['quitadas_en_blanco']} en blanco quitadas")
    if inf.get('dibujadas'):
        partes.append(f"{inf['dibujadas']} redibujadas")
    if inf.get('acostadas'):
        partes.append(f"{inf['acostadas']} apaisadas")
    if inf.get('giradas_solas'):
        partes.append(f"{inf['giradas_solas']} páginas sueltas puestas al derecho")
    return 'escaneo mejorado: ' + ', '.join(partes)


def contacto(pdf, salida, maximo=24, ancho=300):
    """Hoja de contacto (miniaturas numeradas) para mirar un PDF de un vistazo."""
    d = pymupdf.open(pdf)
    idx = list(range(len(d)))
    if len(idx) > maximo:
        paso = len(idx) / maximo
        idx = sorted(set(int(i * paso) for i in range(maximo)))
    th = []
    for i in idx:
        pix = d[i].get_pixmap(dpi=40, colorspace=pymupdf.csRGB)
        im = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
        f = ancho / im.shape[1]
        im = cv2.resize(im, (ancho, max(1, int(im.shape[0] * f))), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(235, 235, 235))
        cv2.putText(im, str(i + 1), (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 40, 40), 1, cv2.LINE_AA)
        th.append(im)
    alto = max(t.shape[0] for t in th)
    th = [cv2.copyMakeBorder(t, 0, alto - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in th]
    cols = 6
    filas = [np.hstack(th[k:k + cols] + [np.full_like(th[0], 255)] * (cols - len(th[k:k + cols]))) for k in range(0, len(th), cols)]
    cv2.imwrite(salida, cv2.cvtColor(np.vstack(filas), cv2.COLOR_RGB2BGR))
