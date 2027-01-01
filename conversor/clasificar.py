"""¿El PDF ya es digital (hecho en Word, Docs, libro digital) o es un escaneo?

Se mira página por página: un escaneo es una imagen que ocupa casi toda la hoja y no tiene texto
visible (puede tener una capa de texto invisible de un OCR viejo: igual cuenta como escaneo).
"""
import re

import numpy as np
import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)
CLEAR = re.compile(r'^(?:[A-Z]{6}\+)?(?:Fd\d{3,}|\*.{2,})')      # «Fd170634», «*Courier New-Bold-11021»


def _tapa(p):
    """Algunos programas (FineReader) escriben el texto del OCR con letra común y le ponen la foto de la hoja encima: el texto está, pero
    no se ve. Devuelve el lugar, en el orden en que se dibuja la página, de la última foto que tapa todo (-1: ninguna)."""
    try:
        area = p.rect.width * p.rect.height or 1
        fotos = [i for i in p.get_image_info() if abs(pymupdf.Rect(i['bbox']) & p.rect) > .6 * area]
        if not fotos or all(i.get('has-mask') for i in fotos):
            return -1
        pasos = [n for n, (t, b) in enumerate(p.get_bboxlog()) if t == 'fill-image' and abs(pymupdf.Rect(b) & p.rect) > .6 * area]
        if len(pasos) == len(fotos):
            pasos = [n for n, i in zip(pasos, fotos) if not i.get('has-mask')]
        return pasos[-1] if pasos else -1
    except Exception:
        return -1


def texto_visible(p):
    """Letras que se ven en la página (sin contar la capa invisible que deja un OCR, ni la que quedó tapada por la foto de la hoja)."""
    n, tapa = 0, _tapa(p)
    try:
        for s in p.get_texttrace():
            if s.get('type') != 3 and s.get('opacity', 1) > 0 and s.get('seqno', tapa + 1) > tapa:
                n += len(s.get('chars', ()))
    except Exception:
        n = len(p.get_text().strip())
    return n


def texto_oculto(p):
    """Letras invisibles: la capa que deja un OCR debajo (o encima) de la foto."""
    try:
        return sum(len(s.get('chars', ())) for s in p.get_texttrace() if s.get('type') == 3)
    except Exception:
        return 0


def ocr_a_la_vista(p):
    """¿La página es un escaneo pasado por el «ClearScan» de Acrobat? Las letras que se ven son dibujos sacados de la foto («Fd170634»)
    y el texto que guardan es el de un OCR viejo, con sus errores."""
    n = m = 0
    try:
        for s in p.get_texttrace():
            k = len(s.get('chars', ()))
            n += k
            m += k if CLEAR.match(s.get('font', '')) else 0
    except Exception:
        return False
    return n > 40 and m > .5 * n


def con_ocr_a_la_vista(ruta, muestra=14):
    d = pymupdf.open(ruta)
    if d.needs_pass and not d.authenticate(''):
        return False
    idx = range(len(d)) if len(d) <= muestra else sorted(set(np.linspace(0, len(d) - 1, muestra).astype(int)))
    return any(ocr_a_la_vista(d[int(i)]) or _tapa(d[int(i)]) >= 0 and es_escaneo(d[int(i)]) for i in idx)


def cobertura_imagen(p):
    area = p.rect.width * p.rect.height or 1
    cob = 0.0
    for im in p.get_images(full=True):
        try:
            for r in p.get_image_rects(im[0]):
                cob = max(cob, (r & p.rect).get_area() / area)
        except Exception:
            pass
    return cob


def es_escaneo(p):
    return cobertura_imagen(p) > .6 and texto_visible(p) < 200


def clasificar(ruta, muestra=40):
    """Devuelve ('digital' | 'escaneo', páginas, proporción de páginas escaneadas)."""
    d = pymupdf.open(ruta)
    n = len(d)
    if n == 0:
        return 'vacio', 0, 0.0
    idx = range(n) if n <= muestra else sorted(set(np.linspace(0, n - 1, muestra).astype(int)))
    esc = sum(1 for i in idx if es_escaneo(d[int(i)]))
    prop = esc / len(idx)
    return ('escaneo' if prop >= .3 else 'digital'), n, round(prop, 2)
