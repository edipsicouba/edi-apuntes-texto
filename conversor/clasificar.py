"""¿El PDF ya es digital (hecho en Word, Docs, libro digital) o es un escaneo?

Se mira página por página: un escaneo es una imagen que ocupa casi toda la hoja y no tiene texto
visible (puede tener una capa de texto invisible de un OCR viejo: igual cuenta como escaneo).
"""
import numpy as np
import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)


def texto_visible(p):
    """Letras que se ven en la página (sin contar la capa invisible que deja un OCR)."""
    n = 0
    try:
        for s in p.get_texttrace():
            if s.get('type') != 3 and s.get('opacity', 1) > 0:
                n += len(s.get('chars', ()))
    except Exception:
        n = len(p.get_text().strip())
    return n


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
