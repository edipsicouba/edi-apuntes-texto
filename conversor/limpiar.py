"""Modo «limpiar» (30/12/2026): saca del PDF publicado el párrafo gris del principio («Versión en texto hecha a
partir del escaneo…»). Pedido de Gonzalo: le quita seriedad al apunte. No toca nada más: el título, los números de
página entre corchetes y el resto de las hojas quedan iguales. Si algo no da, el archivo queda como estaba."""
import re

import numpy as np
import pymupdf

INICIO = 'Versión en texto hecha'
FIN = 'escaneo original.'


def _plano(t):
    return re.sub(r'\s+', ' ', t).strip()


def renglones(pag):
    """Los renglones del aviso en la primera página ([] si no está)."""
    out, dentro = [], False
    for b in pag.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            t = _plano(''.join(s['text'] for s in l['spans']))
            if not dentro and t.startswith(INICIO):
                dentro = True
            if dentro:
                out.append((pymupdf.Rect(l['bbox']), t))
                if t.endswith(FIN):
                    return out
                if len(out) > 5:
                    return []
    return []


def _imagen(pag):
    pm = pag.get_pixmap(dpi=70, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width).astype(int)


def quitar(origen, destino):
    """Devuelve 'listo', 'sin aviso' o el motivo por el que no se pudo."""
    doc = pymupdf.open(origen)
    pag = doc[0]
    rs = renglones(pag)
    if not rs:
        return 'sin aviso'
    antes_txt = _plano(pag.get_text())
    aviso = _plano(' '.join(t for _, t in rs))
    antes = _imagen(pag)
    for r, _ in rs:
        m = r.height * 0.28
        pag.add_redact_annot(pymupdf.Rect(r.x0 - 1, r.y0 + m, r.x1 + 1, r.y1 - m), fill=False)
    pag.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    if _plano(pag.get_text()).replace(' ', '') != antes_txt.replace(' ', '').replace(aviso.replace(' ', ''), '', 1):
        return 'el texto de la página no quedó igual'
    dif = np.abs(_imagen(pag) - antes) > 40
    zona = np.zeros_like(dif)
    for r, _ in rs:
        k = 70 / 72
        zona[max(0, int(r.y0 * k) - 1):int(r.y1 * k) + 2, max(0, int(r.x0 * k) - 2):int(r.x1 * k) + 3] = True
    if (dif & ~zona).sum() > 3:
        return 'cambió algo fuera del aviso'
    n = len(doc)
    doc.save(destino, garbage=3, deflate=True)
    if len(pymupdf.open(destino)) != n:
        return 'no quedaron las mismas páginas'
    return 'listo'
