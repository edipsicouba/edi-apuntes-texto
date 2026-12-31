"""Fichas para revisar a ojo (31/12/2026, modo «fichas»).

De cada texto de «fichas.json.gz» ({id: [página, cómo]}) saca una página: su imagen y dónde está cada renglón, con lo que
dice. Con eso se arma, afuera de acá, una ficha que muestra el pedazo de escaneo y abajo el texto del .md, para aprobarla o
rechazarla. No cambia ningún archivo. Los paquetes (imágenes y renglones) van a la carpeta privada del Drive del EDI: acá no
queda ningún texto."""
import collections
import gzip
import io
import json
import os
import shutil
import tempfile
import time
import zipfile

import numpy as np
import pymupdf
from PIL import Image

from . import base_md, buzon, consenso, notas, red

PAQUETE_MB = 9
ANCHO = 1050                                             # píxeles de ancho de la imagen de una hoja común


def como_pdf(item, tmp):
    """El archivo como PDF, o None si no tiene páginas para mostrar."""
    tipo, id_ = item['tipo'], item['id']
    ruta = os.path.join(tmp, 'archivo')
    if tipo in ('Google Doc', 'Google Sheets'):
        if not buzon.bajar_exportado(id_, 'document' if tipo == 'Google Doc' else 'spreadsheets', 'pdf', ruta):
            raise IOError('no se pudo bajar')
        return ruta
    if not buzon.bajar_publico(id_, ruta, 3 << 30):
        raise IOError('no se pudo bajar')
    with open(ruta, 'rb') as f:
        magia = f.read(8)
    if magia.lstrip()[:4] == b'%PDF':
        return ruta
    if magia[:3] == b'\xff\xd8\xff' or magia[:4] in (b'\x89PNG', b'RIFF', b'II*\x00', b'MM\x00*') or magia[:3] == b'GIF':
        pdf = ruta + '.pdf'
        with open(pdf, 'wb') as f:
            f.write(pymupdf.open(ruta).convert_to_pdf())
        return pdf
    ext = 'rtf' if magia[:5] == b'{\\rtf' else None
    if magia[:2] == b'PK':
        with zipfile.ZipFile(ruta) as z:
            n = z.namelist()
        ext = next((e for p, e in (('word/', 'docx'), ('ppt/', 'pptx'), ('xl/', 'xlsx')) if any(x.startswith(p) for x in n)), None)
    elif magia[:4] == b'\xd0\xcf\x11\xe0':
        ext = {'Word': 'doc', 'Diapositivas': 'ppt', 'Planilla': 'xls'}.get(tipo, 'doc')
    if not ext:
        return None
    con = os.path.join(tmp, 'texto.' + ext)
    shutil.copy(ruta, con)
    return base_md._soffice(con, 'pdf', tmp)


def _gris(p, dpi):
    pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()


def pagina(p, como):
    """(imagen en gris, [[x0, y0, x1, y1, texto]] con las medidas en partes de 10.000 de la hoja)."""
    an, al = p.rect.width, p.rect.height
    dpi = int(min(300, (45e6 / (an * al)) ** .5 * 72))
    if como == 'd' and not p.rotation:                           # digital: los renglones salen del PDF
        rs = [r for b in base_md.bloques(p, False) for r in b]
        if sum(len(r['t']) for r in rs) > 60:
            return _gris(p, dpi), [[r['x0'] / an, r['y0'] / al, r['x1'] / an, r['y1'] / al, notas.visible(r['t'])] for r in rs]
    g, P = _gris(p, dpi), base_md.palabras()
    mejor = None
    for giro in (0, 1, 3, 2):
        h = np.rot90(g, giro).copy() if giro else g
        ms = []
        rs = consenso.renglones(red.leer(h, dpi / 72, ms))
        for r in rs:
            r['l'] = [(w[0], w[2], w[4]) for w in r['w']]
            r['eje'] = consenso._eje(r['w'], max(1, r['w'][0][3] - r['w'][0][1]))
        notas.poner(rs, ms, lambda r, x: consenso._altura(r['eje'], x))
        n = sum(1 for r in rs for w in r['w'] if len(w[4]) > 2 and P.conocida(consenso.nucleo(w[4])))
        if mejor is None or n > mejor[0]:
            mejor = (n, h, rs)
        if n >= 25:
            break
    _, h, rs = mejor
    H, W = h.shape[0] / dpi * 72, h.shape[1] / dpi * 72
    return h, [[r['x0'] / W, r['y0'] / H, r['x1'] / W, r['y1'] / H, notas.visible(' '.join(x[2] for x in r['l']))] for r in rs]


def _limpia(g):
    """Fondo blanco y letra negra, sin perder las partes claras."""
    import cv2
    m = cv2.resize(cv2.dilate(g, np.ones((9, 9), np.uint8)), None, fx=.12, fy=.12, interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.medianBlur(m, 15), (g.shape[1], g.shape[0])).astype(np.float32)
    r = np.clip(g.astype(np.float32) / np.maximum(m, 60) * 255, 0, 255)
    return np.clip((r - 60) * 255 / 165, 0, 255).astype(np.uint8)


def ficha(item, tmp):
    import cv2
    n, como = item['pag'], item['como']
    pdf = como_pdf(item, tmp)
    if not pdf:
        return None, None
    d = pymupdf.open(pdf)
    if d.needs_pass:
        d.authenticate('')
    n = min(n, len(d) - 1)
    g, rs = pagina(d[n], como)
    paso, tot = d[n].rect.width / max(1, d[n].rect.height), len(d)
    d.close()
    ancho = min(g.shape[1], int(ANCHO * (1.55 if g.shape[1] > 1.15 * g.shape[0] else 1)))   # dos hojas de un libro abiertas: más ancha
    im = cv2.resize(_limpia(g), (ancho, max(8, round(g.shape[0] * ancho / g.shape[1]))), interpolation=cv2.INTER_AREA)
    f = io.BytesIO()                                             # cuatro grises sin pérdida: la letra queda nítida y pesa la mitad
    Image.fromarray((np.round(im / 85) * 85).astype(np.uint8)).save(f, 'WEBP', lossless=True, quality=80, method=5)
    b = f.getvalue()
    e = lambda v: max(0, min(10000, round(v * 10000)))
    return b, dict(id=item['id'], pag=n, de=tot, w=im.shape[1], h=im.shape[0], r=[[e(a), e(b_), e(c), e(d_), t] for a, b_, c, d_, t in rs])


def uno(item):
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        try:
            b, j = ficha(item, tmp)
            return item['id'], b, j, 'ok' if b else 'sin páginas', time.time() - t0
        except Exception as e:
            return item['id'], None, None, f'falla: {type(e).__name__}: {str(e)[:80]}', time.time() - t0


def tanda(lista, parte, limite, trabajos, ejecutor):
    import concurrent.futures as cf
    cuenta, n, juntas, bytes_ = collections.Counter(), 0, [], 0

    def cerrar():
        nonlocal n, juntas, bytes_
        if not juntas:
            return
        n += 1
        nombre = f'{os.environ.get("TANDA") or "fichas"}-{parte:02d}-{n:02d}.zip'
        with tempfile.TemporaryDirectory() as tmp:
            z = os.path.join(tmp, nombre)
            with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as f:
                for id_, b, j in juntas:
                    f.writestr(id_ + '.webp', b)
                f.writestr('fichas.json', json.dumps([j for _, _, j in juntas], ensure_ascii=False, separators=(',', ':')), zipfile.ZIP_DEFLATED)
            buzon.subir_base(nombre, z, 'application/zip')
        print(f'Paquete {nombre}: {len(juntas)} fichas, {bytes_ >> 10} KB', flush=True)
        juntas, bytes_ = [], 0
    with ejecutor(max_workers=trabajos) as ex:
        it, env = iter(lista), {}

        def llenar():
            while len(env) < trabajos * 2 and time.time() < limite:
                x = next(it, None)
                if x is None:
                    return
                env[ex.submit(uno, x)] = x
        llenar()
        while env:
            for f in cf.wait(list(env), return_when=cf.FIRST_COMPLETED)[0]:
                x = env.pop(f)
                try:
                    id_, b, j, est, seg = f.result()
                except Exception as e:
                    id_, b, j, est, seg = x['id'], None, None, 'falla: ' + type(e).__name__, 0
                cuenta[est.split(':')[0]] += 1
                if est != 'ok':
                    print(f'{est} {id_}', flush=True)
                if b:
                    juntas.append((id_, b, j))
                    bytes_ += len(b) + len(json.dumps(j)) // 2
                    if bytes_ > PAQUETE_MB << 20:
                        cerrar()
            llenar()
    cerrar()
    print('Resumen:', dict(cuenta), flush=True)


def lista():
    with gzip.open(os.path.join(os.path.dirname(__file__), 'fichas.json.gz'), 'rt', encoding='utf-8') as f:
        return json.load(f)
