"""Control de los textos publicados (diciembre 2026): lo que ve un estudiante cuando abre un texto en la web.

Por cada texto visible de las cátedras pedidas se baja el archivo del Drive público (como lo baja la web) y se mira:
  1. Abre: está en el Drive público, el enlace lo entrega y, si es PDF, es válido y tiene páginas.
  2. Publicado: el archivo público es igual al del Drive del EDI.
  3. Se lee: un escaneo tiene buscador (capa de texto) y ninguna página de muestra quedó girada; un PDF digital tiene
     texto para buscar y no es basura (más de 20 % de palabras que no existen; de 8 a 20 % va como aviso: nombres,
     citas en otros idiomas y cortes de palabra suben ese número en textos normales).
  4. Completo: si el título dice «pp. 85-143», tiene por lo menos tres cuartas partes de esas páginas.
  5. Es lo que dice el título: en las primeras páginas aparece alguna palabra del título (solo aviso: en los capítulos
     no suele estar el nombre del autor ni del libro).
Lo que no lo manda a revisar va como aviso (más de 20 MB, páginas escaneadas sueltas sin buscador, título).
Los que quedan «Para revisar» llevan una hoja de contacto (las primeras páginas en miniatura) en el Drive del EDI.
En los registros de GitHub (públicos) no se escribe texto de los apuntes: solo ID, números y motivos.
"""
import os
import re
import unicodedata

import numpy as np
import pymupdf
from PIL import Image

from . import buzon, clasificar, cortes, escaneo, semaforo

pymupdf.TOOLS.mupdf_display_errors(False)

VACIAS = set('''desde entre sobre hacia hasta contra durante mediante segun texto textos clase clases capitulo
parte tomo volumen edicion articulo seleccion unidad modulo programa catedra apunte apuntes pagina paginas
completo completa libro'''.split())
PAGINAS = re.compile(r'\b(?:pp?|p[áa]gs?|p[áa]ginas?)\.?\s*(\d{1,4})\s*(?:-|–|—|a)\s*(\d{1,4})', re.I)
DESCONOCIDAS_AVISO = 8.0                                # % de palabras que no existen en un PDF digital: aviso
DESCONOCIDAS_MAX = 20.0                                 # más que esto: el texto que se copia o se busca es basura


def _norm(s):
    s = unicodedata.normalize('NFD', str(s).lower())
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn')


def palabras_titulo(titulo):
    t = re.sub(r'\.(pdf|docx?)$', '', str(titulo or ''), flags=re.I)
    t = re.sub(r'·\s*apuntes edi.*$', '', t, flags=re.I)
    return {w for w in re.findall(r'[a-zñ]{5,}', _norm(t)) if w not in VACIAS}


def _gris(pg, dpi):
    pix = pg.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)


def hoja_de_contacto(d, salida, maximo=24, ancho=170, columnas=6):
    """Primeras páginas en miniatura, en una grilla (JPEG liviano)."""
    th = []
    for pg in list(d)[:maximo]:
        e = ancho / max(1.0, pg.rect.width)
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(e, e), colorspace=pymupdf.csRGB)
        th.append(Image.frombytes('RGB', (pix.w, pix.h), pix.samples))
    if not th:
        return False
    alto = max(i.height for i in th)
    filas = (len(th) + columnas - 1) // columnas
    lienzo = Image.new('RGB', (columnas * (ancho + 8) + 8, filas * (alto + 8) + 8), (90, 90, 90))
    for k, im in enumerate(th):
        lienzo.paste(im, (8 + (k % columnas) * (ancho + 8), 8 + (k // columnas) * (alto + 8)))
    lienzo.save(salida, quality=72)
    return True


def revisar(item, tmp):
    """Fila para la pestaña «Control de textos» (diccionario por columna)."""
    motivos, avisos = [], []
    a, b = item.get('a') or {}, item.get('b') or {}
    fila = {'Archivo EDI (ID)': item['id'], 'Archivo público (ID)': item.get('gemelo', ''), 'Clave': item.get('clave', ''),
            'Título': item.get('titulo', ''), 'Tipo': item.get('tipo', ''), 'MB': item.get('mb', ''),
            'Abre': '', 'Publicado': '', 'Se lee': '', 'Completo': '', 'Título en el texto': '', 'Páginas': ''}
    if str(item['id']).lower().startswith('http'):
        fila.update({'Abre': 'Es un enlace', 'Publicado': '—', 'Se lee': '—', 'Completo': '—', 'Título en el texto': '—',
                     'Resultado': 'Bien', 'Motivos': '', 'Avisos': ''})
        return fila
    # 1. abre (en el Drive público, como lo baja la web)
    if not item.get('gemelo'):
        motivos.append('no tiene gemelo en el Drive público')
    elif b.get('error'):
        motivos.append('no está en el Drive público')
    elif b.get('papelera'):
        motivos.append('está en la papelera del Drive público')
    mime = (b.get('mime') or a.get('mime') or '').lower()
    nativo = mime.startswith('application/vnd.google-apps')
    es_pdf = 'pdf' in mime or (not mime and 'pdf' in str(item.get('tipo', '')).lower())
    ruta = None
    if not motivos:
        if nativo:
            fila['Abre'] = 'Sí (documento de Google)'
        else:
            ruta = os.path.join(tmp, 'publico.pdf' if es_pdf else 'publico.bin')
            if buzon.bajar_archivo(item['gemelo'], ruta, b'%PDF-' if es_pdf else b''):
                fila['Abre'] = 'Sí'
            else:
                motivos.append('el enlace público no entrega el archivo' + (' como PDF' if es_pdf else ''))
                ruta = None
    if fila['Abre'] == '':
        fila['Abre'] = 'No'
    # 2. publicado: el público es igual al del EDI
    if nativo:
        fila['Publicado'] = '—'
    elif a.get('md5') and b.get('md5'):
        fila['Publicado'] = 'Sí' if a['md5'] == b['md5'] else 'No'
        if a['md5'] != b['md5']:
            motivos.append('el archivo público no es igual al del EDI')
    else:
        fila['Publicado'] = '?'
    detalle = str(item.get('detalle') or '')
    if detalle.startswith('programa 3:') and item.get('estado') != 'Escaneo mejorado':
        motivos.append('escaneo mejorado sin hacer: ' + detalle[len('programa 3:'):].strip()[:80])
    try:
        mb = float(str(item.get('mb') or 0).replace(',', '.'))
    except ValueError:
        mb = 0
    if mb > 20:
        avisos.append(f'pesa {mb:.0f} MB')
    if ruta and es_pdf:
        try:
            d = pymupdf.open(ruta)
            n = len(d)
        except Exception:
            d, n = None, 0
            motivos.append('no abre como PDF')
        fila['Páginas'] = n
        if d is not None and n == 0:
            motivos.append('el PDF no tiene páginas')
        if d is not None and n:
            _leer(d, n, item, fila, motivos, avisos, tmp, ruta)
            if item.get('estado') == 'Escaneo mejorado':
                try:
                    x = cortes.resumen(cortes.revisar(d))
                    if x:
                        avisos.append(x)
                    u = cortes.ancho_util(d)
                    if u and u < .68:
                        avisos.append(f'letra chica: el texto ocupa el {u * 100:.0f} % del ancho de la hoja')
                    for malas, que in ((cortes.de_costado(d), 'de costado'), (cortes.con_trama(d), 'con mancha de puntitos')):
                        if malas:
                            avisos.append(f'{que}: {len(malas)} págs. ({", ".join(map(str, malas[:14]))}{"…" if len(malas) > 14 else ""})')
                except Exception as e:
                    print(f'  {item["id"]}: sin revisar los cortes ({type(e).__name__}: {e})', flush=True)
            if motivos:
                foto = os.path.join(tmp, 'contacto.jpg')
                try:
                    if hoja_de_contacto(d, foto):
                        fila['Hoja de contacto'] = buzon.subir_hoja(f'{item.get("clave", "")} {item["id"]}', foto)
                except Exception as e:
                    print(f'  {item["id"]}: sin hoja de contacto ({type(e).__name__})', flush=True)
    fila['Resultado'] = 'Para revisar' if motivos else 'Bien'
    fila['Motivos'] = '; '.join(motivos)
    fila['Avisos'] = '; '.join(avisos)
    return fila


def _leer(d, n, item, fila, motivos, avisos, tmp, ruta):
    letras = [len(p.get_text().strip()) for p in d]
    escaneadas = [i for i, p in enumerate(d) if clasificar.es_escaneo(p)]
    if len(escaneadas) >= .5 * n:                                   # un escaneo
        sin = [i for i in escaneadas if letras[i] < 30]
        giradas, muestra = 0, sorted({0, n // 3, (2 * n) // 3, n - 1})
        for i in muestra:
            if letras[i] < 200:                                     # poca letra: la orientación no es confiable
                continue
            try:
                if escaneo.orientacion(_gris(d[i], escaneo.DPI), tmp) not in (0, None):
                    giradas += 1
            except Exception:
                pass
        partes = []
        if len(sin) > .25 * n:
            motivos.append(f'escaneo sin buscador en {len(sin)} de {n} págs.')
            partes.append('sin buscador')
        elif sin:
            avisos.append(f'{len(sin)} págs. escaneadas sin texto (figuras o en blanco)')
        if giradas:
            motivos.append(f'{giradas} de {len(muestra)} págs. de muestra parecen giradas')
            partes.append('girada')
        if item.get('estado') != 'Escaneo mejorado':
            avisos.append('escaneo sin mejorar')
        fila['Se lee'] = 'Escaneo' + (': ' + ', '.join(partes) if partes else ' con buscador')
    else:                                                           # un PDF digital
        try:
            m = semaforo.medir(ruta)
            desc = float(m.get('desconocidas') or 0)
        except Exception:
            desc = 0.0
        if escaneadas:
            sin = [i for i in escaneadas if letras[i] < 30]
            if sin:
                avisos.append(f'{len(sin)} págs. escaneadas sin buscador adentro del PDF')
        if sum(letras) < 20 * n:
            motivos.append('no tiene texto para buscar ni copiar (las páginas son imágenes o letras dibujadas)')
            fila['Se lee'] = 'Sin texto'
        else:
            if desc > DESCONOCIDAS_MAX:
                motivos.append(f'{desc:.0f} % de palabras que no existen: el texto que se busca o se copia no sirve')
            elif desc > DESCONOCIDAS_AVISO:
                avisos.append(f'{desc:.0f} % de palabras que no existen')
            fila['Se lee'] = f'Digital ({desc:.1f} % de palabras que no existen)'
    m = PAGINAS.search(str(item.get('titulo', '')))
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        if 0 < x < y and y - x < 1500:
            esperadas = y - x + 1
            fila['Completo'] = f'{n} de {esperadas} págs.'
            if n < .75 * esperadas:
                motivos.append(f'tiene {n} págs. y el título dice {x}-{y}')
        else:
            fila['Completo'] = '—'
    else:
        fila['Completo'] = '—'
    pal = palabras_titulo(item.get('titulo', ''))
    if len(pal) >= 2:
        texto = _norm(' '.join(d[i].get_text() for i in range(min(3, n))))
        if not texto.strip():
            fila['Título en el texto'] = '—'
        elif any(w in texto for w in pal):
            fila['Título en el texto'] = 'Sí'
        else:
            fila['Título en el texto'] = 'No'
            avisos.append('en las primeras páginas no aparece ninguna palabra del título')
    else:
        fila['Título en el texto'] = '—'
