"""Tanda de conversión: toma su parte de los textos pendientes y los pasa a texto limpio.

Cada archivo:
  1. se baja,
  2. si ya es digital (Word, Docs, libro digital) se anota «Digital» y no se toca,
  3. si es escaneo se lee (OCR) y se arma de nuevo como documento: PDF y Word,
  4. si la lectura salió floja (máquina de escribir, fotocopia gastada) se anota «Difícil» y no se sube,
  5. si salió bien, el buzón reemplaza el PDF del EDI por el nuevo (mismo enlace) y guarda el Word.

Variables: PARTE / PARTES (qué porción le toca a esta máquina), MINUTOS (tiempo máximo), TRABAJOS (en paralelo),
MODO: «normal» (pendientes) o «rehacer» (los ya convertidos con el programa anterior: se devuelven al escaneo,
se convierten de nuevo con el programa corregido y solo se reemplazan si pasan el semáforo).
Desde el 6/12/2026 nada se reemplaza sin pasar el semáforo (semaforo.py); el resultado va a «Control de calidad».

MODO «escaneo» (programa 3, desde el 21/12/2026): en vez de volver a tipear el texto, arma el «escaneo mejorado»
(escaneo.py) a partir del original —la versión escaneada guardada en el historial, si el texto ya se había
convertido— y lo pone en el Drive del EDI y en el Drive público (el que lee la web), con el mismo ID en los dos.
CLAVES: cátedras separadas por coma (por ejemplo, las del Curso de Verano), o TODAS; hace falta en modo escaneo.

Desde el 30/12/2026 es lo que corre todas las mañanas con lo nuevo (SOLO_NUEVOS): ya no se vuelve a tipear nada.

MODO «control» (21/12/2026): no cambia ningún archivo. Baja cada texto visible de esas cátedras del Drive público y
anota en la pestaña «Control de textos» si abre, si está publicado, si se lee, si está completo y si es lo que dice
el título (control.py). Los que quedan «Para revisar» llevan una hoja de contacto.

MODO «limpiar» (30/12/2026): a los textos convertidos les saca el párrafo gris del principio (limpiar.py) y los pone
en los dos Drives con el mismo ID. No cambia el estado ni la versión escaneada guardada.

MODO «md» (31/12/2026): arma la base de textos en .md (base_md.py) a partir de la biblioteca pública. No cambia ningún
archivo: los .md y sus datos van en paquetes a una carpeta privada del Drive del EDI.

MODO «consenso» (31/12/2026): segunda lectura para esa misma base, solo de los textos de «segunda.json.gz» (los que tienen
páginas escaneadas y los digitales que guardan mal su texto). Cada página la leen Tesseract y una red neuronal (red.py), y se
vota palabra por palabra (consenso.py). Tampoco cambia ningún archivo.

MODO «fichas» (31/12/2026): una página de cada texto de «fichas.json.gz», con la imagen y sus renglones, para revisar a ojo si
el .md está bien (fichas.py). Van a la misma carpeta privada.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import traceback

from . import buzon, clasificar, control, escaneo, limpiar, semaforo, texto

# Textos que no están en castellano: ID del PDF del EDI → idioma de tesseract (por ahora, Francés de PS-839).
try:
    with open(os.path.join(os.path.dirname(__file__), 'idiomas.json'), encoding='utf-8') as _f:
        IDIOMAS = json.load(_f)
except (OSError, ValueError):
    IDIOMAS = {}

PARTES = int(os.environ.get('PARTES', '1'))
PARTE = int(os.environ.get('PARTE', '0'))
MINUTOS = float(os.environ.get('MINUTOS', '320'))
TRABAJOS = int(os.environ.get('TRABAJOS', str(max(1, (os.cpu_count() or 2) - 1))))
MAX_PAGINAS = int(os.environ.get('MAX_PAGINAS', '400'))
MAX_MB = float(os.environ.get('MAX_MB', '120'))
LIMITE = int(os.environ.get('LIMITE', '0') or 0)           # pruebas: como mucho esta cantidad por máquina
MODO = os.environ.get('MODO', 'normal') or 'normal'
PROGRAMA = 2                                              # versión del programa (orden de columnas, láminas, semáforo)
CLAVES = [c.strip().upper() for c in os.environ.get('CLAVES', '').replace(';', ',').split(',') if c.strip()]
SOLO_NUEVOS = os.environ.get('SOLO_NUEVOS', '') == '1'
HILOS_ESCANEO = int(os.environ.get('HILOS_ESCANEO', '2'))
MAX_MB_ESCANEO = float(os.environ.get('MAX_MB_ESCANEO', '400'))


def uno(item):
    id_ = item['id']
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        pdf = os.path.join(tmp, 'original.pdf')
        if (item.get('mb') or 0) > MAX_MB:
            buzon.estado(id_, 'Grande', detalle=f'{item.get("mb")} MB')
            return id_, 'Grande', 0
        if not buzon.bajar(id_, pdf):
            buzon.estado(id_, 'Error', detalle='no se pudo bajar')
            return id_, 'Error', 0
        try:
            tipo, paginas, prop = clasificar.clasificar(pdf)
        except Exception as e:
            buzon.estado(id_, 'Error', detalle=f'no abre como PDF: {type(e).__name__}')
            return id_, 'Error', 0
        if tipo != 'escaneo':
            j = buzon.estado(id_, 'Digital', paginas=paginas, detalle=f'{int(prop * 100)} % escaneado')
            if j.get('estado') == 'Convertido' and j.get('word'):
                # era una versión en texto nuestra que había quedado mal anotada: el buzón la reconoce
                # por su Word y la deja «Convertido»; acá solo se mide para «Control de calidad»
                medir_de_nuevo(id_, j['word'], tmp)
                return id_, 'Convertido', time.time() - t0
            return id_, 'Digital', time.time() - t0
        if paginas > MAX_PAGINAS:
            buzon.estado(id_, 'Grande', paginas=paginas, detalle=f'{paginas} páginas')
            return id_, 'Grande', 0
        return convertir_y_subir(item, pdf, paginas, tmp, t0)


def medir_de_nuevo(id_, word, tmp):
    """Mide con el semáforo el Word de un archivo que ya estaba convertido. No cambia el archivo."""
    docx = os.path.join(tmp, 'actual.docx')
    try:
        if buzon.bajar_archivo(word, docx, b'PK'):
            m = semaforo.medir(docx)
            buzon.control(id_, ahora=m['color'], motivo_ahora=m['motivo'], raras=f"{m['desconocidas']:.1f}",
                          hecho='ya estaba convertido: se midió de nuevo')
    except Exception as e:
        print(f'  sin medir: {id_} ({type(e).__name__})', flush=True)


def convertir_y_subir(item, pdf, paginas, tmp, t0, viejo=None):
    """Convierte, mide con el semáforo y reemplaza solo si no sale rojo. Anota todo en «Control de calidad»."""
    id_ = item['id']
    docx = os.path.join(tmp, 'texto.docx')
    r = texto.convertir(pdf, docx, item.get('titulo') or 'Texto', idioma=IDIOMAS.get(id_, 'spa'))
    datos = dict(columnas=r.get('paginas_columnas', 0), imagenes=r.get('paginas_imagen', 0), subrayadas=r.get('paginas_subrayadas', 0))
    antes = {}
    if viejo is not None:
        mv, par = viejo
        try:
            par = semaforo.parecido(par, docx) if isinstance(par, str) else par
        except Exception:
            par = None
        c, mot = semaforo.color_antes(mv, r, par)
        antes = dict(antes=c, motivo_antes=mot, parecido=par if par is not None else '')
    if r['dificil'] and not r.get('blando'):
        buzon.estado(id_, 'Difícil', paginas=paginas, confianza=r['confianza'], detalle=r.get('motivo') or 'lectura floja')
        buzon.control(id_, ahora='rojo', motivo_ahora=r.get('motivo') or 'lectura floja', hecho='queda el escaneo', **antes, **datos)
        return id_, 'Difícil', time.time() - t0
    m = semaforo.medir(docx, paginas)
    raras = f"{m['desconocidas']:.1f}" if viejo is None or not viejo[0] else f"{viejo[0]['desconocidas']:.1f} → {m['desconocidas']:.1f}"
    nota = ''
    if r['dificil']:
        # subrayados o algunas páginas flojas: pasa solo si el texto salió verde
        if m['color'] != 'verde':
            motivo = r['motivo'] + '; ' + (m['motivo'] or 'semáforo ' + m['color'])
            buzon.estado(id_, 'Difícil', paginas=paginas, confianza=r['confianza'], detalle=motivo)
            buzon.control(id_, ahora='rojo', motivo_ahora=motivo, raras=raras, hecho='queda el escaneo', **antes, **datos)
            return id_, 'Difícil', time.time() - t0
        nota = r['motivo'] + ', pero el texto salió bien'
    texto.a_pdf(docx, tmp)
    salida = os.path.join(tmp, 'texto.pdf')
    if not os.path.exists(salida):
        buzon.estado(id_, 'Error', detalle='no se pudo armar el PDF')
        return id_, 'Error', 0
    if m['color'] == 'rojo':
        buzon.estado(id_, 'Difícil', paginas=paginas, confianza=r['confianza'], detalle='semáforo: ' + m['motivo'])
        buzon.control(id_, ahora='rojo', motivo_ahora=m['motivo'], raras=raras, hecho='queda el escaneo', **antes, **datos)
        return id_, 'Difícil', time.time() - t0
    j = buzon.subir(id_, salida, docx, paginas=paginas, confianza=r['confianza'], palabras=r['palabras'],
                    programa=PROGRAMA, semaforo=m['color'], motivo=m['motivo'] or nota)
    if j.get('pausa'):
        return id_, 'Pausa', time.time() - t0
    if j.get('estado') == 'Difícil':
        buzon.control(id_, ahora='rojo', motivo_ahora='poco texto por página: casi todo imágenes', raras=raras, hecho='queda el escaneo', **antes, **datos)
        return id_, 'Difícil', time.time() - t0
    buzon.control(id_, ahora=m['color'], motivo_ahora='; '.join(x for x in (m['motivo'], nota) if x), raras=raras,
                  hecho='convertido con el programa corregido', **antes, **datos)
    return id_, 'Convertido', time.time() - t0


def rehacer(item):
    """Un PDF convertido con el programa anterior: se guarda el Word viejo para comparar, el PDF vuelve al
    escaneo y se convierte de nuevo. Si la versión nueva sale roja, queda el escaneo."""
    id_ = item['id']
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        mv, viejo_docx = None, os.path.join(tmp, 'viejo.docx')
        if item.get('word') and buzon.bajar_archivo(item['word'], viejo_docx, b'PK'):
            try:
                mv = semaforo.medir(viejo_docx, item.get('paginas'))
            except Exception:
                mv = None
        j = buzon.restaurar(id_, motivo='se vuelve a convertir con el programa corregido (6/12)')
        if not j.get('ok'):
            buzon.control(id_, hecho='sin rehacer: ' + str(j.get('error', ''))[:120])
            return id_, 'SinRehacer', 0
        pdf = os.path.join(tmp, 'original.pdf')
        if not buzon.bajar(id_, pdf):
            buzon.estado(id_, 'Error', detalle='no se pudo bajar el escaneo restaurado')
            return id_, 'Error', 0
        try:
            tipo, paginas, prop = clasificar.clasificar(pdf)
        except Exception as e:
            buzon.estado(id_, 'Error', detalle=f'no abre como PDF: {type(e).__name__}')
            return id_, 'Error', 0
        if paginas > MAX_PAGINAS:
            buzon.estado(id_, 'Grande', paginas=paginas, detalle=f'{paginas} páginas')
            return id_, 'Grande', 0
        par = viejo_docx if mv else None
        return convertir_y_subir(item, pdf, paginas, tmp, t0, viejo=(mv, par))


def escanear(item):
    """Programa 3: el escaneo mejorado de un texto. Si algo no sale bien, el archivo queda como estaba y en
    «Detalle» se anota por qué."""
    id_ = item['id']
    t0 = time.time()
    estado = item.get('estado') or ''
    with tempfile.TemporaryDirectory() as tmp:
        orig = os.path.join(tmp, 'original.pdf')
        if (item.get('mb') or 0) > MAX_MB_ESCANEO:
            buzon.nota(id_, f'programa 3: muy grande ({item.get("mb")} MB), queda como estaba')
            return id_, 'Grande', 0
        if item.get('rev'):                                 # la versión escaneada guardada en el historial
            ok = buzon.bajar_original(id_, item['rev'], orig)
        elif estado in ('Convertido', 'Escaneo mejorado'):
            buzon.nota(id_, 'programa 3: no está guardada la versión escaneada; queda como estaba')
            return id_, 'SinOriginal', 0
        else:                                               # nunca se convirtió: el archivo de hoy es el original
            ok = buzon.bajar(id_, orig)
        if not ok:
            buzon.nota(id_, 'programa 3: no se pudo bajar el original; queda como estaba')
            return id_, 'SinBajar', 0
        if estado in ('', 'Restaurado'):                    # nunca pasó por el programa: ¿es un escaneo?
            try:
                tipo, paginas, prop = clasificar.clasificar(orig)
            except Exception as e:
                buzon.estado(id_, 'Error', detalle=f'no abre como PDF: {type(e).__name__}')
                return id_, 'Error', 0
            if tipo != 'escaneo':
                buzon.estado(id_, 'Digital', paginas=paginas, detalle=f'{int(prop * 100)} % escaneado')
                return id_, 'Digital', time.time() - t0
        nuevo = os.path.join(tmp, 'nuevo.pdf')
        inf = escaneo.mejorar(orig, nuevo, idioma=IDIOMAS.get(id_, 'spa'), titulo=item.get('titulo') or '', hilos=HILOS_ESCANEO)
        if inf.get('problema'):
            buzon.nota(id_, 'programa 3: no se subió, ' + inf['problema'])
            return id_, 'Revisar', time.time() - t0
        j = buzon.subir_escaneo(id_, nuevo, paginas=inf['paginas'], detalle=escaneo.resumen(inf), programa=escaneo.PROGRAMA)
        if not j.get('ok'):
            buzon.nota(id_, 'programa 3: ' + str(j.get('error', 'no se pudo subir'))[:150])
            return id_, 'SinSubir', time.time() - t0
        print(f'  {id_}: {escaneo.resumen(inf)}; {inf["kb_antes"]} → {inf["kb_despues"]} KB; '
              f'publicado: {j.get("publicado")}', flush=True)
        return id_, 'Mejorado' if j.get('publicado') else 'MejoradoSinPublicar', time.time() - t0


def limpiar_uno(item):
    """Saca el aviso del principio. Si no está o algo no da, el archivo queda como estaba."""
    id_ = item['id']
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        ahora, nuevo = os.path.join(tmp, 'ahora.pdf'), os.path.join(tmp, 'nuevo.pdf')
        if not buzon.bajar(id_, ahora):
            return id_, 'SinBajar', 0
        r = limpiar.quitar(ahora, nuevo)
        if r != 'listo':
            if r != 'sin aviso':
                print(f'  {id_}: {r}', flush=True)
            return id_, 'SinAviso' if r == 'sin aviso' else 'Revisar', time.time() - t0
        j = buzon.reemplazar(id_, nuevo)
        return id_, ('Limpio' if j['publicado'] else 'LimpioSinPublicar') if j['ok'] else 'SinSubir', time.time() - t0


def revisar(item):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            return control.revisar(item, tmp)
        except Exception as e:
            traceback.print_exc()
            return {'Archivo EDI (ID)': item['id'], 'Archivo público (ID)': item.get('gemelo', ''), 'Clave': item.get('clave', ''),
                    'Título': item.get('titulo', ''), 'Tipo': item.get('tipo', ''), 'Resultado': 'Para revisar',
                    'Motivos': f'el control falló ({type(e).__name__})'}


def controlar(limite):
    lista = buzon.lista_control(CLAVES, PARTE, PARTES)
    if LIMITE:
        lista = lista[:LIMITE]
    print(f'Modo control ({", ".join(CLAVES)}). Parte {PARTE + 1} de {PARTES}: {len(lista)} textos, {TRABAJOS} a la vez', flush=True)
    cuenta, filas = {}, []
    with cf.ProcessPoolExecutor(max_workers=TRABAJOS) as ex:
        futuros = {ex.submit(revisar, x): x for x in lista}
        for f in cf.as_completed(futuros):
            fila = f.result()
            cuenta[fila['Resultado']] = cuenta.get(fila['Resultado'], 0) + 1
            print(f'{fila["Resultado"]:12} {fila["Archivo EDI (ID)"]} {fila.get("Motivos", "")}', flush=True)
            filas.append(fila)
            if len(filas) >= 20:
                buzon.anotar_control(filas)
                filas = []
            if time.time() > limite:
                print('Se acabó el tiempo: lo que falta queda para otra corrida.', flush=True)
                for g in futuros:
                    g.cancel()
                break
    buzon.anotar_control(filas)
    print('Resumen:', ', '.join(f'{k}: {v}' for k, v in sorted(cuenta.items())) or 'nada para controlar', flush=True)


def base(limite):
    """Los textos distintos de la biblioteca (uno por archivo, aunque lo usen varias cátedras), repartidos parejo."""
    from . import base_md
    textos, cats = buzon.lista_base()
    por_id = {}
    for clave, seccion, titulo, id_, tipo, mb, nombre in textos:
        if CLAVES and 'TODAS' not in CLAVES and clave not in CLAVES:
            continue
        c = cats.get(clave) or ['', '', '']
        x = por_id.setdefault(id_, dict(id=id_, titulo=titulo, tipo=tipo, mb=float(mb or 0), nombre=nombre, usos=[]))
        x['usos'].append(dict(clave=clave, seccion=seccion, carrera=c[0], materia=c[1], catedra=c[2]))
    solo, partes = [i for i in os.environ.get('IDS', '').replace(';', ',').split(',') if i.strip()], PARTES
    if solo and solo[0].startswith('mixtos'):                 # «mixtos/40»: los digitales con alguna hoja escaneada (grupo «m» de la lista), en 40 partes
        partes = int((solo[0].split('/') + ['40'])[1])
        solo = ['mixtos']
    if solo and re.match(r'armar/\d+$', solo[0]):                       # «armar/20»: arma todo de nuevo con lo ya leído, sin volver a leer
        from . import armar
        return armar.tanda(por_id, PARTE, int(solo[0].split('/')[1]), max(TRABAJOS, os.cpu_count() or 1))
    sueltas, pedazos = {}, []
    if solo and re.match(r'(?:hojas|pendientes)/\d+$', solo[0]):      # «hojas/40»: solo algunas hojas de algunos textos; «pendientes/40»: los textos que faltaron
        cual, n = solo[0].split('/')
        partes = int(n)
        import gzip
        import json
        with gzip.open(os.path.join(os.path.dirname(__file__), cual + '.json.gz'), 'rt', encoding='utf-8') as f:
            sueltas = json.load(f)                                # {id: [hoja, …]}, [id, …] o [[id, [hoja, …]], …]: un libro enorme, en varios pedazos
        pedazos = [p for p in sueltas if isinstance(p, list)] if isinstance(sueltas, list) else []
        solo = [p[0] for p in pedazos] or list(sueltas)
        sueltas = sueltas if isinstance(sueltas, dict) else {}
    lista = [x for x in por_id.values() if not solo or solo == ['mixtos'] or x['id'] in set(solo)]
    peso = lambda x: x['mb'] + 1.5
    if MODO == 'consenso':                                    # segunda lectura: solo los textos de la lista (páginas a leer e idioma)
        os.environ['LECTURA'] = 'consenso'
        import gzip
        import json
        with gzip.open(os.path.join(os.path.dirname(__file__), 'segunda.json.gz'), 'rt', encoding='utf-8') as f:
            seg = json.load(f)
        hay = {x['id']: x for x in lista}
        # desde el 1/1/2027 los digitales se leen de nuevo todos: el programa ahora mira también negritas, subrayados, ítems, tablas y alineación
        lista = [dict(hay.get(i, dict(id=i, falta=1)), pags=v[0], idioma=v[1], grupo=v[2] if len(v) > 2 else 's', solo_ocr=False)
                 for i, v in seg.items() if not solo or i in solo or solo == ['mixtos'] and len(v) > 3]
        for x in lista:
            if sueltas.get(x['id']):
                x.update(hojas=sueltas[x['id']], pags=len(sueltas[x['id']]))
        if pedazos:
            de = {x['id']: x for x in lista}
            lista = [dict(de[i], hojas=h, pags=len(h)) for i, h in pedazos if i in de]
        if solo == ['mixtos']:
            for x in lista:
                x['pags'] = seg[x['id']][3]                   # lo que tardó la primera vez, en hojas
        peso = lambda x: x['pags'] + 1.0                      # el reparto sale solo de la lista: igual en todas las máquinas
    if MODO == 'fichas':                                      # una página de cada texto de la lista, para revisar a ojo
        from . import fichas
        hay, lista = {x['id']: x for x in lista}, []
        for i, (n, como) in fichas.lista().items():
            lista.append(dict(hay.get(i, dict(id=i, falta=1, mb=1.0)), pag=n, como=como))
        peso = lambda x: 1.0 + min(20, x['mb'] / 10)
    # reparto por peso: a cada máquina le toca más o menos el mismo trabajo
    carga, mia = [0.0] * partes, []
    # los digitales, que van rápido, en las primeras máquinas: así sus paquetes están primero
    rapidas = partes // 5 if partes >= 60 and any(x.get('grupo') == 'd' for x in lista) else 0
    for x in sorted(lista, key=lambda x: (-peso(x), x['id'])):
        cuales = range(partes) if not rapidas else range(rapidas) if x.get('grupo') == 'd' else range(rapidas, partes)
        k = min(cuales, key=lambda i: (carga[i], i))
        carga[k] += peso(x)
        if k == PARTE and not x.get('falta'):
            mia.append(x)
    mia.sort(key=peso, reverse=MODO == 'consenso')            # un libro de mil páginas lleva horas y lo lee un solo proceso: si empieza último, los otros tres quedan esperando
    if LIMITE:
        mia = mia[::max(1, len(mia) // LIMITE)][:LIMITE]
    print(f'Modo {MODO}. Parte {PARTE + 1} de {partes}: {len(mia)} textos (de {len(lista)} distintos), {TRABAJOS} a la vez', flush=True)
    if MODO == 'fichas':
        return fichas.tanda(mia, PARTE, limite, max(TRABAJOS, os.cpu_count() or 1), cf.ProcessPoolExecutor)
    base_md.tanda(mia, PARTE, limite, max(TRABAJOS, os.cpu_count() or 1), cf.ProcessPoolExecutor)


def seguro(item):
    if MODO == 'escaneo':
        try:
            return escanear(item)
        except SystemExit:
            raise
        except Exception as e:
            traceback.print_exc()
            buzon.nota(item['id'], f'programa 3: falló ({type(e).__name__}: {str(e)[:120]}); queda como estaba')
            return item['id'], 'Falló', 0
    if MODO == 'limpiar':
        try:
            return limpiar_uno(item)
        except SystemExit:
            raise
        except Exception as e:
            traceback.print_exc()
            return item['id'], 'Falló', 0
    try:
        return rehacer(item) if MODO == 'rehacer' else uno(item)
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        try:
            buzon.estado(item['id'], 'Error', detalle=f'{type(e).__name__}: {str(e)[:150]}')
        except Exception:
            pass
        return item['id'], 'Error', 0


def main():
    limite = time.time() + MINUTOS * 60
    if MODO in ('escaneo', 'control', 'limpiar') and not CLAVES:
        print(f'Modo {MODO}: falta elegir las cátedras (claves), por ejemplo PS-798,PS-719, o TODAS.', flush=True)
        return
    if MODO == 'control':
        return controlar(limite)
    if MODO in ('md', 'consenso', 'fichas'):
        return base(limite)
    lista = buzon.pendientes('escaneo', CLAVES) if MODO in ('escaneo', 'limpiar') else buzon.pendientes(MODO)
    if MODO == 'limpiar':
        lista = [x for x in lista if x.get('estado') == 'Convertido']
    if MODO == 'escaneo':                                     # los libros enormes ya se ven como el escaneo original: no se tocan
        lista = [x for x in lista if x.get('estado') != 'Grande']
        if SOLO_NUEVOS:                                       # tarea de cada mañana: lo que se sumó y todavía nadie revisó
            lista = [x for x in lista if (x.get('estado') or '') in ('', 'Restaurado')]
    mia = [x for x in lista if int(hashlib.md5(x['id'].encode()).hexdigest(), 16) % PARTES == PARTE]
    mia.sort(key=lambda x: x.get('mb') or 0)                  # primero los livianos: avanza más rápido
    if LIMITE:
        mia = mia[:LIMITE]
    print(f'Modo {MODO}{" (" + ", ".join(CLAVES) + ")" if CLAVES else ""}. Parte {PARTE + 1} de {PARTES}: '
          f'{len(mia)} pendientes (de {len(lista)} en total), {TRABAJOS} a la vez', flush=True)
    cuenta = {}
    with cf.ProcessPoolExecutor(max_workers=TRABAJOS) as ex:
        enviados = {}
        it = iter(mia)
        def llenar():
            while len(enviados) < TRABAJOS * 2 and time.time() < limite:
                x = next(it, None)
                if x is None:
                    return
                enviados[ex.submit(seguro, x)] = x
        llenar()
        while enviados:
            listos, _ = cf.wait(list(enviados), return_when=cf.FIRST_COMPLETED)
            for f in listos:
                enviados.pop(f)
                id_, est, seg = f.result()
                cuenta[est] = cuenta.get(est, 0) + 1
                print(f'{est:10} {id_} {seg:6.0f} s', flush=True)
            llenar()
    print('Resumen:', ', '.join(f'{k}: {v}' for k, v in sorted(cuenta.items())) or 'nada pendiente', flush=True)


if __name__ == '__main__':
    sys.exit(main())
