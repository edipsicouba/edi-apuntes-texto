"""Conversación con el buzón del EDI (implementación aparte del script «Apuntes digitales EDI»).

Las máquinas de GitHub no tienen cuenta de Google: bajan cada PDF por su enlace público (los textos
están compartidos con enlace) y le entregan los resultados al buzón, que los guarda en el Drive del EDI.
"""
import base64
import hashlib
import os
import random
import time

import requests

URL = os.environ.get('EDI_URL', '')
CLAVE = os.environ.get('EDI_CLAVE', '')
LOCAL = os.environ.get('EDI_LOCAL', '')        # pruebas: carpeta con los PDF y un buzón falso


def _pedir(datos, intentos=4):
    datos = dict(datos, clave=CLAVE)
    for k in range(intentos):
        try:
            r = requests.post(URL, json=datos, timeout=300)
            if r.status_code == 200:
                j = r.json()
                if j.get('ok'):
                    return j
                if j.get('error') == 'clave':
                    raise SystemExit('El buzón rechazó la clave: revisá el secreto EDI_CLAVE en GitHub.')
                raise RuntimeError(j.get('error', 'respuesta sin detalle'))
        except (requests.RequestException, ValueError, RuntimeError) as e:
            if k == intentos - 1:
                raise
            print(f'  buzón: reintento ({type(e).__name__})', flush=True)
        time.sleep(random.uniform(6, 14) * (k + 1))
    raise RuntimeError('el buzón no respondió')


def pendientes(modo='normal', claves=None):
    datos = {'accion': 'pendientes', 'modo': modo}
    if claves:
        datos['claves'] = list(claves)
    return _pedir(datos)['lista']


def estado(id_, estado_, **extra):
    return _pedir(dict(extra, accion='estado', id=id_, estado=estado_))


def subir(id_, pdf, docx, **extra):
    with open(pdf, 'rb') as f:
        p = base64.b64encode(f.read()).decode()
    with open(docx, 'rb') as f:
        w = base64.b64encode(f.read()).decode()
    return _pedir(dict(extra, accion='subir', id=id_, pdf=p, docx=w))


def restaurar(id_, motivo=''):
    """Vuelve el PDF a su versión escaneada (la guardada al convertirlo). Devuelve la respuesta del buzón."""
    datos = dict(accion='restaurar', id=id_, motivo=motivo, clave=CLAVE)
    r = requests.post(URL, json=datos, timeout=300)
    return r.json() if r.status_code == 200 else {'ok': False, 'error': f'HTTP {r.status_code}'}


def control(id_, hecho='', **datos):
    """Anota el semáforo en la hoja «Control de calidad». «hecho» va a la columna «Qué se hizo».

    Es solo un registro: si falla, el archivo queda como ya quedó y no se marca error.
    (Hasta el 6/12 esto se mandaba como «accion», que pisaba la acción del pedido: el buzón
    respondía «acción desconocida» y el archivo, ya convertido, quedaba anotado como error.)"""
    try:
        _pedir(dict(datos, hecho=hecho, accion='control', id=id_), intentos=2)
        return True
    except Exception as e:
        print(f'  control sin anotar: {id_} ({type(e).__name__})', flush=True)
        return False


def bajar_archivo(id_, destino, magia):
    """Baja un archivo compartido con enlace (por ejemplo el Word) y comprueba que empiece como debe."""
    url = f'https://drive.usercontent.google.com/download?id={id_}&export=download&confirm=t'
    for k in range(3):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                if r.status_code == 200 and 'html' not in r.headers.get('content-type', ''):
                    with open(destino, 'wb') as f:
                        for trozo in r.iter_content(1 << 20):
                            f.write(trozo)
                    with open(destino, 'rb') as f:
                        if f.read(len(magia)) == magia:
                            return True
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return False


def bajar(id_, destino):
    """Baja el archivo por su enlace público; si Google no lo entrega, se lo pide al buzón."""
    if LOCAL:
        import shutil
        shutil.copy(os.path.join(LOCAL, id_ + '.pdf'), destino)
        return True
    url = f'https://drive.usercontent.google.com/download?id={id_}&export=download&confirm=t'
    for k in range(3):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                if r.status_code == 200 and 'html' not in r.headers.get('content-type', ''):
                    with open(destino, 'wb') as f:
                        for trozo in r.iter_content(1 << 20):
                            f.write(trozo)
                    with open(destino, 'rb') as f:
                        if f.read(5) == b'%PDF-':
                            return True
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    j = _pedir({'accion': 'bajar', 'id': id_})
    if not j.get('datos'):
        return False
    with open(destino, 'wb') as f:
        f.write(base64.b64decode(j['datos']))
    return True


# ---------------------------------------------------------------- programa 3: escaneo mejorado (21/12/2026)
TROZO = 16 << 20                                   # el buzón entrega el original de a 16 MB


def nota(id_, detalle):
    """Anota algo en «Detalle» sin cambiar el estado del archivo (por ejemplo, por qué no se subió)."""
    try:
        _pedir({'accion': 'nota', 'id': id_, 'detalle': str(detalle)[:200]}, intentos=2)
    except Exception as e:
        print(f'  nota sin anotar: {id_} ({type(e).__name__})', flush=True)


def bajar_original(id_, rev, destino, empieza=b'%PDF-'):
    """Baja la versión escaneada guardada para siempre en el historial del archivo, de a pedazos. Con «head», la de ahora."""
    desde, total = 0, None
    with open(destino, 'wb') as f:
        while total is None or desde < total:
            j = _pedir({'accion': 'original', 'id': id_, 'rev': rev, 'desde': desde, 'largo': TROZO})
            datos = base64.b64decode(j.get('datos') or '')
            if not datos:
                break
            f.write(datos)
            desde += len(datos)
            total = int(j.get('total') or desde)
    with open(destino, 'rb') as f:
        return (empieza is None or f.read(5) == empieza) and os.path.getsize(destino) == total > 0


def _md5(ruta):
    h = hashlib.md5()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 20), b''):
            h.update(trozo)
    return h.hexdigest()


def _poner(sesion, ruta):
    """Sube el archivo entero a una sesión de subida de Drive (la abre el buzón). Devuelve el md5 que quedó."""
    tam = os.path.getsize(ruta)
    for k in range(3):
        try:
            with open(ruta, 'rb') as f:
                r = requests.put(sesion, data=f, headers={'Content-Length': str(tam)}, timeout=900)
            if r.status_code in (200, 201):
                return r.json().get('md5Checksum', '')
            print(f'  subida: HTTP {r.status_code} {r.text[:120]}', flush=True)
            if r.status_code in (400, 401, 403, 404):
                return ''
        except requests.RequestException as e:
            print(f'  subida: reintento ({type(e).__name__})', flush=True)
        time.sleep(10 * (k + 1))
    return ''


def reemplazar(id_, ruta):
    """Cambia el contenido en los dos Drives, sin tocar las anotaciones de la planilla."""
    md5 = _md5(ruta)
    j = _pedir({'accion': 'sesion', 'id': id_, 'bytes': os.path.getsize(ruta)})
    hecho_a = _poner(j['a'], ruta) == md5 if j.get('a') else False
    hecho_b = _poner(j['b'], ruta) == md5 if j.get('b') else False
    return {'ok': hecho_a or hecho_b, 'publicado': hecho_b}


def subir_escaneo(id_, ruta, **extra):
    """Reemplaza el contenido del texto en el Drive del EDI y en el Drive público (el que lee la web), con el mismo
    ID en los dos. Devuelve la respuesta del buzón (estado, mb, publicado)."""
    md5, tam = _md5(ruta), os.path.getsize(ruta)
    j = _pedir({'accion': 'sesion', 'id': id_, 'bytes': tam})
    hecho_a = _poner(j['a'], ruta) == md5 if j.get('a') else False
    hecho_b = _poner(j['b'], ruta) == md5 if j.get('b') else False
    if not hecho_a or (j.get('b') and not hecho_b):
        if tam > 24 << 20:
            return {'ok': False, 'error': 'no se pudo subir (y es muy grande para mandarlo por el buzón)'}
        with open(ruta, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        r = _pedir({'accion': 'reemplazar64', 'id': id_, 'pdf': b64, 'a': not hecho_a, 'b': bool(j.get('b')) and not hecho_b})
        hecho_a = hecho_a or r.get('a', False)
        hecho_b = hecho_b or r.get('b', False)
    if not hecho_a:
        return {'ok': False, 'error': 'no se pudo reemplazar en el Drive del EDI'}
    return _pedir(dict(extra, accion='escaneado', id=id_, md5=md5, publicado=bool(hecho_b), gemelo=j.get('gemelo', '')))


# ---------------------------------------------------------------- control de los textos publicados (21/12/2026)
def lista_control(claves, parte=0, partes=1, cuantos=120):
    """Textos visibles de esas cátedras que le tocan a esta máquina, con los datos de los dos Drives."""
    out, desde = [], 0
    while True:
        j = _pedir({'accion': 'listaControl', 'claves': list(claves), 'parte': parte, 'partes': partes,
                    'desde': desde, 'cuantos': cuantos})
        out += j.get('lista') or []
        if j.get('siguiente') is None:
            return out
        desde = j['siguiente']


def anotar_control(filas):
    """Escribe las filas en la pestaña «Control de textos» (una por texto; si ya estaba, la pisa)."""
    if filas:
        _pedir({'accion': 'anotarControl', 'filas': filas})


def subir_hoja(nombre, ruta):
    """Guarda la hoja de contacto en el Drive del EDI y devuelve su enlace ('' si no se pudo)."""
    with open(ruta, 'rb') as f:
        datos = base64.b64encode(f.read()).decode()
    try:
        return _pedir({'accion': 'subirHoja', 'nombre': nombre, 'imagen': datos}, intentos=2).get('url', '')
    except Exception:
        return ''


# ---------------------------------------------------------------- la base en .md (31/12/2026)
def lista_base():
    """Todos los textos visibles de la planilla pública (la que lee la web): [clave, sección, título, id, tipo, mb,
    nombre] y las cátedras {clave: [carrera, materia, cátedra]}."""
    j = _pedir({'accion': 'listaBase'})
    return j['textos'], j['catedras']


_freno = [0.0]                                     # hasta qué hora no pedirle más a Google por el enlace (cada proceso lleva la suya)
MB_BUZON = 25                                      # lo más grande que entrega el buzón de una vez
via = motivo = ''                                  # por dónde vino el último archivo, o por qué no vino


def _por_enlace(url, destino, tope):
    """Un intento por el enlace público: «ok», «grande» o la razón por la que no se pudo."""
    try:
        with requests.get(url, stream=True, timeout=300) as r:
            html = 'html' in r.headers.get('content-type', '')
            if r.status_code != 200 or html:
                return f'HTTP {r.status_code}' + (' con una página' if html else '')
            n = 0
            with open(destino, 'wb') as f:
                for trozo in r.iter_content(1 << 20):
                    f.write(trozo)
                    n += len(trozo)
                    if n > tope:
                        return 'grande'
            return 'ok' if n else 'vacío'
    except requests.RequestException as e:
        return type(e).__name__


def bajar_publico(id_, destino, tope=1 << 30, mb=0):
    """Baja cualquier archivo de la biblioteca pública por su enlace, como lo baja la web.

    El 31/12/2026, a la hora de empezar, Google dejó de entregarles archivos sin cuenta a las veinte máquinas y 1.200 textos
    quedaron salteados. Desde entonces, si el enlace no responde, el archivo se pide al buzón, que lo lee con la cuenta del EDI."""
    global via, motivo
    if LOCAL:
        import shutil
        shutil.copy(os.path.join(LOCAL, id_), destino)
        return True
    if id_.startswith('http'):                                   # los pocos que están en la propia web del EDI, y no en el Drive
        for k in range(3):
            motivo = _por_enlace(id_, destino, tope)
            if motivo == 'ok':
                via = 'web'
                return True
            time.sleep(random.uniform(5, 15) * (k + 1))
        return False
    url = f'https://drive.usercontent.google.com/download?id={id_}&export=download&confirm=t'
    prueba = os.environ.get('TANDA', '').startswith('prueba')        # las pruebas empiezan por el buzón: es lo que hay que probar
    entra = (mb or 0) <= MB_BUZON
    for k in range(6 if entra else 3):
        if (time.time() >= _freno[0] or not entra) and not (prueba and entra and k == 0):
            r = _por_enlace(url, destino, tope)
            if r == 'ok':
                via = 'enlace'
                return True
            motivo = r
            if r == 'grande':
                return False
            _freno[0] = time.time() + random.uniform(900, 1500)
            print(f'  Google no entrega por el enlace ({r}): {"sigo por el buzón" if entra else "espero"}', flush=True)
        if entra:
            try:
                datos = _pedir({'accion': 'bajar', 'id': id_}, intentos=3).get('datos')
                if datos:
                    with open(destino, 'wb') as f:
                        f.write(base64.b64decode(datos))
                    via = 'buzón'
                    return True
                entra, motivo = False, motivo + ' y no entra por el buzón'
            except (requests.RequestException, ValueError, RuntimeError) as e:
                motivo = f'buzón: {type(e).__name__} {str(e)[:60]}'
        else:                                                    # más de 25 MB: el buzón lo entrega de a pedazos
            try:
                if bajar_original(id_, 'head', destino, None):
                    via = 'buzón, de a pedazos'
                    return True
                motivo += ' y el buzón no lo entregó entero'
            except (requests.RequestException, ValueError, RuntimeError) as e:
                motivo = f'buzón: {type(e).__name__} {str(e)[:60]}'
        time.sleep(random.uniform(15, 30) * (k + 1))
    return False


def bajar_exportado(id_, cual, formato, destino):
    """Un documento o una planilla de Google, exportados por su enlace público."""
    url = f'https://docs.google.com/{cual}/d/{id_}/export?format={formato}'
    for k in range(3):
        try:
            r = requests.get(url, timeout=300)
            if r.status_code == 200 and r.content[:2] == b'PK':
                with open(destino, 'wb') as f:
                    f.write(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return False


def subir_base(nombre, ruta, mime):
    """Guarda un paquete en la carpeta privada de la base. El buzón abre la subida; el archivo va directo a Drive."""
    if LOCAL:
        import shutil
        shutil.copy(ruta, os.path.join(os.environ['EDI_SALIDA'], nombre))
        return True
    md5 = _md5(ruta)
    for k in range(3):
        j = _pedir({'accion': 'baseSesion', 'nombre': nombre, 'bytes': os.path.getsize(ruta), 'mime': mime})
        if _poner(j['a'], ruta) == md5:
            return True
        time.sleep(10 * (k + 1))
    raise RuntimeError('no se pudo guardar el paquete')
