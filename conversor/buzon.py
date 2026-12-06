"""Conversación con el buzón del EDI (implementación aparte del script «Apuntes digitales EDI»).

Las máquinas de GitHub no tienen cuenta de Google: bajan cada PDF por su enlace público (los textos
están compartidos con enlace) y le entregan los resultados al buzón, que los guarda en el Drive del EDI.
"""
import base64
import os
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
        time.sleep(10 * (k + 1))
    raise RuntimeError('el buzón no respondió')


def pendientes(modo='normal'):
    return _pedir({'accion': 'pendientes', 'modo': modo})['lista']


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
