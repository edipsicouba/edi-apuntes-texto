"""Armado de nuevo, sin volver a leer (2/1/2027). Leer las 120 mil hojas escaneadas lleva un día de máquinas; armar los párrafos, los títulos,
las cursivas y los cuadros con lo ya leído, unos minutos. Este modo toma los renglones guardados de cada texto (paquetes de la carpeta privada
del Drive), pone en su lugar las hojas que se hayan leído otra vez, y arma cada .md con el programa de hoy.

armar.json.gz: {"p": [[archivo del Drive, bytes, nombre si es uno suelto], …] con los textos enteros, "s": [archivo, …] con las hojas leídas de nuevo,
"f": {id: hoja de su ficha}}."""
import base64
import collections
import concurrent.futures as cf
import gzip
import io
import json
import os
import random
import re
import time
import zipfile

from . import base_md, buzon, hojas

LET = base_md.LET


def _bajar(id_, n=0):
    import tempfile
    for k in range(6):                                       # el buzón atiende de a treinta pedidos: si está lleno, se espera
        try:
            if n < 24e6:
                d = buzon._pedir({'accion': 'bajar', 'id': id_}, intentos=3).get('datos')
                if d:
                    return base64.b64decode(d)
            with tempfile.TemporaryDirectory() as tmp:       # más de 25 MB: lo entrega de a pedazos
                f = os.path.join(tmp, 'paquete.zip')
                if buzon.bajar_original(id_, 'head', f, None):
                    with open(f, 'rb') as g:
                        return g.read()
        except (RuntimeError, ValueError, OSError):
            pass
        time.sleep(random.uniform(10, 30) * (k + 1))
    raise RuntimeError('no se pudo bajar el paquete ' + id_)


def _textos(b):
    """(id, renglones guardados, nombre del paquete) de un paquete, o de uno que junta varios."""
    with zipfile.ZipFile(io.BytesIO(b)) as f:
        for n in f.namelist():
            if n.endswith('.json.gz'):
                yield n[:-8], f.read(n), ''
            elif n.endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(f.read(n))) as g:
                    for m in g.namelist():
                        if m.endswith('.json.gz'):
                            yield m[:-8], g.read(m), n


def _cuenta(q):
    ws = [w for b in q.get('bs') or () for r in b for w in re.findall(rf'[{LET}]+', r.get('t') or '')]
    return len(ws), base_md._raras(ws)


def cambiar(pags, nuevas, todas=False):
    """Pone las hojas leídas de nuevo donde quedaron igual o mejor que antes. Devuelve cuántas cambió."""
    n = 0
    for p, q in nuevas.items():
        if not 0 <= p < len(pags):
            continue
        (a, ra), (b, rb) = _cuenta(pags[p]), _cuenta(q)
        if todas or pags[p]['k'] not in 'cso' or (b >= .9 * a - 3 and rb / max(20, b) <= ra / max(20, a) + .01):
            pags[p] = q
            n += 1
    return n


def uno(args):
    item, b, sueltas, ficha, paquete = args
    item = dict(item, usos=item.get('usos') or [{}])             # un texto que ya no está en la lista: se arma igual
    t = time.time()
    fila = dict(id=item['id'], titulo=item.get('titulo', ''), tipo=item.get('tipo', 'PDF'), mb=item.get('mb'), claves=[u.get('clave', '') for u in item.get('usos') or ()])
    try:
        pags, inf, mas = hojas.abrir(b)
        nuevas = {}
        for s in sueltas:
            ps, _, m = hojas.abrir(s)
            for p, q in zip(m.get('de') or (), ps):
                nuevas[int(p) - 1] = q                     # «de» cuenta las hojas desde uno
        cambiadas = cambiar(pags, nuevas)
        md, datos = base_md.redactar(item, pags, inf, mas.get('idioma', 'spa'), mas.get('clase', 'pdf'))
        datos['raras'] = {p + 1: sorted(q['raras']) for p, q in enumerate(pags) if q.get('raras')}
        if ficha is not None and 0 <= ficha < len(pags):
            q = pags[ficha]
            datos['ren'] = [ficha, [[round(1e4 * r[0] / q['ancho']), round(1e4 * r[1] / q['alto']), round(1e4 * r[2] / q['ancho']),
                                     round(1e4 * r[3] / q['alto']), r[4]] for r in base_md.renglones_de(q)]]
        return item['id'], md, dict(fila, estado='ok', seg=round(time.time() - t, 1), paquete=paquete, nuevas=cambiadas, **datos)
    except Exception as e:
        return item['id'], None, dict(fila, estado=f'falla: {type(e).__name__}: {str(e)[:120]}', paquete=paquete)


def tanda(por_id, parte, partes, trabajos):
    with gzip.open(os.path.join(os.path.dirname(__file__), 'armar.json.gz'), 'rt', encoding='utf-8') as f:
        L = json.load(f)
    carga, mios = [0] * partes, []
    for a, n, *nombre in sorted(L['p'], key=lambda x: (-x[1], x[0])):
        k = min(range(partes), key=lambda i: (carga[i], i))
        carga[k] += n
        if k == parte:
            mios.append((a, n, *nombre))
    print(f'Armado: parte {parte + 1} de {partes}, {len(mios)} paquetes', flush=True)
    time.sleep(random.uniform(0, 20))
    sueltas = collections.defaultdict(list)
    for a in L.get('s') or ():
        for i, b, _ in _textos(_bajar(a)):
            sueltas[i].append(b)
    paq, cuenta = base_md.Paquete(parte), collections.Counter()
    base_md.lexico()                                         # se cargan una vez y las comparten todos los procesos
    base_md.sentido.pares()
    base_md.sentido.fluidez('de la')
    with cf.ProcessPoolExecutor(max_workers=trabajos) as ex:
        for a, peso, *nombre in mios:
            try:
                hay = list(_textos(_bajar(a, peso)))
            except Exception as e:                               # un paquete que no baja no frena a los demás
                print('no se pudo bajar', a, type(e).__name__, flush=True)
                cuenta['paquetes sin bajar'] += 1
                continue
            en = [ex.submit(uno, (por_id.get(i) or dict(id=i, titulo='', tipo='PDF', mb=None, usos=[]), b, sueltas.get(i, ()), (L.get('f') or {}).get(i), n or ''.join(nombre)))
                  for i, b, n in hay]
            for f in cf.as_completed(en):
                try:
                    i, md, fila = f.result()
                except Exception as e:
                    print('se cayó un proceso:', type(e).__name__, flush=True)
                    cuenta['se cayó'] += 1
                    continue
                paq.sumar(i, md, fila)
                cuenta[fila['estado'].split(':')[0]] += 1
                if fila['estado'] != 'ok':
                    print(fila['estado'], i, flush=True)
    paq.cerrar()
    print('Resumen:', dict(cuenta), flush=True)
