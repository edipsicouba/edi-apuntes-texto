"""Los renglones leídos de cada hoja, guardados (1/1/2027): leer una hoja escaneada lleva veinte segundos; armar los párrafos, los títulos, las
listas y los cuadros con lo leído, nada. Acá queda lo que se leyó y se midió (palabras con su lugar, tamaño de la letra, grosor del trazo,
inclinación, rayas dibujadas), para poder mejorar el armado sin volver a leer. Va a la carpeta privada del Drive, con los demás paquetes."""
import gzip
import json

import numpy as np

FUERA = ('sin',)                                                 # los recortes de las palabras en duda van en su propio paquete
TUPLAS = ('b', 'id', 'celda', 'bbox')


def _llano(v):
    """Lo mismo en tipos comunes, con los números redondeados."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return int(v) if v == int(v) and abs(v) < 1e9 else round(v, 2) if abs(v) >= 1 else round(v, 4)
    if isinstance(v, dict):
        return {str(k): _llano(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_llano(x) for x in v]
    if isinstance(v, np.ndarray):
        return _llano(v.tolist())
    return v if v is None or isinstance(v, str) else str(v)


def _tupla(v):
    return tuple(_tupla(x) for x in v) if isinstance(v, list) else v


def _renglon(r):
    """Un renglón como lo usa el programa: lo que era una tupla vuelve a serlo."""
    for k in TUPLAS:
        if k in r:
            r[k] = _tupla(r[k])
    if 'l' in r:
        r['l'] = [_tupla(q) for q in r['l']]
    if 'eje' in r and isinstance(r['eje'], list):
        r['eje'] = [_tupla(q) for q in r['eje']]
    if 'it' in r:
        r['it'] = [_tupla(q) for q in r['it']]
    return r


def _parrafo(q):
    if 'it' in q:
        q['it'] = [_tupla(x) for x in q['it']]
    for k in ('pri', 'ult'):
        if isinstance(q.get(k), dict):
            _renglon(q[k])
    for r in q.get('rs') or ():
        _renglon(r)
    return q


def guardar(pags, inf, **mas):
    d = dict(v=1, inf=_llano(inf), **_llano(mas), pags=[{k: _llano(v) for k, v in q.items() if k not in FUERA} for q in pags])
    return gzip.compress(json.dumps(d, ensure_ascii=False, separators=(',', ':')).encode(), 9)


def abrir(b):
    """(páginas, datos del PDF, lo demás) de lo que guardó «guardar»."""
    d = json.loads(gzip.decompress(b))
    for q in d['pags']:
        for x in q.get('bs') or ():
            for r in x:
                _renglon(r)
        for t in q.get('tab') or ():
            for f in t.get('filas') or ():
                for c in f:
                    for x in c if isinstance(c, list) else ():
                        if isinstance(x, dict):
                            _parrafo(x)
        if q.get('form'):
            q['form'] = [_tupla(x) for x in q['form']]
    return d.pop('pags'), d.pop('inf'), d
