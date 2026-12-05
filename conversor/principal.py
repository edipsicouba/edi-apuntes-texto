"""Tanda de conversión: toma su parte de los textos pendientes y los pasa a texto limpio.

Cada archivo:
  1. se baja,
  2. si ya es digital (Word, Docs, libro digital) se anota «Digital» y no se toca,
  3. si es escaneo se lee (OCR) y se arma de nuevo como documento: PDF y Word,
  4. si la lectura salió floja (máquina de escribir, fotocopia gastada) se anota «Difícil» y no se sube,
  5. si salió bien, el buzón reemplaza el PDF del EDI por el nuevo (mismo enlace) y guarda el Word.

Variables: PARTE / PARTES (qué porción le toca a esta máquina), MINUTOS (tiempo máximo), TRABAJOS (en paralelo).
"""
import concurrent.futures as cf
import hashlib
import os
import sys
import tempfile
import time
import traceback

from . import buzon, clasificar, texto

PARTES = int(os.environ.get('PARTES', '1'))
PARTE = int(os.environ.get('PARTE', '0'))
MINUTOS = float(os.environ.get('MINUTOS', '320'))
TRABAJOS = int(os.environ.get('TRABAJOS', str(max(1, (os.cpu_count() or 2) - 1))))
MAX_PAGINAS = int(os.environ.get('MAX_PAGINAS', '400'))
MAX_MB = float(os.environ.get('MAX_MB', '120'))
LIMITE = int(os.environ.get('LIMITE', '0') or 0)           # pruebas: como mucho esta cantidad por máquina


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
            buzon.estado(id_, 'Digital', paginas=paginas, detalle=f'{int(prop * 100)} % escaneado')
            return id_, 'Digital', time.time() - t0
        if paginas > MAX_PAGINAS:
            buzon.estado(id_, 'Grande', paginas=paginas, detalle=f'{paginas} páginas')
            return id_, 'Grande', 0
        docx = os.path.join(tmp, 'texto.docx')
        r = texto.convertir(pdf, docx, item.get('titulo') or 'Texto')
        if r['dificil']:
            buzon.estado(id_, 'Difícil', paginas=paginas, confianza=r['confianza'], detalle=f'{int(r["flojas"] * 100)} % de páginas flojas')
            return id_, 'Difícil', time.time() - t0
        texto.a_pdf(docx, tmp)
        salida = os.path.join(tmp, 'texto.pdf')
        if not os.path.exists(salida):
            buzon.estado(id_, 'Error', detalle='no se pudo armar el PDF')
            return id_, 'Error', 0
        buzon.subir(id_, salida, docx, paginas=paginas, confianza=r['confianza'], palabras=r['palabras'])
        return id_, 'Convertido', time.time() - t0


def seguro(item):
    try:
        return uno(item)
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
    lista = buzon.pendientes()
    mia = [x for x in lista if int(hashlib.md5(x['id'].encode()).hexdigest(), 16) % PARTES == PARTE]
    mia.sort(key=lambda x: x.get('mb') or 0)                  # primero los livianos: avanza más rápido
    if LIMITE:
        mia = mia[:LIMITE]
    print(f'Parte {PARTE + 1} de {PARTES}: {len(mia)} pendientes (de {len(lista)} en total), {TRABAJOS} a la vez', flush=True)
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
