"""Orden de lectura de una página escaneada (corrección del 6/12/2026).

El OCR (tesseract) devuelve renglones sueltos. Antes se ordenaban todos por altura en la página, y eso
mezclaba renglón por renglón las páginas a dos columnas, y también los pedazos de un mismo renglón cuando
el OCR lo partía (pasa con los subrayados a mano). Acá:
  - fusionar(): junta los pedazos de un mismo renglón visual (misma franja de altura, uno al lado del otro).
  - dividir(): si la página tiene dos columnas de texto, la parte en regiones en orden de lectura:
    lo que ocupa todo el ancho (títulos), después la columna izquierda y después la derecha, tramo por tramo.
"""
import statistics


def lineas(pal):
    """Renglones del OCR (bloque, párrafo, línea) con su caja."""
    g = {}
    for p in pal:
        g.setdefault((p['b'], p['p'], p['l']), []).append(p)
    out = []
    for k, ws in g.items():
        ws = sorted(ws, key=lambda p: p['x'])
        out.append(dict(k=k, ws=ws, x0=min(p['x'] for p in ws), x1=max(p['x'] + p['w'] for p in ws),
                        y0=min(p['y'] for p in ws), y1=max(p['y'] + p['h'] for p in ws)))
    return out


def _solapa_v(a, b):
    s = min(a['y1'], b['y1']) - max(a['y0'], b['y0'])
    return s / max(1, min(a['y1'] - a['y0'], b['y1'] - b['y0']))


def fusionar(ls, ancho_max=None):
    """Junta los pedazos de un mismo renglón visual: se superponen en altura (más de la mitad) y no se pisan
    a lo ancho. Devuelve (renglones, cuántas fusiones hubo)."""
    ls = sorted(ls, key=lambda r: (r['y0'] + r['y1']) / 2)
    hechas = 0
    cambio = True
    while cambio:
        cambio = False
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                a, b = ls[i], ls[j]
                if b['y0'] > a['y1']:
                    break
                if _solapa_v(a, b) < .5:
                    continue
                izq, der = (a, b) if a['x0'] <= b['x0'] else (b, a)
                if der['x0'] < izq['x1'] - 2:                        # se pisan a lo ancho: no es el mismo renglón
                    continue
                alto = statistics.median([w['h'] for w in a['ws'] + b['ws']])
                if ancho_max is not None and der['x0'] - izq['x1'] > ancho_max:
                    continue
                if der['x0'] - izq['x1'] > 6 * alto:                 # muy separados: otra columna o un rótulo
                    continue
                ws = sorted(a['ws'] + b['ws'], key=lambda p: p['x'])
                ls[i] = dict(k=a['k'], ws=ws, x0=min(a['x0'], b['x0']), x1=max(a['x1'], b['x1']),
                             y0=min(a['y0'], b['y0']), y1=max(a['y1'], b['y1']))
                ls.pop(j)
                hechas += 1
                cambio = True
                break
            if cambio:
                break
    return ls, hechas


def _canal(ls, W):
    """Busca un canal vertical entre dos columnas de texto. Devuelve x o None."""
    if len(ls) < 10:
        return None
    alto = statistics.median([r['y1'] - r['y0'] for r in ls])
    mejor = None
    for x in range(int(W * .25), int(W * .75), max(1, W // 300)):
        izq = [r for r in ls if r['x1'] <= x]
        der = [r for r in ls if r['x0'] >= x]
        if len(izq) < 5 or len(der) < 5:
            continue
        # los renglones que cruzan el canal valen si están en su propio tramo (título, cuadro, figura a todo
        # el ancho); no valen si están a la misma altura que renglones de las columnas
        lados = izq + der
        cruzan = sum(1 for r in ls if r['x0'] < x - 2 and r['x1'] > x + 2 and any(_solapa_v(r, c) > .3 for c in lados))
        if cruzan > max(2, .05 * len(lados)):
            continue
        # las dos columnas tienen que estar una al lado de la otra (no una arriba de la otra)
        yi = (min(r['y0'] for r in izq), max(r['y1'] for r in izq))
        yd = (min(r['y0'] for r in der), max(r['y1'] for r in der))
        com = min(yi[1], yd[1]) - max(yi[0], yd[0])
        if com < .3 * min(yi[1] - yi[0], yd[1] - yd[0]):
            continue
        # texto corrido, no una tabla ni una lista: renglones anchos y con varias palabras de cada lado
        def corrido(rs):
            return statistics.median([r['x1'] - r['x0'] for r in rs]) > .22 * W and statistics.median([len(r['ws']) for r in rs]) >= 4
        if not (corrido(izq) and corrido(der)):
            continue
        # borde derecho de la columna izquierda, solo en el tramo en que las dos columnas están a la par
        bordes = [r['x1'] for r in izq if r['y1'] > max(yi[0], yd[0]) and r['y0'] < min(yi[1], yd[1])]
        if not bordes:
            continue
        hueco = min(r['x0'] for r in der) - max(bordes)
        if hueco < .6 * alto:
            continue
        nota = (cruzan, -min(len(izq), len(der)))
        if mejor is None or nota < mejor[0]:
            mejor = (nota, x)
    return mejor[1] if mejor else None


def dividir(pal, W, H, prof=0):
    """Parte las palabras de una página en regiones en orden de lectura.
    Devuelve [(palabras, caja, columna)]; columna = None si no hubo columnas."""
    ls = lineas(pal)          # renglones tal como los da el OCR: en dos columnas, cada uno queda en la suya
    x = _canal(ls, W) if prof < 2 else None
    if x is None:
        return [(pal, (0, 0, W, H), None)]
    ancho = sorted([r for r in ls if r['x0'] < x - 2 and r['x1'] > x + 2], key=lambda r: r['y0'])
    # tramos: entre renglones que ocupan todo el ancho
    cortes = []
    for r in ancho:
        if cortes and r['y0'] <= cortes[-1][1] + 2 * (r['y1'] - r['y0']):
            cortes[-1] = (cortes[-1][0], max(cortes[-1][1], r['y1']), cortes[-1][2] + [r])
        else:
            cortes.append((r['y0'], r['y1'], [r]))
    regiones = []
    y = 0
    def columnas(y0, y1):
        izq = [r for r in ls if r['x1'] <= x and y0 <= (r['y0'] + r['y1']) / 2 < y1]
        der = [r for r in ls if r['x0'] >= x and y0 <= (r['y0'] + r['y1']) / 2 < y1]
        for lado, rs, caja in (('izq', izq, (0, y0, x, y1)), ('der', der, (x, y0, W, y1))):
            ps = [w for r in rs for w in r['ws']]
            if ps:
                # una columna puede tener a su vez dos columnas (páginas a tres columnas)
                for sub, c, col in dividir(ps, W, H, prof + 1):
                    if col is None:
                        regiones.append((sub, caja, lado))
                    else:
                        regiones.append((sub, (max(caja[0], c[0]), caja[1], min(caja[2], c[2]), caja[3]), col))
    for y0, y1, rs in cortes:
        columnas(y, y0)
        regiones.append(([w for r in rs for w in r['ws']], (0, y0, W, y1), 'ancho'))
        y = y1
    columnas(y, H + 1)
    return regiones
