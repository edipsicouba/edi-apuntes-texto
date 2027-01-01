"""Modo «md» (31/12/2026): la base de textos en .md y los datos para saber cuáles se leen perfecto.

Por cada archivo distinto de la biblioteca pública (un texto que usan cinco cátedras se hace una sola vez):
  1. se baja del Drive público, como lo baja la web;
  2. se saca el texto página por página: el del archivo si es digital, la capa de texto si es un escaneo y, si una
     página tiene letras y nadie la leyó, se lee acá (OCR);
  3. se arma el .md: título, datos de la cátedra, un párrafo por renglón, las palabras cortadas por el guion unidas,
     sin encabezados repetidos ni números de página sueltos, y una marca por página para poder citar;
  4. se anota, página por página, de dónde salió el texto y qué palabras no existen (con eso se decide después,
     afuera, si el texto está perfecto o no).

No cambia ningún archivo de la biblioteca. Los .md y los datos van en paquetes .zip a una carpeta PRIVADA del Drive
del EDI (la sesión de subida la abre el buzón). El repositorio y sus registros son públicos: acá nunca se escribe
texto de los apuntes, solo ID y números.
"""
import collections
import difflib
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import zipfile

import numpy as np
import pymupdf

from . import buzon, clasificar, consenso, cursiva, notas, red, sentido, simbolos

pymupdf.TOOLS.mupdf_display_errors(False)

VERSION = 5                                             # 5: símbolos y viñetas con su signo, cursivas entre *asteriscos*
MARCA = 'Apuntes digitales | EDI Psicología UBA'
CABECERAS_NUESTRAS = ('Apuntes digitales | EDI Psicología UBA', 'Apuntes digitales · EDI Psicología UBA',
                      'Versión en texto hecha a partir del escaneo')
MINIMO = 15                                             # menos palabras que estas: se mira si la página tiene letras sin leer
OCR_MAX_SEG = float(os.environ.get('OCR_MAX_SEG', '5400'))   # tope de OCR por archivo
CONS_MAX_SEG = float(os.environ.get('CONS_MAX_SEG', '14000'))
PESO_RED = float(os.environ.get('PESO_RED', '1.6'))      # cuánto vale el voto de la red neuronal al lado del de Tesseract
PAQUETE_MB = float(os.environ.get('PAQUETE_MB', '22'))    # texto sin comprimir por paquete
FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP

LET = "A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÂÃÇÈÊËÌÎÏÒÔÕÖÙÛŸŒÆÄàâãçèêëìîïòôõöùûÿœæäßåøºª"
PALABRA = re.compile(rf"[{LET}]+(?:[’'\-][{LET}]+)*")
MEZCLA = re.compile(rf"(?=\S*[{LET}])(?=\S*\d)\S+")
SIGNO = re.compile(r"[^\w\s.,;:¿?¡!()«»\"'“”‘’\-–—/%°\[\]·…*+=<>&@#$€{}|•▪■●○►✓→←↑↓≤≥±×÷≠≈∑√∞αβγδεθλμπρσφχψωΔΣΩ′″^_~`\\§©®™ªº½¼¾⁰¹²³⁴-⁹\ue000-\ue00a]")
RAROS = re.compile(r"[|~\\^{}_`©®¢£¥¬¦§]")


# ---------------------------------------------------------------- las palabras que existen
class Palabras:
    """Listas de frecuencia (wordfreq) y diccionarios de hunspell. «Conocida» es una regla amplia: lo que no pasa se
    anota y se decide después, con el vocabulario de los textos digitales."""
    CORTAS = set('''a e o u y de el la lo le me te se si no ya mi tu su en es un al ni ha he va da di ve vi ir yo os ti
      fe ah oh eh ex del los las les nos con por sin una uno qué que más mas muy tan son fue ver dar han hay ser era fui
      vez dos tal sea sus mis tus ese esa eso así aún ahí acá allá mí tú él sí té dé sé ella of to in on at is it as an
      or by be we he my us do go if up the and for not are was but his her him she you all can one our out who has had
      its two may any own see new how men did way use now per et des les est dans une qui que sur pas par son ses aux
      ou où ce ne je il on se sa ma ta du au un mes tes ces nous mal luz fin par sol mar ley voz pie paz red rol ojo
      oír van dan ven doy soy voy hoy ayer san tres seis diez cien mil año día río tía tío vía oro uso eje arte uba
      cap pág art vol núm fig ref ed ej cf pp vs etc dr dra lic sr sra ud uds op cit ib íd'''.split())
    SOSPECHOSAS = set('''ja corno tos tas cle dcl clc cl dc cn quc sc cs fa io ei dei ai ia ias ios eon ele dcs qne lcs clel
      aí ele ei dcl dol cou con- ele éf esla eslo eslos eslas eslá cosa- tina tino pata pero- cada- lns ln lu lodo loda lodos
      lodas hace- sino- mis- scr sér ser- cstá csta cste csto eslán bien- cl- ol ole ele- olro olra olros olras enlre
      enlonces lanlo cuanlo mienlras deslino eualquier euando eomo eon eada easo'''.split()) - {'pero-'}

    def __init__(self):
        import wordfreq
        self.z = {}
        for l, minimo in (('es', 2.0), ('en', 3.0), ('fr', 3.0), ('pt', 3.2), ('it', 3.2), ('de', 3.2), ('ca', 3.5)):
            try:
                for w, f in wordfreq.get_frequency_dict(l, wordlist='best').items():
                    if len(w) > 3 and f >= 10 ** (minimo - 9):
                        self.z.setdefault(w, l)
            except Exception as e:
                print(f'  sin la lista de {l}: {type(e).__name__}', flush=True)
        # palabras de hasta tres letras: las de siempre y las que se usan mucho en castellano, menos las sospechosas
        self.cortas = set(self.CORTAS)
        try:
            self.cortas |= {w for w, f in wordfreq.get_frequency_dict('es', wordlist='best').items() if len(w) <= 3 and f >= 10 ** -4.9}
        except Exception:
            pass
        from . import semaforo
        self.dic = semaforo.diccionario()
        self.cache = {}

    def conocida(self, w):
        x = w.lower().replace('’', "'")
        r = self.cache.get(w)
        if r is None:
            r = self.cache[w] = self._conocida(w, x)
        return r

    def _conocida(self, w, x):
        if x in self.SOSPECHOSAS:
            return False
        if len(x) <= 3:
            return x in self.cortas or bool(re.fullmatch(r'[ivxlcdm]+', x) and w.isupper())
        if x in self.z:
            return True
        if "'" in x or '-' in x:
            return all(self.conocida(p) for p in re.split(r"[’'\-]+", w) if p and p != w)
        if len(x) > 32:
            return False
        try:
            if self.dic.existe(w) or self.dic.existe(x):
                return True
        except Exception:
            pass
        # verbo con pronombre pegado («encontrarlas») y adverbios en -mente que las listas no traen
        for s in ('selos', 'selas', 'selo', 'sela', 'nos', 'los', 'las', 'les', 'me', 'te', 'se', 'lo', 'la', 'le'):
            if x.endswith(s) and len(x) > len(s) + 3:
                r = _sin_tilde(x[:-len(s)])
                if r in self.z or self.dic.existe(r):
                    return True
        if x.endswith('mente') and len(x) > 9:
            r = x[:-5]
            return r in self.z or self.dic.existe(r) or self.dic.existe(r[:-1] + 'o')
        return False


def _sin_tilde(x):
    x = ''.join(c for c in unicodedata.normalize('NFD', x) if unicodedata.category(c) != 'Mn' or c == '\u0303')
    return unicodedata.normalize('NFC', x)


_PAL = None


def palabras():
    global _PAL
    if _PAL is None:
        _PAL = Palabras()
    return _PAL


FUNCION = {
    'es': set('el los las una con por para como pero más del que se su sus este esta entre también sin sobre cuando muy ya'.split()),
    'en': set('the and of to in is that for with as are was this which from be not have has their they but his were'.split()),
    'fr': set('le les des et est dans une qui pour pas sur au plus par ce avec sont cette mais ses aux nous leur être'.split()),
    'pt': set('o os uma em não com para dos das ao são mais como seu sua pelo pela também já foi ser quando muito'.split()),
    'it': set('il gli di che non per una con del della sono come più nel alla anche dei questo delle si ha'.split()),
}


def idioma_de(texto):
    c = collections.Counter(re.findall(rf'[{LET}]+', texto.lower()))
    p = {l: sum(c[w] for w in s) for l, s in FUNCION.items()}
    l = max(p, key=p.get)
    return l if p[l] >= 8 else ''


# ---------------------------------------------------------------- de la página a renglones
def _limpio(t):
    t = unicodedata.normalize('NFC', simbolos.llanas(t.replace('\u00ad', '-')).replace('\ufb01', 'fi').replace('\ufb02', 'fl')
                              .replace('\ufb00', 'ff').replace('\ufb03', 'ffi').replace('\ufb04', 'ffl')
                              .replace('\u200b', '').replace('\ufeff', ''))
    return re.sub(r'[ \t\u00a0\u2002-\u200a\u202f\u205f\u3000]+', ' ', t).strip()


def _dict(p):
    return [b for b in p.get_text('dict', flags=FLAGS)['blocks'] if b['type'] == 0]


def _spans(sp):
    """Texto de un renglón digital. Las cifras voladas (llamadas de nota, potencias) quedan marcadas para no confundirse con
    la palabra a la que van pegadas. Las letras de símbolos (viñetas, griegas) salen con su signo."""
    for s in sp:
        if 'crudo' not in s:
            s['crudo'] = s['text']
            s['text'] = simbolos.traducir(s['text'], s['font'], not any(x['text'].strip() for x in sp[:sp.index(s)]))
    if not any(s['flags'] & 1 for s in sp):
        return ''.join(s['text'] for s in sp)
    c = collections.Counter()
    for s in sp:
        if not s['flags'] & 1:
            c[round(s['size'], 1)] += len(s['text'].strip())
    cuerpo = c.most_common(1)[0][0] if c else 0
    out = []
    for i, s in enumerate(sp):
        t = s['text']
        sigue = next((x['text'] for x in sp[i + 1:] if x['text']), ' ')[:1]   # «Introducci4n»: una letra mal guardada, no una nota
        if s['flags'] & 1 and s['size'] < .93 * cuerpo and not (sigue.isalpha() and not t.endswith(' ')) and re.fullmatch(r'\s*(?:\d{1,3}|\*{1,3})(?:\s?[,;–-]\s?\d{1,3})*\s*', t):
            t = re.sub(r'[\d*]', lambda m: notas.propio(m.group()), t)
        out.append(t)
    return ''.join(out)


VINETA_MALA = re.compile(r'^(?:\ufffd{1,2}(?:\s+(?=\S)|(?=[A-ZÁÉÍÓÚÑ¿¡«"“(]))|[λνυϖ]\s*(?=[A-ZÁÉÍÓÚÑ¿¡«"“(][a-záéíóúñA-ZÁÉÍÓÚÑ])|[§Øüø]\s+(?=[^\W\d]{2}))')   # un dibujo sin nombre al empezar el renglón: una viñeta


def bloques(p, nuestra, unir=True):
    """Bloques de la página, cada uno con sus renglones: [{'t', 'x0', 'y0', 'x1', 'y1', 'c' (cuerpo), 'n' (negrita)}].
    En nuestros escaneos mejorados se usa solo la capa que pusimos (la última): el original puede traer otra vieja."""
    out = []
    bs = _dict(p)
    if nuestra and any(s['font'].endswith('GlyphLessFont') for b in bs for l in b['lines'] for s in l['spans']):
        solo = lambda s: s['font'].endswith('GlyphLessFont')
    else:
        solo = lambda s: True
    # el sentido en que está escrita casi toda la página (hay hojas guardadas giradas)
    sentidos = collections.Counter()
    for b in bs:
        for l in b['lines']:
            sentidos[(round(l['dir'][0]), round(l['dir'][1]))] += sum(len(s['text']) for s in l['spans'] if solo(s))
    if not sentidos:
        return out
    sentido = sentidos.most_common(1)[0][0]
    vistos = set()
    for b in bs:
        ren = []
        for l in b['lines']:
            if (round(l['dir'][0]), round(l['dir'][1])) != sentido:
                continue
            sp = [s for s in l['spans'] if solo(s) and s['text']]
            t = _limpio(_spans(sp) if not nuestra else ''.join(s['text'] for s in sp))
            if not t or t.startswith(CABECERAS_NUESTRAS):
                continue
            n = sum(len(s['text']) for s in sp) or 1
            x0, y0, x1, y1 = l['bbox']
            if sentido == (0, -1):                       # escrita de abajo hacia arriba
                x0, y0, x1, y1 = p.rect.height - y1, x0, p.rect.height - y0, x1
            elif sentido == (0, 1):
                x0, y0, x1, y1 = y0, p.rect.width - x1, y1, p.rect.width - x0
            t = VINETA_MALA.sub('• ', t)
            r = dict(t=t, x0=x0, y0=y0, x1=x1, y1=y1, c=sum(s['size'] * len(s['text']) for s in sp) / n,
                     it=cursiva.de_tramos(sp) if not nuestra else [], mat=0 if nuestra else simbolos.formulas(sp),
                     n=sum(len(s['text']) for s in sp if s['flags'] & 16 or 'bold' in s['font'].lower()) > .8 * n)
            if len(t) > 3:                                # el mismo renglón impreso dos veces (sombras y negritas simuladas)
                q = (t, round(x0 / 3), round(y0 / 3))
                if any((t, q[1] + i, q[2] + j) in vistos for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    continue
                vistos.add(q)
            if ren and unir:                              # el mismo renglón partido por un espacio grande
                a = ren[-1]
                sol = min(a['y1'], r['y1']) - max(a['y0'], r['y0'])
                if sol > .6 * min(a['y1'] - a['y0'], r['y1'] - r['y0']) and r['x0'] >= a['x1'] - 2:
                    if re.fullmatch(r'\d{1,3}', t) and r['c'] < .8 * a['c'] and r['y1'] < a['y1'] - .12 * (a['y1'] - a['y0']) and r['x0'] < a['x1'] + .25 * a['c'] and re.search(r'[^\W\d]\W*$', a['t']):
                        a['t'] += notas.propio(t)            # la llamada de nota quedó como un renglón aparte
                        a['x1'] = r['x1']
                        continue
                    a['t'] += ('' if notas.VOLADA.match(t) else ' ') + t
                    a['it'], a['mat'] = a['it'] + r['it'], a['mat'] + r['mat']
                    a['x1'], a['y0'], a['y1'] = r['x1'], min(a['y0'], r['y0']), max(a['y1'], r['y1'])
                    continue
            ren.append(r)
        if ren:
            out.append(ren)
    return out


def _doble(bs):
    """Si la página trae el texto dos veces (dos capas), se queda con la segunda."""
    pal = [w for b in bs for r in b for w in r['t'].split()]
    if len(pal) < 60 or len(bs) < 2:
        return bs
    a, n = 0, len(pal)
    for i, b in enumerate(bs[:-1]):
        a += sum(len(r['t'].split()) for r in b)
        if .4 <= a / n <= .6:
            u, v = set(x.lower() for x in pal[:a]), set(x.lower() for x in pal[a:])
            if len(u & v) > .75 * min(len(u), len(v)):
                return bs[i + 1:]
    return bs


def _texto(bs, cuerpo=None):
    ps, _ = parrafos([[dict(r) for r in b] for b in bs], cuerpo)
    return ' ¶ '.join(q['t'] for q in ps)


def desorden(bs, cuerpo=None):
    """Cuánto de la página no tiene sentido: pares imposibles y mayúsculas en mitad de la oración."""
    return sentido.desorden(_texto(bs, cuerpo))


def orden_puntos(bs):
    """Qué tan bien se siguen los renglones en este orden (más es mejor)."""
    t = ' '.join(r['t'] for b in bs for r in b)
    return .8 * sentido.fluidez(t)[1] - 2 * sentido.mayusculas(t)


def en_orden(p, nuestra, bs):
    """La página leída por columnas, si así los renglones se siguen mejor que en el orden en que la guarda el PDF."""
    if sum(len(b) for b in bs) < 6:
        return bs, False
    sueltos = [r for b in bloques(p, nuestra, unir=False) for r in b]
    nb = [b for g in sentido.ordenar(sueltos) for b in sentido.en_bloques(g)]
    if nb and orden_puntos(nb) > orden_puntos(bs) + 4:
        return nb, True
    return bs, False


NUESTRO = re.compile(r'apuntes digitales.{0,6}EDI|apuntes digitales.{0,9}psicolog[ií]a uba|versión en texto hecha a partir|(?:scanned|escaneado|digitalizado) (?:by|with|con) cam ?scanner', re.I)
_LEX = None


def lexico():
    global _LEX
    if _LEX is None:
        _LEX = consenso.Lexico(palabras())
    return _LEX


def sentido_de(p):
    """Hacia dónde está escrita la página según su capa de texto: (1, 0) derecha, (0, -1) de abajo hacia arriba…"""
    c = collections.Counter()
    for b in _dict(p):
        for l in b['lines']:
            c[(round(l['dir'][0]), round(l['dir'][1]))] += sum(len(s['text']) for s in l['spans'])
    return c.most_common(1)[0][0] if c and c.most_common(1)[0][1] > 20 else None


CANDADO = threading.RLock()                             # MuPDF no admite dos hilos a la vez


def por_consenso(p, tmp, idioma='spa', capa=True):
    """Lee la página de nuevo y se queda con lo que coincide con la capa que ya traía. Si algo no cierra, la lee otra vez con
    otro modelo o a otro tamaño (hasta tres). Devuelve dict(bs, dud, arr, buenas, lecturas, orde) o None."""
    import cv2
    P, X = palabras(), (lexico() if idioma == 'spa' else None)
    V = consenso.Voto(P, X)
    buenas = lambda ws: sum(1 for w in ws if len(w[4]) > 2 and V.existe(consenso.nucleo(w[4])) == 1)
    with CANDADO:
        num, ancho, alto = p.number, p.rect.width, p.rect.height
        dx, dy = sentido_de(p) or (1, 0)
        for _ in range(p.rotation // 90 if sentido_de(p) else 0):  # la capa habla de la hoja sin girar; la imagen ya sale girada
            dx, dy = -dy, dx
        vieja = []
        if capa:
            for w in p.get_text('words'):
                q = pymupdf.Rect(w[:4]) * p.rotation_matrix
                vieja.append([q.x0, q.y0, q.x1, q.y1, w[4], 85.0, (w[5], 0, w[6])])
    giro = {(1, 0): 0, (0, -1): -1, (0, 1): 1, (-1, 0): 2}.get((dx, dy), 0)
    if giro:
        vieja = []
    ruta = os.path.join(tmp, f'c{num}.pgm')
    marcas, tam, hoja = [], {}, []

    def imagen(dpi):
        lado = ancho * alto * (dpi / 72) ** 2
        if lado > 45e6:
            dpi = int(dpi * (45e6 / lado) ** .5)
        with CANDADO:
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
        g = np.rot90(g, giro).copy() if giro else g
        for m in marcas:                                         # las llamadas de nota, tapadas: ya están leídas
            x0, y0, x1, y1 = (v * dpi / 72 for v in m['caja'])
            notas.borrar(g, (x0, x1, y0, y1), max(1, dpi // 150))
        cv2.imwrite(ruta, g)
        return dpi

    def lectura(n):
        m, dpi, ex = consenso.LECTURAS[n]
        return consenso.leer(ruta, m, imagen(dpi), ex, idioma)

    def lectura_red():
        dpi, ms = imagen(300), []
        g = cv2.imread(ruta, 0)
        hoja[:] = [g, dpi / 72]
        ws = red.leer(g, dpi / 72, ms, tam)
        marcas.extend(ms)
        return ws
    try:
        a = lectura(0)
        if buenas(a) < 12:                                       # ¿estará de costado o al revés?
            with CANDADO:
                letras = tinta(p)[1]
            if letras >= 150:
                from . import escaneo
                imagen(200)
                rot = escaneo.orientacion(cv2.imread(ruta, 0), tmp)
                if rot:
                    antes, giro = giro, (giro + escaneo.CUARTOS[rot]) % 4
                    b = lectura(0)
                    if buenas(b) > buenas(a):
                        a, vieja = b, []
                    else:
                        giro = antes
        ls, pesos, con_red, con_vieja = [a], [1.0], False, False
        if red.hay():                                            # la red neuronal: se equivoca en otras cosas que Tesseract
            r = lectura_red()
            if r:
                if marcas:                                       # Tesseract lee de nuevo, con las llamadas tapadas
                    ls = [lectura(0)]
                    a = ls[0]
                    vieja = notas.limpiar(vieja, marcas)
                ls.append(r)
                pesos.append(PESO_RED)
                con_red = True
        if a and len(vieja) > .6 * len(a) and buenas(vieja) > .55 * buenas(a):   # la capa vieja también vota, si está en su lugar
            vieja, desvio = consenso.registrar(vieja, a)
            if desvio is not None and desvio < 3.5:
                for w in vieja:
                    w[5] = 85.0 if V.existe(consenso.nucleo(w[4])) == 1 else 55.0
                ls.append(vieja)
                pesos.append(.9 if con_red else 1.0)
                con_vieja = True
        falta = [1, 2]
        if len(ls) < 2:
            ls.append(lectura(falta.pop(0)))
            pesos.append(1.0)
        while True:
            rs, dud, n, arr, pide, dist = consenso.votar(ls, P, pesos, X, 1 if con_red else None, 3 if con_vieja else 2)
            if not falta:
                break
            raras = sum(1 for r in rs for w in PALABRA.findall(r['t']) if len(w) > 3 and w.islower() and not (X.existe(w) if X else P.conocida(w)))
            if not dud and (con_red and pide < 2 or not pide and raras <= max(1, .012 * n)):
                break
            ls.append(lectura(falta.pop(0)))
            pesos.append(.8 if con_red else 1.0)
    finally:
        if os.path.exists(ruta):
            os.remove(ruta)
    rs = [r for r in rs if not NUESTRO.search(r['t'])]
    if not rs:
        return None
    for r in rs:
        if r['id'] in tam:                                       # el tamaño de la letra, medido por la red
            r['tam'] = r['c'] = tam[r['id']]
    n_notas = notas.poner(rs, marcas, lambda r, x: consenso._altura(r['eje'], x)) if marcas else 0
    try:
        cursiva.en_hoja(rs, a, hoja, consenso._altura)
    except Exception:                                            # las cursivas son un agregado: si fallan, el texto queda igual
        pass
    bs = consenso.en_bloques(rs)
    orde = False
    nb = [b for g in sentido.ordenar(consenso.tramos(rs)) for b in sentido.en_bloques(g)]
    if nb and orden_puntos(nb) > orden_puntos(bs) + 4:
        bs, orde = nb, True
    tx = ' '.join(r['t'] for r in rs)
    ok = sum(1 for w in PALABRA.findall(tx) if len(w) > 2 and (X.existe(w) if X else P.conocida(w)))
    return dict(bs=bs, dud=dud, arr=arr, buenas=ok, lecturas=len(ls), orde=orde, red=con_red, dist=dist, notas=n_notas, giro=giro)


def ocr(im_png, tmp, idioma='spa', psm='3'):
    """Lee una imagen y devuelve bloques con la misma forma que «bloques»."""
    r = subprocess.run(['tesseract', im_png, '-', '-l', idioma, '--psm', psm, '--dpi', '300', 'tsv'],
                       capture_output=True, text=True, timeout=300)
    ren, orden = {}, []
    for l in r.stdout.splitlines()[1:]:
        f = l.split('\t')
        if len(f) < 12 or f[0] != '5' or not f[11].strip():
            continue
        k = (int(f[2]), int(f[3]), int(f[4]))
        x, y, w, h = (int(v) * .24 for v in f[6:10])
        if k not in ren:
            ren[k] = dict(t='', x0=x, y0=y, x1=x + w, y1=y + h, c=h, n=False)
            orden.append(k)
        a = ren[k]
        a['t'] = (a['t'] + ' ' + f[11]).strip()
        a['x1'], a['y0'], a['y1'] = max(a['x1'], x + w), min(a['y0'], y), max(a['y1'], y + h)
    out, ult = [], None
    for k in orden:
        if k[:2] != ult:
            out.append([])
            ult = k[:2]
        out[-1].append(ren[k])
    return [b for b in out if b]


def tinta(p):
    """(proporción de tinta, cantidad de manchas del tamaño de una letra) de una página, para saber si tiene texto."""
    import cv2
    pix = p.get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    m = min(g.shape) // 40
    g = g[m:g.shape[0] - m, m:g.shape[1] - m]
    if g.size == 0:
        return 0.0, 0
    fondo = np.median(g)
    if fondo < 100:
        g, fondo = 255 - g, 255 - fondo
    b = (g < min(fondo - 45, 170)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    a, h, w = st[1:, 4], st[1:, 3], st[1:, 2]
    letras = int(((h >= 6) & (h <= 34) & (w >= 2) & (w <= 40) & (a >= 8)).sum())
    return float(b.mean()), letras


# ---------------------------------------------------------------- de renglones a párrafos
FIN = re.compile(rf'[.:;?!…»”"\')\]]\s*(?:\d{{1,3}}|[{notas.CIFRA}]{{1,3}})?[.,;]?$')
NUM = re.compile(r'^[\s\-–—•·.|]*(\d{1,4})[\s\-–—•·.|]*$')


def _norma(t):
    return re.sub(r'[^a-zñ]', '', _sin_tilde(t.lower()))


def encabezados(paginas):
    """Renglones que se repiten arriba o abajo de muchas páginas (título del libro, autor, capítulo)."""
    c = collections.Counter()
    for bs, alto in paginas:
        vistos = set()
        for r in _bordes(bs, alto):
            k = _norma(r['t'])
            if 4 <= len(k) <= 90:
                vistos.add(k)
        c.update(vistos)
    n = sum(1 for bs, _ in paginas if bs)
    piso = max(3, .06 * n)
    return [k for k, v in c.items() if v >= piso]


def _bordes(bs, alto):
    rs = [r for b in bs for r in b]
    if len(rs) < 4:
        return []
    arriba = sorted(rs, key=lambda r: r['y0'])[:2]
    abajo = sorted(rs, key=lambda r: -r['y1'])[:2]
    return [r for r in arriba if r['y1'] < .16 * alto] + [r for r in abajo if r['y0'] > .86 * alto]


def sacar_bordes(bs, alto, repetidos):
    """Saca de la página los encabezados repetidos y el número de página. Devuelve (bloques, número impreso o None)."""
    fuera, numero = set(), None
    for r in _bordes(bs, alto):
        m = NUM.match(r['t'])
        if m:
            fuera.add(id(r))
            numero = int(m.group(1))
            continue
        k = _norma(r['t'])
        if 4 <= len(k) <= 110 and any(k == q or (abs(len(k) - len(q)) <= 6 and
                                                difflib.SequenceMatcher(None, k, q).ratio() >= .84) for q in repetidos):
            fuera.add(id(r))
            m = re.match(r'^\W*(\d{1,4})\s', r['t']) or re.search(r'\s(\d{1,4})\W*$', r['t'])
            if m and numero is None:
                numero = int(m.group(1))
    if not fuera:
        return bs, None
    out = [[r for r in b if id(r) not in fuera] for b in bs]
    return [b for b in out if b], numero


def parrafos(bs, cuerpo=None):
    """Junta los renglones en párrafos: [{'t', 'tit'}]. Une las palabras cortadas por el guion."""
    out = []
    cortes = [0, 0]
    for b in bs:
        izq = sorted(r['x0'] for r in b)[len(b) // 4]
        der = max(r['x1'] for r in b)
        ancho = max(1, der - izq)
        act = None
        for i, r in enumerate(b):
            nuevo = act is None or bool(notas.ABRE.match(r['t']) or notas.ABRE_MIN.match(r['t']) and FIN.search(b[i - 1]['t']))   # cada nota al pie, en su párrafo
            if act is not None and not nuevo:
                a = b[i - 1]
                alto = max(1, a['y1'] - a['y0'])
                corto = a['x1'] < der - .18 * ancho                      # el renglón de antes no llega al margen
                sangria = r['x0'] > izq + .9 * alto and r['x0'] < izq + .35 * ancho and a['x0'] <= izq + .9 * alto
                if FIN.search(a['t']) and (corto or sangria):
                    nuevo = True
                elif abs(r['c'] - a['c']) > .22 * max(r['c'], a['c']) and cuerpo:
                    nuevo = True
                elif r.get('tam') and act['ren'] >= 2 and act['chico'] is not None and FIN.search(a['t']) and all(x['c'] < .86 * act['c'] / act['l'] for x in b[i:i + 2]):
                    nuevo = True                                         # la letra se achica: empiezan las notas
                elif re.match(rf'^(?:[{simbolos.VINETA}\-–—]\s|\d{{1,2}}[.)]\s|[a-z][.)]\s)', r['t']) and (corto or FIN.search(a['t'])):
                    nuevo = True
            if nuevo:
                act = dict(t=r['t'], c=r['c'] * len(r['t']), l=len(r['t']), n=r['n'], ren=1, y0=r['y0'], y1=r['y1'], chico=r.get('tam'), it=cursiva.de_renglon(r),
                           mar=isinstance(r.get('b'), tuple) and r['b'][1:2] == (red.MARGEN,))
                out.append(act)
            else:
                act['t'] = _unir(act['t'], r['t'], cortes)
                act['c'] += r['c'] * len(r['t'])
                act['l'] += len(r['t'])
                act['n'] = act['n'] and r['n']
                act['ren'] += 1
                act['y1'] = r['y1']
                act['it'] = act['it'] + cursiva.de_renglon(r)
    # un bloque que sigue la oración del anterior
    fin = []
    for q in out:
        q['c'] /= max(1, q['l'])
        if fin:
            a = fin[-1]
            sigue = re.match(rf'^[{notas.CIFRA}]{{0,3}}\s*[a-záéíóúüñ(,;]', q['t']) and not FIN.search(a['t'])
            guion = re.search(rf'[{LET}]-$', a['t']) and re.match(r'^[a-záéíóúüñ]', q['t'])
            tope = .25 if a['chico'] is None or q['chico'] is None else .12 if min(a['ren'], q['ren']) > 1 else .17
            if (sigue or guion) and a['mar'] == q['mar'] and a['ren'] >= 1 and abs(a['c'] - q['c']) < tope * max(a['c'], q['c']):
                a['t'] = _unir(a['t'], q['t'], cortes)
                a['ren'] += q['ren']
                a['it'] = a['it'] + q['it']
                a['n'] = a['n'] and q['n']
                continue
        fin.append(q)
    for q in fin:
        q['tit'] = 0
        if cuerpo and len(q['t']) <= 180 and q['ren'] <= 4 and re.search(rf'[{LET}]{{3}}', q['t']):
            if q['c'] >= 1.45 * cuerpo:
                q['tit'] = 2
            elif q['c'] >= 1.17 * cuerpo:
                q['tit'] = 3
            elif q['n'] and q['ren'] <= 2 and not q['t'].rstrip().endswith((',', ';')):
                q['tit'] = 4
    return fin, cortes


SUFIJOS = set('ción ciones sión siones dad dades miento mientos mente nes res les dos das do da ble bles rio ria rios rias tivo tiva tivos tivas'.split())


def _unir(a, b, cortes):
    if notas.VOLADA.match(b):                                # la llamada que quedó al principio del renglón de abajo
        return a + b
    m = re.search(rf'([{LET}]+)-$', a)
    n = re.match(rf"^[.,·'’‘`´:;_~-]([a-záéíóúüñ]+)", b)
    if m and n and palabras().conocida(m.group(1) + n.group(1)):   # una manchita antes de la otra mitad de la palabra
        b = b[1:]
    m = re.search(rf'([{LET}]+)-$', a)
    n = re.match(rf'^([{LET}]+)', b)
    if m and n and n.group(1)[:1].islower():
        x, y = m.group(1), n.group(1)
        P = palabras()
        if P.conocida(x + y) or (x + y).lower() in lexico().v or y in SUFIJOS:
            cortes[0] += 1
            return a[:-1] + b
        if P.conocida(x) and P.conocida(y) and len(x) > 2 and len(y) > 2:
            return a + b                                    # palabra compuesta con guion («teórico-práctico»)
        cortes[1] += 1
        return a[:-1] + b
    m = re.search(rf'([{LET}]{{2,}})[.,·~=_]$', a)
    if m and n and n.group(1)[:1].islower() and len(m.group(1) + n.group(1)) >= 5:
        P = palabras()
        if not P.conocida(m.group(1)) and P.conocida(m.group(1) + n.group(1)) and m.group(1)[-1:].islower():
            cortes[0] += 1
            return a[:-1] + b
    return a + ' ' + b


# ---------------------------------------------------------------- de párrafos a .md
VINETA = re.compile(rf'^[{simbolos.VINETA}]\s*')


def _md(q):
    t = cursiva.poner(q['t'].replace('*', '\\*').replace('\ue00a', '\\*'), q.get('it') or ())
    if q.get('tit') and re.match(VINETA, t):                     # una viñeta en letra grande o negrita sigue siendo una viñeta
        x = re.sub(VINETA, '', t).strip()
        return '- ' + ('**' + x + '**' if q['tit'] == 4 and x else x)
    if q.get('tit'):
        return ('#' * q['tit'] + ' ' + t.lstrip('#').strip()) if q['tit'] < 4 else '**' + t.strip() + '**'
    if re.match(VINETA, t):
        return '- ' + re.sub(VINETA, '', t)
    if t[:1] in '#>' or re.fullmatch(r'[-=*_ ]{3,}', t):
        return '\\' + t
    return t


def impresos(nums):
    """Número de página impreso, si la cuenta da pareja: {página del archivo: número del libro}."""
    v = [(i, n) for i, n in enumerate(nums) if n is not None]
    if len(v) < 3:
        return {}
    c = collections.Counter(n - i for i, n in v)
    d, k = c.most_common(1)[0]
    if k < 3 or k < .5 * len(v):
        return {}
    return {i: i + d for i in range(len(nums)) if i + d > 0}


ENLACE = re.compile(r'(?:https?://|www\.)\S+|\S+@\S+|\b[\w-]+\.(?:com|org|gov|gob|edu|net|htm|html|pdf)\S*', re.I)


def medir(texto):
    """Palabras de una página y lo que llama la atención: [palabras, {palabra que no existe: veces}, fichas con letras y
    números mezclados, signos raros]. No cuentan los enlaces, los mails ni las iniciales («J. Piaget»)."""
    P = palabras()
    texto = ENLACE.sub(' ', texto)
    ws = [w for w in PALABRA.findall(texto) if not (len(w) == 1 and w.isupper())]
    raras = collections.Counter(w for w in ws if not P.conocida(w))
    sueltas = texto.split()
    mez = [x for x in sueltas if MEZCLA.fullmatch(x)]
    sig = sum(1 for x in sueltas if SIGNO.search(x) or RAROS.search(x))
    return len(ws), raras, mez, sig


mayusculas = sentido.mayusculas


# ---------------------------------------------------------------- un archivo
def _raras(ws):
    """Palabras en minúscula que no existen (ni en las listas ni en el vocabulario técnico) y letras sueltas."""
    P, v = palabras(), lexico().v
    return (sum(1 for w in ws if len(w) > 1 and w.islower() and not P.conocida(w) and w not in v) +
            sum(1 for w in ws if len(w) == 1 and w.lower() not in 'aeouy'))


def _ocr_simple(p, q, ws, tmp, idioma):
    """Una sola lectura, a 300 puntos por pulgada (y girada, si estaba de costado)."""
    i, P = p.number, palabras()
    try:
        png = os.path.join(tmp, f'o{i}.png')
        pix = p.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        if pix.w * pix.h > 60_000_000:
            pix = p.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
        pix.save(png)
        nb = ocr(png, tmp, idioma)
        nt = PALABRA.findall(' '.join(r['t'] for b in nb for r in b))
        buenas = sum(1 for w in nt if len(w) > 2 and P.conocida(w))
        if buenas < 12 and q.get('letras', 0) >= 150:            # ¿estará de costado?
            from . import escaneo
            g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
            rot = escaneo.orientacion(g, tmp)
            if rot:
                import cv2
                cv2.imwrite(png, np.rot90(g, escaneo.CUARTOS[rot]))
                nb2 = ocr(png, tmp, idioma)
                nt2 = PALABRA.findall(' '.join(r['t'] for b in nb2 for r in b))
                if sum(1 for w in nt2 if len(w) > 2 and P.conocida(w)) > buenas:
                    nb, nt = nb2, nt2
                    buenas = sum(1 for w in nt if len(w) > 2 and P.conocida(w))
        os.remove(png)
        antes = sum(1 for w in ws if len(w) > 2 and P.conocida(w))
        if buenas > max(3, antes):
            q.update(bs=nb, k='o', n=len(nt))
        elif q.get('malas') is None:
            q['k'] = 'i' if q.get('letras', 0) < 150 else 'x'
    except Exception as e:
        q['k'] = 'x'
        q['falla'] = type(e).__name__


SIN_SIGNO = re.compile('[\ufffd\ue00b-\uf8ff]')


def reponer(bs, leidos):
    """Palabras de un PDF digital con una letra sin nombre («general\ufffds»): se completan con lo que se lee en la imagen, si es la
    misma palabra con esa letra. Devuelve cuántas."""
    a = [(r, i, w) for b in bs for r in b for i, w in enumerate(r['t'].split(' '))]
    b = [w for x in leidos for r in x for w in r['t'].split(' ')]
    u, v, n = [cursiva.nuc(w) or w for _, _, w in a], [cursiva.nuc(w) or w for w in b], 0
    nuevo = {}
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, u, v, autojunk=False).get_opcodes():
        for k in range(a0, a1):
            r, i, w = a[k]
            if not SIN_SIGNO.search(w):
                continue
            pat = re.compile(''.join('.{0,3}?' if SIN_SIGNO.match(c) else re.escape(c) for c in w), re.I)
            cand = [x for x in b[max(0, b0 - 1):b1 + 1] if pat.fullmatch(x)] if SIN_SIGNO.sub('', w) else \
                   [x for x in b[b0:b1] if len(x) <= 2] if a1 - a0 == b1 - b0 else []
            if len(set(cand)) >= 1:
                nuevo.setdefault(id(r), (r, {}))[1][i] = cand[0]
                n += 1
    for r, m in nuevo.values():
        r['t'] = ' '.join(m.get(i, w) for i, w in enumerate(r['t'].split(' ')))
    return n


def leer_pdf(ruta, tmp, idioma='spa', con_ocr=True, limite=None, cons=False):
    """Páginas del PDF: [{'k' (tipo), 'bs' (bloques), 'alto', …}].
    Tipo: d digital · s escaneo con su capa · o leída acá · c leída por consenso · b en blanco · i imagen sin letras ·
    x con letras y sin leer. «cons»: las páginas escaneadas, y las digitales que guardan mal su texto, se leen por consenso."""
    d = pymupdf.open(ruta)
    if d.needs_pass and not d.authenticate(''):
        raise ValueError('tiene contraseña')
    prod = ((d.metadata or {}).get('producer') or '')
    nuestra = 'edi-apuntes-texto' in prod
    P = palabras()
    pags, t0, cola = [], time.time(), []
    for i in range(len(d)):
        p = d[i]
        try:
            bs = _doble(bloques(p, nuestra))
        except Exception:
            bs = []
        tx = ' '.join(r['t'] for b in bs for r in b)
        ws = PALABRA.findall(tx)
        vis = clasificar.texto_visible(p) if not nuestra else 0
        img = clasificar.cobertura_imagen(p)
        k = 's' if (nuestra or (img > .6 and vis < 200)) else 'd'
        q = dict(k=k, bs=bs, alto=p.rect.height, n=len(ws))
        leer = False
        if len(ws) < MINIMO:
            tin, letras = tinta(p)
            q['tinta'], q['letras'] = round(tin, 4), letras
            if tin < .0012 and letras < 12:
                q['k'] = 'b' if len(ws) == 0 else k
            elif letras < 45:
                q['k'] = 'i' if len(ws) == 0 else k
            else:
                leer = True
        elif k == 'd':
            q['bs'], q['orde'] = en_orden(p, nuestra, bs)
            if len(ws) >= 25:
                malas = sum(1 for w in ws if not P.conocida(w))
                nos = len(SIN_SIGNO.findall(tx))
                if nos and nos <= max(12, .03 * len(tx)):
                    q['nos'] = nos                               # pocas letras sin nombre: se busca cada palabra en la imagen
                if nos > max(12, .03 * len(tx)) or '\ufffd' * 4 in tx or malas > .45 * len(ws) or len(tx) > 200 and sum(c.isalpha() for c in tx) < .45 * len(tx.replace(' ', '')):
                    leer = True                                  # la letra se ve bien, pero el texto que guarda es basura
                    q['malas'] = malas / len(ws)
        pags.append(q)
        hacer = leer or k == 's' and q['k'] == 's'
        if cons and not hacer and k == 'd' and len(ws) >= 25:    # digital: solo si el texto que guarda no se entiende
            q['pro'] = _raras(ws) + desorden(q['bs'])
            nf, zf = sentido.fluidez(_texto(q['bs']))
            if nf >= 15 and zf < .8 * nf:                        # los renglones no se siguen: orden roto o palabras que faltan
                q['pro'] += round(1.6 * nf - zf)
            hacer = q['pro'] >= 5 and q['pro'] >= .03 * len(ws)
        if hacer and (leer or cons):
            cola.append((i, leer, ws))

    def a_tiempo(tope):
        return (limite is None or time.time() < limite) and time.time() - t0 < tope

    def releer(x):
        i, leer, ws = x
        q = pags[i]
        if not a_tiempo(CONS_MAX_SEG):
            return False
        try:
            with CANDADO:
                p = d[i]
            r = por_consenso(p, tmp, idioma, capa=len(ws) >= MINIMO and q['k'] == 's')
        except Exception as e:
            q['falla'] = type(e).__name__
            return False
        ok = sum(1 for w in ws if len(w) > 2 and P.conocida(w))
        if not r:
            return False
        if q['k'] == 'd' and not leer:                           # digital: se cambia solo si la lectura nueva es claramente mejor
            nw = PALABRA.findall(' '.join(x['t'] for b in r['bs'] for x in b))
            nf, zf = sentido.fluidez(_texto(r['bs']))
            nuevo = _raras(nw) + desorden(r['bs']) + (round(1.6 * nf - zf) if nf >= 15 and zf < .8 * nf else 0)
            if not (r['buenas'] >= .85 * ok and nuevo < .5 * q['pro']):
                return False
        else:                                                    # escaneo: si la capa que traía se entiende mejor, queda esa
            def vale(bs):
                w = PALABRA.findall(' '.join(x['t'] for b in bs for x in b))
                return sum(1 for z in w if len(z) > 2 and (P.conocida(z) or z in lexico().v)) - 2 * _raras(w) - 4 * desorden(bs) + orden_puntos(bs)
            if not leer and vale(r['bs']) < vale(q['bs']) - (max(8, .04 * len(ws)) if r['red'] else 2):
                q.update(dud=r['dud'], dis=r['dist'], red=r['red'], lec=r['lecturas'], queda=1)
                return True
        q.update(bs=r['bs'], k='c', giro=r['giro'], dud=r['dud'], dis=r['dist'], red=r['red'], arr=r['arr'], lec=r['lecturas'], orde=r['orde'],
                 n=sum(len(PALABRA.findall(x['t'])) for b in r['bs'] for x in b))
        return True
    if cons and con_ocr and cola:
        hilos = min(os.cpu_count() or 1, 4) if len(cola) > 40 else 1   # los libros grandes, varias páginas a la vez
        lexico()
        if hilos > 1:
            import concurrent.futures as cf
            with cf.ThreadPoolExecutor(hilos) as ex:
                hechas = list(ex.map(releer, cola))
        else:
            hechas = [releer(x) for x in cola]
        cola = [x for x, h in zip(cola, hechas) if not h]
    if cons and con_ocr:
        for i, q in enumerate(pags):
            if q['k'] == 'd' and q.get('nos') and a_tiempo(CONS_MAX_SEG):
                try:
                    r = por_consenso(d[i], tmp, idioma, capa=False)
                    if r:
                        q['rep'] = reponer(q['bs'], r['bs'])
                except Exception as e:
                    q['falla'] = type(e).__name__
    for i, leer, ws in cola:
        if leer:
            if con_ocr and a_tiempo(OCR_MAX_SEG if not cons else CONS_MAX_SEG):
                _ocr_simple(d[i], pags[i], ws, tmp, idioma)
            else:
                pags[i]['k'] = 'x'
        elif cons and pags[i]['k'] == 's':
            pags[i]['sola'] = 1                                  # quedó con la capa que traía, sin otra lectura que la confirme
    toc = []
    try:
        toc = d.get_toc()
    except Exception:
        pass
    d.close()
    return pags, dict(productor=prod[:60], nuestra=nuestra, indice=len(toc))


# «lo» subrayado se lee «To»: en mitad de una oración en castellano no hay otra cosa que pueda ser
LETRA_NUM = re.compile(rf'(?<![\w-])([{LET}]*[a-záéíóúñü])(\d)([a-záéíóúñü][{LET}]*)(?![\w-])|(?<![\w-])([A-ZÁÉÍÓÚÑÜ]{{2,}})(\d)([A-ZÁÉÍÓÚÑÜ]+)(?![\w-])')


def _letra(m):
    """«Introducci4n»: un PDF que guarda mal una letra. Se cambia solo si hay una única palabra posible."""
    a, _, z = m.group(1, 2, 3) if m.group(1) else m.group(4, 5, 6)
    if len(a + z) < 5:
        return m.group()
    X = lexico()
    v = [c for c in 'aáeéiíoóuúñbcdfghjklmnpqrstvxyz' if X.es((a + c + z).lower())]
    if len(v) > 1:                                           # dos que solo difieren en la tilde: la más usada
        b = {c.translate(consenso.ACENTOS) for c in v}
        v = [max(v, key=lambda c: X.z.get((a + c + z).lower(), 0))] if len(b) == 1 else v
    return a + (v[0].upper() if a.isupper() else v[0]) + z if len(v) == 1 else m.group()


LO = re.compile(r'\b((?:de|a|en|por|con|que|y|es|todo|sobre|entre|para|no|si|se|como|del) )To (?!be\b|the\b|a\b|an\b|have\b|do\b|make\b)([a-záéíóúñ]{3,})')


MOTA = re.compile(r'(?<!, )\b(de|del|la|el|los|las|en|con|por|un|una|al|su|sus|se|que)[.;:] (?=[a-záéíóúñA-ZÁÉÍÓÚÑ]{2,})')   # «del. Programa»: ninguna oración termina así
# «libro 111», «tomo 11»: números romanos leídos como unos
ROMANO = re.compile(r'\b([Ll]ibro|[Tt]omo|[Cc]apítulo|[Cc]ap\.|[Ss]iglo|[Pp]arte|[Vv]olumen|[Vv]ol\.|[Aa]cto|[Tt]ítulo|[Ss]ección|[Gg]rado|Congreso|Juan Pablo|Napoleón|Guerra) (111|11)\b(?![.,]?\d)')


# «Fantasma Il.», «tomo Ill»: números romanos leídos como eles
DOS_I = re.compile(r'(\b(?:[Ll]ibro|[Tt]omo|[Cc]apítulo|[Cc]ap\.|[Ss]iglo|[Pp]arte|[Vv]olumen|[Vv]ol\.|[Aa]cto|[Tt]ítulo|[Ss]ección|[Gg]rado|Juan Pablo|Napoleón|Guerra) )I(l{1,2})\b|(?<=[a-záéíóúñ:;.] )I(l{1,2})(?=[.,:;)])')


def _dos_i(m):
    return (m.group(1) or '') + 'I' + 'I' * len(m.group(2) or m.group(3))


def _romano(m):
    return m.group() if m.group(2) == '11' and not re.match(r'(?:[Ss]iglo|[Tt]omo|Juan Pablo|Napoleón)', m.group(1)) else m.group(1) + ' ' + 'I' * len(m.group(2))


def armar(pags, castellano=True):
    """Texto de cada página, ya limpio, y los datos de cortes y encabezados."""
    rep = encabezados([(q['bs'], q['alto']) for q in pags]) if len(pags) >= 4 else []
    nums = []
    todo = ' '.join(r['t'] for q in pags if q['k'] == 'd' for b in q['bs'] for r in b)
    if sentido.tildes(todo)[1]:
        for q in pags:
            if q['k'] == 'd':
                q['mac'] = True
                for b in q['bs']:
                    for r in b:
                        r['t'] = sentido.de_mac(r['t'])
    for q in pags:
        q['bs'], n = sacar_bordes(q['bs'], q['alto'], rep)
        nums.append(n)
    # cuerpo de letra del texto (solo páginas digitales: en un escaneo el tamaño no es confiable)
    c = collections.Counter()
    for q in pags:
        if q['k'] == 'd':
            for b in q['bs']:
                for r in b:
                    c[round(r['c'] * 2) / 2] += len(r['t'])
    cuerpo = c.most_common(1)[0][0] if c else None
    cortes, sal, ant = [0, 0], [], None
    for q in pags:
        ps, co = parrafos(q['bs'], cuerpo if q['k'] == 'd' else None)
        cortes[0] += co[0]
        cortes[1] += co[1]
        if q['k'] == 'c' and castellano:                     # las palabras que el guion partía ya están enteras: último repaso
            X, cast = lexico(), True
            for x in ps:
                cast = sentido.en_castellano(x['t'].split(), cast)
                if not cast:
                    continue
                v = [X.ficha(t, True) if len(t) > 3 else (t, False) for t in x['t'].split(' ')]
                q['arr'] = q.get('arr', 0) + sum(1 for _, b in v if b)
                x['t'] = DOS_I.sub(_dos_i, ROMANO.sub(_romano, LO.sub(r'\1lo \2', MOTA.sub(r'\1 ', ' '.join(a for a, _ in v)))))
        for x in ps:
            x['t'] = simbolos.con_y(x['t'], q['k'] in 'cso')
            if castellano:
                x['t'] = LETRA_NUM.sub(_letra, x['t'])
        pie = next((k for k, x in enumerate(ps) if k and notas.ABRE.match(x['t'])), len(ps))
        for k, x in enumerate(ps):
            x['pie'] = k >= pie                              # las notas al pie no cortan la oración que sigue en la otra hoja
        if 1 < pie < len(ps) and ps[pie - 1]['chico'] and ps[pie - 1]['c'] < .9 * max(x['c'] for x in ps[:pie - 1]) and re.match(r'^[a-záéíóúüñ(]', ps[pie - 1]['t']):
            ps[pie - 1]['pie'] = True                        # el final de una nota que viene de la hoja anterior
            u, v = next((x for x in reversed(ant or []) if x['pie']), None), ps[pie - 1]
            m, n = re.search(rf'([{LET}]+)-$', u['t']) if u else None, re.match(rf'^([{LET}]+)([)\]»”"’]*[.,;:]?)\s*', v['t'])
            if m and n and palabras().conocida(m.group(1) + n.group(1)):
                u['t'], v['t'] = u['t'][:-1] + n.group(1) + n.group(2), v['t'][n.end():]
        q['repuestas'] = notas.completar(ps)
        u, v = next((x for x in reversed(ant or []) if not x['mar'] and not x['pie']), None), next((x for x in ps if not x['mar']), None)
        if u and v:                                          # la palabra cortada entre dos páginas queda en la primera
            m = re.search(rf'([{LET}]+)-$', u['t'])
            n = re.match(rf'^([{LET}]+)([)\]»”"’]*[.,;:]?)\s*', v['t'])
            if m and n and n.group(1)[:1].islower() and palabras().conocida(m.group(1) + n.group(1)):
                u['t'] = u['t'][:-1] + n.group(1) + n.group(2)
                v['t'] = v['t'][n.end():]
                ps = [x for x in ps if x['t']]
        sal.append(ps)
        if ps:
            ant = ps
    for abre in (False, True):                               # las llamadas van de a una: se corrige la que rompe la serie
        ls = [(q, m) for ps in sal for q in ps for m in re.finditer(f'[{notas.CIFRA}]{{1,3}}', q['t']) if bool(m.start() == 0 and notas.ABRE.match(q['t'])) == abre]
        ns = [notas.numero(m.group()) for _, m in ls]
        for (q, m), a, b in reversed(list(zip(ls, ns, notas.corregir(ns)))):
            if a != b:
                q['t'] = q['t'][:m.start()] + notas.propio(b) + q['t'][m.end():]
    return sal, impresos(nums), cortes, len(rep)


def _yaml(s):
    return json.dumps(str(s), ensure_ascii=False)


def cabecera(item, datos):
    u = item['usos'][0]
    l = ['---', 'titulo: ' + _yaml(item['titulo']), 'materia: ' + _yaml(u.get('materia', '')), 'catedra: ' + _yaml(u.get('catedra', '')),
         'carrera: ' + _yaml(u.get('carrera', '')), 'seccion: ' + _yaml(u.get('seccion', ''))]
    nombre = lambda x: ' · '.join(v for v in (x.get('materia', ''), x.get('catedra', '')) if v)
    otros = [n for n in dict.fromkeys(nombre(x) for x in item['usos'][1:]) if n != nombre(u)]
    if otros:
        l.append('tambien_en: ' + json.dumps(otros, ensure_ascii=False))
    l += ['enlace: ' + _yaml(f"https://drive.google.com/file/d/{item['id']}/view"), f"paginas: {datos['paginas']}",
          'texto: ' + _yaml(datos['de_donde']), '---', '', '# ' + item['titulo'], '']
    return '\n'.join(l)


def _soffice(ruta, a, tmp):
    subprocess.run(['soffice', '--headless', '--convert-to', a, '--outdir', tmp, ruta], capture_output=True, timeout=300,
                   env=dict(os.environ, HOME=tmp))
    f = os.path.join(tmp, os.path.splitext(os.path.basename(ruta))[0] + '.' + a.split(':')[0])
    return f if os.path.exists(f) else None


def _pandoc(ruta, de):
    r = subprocess.run(['pandoc', '-f', de, '-t', 'gfm-raw_html', '--wrap=none', ruta], capture_output=True, text=True, timeout=300)
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', r.stdout)
    return unicodedata.normalize('NFC', t).strip()


CURSIVA = re.compile(r'(?<![\w*\\])\*(?=[^\s*])[^*\n]+?(?<=[^\s\\])\*(?![\w*])')


def convertir(item, tmp, limite=None, con_ocr=True, cons=False):
    """Devuelve (texto .md, datos). Levanta ValueError si el archivo no es un texto."""
    t0 = time.time()
    tipo, id_ = item['tipo'], item['id']
    if tipo in ('Video', 'Audio'):
        raise ValueError('no es un texto')
    ruta = os.path.join(tmp, 'archivo')
    if tipo in ('Google Doc', 'Google Sheets'):
        cual = ('document', 'docx') if tipo == 'Google Doc' else ('spreadsheets', 'xlsx')
        ruta += '.' + cual[1]
        if not buzon.bajar_exportado(id_, cual[0], cual[1], ruta):
            raise IOError('no se pudo bajar')
    elif not buzon.bajar_publico(id_, ruta, (3 if cons else 1) << 30, item.get('mb') or 0):
        raise IOError('no se pudo bajar: ' + buzon.motivo)
    with open(ruta, 'rb') as f:
        magia = f.read(8)
    idioma = item.get('idioma') or ('fra' if item['usos'][0].get('clave') == 'PS-839' else 'spa')
    clase, pdf = None, None
    if magia[:5] == b'%PDF-' or magia.lstrip()[:4] == b'%PDF':
        clase, pdf = 'pdf', ruta
    elif magia[:2] == b'PK':
        with zipfile.ZipFile(ruta) as z:
            nombres = z.namelist()
        if any(n.startswith('word/') for n in nombres):
            clase = 'docx'
        elif any(n.startswith('ppt/') for n in nombres):
            clase = 'pptx'
        elif any(n.startswith('xl/') for n in nombres):
            clase = 'xlsx'
        else:
            raise ValueError('es un comprimido')
    elif magia[:4] == b'\xd0\xcf\x11\xe0':
        clase = {'Word': 'doc', 'Diapositivas': 'ppt', 'Planilla': 'xls'}.get(tipo, 'doc')
    elif magia[:5] == b'{\\rtf':
        clase = 'rtf'
    elif magia[:3] == b'\xff\xd8\xff' or magia[:4] == b'\x89PNG' or magia[:3] == b'GIF' or magia[:4] in (b'II*\x00', b'MM\x00*') or magia[:4] == b'RIFF':
        clase = 'imagen'
    elif tipo == 'Archivo' or str(item.get('nombre', '')).lower().endswith('.txt'):
        clase = 'txt'
    else:
        raise ValueError('formato desconocido')
    if clase in ('doc', 'rtf', 'docx', 'txt', 'xls', 'xlsx'):
        con = os.path.join(tmp, 'texto.' + clase)
        shutil.copy(ruta, con)
        if clase in ('doc', 'rtf'):
            con = _soffice(con, 'docx', tmp)
            if not con:
                raise ValueError('no se pudo abrir el Word viejo')
        if clase == 'txt':
            crudo = open(con, 'rb').read()
            for cod in ('utf-8', 'cp1252'):
                try:
                    cuerpo = crudo.decode(cod)
                    break
                except UnicodeDecodeError:
                    cuerpo = ''
            if cuerpo.count('\x00') > 5 or not cuerpo.strip():
                raise ValueError('no es un texto')
        elif clase in ('xls', 'xlsx'):
            if clase == 'xls':
                con = _soffice(con, 'xlsx', tmp)
            import openpyxl
            wb = openpyxl.load_workbook(con, read_only=True, data_only=True)
            filas = []
            for ws in wb.worksheets:
                filas.append('\n## ' + ws.title + '\n')
                for i, f in enumerate(ws.iter_rows(values_only=True)):
                    c = [re.sub(r'\s+', ' ', str(v)).replace('|', '/') if v is not None else '' for v in f]
                    if any(c):
                        filas.append('| ' + ' | '.join(c) + ' |')
            cuerpo = '\n'.join(filas)
        else:
            cuerpo = _pandoc(con, 'docx')
        cuerpo = simbolos.con_y('\n'.join(simbolos.llanas(simbolos.traducir(x, '', True)) for x in cuerpo.split('\n')))
        n, raras, mez, sig = medir(cuerpo)
        if n < 5 and clase in ('docx', 'doc', 'rtf'):        # un Word que solo tiene fotos: se lee como PDF
            pdf = _soffice(con, 'pdf', tmp)
        else:
            datos = dict(paginas=1, tipos='d', w=[n], r={0: dict(raras)} if raras else {}, m={0: mez[:60]} if mez else {},
                         s=[sig], sim=[len(SIN_SIGNO.findall(cuerpo))], cortes=[0, 0], mayus=mayusculas(cuerpo), idioma=idioma_de(cuerpo), clase=clase,
                         de_donde='archivo original')
            md = re.sub(r'\n{3,}', '\n\n', cabecera(item, datos) + '\n' + cuerpo + '\n')
            datos.update(seg=round(time.time() - t0, 1), letras=len(cuerpo))
            return md, datos
    if clase in ('pptx', 'ppt'):
        con = os.path.join(tmp, 'texto.' + clase)
        shutil.copy(ruta, con)
        pdf = _soffice(con, 'pdf', tmp)
    elif clase == 'imagen':
        im = pymupdf.open(ruta)
        pdf = os.path.join(tmp, 'imagen.pdf')
        with open(pdf, 'wb') as f:
            f.write(im.convert_to_pdf())
    if not pdf:
        raise ValueError('no se pudo abrir')
    pags, inf = leer_pdf(pdf, tmp, idioma, con_ocr, limite, cons)
    if not pags:
        raise ValueError('sin páginas')
    # los renglones como se leyeron, para la ficha; con una marca, las palabras que los dos programas vieron distinto
    marcar = lambda r: ' '.join('\x01' + x[2] if len(x) > 3 and x[3] else x[2] for x in r['l']) if r.get('l') else r['t']
    crudas = [[(r['x0'], r['y0'], r['x1'], r['y1'], marcar(r)) for b in q['bs'] for r in b] for q in pags] if cons else None
    ps, imp, cortes, rep = armar(pags, idioma == 'spa')
    volados = sum(len(re.findall(f'[{notas.CIFRA}]+', q['t'])) for x in ps for q in x)
    textos = [notas.visible('\n\n'.join(_md(q) for q in x)) for x in ps]
    med = [medir(' '.join(q['t'] for q in x)) for x in ps]
    tipos = ''.join(q['k'] for q in pags)
    c = collections.Counter(tipos)
    if c['s'] + c['o'] + c['c'] + c['x'] == 0:
        dd = 'digital'
    elif c['d'] > c['s'] + c['o'] + c['c'] + c['x']:
        dd = 'digital con páginas escaneadas'
    else:
        dd = 'escaneo leído con OCR'
    datos = dict(paginas=len(pags), tipos=tipos, w=[m[0] for m in med], r={i: dict(m[1]) for i, m in enumerate(med) if m[1]},
                 m={i: m[2][:60] for i, m in enumerate(med) if m[2]}, s=[m[3] for m in med], cortes=cortes,
                 mayus=sum(mayusculas(q['t']) for x in ps for q in x), idioma=idioma_de(' '.join(textos)), clase=clase,
                 de_donde=dd, repetidos=rep, notas=volados, **inf)
    datos['imp'] = sum(sentido.sin_sentido(q['t'])[0] for x in ps for q in x)
    datos['flu'] = [sentido.fluidez(' ¶ '.join(q['t'] for q in x)) for x in ps]
    datos['sim'] = [len(SIN_SIGNO.findall(t)) for t in textos]       # signos que nadie supo leer
    datos['mat'] = [sum(r.get('mat', 0) for b in q['bs'] for r in b) if q['k'] == 'd' else 0 for q in pags]   # fórmulas
    datos['cur'] = sum(1 for t in textos for _ in CURSIVA.finditer(t))
    if cons:
        datos.update(repu=sum(q.get('rep', 0) for q in pags))
        datos.update(cons=2 if red.hay() else 1, dud=[q.get('dud', 0) for q in pags], dis=[q.get('dis', 0) for q in pags],
                     red=sum(1 for q in pags if q.get('red')), arr=sum(q.get('arr', 0) for q in pags),
                     orde=sum(1 for q in pags if q.get('orde')), mac=int(any(q.get('mac') for q in pags)),
                     lec=dict(collections.Counter(q.get('lec', 0) for q in pags if q['k'] == 'c')), solas=sum(1 for q in pags if q.get('sola')),
                     quedan=sum(1 for q in pags if q.get('queda')))
    fallas = [q['falla'] for q in pags if q.get('falla')]
    if fallas:
        datos['fallas'] = fallas[:5]
    sin = {i: [q.get('tinta'), q.get('letras')] for i, q in enumerate(pags) if q['k'] in 'xib' and q.get('letras')}
    if sin:
        datos['sin'] = sin
    partes = [cabecera(item, datos)]
    for i, t in enumerate(textos):
        partes.append(f'\n<!-- página {i + 1}' + (f' · impresa: {imp[i]}' if i in imp else '') + ' -->\n')
        if t:
            partes.append(t + '\n')
        elif tipos[i] == 'x':
            partes.append('*(página sin leer)*\n')
        elif tipos[i] == 'i':
            partes.append('*(página con imágenes, sin texto)*\n')
    md = re.sub(r'\n{3,}', '\n\n', '\n'.join(partes))
    if cons and os.environ.get('CON_FICHAS'):                    # la página más difícil, en imagen, para revisarla a ojo
        try:
            from . import fichas
            datos['ficha'] = fichas.de_texto(pdf, pags, crudas, datos, id_)
        except Exception as e:
            datos['sin_ficha'] = type(e).__name__
    datos.update(seg=round(time.time() - t0, 1), letras=sum(map(len, textos)))
    return md, datos


# ---------------------------------------------------------------- la tanda
def uno(args):
    item, limite, con_ocr = args
    cons = os.environ.get('LECTURA', '') == 'consenso'
    with tempfile.TemporaryDirectory() as tmp:
        try:
            buzon.via = ''
            md, datos = convertir(item, tmp, limite, con_ocr, cons)
            datos['via'] = buzon.via
            estado = 'ok'
        except ValueError as e:
            md, datos, estado = None, {}, 'no: ' + str(e)[:80]
        except Exception as e:
            md, datos, estado = None, {}, f'falla: {type(e).__name__}: {str(e)[:120]}'
    fila = dict(id=item['id'], titulo=item['titulo'], tipo=item['tipo'], mb=item.get('mb'), estado=estado,
                claves=[u.get('clave', '') for u in item['usos']], **datos)
    return item['id'], md, fila


class Paquete:
    def __init__(self, parte):
        self.parte, self.n, self.enviados = parte, 0, 0
        self.fichas = None
        if os.environ.get('CON_FICHAS'):
            from . import fichas
            self.fichas = fichas.Paquete(os.environ.get('TANDA', 'base') + 'f', parte)
        self.vaciar()

    def vaciar(self):
        self.md, self.filas, self.bytes = [], [], 0

    def sumar(self, id_, md, fila):
        fi = fila.pop('ficha', None)
        if fi and self.fichas:
            self.fichas.sumar(id_, *fi)
        self.filas.append(fila)
        if md:
            self.md.append((id_, md))
            self.bytes += len(md.encode())
        if self.bytes > PAQUETE_MB * 2 ** 20:
            self.cerrar()

    def cerrar(self):
        if not self.filas:
            return
        self.n += 1
        nombre = f'{os.environ.get("TANDA", "base")}-{self.parte:02d}-{self.n:02d}'
        with tempfile.TemporaryDirectory() as tmp:
            if self.md:
                z = os.path.join(tmp, nombre + '.zip')
                with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as f:
                    for id_, md in self.md:
                        f.writestr(id_ + '.md', md)
                    f.writestr('datos.jsonl', ''.join(json.dumps(x, ensure_ascii=False, separators=(',', ':')) + '\n' for x in self.filas))
                buzon.subir_base(nombre + '.zip', z, 'application/zip')
            j = os.path.join(tmp, nombre + '.jsonl.gz')
            with gzip.open(j, 'wt', encoding='utf-8') as f:
                for fila in self.filas:
                    f.write(json.dumps(fila, ensure_ascii=False, separators=(',', ':')) + '\n')
            buzon.subir_base(nombre + '.jsonl.gz', j, 'application/gzip')
        self.enviados += len(self.filas)
        print(f'Paquete {nombre}: {len(self.md)} textos, {self.bytes >> 10} KB de texto', flush=True)
        self.vaciar()


def tanda(lista, parte, limite, trabajos, ejecutor):
    """Hace los textos de esta máquina y sube los paquetes. Los que pesan menos van primero."""
    import concurrent.futures as cf
    paq, cuenta = Paquete(parte), collections.Counter()
    if os.environ.get('LECTURA', '') == 'consenso':              # se carga una vez y la comparten todos los procesos
        lexico()
        sentido.pares()
        sentido.fluidez('de la')
    with ejecutor(max_workers=trabajos) as ex:
        it, enviados = iter(lista), {}

        def llenar():
            while len(enviados) < trabajos * 2 and time.time() < limite:
                x = next(it, None)
                if x is None:
                    return
                enviados[ex.submit(uno, (x, limite, True))] = x
        llenar()
        while enviados:
            listos, _ = cf.wait(list(enviados), return_when=cf.FIRST_COMPLETED)
            for f in listos:
                x = enviados.pop(f)
                try:
                    id_, md, fila = f.result()
                except Exception as e:
                    id_, md, fila = x['id'], None, dict(id=x['id'], titulo=x['titulo'], tipo=x['tipo'], estado='falla: ' + type(e).__name__,
                                                       claves=[u.get('clave', '') for u in x['usos']])
                paq.sumar(id_, md, fila)
                cuenta[fila['estado'].split(':')[0]] += 1
                if fila.get('via') == 'buzón':
                    cuenta['por el buzón'] += 1
                if 'no se pudo bajar' in fila['estado']:
                    cuenta[fila['estado'].split('bajar: ')[-1][:40]] += 1
                t = fila.get('tipos', '')
                print(f"{fila['estado'].split(':')[0]:6} {id_} {len(t)} págs. {collections.Counter(t).most_common(4) if t else ''} "
                      f"{fila.get('seg', 0)} s", flush=True)
            llenar()
    paq.cerrar()
    if paq.fichas:
        paq.fichas.cerrar()
    print('Resumen:', dict(cuenta), flush=True)
