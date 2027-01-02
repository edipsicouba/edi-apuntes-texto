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
import math
import multiprocessing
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

from . import celdas, buzon, cajas as cajas_, clasificar, consenso, cursiva, formulas, hojas, lenguas, notas, rasgos, red, repaso, sentido, simbolos, subrayado, tablas, tercero

pymupdf.TOOLS.mupdf_display_errors(False)

VERSION = 6                                             # 6: más lectores para las palabras en duda; 5: símbolos y viñetas con su signo, cursivas entre *asteriscos*
MARCA = 'Apuntes digitales | EDI Psicología UBA'
CABECERAS_NUESTRAS = ('Apuntes digitales | EDI Psicología UBA', 'Apuntes digitales · EDI Psicología UBA',
                      'Versión en texto hecha a partir del escaneo')
MINIMO = 15                                             # menos palabras que estas: se mira si la página tiene letras sin leer
OCR_MAX_SEG = float(os.environ.get('OCR_MAX_SEG', '5400'))   # tope de OCR por archivo
CONS_MAX_SEG = float(os.environ.get('CONS_MAX_SEG', '14000'))
PESO_RED = float(os.environ.get('PESO_RED', '1.6'))      # cuánto vale el voto de la red neuronal al lado del de Tesseract
MAX_PALABRAS = int(os.environ.get('MAX_PALABRAS', '60'))   # palabras sin confirmar por texto que siempre vale la pena mirar una por una
MAX_PARTE, MAX_FILAS, ALTO_TIRA = .04, 2400, 16000          # si son más, mientras no pasen de 4 de cada 100; el alto que admite una imagen .webp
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
            r = self.cache[w] = x not in consenso.NUNCA and (x in consenso.VIEJAS or bool(consenso.UIDO.fullmatch(x)) or self._conocida(w, x))
        return r

    def _conocida(self, w, x):
        if w in ('AE', 'GW', 'SE'):                              # las Obras completas de Freud, como las cita Amorrortu
            return True
        if x in self.SOSPECHOSAS or x in consenso.FRAGMENTOS:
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
SUAVE = re.compile(rf'(?<=[{LET}])¬(?=[a-záéíóúüñ])')        # el guion de corte de un Word viejo, que quedó en medio del renglón


SUELTO = re.compile(r"(\w*)([´`¨ˆ˜¸])\s?([a-zA-Zı])(\w*)")
_COMBINA = {'´': '\u0301', '`': '\u0300', '¨': '\u0308', 'ˆ': '\u0302', '˜': '\u0303', '¸': '\u0327'}


def _acentos(t):
    """«espa˜nol», «m´as»: los PDF viejos de LaTeX guardan el acento antes de la letra, como un signo aparte."""
    def junta(m):
        x = unicodedata.normalize('NFC', m.group(3).replace('ı', 'i') + _COMBINA[m.group(2)])
        if len(x) > 1:
            return m.group()
        w = m.group(1) + x + m.group(4)
        if not m.group(1):                                       # «¨ahora que…¨»: son comillas, salvo que la palabra exista solo con el acento
            return w if palabras().conocida(w) and not palabras().conocida(m.group(3) + m.group(4)) else m.group()
        return w if m.group(2) in '˜¨¸' or palabras().conocida(w) else m.group()
    for _ in range(3):
        u = SUELTO.sub(junta, t)
        if u == t:
            break
        t = u
    return t


def _limpio(t):
    t = unicodedata.normalize('NFC', SUAVE.sub('', simbolos.llanas(t.replace('\u00ad', '-')).replace('\ufb01', 'fi').replace('\ufb02', 'fl')
                              .replace('\ufb00', 'ff').replace('\ufb03', 'ffi').replace('\ufb04', 'ffl')
                              .replace('\u200b', '').replace('\ufeff', '')))
    return re.sub(r'[ \t\u00a0\u2002-\u200a\u202f\u205f\u3000]+', ' ', t).strip()


LIGA = re.compile('[\ufb00-\ufb04] \\w')


def _falso(a, c, x1, z):
    """¿El espacio «c» está encima de la letra de antes? «Classiﬁ cación»: algunos programas guardan uno después de cada «ﬁ», que no se ve."""
    return c['c'] == ' ' and a is not None and a['c'].isalpha() and c['bbox'][0] < x1 - .12 * z


def _subrayas(p):
    """Las rayas de subrayado de la página (se buscan una sola vez)."""
    v = getattr(p, 'edi_sub', None)
    if v is None:
        try:
            v = subrayado.digitales(p) if len(p.read_contents() or b'') < 3e6 else []
        except Exception:
            v = []
        p.edi_sub = v
    return v


def _partir(s, cs, subs):
    """Un tramo de rawdict, en tramos de texto: sin los espacios falsos que siguen a una ligadura, y cortado donde empieza o termina un
    subrayado (por palabras enteras)."""
    z, t, a, x1 = s['size'], [], None, 0
    for c, d in zip(cs, cs[1:] + [None]):
        if _falso(a, c, x1, z) and '\ufb00' <= a['c'] <= '\ufb04' and (d is None or d['bbox'][0] < x1 + .1 * z):
            continue
        t.append(c)
        a, x1 = c, c['bbox'][2]
    base = {k: v for k, v in s.items() if k != 'chars'}
    if not subs or not t:
        return [dict(base, text=''.join(c['c'] for c in t), origin=cs[0]['origin'] if cs else s.get('origin', (0, 0)))]
    si, i = [False] * len(t), 0
    while i < len(t):                                            # cada palabra, entera
        j = i
        while j < len(t) and not t[j]['c'].isspace():
            j += 1
        if j > i:
            v = [subrayado.toca(c, z, subs) for c in t[i:j]]
            si[i:j] = [sum(v) > .6 * len(v)] * (j - i)
        i = j + 1
    for i, c in enumerate(t):                                    # y el espacio entre dos palabras subrayadas
        if c['c'].isspace():
            si[i] = bool(i and si[i - 1] and i + 1 < len(t) and si[i + 1])
    out, i = [], 0
    while i < len(t):
        j = i
        while j < len(t) and si[j] == si[i]:
            j += 1
        q = [c['bbox'] for c in t[i:j]]
        out.append(dict(base, text=''.join(c['c'] for c in t[i:j]), origin=t[i]['origin'], sub=si[i],
                        bbox=(min(x[0] for x in q), min(x[1] for x in q), max(x[2] for x in q), max(x[3] for x in q))))
        i = j
    return out


def _cortar_en_rayas(p, bs, cuadros):
    """Una fila de números que el PDF guarda de corrido («13 11 13 10 16») se corta en las rayas del cuadro, si caen en los blancos."""
    letras = None
    for cu in cuadros:
        for b in bs:
            for l in b['lines']:
                q = l['bbox']
                if l['dir'][0] < .99 or q[2] < cu.caja[0] or q[0] > cu.caja[2] or not cu.caja[1] - 2 < (q[1] + q[3]) / 2 < cu.caja[3] + 2:
                    continue
                out, corta = [], False
                for s in l['spans']:
                    x0, y0, x1, y1 = s['bbox']
                    y, al = (y0 + y1) / 2, max(1, s['size'])
                    xs = [x for x in cu.xs[1:-1] if x0 + 1.5 < x < x1 - 1.5 and cu.celda(x - 3, y) != cu.celda(x + 3, y)] if s['text'].strip() and s.get('origin') else ()
                    if not xs:
                        out.append(s)
                        continue
                    if letras is None:
                        letras = [(c['bbox'][0], c['bbox'][2], c['origin'][1], c['c']) for z in p.get_text('rawdict', flags=FLAGS)['blocks'] if z['type'] == 0 for r in z['lines'] for t in r['spans'] for c in t['chars']]
                    cs = sorted(c for c in letras if abs(c[2] - s['origin'][1]) < .6 and x0 - .6 <= (c[0] + c[1]) / 2 <= x1 + .6 and c[3].strip())
                    if ''.join(c[3] for c in cs) != re.sub(r'\s', '', s.get('crudo', s['text'])):
                        out.append(s)
                        continue
                    k = [0] + [n for x in xs for n in [next((n for n, c in enumerate(cs) if (c[0] + c[1]) / 2 > x), 0)] if n and cs[n - 1][1] <= x + .12 * al and cs[n][0] >= x - .12 * al] + [len(cs)]
                    if len(k) < 3:
                        out.append(s)
                        continue
                    corta = True
                    for a, z in zip(k, k[1:]):
                        if z > a:
                            g = cs[a:z]
                            t = ''.join((' ' if n and c[0] - g[n - 1][1] > .17 * al else '') + c[3] for n, c in enumerate(g))
                            out.append({**s, 'text': t + ' ', 'bbox': (g[0][0], y0, g[-1][1], y1), 'origin': (g[0][0], s['origin'][1])})
                            out[-1].pop('crudo', None)
                if corta:
                    l['spans'] = out


def texto_propio(p):
    """¿Una hoja digital a la que nuestro programa le agregó la capa invisible de un OCR (por un gráfico, por ejemplo)? Vale el texto que se ve."""
    vis = sum(len(s['text'].strip()) for b in p.get_text('dict', flags=FLAGS)['blocks'] if b['type'] == 0 for l in b['lines'] for s in l['spans'] if not s['font'].endswith('GlyphLessFont'))
    return vis >= 600 and clasificar.cobertura_imagen(p) < .35


def _dict(p):
    bs = [b for b in p.get_text('dict', flags=FLAGS)['blocks'] if b['type'] == 0]
    if not bs:
        return bs
    nuestra = any(s['font'].endswith('GlyphLessFont') for b in bs for l in b['lines'] for s in l['spans'])
    if nuestra and texto_propio(p):
        for b in bs:
            for l in b['lines']:
                l['spans'] = [s for s in l['spans'] if not s['font'].endswith('GlyphLessFont')]
            b['lines'] = [l for l in b['lines'] if l['spans']]
        bs, nuestra = [b for b in bs if b['lines']], False
    subs = [] if nuestra else _subrayas(p)
    if subs or LIGA.search(p.get_text('text', flags=FLAGS | pymupdf.TEXT_PRESERVE_LIGATURES)):
        bs = [b for b in p.get_text('rawdict', flags=FLAGS | pymupdf.TEXT_PRESERVE_LIGATURES)['blocks'] if b['type'] == 0]
        for b in bs:
            for l in b['lines']:
                l['spans'] = [q for s in l['spans'] for q in _partir(s, s['chars'], subs)]
    costado = [] if nuestra else _de_costado(bs)                 # lo escrito de costado (un sello en el margen, el eje de un gráfico) no frena lo demás
    bs = [b for b in bs if b['lines']]
    if not nuestra and all(l['dir'][0] > .99 for b in bs for l in b['lines']):
        _con_vinetas(p, bs)
        _de_grafico(bs)
        _levantadas(bs)
        _pegar(bs)
        bs = [b for b in bs if b['lines']]
    if not nuestra:
        _separar_vinetas(bs)
    return bs + costado


EJE = re.compile(r'([-−]?)(\d{1,4})(?:[.,](\d{1,3}))?\s?%?')


def _de_grafico(bs):
    """Marca los números de los ejes de un gráfico: cuatro o más, a la misma distancia uno de otro y que crecen siempre lo mismo (0, 20, 40, 60…).
    No cuentan los que están en la fila de un cuadro: ahí cada número tiene algo escrito a su lado, a la misma altura exacta."""
    ls, otros = [], []
    for b in bs:
        for l in b['lines']:
            sp = [s for s in l['spans'] if s['text'].strip()]
            if not sp:
                continue
            t, y, x0, x1, z = ''.join(s['text'] for s in l['spans']).strip(), sp[0]['origin'][1], min(s['bbox'][0] for s in sp), max(s['bbox'][2] for s in sp), sp[0]['size']
            m = EJE.fullmatch(t)
            otros.append((y, x0, x1, id(l)))
            if m:
                ls.append(dict(l=l, v=(-1 if m.group(1) else 1) * float(m.group(2) + '.' + (m.group(3) or '0')), y=y, x0=x0, x1=x1, z=z))
            else:
                v = t.split()
                if len(v) >= 4 and all(EJE.fullmatch(w) for w in v) and x1 - x0 > 2.2 * sum(len(w) for w in v) * z * .5:      # todo el eje en un renglón
                    w = [float(re.sub(r'[^\d.]', '', k.replace(',', '.')) or 0) for k in v]
                    if _pareja(w):
                        l['eje'] = True
    for uno, otro in (('x1', 'y'), ('x0', 'y'), ('y', 'x1'), ('y', 'x0')):
        v = sorted((o for o in ls if not o['l'].get('eje')), key=lambda o: o[uno])
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[j + 1][uno] - v[i][uno] < 2.2:
                j += 1
            g = sorted(v[i:j + 1], key=lambda o: o[otro])
            i = j + 1
            a = 0
            while a + 3 < len(g):                                # la tira pareja más larga que empieza en «a»
                paso, suma = g[a + 1][otro] - g[a][otro], g[a + 1]['v'] - g[a]['v']
                c = a + 1
                while c + 1 < len(g) and abs(g[c + 1][otro] - g[c][otro] - paso) < .12 * paso + .6 and abs(g[c + 1]['v'] - g[c]['v'] - suma) < 1e-6:
                    c += 1
                tira = g[a:c + 1]
                if len(tira) >= 4 and paso > tira[0]['z'] and (abs(suma) >= 5 or suma and abs(suma) < 1):
                    ids = {id(o['l']) for o in tira}
                    if uno == 'y':
                        al_lado = sum(any(k not in ids and abs((p0 + p1) / 2 - (o['x0'] + o['x1']) / 2) < 2.5 and 2 < abs(y - o['y']) < 2.4 * o['z'] for y, p0, p1, k in otros) for o in tira)
                    else:
                        al_lado = sum(any(k not in ids and abs(y - o['y']) < .07 * o['z'] for y, p0, p1, k in otros) for o in tira)
                    if al_lado < .5 * len(tira):
                        for o in tira:
                            o['l']['eje'] = True
                a = c
    return


def _pareja(w):
    """¿Los números crecen (o bajan) siempre lo mismo, de a cinco o más, o de a menos de uno?"""
    d = w[1] - w[0]
    return (abs(d) >= 5 or d and abs(d) < 1) and all(abs(b - a - d) < 1e-6 for a, b in zip(w, w[1:]))


def _de_costado(bs):
    """Saca de los bloques los renglones que no van derechos, si son los menos, y los devuelve aparte: van al final."""
    de = {id(l) for b in bs for l in b['lines'] if l['dir'][0] <= .99}
    if not de or len(de) > .5 * sum(len(b['lines']) for b in bs):
        return []
    out = []
    for b in bs:
        v = [l for l in b['lines'] if id(l) in de]
        if v:
            out.append(dict(b, lines=v, costado=True))
            b['lines'] = [l for l in b['lines'] if id(l) not in de]
    return out


ROTULO_TABLA = re.compile(r'(?:Tabla|TABLA|Cuadro|CUADRO|Figura|FIGURA|Fig\.|Gráfico|GRÁFICO|Gráfica|Table|TABLE|Figure|FIGURE)\s?(?:\d{1,3}|[IVX]{1,5})(?:[.-]\d{1,2})?[.:]?')
MARCA_ITEM = re.compile(r'\(?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,5})[.)\]]-?|\[\d{1,3}\]')
LLAMADA = re.compile(r'\d{1,3}(?:\s?[,;–-]\s?\d{1,3})?|\*{1,3}')


def _vinetas_dibujadas(p):
    """Las viñetas que el PDF trae dibujadas (los que salen del navegador): [(x0, y0, x1, y1, signo)]."""
    v = getattr(p, 'edi_vin', None)
    if v is not None:
        return v
    v = []
    try:
        if len(p.read_contents() or b'') < 3e6:
            hor, ver = subrayado._horizontales(p)
            for d in p.get_cdrawings():
                r = d['rect']
                an, al = r[2] - r[0], r[3] - r[1]
                if 1.4 < an < 8.5 and 1.4 < al < 8.5 and .72 < an / al < 1.4 and not (      # la esquina de un cuadro, donde se cruzan dos rayas
                        any(h[1] - h[0] > 12 and h[0] - 1.2 < r[2] and h[1] + 1.2 > r[0] and r[1] - 1.2 < h[2] < r[3] + 1.2 for h in hor) or any(v[2] - v[1] > 9 and r[0] - 1.2 < v[0] < r[2] + 1.2 and v[1] - 1.2 < r[3] and v[2] + 1.2 > r[1] for v in ver)):
                    lleno, curvas = 'f' in (d.get('type') or '') and (d.get('fill') or (0,)) != (1.0, 1.0, 1.0), any(i[0] == 'c' for i in d['items'])
                    if lleno or 's' in (d.get('type') or ''):
                        v.append((r[0], r[1], r[2], r[3], ('•' if curvas else '▪') if lleno else ('○' if curvas else '□')))
                if len(v) > 400:                                 # un gráfico de puntos
                    v = []
                    break
    except Exception:
        v = []
    p.edi_vin = v
    return v


def _con_vinetas(p, bs):
    """Le pone la viñeta dibujada al renglón que tiene a la derecha."""
    vs = _vinetas_dibujadas(p)
    if not vs:
        return
    ls = [(l, sp[0]['bbox'][0], sp[0]['origin'][1], sp[0]['size'], sp) for b in bs for l in b['lines'] for sp in [[s for s in l['spans'] if s['text'].strip()]] if sp and l['dir'][0] > .99]
    for x0, y0, x1, y1, signo in vs:
        y = (y0 + y1) / 2
        c = [q for q in ls if -1 < q[1] - x1 < 3.2 * q[3] and .02 * q[3] < q[2] - y < .62 * q[3] and y1 - y0 < .75 * q[3]]
        if not c:
            continue
        l, lx, ly, z, sp = min(c, key=lambda q: q[1])
        if any(x1 > q[1] + 1 and q[4][-1]['bbox'][2] < x0 + 1 and abs(q[2] - ly) < .3 * z and x0 - q[4][-1]['bbox'][2] < 1.2 * z for q in ls) or sp[0]['text'].strip()[:1] in simbolos.VINETA:
            continue                                             # un punto en el medio de un renglón
        l['spans'].insert(0, dict(sp[0], text=signo + ' ', crudo=signo + ' ', flags=0, font='', sub=False, bbox=(x0, sp[0]['bbox'][1], x1, sp[0]['bbox'][3])))
        q = l['bbox']
        l['bbox'] = (min(x0, q[0]), q[1], q[2], q[3])
        l['tx'] = lx


def _levantadas(bs):
    """Las llamadas de nota que el PDF no marca como voladas: cifras más chicas que el resto del renglón y apoyadas más arriba."""
    for b in bs:
        for l in b['lines']:
            sp = [s for s in l['spans'] if s['text'].strip()]
            if len(sp) < 2 or l['dir'][0] < .99:
                continue
            m = max(sp, key=lambda s: len(s['text'].strip()))
            for s in sp:
                if s is not m and not s['flags'] & 1 and s['size'] < .8 * m['size'] and LLAMADA.fullmatch(s['text'].strip()) and .1 * m['size'] < m['origin'][1] - s['origin'][1] < .8 * m['size']:
                    s['flags'] |= 1


def _pegar(bs):
    """El PDF guarda cada pedazo de un renglón por su lado cuando cambia la altura o la sangría, y a veces en otro orden. Acá se pegan a su
    renglón las llamadas de nota (chicas y levantadas) y los números, las letras y las viñetas de las listas."""
    ls = []
    for b in bs:
        for l in b['lines']:
            sp = [s for s in l['spans'] if s['text'].strip()] if not l.get('eje') else ()
            if sp:
                m = max(sp, key=lambda s: len(s['text'].strip()))
                u = [s['bbox'] for s in sp]
                ls.append(dict(l=l, b=b, t=''.join(s['text'] for s in sp).strip(), z=m['size'], y=m['origin'][1], x0=min(q[0] for q in u), x1=max(q[2] for q in u),
                               arr=min(q[1] for q in u), aba=max(q[3] for q in u), v=True))
    filas = collections.defaultdict(list)
    for o in ls:
        for k in {int(o['y'] // 20), int((o['y'] - 9) // 20), int((o['y'] + 9) // 20)}:
            filas[k].append(o)
    cerca = lambda o: {id(x): x for k in (int(o['y'] // 20), int((o['y'] - 9) // 20), int((o['y'] + 9) // 20)) for x in filas[k] if x['v'] and x is not o}.values()

    def sumar(a, o, antes=False):                                # los tramos de «o» pasan al renglón «a»
        sa, so = [s for s in a['l']['spans']], [s for s in o['l']['spans']]
        if antes:
            so[-1]['text'] = so[-1]['text'].rstrip() + ' '
        a['l']['spans'] = so + sa if antes else sa + so
        a['x0'], a['x1'] = min(a['x0'], o['x0']), max(a['x1'], o['x1'])
        q = a['l']['bbox']
        a['l']['bbox'] = (a['x0'], q[1], a['x1'], q[3])
        o['v'] = False
        o['b']['lines'] = [l for l in o['b']['lines'] if l is not o['l']]

    for o in [o for o in ls if LLAMADA.fullmatch(o['t'])]:       # las llamadas de nota
        if not o['v']:
            continue
        v = [x for x in cerca(o) if o['z'] < .8 * x['z'] and .17 * x['z'] < x['y'] - o['y'] < .8 * x['z'] and len(x['t']) > 1]
        izq = [x for x in v if -.3 * x['z'] < o['x0'] - x['x1'] < .45 * x['z'] and re.search(r'[\w.,;:)»”"\'’?!…%]$', x['t'])]
        der = [x for x in v if -.1 * x['z'] < x['x0'] - o['x1'] < 1.3 * x['z']]
        if not izq and not der:
            continue
        for s in o['l']['spans']:
            s['text'] = re.sub(r'[\d*]', lambda m: notas.propio(m.group()), s['text'].strip())
            s['crudo'] = s['text']
        if izq:
            a = min(izq, key=lambda x: abs(o['x0'] - x['x1']))
            a['l']['spans'][-1]['text'] = a['l']['spans'][-1]['text'].rstrip()
            sumar(a, o)
            sigue = [x for x in cerca(a) if abs(x['y'] - a['y']) < .12 * a['z'] and abs(x['z'] - a['z']) < .1 * a['z'] and -.3 * a['z'] < x['x0'] - a['x1'] < .9 * a['z']]
            if sigue:                                            # y lo que queda del renglón
                r = min(sigue, key=lambda x: x['x0'])
                if r['l']['spans'] and not r['l']['spans'][0]['text'].startswith(' ') and r['x0'] - a['x1'] > .12 * a['z'] and not re.match(r'[.,;:)»”]', r['t']):
                    r['l']['spans'][0]['text'] = ' ' + r['l']['spans'][0]['text']
                a['t'] += r['t']
                sumar(a, r)
        else:
            sumar(min(der, key=lambda x: x['x0']), o, True)
    for o in ls:                                                 # los números, las letras y las viñetas de una lista
        if not o['v'] or len(o['t']) > 7:
            continue
        t = ''.join(simbolos.traducir(s['text'], s['font'], True) for s in o['l']['spans']).strip()
        if not (MARCA_ITEM.fullmatch(t) or t in tuple(simbolos.VINETA) or t in ('-', '–', '—', '·', '*')):
            continue
        der = [x for x in cerca(o) if abs(x['y'] - o['y']) < .3 * x['z'] and -1 < x['x0'] - o['x1'] < 4 * x['z'] and len(x['t']) > 1]
        izq = [x for x in cerca(o) if abs(x['y'] - o['y']) < .3 * x['z'] and -1 < o['x0'] - x['x1'] < .5 * x['z']]
        if der and not izq:
            r = min(der, key=lambda x: x['x0'])
            r['l']['tx'] = r['x0']
            sumar(r, o, True)
    for a in sorted((o for o in ls if o['v']), key=lambda o: o['x0']):       # y los pedazos de un mismo renglón que se tocan («enferme-» + «dad»)
        while a['v']:
            sigue = [x for x in cerca(a) if x['x0'] > a['x0'] and abs(x['y'] - a['y']) < .15 * max(a['z'], x['z']) and -.5 * a['z'] < x['x0'] - a['x1'] < (1.5 if x['b'] is a['b'] else 2.6 if ROTULO_TABLA.fullmatch(a['t']) else .6) * max(a['z'], x['z'])
                     and .72 < (x['aba'] - x['arr']) / max(1, a['aba'] - a['arr']) < 1.4]
            if not sigue:
                break
            r = min(sigue, key=lambda x: x['x0'])
            if r['x0'] - a['x1'] > .12 * a['z'] and not r['l']['spans'][0]['text'].startswith(' ') and not a['l']['spans'][-1]['text'].endswith(' '):
                r['l']['spans'][0]['text'] = ' ' + r['l']['spans'][0]['text']
            a['t'] = (a['t'] + (' ' if r['x0'] - a['x1'] > .12 * a['z'] else '') + r['t'])[-60:]
            sumar(a, r)
    vivos = [o for o in ls if o['v']]                            # un renglón justificado, con las palabras muy separadas: la que sigue no abre una columna
    abre = collections.Counter(round(o['x0']) for o in vivos)
    for a in sorted(vivos, key=lambda o: o['x0']):
        while a['v'] and re.search(r'[a-záéíóúñ,;]$', a['t']):
            sigue = [x for x in cerca(a) if x['x0'] > a['x0'] and abs(x['y'] - a['y']) < .06 * a['z'] and abs(x['z'] - a['z']) < .05 * a['z'] and 0 < x['x0'] - a['x1'] < 2.2 * a['z'] and re.match(r'[a-záéíóúñ]', x['t'])
                     and sum(abre[round(x['x0']) + i] for i in (-1, 0, 1)) < 3]
            if not sigue:
                break
            r = min(sigue, key=lambda x: x['x0'])
            if not r['l']['spans'][0]['text'].startswith(' ') and not a['l']['spans'][-1]['text'].endswith(' '):
                r['l']['spans'][0]['text'] = ' ' + r['l']['spans'][0]['text']
            a['t'] = (a['t'] + ' ' + r['t'])[-60:]
            sumar(a, r)


def _separar_vinetas(bs):
    """La viñeta que el PDF guarda pegada a la primera palabra («►Proceso»): queda aparte, con su espacio y sin la negrita ni el subrayado
    del texto que la sigue."""
    for b in bs:
        for l in b['lines']:
            i = next((i for i, s in enumerate(l['spans']) if s['text'].strip()), None)
            if i is None or l.get('form'):
                continue
            s = l['spans'][i]
            t = s['text'] if 'crudo' in s else simbolos.traducir(s['text'], s['font'], True)
            u = t.strip()
            if not u or u[0] not in simbolos.VINETA:
                continue
            suelta = dict(s, text=u[0] + ' ', crudo=u[0] + ' ', flags=0, char_flags=0, font='', sub=False)
            if len(u) > 1:
                q = s['bbox']
                an = (q[2] - q[0]) / max(1, len(t.rstrip()))
                suelta['bbox'] = (q[0], q[1], q[0] + an, q[3])
                r = t.lstrip()[1:].lstrip()
                l['spans'][i:i + 1] = [suelta, dict(s, text=r, crudo=r)]
            elif any(x['text'].strip() for x in l['spans'][i + 1:]):
                l['spans'][i] = suelta


def _mismo_renglon(bs):
    """Los editores de fórmulas guardan cada pedazo por su lado y en cualquier orden: los que están uno al lado del otro en la misma
    línea se juntan, de izquierda a derecha."""
    v = []
    for ib, b in enumerate(bs):
        for l in b['lines']:
            if l['viva'] and l['dir'][0] > .9:
                q = l['bbox']
                al = max([s['size'] for s in l['spans'] if s['text'].strip()], default=8.0)
                v.append([l, (q[1] + q[3]) / 2, al, sum(len(s['text'].strip()) for s in l['spans'])])
    quien = list(range(len(v)))

    def raiz(i):
        while quien[i] != i:
            i = quien[i]
        return i
    orden = sorted(range(len(v)), key=lambda i: v[i][1])
    for n, i in enumerate(orden):
        a, ya, ala, ca = v[i]
        for j in orden[n + 1:]:
            b, yb, alb, cb = v[j]
            al = max(ala, alb)
            if yb - ya > .7 * al:
                break
            if min(ca, cb) > 25 and not (a.get('form') or b.get('form')) or abs(ya - yb) > (.62 if a.get('form') or b.get('form') else .25) * al or min(ala, alb) < .6 * al:
                continue
            hueco = max(a['bbox'][0], b['bbox'][0]) - min(a['bbox'][2], b['bbox'][2])
            if a.get('form') != b.get('form') and hueco <= -.6 * al:
                fo, o = (a, b) if a.get('form') else (b, a)      # en un hueco del renglón: «su amplitud es de [π/2] radianes»
                x0, x1 = fo['bbox'][0], fo['bbox'][2]
                if o['bbox'][0] < x0 + 1 and o['bbox'][2] > x1 - 1 and not any(
                        s['text'].strip() and min(s['bbox'][0] + (s['bbox'][2] - s['bbox'][0]) * len(s['text'].rstrip()) / max(1, len(s['text'])), x1) - max(s['bbox'][0], x0) > .3 * al for s in o['spans']):
                    hueco = 0
            tope = 2.2
            if not (a.get('form') or b.get('form')):             # texto con texto: bien pegados, y nunca con la viñeta de la columna de al lado
                iz, de = (a, b) if a['bbox'][0] <= b['bbox'][0] else (b, a)
                letras = lambda l: ''.join(simbolos.traducir(s['text'], s['font'], True) for s in l['spans']).strip()
                if letras(de)[:1] in tuple(simbolos.VINETA):
                    continue
                tope = 3.0 if letras(iz) in tuple(simbolos.VINETA) else 1.1
            if -.6 * al < hueco < tope * al:
                x, y = raiz(i), raiz(j)
                quien[max(x, y)] = min(x, y)
    grupos = collections.defaultdict(list)
    for i in range(len(v)):
        grupos[raiz(i)].append(i)
    for g in grupos.values():
        ls = [v[i][0] for i in sorted(g)]
        sp = [s for l in ls for s in l['spans']]
        salta = any(b['bbox'][0] < a['bbox'][0] - .5 * a['size'] for a, b in zip(sp, sp[1:]))
        if len(ls) == 1 and not salta:
            continue
        sp.sort(key=lambda s: s['bbox'][0])
        for a, b in zip(sp, sp[1:]):
            if b['bbox'][0] - a['bbox'][2] > .16 * a['size'] and not a['text'].endswith(' ') and not b['text'].startswith(' '):
                a['text'] += ' '
        l = next((l for l in ls if not l.get('form')), ls[0])
        l['spans'] = sp
        q = [x['bbox'] for x in ls]
        l['bbox'] = (min(x[0] for x in q), l['bbox'][1], max(x[2] for x in q), l['bbox'][3])
        for o in ls:
            if o is not l:
                o['viva'] = False
    for b in bs:                                                 # las cuentas de un mismo bloque, de arriba abajo
        solas = [i for i, l in enumerate(b['lines']) if l['viva'] and l.get('form')]
        for i, l in zip(solas, sorted((b['lines'][i] for i in solas), key=lambda l: l['bbox'][1])):
            b['lines'][i] = l
    solos = [bool(v) and all(l.get('form') for l in v) for b in bs for v in [[l for l in b['lines'] if l['viva']]]]
    i = 0
    while i < len(bs):                                           # y las de bloques seguidos, también
        j = i
        while j < len(bs) and solos[j]:
            j += 1
        if j - i > 1:
            bs[i:j] = sorted(bs[i:j], key=lambda b: min(l['bbox'][1] for l in b['lines'] if l['viva']))
        i = max(j, i + 1)


def _dict_sin(p, cajas, ocultas=()):
    """Como _dict, sin las letras que caen dentro de las fórmulas: en el lugar de cada una va su carácter (formulas.CERO + número).
    cajas: [(x0, y0, x1, y1, altura del renglón, tamaño de la letra)]; ocultas: letras que están en el PDF y no se ven."""
    M, subs = p.rotation_matrix, _subrayas(p)
    bs = [b for b in p.get_text('rawdict', flags=FLAGS | pymupdf.TEXT_PRESERVE_LIGATURES)['blocks'] if b['type'] == 0]
    primera = {}
    for ib, b in enumerate(bs):
        for il, l in enumerate(b['lines']):
            sp = []
            for s in l['spans']:
                tramo, antes = None, None
                for c in s['chars']:
                    if _falso(antes, c, antes['bbox'][2] if antes else 0, s['size']) and antes['c'] in 'filf\ufb00\ufb01\ufb02\ufb03\ufb04':
                        continue
                    antes = c
                    q = pymupdf.Rect(c['bbox']) * M
                    if (round(q.x0, 1), round(q.y0, 1), c['c']) in ocultas:
                        tramo = None
                        continue
                    an = simbolos.ancho(c['c'], s['font']) * s['size']
                    x, y = (q.x0 + (q.x0 + an if an else q.x1)) / 2, (q.y0 + q.y1) / 2
                    n = next((i for i, k in enumerate(cajas) if k[0] - .6 < x < k[2] + .6 and k[1] - 1 < y < k[3] + 1), None)
                    if n is None and simbolos.es_trozo(c['c'], s['font']):   # los pedazos de un paréntesis alto quedan justo en el borde
                        n = next((i for i, k in enumerate(cajas) if k[0] - .8 * s['size'] < x < k[2] + .8 * s['size'] and k[1] - .6 * s['size'] < y < k[3] + .6 * s['size']), None)
                    if n is not None:
                        primera.setdefault(n, (ib, il))
                        tramo = None
                        continue
                    su = bool(subs) and (subrayado.toca(c, s['size'], subs) if c['c'].strip() else bool(tramo and tramo.get('sub')))
                    if tramo is None or tramo['text'][-1:].isspace() and not c['c'].isspace() or c['c'].isalnum() and su != tramo.get('sub') and not tramo['text'][-1:].isalnum():
                        tramo = {k: v for k, v in s.items() if k != 'chars'}
                        tramo.update(text='', bbox=list(c['bbox']), sub=su)
                        sp.append(tramo)
                    tramo['text'] += c['c']
                    t = tramo['bbox']
                    t[0], t[1], t[2], t[3] = min(t[0], c['bbox'][0]), min(t[1], c['bbox'][1]), max(t[2], c['bbox'][2]), max(t[3], c['bbox'][3])
            l['spans'] = sp
            v = [s['bbox'] for s in sp if s['text'].strip()]
            if v:
                l['bbox'] = (min(x[0] for x in v), min(x[1] for x in v), max(x[2] for x in v), max(x[3] for x in v))
            l['viva'] = bool(v)
    if not p.rotation:
        _con_vinetas(p, bs)
        _levantadas(bs)
    for n, (x0, y0, x1, y1, yc, al) in enumerate(cajas):
        c = dict(text=' ' + chr(formulas.CERO + n) + ' ', font='', size=al, flags=0, bbox=[x0, yc - al / 2, x1, yc + al / 2])
        nueva = dict(spans=[c], dir=(1.0, 0.0), bbox=(x0, yc - .6 * al, x1, yc + .6 * al), viva=True, form=True)
        if n in primera:
            ib, il = primera[n]
            bs[ib]['lines'].insert(il, nueva)
            primera = {k: (a, e + (a == ib and e >= il)) for k, (a, e) in primera.items()}
        else:
            i = sum(b['bbox'][3] < yc for b in bs)
            bs.insert(i, dict(type=0, bbox=(x0, y0, x1, y1), lines=[nueva]))
            primera = {k: (a + (a >= i), e) for k, (a, e) in primera.items()}
    _mismo_renglon(bs)
    for b in bs:
        b['lines'] = [l for l in b['lines'] if l['viva']]
    _separar_vinetas(bs)
    return [b for b in bs if b['lines']]


SUBE = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')


def _spans(sp):
    """Texto de un renglón digital. Las cifras voladas (llamadas de nota, potencias) quedan marcadas para no confundirse con
    la palabra a la que van pegadas. Las letras de símbolos (viñetas, griegas) salen con su signo."""
    for s in sp:
        if 'crudo' not in s:
            s['crudo'] = s['text']
            s['text'] = simbolos.traducir(s['text'], s['font'], not any(x['text'].strip() for x in sp[:sp.index(s)]))
    for a, b in zip(sp, sp[1:]):                                 # «π radianes»: el espacio no está guardado, pero se ve
        if 'ymbol' in a['font'] and a['text'][-1:].strip() and b['text'][:1].isalpha() and 'ymbol' not in b['font'] and a.get('bbox') and all(simbolos.ancho(c, a['font']) for c in a['crudo']):
            n = sum(simbolos.ancho(c, a['font']) for c in a['crudo']) * a['size']
            if b['bbox'][0] - a['bbox'][0] - n > .17 * a['size']:
                a['text'] += ' '
    for a, b in zip(sp, sp[1:]):                                 # un subíndice: «X₁», «H₀», «CO₂»
        if re.fullmatch(r'\d{1,2}\s*', b['text']) and not b['flags'] & 1 and re.search(r'[^\W\d_)\]]$|[)\]]$', a['text']) and b['size'] <= .82 * a['size'] and a.get('origin') and b.get('origin') and -.03 * a['size'] <= b['origin'][1] - a['origin'][1] < .5 * a['size']:
            b['text'] = b['text'].translate(SUBE)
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
        if s['flags'] & 1 and s['size'] < .93 * cuerpo and re.fullmatch(r'\s*[-−–]\s?\d{1,2}\s*', t) and i and re.search(r'[\w)\]]$', out[-1]):
            t = re.sub(r'[-−–]\s?', '⁻', t.strip()).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))      # «x⁻¹»
        elif s['flags'] & 1 and s['size'] < .93 * cuerpo and re.fullmatch(r'\s*0\d\s*', t):
            t = t.translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))       # «n⁰⁵ 9 y 10»: no es una llamada de nota
        elif s['flags'] & 1 and s['size'] < .93 * cuerpo and not (sigue.isalpha() and not t.endswith(' ') and (sigue.islower() or ''.join(out)[-1:].isalpha())) and re.fullmatch(r'\s*(?:\d{1,3}|\*{1,3})(?:\s?[,;–-]\s?\d{1,3})*\s*', t):
            t = re.sub(r'[\d*]', lambda m: notas.propio(m.group()), t)
        out.append(t)
    return ''.join(out)


CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]')
JI = re.compile(r'\ufffd(?=(?:²|2)\s*(?:=|\(|[<>]))')            # «�² = 6,95»: ji cuadrado
VINETA_MALA = re.compile(r'^(?:\ufffd{1,2}(?:\s+(?=\S)|(?=[A-ZÁÉÍÓÚÑ¿¡«"“(]))|[λνυϖ]\s*(?=[A-ZÁÉÍÓÚÑ¿¡«"“(][a-záéíóúñA-ZÁÉÍÓÚÑ])|[§Øüø]\s+(?=[^\W\d]{2}))')   # un dibujo sin nombre al empezar el renglón: una viñeta


PUNTO_LISTA = re.compile(r'^[·∙⋅‧▸‣▹▶▷◦♦➤➣✔✘⁃]\s*(?=\S)')
ITEM = re.compile(rf'^(?:[{simbolos.VINETA}\-–—−·*]|\(?(?:\d{{1,3}}|[a-zA-Z]|[ivxIVX]{{1,5}})[.)\]]-?)\s+(?=\S)')


def bloques(p, nuestra, unir=True, cajas=None, ocultas=(), bs=None):
    """Bloques de la página, cada uno con sus renglones: [{'t', 'x0', 'y0', 'x1', 'y1', 'c' (cuerpo), 'n' (negrita)}].
    En nuestros escaneos mejorados se usa solo la capa que pusimos (la última): el original puede traer otra vieja."""
    out = []
    if bs is None:
        bs = _dict_sin(p, cajas, ocultas) if cajas or ocultas else _dict(p)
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
    estrellas = collections.Counter(t[0] for b in bs for l in b['lines'] for t in [''.join(s['text'] for s in l['spans']).strip()] if len(t) > 1 and t[0] in '⋆∗✱✳✴❋٭') if not nuestra else {}
    estrellas = {c for c, n in estrellas.items() if n > 1}        # una sola es una llamada («∗ Autor para correspondencia»); dos o más, una lista
    for b in bs:
        ren = []
        for l in b['lines']:
            if (round(l['dir'][0]), round(l['dir'][1])) != sentido:
                continue
            sp = [s for s in l['spans'] if solo(s) and s['text']]
            t = _limpio(_spans(sp) if not nuestra else ''.join(s['text'] for s in sp))
            if SUELTO.search(t) and not nuestra:
                t = _acentos(t)
            if not t or t.startswith(CABECERAS_NUESTRAS):
                continue
            n = sum(len(s['text']) for s in sp) or 1
            x0, y0, x1, y1 = l['bbox']
            if sentido == (0, -1):                       # escrita de abajo hacia arriba
                x0, y0, x1, y1 = p.rect.height - y1, x0, p.rect.height - y0, x1
            elif sentido == (0, 1):
                x0, y0, x1, y1 = y0, p.rect.width - x1, y1, p.rect.width - x0
            t = JI.sub('χ', VINETA_MALA.sub('• ', CONTROL.sub('\ufffd', t)))
            if not nuestra:                               # el punto de las listas de Word, que es grande aunque la letra diga «·», y otros dibujos
                t = PUNTO_LISTA.sub('• ', t)
                if t[0] in estrellas:
                    t = '• ' + t[1:].lstrip()
            r = dict(t=t, x0=x0, y0=y0, x1=x1, y1=y1, c=sum(s['size'] * len(s['text'].strip()) for s in sp) / max(1, sum(len(s['text'].strip()) for s in sp)),
                     it=cursiva.de_tramos(sp) if not nuestra else [], mat=0 if nuestra else simbolos.formulas(sp),
                     n=sum(len(s['text']) for s in sp if cursiva.es_negrita(s)) > .7 * n)
            r['su'] = subrayado.cuanto(r['it'])
            r['fu'] = re.split(r'[-,]', max(sp, key=lambda s: len(s['text']))['font'].split('+')[-1])[0]
            if not nuestra and sentido == (1, 0) and ITEM.match(t):      # dónde empieza el texto de un ítem, después de su marca
                v = [s for s in sp if s['text'].strip()]
                m = ITEM.match(t).group().strip()
                if len(v) > 1 and len(v[0]['text'].strip()) <= len(m) + 1:
                    r['tx'] = v[1]['bbox'][0]
            if l.get('celda'):
                r['celda'] = l['celda']
            if l.get('eje'):                              # un número del eje de un gráfico: no va al texto
                r['eje'] = True
                out.append([r])
                continue
            if len(t) > 3:                                # el mismo renglón impreso dos veces (sombras y negritas simuladas)
                q = (t, round(x0 / 3), round(y0 / 3))
                if any((t, q[1] + i, q[2] + j) in vistos for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    continue
                vistos.add(q)
            if ren and unir:                              # el mismo renglón partido por un espacio grande
                a = ren[-1]
                sol = min(a['y1'], r['y1']) - max(a['y0'], r['y0'])
                if sol > .6 * min(a['y1'] - a['y0'], r['y1'] - r['y0']) and r['x0'] >= a['x1'] - 2 and a.get('celda') == r.get('celda'):
                    if re.fullmatch(r'\d{1,3}', t) and r['c'] < .8 * a['c'] and r['y1'] < a['y1'] - .12 * (a['y1'] - a['y0']) and r['x0'] < a['x1'] + .25 * a['c'] and re.search(r'[^\W\d]\W*$', a['t']):
                        a['t'] += notas.propio(t)            # la llamada de nota quedó como un renglón aparte
                        a['x1'] = r['x1']
                        continue
                    a['n'] = a['n'] * len(a['t']) + r['n'] * len(t) > .7 * (len(a['t']) + len(t))
                    a['t'] += ('' if notas.VOLADA.match(t) else ' ') + t
                    a['it'], a['mat'] = a['it'] + r['it'], a['mat'] + r['mat']
                    a['su'] = subrayado.cuanto(a['it'])
                    a['x1'], a['y0'], a['y1'] = r['x1'], min(a['y0'], r['y0']), max(a['y1'], r['y1'])
                    continue
            ren.append(r)
        if ren:
            out.append(ren)
    return out


def _de_borde(d):
    """Lo que se repite arriba o abajo de muchas hojas (encabezados y pies), pedazo por pedazo: no es parte de ninguna tabla."""
    if len(d) < 4:
        return frozenset()
    c = collections.Counter()
    for p in d:
        alto, v = p.rect.height, set()
        for b in p.get_text('dict', flags=FLAGS)['blocks']:
            for l in b.get('lines', ()):
                if l['bbox'][3] < .16 * alto or l['bbox'][1] > .86 * alto:
                    k = _norma(''.join(s['text'] for s in l['spans']))
                    if len(k) >= 3:
                        v.add(k)
        c.update(v)
    piso = max(3, .06 * len(d))
    return frozenset(k for k, n in c.items() if n >= piso)


TIRA = re.compile(r'(?<=\S)[ \t\u00a0]{4,}(?=\S)')


def _trozos(p, bs):
    """Un renglón que separa sus partes con una tira de espacios («Universidad        Facultad») queda en un renglón por parte."""
    if not any(TIRA.search(s['text']) for b in bs for l in b['lines'] for s in l['spans']):
        return bs
    letras = [(c['origin'][1], c['bbox'], c['c']) for b in p.get_text('rawdict', flags=FLAGS)['blocks'] for l in b.get('lines', ()) for s in l['spans'] for c in s['chars']]
    out = []
    for b in bs:
        ls = []
        for l in b['lines']:
            grupos = [[]]
            for s in l['spans']:
                if not TIRA.search(s['text']) or l['dir'][0] < .99:
                    grupos[-1].append(s)
                    continue
                q, y, z = s['bbox'], s['origin'][1], s['size']
                cs = sorted(((k, t) for o, k, t in letras if abs(o - y) < .6 and q[0] - .6 <= (k[0] + k[2]) / 2 <= q[2] + .6), key=lambda c: c[0][0])
                if re.sub(r'\s+', '', ''.join(t for _, t in cs)) != re.sub(r'\s+', '', s['text']):
                    grupos[-1].append(s)
                    continue
                act, ult = [], None
                for k, t in cs + [(None, None)]:
                    if t is not None and not t.strip():
                        act.append((k, t))
                        continue
                    if t is None or ult is not None and k[0] - ult[2] > 2.5 * z:
                        v = [x for x in act if x[1].strip()]
                        if v:
                            grupos[-1].append(dict(s, text=''.join(x[1] for x in act).strip(), bbox=(v[0][0][0], q[1], v[-1][0][2], q[3])))
                        if t is not None:
                            grupos.append([])
                        act = []
                    if t is not None:
                        act.append((k, t))
                        ult = k
            if len(grupos) == 1:
                ls.append(l)
                continue
            for g in grupos:
                v = [s['bbox'] for s in g if s['text'].strip()]
                if v:
                    ls.append(dict(l, spans=g, bbox=(min(k[0] for k in v), min(k[1] for k in v), max(k[2] for k in v), max(k[3] for k in v))))
        out.append(dict(b, lines=ls))
    return out


def _juntar_celda(ps):
    """Una celda es angosta y va al medio o con cortes raros: lo que sigue la oración de arriba es el mismo párrafo."""
    out = []
    for q in ps:
        a = out[-1] if out else None
        if a and not INCISO.match(q['t']) and not re.match(rf'^[{simbolos.VINETA}\-–—−]', q['t']) and (
                re.match(r'^[a-záéíóúüñ(,;)]', q['t']) and not re.search(r'[.:;!?]$', a['t']) or _cuelga(a['t']) or re.search(r'(?:^|\s)[A-ZÁÉÍÓÚÑ]\.$', a['t'])):
            a.update(t=_unir(a['t'], q['t'], [0, 0]), it=list(a['it']) + list(q['it']), rs=a['rs'] + q['rs'], ult=q['ult'], n=a['n'] and q['n'], ren=a['ren'] + q['ren'])
            continue
        out.append(q)
    return out


def _cajas(p):
    return tablas.recuadros(*subrayado._horizontales(p)) if len(p.read_contents() or b'') < 3e6 else []


ROTULO_DE_CUADRO = re.compile(r'^\W*(?:tabla|cuadro|table|figura|gráfico|esquema)\s*(?:n\s*[°ºo.]*\s*)?[\dIVXLC]+\b', re.I)


def _con_tablas(p, base, repetidas=frozenset(), hoja=None):
    """Saca de la página los cuadros y las columnas y deja en su lugar un carácter por cada uno: (bloques, [tabla]). «hoja»: en un escaneo,
    dict(hor, ver, subs, alto, celda) con las rayas medidas en la imagen y cómo se arma una celda (ver «cuadros_de_escaneo»)."""
    tabs = []
    if hoja:
        hor, ver, subs, alto = hoja['hor'], hoja['ver'], hoja['subs'], hoja['alto']
    else:
        if p.rotation or not base:
            return base, []
        hor, ver = subrayado._horizontales(p) if len(p.read_contents() or b'') < 3e6 else ([], [])
        base, subs, alto = _trozos(p, base), _subrayas(p), p.rect.height
    fijas = set()                                                # encabezados, pies y números de página
    for b in base:
        for l in b['lines']:
            if l['bbox'][3] < .16 * alto or l['bbox'][1] > .86 * alto:
                t = ''.join(s['text'] for s in l['spans']).strip()
                if _norma(t) in repetidas or repetidas and _de_hoja(t) is not None:
                    fijas.add(id(l))
    def por_altura(ls):                                          # adentro de una celda, de arriba abajo: el PDF a veces los guarda en otro orden
        out = []
        for l in sorted(ls, key=lambda l: l['spans'][0]['origin'][1]):
            y, z = l['spans'][0]['origin'][1], l['spans'][0]['size']
            if out and abs(out[-1][0]['spans'][0]['origin'][1] - y) < .35 * z:
                out[-1].append(l)
            else:
                out.append([l])
        return [l for f in out for l in sorted(f, key=lambda l: l['bbox'][0])]
    arma = hoja['celda'] if hoja else lambda ls: parrafos(_doble(bloques(p, False, bs=[dict(type=0, lines=ls)])), 10.0)[0]
    def armar_celda(ls, lim=None, paso=None):
        if not ls:
            return []
        ls = por_altura(ls)
        return _juntar_celda([q for g in (tablas.por_items(ls, lim, paso) if lim else [ls]) for q in arma(g)])

    def negra(ps):
        v = [int(c) for q in ps for w, c, _ in q.get('it') or () if cursiva.nuc(w)]
        return bool(v) and all(c & 4 for c in v)

    def poner(tipo, caja, filas, fuera, **mas):
        if hoja and tipo != 'puntas' and len(filas) > 5:
            filas = tablas.juntar_rotas(filas)
        lim, paso = tablas.medidas(filas, caja[2], mas.pop('bordes', None)) if tipo == 'cuadro' else (None, None)
        celdas = [[armar_celda(c, lim[j], paso) if lim else armar_celda(c) for j, c in enumerate(f)] for f in filas]
        if hoja and tipo == 'cuadro' and len(celdas) > 2 and not mas.get('titulo'):      # «CARACTERÍSTICAS | VALORES | INDICADORES»: todo en mayúsculas, y lo de abajo no
            mayus = lambda f: [x for x in (''.join(q['t'] for q in c) for c in f) if re.search(rf'[{LET}]{{3}}', x)]
            mas['titulo'] = len(mayus(celdas[0])) >= 2 and all(x.isupper() for x in mayus(celdas[0])) and not any(x.isupper() and len(x) > 4 for f in celdas[1:4] for x in mayus(f))
        mas['titulo'] = mas.get('titulo') or tipo != 'puntas' and len(celdas) > (1 if tipo == 'cuadro' else 2) and all(negra(c) for c in celdas[0] if c) and sum(bool(c) for c in celdas[0]) >= max(2, .6 * len(celdas[0])) and not all(
            negra(c) for f in celdas[1:3] for c in f if c)
        if hoja and not mas['titulo'] and tipo != 'puntas' and len(celdas) > 2 and len(celdas[0]) > 2:      # «Categorías | Códigos | Frecuencias», y abajo números
            dice = lambda c: ' '.join(q['t'] for q in c).strip()
            suman = [n for n in range(len(celdas[0])) if celdas[0][n] and not re.search(r'\d', dice(celdas[0][n])) and sum(tablas._cifra(dice(f[n])) for f in celdas[1:]) >= .6 * (len(celdas) - 1)]
            mas['titulo'] = len(suman) >= 2 and len(suman) >= sum(bool(c) for c in celdas[0]) - 2
        if hoja and tipo == 'cuadro' and len(celdas) > 2:
            tablas.numeros_al_margen(celdas)
        if hoja and tipo == 'cuadro' and len(celdas) > 3:       # «19.», «20.», «», «22.»: el que falta se sabe cuál es
            for k, t in tablas.completar_numeros([' '.join(q['t'] for q in f[0]) for f in celdas]).items():
                otro = next(q for f in celdas for q in f[0])
                celdas[k][0] = [dict(otro, t=t, it=[(t, 0, True)], rs=[])]
        tabs.append(dict(tipo=tipo, caja=caja, filas=celdas, **mas))
        return _poner_tabla(base, len(tabs) - 1, caja, fuera)

    dibujados = tablas.con_lineas(hor, ver, subs)
    if hoja:                                                     # el borde de una franja sombreada no hace un cuadro aparte del resto de sus rayas
        siguen = lambda cu: sum(abs(h[0] - cu.caja[0]) < 6 and abs(h[1] - cu.caja[2]) < 6 and not cu.caja[1] - 3 < h[2] < cu.caja[3] + 3 for h in hor)
        dibujados = [cu for cu in dibujados if not (cu.ny < 3 and siguen(cu) >= 2) and not hoja['es_foto'](cu.caja)]
    else:
        _cortar_en_rayas(p, base, dibujados)
    for t in tablas.de_reglas(hor, subs, base, [cu.caja for cu in dibujados], 1.2 * hoja['z'] if hoja else 0):
        base = poner('cuadro', t['caja'], _filas_torcidas(t['filas']) if hoja else t['filas'], t['fuera'], titulo=t['titulo'])
    for cu in dibujados:
        dentro = {k: [(l, q) for l, q in v if id(l) not in fijas] for k, v in tablas.repartir(base, cu).items() if k is not None}
        ifi, sin_rayas = sorted({i for i, _ in dentro if dentro[i, _]}), False
        if len({j for _, j in dentro}) == 1 and len(ifi) > 1:    # sin rayas verticales: las columnas son los blancos
            cortes = tablas.por_blancos([[q for (k, _), v in dentro.items() if k == i for _, q in v] for i in ifi])
            if cortes:
                otro = collections.defaultdict(list)
                for (i, _), v in dentro.items():
                    for l, q in v:
                        otro[i, sum(x < (q['bbox'][0] + q['bbox'][2]) / 2 for x in cortes)].append((l, q))
                dentro, sin_rayas = dict(otro), True
        txt = collections.defaultdict(str)
        for k, v in dentro.items():
            txt[k] = ' '.join(s['text'] for _, l in v for s in l['spans']).strip()
        ifi = sorted({i for (i, _), t in txt.items() if t})
        nc = max((j for _, j in txt), default=0) + 1
        if not ifi:
            continue
        caja = cu.caja
        prim = [(j, txt[ifi[0], j]) for j in range(nc) if txt.get((ifi[0], j))]
        if len(ifi) > 2 and nc > 1 and len(prim) == 1 and ROTULO_DE_CUADRO.match(prim[0][1]) and len(prim[0][1]) < 300:      # «Tabla 1. …», adentro del cuadro, en una fila de punta a punta
            rot = [l for (i, _), v in dentro.items() if i == ifi[0] for l, _ in v]
            abajo = max(l['bbox'][3] for l in rot)
            if all(l['bbox'][1] > abajo - 3 for (i, _), v in dentro.items() if i != ifi[0] for l, _ in v):
                caja = (caja[0], abajo, caja[2], caja[3])
                dentro = {k: v for k, v in dentro.items() if k[0] != ifi[0]}
                txt = collections.defaultdict(str, {k: v for k, v in txt.items() if k[0] != ifi[0]})
                ifi = ifi[1:]
        grupos = tablas.compactar([[txt[i, j] if (i, j) in txt else '' for j in range(nc)] for i in ifi])
        celda = lambda i, g: [q for j in g for _, q in dentro.get((i, j), ())]
        llenas = sum(bool(celda(i, g)) for i in ifi for g in grupos)
        largas = max(sum(len(txt.get((i, j), '')) for j in g) for i in ifi for g in grupos)
        adentro = any(tablas.CARACTER.search(t) for t in txt.values())
        if llenas < 2:                                           # un recuadro con un texto
            continue
        # el marco de media hoja de un cuestionario, con «Subtotal | Continúa atrás» abajo: casi todo está en una celda, que ocupa su fila entera
        marco = bool(hoja) and llenas <= 4 and largas > 400 and largas > .8 * sum(map(len, txt.values())) and any(
            sum(bool(celda(i, g)) for g in grupos) == 1 and max(sum(len(txt.get((i, j), '')) for j in g) for g in grupos) == largas for i in ifi)
        if adentro or len(grupos) < 2 or llenas < 3 and len(ifi) > 1 or llenas < .2 * len(ifi) * len(grupos) or largas > tablas.MAX_CELDA or marco:
            for i in ifi:                                        # una hoja armada con celdas: cada una se lee entera antes de pasar a la otra
                for g in grupos:
                    for j in g:
                        for l, _ in dentro.get((i, j), ()):
                            l.setdefault('celda', (cu.caja, i, g[0]))
            continue
        filas, de_fila = [], []
        for i in ifi:
            v = tablas.subfilas([celda(i, g) for g in grupos])
            filas += v
            de_fila.append(len(v))
        abarca = None if sin_rayas else _abarcan(cu, dentro, ifi, grupos, de_fila)
        base = poner('cuadro', caja, _numeros_limpios(filas) if hoja else filas, {id(l) for v in dentro.values() for l, _ in v}, bordes=None if sin_rayas else [cu.xs[min(g[-1] + 1, len(cu.xs) - 1)] for g in grupos], **({'abarca': abarca} if abarca else {}))
    ls = [o for b in base for l in b['lines'] if id(l) not in fijas and not l.get('celda') and not l.get('form') and l['dir'][0] > .99 for o in [tablas.pedazo(l)] if o and not tablas.CARACTER.search(o['t'])]
    con_formula = [(l['bbox'][1], l['bbox'][3]) for b in base for l in b['lines'] if l.get('form')]
    if con_formula:                                              # los renglones con una fórmula no arman columnas
        ls = [o for o in ls if not any(a < o['y'] < b for a, b in con_formula)]
    if hoja:
        for t in tablas.con_calle(ls):
            if _por_anios(t['filas']):
                continue
            base = poner('cuadro', t['caja'], t['filas'], t['fuera'])
            ls = [o for o in ls if id(o['l']) not in t['fuera']]
    for t in tablas.sin_lineas(ls):
        if hoja and (hoja.get('lisa') and not (t['tipo'] == 'puntas' or _dos_listas(t['filas'])) or t['tipo'] != 'puntas' and _por_anios(t['filas'])):
            continue
        base = poner(t['tipo'], t['caja'], _filas_torcidas(t['filas']) if hoja else t['filas'], {id(l) for f in t['filas'] for c in f for l in c} | t.get('fuera', set()), **({'llega': t['llega']} if 'llega' in t else {}),
                     **({'titulo': True} if t.get('titulo') else {}))
    return base, tabs


def _abarcan(cu, dentro, ifi, grupos, de_fila):
    """Las celdas de un cuadro dibujado que tapan varias columnas («Estatal común», arriba de «Matrícula» y «Unidades»; «II», abajo de «IV» y «IV-TR») o, en el
    encabezado, varias filas: [[(columnas, filas) o None si la tapa otra] por fila], o None si no hay ninguna que valga la pena."""
    k = len(grupos)
    escrita = lambda n, m: any(dentro.get((ifi[n], j)) for j in grupos[m])
    cab = next((n for n in range(len(ifi)) if all(escrita(n, m) for m in range(k))), None)      # la primera fila con todo escrito: hasta ahí, el encabezado
    if cab is None or cab > 4 or k < 3 or k > 14 or any(n != 1 for n in de_fila[:cab + 1]):
        return None
    out = [[(1, 1)] * k for _ in range(sum(de_fila))]
    hay = False
    for n in range(len(ifi)):
        fila = sum(de_fila[:n])                                  # en cuál queda, si alguna de arriba se partió en varias
        if de_fila[n] != 1:
            continue
        for m, g in enumerate(grupos):
            if out[fila][m] is None:
                continue
            j = next((j for j in g if dentro.get((ifi[n], j))), None)
            if j is None:
                continue
            js = cu.columnas((ifi[n], j))
            ms = [x for x, h in enumerate(grupos) if x >= m and any(y in js for y in h)]
            a = len(ms) if ms == list(range(m, m + len(ms))) else 1
            b = 1
            if n <= cab:
                es = cu.filas((ifi[n], j))
                ns = [x for x, i in enumerate(ifi[:cab + 1]) if x >= n and i in es]
                b = len(ns) if ns == list(range(n, n + len(ns))) else 1
            if a > 1 or b > 1:
                tapadas = [(x, y) for x in range(n, n + b) for y in range(m, m + a) if (x, y) != (n, m)]
                if any(out[sum(de_fila[:x])][y] is None or escrita(x, y) for x, y in tapadas):
                    continue
                for x, y in tapadas:
                    out[sum(de_fila[:x])][y] = None
                out[fila][m] = (a, b)
                hay = hay or a > 1 and (n <= cab or a < k)
    return out if hay else None


def _por_anios(filas):
    """«1943 Igual título. EA, 13, págs. 75-86. …»: una lista con el año adelante, sin rayas. Va como texto, cada año en su renglón."""
    escrito = lambda c: ' '.join(s['text'] for l in c for s in l['spans']).strip()
    if max(map(len, filas)) != 2:
        return False
    a, b = [re.sub(r'\s+', ' ', escrito(f[0])) for f in filas], [escrito(f[1]) if len(f) > 1 else '' for f in filas]
    return sum(bool(re.fullmatch(r'[(\[]?(?:1[4-9]|20)\d\d[a-z]?[)\]]?(?: [(\[][^)\]]{1,12}[)\]])?[.,:]?', x)) for x in a if x) >= .8 * max(1, sum(map(bool, a))) and sorted(map(len, b))[len(b) // 2] > 15


def _dos_listas(filas):
    """En una hoja sin rayas: ¿son una tabla de verdad (un glosario, una cronología), y no dos listas o dos columnas una al lado de la otra?"""
    k = max(map(len, filas))
    largo = lambda c: sum(len(s['text']) for l in c for s in l['spans'])
    med = [sorted(largo(f[j]) for f in filas if j < len(f) and f[j]) for j in range(k)]
    med = [v[len(v) // 2] if v else 0 for v in med]
    solo_num = all(re.fullmatch(r'[\s\d.…-]+', ''.join(s['text'] for l in f[-1] for s in l['spans'])) for f in filas if f[-1])
    return not solo_num and len(filas) >= 3 and (k > 2 or med[0] < .55 * med[1] and med[0] <= 45)


NUMERICA = re.compile(r'[(<>=±+\-–−]?\d+(?:[.,:]\d+)*(?:[-–—/]\d+(?:[.,:]\d+)*)?%?[)*]*')


def _numeros_limpios(filas):
    """Las celdas de números de un cuadro escaneado: la mota leída como viñeta o punto, el número leído dos veces."""
    def palabras_de(c):
        return [s['w'] for l in c for s in l['spans'] if s.get('w')]

    def cambiar(c, f):
        out = []
        for l in c:
            sp = [dict(s, w=w, text=w[2] + ' ') for s in l['spans'] for w in [f(s.get('w'))] if w]
            if sp:
                out.append(dict(l, spans=sp, bbox=(sp[0]['bbox'][0], l['bbox'][1], sp[-1]['bbox'][2], l['bbox'][3])))
        return out
    filas = [list(f) for f in filas]
    for f in filas:                                              # «³ 8»: en una celda de números no hay llamadas de nota; es un número al que no se le leyó la coma
        for j, c in enumerate(f):
            ws = palabras_de(c)
            if ws and any(notas.VOLADA.search(w[2]) for w in ws) and all(re.fullmatch(rf'[{notas.CIFRA}\d.,%()\-–—+±=<>*\s]+', w[2]) for w in ws):
                f[j] = cambiar(c, lambda w: w and w[:2] + (''.join(notas.numero(x) if notas.VOLADA.search(x) else x for x in w[2]),) + tuple(w[3:]))
    for j in range(max(map(len, filas), default=0)):
        col = [(f, palabras_de(f[j])) for f in filas if j < len(f) and f[j]]
        dec = [m.group(1) for _, ws in col for w in ws for m in [re.fullmatch(r'\d{1,3}([.,])\d{1,2}', w[2])] if m]
        if len(dec) < 3 or len(dec) < .4 * len(col):
            continue
        sep = max(set(dec), key=dec.count)
        for f, ws in col:
            if len(ws) == 2 and re.fullmatch(r'\d{1,3}', ws[0][2]) and re.fullmatch(r'\d{1,2}', ws[1][2]) and len({l['spans'][0]['origin'][1] for l in f[j]}) == 1:
                a, b = ws
                f[j] = cambiar(f[j], lambda w: (a[0], b[1], a[2] + sep + b[2]) + tuple(a[3:]) if w is a else None if w is b else w)
    for f in filas:
        for j, c in enumerate(f):
            ws = palabras_de(c)
            num = [w for w in ws if NUMERICA.fullmatch(w[2].strip('.,;·\'"'))]
            if not num or any(w not in num and re.search(r'\w', w[2]) for w in ws):
                continue
            vistos = []

            def queda(w):
                if w is None or w not in num:
                    return None
                if any(v[2] == w[2] and min(v[1], w[1]) - max(v[0], w[0]) > .4 * (w[1] - w[0]) for v in vistos):
                    return None
                vistos.append(w)
                return w
            if len(ws) > len(num) or len(num) > 1:
                f[j] = cambiar(c, queda)
    for f in filas:                                              # «11 1.0»: 11,0; «102 02»: 102; «-5 5»: 5
        for j, c in enumerate(f):
            ws = palabras_de(c)
            if len(ws) == 1 and re.fullmatch(r'\S+ \S+', ws[0][2]):
                ws = [ws[0][:2] + (t,) + tuple(ws[0][3:]) for t in ws[0][2].split()]
            if len(ws) == 2 and len({round(l['spans'][0]['origin'][1]) for l in c}) == 1:
                a, b = ws
                x, y = a[2].strip('.,;·\'"'), b[2].strip('.,;·\'"')
                m = re.fullmatch(r'(\d{1,2})([.,])(\d{1,2})', y)
                nuevo = None
                if re.fullmatch(r'\d{2,4}', x) and m and x.endswith(m[1]) and len(x) == 2:
                    nuevo = x + (m[2] if m[2] == ',' else ',' if any(re.fullmatch(r'\d+,\d+', w[2]) for g in filas if j < len(g) for w in palabras_de(g[j])) else m[2]) + m[3]
                elif re.fullmatch(r'\d{2,5}', x) and re.fullmatch(r'\d{1,4}', y) and x.endswith(y) and len(y) >= len(x) - 1:
                    nuevo = x
                elif re.fullmatch(r'[-–—]\d{1,3}', x) and y == x[1:]:
                    nuevo = y
                if nuevo:
                    f[j] = cambiar(c, lambda w: w and ((a[0], b[1], nuevo) + tuple(a[3:]) if w[0] == a[0] else None))
    for j in range(max(map(len, filas), default=0)):             # el punto del final, si en la columna casi ninguno lo lleva
        col = [(f, palabras_de(f[j])) for f in filas if j < len(f) and f[j]]
        col = [(f, ws) for f, ws in col if len(ws) == 1 and NUMERICA.fullmatch(ws[0][2].strip('.,;·\'"'))]
        con = [f for f, ws in col if re.search(r'[.,;·\'"]$', ws[0][2])]
        if con and len(con) <= .3 * len(col):
            for f in con:
                f[j] = cambiar(f[j], lambda w: w and w[:2] + (w[2].rstrip('.,;·\'"'),) + tuple(w[3:]))
    return filas


def _filas_torcidas(filas):
    """Las filas de un cuadro escaneado que quedaron en dos porque la hoja no es del todo plana: no comparten ninguna columna y están a menos de
    media fila."""
    filas = _numeros_limpios(filas)
    alto = lambda f: [l['spans'][0]['origin'][1] for c in f for l in c]
    ys = [sorted(v)[len(v) // 2] if v else None for v in map(alto, filas)]
    paso = sorted(b - a for a, b in zip([y for y in ys if y is not None], [y for y in ys if y is not None][1:]) if b - a > 0)
    if len(paso) < 4:
        return filas
    paso = paso[int(.6 * len(paso))]
    out, oy = [], []
    for f, y in zip(filas, ys):
        if out and y is not None and oy[-1] is not None and len(out[-1]) == len(f) and y - oy[-1] < .62 * paso and not any(a and b for a, b in zip(out[-1], f)):
            out[-1] = [a or b for a, b in zip(out[-1], f)]
            oy[-1] = (oy[-1] + y) / 2
        else:
            out.append(f)
            oy.append(y)
    return out


def _raya_que_falta(piezas, H, V, z):
    """Un cuadro con sus filas rayadas donde una columna quedó con dos valores por fila, siempre en los mismos dos lugares: la raya del medio se borró en la
    fotocopia. piezas: [(x0, x1, y)] de cada renglón. Devuelve las rayas a agregar."""
    nuevas = []
    vistas = set()
    for base in sorted(H, key=lambda h: h[1] - h[2]):
        g = sorted(h for h in H if abs(h[1] - base[1]) < 1.5 * z and abs(h[2] - base[2]) < 1.5 * z)
        if id(base) in vistas or len(g) < 6:
            continue
        vistas |= {id(h) for h in g}
        celdas = collections.defaultdict(list)                   # {(raya de la izquierda, raya de la derecha): [(arriba, abajo, piezas)]}
        for a, b in zip(g, g[1:]):
            y0, y1 = a[0], b[0]
            if not .8 * z < y1 - y0 < 7 * z:
                continue
            xs = [base[1], *sorted(v[0] for v in V if v[1] < (y0 + y1) / 2 < v[2] and base[1] + z < v[0] < base[2] - z), base[2]]
            for d, h in zip(xs, xs[1:]):
                k = next((k for k in celdas if abs(k[0] - d) < z and abs(k[1] - h) < z), (d, h))
                celdas[k].append((y0, y1, sorted(p for p in piezas if d - .5 * z < (p[0] + p[1]) / 2 < h + .5 * z and y0 < p[2] < y1)))
        for (d, h), filas in celdas.items():
            filas.sort(key=lambda f: f[0])
            if len(filas) < 5 or any(b[0] - a[1] > .5 * z for a, b in zip(filas, filas[1:])):
                continue                                         # de un solo cuadro, sin saltos
            dos = [f for f in filas if len(f[2]) == 2 and f[2][1][0] - f[2][0][1] > .6 * z and abs(f[2][0][2] - f[2][1][2]) < .5 * z]
            otras = sum(len(f[2]) > 1 for f in filas) - len(dos)
            if len(dos) < 5 or len(dos) < .6 * len(filas) or otras > .12 * len(filas):
                continue
            izq, der = max(f[2][0][1] for f in dos), min(f[2][1][0] for f in dos)
            if izq + .2 * z < der:
                nuevas.append([(izq + der) / 2, dos[0][0], filas[-1][1], .5])
    return nuevas


def _encabezado_partido(t):
    """Las celdas del encabezado, unas más altas que otras («Ciclo lectivo de implementación» | «Año de la escuela…» y más arriba «Sobre la base de…»), quedaron en dos
    filas que se completan: es una sola."""
    f = t['filas']
    if t['tipo'] != 'cuadro' or t.get('abarca') or len(f) < 4 or len(f[0]) != len(f[1]) or len(f[0]) < 3:
        return
    a, b = [bool(c) for c in f[0]], [bool(c) for c in f[1]]
    if any(x and y for x, y in zip(a, b)) or not all(x or y for x, y in zip(a[1:], b[1:])) or not all(all(r[1:]) for r in f[2:5]):
        return
    f[0:2] = [[x or y for x, y in zip(f[0], f[1])]]
    t['titulo'] = True


def _pegar_celda(u, v):
    """El contenido de dos celdas, una debajo de la otra. Si la de arriba quedó a mitad de frase, se une con la de abajo."""
    if not u or not v:
        return list(u) + list(v)
    a, b = dict(u[-1]), v[0]
    sigue = re.match(r'^[a-záéíóúüñ]', b['t']) and not FIN.search(re.sub(r'(?<=\w)[)»”"]$', '', a['t'])) or re.match(r'^[(/][a-záéíóúüñ]', b['t']) and not FIN.search(a['t']) and (tablas.CUELGA.search(a['t']) or b['t'][0] == '/' or a['t'].count('(') == a['t'].count(')') and len(a['t']) > 12)
    if sigue and a.get('rs') and b.get('rs'):
        a.update(t=_unir(a['t'], b['t'], [0, 0], True), it=list(a.get('it') or ()) + list(b.get('it') or ()), rs=list(a['rs']) + list(b['rs']), ult=b.get('ult', a.get('ult')), ren=(a.get('ren') or 1) + (b.get('ren') or 1))
        return list(u[:-1]) + [a] + list(v[1:])
    return list(u) + list(v)


def _filas_cortadas(t, H, z, medio=lambda r: (r['y0'] + r['y1']) / 2):
    """Dos listas, una al lado de la otra, sin rayas entre sus renglones: «Las intervenciones no se dan» | «solo en las instituciones…» no son dos filas. Donde el
    límite entre dos filas corta una frase de un renglón lleno, no hay límite; si pasa dos veces entre las mismas rayas, todo lo que hay en el medio es una fila sola."""
    F = t['filas']
    if t['tipo'] != 'cuadro' or t.get('abarca') or len(F) < 2 or len({len(f) for f in F}) != 1 or len(F[0]) < 2:
        return 0
    lin = lambda c: [r for p in c for r in (p.get('rs') or ()) if r.get('l')]
    der = [max((r['x1'] for f in F for r in lin(f[j])), default=0) for j in range(len(F[0]))]
    izq = [min((r['x0'] for f in F for r in lin(f[j])), default=0) for j in range(len(F[0]))]
    x0, _, x1, _ = t['caja']
    corte = []                                                   # por cada límite: None, hay una raya; si no, cuántas frases corta
    for a, b in zip(F, F[1:]):
        ya, yb = max((medio(r) for c in a for r in lin(c)), default=None), min((medio(r) for c in b for r in lin(c)), default=None)
        if ya is None or yb is None or any(min(ya, yb) < h[0] < max(ya, yb) and min(h[2], x1) - max(h[1], x0) > .4 * (x1 - x0) for h in H):
            corte.append(None)
            continue
        n = 0 if yb - ya < 2.6 * z else -1                       # con mucho aire en el medio, otra parte del cuadro
        for j, (c, d) in enumerate(zip(a, b)):
            u, v = lin(c), lin(d)
            if n >= 0 and u and v and re.match(r'^[a-záéíóúüñ]{2,}', v[0]['t']) and not FIN.search(u[-1]['t']) and der[j] - izq[j] > 7 * z and u[-1]['x1'] + (v[0]['l'][0][1] - v[0]['l'][0][0]) > der[j] - .2 * z and u[-1]['x1'] - u[-1]['x0'] > .6 * (der[j] - izq[j]) and len(u[-1]['t'].split()) >= 4 and len(u[-1]['t']) > 20:
                n += 1
        corte.append(n)
    juntar, i = set(), 0
    while i < len(corte):
        j = i
        while j < len(corte) and corte[j] is not None:
            j += 1
        malos = [k for k in range(i, j) if corte[k] > 0]
        puntos = [sum(any(re.match(r'^[•*–—-]\s', x['t']) for x in F[k][n]) for k in range(i, j + 1)) for n in range(len(F[0]))]
        if len(malos) >= 2 and sum(map(bool, puntos)) >= 2 and sum(puntos) >= 3:      # dos listas con puntos o rayas
            u, v = malos[0], malos[-1]
            item = lambda f: any(f) and all(re.match(r'^[•*–—-]\s', c_[0]['t']) for c_ in f if c_)
            while v + 1 < j and corte[v + 1] >= 0 and item(F[v + 2]):
                v += 1                                           # los otros puntos de las mismas listas
            while u > i and corte[u - 1] >= 0 and item(F[u]):
                u -= 1
            juntar |= {k for k in range(u, v + 1) if corte[k] >= 0}
        else:                                                    # una frase partida; pero si las dos filas tienen su propia marca («x» | «x»), son dos
            corta = lambda c_: bool(c_) and (len(' '.join(x['t'] for x in c_)) <= 4 or c_[-1]['t'].strip()[-1:] == ':' and len(c_[-1]['t']) < 25)      # «x», o el nombre de la fila: «Hb:»
            sola = lambda c_: bool(c_) and len(re.findall(rf'[{LET}]+', ' '.join(x['t'] for x in c_))) == 1
            firme = lambda f: any(c_ and re.search(r'(?:,|\b(?:y|e|o|u|de|del|la|las|el|los|un|una|en|con|por|para|a|al|que|su|sus|entre|sobre|sin))$', c_[-1]['t'].strip()) for c_ in f)      # «embarazadas, lactantes y» / «niños.»

            def aparte(n, c, d):                                 # «ambicioso» | «curioso»: entraba en el renglón de arriba, es otra cosa
                u, v = lin(c), lin(d)
                return bool(u and v) and u[-1]['x1'] + .5 * z + v[0]['l'][0][1] - v[0]['l'][0][0] < der[n] - .6 * z
            juntar |= {k for k in malos if not any(corta(a) and corta(b) or not firme(F[k]) and (aparte(n, a, b) or sola(a) and sola(b)) for n, (a, b) in enumerate(zip(F[k], F[k + 1])))}
        i = j + 1
    if not juntar:
        return 0
    nuevas = [F[0]]
    for k, f in enumerate(F[1:]):
        if k in juntar:
            nuevas[-1] = [_pegar_celda(u, v) for u, v in zip(nuevas[-1], f)]
        else:
            nuevas.append(f)
    F[:] = nuevas
    return len(juntar)


def _filas_de_corrido(t, H, z, medio=lambda r: (r['y0'] + r['y1']) / 2):
    """Un cuadro con columnas angostas y pocas filas altas: por cada columna baja un texto («¿Quién es el» | «Resuma la información del», y abajo «cliente?» | «perfil
    ocupacional»). Si la mayoría de los renglones son la continuación del de arriba, la fila termina recién donde no sigue ninguna columna."""
    F = t['filas']
    if t['tipo'] != 'cuadro' or t.get('abarca') or len(F) < 4 or len({len(f) for f in F}) != 1 or len(F[0]) < 2:
        return 0
    lin = lambda c: [r for p in c for r in (p.get('rs') or ()) if r.get('l')]
    x0, _, x1, _ = t['caja']
    raya = []
    for a, b in zip(F, F[1:]):
        ya, yb = max((medio(r) for c in a for r in lin(c)), default=None), min((medio(r) for c in b for r in lin(c)), default=None)
        raya.append(ya is None or yb is None or yb - ya > 2.6 * z or any(min(ya, yb) < h[0] < max(ya, yb) and min(h[2], x1) - max(h[1], x0) > .4 * (x1 - x0) for h in H))
    juntar, i = set(), 0
    while i < len(F):
        j = i
        while j < len(raya) and not raya[j]:
            j += 1
        der = []
        for n in range(len(F[0])):
            v = sorted(r['x1'] for f in F[i:j + 1] for r in lin(f[n]))
            der.append(v[int(.9 * (len(v) - 1))] if v else 0)
        sigue, empieza, pares, por = {}, {}, 0, collections.Counter()
        for k in range(i, j):
            for n, (c, d) in enumerate(zip(F[k], F[k + 1])):
                u, v = lin(c), lin(d)
                if not v:
                    continue
                nueva = bool(re.match(r'^[^a-záéíóúüñ]', v[0]['t']))
                if not u:
                    empieza[k] = empieza.get(k, 0) + nueva
                    continue
                a, b = u[-1], v[0]
                pares += 1
                llega = a['x1'] + b['l'][0][1] - b['l'][0][0] > der[n] - .3 * z
                if len(a['l']) > 1 and llega and not nueva and not re.search(r'[.:;!?]$', a['t']):
                    sigue[k] = sigue.get(k, 0) + (9 if tablas.CUELGA.search(a['t']) or re.search(r'[a-záéíóúñ]-$', a['t']) else 1)      # «Interprete los datos de las»: seguro que sigue
                    por[n] += 1
                elif nueva and (re.search(r'[.:;!?)]$', a['t']) or not llega):
                    empieza[k] = empieza.get(k, 0) + 1
        si = sum(por.values())
        if si >= max(4, .4 * pares) and sum(c >= 2 for c in por.values()) >= 2:
            juntar |= {k for k, m in sigue.items() if m > 1 or empieza.get(k, 0) < 2}
        i = j + 1
    if not juntar:
        return 0
    nuevas = [F[0]]
    for k, f in enumerate(F[1:]):
        if k in juntar:
            nuevas[-1] = [_pegar_celda(u, v) for u, v in zip(nuevas[-1], f)]
        else:
            nuevas.append(f)
    F[:] = nuevas
    return len(juntar)


def _rotulo_adentro(q, t, z):
    """«Cuadro 4-1. Algunos receptores | de modalidades somatosensoriales»: el título del cuadro, en letra blanca sobre una banda, quedó repartido en las celdas de la primera
    fila. Va arriba del cuadro."""
    F = t['filas']
    if t['tipo'] != 'cuadro' or t.get('abarca') or len(F) < 4 or len(F[0]) < 2 or not F[0][0] or not re.match(r'^(?:Cuadro|Tabla|CUADRO|TABLA)\s*\d+([.-]\d+)*[.:]?\s', F[0][0][0]['t']):
        return False
    rs = [r for c in F[0] for p in c for r in (p.get('rs') or ()) if r.get('l')]
    if len(rs) < 2 or max(r['y0'] for r in rs) - min(r['y0'] for r in rs) > .6 * z:
        return False
    rs.sort(key=lambda r: r['x0'])
    if any(b['x0'] - a['x1'] > 1.5 * z for a, b in zip(rs, rs[1:])) or not any(re.match(r'^[a-záéíóúñ]', r['t']) for r in rs[1:]):
        return False
    r = rs[0]
    for s in rs[1:]:
        r = _pedazo_de(r, list(r['l']) + list(s['l']))
    del F[0]
    for k, b in enumerate(q['bs']):
        if len(b) == 1 and tablas.CARACTER.fullmatch(b[0]['t']) and q['tab'][ord(b[0]['t']) - tablas.CERO] is t:
            q['bs'].insert(k, [dict(r, b=(0, 0), celda=None, abre=True)])
            b[0]['y0'] = max(b[0]['y0'], r['y1'])
            return True
    return True


def cuadros_de_escaneo(q, vista=None):
    """Una hoja escaneada con cuadros: las rayas que se midieron en la imagen y los renglones, enderezados, pasan por las mismas reglas que los
    cuadros de un PDF digital. Cambia los bloques de la hoja y deja las tablas en q['tab']."""
    ray = q.get('rayas') or {}
    rs = [r for b in q['bs'] for r in b if r.get('l')]
    if len(rs) < 3:
        return
    lisa = len(ray.get('h') or ()) < 2
    if repaso.indice_alfabetico(q['bs']):
        return
    for r in rs:
        if not r.get('eje'):
            r['eje'] = [(r['x0'], (r['y0'] + r['y1']) / 2), (r['x1'], (r['y0'] + r['y1']) / 2)]
    zs = sorted(r.get('tam') or r['c'] for r in rs)
    z = max(3.0, zs[len(zs) // 2])
    alt = consenso._altura
    pend = sorted((alt(r['eje'], r['x1']) - alt(r['eje'], r['x0'])) / (r['x1'] - r['x0']) for r in rs if r['x1'] - r['x0'] > 12 * z)
    a = pend[len(pend) // 2] if len(pend) >= 3 else 0.0          # lo torcida que está la hoja
    cx, cy = q['ancho'] / 2, q['alto'] / 2
    X, Y = lambda x, y: x + a * (y - cy), lambda x, y: y - a * (x - cx)

    def aparte(x1, x2, y):                                       # el borde de un recuadro y el del recuadro de al lado, que no es igual de alto: no son la misma raya
        v = [[(y0, y1) for xa, xb, y0, y1, g in ray.get('v') or () if abs((xa + xb) / 2 - x) < .5 * z and y0 - z < y < y1 + z and y1 - y0 > 2 * z] for x in (x1, x2)]
        return all(v) and not any(abs(a[0] - b[0]) < .8 * z and abs(a[1] - b[1]) < .8 * z for a in v[0] for b in v[1])

    def unir(v, hueco, echada=False):                            # las rayas cortadas por la fotocopia
        out = []
        for m, d, h, g in sorted(v, key=lambda t: (round(t[0] / 3), t[1])):
            o = next((o for o in out[-12:] if abs(o[0] - m) < .32 * z and d - o[2] < hueco and h > o[1] - 2), None)
            if o and echada and d - o[2] > .8 * z and aparte(o[2], d, m):
                o = None
            if o:
                o[0] = (o[0] * (o[2] - o[1]) + m * (h - d)) / max(1e-6, o[2] - o[1] + h - d)
                o[1], o[2], o[3] = min(o[1], d), max(o[2], h), max(o[3], g)
            else:
                out.append([m, d, h, g])
        return out
    H = unir([((Y(x0, ya) + Y(x1, yb)) / 2, X(x0, ya), X(x1, yb), g) for x0, x1, ya, yb, g in ray['h'] if g < .8 * z], 1.6 * z, True)
    V = unir([((X(xa, y0) + X(xb, y1)) / 2, Y(xa, y0), Y(xb, y1), g) for xa, xb, y0, y1, g in ray.get('v') or () if g < .8 * z], 1.2 * z)
    for u in sorted(H, key=lambda h: h[1]):                      # una raya cortada en un tramo más largo, si entera mide lo mismo que otra de la hoja
        w = next((w for w in H if w is not u and abs(w[0] - u[0]) < .4 * z and 0 < w[1] - u[2] < 5 * z and u[2] - u[1] > 10 * z and w[2] - w[1] > 10 * z
                  and any(r is not u and r is not w and abs(r[1] - u[1]) < 1.2 * z and abs(r[2] - w[2]) < 1.2 * z for r in H)
                  and not aparte(u[2], w[1], u[0])), None) if u[2] > u[1] else None
        if w:
            u[2], w[1], w[2] = w[2], w[1], w[1]
    H = [h for h in H if h[2] - h[1] > .5]

    def completar(v, tapa, cortan):
        """Una raya gastada por la fotocopia, en tramos largos: es una sola si otra del cuadro, igual de larga, pasa entera por donde le falta. No se unen
        las de dos cuadros seguidos: ahí el blanco va de la raya que cierra uno a la que abre el otro."""
        grupos = []
        for s in sorted(v, key=lambda s: s[1]):
            g = next((g for g in grupos if abs(g[-1][0] - s[0]) < .5 * z and 0 <= s[1] - g[-1][2] < 7 * z), None)
            if g:
                g.append(s)
            else:
                grupos.append([s])
        out = []
        for g in grupos:
            a, b, largo = g[0][1], g[-1][2], [s[2] - s[1] for s in g]
            huecos = [(p[2], s[1]) for p, s in zip(g, g[1:])]
            sana = any(not any(w is s for s in g) and abs(w[0] - g[0][0]) > 1.2 * z and w[1] < a + 1.5 * z and w[2] > b - 1.5 * z for w in v)
            m = sum(s[0] * l for s, l in zip(g, largo)) / max(1e-6, sum(largo))
            entre = lambda d, h: all(any(abs(w[0] - y) < 1.2 * z and w[1] < m + 2 * z and w[2] > m - 2 * z for w in cortan) for y in (d, h))
            if 1 < len(g) < 7 and sum(largo) > .65 * (b - a) and sum(largo) / len(g) > 6 * z and min(largo) > 2 * z and sana and not any(tapa(m, d, h) or entre(d, h) for d, h in huecos):
                out.append([m, a, b, max(s[3] for s in g)])
            else:
                out += g
        return out

    def de_lado_a_lado(H, V, tapa):
        """La raya de una fila, gastada en varios tramos, entre las dos rayas verticales que cierran el cuadro: va de punta a punta."""
        out, usadas = [], set()
        for s in sorted(H, key=lambda s: s[1]):
            if id(s) in usadas:
                continue
            g = sorted((t for t in H if id(t) not in usadas and abs(t[0] - s[0]) < .45 * z), key=lambda t: t[1])
            k = next((k for k in range(1, len(g)) if all(any(abs(w[0] - x) < 1.2 * z and w[1] - z < s[0] < w[2] + z for w in V) for x in (g[k - 1][2], g[k][1])) and g[k][1] - g[k - 1][2] > .8 * z), len(g))      # dos cuadros, uno al lado del otro
            g = g[:k]
            m, a, b = sum(t[0] * (t[2] - t[1]) for t in g) / sum(t[2] - t[1] for t in g), min(t[1] for t in g), max(t[2] for t in g)
            pasan = [w[0] for w in V if w[1] - z < m < w[2] + z]
            # si pasa un poco la raya vertical es que iba hasta la otra; si no hay otra, se queda en esa
            x0 = next((min(v, key=lambda x: abs(x - a)) for p in (.6, 1.5) for v in [[x for x in pasan if x < a + p * z and a - x < 12 * z]] if v), None)
            x1 = next((min(v, key=lambda x: abs(x - b)) for p in (.6, 1.5) for v in [[x for x in pasan if x > b - p * z and x - b < 12 * z]] if v), None)
            if x0 is not None and x1 is not None and x1 - x0 > 20 * z and (len(g) > 1 or b - a < x1 - x0 - .9 * z):
                tramos = sorted((max(t[1], x0), min(t[2], x1)) for t in g)
                largo = sum(h - d for d, h in tramos)
                puntas = [(x0, x0)] + tramos + [(x1, x1)]
                if (largo > .4 * (x1 - x0) or len(tramos) > 2 and largo > .25 * (x1 - x0)) and largo / len(tramos) > 2 * z and not any(tapa(m, p[1], q[0]) for p, q in zip(puntas, puntas[1:]) if q[0] - p[1] > z):
                    usadas |= {id(t) for t in g}
                    out.append([m, min(a, x0), max(b, x1), max(t[3] for t in g)])
                    continue
            usadas.add(id(s))
            out.append(s)
        return out
    caja = [(X(w[0], y), X(w[1], y), Y((w[0] + w[1]) / 2, y)) for r in rs for w in r['l'] if len(w[2]) > 1 for y in (alt(r['eje'], (w[0] + w[1]) / 2),)]
    if len(H) > 5 and len(V) > 1:
        V += _raya_que_falta([(X(r['x0'], r['eje'][0][1]), X(r['x1'], r['eje'][-1][1]), Y((r['x0'] + r['x1']) / 2, alt(r['eje'], (r['x0'] + r['x1']) / 2))) for r in rs], H, V, z)
    H2 = V2 = None
    if len(H) > 2 and len(V) > 1:
        cruza = lambda m, d, h: any(a < h - 2 and b > d + 2 and abs(y - m) < .3 * z for a, b, y in caja)
        H2 = completar([list(h) for h in H], cruza, V)
        V2 = completar([list(v) for v in V], lambda m, d, h: any(a < m - .4 * z and b > m + .4 * z and d < y < h for a, b, y in caja), H2)
        H2 = de_lado_a_lado(H2, V2, cruza)
    def corta_texto(m, d, h):                                    # una «raya» entre palabras de corrido, o que atraviesa palabras: es ruido de la fotocopia o de un dibujo
        mal, bien, der = 0, 0, []
        for r in rs:
            y = alt(r['eje'], min(max(m, r['x0']), r['x1']))
            if not r['x0'] < m < r['x1'] or not d < Y(m, y) < h:
                continue
            zr = r.get('tam') or r['c']
            ws = [(X(w[0], y), X(w[1], y), w[2]) for w in r['l']]
            if any(a < m - .4 * zr and b > m + .4 * zr and len(t) > 3 for a, b, t in ws):
                mal += 1
                continue
            u, v = max((q for q in ws if q[1] <= m + .4 * zr), key=lambda q: q[1], default=None), min((q for q in ws if q[0] >= m - .4 * zr), key=lambda q: q[0], default=None)
            if v:
                der.append(v[0])
            if u and v:
                sigue = bool(re.match(r'[a-záéíóúüñ]', v[2])) and not re.search(r'[.:;!?]$', u[2]) or bool(tablas.CUELGA.search(u[2]))
                mal += sigue and v[0] - u[1] < .5 * zr
                bien += v[0] - u[1] > .8 * zr or not sigue
        der.sort()                                               # en un cuadro de verdad, lo que está a la derecha de la raya empieza parejo
        parejo = len(der) > 2 and sum(abs(x - der[len(der) // 2]) < .45 * z for x in der) >= .6 * len(der)
        return mal, bien, parejo
    def probar(H, V):
        """Los cuadros de la hoja con esas rayas: (bloques, [tabla])."""
        prueba = [corta_texto(v[0], v[1], v[2]) for v in V]
        if sum(m >= 2 and m > b and not p for m, b, p in prueba) >= max(2, .4 * sum(m + b > 0 for m, b, p in prueba)):
            V, prueba = [], []                                       # una foto, un fondo negro: casi todas las «rayas» cortan el texto de corrido
        prueba = [(v[0], v[1], v[2], m, b, p) for v, (m, b, p) in zip(V, prueba)]

        def es_foto(caja):                                           # lo mismo, para un cuadro solo
            v = [q for q in prueba if caja[0] + 4 < q[0] < caja[2] - 4 and q[1] > caja[1] - 6 and q[2] < caja[3] + 6 and q[3] + q[4]]
            enteras = sum(caja[0] + 4 < q[0] < caja[2] - 4 and min(q[2], caja[3]) - max(q[1], caja[1]) > .9 * (caja[3] - caja[1]) for q in prueba)
            return enteras < 2 and bool(v) and sum(q[3] for q in v) >= 2 and sum(q[3] for q in v) > sum(q[4] for q in v) and sum(q[5] for q in v) < .5 * len(v)
        # las puntas de las rayas de un mismo cuadro no caen justo en el mismo lugar
        for k in (1, 2):
            ult = None
            for h in sorted((h for h in H if h[2] - h[1] > 8 * z), key=lambda h: h[k]):
                if ult and h[k] - ult[0] < .8 * z:
                    h[k] = ult[1]
                ult = (h[k], h[k]) if not ult or h[k] - ult[0] >= .8 * z else (h[k], ult[1])
        hor, ver = [(d - .25 * z, h + .25 * z, m, g) for m, d, h, g in H], [(m, d - .25 * z, h + .25 * z) for m, d, h, g in V]
        base, subs = [], []
        for b in q['bs']:
            ls = []
            for r in b:
                if not r.get('l'):
                    ls.append(dict(spans=[dict(text=r['t'], size=z, font='', flags=0, origin=(r['x0'], r['y1']), bbox=(r['x0'], r['y0'], r['x1'], r['y1']))], dir=(1.0, 0.0), bbox=(r['x0'], r['y0'], r['x1'], r['y1']), r=r, de=r))
                    continue
                zr, grupos = r.get('tam') or r['c'], [[]]
                zr = z if .6 * z < zr < 1.6 * z else zr
                for w in r['l']:
                    y = alt(r['eje'], (w[0] + w[1]) / 2)
                    x0, x1, y = X(w[0], y), X(w[1], y), Y((w[0] + w[1]) / 2, y)
                    s = dict(text=w[2] + ' ', size=zr, font='', flags=0, origin=(x0, y + .36 * zr), bbox=(x0, y - .62 * zr, x1, y + .55 * zr), w=w)
                    if len(w) > 4 and int(w[4]) & 2:
                        subs += [(d, h, m) for d, h, m, _ in hor if d < x1 and h > x0 and .3 * zr < m - y < 1.15 * zr]
                    if grupos[-1]:
                        u = grupos[-1][-1]['bbox'][2]
                        raya = any(u - .2 * zr < m < x0 + .2 * zr and d < y < h for m, d, h in ver)
                        suya = len(grupos[-1]) == 1 and x0 - u < 4 * zr and re.fullmatch(r'[•▪■●–—]|\(?(?:\d{1,2}|[a-z])[.)]', grupos[-1][0]['text'].strip()) and re.search(r'[^\W\d_]{2}', w[2])      # la viñeta va con su texto
                        if raya or x0 - u > 1.25 * zr and not suya:
                            grupos.append([])
                    grupos[-1].append(s)
                for g in grupos:
                    ls.append(dict(spans=g, dir=(1.0, 0.0), bbox=(g[0]['bbox'][0], min(s['bbox'][1] for s in g), g[-1]['bbox'][2], max(s['bbox'][3] for s in g)), r=r if len(grupos) == 1 else _pedazo_de(r, [s['w'] for s in g]), de=r))
            base.append(dict(type=0, bbox=(0, 0, 0, 0), lines=ls))

        def celda(ls):
            out = []
            todas = [s['w'][2] for l in ls for s in l['spans'] if s.get('w')]
            sola = len(todas) == 1 and todas[0] in ('|', '¦', 'l', '1|', '|1')
            for l in ls:
                w = [s['w'] for s in l['spans'] if s.get('w') and (sola or not re.fullmatch(r'[|¦]+', s['w'][2]))]      # una raya del cuadro, leída como letra
                if not w:
                    continue
                if not sola and sum('|' in k[2] or '¦' in k[2] for k in w) == 1:      # «1a.|», «|S»: la raya del cuadro, pegada a la palabra
                    for n_, otro in ((0, r'^[|¦]+(?=[^\s|¦])'), (-1, r'(?<=[^\s|¦])[|¦]+$')):
                        if re.search(otro, w[n_][2]):
                            w[n_] = tuple(w[n_][:2]) + (re.sub(otro, '', w[n_][2]),) + tuple(w[n_][3:])
                p = _pedazo_de(l['r'], w)
                y = l['spans'][0]['origin'][1]
                if out and abs(out[-1]['_y'] - y) < .4 * z and p['x0'] >= out[-1]['x1'] - 1:
                    u = out[-1]
                    u.update(_pedazo_de(u, u['l'] + w), _y=u['_y'])
                else:
                    out.append(dict(p, _y=y, b=(0, 0), celda=None))
            ps = parrafos([out], None, None, vista)[0] if out else []
            if sola and len(ps) == 1 and ps[0]['t'] in ('|', '¦'):
                ps[0].update(t='I', it=[('I', c, d) for _, c, d in ps[0].get('it') or ()])
            return ps
        return _con_tablas(None, base, frozenset(), dict(hor=hor, ver=ver, subs=subs, alto=q['alto'], celda=celda, es_foto=es_foto, lisa=lisa, z=z))

    def mejora(v, n):
        """¿Las tablas «n», con las rayas gastadas completas, son mejores que «v»? No se pierde ni se junta ninguna, y las que cambian quedan con casi todas las celdas escritas."""
        v, n = [t for t in v if t['tipo'] == 'cuadro'], [t for t in n if t['tipo'] == 'cuadro']
        dentro = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) > .6 * (a[2] - a[0]) * (a[3] - a[1])
        llena = lambda t: sum(bool(c_) for f in t['filas'] for c_ in f) / max(1, sum(map(len, t['filas'])))
        letras = lambda t: sum(len(re.findall(rf'[{LET}]', ''.join(x['t'] for x in c_))) >= 4 for f in t['filas'] for c_ in f) / max(1, sum(bool(c_) for f in t['filas'] for c_ in f))
        igual = lambda a, b: [[''.join(x['t'] for x in c_) for c_ in f] for f in a['filas']] == [[''.join(x['t'] for x in c_) for c_ in f] for f in b['filas']]
        nuevas = [t for t in n if not any(igual(t, u) for u in v)]
        if not nuevas or len(n) < len(v):
            return False
        for u in v:
            if sum(dentro(u['caja'], t['caja']) for t in n) != 1:
                return False
        for t in nuevas:
            de = [u for u in v if dentro(u['caja'], t['caja'])]
            if len(de) == 1 and len(de[0]['filas']) == len(t['filas']) and len(de[0]['filas'][0]) == len(t['filas'][0]) and llena(t) > llena(de[0]) and letras(t) >= letras(de[0]) - .05:
                continue                                         # el mismo cuadro, con una celda más en su lugar
            if len(de) > 1 or len(t['filas']) < 3 or max(map(len, t['filas'])) < 2 or llena(t) < .85 or letras(t) < .5 or de and llena(t) < llena(de[0]) + .08:
                return False
        return True
    try:
        nueva, tabs = probar([list(h) for h in H], [list(v) for v in V])
        if H2 is not None and ([h[:3] for h in H2] != [h[:3] for h in H] or [v[:3] for v in V2] != [v[:3] for v in V]):
            otra = probar(H2, V2)
            if mejora(tabs, otra[1]):
                nueva, tabs = otra
    except Exception:                                            # los cuadros son un agregado
        if DEPURA is not None:
            raise
        return
    if not tabs:
        return
    bs = []
    for b in nueva:
        o = []
        for l in b['lines']:
            t = ''.join(s['text'] for s in l['spans'])
            if tablas.CARACTER.fullmatch(t.strip()):
                x0, y0, x1, y1 = l['bbox']
                o.append(dict(t=t.strip(), x0=x0, y0=y0, x1=x1, y1=y1, c=z, tam=z, n=False, l=[], b=('tabla', ord(t.strip())), eje=[(x0, (y0 + y1) / 2)], id=None))
            elif o and l.get('de') is not None and o[-1].get('_de') is l['de']:
                o[-1] = dict(_pedazo_de(l['de'], o[-1]['l'] + l['r']['l']), _de=l['de'])      # un renglón con blancos que no era de ningún cuadro
            else:
                o.append(dict(l['r'], _de=l.get('de')))
        if o:
            bs.append(o)
    for b in bs:
        for r in b:
            r.pop('_de', None)
    # cada cuadro, en el lugar de la hoja donde está: después de lo que tiene arriba (su rótulo) y antes de lo que tiene abajo; y antes de la columna de al lado
    caja = lambda b: (min(r['x0'] for r in b), min(r['y0'] for r in b), max(r['x1'] for r in b), max(r['y1'] for r in b))
    encima = lambda a, b: min(a[2], b[2]) - max(a[0], b[0]) > .5 * min(a[2] - a[0], b[2] - b[0])
    es_cuadro = lambda b: len(b) == 1 and bool(tablas.CARACTER.fullmatch(b[0]['t']))
    antes = lambda a, b: a[1] < b[3] and a[3] - .8 * z < b[1] if encima(a, b) else a[2] < b[0] + .5 * z      # ¿«a» se lee antes que «b»?
    for b in [b for b in bs if es_cuadro(b)]:
        k, c = next(k for k, x in enumerate(bs) if x is b), caja(b)
        j = k
        while j and not es_cuadro(bs[j - 1]) and antes(c, caja(bs[j - 1])):
            j -= 1
        if j == k:
            while j + 1 < len(bs) and not es_cuadro(bs[j + 1]) and antes(caja(bs[j + 1]), c):
                j += 1
        if j != k:
            bs.insert(j, bs.pop(k))
    q['bs'], q['tab'] = bs, tabs
    try:
        for t in tabs:
            _encabezado_partido(t)
            _filas_cortadas(t, H, z, lambda r: Y((r['x0'] + r['x1']) / 2, (r['y0'] + r['y1']) / 2))
            _filas_de_corrido(t, H, z, lambda r: Y((r['x0'] + r['x1']) / 2, (r['y0'] + r['y1']) / 2))
            _rotulo_adentro(q, t, z)
        _cabeza_de_arriba(q, z)
        _sin_rayas_de_cuadro(q, H, z)
    except Exception:
        if DEPURA is not None:
            raise


def _cabeza_de_arriba(q, z):
    """La primera línea de una celda del encabezado que quedó afuera del cuadro, arriba: «Número de posibles» / «combinaciones para obtenerlo»."""
    for b in [b for b in q['bs'] if len(b) == 1 and tablas.CARACTER.fullmatch(b[0]['t'])]:
        t = q['tab'][ord(b[0]['t']) - tablas.CERO]
        fs = t['filas']
        if t['tipo'] == 'puntas' or len(fs) < 3 or len(fs[0]) < 2 or not all(x.get('rs') for c_ in fs[0] for x in c_):
            continue
        k = len(fs[0])
        col = [[r for f in fs if len(f) == k for x in f[j] for r in x.get('rs') or ()] for j in range(k)]
        if not all(col) or any(re.search(r'\d', ''.join(x['t'] for x in c_)) and not re.search(rf'[{LET}]{{3}}', ''.join(x['t'] for x in c_)) for c_ in fs[0]):
            continue
        lim = [(min(r['x0'] for r in v), max(r['x1'] for r in v)) for v in col]
        for _ in range(3):
            techo = min(r['y0'] for c_ in fs[0] for x in c_ for r in x['rs'])
            arr = [r for w in q['bs'] for r in w if not tablas.CARACTER.search(r['t']) and -.35 * z < techo - r['y1'] < .8 * z and r['x1'] > lim[0][0] - z and r['x0'] < lim[-1][1] + z]
            if not arr or len(arr) >= k:
                break
            en = []
            for r in arr:
                js = [j for j, (a, b_) in enumerate(lim) if min(b_, r['x1']) - max(a, r['x0']) > 0]
                en.append(js[0] if len(js) == 1 and fs[0][js[0]] and lim[js[0]][0] - 1.5 * z < r['x0'] and r['x1'] < lim[js[0]][1] + 1.5 * z and len(r['t']) < 46 and not re.search(r'[.:;]$', r['t']) and not ROTULO_DE_CUADRO.match(r['t']) and tablas._sigue(r['t'], fs[0][js[0]][0]['t']) else None)
            # lo que está arriba tiene que ser solo eso: si más arriba sigue un párrafo, el renglón es suyo
            mas = [r for w in q['bs'] for r in w if not any(r is s for s in arr) and .4 * z < min(s['y0'] for s in arr) - (r['y0'] + r['y1']) / 2 < 1.25 * z and min(r['x1'], lim[-1][1]) - max(r['x0'], lim[0][0]) > .6 * (lim[-1][1] - lim[0][0])]
            if None in en or len(set(en)) < len(en) or mas and not any(h[1] < lim[0][0] + 3 * z and h[2] > lim[-1][1] - 3 * z for h in ()):
                break
            for r, j in zip(arr, en):
                x = fs[0][j][0]
                nuevo = parrafos([[r]], None, None, None)[0][0]
                x['t'] = _unir(nuevo['t'], x['t'], [0, 0], True)
                x['it'] = list(nuevo.get('it') or ()) + list(x.get('it') or ())
                x['rs'] = [r] + list(x['rs'])
            q['bs'] = [w for w in ([r for r in w if not any(r is s for s in arr)] for w in q['bs']) if w]


def _sin_rayas_de_cuadro(q, H, z):
    """En un cuadro con rayas, la que pasa debajo de un número es del cuadro, no un subrayado."""
    for t in q['tab']:
        x0, y0, x1, y1 = t['caja']
        if sum(y0 - z < h[0] < y1 + z and min(h[2], x1) - max(h[1], x0) > 2 * z for h in H) < 3:
            continue
        for f in t['filas']:
            for c_ in f:
                for x in c_:
                    if x.get('it') and any(int(w[1]) & 2 for w in x['it']):
                        if re.search(r'[^\W\d]{3}', x['t']) and any(abs(h[1] - r['x0']) < .8 * z and abs(h[2] - r['x1']) < .8 * z and abs(h[0] - r['y1']) < .7 * z for r in x.get('rs') or () for h in H):
                            continue                             # mide lo mismo que las palabras: las subraya
                        x['it'] = [(w[0], int(w[1]) & ~2) + tuple(w[2:]) for w in x['it']]


def _pedazo_de(r, ws):
    """Una parte de un renglón escaneado, con sus palabras."""
    con = [int(w[4]) for w in ws if len(w) > 4 and cursiva.nuc(w[2])]
    m = sum(1 for v in con if v & 2)
    return dict(r, l=ws, t=' '.join(w[2] for w in ws), x0=ws[0][0], x1=ws[-1][1], n=bool(con) and all(v & 4 for v in con), su=0 if not m else 2 if m >= len(con) - (len(con) > 6) else 1)


def catalogo(q):
    """«242. B. Winograd, Depresión…» | «256. L. Hornstein, Las depresiones»: los libros de una colección, numerados, en dos columnas. Cada número con lo suyo, primero
    una columna y después la otra; no es un cuadro. Devuelve si lo era."""
    rs = [r for b in q['bs'] for r in b]
    if len(rs) < 12 or not all(r.get('l') for r in rs):
        return False
    al = sorted(r['c'] for r in rs)[len(rs) // 2]
    alt = consenso._altura
    nums = []
    for r in rs:
        for k, w in enumerate(r['l']):
            m = re.fullmatch(r'[*•·.]?(\d{1,3})[.,]', w[2])
            if m and k + 1 < len(r['l']) and re.match(r'^[A-ZÁÉÍÓÚÑ«“"¿]', r['l'][k + 1][2]) and (not k or w[0] - r['l'][k - 1][1] > .5 * al):
                nums.append((w[0], r['y0'] if not r.get('eje') else alt(r['eje'], w[0]), int(m[1])))
    grupos = []
    for x, y, n in sorted(nums):                             # por dónde empiezan
        if grupos and x - grupos[-1][-1][0] < 1.3 * al:
            grupos[-1].append((x, y, n))
        else:
            grupos.append([(x, y, n)])
    grupos = [g for g in grupos if len(g) >= 6]
    if len(grupos) != 2 or grupos[1][0][0] - grupos[0][-1][0] < 12 * al:
        return False
    for g in grupos:
        g.sort(key=lambda t: t[1])
        v = [t[2] for t in g]
        if sum(0 < b - a < 12 for a, b in zip(v, v[1:])) < .75 * (len(v) - 1):
            return False
    if not (grupos[1][0][2] > grupos[0][0][2] and sum(t[2] > grupos[0][0][2] for t in grupos[1]) > .9 * len(grupos[1])):
        return False
    corte, arriba = min(t[0] for t in grupos[1]) - .35 * al, min(g[0][1] for g in grupos) - .8 * al
    antes, izq, der = [], [], []
    for b in q['bs']:
        fuera = [r for r in b if r['y1'] < arriba + .4 * al]
        if fuera:
            antes.append(fuera)
        for r in b:
            if any(r is z for z in fuera):
                continue
            ws = [w for w in r['l'] if not (re.fullmatch(r'[•·*.,|¦\'’‘`~^°_-]{1,2}', w[2]) and -2 * al < (w[0] + w[1]) / 2 - corte < al)]      # una mota en la calle
            u, v = [w for w in ws if (w[0] + w[1]) / 2 < corte], [w for w in ws if (w[0] + w[1]) / 2 >= corte]
            for ws, donde in ((u, izq), (v, der)):
                if ws:
                    p = _pedazo_de(r, ws)
                    if r.get('eje'):
                        y = alt(r['eje'], (ws[0][0] + ws[-1][1]) / 2)
                        h = min(r['y1'] - r['y0'], 1.35 * al)
                        p.update(y0=y - h / 2, y1=y + h / 2)
                    donde.append(p)
    for v, g in ((izq, grupos[0]), (der, grupos[1])):
        v.sort(key=lambda r: (round((r['y0'] + r['y1']) / 2 / (.5 * al)), r['x0']))
        x = sorted(t[0] for t in g)[len(g) // 2]
        empezo = False
        for r in v:
            if abs(r['x0'] - x) < 1.3 * al and re.match(r'^[*•·.]?\d{1,3}[.,]', r['l'][0][2]):
                r['abre'], empezo = True, True
            elif empezo and r['x0'] > x + .8 * al:
                r['sigue'] = True
    q['bs'], q['orde'], q['lista_'] = antes + [v for v in (izq, der) if v], True, True
    return True


def _poner_tabla(base, n, caja, fuera):
    """Los renglones de la tabla «n» afuera; en el lugar del primero, su carácter."""
    puesta, out = False, []
    for b in base:
        if not any(id(l) in fuera for l in b['lines']):
            out.append(b)
            continue
        ls = []
        for l in b['lines']:
            if id(l) not in fuera:
                ls.append(l)
            elif not puesta:
                puesta = True
                if ls:
                    out.append(dict(b, lines=ls))
                    ls = []
                s = dict(text=chr(tablas.CERO + n), font='', size=10.0, flags=0, origin=(caja[0], caja[3]), bbox=tuple(caja))
                out.append(dict(type=0, bbox=tuple(caja), lines=[dict(spans=[s], dir=(1.0, 0.0), bbox=tuple(caja))]))
        if ls:
            out.append(dict(b, lines=ls))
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


def _pie_abajo(bs, alto):
    """Muchos PDF guardan primero el pie de la hoja, y el encabezado al final: cada uno va en su lugar."""
    pie = [b for b in bs if min(r['y0'] for r in b) > .9 * alto and any(max(r['y1'] for r in o) < min(r['y0'] for r in b) for o in bs)]
    cab = [b for b in bs if max(r['y1'] for r in b) < .1 * alto and any(min(r['y0'] for r in o) > max(r['y1'] for r in b) for o in bs)]
    if not pie and not cab:
        return bs
    en = {id(b) for b in pie + cab}
    otros = [r for b in bs if id(b) not in en for r in b]
    if not otros:
        return bs
    al = sorted(r['y1'] - r['y0'] for r in otros)[len(otros) // 2]
    if pie and min(r['y0'] for b in pie for r in b) - max(r['y1'] for r in otros) < .7 * al:
        pie = []                                                 # pegado al texto: no es un pie, es el final de una columna
    if cab and min(r['y0'] for r in otros) - max(r['y1'] for b in cab for r in b) < .7 * al:
        cab = []
    en = {id(b) for b in pie + cab}
    y = lambda b: (round(min(r['y0'] for r in b) / 4), min(r['x0'] for r in b))
    return sorted(cab, key=y) + [b for b in bs if id(b) not in en] + sorted(pie, key=y)


def _texto(bs, cuerpo=None):
    ps, _ = parrafos([[dict(r) for r in b] for b in bs], cuerpo)
    return formulas.CARACTER.sub(' ', ' ¶ '.join(q['t'] for q in ps))


def desorden(bs, cuerpo=None):
    """Cuánto de la página no tiene sentido: pares imposibles y mayúsculas en mitad de la oración."""
    return sentido.desorden(_texto(bs, cuerpo))


def orden_puntos(bs):
    """Qué tan bien se siguen los renglones en este orden (más es mejor)."""
    t = ' '.join(r['t'] for b in bs for r in b)
    return .8 * sentido.fluidez(t)[1] - 2 * sentido.mayusculas(t)


def en_orden(p, nuestra, bs, cajas=None, ocultas=(), base=None):
    """La página leída por columnas, si así los renglones se siguen mejor que en el orden en que la guarda el PDF."""
    if sum(len(b) for b in bs) < 6:
        return bs, False
    sueltos = [r for b in bloques(p, nuestra, unir=False, cajas=cajas, ocultas=ocultas, bs=base) for r in b]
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


def _con_formulas(g, k, al, mate, ws):
    """Las fórmulas de una hoja escaneada que conviene leer aparte: [([x0, y0, x1, y1, ¿sola?], (LaTeX, seguridad, la menor))].
    mate['todas']: un texto de matemática; si no, una que entra en el renglón («p < 0,05») ya se lee bien como texto.
    ws: las palabras de la primera lectura, en puntos."""
    out, P = [], palabras()
    for x0, y0, x1, y1, sola, _ in formulas.buscar(g):
        c = [v / k for v in (x0, y0, x1, y1)]
        alta = c[3] - c[1] > 1.55 * al
        if not (alta or mate.get('todas')) or c[2] - c[0] < .5 * al:
            continue
        yc = (c[1] + c[3]) / 2
        dentro = [w for w in ws if c[0] - 1 < (w[0] + w[2]) / 2 < c[2] + 1 and c[1] - 1 < (w[1] + w[3]) / 2 < c[3] + 1]
        reales = [w for w in dentro if formulas.es_texto(w[4], P.conocida) and w[5] >= 50]
        if reales:                                               # el renglón de las palabras manda: una fracción de pisos desparejos no lo corre
            yc = min(((w[1] + w[3]) / 2 for w in reales), key=lambda y: abs(y - yc))
        fila = sorted((w[0], w[2], w[4]) for w in dentro if abs((w[1] + w[3]) / 2 - yc) < .55 * al and (w[5] >= 50 or len(w[4]) > 4))
        while fila and len(fila[-1][2]) <= 3 and fila[-1][1] > c[2] - .6 * al:       # «∫ … dx» leído «de»: la red lo puso adentro por algo
            fila = fila[:-1]
        while fila and len(fila[0][2]) <= 3 and fila[0][0] < c[0] + .6 * al:
            fila = fila[1:]
        m = max(3, int(.12 * al * k))
        ts = formulas.partir(c[0], c[2], fila, al, P.conocida)
        for a, b in ts:
            i, d = max(0, int(a * k) - (m if a == c[0] else 0)), int(b * k) + (m if b == c[2] else 0)
            r = formulas.leer(g[max(0, int(y0) - m):int(y1) + m, i:d]) if d - i > 6 else ('', 0, 0)
            if r[0] and formulas.de_verdad(r[0], mate.get('todas')):
                l = (formulas.funciones(r[0]),) + r[1:]
                out.append(([a, c[1], b, c[3], sola and len(ts) == 1], l + (formulas.recorte(g, i, y0 - m, d, y1 + m) if formulas.dudosa(l) else None,)))
    return out


DEPURA = None


def rayas_de(p):
    """(rayas cortas de la página, fracciones que forman con lo que tienen arriba y abajo)"""
    if len(p.read_contents() or b'') > 3e6:                      # un mapa o un dibujo enorme: tarda y no es una fórmula
        return [], []
    r = formulas.trazos(p)
    return r, formulas.fracciones(r, [l['bbox'] for b in _dict(p) for l in b['lines'] if any(s['text'].strip() for s in l['spans'])]) if r else []


def formulas_digitales(p, trazos=(), rayas=(), mate=True):
    """Las fórmulas de una página digital: (cajas en puntos, [(LaTeX, seguridad, la menor)]). El PDF trae sus letras, pero no cómo van
    puestas: una red las lee de la imagen y se comprueba que estén las mismas letras. Una de un solo piso y sin signos raros se deja como texto."""
    P = palabras()
    with CANDADO:
        pix = p.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
        zs, cs, ocultas, giradas = simbolos.zonas(p, FLAGS), [], set(), []
        for b in p.get_text('rawdict', flags=FLAGS)['blocks']:
            for l in b.get('lines', ()):
                if l['dir'][0] < .9 and not p.rotation:          # un título escrito de costado en el margen no es una cuenta
                    giradas.append(l['bbox'])
                    continue
                for s in l['spans']:
                    for c in s['chars']:
                        if c['c'].strip():
                            q, t = pymupdf.Rect(c['bbox']) * p.rotation_matrix, simbolos.traducir(c['c'], s['font'])
                            z = g[max(0, int(q.y0 * 300 / 72)):int(q.y1 * 300 / 72) + 1, max(0, int(q.x0 * 300 / 72)):int(q.x1 * 300 / 72) + 1]
                            if q.width > 1 and z.size and int(z.max()) - int(z.min()) < 24:      # está en el PDF, pero no se ve
                                ocultas.add((round(q.x0, 1), round(q.y0, 1), c['c']))
                                continue
                            an = simbolos.ancho(c['c'], s['font']) * s['size']
                            cs.append((q.x0, q.x0 + an if an else q.x1, q.y0, q.y1, c['origin'][1], s['size'], t, simbolos.es_trozo(c['c'], s['font'])))
        for x, y0, y1 in formulas.barras(p):
            cerca = [c for c in cs if abs((c[2] + c[3]) / 2 - (y0 + y1) / 2) < .5 * (y1 - y0) + 2 and abs(c[0] - x) < 90]
            if cerca:
                z = max(c[5] for c in cerca)
                cs.append((x - .05 * z, x + .05 * z, y0, y1, (y0 + y1) / 2 + .3 * z, z, '|', True))
    k, cajas, leidas = 300 / 72, [], []

    def fila(v):                                                 # letras de un mismo renglón → palabras
        out = []
        for q in sorted(v):
            a = out[-1] if out else None
            if a and q[0] - a[1] < .14 * q[5] and q[6].isalpha() == a[2][-1].isalpha():
                a[1], a[2] = max(a[1], q[1]), a[2] + q[6]
            else:
                out.append([q[0], q[1], q[6]])
        return [tuple(w) for w in out]
    vistas = [[v / k for v in q[:4]] for q in formulas.buscar(g)]
    vistas = [q for q in vistas if not any(min(q[2], o[2]) - max(q[0], o[0]) > .3 * (q[2] - q[0]) and min(q[3], o[3]) - max(q[1], o[1]) > .3 * (q[3] - q[1]) for o in giradas)]
    for r in rayas:                                              # una fracción que la red no vio
        if not any(min(r[2], q[2]) - max(r[0], q[0]) > .5 * (r[2] - r[0]) and q[1] - 2 < (r[1] + r[3]) / 2 < q[3] + 2 for q in vistas):
            vistas.append([r[0] - 1, r[1], r[2] + 1, r[3]])
    vistas += formulas.sueltas(cs, vistas, trazos, P.conocida)
    filas_de = []
    for c in vistas:                                             # varios renglones de cuentas: cada uno es una fórmula
        v = [q for q in cs if c[0] - .6 < (q[0] + q[1]) / 2 < c[2] + .6 and c[1] - 1 < (q[2] + q[3]) / 2 < c[3] + 1]
        al = max([q[5] for q in v if not q[7] and q[6] not in '∫∑∏√'] or [q[5] for q in v], default=10.0)
        fs = formulas.renglones(v, [r for r in trazos if c[0] - 2 < (r[0] + r[2]) / 2 < c[2] + 2 and c[1] < r[1] < c[3]], al) if c[3] - c[1] > 1.9 * al else [v]
        for f in fs if len(fs) > 1 else ():
            filas_de.append([min(q[0] for q in f) - .5, min(q[2] + .1 * q[5] for q in f), max(q[1] for q in f) + .5, max(q[3] - .1 * q[5] for q in f)])
        if len(fs) < 2:
            filas_de.append(c)
    vistas = filas_de
    for c in vistas:
        todas = [q for q in cs if c[0] - .6 < (q[0] + q[1]) / 2 < c[2] + .6 and c[1] - 1 < (q[2] + q[3]) / 2 < c[3] + 1 or
                 q[7] and c[0] - .8 * q[5] < q[0] < c[2] + .4 * q[5] and c[1] - .6 * q[5] < (q[2] + q[3]) / 2 < c[3] + .6 * q[5]]
        al = max([q[5] for q in todas if not q[7] and q[6] not in '∫∑∏√'] or [q[5] for q in todas], default=10.0)
        renglones = collections.Counter()
        for q in todas:
            if q[5] > .8 * al and not q[7]:
                renglones[round(q[4])] += q[1] - q[0]
        peso = lambda y: renglones[y] + renglones.get(y - 1, 0) + renglones.get(y + 1, 0)
        barras = sorted((r for r in trazos if not r[3] and c[0] - 2 < (r[0] + r[2]) / 2 < c[2] + 2 and c[1] < r[1] < c[3] and r[2] - r[0] < c[2] - c[0] + 6 and
                         any(q[3] < r[1] + .35 * al and r[0] - 1 < (q[0] + q[1]) / 2 < r[2] + 1 for q in todas)), key=lambda r: r[0] - r[2])
        eje = barras[0][1] if barras else (c[1] + c[3]) / 2      # la raya de la fracción está a la altura del medio del renglón
        medios = [y for y in renglones if abs(y - .3 * al - eje) < (.3 if barras else .45) * al]
        principal = max(medios or renglones, key=peso) if renglones else None
        ws = fila([q for q in cs if principal is not None and abs(q[4] - principal) < .2 * al and q[5] > .8 * al and not q[7] and c[0] - 90 < q[0] < c[2] + 90])
        for w in [w for w in ws if w[0] < c[0] - .6 < w[1] - 1.5 or w[0] + 1.5 < c[2] + .6 < w[1]]:      # una palabra que quedó a medias
            if not formulas.es_texto(w[2], P.conocida):
                c[0], c[2] = min(c[0], w[0]), max(c[2], w[1])
            elif w[0] < c[0]:
                c[0] = min(w[1] + .5, c[2] - 1)
            else:
                c[2] = max(w[0] - .5, c[0] + 1)
        sigue = lambda w: not formulas.es_texto(w[2], P.conocida) and (len(w[2]) == 1 and w[2] not in '.,;:yoeu¿?¡!«»“”"' or w[2].isdigit() or w[2].lower() in formulas.FUNCIONES or
                                                                       not w[2].isalnum() and w[2] not in '.,;:' and not set(w[2]) & set('¿?¡!«»“”"•–'))
        tapa = lambda x0, x1: any(o is not c and min(o[2], x1) - max(o[0], x0) > 1 and o[1] < (c[1] + c[3]) / 2 < o[3] for o in vistas)
        for w in [w for w in ws if w[0] > c[2] - .6]:            # y una que se cortó antes de terminar: «∫ … d|x»
            if w[0] - c[2] > .32 * al or not sigue(w) or tapa(w[0], w[1]):
                break
            c[2] = w[1]
        for w in [w for w in ws if w[1] < c[0] + .6][::-1]:
            if c[0] - w[1] > .32 * al or not sigue(w) or w[2][-1] == ')' and not any(z[2][:1] == '(' and c[0] - 40 < z[0] < w[0] for z in ws) or tapa(w[0], w[1]):
                break
            c[0] = w[0]
        ws = [w for w in ws if min(w[1], c[2]) - max(w[0], c[0]) > .3 * (w[1] - w[0])]
        desde, hasta = c[0], c[2]
        todas = [q for q in cs if c[0] - .6 < (q[0] + q[1]) / 2 < c[2] + .6 and c[1] - 1 < (q[2] + q[3]) / 2 < c[3] + 1 or
                 q[7] and c[0] - .8 * q[5] < q[0] < c[2] + .4 * q[5] and c[1] - .6 * q[5] < (q[2] + q[3]) / 2 < c[3] + .6 * q[5]]
        primero, ultimo = min((q[0] for q in todas), default=0), max((q[1] for q in todas), default=0)
        if ws and ws[0][0] > primero + 1:                        # hay una fracción antes: no es una viñeta ni un inciso
            pass
        elif len(ws) > 1 and (ws[0][2] in tuple(simbolos.VINETA) + ('-', '–') and ws[1][0] - ws[0][1] > .2 * al):
            desde = ws[0][1] + .7                                # la viñeta no es parte de la fórmula
            ws = ws[1:]
        elif len(ws) > 2 and re.fullmatch(r'[a-z]|\d{1,2}|[ivx]{1,4}', ws[0][2]) and ws[1][2][0] in ').' and ws[2][0] - ws[1][1] > .15 * al:
            desde = ws[1][1] + .7                                # «c) d = …»: ni la letra del inciso
            ws = ws[2:]
        while len(ws) > 1 and ws[0][2] in ('.', ',', ';', ':', ')') and ws[0][0] < primero + 1:
            desde = ws[0][1] + .5                                # «b.», partido justo antes del punto
            ws = ws[1:]
        while len(ws) > 1 and ws[-1][2] in ('.', ',', ';', ':') and ws[-1][1] > ultimo - 1:
            hasta = ws[-1][0] - .5                               # ni la coma de después
            ws = ws[:-1]
        for a, b in formulas.partir(desde, hasta, ws if medios else [], al, P.conocida, [(q[0], q[1]) for q in todas]):   # sin letras a media altura, es toda una fracción
            v = [q for q in todas if (a - .6 < (q[0] + q[1]) / 2 < b + .6 if not q[7] else a - .8 * q[5] < q[0] < b + .1 * q[5])]
            if todas and not v:
                continue
            bases = [q[4] for q in v if q[5] > .72 * al and not q[7]]
            if v and not any(q[7] or not (q[6].isdigit() or q[6] in '.,;:()') for q in v) and not any(a < (r[0] + r[2]) / 2 < b and c[1] < r[1] < c[3] for r in trazos):
                continue                                         # un número, o un número con su llamada de nota
            pisos = not v or bool(bases) and max(bases) - min(bases) > .45 * al or any(q[7] for q in v)
            vuelve = any(z[0] < q[0] - .5 * al for q, z in zip(v, v[1:]))   # el PDF las guarda salteadas
            voladas = principal is not None and any(q[5] < .82 * al and not q[7] and abs(q[4] - principal) > .12 * al for q in v)   # potencias, subíndices
            rara = vuelve or voladas or any(r[3] and a - 2 < r[0] and r[2] < b + 2 and c[1] - 2 < r[1] < c[3] for r in trazos) or any(min(b, z[2]) > max(a, z[0]) and min(c[3], z[3]) > max(c[1], z[1]) for z in zs)
            if not (pisos or rara):
                continue
            if v and a != c[0]:
                a = max(a, min(q[0] for q in v) - .7)
            if v and b != c[2]:
                b = min(b, max(q[1] for q in v) + .7)
            alto = [min([c[1]] + [q[2] + .1 * q[5] for q in v if q[7]]), max([c[3]] + [q[3] - .1 * q[5] for q in v if q[7]])]
            filas = collections.defaultdict(list)
            for q in v:
                if not q[7]:
                    filas[round(q[4] / max(1, .3 * al))].append(q)
            hay, mejor, propia = formulas.contar(''.join(q[6] for q in v)), None, None
            try:                                                 # con las letras y las rayas que guarda el PDF
                propia = formulas.a_mano(v, [r for r in trazos if alto[0] - 1 < r[1] < alto[1] + 1], P.conocida) if v else None
            except formulas.NoSe:
                pass
            for m in (.12, .3, .03):                             # y con la red, que mira la imagen; si las letras no dan, otra vez con otro margen
                d = max(2, int(m * 10 * k))
                i, e = (d if a == c[0] else 1), (d if b == c[2] else 1)
                r = formulas.leer(g[max(0, int(alto[0] * k) - d):int(alto[1] * k) + d, max(0, int(a * k) - i):int(b * k) + e])
                if not r[0]:
                    continue
                dif = formulas.parecido(r[0], hay) if v else (0, 0)
                if mejor is None or dif < mejor[0]:
                    mejor = (dif, r)
                if mejor[0] == (0, 0) or propia:
                    break
            if mejor is None and propia is None:
                continue
            dif, (t, m, n) = mejor or ((9, 9), ('', 0, 0))
            if v and dif[0] and not propia:
                if 'sen' in ''.join(w[2] for f in filas.values() for w in fila(f)):
                    u = re.sub(r'(?<![\\a-zA-Z])(?:secn|scn|secm|sem|sch|sén)(?![a-z]{2})', 'sen', t)
                    if formulas.parecido(u, hay) < dif:
                        t, dif = u, formulas.parecido(u, hay)
                u = formulas.corregir(t, hay) if dif[0] else None
                if u:
                    t, dif = u, formulas.parecido(u, hay)
            if v:
                t = re.sub(r'(?<!\\)[.,;:]+$', '', t)
                m, n = (1.0, 1.0) if not dif[0] else (m * (.9 if dif[0] < 3 else .5), n)   # las mismas letras: seguro
            if v and not propia:
                u = max(v, key=lambda q: q[1])                   # la coma o el punto de después queda afuera de la fórmula
                if u[6] in '.,;:' and not t.endswith(u[6]):
                    t += u[6]
            if propia and not formulas.cerrada(propia) and not dif[0] and formulas.cerrada(t):
                propia = None
            if propia:
                igual = formulas.normal(propia) == formulas.normal(t) or not dif[0] and formulas.forma(propia) == formulas.forma(t)
                if DEPURA is not None:
                    DEPURA.append((igual, propia, t, dif))
                t, m, n = propia, 1.0 if igual or dif[0] else .95, 1.0 if igual or dif[0] else .5
            t = formulas.con_espacios(t, [' '.join(w[2] for w in fila(f)) for f in filas.values()], P.conocida)
            if not formulas.de_verdad(t, mate):
                continue
            if v:                                                # el PDF guarda las letras y las rayas: una fracción sin raya o una raíz sin su signo son una tabla o un recuadro
                aca = [r for r in trazos if a - 2 < (r[0] + r[2]) / 2 < b + 2 and alto[0] - 1 < r[1] < alto[1] + 1]
                if '\\frac' in t and not any(not r[3] for r in aca) or '\\sqrt' in t and not (any(r[3] for r in aca) or any(q[6] in '√' or q[7] for q in v)):
                    continue
                if not propia and dif[0] > max(3, .34 * sum(hay[0].values())):
                    continue                                     # la red leyó otra cosa: no era una fórmula
            cajas.append([a, alto[0], b, alto[1], principal - .3 * al if ws and medios else eje, al])
            l = (t, m, n)
            leidas.append(l + (formulas.recorte(g, a * k - 6, alto[0] * k - 6, b * k + 6, alto[1] * k + 6) if formulas.dudosa(l) else None,))
    return cajas, leidas, ocultas


_LIBC = None


def respirar():
    """Antes de cada hoja: devuelve la memoria que ya no se usa y, si a la máquina le queda poca, espera a que los otros procesos
    terminen la suya. El 1/1 una máquina se quedó sin memoria y se perdió todo lo que había leído."""
    global _LIBC
    try:
        if _LIBC is None:
            import ctypes
            _LIBC = ctypes.CDLL('libc.so.6')
        _LIBC.malloc_trim(0)
        for _ in range(10):
            with open('/proc/meminfo') as f:
                libre = next(int(x.split()[1]) for x in f if x.startswith('MemAvailable'))
            if libre > 1_500_000:
                return
            time.sleep(3 + 3 * (os.getpid() % 7) / 7)
    except Exception:
        pass


# Cuatro procesos, y cada libro grande con cuatro hojas a la vez, eran dieciséis hojas abiertas: la máquina se quedaba sin memoria.
# Entre todos los procesos se leen, como mucho, estas hojas a la vez (el semáforo se crea antes de que se dividan).
PUESTOS = multiprocessing.Semaphore((os.cpu_count() or 2) + 1)


def _torcer(rs, rayas, s, ancho, alto):
    """Los renglones y las rayas de una hoja que se leyó enderezada, en el lugar que tienen en la hoja torcida."""
    t = math.atan(s)
    co, se, cx, cy = math.cos(t), math.sin(t), ancho / 2, alto / 2
    vuelta = lambda x, y: (cx + (x - cx) * co - (y - cy) * se, cy + (x - cx) * se + (y - cy) * co)
    alt = consenso._altura
    for r in rs:
        m0, m1, al = alt(r['eje'], r['x0']), alt(r['eje'], r['x1']), r['y1'] - r['y0']
        r['l'] = [(vuelta(w[0], alt(r['eje'], w[0]))[0], vuelta(w[1], alt(r['eje'], w[1]))[0]) + tuple(w[2:]) for w in r['l']]
        r['eje'] = [vuelta(x, y) for x, y in r['eje']]
        (r['x0'], y0), (r['x1'], y1) = vuelta(r['x0'], m0), vuelta(r['x1'], m1)
        r['y0'], r['y1'] = min(y0, y1) - .53 * al, max(y0, y1) + .47 * al
    if not rayas:
        return rayas
    H = [(vuelta(x0, ya), vuelta(x1, yb), g) for x0, x1, ya, yb, g in rayas.get('h') or ()]
    V = [(vuelta(xa, y0), vuelta(xb, y1), g) for xa, xb, y0, y1, g in rayas.get('v') or ()]
    return dict(rayas, h=[[p[0], q[0], p[1], q[1], g] for p, q, g in H], v=[[p[0], q[0], p[1], q[1], g] for p, q, g in V])


def por_consenso(p, tmp, idioma='spa', capa=True, mate=None):
    with PUESTOS:
        respirar()
        return _por_consenso(p, tmp, idioma, capa, mate)


def _por_consenso(p, tmp, idioma='spa', capa=True, mate=None):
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
            sen = sentido_de(p)                                  # «Fotocopiar sin autorización es un delito», parado en el margen: cada palabra caía en un renglón
            paradas = [l['bbox'] for b in _dict(p) for l in b['lines'] for d in [(round(l['dir'][0]), round(l['dir'][1]))]
                       if sen and 0 in d and d[0] * sen[0] + d[1] * sen[1] == 0]
            for w in p.get_text('words'):
                if any(c[0] <= (w[0] + w[2]) / 2 <= c[2] and c[1] <= (w[1] + w[3]) / 2 <= c[3] for c in paradas):
                    continue
                q = pymupdf.Rect(w[:4]) * p.rotation_matrix
                vieja.append([q.x0, q.y0, q.x1, q.y1, w[4], 85.0, (w[5], 0, w[6])])
    giro = {(1, 0): 0, (0, -1): -1, (0, 1): 1, (-1, 0): 2}.get((dx, dy), 0)
    if giro:
        vieja = []
    ruta = os.path.join(tmp, f'c{num}.pgm')
    marcas, tam, hoja, tapadas, leidas, alto_letra = [], {}, [], [], [], [10.0]
    sombra = [os.environ.get('SIN_PAREJO') is None]
    torcida, sello = [0.0], []                                   # cuánto baja un renglón por cada punto que avanza; y dónde está nuestro renglón

    def imagen(dpi):
        lado = ancho * alto * (dpi / 72) ** 2
        if lado > 45e6:
            dpi = int(dpi * (45e6 / lado) ** .5)
        with CANDADO:
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            g = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
        g = np.rot90(g, giro).copy() if giro else g
        if sombra[0]:
            g = rasgos.parejo(g, dpi / 72)[0].copy()             # una foto con sombra
        rasgos.aclarar(g, dpi / 72)                              # una franja negra con letra blanca se da vuelta
        if torcida[0]:                                           # una fotocopia torcida se endereza antes de leerla
            h_, w_ = g.shape
            for x0, y0, x1, y1 in sello:                         # nuestro renglón de arriba quedaría torcido
                g[max(0, int((y0 - 2) * dpi / 72)):int((y1 + 2) * dpi / 72), max(0, int((x0 - 3) * dpi / 72)):int((x1 + 3) * dpi / 72)] = 255
            g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w_ / 2, h_ / 2), math.degrees(math.atan(torcida[0])), 1), (w_, h_), flags=cv2.INTER_CUBIC, borderValue=255)
        for m in marcas:                                         # las llamadas de nota, tapadas: ya están leídas
            x0, y0, x1, y1 = (v * dpi / 72 for v in m['caja'])
            notas.borrar(g, (x0, x1, y0, y1), max(1, dpi // 150))
        if tapadas:
            formulas.tapar(g, [c[:4] for c in tapadas], dpi / 72, alto_letra[0])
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
        if buenas(a) < max(12, .3 * sum(1 for w in a if len(w[4]) > 2)):      # ¿estará de costado o al revés?
            with CANDADO:
                letras = tinta(p)[1]
            if letras >= 150:
                from . import escaneo
                imagen(200)
                h = cv2.imread(ruta, 0)
                rot = escaneo.orientacion(h, tmp)
                if not rot and red.hay():                        # un cuadro al revés: la red lo lee para cada lado
                    h = cv2.resize(h, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
                    n0 = buenas(red.leer(h.copy(), 150 / 72, [], {}))
                    for q in (180, 90, 270):
                        if buenas(red.leer(np.rot90(h, escaneo.CUARTOS[q]).copy(), 150 / 72, [], {})) > max(1.6 * n0, n0 + 10):
                            rot = q
                            break
                if rot:
                    antes, giro = giro, (giro + escaneo.CUARTOS[rot]) % 4
                    b = lectura(0)
                    if buenas(b) > max(1.3 * buenas(a), buenas(a) + 5):
                        a, vieja = b, []
                    else:
                        giro = antes
        s = consenso.pendiente(a)
        if abs(s) > .0105:                                       # más de medio grado: derecha, las llamadas de nota y las cursivas se distinguen
            torcida[0] = s
            if not giro:
                with CANDADO:
                    sello.extend(tuple(r) for t in ('Apuntes digitales | EDI Psicología UBA', 'Apuntes digitales') for r in p.search_for(t))
            b = lectura(0)
            if buenas(b) >= .93 * buenas(a) and abs(consenso.pendiente(b)) < .5 * abs(s):
                a, vieja = b, []
            else:
                torcida[0] = 0.0
        if mate:                                                 # un texto con fórmulas: se leen aparte y en su lugar va un relleno
            hs = sorted(w[3] - w[1] for w in a if len(w[4]) > 3)
            alto_letra[0] = max(5.0, hs[len(hs) // 2]) if hs else 10.0
            e = imagen(300) / 72
            fs = _con_formulas(cv2.imread(ruta, 0), e, alto_letra[0], mate, a)[:250]
            if not fs:
                return {'nada': True}
            tapadas, leidas = [c for c, _ in fs], [r for _, r in fs]
            a = lectura(0)
            vieja = [w for w in vieja if not any(c[0] < (w[0] + w[2]) / 2 < c[2] and c[1] - 1 < (w[1] + w[3]) / 2 < c[3] + 1 for c in tapadas)]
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
            rs, dud, n, arr, pide, dist, voto = consenso.votar(ls, P, pesos, X, 1 if con_red else None, 3 if con_vieja else 2)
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
    if tapadas:
        formulas.poner(rs, tapadas, consenso._altura, (9999,))
    conf, sin = None, []
    if hoja and con_red and tercero.hay():                       # las palabras en duda y las que no existen, a tres lectores más
        h, k = hoja[0].copy(), hoja[1]
        for m in marcas:
            x0, y0, x1, y1 = (v * k for v in m['caja'])
            notas.borrar(h, (x0, x1, y0, y1), 2)
        completa = True                                          # un lector más, rápido, mira todas las palabras de la hoja
        conf, sin = tercero.revisar(rs, h, k, voto, consenso._altura, X, completa)
        conf = list(conf) + [int(completa)]
    for r in rs:
        r['l'] = [q[:4] + ((False, (num, q[4]['duda'])) if 'duda' in q[4] else ()) for q in r['l']]
    try:
        if hoja:                                                 # las celdas de los cuadros que nadie leyó
            celdas.sin_leer(rs, hoja[0], hoja[1], rasgos.dibujo(*hoja, rs), tmp, idioma)
    except Exception:
        if DEPURA is not None:
            raise
    n_notas = notas.poner(rs, marcas, lambda r, x: consenso._altura(r['eje'], x)) if marcas else 0
    try:
        cursiva.en_hoja(rs, a, hoja, consenso._altura)
    except Exception:                                            # las cursivas son un agregado: si fallan, el texto queda igual
        pass
    try:
        rasgos.en_hoja(rs, hoja, consenso._altura)               # negritas, subrayados, viñetas y el alto de la letra
    except Exception:
        if DEPURA is not None:
            raise
    rayas = None
    try:
        rasgos.capitular(rs, consenso._altura)
        rayas = rasgos.dibujo(*hoja, rs) if hoja else None
        if hoja:
            rasgos.inicial_perdida(rs, *hoja, consenso._altura)
    except Exception:
        if DEPURA is not None:
            raise
    bs = consenso.en_bloques(rs)
    orde = False
    nb = [b for g in sentido.ordenar(consenso.tramos(rs)) for b in sentido.en_bloques(g)]
    if nb and (orden_puntos(nb) > orden_puntos(bs) + 4 or sentido.mezcladas(rs)):
        bs, orde = nb, True
    if torcida[0]:                                               # los lugares, como están en la hoja
        rayas = _torcer(rs, rayas, torcida[0], *((alto, ancho) if giro % 2 else (ancho, alto)))
    tx = ' '.join(r['t'] for r in rs)
    ok = sum(1 for w in PALABRA.findall(tx) if len(w) > 2 and (X.existe(w) if X else P.conocida(w)))
    return dict(bs=bs, dud=dud, conf=conf, sin=sin, form=leidas, arr=arr, buenas=ok, lecturas=len(ls), orde=orde, red=con_red, dist=dist, notas=n_notas, giro=giro, rayas=rayas, mide=(alto, ancho) if giro % 2 else (ancho, alto))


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


PAG = re.compile(r'^\W*(?:p[áa]g(?:ina|s)?\.?\s*)?(\d{1,4})\s*(?:de|/|of)\s*\d{1,4}\W*$|^\W*p[áa]g(?:ina)?\.?\s*[-–]?\s*(\d{1,4})\W*$', re.I)      # «6 de 34», «Pág. 44»


def _de_hoja(t):
    """El número, si el renglón es solo un número de página."""
    m = NUM.match(t) or PAG.match(t)
    return int(next(g for g in m.groups() if g)) if m else None


def sacar_numeros(pags):
    """Digital: los números de página que no están en el borde. Algunos archivos los guardan en mitad de la hoja, encima del texto: se los
    reconoce porque van de uno en uno y están siempre en el mismo lugar."""
    grupos = []
    for i, q in enumerate(pags):
        for r in [r for b in q['bs'] for r in b] if q['k'] == 'd' else ():
            n = _de_hoja(r['t'])
            if n is not None:
                y = (r['y0'] + r['y1']) / 2
                g = next((g for g in grupos if abs(g[-1][2] - y) < 12 and abs(g[-1][3] - r['x0']) < 9), None)
                if g is None:
                    grupos.append([(i, n, y, r['x0'], r)])
                else:
                    g.append((i, n, y, r['x0'], r))
    out = {}
    for g in grupos:
        pares = [(a, b) for a, b in zip(g, g[1:]) if b[0] - a[0] < 4]
        alto = pags[g[0][0]]['alto']
        pocos = len(g) == 3 and len(pares) == 2 and (g[0][2] < .16 * alto or g[0][2] > .86 * alto)      # las pares a la izquierda y las impares a la derecha
        if (len(g) >= 4 and len(pares) >= 3 or pocos) and sum(0 < b[0] - a[0] == b[1] - a[1] for a, b in pares) >= (1 if pocos else .8) * len(pares):
            for i, n, _, _, r in g:
                out.setdefault(i, n)
                pags[i]['bs'] = [b for b in ([z for z in b if z is not r] for b in pags[i]['bs']) if b]
    return out


def numeros_de_escaneo(pags):
    """En un escaneo corrido, cada hoja trae el final de una página y el principio de la que sigue: el número de página queda en el medio. Son los
    números solos en su altura que crecen de a uno (o de a dos) con las hojas. Los saca; {hoja: número}."""
    can, out = [], {}
    for i, q in enumerate(pags):
        rs = [r for b in q['bs'] for r in b] if q['k'] == 'c' else []
        for r in rs:
            t = _cifras(r['t']).strip(' .-–—•|')
            if re.fullmatch(r'\d{1,4}', t):
                al, m = max(3.0, r['y1'] - r['y0']), (r['y0'] + r['y1']) / 2
                if not any(o is not r and abs((o['y0'] + o['y1']) / 2 - m) < .7 * al for o in rs):
                    can.append((i, int(t), r))
    for paso in (1, 2):
        for d, _ in collections.Counter(n - paso * i for i, n, _ in can).most_common(6):
            v = [(i, n, r) for i, n, r in can if n - paso * i == d and i not in out]
            hs = sorted({i for i, _, _ in v})
            if len(hs) < 4 or sum(b - a <= 3 for a, b in zip(hs, hs[1:])) < .6 * (len(hs) - 1):
                continue
            for i, n, r in v:
                out[i] = n
                pags[i]['bs'] = [b for b in ([z for z in b if z is not r] for b in pags[i]['bs']) if b]
    return out


DE_NOTA = re.compile(rf'^\W*(?:\d{{1,3}}[.)\s]|[{notas.CIFRA}])|\b(?:[Ii]b[ií]d|[Ii]dem|(?:ob|op|art|loc)[.,]? ?cit|p[áa]gs?\.|pp?\. ?\d|t\. ?[IVX\d]|vol\. ?[IVX\d]|[Ee]d\.)', re.I)


def encabezados(paginas):
    """Renglones que se repiten arriba o abajo de muchas páginas (título del libro, autor, capítulo): [(¿arriba?, letras, en un escaneo: altura, tamaño y hojas)]."""
    if sum(1 for bs, _ in paginas if _region(bs)) > .5 * len(paginas):
        out = _encabezados_de_escaneo(paginas)
        try:
            _encabezados_rotos(paginas)
        except Exception:
            if DEPURA is not None:
                raise
        return out
    c = collections.Counter()
    for bs, alto in paginas:
        vistos = set()
        for r in _bordes(bs, alto, 6):
            k = _norma(r['t'])
            if 4 <= len(k) <= 260:
                vistos.add((r['y0'] < .5 * alto, k))
        c.update(vistos)
    n = sum(1 for bs, _ in paginas if bs)
    piso = max(3, .06 * n)
    medio = collections.Counter()                                # «Pregunta 20» cae arriba de una hoja, pero «Pregunta 21» está en el medio: no es un encabezado
    for bs, alto in paginas:
        borde = {id(r) for r in _bordes(bs, alto, 6)}
        medio.update({_norma(r['t']) for b in bs for r in b if id(r) not in borde})
    return [(*k, None) for k, v in c.items() if v >= piso and medio[k[1]] < max(3, .5 * v)]


class Tandas(set):
    """Las hojas de un encabezado que está en un capítulo y nada más: lejos de ellas, las mismas palabras son otra cosa (el índice del libro)."""


def _encabezados_de_escaneo(paginas):
    """En un escaneo el mismo encabezado puede estar leído con una letra de diferencia («BASAGLIA», «BASACLIA»). Tiene que estar en hojas seguidas, o
    una sí y una no: «Capítulo 3» y «Referencias bibliográficas» se repiten, pero son títulos."""
    v, punta = [], set()
    for i, (bs, alto) in enumerate(paginas):
        z = _region(bs)
        letra = [r for b in bs for r in b if r.get('l') and re.search(rf'[{LET}]{{3}}', r['t'])]
        y0, y1 = min((r['y0'] for r in letra), default=0), max((r['y1'] for r in letra), default=0)
        for r in _bordes(bs, alto, 6):
            k, arriba = _norma(r['t']), r['y0'] < .5 * alto
            if r['y0'] < y0 + .6 * (r['y1'] - r['y0']) if arriba else r['y1'] > y1 - .6 * (r['y1'] - r['y0']):
                punta.add(((arriba, k), i))                      # lo primero, o lo último, que hay escrito en la hoja
            if 4 <= len(k) <= 260 and (arriba or not DE_NOTA.search(r['t'])) and not MARCA.match(r['t']):
                m = re.search(r'^\W*(\d{1,4})\b|\b(\d{1,4})\W*$', r['t'])
                v.append(((arriba, k), i, r['y0'] / alto, r.get('tam') or r['y1'] - r['y0'], int(m.group(1) or m.group(2)) if m else None))
    c = collections.Counter({k: len({x[1] for x in v if x[0] == k}) for k in {x[0] for x in v}} if len(v) < 1500 else collections.Counter(x[0] for x in v))
    grupo = {}
    firmes = [(q, difflib.SequenceMatcher(None, '', q[1])) for q, n in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:200] if n >= 2 and len(q[1]) >= 7]
    for (lado, k), n in sorted(c.items(), key=lambda x: (-x[1], x[0])):
        grupo[lado, k] = (lado, k)
        if len(k) < 7:
            continue
        for q, s in firmes:
            if q == (lado, k):
                break
            if q[0] == lado and abs(len(q[1]) - len(k)) <= 4:
                s.set_seq1(k)
                if s.real_quick_ratio() >= .86 and s.quick_ratio() >= .86 and s.ratio() >= .86:
                    grupo[lado, k] = grupo[q]
                    break
    de, puntas = collections.defaultdict(list), collections.defaultdict(set)
    for k, i, y, z, m in v:
        de[grupo[k]].append((i, y, z, m))
        if (k, i) in punta:
            puntas[grupo[k]].add(i)
    out = []
    n = sum(1 for bs, _ in paginas if bs)
    for (lado, k), x in de.items():
        hs = sorted({i for i, *_ in x})
        if len(hs) < max(3, .04 * n):                            # en un libro largo, el título de cada capítulo está arriba de las hojas de ese capítulo, nada más: una sí y una no, a la misma altura
            tandas = [[hs[0]]]
            for i in hs[1:]:
                tandas[-1].append(i) if i - tandas[-1][-1] <= 4 else tandas.append([i])
            tandas = [g for g in tandas if len(g) >= (3 if len(k) >= 7 else 5) and sorted(b - a for a, b in zip(g, g[1:]))[(len(g) - 1) // 2] <= 2]
            alturas = sorted(y for i, y, _, _ in x if any(i in g for g in tandas))
            suyas = {i for g in tandas for i in g}
            if not tandas or len(puntas[lado, k] & suyas) < .8 * len(suyas) or len(suyas) < 5 and alturas[int(.9 * (len(alturas) - 1))] - alturas[int(.1 * (len(alturas) - 1) + .5)] > .06:
                continue
            x = [q for q in x if any(q[0] in g for g in tandas)]
            out.append((lado, k, (float(np.median([y for _, y, _, _ in x])), float(np.median([z for _, _, z, _ in x])), Tandas(suyas))))
            continue
        saltos = sorted(b - a for a, b in zip(hs, hs[1:]))
        num = [(i, m) for i, _, _, m in x if m is not None]
        if len(num) > .6 * len(x) and len({m for _, m in num}) > .6 * len(num) and sum(b - a in (j - i, 2 * (j - i)) for (i, a), (j, b) in zip(num, num[1:])) < .4 * (len(num) - 1):
            continue                                             # «Cuadro 2», «Cuadro 3»: van numerados, y no es el número de página
        if saltos[int(.4 * len(saltos))] > 4 or len(k) < 7 and len(hs) < .3 * n:      # «fondo», al comienzo de tres hojas, es del texto
            continue
        out.append((lado, k, (float(np.median([y for _, y, _, _ in x])), float(np.median([z for _, _, z, _ in x])), set(hs))))
    # «Selección de las estrategias 45», «18 · Evaluación de programas»: el título de un capítulo corto, a la altura del número de la hoja
    una, doble, can = collections.defaultdict(set), collections.defaultdict(set), []
    tams = sorted(float(np.median([q.get('tam') or q['y1'] - q['y0'] for b in bs for q in b if q.get('l')])) for bs, _ in paginas if sum(bool(q.get('l')) for b in bs for q in b) >= 6)
    tipico = tams[len(tams) // 2] if tams else 0
    for i, (bs, alto) in enumerate(paginas):
        todos = sorted((q for b in bs for q in b if q.get('l')), key=lambda q: q['y0'])
        if len(todos) < 6:
            continue
        an, z = max(q['x1'] - q['x0'] for q in todos), sorted(q.get('tam') or q['y1'] - q['y0'] for q in todos)[len(todos) // 2]
        pasos = sorted(q['y0'] - p['y0'] for p, q in zip(todos, todos[1:]) if q['y0'] - p['y0'] > .6 * z)
        paso = pasos[len(pasos) // 2] if len(pasos) > 4 else 0
        borde = [r for r in _bordes(bs, alto, 4) if r.get('l')]
        for arriba in (True, False):
            rs = [r for r in borde if (r['y0'] < .5 * alto) == arriba]
            if not rs:
                continue
            y = min(r['y0'] for r in rs) if arriba else max(r['y1'] for r in rs)
            rs = [r for r in rs if (r['y0'] < y + .9 * (r['y1'] - r['y0']) if arriba else r['y1'] > y - .9 * (r['y1'] - r['y0']))]
            for r in rs:
                m = _de_hoja(_cifras(r['t']))
                de = [q for q in rs if q is not r]
                if m is None:
                    x = re.search(r'^\W*(\d{1,4})\W?\s+\D|\D\s+\W?(\d{1,4})\W*$', r['t'])
                    m, de = int(x.group(1) or x.group(2)) if x else None, [r]
                if not m:
                    continue
                una[m - i].add(i)
                doble[m - 2 * i].add(i)
                for q in de:
                    cerca = [abs(p['y0'] - q['y0']) for p in todos if (p['y0'] > q['y0'] + .7 * (q['y1'] - q['y0']) if arriba else p['y0'] < q['y0'] - .7 * (q['y1'] - q['y0'])) and min(p['x1'], q['x1']) > max(p['x0'], q['x0'])]
                    junto = min(cerca) / paso if cerca and paso else 9
                    pegado = junto < 1.25 and q['x1'] - q['x0'] > .8 * an and re.search(r'[a-záéíóúñ]', q['t']) if arriba else junto < 1.6 or bool(notas.ABRE.match(q['t']))
                    if not pegado and (q.get('tam') or q['y1'] - q['y0']) < 1.35 * max(z, tipico) and not (i == 0 and arriba and not any(_norma(p['t']) == _norma(q['t']) for p in todos if p is not q)):
                        can.append((arriba, i, m, q, alto))      # ni el primer renglón del texto, con el número en el margen, ni un título grande
    piso = max(4, .1 * n)
    igual = collections.defaultdict(list)
    for arriba, i, m, r, alto in can:                            # se marca el renglón, y no lo que dice: en la primera hoja del capítulo eso mismo es el título
        k = _norma(r['t'])
        if len(una[m - i]) < piso and len(doble[m - 2 * i]) < piso or len(k) > 90 or re.search(r'[a-záéíóúñ]-$', r['t']) or not re.match(r'^[^a-záéíóúñ]', r['t']):
            continue
        if not arriba and not any(j != i and not u and difflib.SequenceMatcher(None, _norma(q['t']), k).ratio() > .7 for u, j, _, q, _ in can):
            continue                                             # abajo, solo si en otra hoja dice casi lo mismo: puede ser el último renglón del texto
        if len(k) >= 4 or len(k) and any(j == i and u == arriba and q is not r and len(_norma(q['t'])) >= 4 for u, j, _, q, _ in can):
            r['enc'] = True
            if len(k) >= 7:
                igual[arriba, k].append((i, r['y0'] / alto, r.get('tam') or r['y1'] - r['y0']))
    for (arriba, k), v in igual.items():                         # y en las hojas donde el número no se leyó bien, si es el primer renglón
        if len({i for i, *_ in v}) >= 2 and not any(q[0] == arriba and q[1] == k for q in out):
            out.append((arriba, k, (float(np.median([y for _, y, _ in v])), float(np.median([z for *_, z in v])), Tandas(i for i, *_ in v), True)))
    if out:                                                      # las respuestas de un cuestionario, «TD D N A TA», están arriba de la hoja, y en todos los demás renglones
        son, medio = {q[1] for q in out}, collections.Counter()
        for bs, alto in paginas:
            borde = {id(r) for r in _bordes(bs, alto, 6)}
            medio.update(k for b in bs for r in b if id(r) not in borde for k in [_norma(r['t'])] if k in son)
        out = [q for q in out if medio[q[1]] < max(3, .5 * len(q[2][2]))]
    for lado in (True, False):                                   # un formulario que se repite («Herramientas / Regla o cinta / métrica») no es un encabezado
        v = [q for q in out if q[0] == lado]
        if len(v) > 2:
            hojas_ = collections.Counter(i for _, _, d in v for i in d[2])
            varias = {i for i, m in hojas_.items() if m >= 3}
            if len(varias) >= 3 and len(varias) < .6 * n:
                out = [q for q in out if q[0] != lado or len(q[2][2] & varias) < .6 * len(q[2][2])]
    return out


LARGAS = re.compile(r'[a-záéíóúñü]{5,}')


def _encabezados_rotos(paginas):
    """El encabezado de una hoja muy gastada se lee distinto cada vez («Lucia A concepto, enfoques, controversias y métodos», «da evolutiva: concepto, enfoques…»),
    pero sus palabras se repiten arriba de las hojas vecinas, y casi no están en el texto. Marca esos renglones."""
    n = sum(1 for bs, _ in paginas if bs)
    if n < 8:
        return 0
    largas = lambda t: [_sin_tilde(w) for w in LARGAS.findall(t.lower())]
    tope, resto, nt, nr, filas = collections.Counter(), collections.Counter(), 0, 0, []
    for i, (bs, alto) in enumerate(paginas):
        rs = sorted((r for b in bs for r in b if r.get('l')), key=lambda r: r['y0'])
        if len(rs) < 6:
            continue
        y, h = rs[0]['y0'], float(np.median([r['y1'] - r['y0'] for r in rs]))
        f = [r for r in rs[:6] if r['y0'] < y + 1.1 * h and r['y1'] < .17 * alto]
        if f and not LARGAS.search(' '.join(r['t'] for r in f).lower()):      # arriba de todo, solo el número
            y2 = min((r['y0'] for r in rs if not any(r is x for x in f)), default=None)
            if y2 is not None and y2 < y + 4 * h:
                f = [r for r in rs[:8] if y2 - 1 <= r['y0'] < y2 + 1.1 * h and r['y1'] < .17 * alto]
        if not f:
            continue
        filas.append((i, f, alto))
        tope.update(set(largas(' '.join(r['t'] for r in f))))
        nt += 1
        for r in rs:
            if not any(r is x for x in f):
                resto.update(set(largas(r['t'])))
                nr += 1
    H = {t for t, k in tope.items() if k >= max(4, .06 * n) and k / max(1, nt) > 10 * (resto[t] + 1) / max(1, nr)}
    if len(H) < 2:
        return 0
    de = {}
    for i, f, alto in filas:
        ws = largas(' '.join(r['t'] for r in f))
        si = [max((x for x in H if x == w or len(w) > 6 and abs(len(w) - len(x)) < 3), key=lambda x: difflib.SequenceMatcher(None, w, x).ratio(), default='') for w in ws]
        si = [x if x and (x == w or difflib.SequenceMatcher(None, w, x).ratio() > .78) else '' for w, x in zip(ws, si)]
        m = sum(len(w) for w, x in zip(ws, si) if x)
        if len(set(si) - {''}) >= 2 and len(ws) <= 14 and m >= (.45 if sum(map(bool, si)) >= 3 else .5) * sum(map(len, ws)) and not re.search(r'\b(?:cuadro|tabla|figura|gr[áa]fico|l[áa]mina|anexo)\s*(?:n[º°]\s*)?\d', f[0]['t'][:25], re.I):
            de[i] = (set(si) - {''}, f, f[0]['y0'] / alto, float(np.median([r.get('tam') or r['y1'] - r['y0'] for r in f])))
    k = 0
    for i, (s, f, y, z) in de.items():
        cerca = [de[j] for j in range(i - 6, i + 7) if j != i and j in de and len(de[j][0] & s) >= min(2, len(s))]
        if i == 0 or len(cerca) < 2:
            continue
        ys, zs = float(np.median([x[2] for x in cerca])), float(np.median([x[3] for x in cerca]))
        if abs(y - ys) > .025 or z > 1.15 * zs or not any(j in de and len(de[j][0] & s) >= 1 for j in (i - 1, i - 2, i - 3, i - 4)) and (z > 1.04 * zs or abs(y - ys) > .012):
            continue                                             # donde empieza el capítulo, eso mismo es el título
        for r in f:
            r['enc'] = True
        k += 1
    return k


def _region(bs):
    """En un escaneo, de dónde a dónde va lo escrito (la hoja puede tener mucho margen): (arriba, abajo). None: es un digital, o tiene poco."""
    rs = [r for b in bs for r in b if r.get('l')]
    if len(rs) < 6:
        return None
    return min(r['y0'] for r in rs), max(r['y1'] for r in rs)


def _bordes(bs, alto, cuantos=2):
    rs = [r for b in bs for r in b]
    if len(rs) < 4:                                              # una hoja casi vacía: en un escaneo, lo que está bien en la punta
        return [r for r in rs if r.get('l') and (r['y1'] < .09 * alto or r['y0'] > .93 * alto)]
    arriba = sorted(rs, key=lambda r: r['y0'])[:cuantos]
    abajo = sorted(rs, key=lambda r: -r['y1'])[:cuantos]
    a, d = .16 * alto, .86 * alto
    z = _region(bs)
    if z:
        a, d = max(a, z[0] + .1 * (z[1] - z[0])), min(d, z[1] - .1 * (z[1] - z[0]))
    return [r for r in arriba if r['y1'] < a] + [r for r in abajo if r['y0'] > d]


SELLO = re.compile(r'^\W*\d{1,2}[/.-]\d{1,2}[/.-](?:\d{2}|\d{4})(?:\s+\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)?\W*$')      # «21/03/13 15:21»: la fecha que le pone la cámara o la impresora


MARCA = re.compile(r'^\W*(?:Copyrighted\s*mat\w*|Material\s+protegido\b.{0,30}|[eoacé]?brar[yv]|Converted by Total Image Converter.{0,70}|\(?no stamps are applied by registered version.{0,12}|(?:Scanned|Escaneado|Digitalizado)\s+(?:by|with|con|por)\s.{2,40}|(?:Tap)?CamScanner|Hidden page|Página ocultada?)\W*$', re.I)      # lo que le pone el programa del que salió la copia


def _solo(r, rs):
    """¿El número está solo en su altura, y afuera del texto? (En un escaneo, lo que lo distingue de un dato de un cuadro.)"""
    al = max(3.0, r['y1'] - r['y0'])
    m = (r['y0'] + r['y1']) / 2
    otros = [q for q in rs if q is not r and _de_hoja(q['t']) is None]
    an = max((q['x1'] - q['x0'] for q in otros), default=0)
    largos = [q for q in otros if q['x1'] - q['x0'] > .6 * an]
    if len(largos) >= 6 and (r['x0'] > float(np.percentile([q['x1'] for q in largos], 92)) + .5 * al or r['x1'] < float(np.percentile([q['x0'] for q in largos], 8)) - .5 * al):
        return True                                              # en el margen, a la altura del primer renglón o del último
    if any(abs((q['y0'] + q['y1']) / 2 - m) < .6 * al and q['x0'] < r['x1'] + 9 * al and q['x1'] > r['x0'] - 9 * al for q in otros):
        return False
    col = [q for q in otros if q['x1'] > r['x0'] - 2 * al and q['x0'] < r['x1'] + 2 * al and len(q['t']) > 3]
    return all(q['y0'] > m for q in col) or all(q['y1'] < m for q in col)


def _cifras(t):
    """El número de página, aunque una parte se haya leído como una llamada de nota: «¹⁷ 70» → «170»."""
    m = re.fullmatch(rf'([{notas.CIFRA}]{{1,3}})\s?(\d{{0,3}})', t.strip(' .-–—'))
    if not m:
        return t
    a, b = notas.numero(m.group(1)), m.group(2)
    if '*' not in a and b and (a.endswith(b) or b.startswith(a)):      # «¹¹² 12»
        return max(a, b, key=len)
    return t if '*' in a else a + (b[1:] if b and a[-1] == b[0] else b)


def sacar_bordes(bs, alto, repetidos, hoja=0):
    """Saca de la página los encabezados repetidos y el número de página. Devuelve (bloques, número impreso o None)."""
    fuera, numero = set(), None
    for r in _bordes(bs, alto, 6):
        k = _norma(r['t'])
        if r.get('enc'):
            fuera.add(id(r))
            m = re.match(r'^\W*(\d{1,4})\s', r['t']) or re.search(r'(?:^|\s)(\d{1,4})\W*$', _cifras(r['t']))      # «PRUEBA PERICIAL 42», o el número solo
            if m and numero is None:
                numero = int(m.group(1))
            continue
        def es(d):                                               # el título del capítulo dice lo mismo que el encabezado de sus hojas, pero es más grande, o está más abajo en la primera de ellas
            if d is None:
                return True
            y, z, hs = d[:3]
            if not any(abs(hoja - i) <= (3 if isinstance(hs, Tandas) else 8) for i in hs):
                return False
            if len(d) > 3 and any((q['y0'] < r['y0'] - .7 * (r['y1'] - r['y0']) if r['y0'] < .5 * alto else q['y1'] > r['y1'] + .7 * (r['y1'] - r['y0'])) for b in bs for q in b if q.get('l')):
                return False
            if hoja - 1 in hs or hoja - 2 in hs:
                return True
            return (r.get('tam') or r['y1'] - r['y0']) <= 1.25 * z and (r['y0'] / alto < y + .035 or any(
                abs(q['y0'] + q['y1'] - r['y0'] - r['y1']) < 1.4 * (r['y1'] - r['y0']) and _de_hoja(q['t']) is not None for b in bs for q in b))
        if 4 <= len(k) <= 270 and any((k == q or (abs(len(k) - len(q)) <= 6 and
                                                 difflib.SequenceMatcher(None, k, q).ratio() >= .84)) and es(d) for lado, q, d in repetidos if lado == (r['y0'] < .5 * alto)):
            fuera.add(id(r))
            m = re.match(r'^\W*(\d{1,4})\s', r['t']) or re.search(r'\s(\d{1,4})\W*$', r['t'])
            if m and numero is None:
                numero = int(m.group(1))
    sale = [r for b in bs for r in b if id(r) in fuera]
    for r in _bordes(bs, alto, 6) if sale else ():               # un pedazo del mismo encabezado, que en una hoja torcida quedó más arriba o más abajo
        k, arriba = _norma(r['t']), r['y0'] < .5 * alto
        if id(r) not in fuera and r.get('l') and len(k) >= 2 and any(abs(q['y0'] - r['y0']) < 1.7 * (q['y1'] - q['y0']) and (q['x0'] > r['x1'] - 1 or q['x1'] < r['x0'] + 1) for q in sale) and any(
                lado == arriba and len(q) > len(k) and k in q for lado, q, d in repetidos):
            fuera.add(id(r))
    z = _region(bs)
    todos = [r for b in bs for r in b]
    for quedan in (bs, [[r for r in b if id(r) not in fuera] for b in bs]):      # el número de página, en la punta de la hoja o junto al encabezado
        v = [r for b in quedan for r in b]
        punta = {id(r) for r in sorted(v, key=lambda r: r['y0'])[:2] + sorted(v, key=lambda r: -r['y1'])[:2]} if z else ()
        for r in _bordes(quedan, alto, 4 if z else 2):
            n = _de_hoja(_cifras(r['t']) if z else r['t'])
            if z and n is not None and sum(q is not r and bool(re.fullmatch(r'\W?\d{1,4}\W?', q['t'])) and abs(q['x1'] - r['x1']) < 1.1 * (r['y1'] - r['y0']) for q in todos) >= 3:
                continue                                         # una columna de números: las páginas de un índice, o un cuadro
            if n is not None and id(r) not in fuera and (not z or (r['y1'] < .16 * alto or r['y0'] > .86 * alto) and id(r) in punta or _solo(r, [q for q in todos if id(q) not in fuera])):
                fuera.add(id(r))
                numero = n
            elif z and (SELLO.match(r['t']) or MARCA.match(r['t'])):
                fuera.add(id(r))
    if not fuera:
        return bs, None
    out = [[r for r in b if id(r) not in fuera] for b in bs]
    return [b for b in out if b], numero


FINAS, ANCHAS = set("iíìïljtrfI.,;:!¡|'’‘()[]-·"), set('mwMWÑ@%—…')


def _medida(t):
    return sum(.55 if c in FINAS else 1.55 if c in ANCHAS else .6 if c == ' ' else 1.25 if c.isupper() else 1.0 for c in t)


def _primera(r):
    """Cuánto ocupa la primera palabra del renglón, con su espacio."""
    return (r['x1'] - r['x0']) * _medida(r['t'].split(' ')[0] + ' ') / max(.5, _medida(r['t']))


def _corte_a_proposito(b, i, der, ancho, fino=False):
    """¿El renglón de antes se cortó a propósito? Si la primera palabra de este entraba en lo que sobró, no es un párrafo que sigue:
    es una lista sin viñetas, una dirección, un verso. Un texto angosto al lado de un dibujo no cuenta: ahí el margen es otro."""
    a, r = b[i - 1], b[i]
    entra = _primera(r)
    hueco = der - a['x1']
    alto = max(1, r['y1'] - r['y0'])
    margen = .1 * ancho if not fino or not re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']) else .012 * ancho + .35 * alto      # en un digital las medidas son exactas
    if hueco < entra + margen or a['t'].endswith('-') and not (fino and hueco > entra + .2 * ancho) or len(r['t']) < 2 or r['y0'] < a['y0'] + .5 * (a['y1'] - a['y0']):   # o es el mismo renglón, muy separado
        return False
    cerca = [x['x1'] for x in (b[i - 2:i - 1] if i > 1 else []) + [r]]
    if any(abs(a['x1'] - x) < (.025 * ancho if not fino else .26 * alto) for x in cerca):
        return False
    if re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']) and not (fino and re.match(r'^\d+(?:[.,]\d+)?\s+[a-záéíóúñ]', r['t']) and not FIN.search(a['t'])):      # «60 ratificaciones» sigue la oración
        return not re.search(r'(?:^|\s)(?:[A-ZÁÉÍÓÚÑ]\.|de|del|la|el|los|las|y|e|o|en|a|por|con|para|que|se|al|un|una)$', a['t'])
    if fino and i > 1 and len(a['t'].split()) <= 2 and not FIN.search(b[i - 2]['t']) and b[i - 2]['x1'] > der - .12 * ancho:      # la palabra que no entró en el renglón de arriba
        return False
    return not re.search(r'[,;]$', a['t']) and hueco > entra + .2 * ancho and not re.search(r'(?:^|\s)(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|que|se|al|un|una|su|sus|no|es)$', a['t'])


COLGADA = re.compile(r'(?:^|\s)(?:de|del|la|el|los|las|lo|y|e|en|al|por|con|para|que|se|un|una|su|sus|sobre|entre|como|sin|desde|hasta|según|the|of|and|to|in|a)$|[.,;:]\s[A-Za-z]\)$')      # una oración no termina así: sigue en otro renglón


COLGADA_M = re.compile(r'(?:^|\s)(?:DE|DEL|LA|EL|LOS|LAS|LO|Y|EN|AL|POR|CON|PARA|QUE|SE|UN|UNA|SU|SUS|SOBRE|ENTRE|COMO|SIN|DESDE|HASTA|SEGÚN|THE|OF|AND|TO|IN|FOR)$')
GUION = re.compile(r'^([-–—−‒―·])\s?(?=\w|[¿¡«“"(])')


def _cuelga(t):
    """¿El renglón queda a mitad de camino («… y», «… de», «APOYO /»)? Lo que sigue es parte de lo mismo."""
    return bool(COLGADA.search(t) or re.search(r'[-,;/&+=(]$', t) or COLGADA_M.search(t))


def _francesa(bs, esc=False):
    """La sangría francesa de cada bloque (bibliografías, listas: el primer renglón de cada ítem va afuera y los que siguen, adentro):
    la x de adentro, o None. Si un bloque solo no alcanza para saberlo, se mira cómo van los otros de la página."""
    v = []
    for b in bs:
        alto = max(1, sorted(r['y1'] - r['y0'] for r in b)[len(b) // 2])
        izq = min(r['x0'] for r in b)
        ds = sorted(r['x0'] for r in b if izq + .8 * alto < r['x0'] < izq + 8 * alto)
        x = ds[len(ds) // 2] if ds else None
        if x is None or sum(abs(z - x) < .5 * alto for z in ds) < .8 * len(ds) or sum(izq + .5 * alto < r['x0'] < izq + .8 * alto for r in b) > .2 * len(b):
            v.append((None, izq, x, alto))
            continue
        si = no = 0
        for a, r in zip(b, b[1:]):
            fin = FIN.search(a['t'])
            if r['x0'] < izq + .5 * alto:
                no += not fin and not (esc and _negra(r, 0) and not _negra(a, -1)) and not (esc and re.search(r'\d[a-z]?[)\]]?$', a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ]', r['t']))      # afuera, en mitad de la oración: es un párrafo común; «…Brain 101:403, 1978» termina una entrada
            elif abs(r['x0'] - x) < .5 * alto:
                si += (not fin) + (a['x0'] > izq + .8 * alto)    # adentro, en mitad de la oración o después de otro de adentro
        v.append((True if si and si > 3 * no else None if si or no else False, izq, x, alto))
    return [x if s or s is False and any(t and abs(i - izq) < alto and abs(y - x) < .6 * alto for t, i, y, _ in v) else None for s, izq, x, alto in v]


def _negra(r, k):
    """¿La palabra «k» del renglón está en negrita?"""
    w = (r.get('l') or [()])[k]
    return len(w) > 4 and bool(int(w[4]) & 4)


def _paso(bs):
    """De un renglón al que sigue, en casi toda la página, aunque el PDF guarde cada renglón por su lado. 0: no se sabe."""
    dy = [r['y0'] - a['y0'] for b in bs for a, r in zip(b, b[1:]) if r['y0'] > a['y0'] + 2]
    dy += [q[0]['y0'] - b[-1]['y0'] for b, q in zip(bs, bs[1:]) if 2 < q[0]['y0'] - b[-1]['y0'] < 2.6 * (b[-1]['y1'] - b[-1]['y0'])]
    dy.sort()
    return dy[len(dy) // 2] if len(dy) >= 3 else 0


def _por_items(bs):
    """Digital: el PDF corta los bloques donde cambia la sangría, y en una bibliografía eso cae en mitad de cada ítem. Los bloques seguidos
    de una columna que van con sangría francesa se vuelven a cortar: uno por ítem."""
    paso = _paso(bs)
    if not paso:
        return bs
    out, i = [], 0
    while i < len(bs):
        j, izq = i, min(r['x0'] for r in bs[i])
        while j + 1 < len(bs):
            a, r = bs[j][-1], bs[j + 1][0]
            al = max(1, a['y1'] - a['y0'])
            if not (.5 * al < r['y0'] - a['y0'] < 1.22 * paso + 1 and abs(a['c'] - r['c']) < .08 * max(a['c'], r['c']) and abs(min(x['x0'] for x in bs[j + 1]) - izq) < 6 * al and a['n'] == r['n']):
                break
            j += 1
            izq = min(izq, min(x['x0'] for x in bs[j]))
        tira = [r for b in bs[i:j + 1] for r in b]
        x = _francesa([tira])[0] if j > i and len(tira) >= 3 else None
        if x is None:
            out += bs[i:j + 1]
        else:
            act = []
            for a, r in zip([None] + tira, tira):
                if act and r['x0'] < izq + .5 * (r['y1'] - r['y0']) and (FIN.search(a['t']) or re.match(r'^[^a-záéíóúüñ]', r['t'])):
                    out.append(act)
                    act = []
                act.append(r)
            out.append(act)
        i = j + 1
    return out


def _rotulo(t):
    """Qué clase de rótulo abre el renglón: «E:» (quién habla), «MÁRGENES:», «Ejercicio 3», «ARTÍCULO 22»… o None."""
    if re.match(r'^[A-ZÁÉÍÓÚÑ]{1,3}\d?\s?[:]\s?[-–—_]?', t) or re.match(r'^[A-ZÁÉÍÓÚÑ]{1,2}\s?[.]\s?[-–—_]\s', t):
        return 'habla'
    if re.match(r'^[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ ]{3,40}:', t):
        return 'mayúsculas'
    m = re.match(r'^(Ejercicio|EJERCICIO|Art[íi]culo|ART[ÍI]CULO|Art\.|ART\.|Unidad|UNIDAD|M[óo]dulo|M[ÓO]DULO|Clase|CLASE|Te[óo]rico|TE[ÓO]RICO)\s*(?:N\S{0,2}\s*)?[\dIVXLC]+', t)
    return m.group(1).lower() if m else None


def _en_punta(a, r, hoja, lleno, cerca=()):
    """¿Dos renglones seguidos van los dos al medio, o los dos a la derecha, y el de arriba se cortó a propósito (lo que sigue entraba)?
    Si los dos miden casi lo mismo, lo dicen los de al lado («cerca»)."""
    alto = max(1, a['y1'] - a['y0'])
    if abs(a['x0'] - r['x0']) < .8 * alto and not any(abs(z['x0'] - a['x0']) > .8 * alto and abs(z['y0'] - a['y0']) < 3 * alto and (
            abs(z['x1'] - a['x1']) < .2 * alto and abs(z['x1'] - r['x1']) < .2 * alto or abs(z['x0'] + z['x1'] - a['x0'] - a['x1']) < .4 * alto and abs(z['x0'] + z['x1'] - r['x0'] - r['x1']) < .4 * alto) for z in cerca):
        return False
    if not (abs(a['x1'] - r['x1']) < .4 * alto and min(a['x0'], r['x0']) > hoja + 2 * alto or abs((a['x0'] + a['x1']) - (r['x0'] + r['x1'])) < .8 * alto and max(a['x0'], r['x0']) > hoja + 2 * alto):
        return False
    return a['x1'] - a['x0'] + (r['x1'] - r['x0']) * (len(r['t'].split(' ')[0]) + 1) / max(1, len(r['t'])) < .9 * lleno or a['n'] != r['n']


def _columna(r, largos):
    """Los márgenes de la columna donde está el renglón (izquierdo, derecho), según los renglones largos que tiene arriba y abajo; o None."""
    col = [z for z in largos if z is not r and min(z['x1'], r['x1']) - max(z['x0'], r['x0']) > .5 * (r['x1'] - r['x0'])]
    if len(col) < 3:
        return None
    return sorted(z['x0'] for z in col)[len(col) // 6], sorted(z['x1'] for z in col)[-1 - len(col) // 6]


def _justificado(largos):
    """¿El texto de la página llega parejo al margen derecho? Entonces, un renglón que no llega es el último de su párrafo."""
    if len(largos) < 8:
        return False
    ok = 0
    for r in largos:
        c = _columna(r, largos)
        ok += bool(c) and abs(r['x1'] - c[1]) < (.45 if r['t'].endswith('-') else .26) * (r['y1'] - r['y0'])      # algunos PDF cuentan el espacio que queda al final
    return ok > .72 * len(largos)


def _termina(a, r, cerca, largos):
    """En una página justificada: el renglón «a» no llega al margen, así que ahí termina un párrafo. No cuenta si los de al lado terminan en
    el mismo lugar (una cita, con sus propios márgenes)."""
    alto = max(1, a['y1'] - a['y0'])
    c = _columna(a, largos)
    if not c or a['x1'] > c[1] - .6 * alto or a['x0'] > c[0] + 5 * alto or a['t'].endswith('-'):
        return False
    if a['x1'] + _primera(r) > c[1] + .1 * alto:                 # lo que sigue no entraba: puede ser un párrafo sin justificar en una hoja que sí lo está
        v = [z for z in largos if z is not a and abs(z['x0'] - a['x0']) < 5 * alto and 0 < a['y0'] - z['y0'] < 3.4 * max(alto, r['y0'] - a['y0'])]
        if not v or sum(z['x1'] > c[1] - (.5 if z['t'].endswith('-') else .3) * alto for z in v) < .6 * len(v):
            return False
    return not any(abs(z['x1'] - a['x1']) < .26 * alto for z in cerca if z is not a) and r['y0'] > a['y0'] + .5 * alto


def _parejos(b, i, der):
    """Los renglones de arriba y de abajo llegan todos justo al margen y el de antes no: ahí termina un párrafo."""
    a = b[i - 1]
    al = max(1, a['y1'] - a['y0'])
    v = [abs(z['x1'] - der) < .1 * al for z in b[max(0, i - 3):i - 1] + b[i:i + 3] if not z['t'].endswith('-')]
    return a['x1'] < der - .6 * al and len(v) >= 2 and sum(v) >= max(2, .66 * len(v)) and b[i - 2 if i > 1 else i]['x1'] > der - .1 * al


def _corrido(a, r, largos):
    """¿El renglón «a» va corrido a la derecha de la hoja (un autor, una fecha) y el que sigue, no?"""
    alto = max(1, a['y1'] - a['y0'])
    if abs(a['x0'] - r['x0']) < .8 * alto:
        return False
    c = _columna(a, largos)
    if not c:
        return False
    w = c[1] - c[0]
    return a['x0'] - c[0] > .3 * w and not (a['x1'] > c[1] - .02 * w and r['x1'] > c[1] - .02 * w and r['x0'] - c[0] > .1 * w)


def _es_bloque(rs, t):
    """Un párrafo metido para adentro de los dos lados (una cita, una definición) o una ficha de bibliografía: los renglones empiezan parejos. En lo que va al medio,
    lo que empieza parejo es la mitad de cada renglón."""
    if len(rs) < 2:
        return False
    al = max(1.0, float(np.median([r["y1"] - r["y0"] for r in rs])))
    x0, x1 = [r['x0'] for r in rs], [r['x1'] for r in rs]
    if ENTRADA.match(t) and min(x0[1:]) > x0[0] + .6 * al and max(x0[1:]) - min(x0[1:]) < .5 * al:
        return True
    k = 1 if len(rs) > 2 else 0                                  # el primero puede tener su sangría
    izq = max(x0[k:]) - min(x0[k:])
    med = [(a + b) / 2 for a, b in zip(x0, x1)]
    med = max(med[k:]) - min(med[k:])
    if izq < .35 * al and med > 1.3 * izq + .25 * al:
        return True
    return len(rs) > 3 and izq < .5 * al and max(x1[:-1]) - min(x1[:-1]) < .5 * al and abs(x0[0] - min(x0[1:])) < 2.5 * al


def alinear(ps, bs, ancho):
    """Anota en cada párrafo si en la hoja va al medio ('c') o a la derecha ('d'). Se compara con los márgenes de su columna."""
    todos = [r for b in bs for r in b if not formulas.CARACTER.fullmatch(r['t']) and not tablas.CARACTER.fullmatch(r['t'])]
    if not todos:
        return
    largo = max(r['x1'] - r['x0'] for r in todos)
    largos = [r for r in todos if r['x1'] - r['x0'] > .6 * largo and r['x1'] - r['x0'] > .22 * ancho]
    parejos = {}

    def parejo(z):                                               # ¿empieza donde empiezan otros tres renglones o más?
        if id(z) not in parejos:
            parejos[id(z)] = sum(abs(y['x0'] - z['x0']) < .2 * max(1.0, z['y1'] - z['y0']) for y in todos) >= 4
        return parejos[id(z)]
    cajas = collections.defaultdict(list)
    for r in todos:
        if isinstance(r.get('celda'), tuple) and r['celda'][0] == 'recuadro':
            cajas[r['celda']].append(r)
    for q in ps:
        rs = q.get('rs') or ()
        if not rs or len(rs) > 14:
            continue
        x0, x1, al = min(r['x0'] for r in rs), max(r['x1'] for r in rs), max(1.0, rs[0]['y1'] - rs[0]['y0'])
        caja = [r for r in cajas.get(rs[0].get('celda'), ()) if not any(r is z for z in rs)] if isinstance(rs[0].get('celda'), tuple) else ()
        if len(caja) >= 3:                                       # un título al medio de su recuadro
            a, d = min(r['x0'] for r in caja), max(r['x1'] for r in caja)
            if len(rs) < 4 and all(abs((r['x0'] + r['x1']) / 2 - (a + d) / 2) < .02 * (d - a) for r in rs) and all(r['x0'] - a > .08 * (d - a) for r in rs) and sum(r['x1'] - r['x0'] > .8 * (d - a) for r in caja) >= 2:
                q['al'] = 'c'
                continue
        col = [r for r in largos if min(r['x1'], x1) - max(r['x0'], x0) > .5 * (x1 - x0) and not any(r is z for z in rs)]
        if len(col) >= 3:
            a, d = sorted(r['x0'] for r in col)[len(col) // 6], sorted(r['x1'] for r in col)[-1 - len(col) // 6]
            if len(col) < 8:
                a = min(r['x0'] for r in col)
        elif largo < .75 * ancho and len(largos) < 3:            # una carátula: los márgenes de la hoja
            a, d = .1 * ancho, .9 * ancho
        else:
            continue
        w = d - a
        if w < .2 * ancho or x1 > d + .05 * w:
            continue
        ss = collections.Counter(round(z[0]['x0'] - a) for z in ([x['rs'] for x in ps if x.get('rs')]) if .8 * al < z[0]['x0'] - a < .16 * w)
        sang = next((s for s, n in ss.most_common(1) if n >= 2), 0)
        # el lugar donde empiezan otros renglones es una sangría, no una alineación
        pares_ = lambda r: [z for z in todos if abs(z['x0'] - r['x0']) < (.3 if abs(z['y0'] - r['y0']) < 8 * al else .2) * al and abs(z['c'] - r['c']) < (.2 if abs(z['y0'] - r['y0']) < 8 * al else .1) * r['c'] and bool(z['n']) == bool(r['n']) and not any(z is k for k in rs)]
        sangria = lambda r: (lambda v: len(v) >= 3 and (r['x1'] - r['x0'] > .7 * w or sum(abs(z['x0'] + z['x1'] - r['x0'] - r['x1']) > al for z in v) >= 2))(pares_(r))      # y no todos del mismo largo: los títulos al medio también empiezan parejos
        if re.match(rf'^(?:[{simbolos.VINETA}–—-]\s|\d{{1,3}}[.)]\s|[a-z][.)]\s)', q['t']) or notas.ABRE.match(q['t']):
            continue
        if len(rs) == 1 and FIN.search(q['t']) and x1 - x0 > .5 * w and .8 * al < x0 - a < 3.4 * al and not q.get('tit') and any(
                len(x.get('rs') or ()) > 1 and x is not q and abs(x['rs'][0]['x0'] - x0) < .35 * al and abs(x['rs'][1]['x0'] - a) < .6 * al and abs(x['c'] - q['c']) < .07 * q['c'] for x in ps):
            continue                                             # una oración de un solo renglón, con la sangría de los otros párrafos
        if len(rs) >= 4 and sum(r['x1'] - r['x0'] > .92 * w for r in rs) >= .6 * len(rs):
            continue                                             # renglones llenos, de margen a margen
        if _es_bloque(rs, q['t']) and x0 - a < .3 * w:
            continue
        if sang and len(rs) < 5 and all(abs((r['x0'] + r['x1']) / 2 - (a + sang + d) / 2) < .004 * w for r in rs) and any(r['x0'] - a > 1.3 * sang for r in rs):
            q['al'] = 'c'                                        # al medio, pero de un renglón con sangría: así lo centra el Word
        elif all(abs((r['x0'] + r['x1']) / 2 - (a + d) / 2) < .022 * w for r in rs) and any(r['x0'] - a > .06 * w for r in rs) and not all(sangria(r) for r in rs):
            q['al'] = 'c'
        elif len(rs) < 4 and all(abs((r['x0'] + r['x1']) / 2 - (a + d) / 2) < .006 * w for r in rs) and any(r['x0'] - a > .02 * w for r in rs) and not any(sangria(r) for r in rs):
            q['al'] = 'c'                                        # un título al medio, casi tan largo como el renglón
        elif any(z['x1'] < x0 + 1 and not (len(col) >= 8 and z['x1'] < a + 1) and z['y1'] > rs[0]['y0'] + 2 and z['y0'] < rs[-1]['y1'] - 2 for z in todos) or isinstance(rs[0].get('celda'), tuple) and rs[0]['celda'][0] == 'recuadro':
            continue                                             # tiene texto a la izquierda, a su altura: es la otra columna; o está adentro de un recuadro
        elif sum(a - 1 < z['x0'] and z['x0'] - a > .08 * w and d - z['x1'] > .08 * w and z['x1'] - z['x0'] < .5 * w and abs((z['x0'] + z['x1']) / 2 - (a + d) / 2) > .022 * w
                 and abs(z['y0'] - rs[0]['y0']) < 12 * al and not any(z is k for k in rs) and not parejo(z) for z in todos) >= 2:
            continue                                             # hay otros pedazos sueltos en el medio de la columna: son los rótulos de un dibujo
        elif all(abs(r['x1'] - d) < .014 * w for r in rs) and rs[0]['x0'] - a > .2 * w and not any(sangria(r) for r in rs):
            q['al'] = 'd'
        elif 2 <= len(rs) < 6 and all(abs(r['x1'] - d) < .02 * w for r in rs) and min(r['x0'] for r in rs) - a > .06 * w and max(r['x0'] for r in rs) - min(r['x0'] for r in rs) > .12 * w and not any(sangria(r) for r in rs):
            q['al'] = 'd'                                        # un título de varios renglones, parejos a la derecha y desparejos a la izquierda
        elif x0 - a > .34 * w and not any(sangria(r) for r in rs) and (max(r['x1'] - r['x0'] for r in rs) > .3 * w or max(r['x1'] for r in rs) - min(r['x1'] for r in rs) < .5 * al and max(r['x0'] for r in rs) - min(r['x0'] for r in rs) > .5 * al if len(rs) > 1 else x1 > a + .9 * w) and not re.match(r'^\(?[ivx\d]{1,4}\)', q['t']):
            q['al'] = 'd'                                        # un epígrafe: un bloque corrido hacia la derecha
    for a, q in zip(ps, ps[1:]):                                 # «Lugar: … Fuerza Aérea Argentina.» | «Belisario Roldán 4651»: un renglón lleno y otro, los dos al medio
        for u, v in ((a, q), (q, a)):
            x, y = u.get('rs') or (), v.get('rs') or ()
            if u.get('al') or v.get('al') != 'c' or len(x) != 1 or len(y) > 2 or not y:
                continue
            x, y = x[0], y[0] if u is q else y[0]
            al = max(1.0, x['y1'] - x['y0'])
            if abs(x['c'] - y['c']) < .05 * x['c'] and bool(x['n']) == bool(y['n']) and 0 < abs(x['y0'] - y['y0']) < 1.7 * al and abs((x['x0'] + x['x1']) / 2 - (y['x0'] + y['x1']) / 2) < .45 * al:
                u['al'] = 'c'


def _titulo_subrayado(b, i, corto):
    """Entre el renglón i-1 y el i cambia el subrayado: uno está subrayado entero y el otro no (o en parte). ¿Es un título, o un subrayado
    que empieza o termina en mitad de un párrafo?"""
    a, r = b[i - 1], b[i]
    if a.get('su') == 2:                                         # el título arriba: lo que sigue empieza como empieza una oración
        k = i - 1
        while k and b[k - 1].get('su') == 2:
            k -= 1
        if k and b[k - 1].get('su') and b[k - 1]['it'][-1][1] & 2 if k and b[k - 1].get('it') else False:
            return False                                         # venía subrayado desde la mitad del renglón de antes
        v = cursiva.de_renglon(r)
        if v and int(v[0][1]) & 2:
            return False                                         # y sigue subrayado abajo
        return corto or bool(FIN.search(a['t'])) or bool(re.match(r'^[^a-záéíóúüñ]', r['t']))
    v = cursiva.de_renglon(a)                                    # el título abajo de un párrafo
    if v and int(v[-1][1]) & 2:
        return False
    return bool(re.match(r'^[^a-záéíóúüñ]', r['t'])) and (corto or bool(FIN.search(a['t'])))


# «Bauleo, A. (1988).», «BUTLER, Judith (2001)», «Lenta, M., Longo, R. y Zaldúa, G. (2017)»: así empieza una entrada de bibliografía
ENTRADA = re.compile(r"^(?:[-•*–]\s*|\[?\d{1,3}[\].)]\s*)?(?:(?:de|del|de la|von|van|di|da) )?[A-ZÁÉÍÓÚÑ][\w'’.-]+(?: (?:de |del |la |y |& )?[A-ZÁÉÍÓÚÑ][\w'’-]+)?(?:, | )(?:[A-ZÁÉÍÓÚÑ]\.|[A-ZÁÉÍÓÚÑ](?= (?:y|&|and) [A-ZÁÉÍÓÚÑ])|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?: [A-ZÁÉÍÓÚÑ]\.)*(?= ?[(,.;:&y]))[^\n]{0,160}?\(?(?:1[5-9]|20)\d\d[a-z]?\b|^_{3,}|^[—–]{2,}|^[-–—_][-–—_ ]{2,}\s?\(?(?:1[5-9]|20)\d\d")


def _margen(r, todos):
    """Hasta dónde llega el texto en la columna del renglón."""
    alto = max(1, r['y1'] - r['y0'])
    xs = sorted(x['x1'] for x in todos if abs(x['x0'] - r['x0']) < 5 * alto and abs(x['c'] - r['c']) < .15 * max(x['c'], r['c']))
    if len(xs) >= 8:                                         # uno o dos renglones que se pasan del margen no lo corren
        for k in (1, 2, 3):
            if xs[-k] - xs[-k - 1] > .35 * alto and sum(x > xs[-k - 1] - .25 * alto for x in xs[:-k]) >= max(4, .5 * (len(xs) - k)):
                return max(xs[-k - 1], r['x1'])
    return xs[-1] if xs else r['x1']


def _no_entraba(a, r, der):
    """¿El renglón «a» está lleno? La primera palabra de «r» no entraba en lo que sobró hasta el margen."""
    return a['x1'] + _primera(r) > der + .15 * (a['y1'] - a['y0'])


def _ejes(ps):
    """Los números de los ejes de un gráfico, que el PDF guarda de a uno: van juntos en un renglón."""
    out, i = [], 0
    while i < len(ps):
        j = i
        while j < len(ps) and re.fullmatch(r'[-−]?\d{1,4}(?:[.,]\d+)?\s?%?|%', ps[j]['t']):
            j += 1
        if j - i >= 4:
            q = dict(ps[i])
            q.update(t=' '.join(x['t'] for x in ps[i:j]), it=[w for x in ps[i:j] for w in x['it']], rs=[r for x in ps[i:j] for r in x['rs']], ult=ps[j - 1]['ult'], ren=j - i, n=False)
            out.append(q)
            i = j
        else:
            out.append(ps[i])
            i += 1
    return out


def _capitulares(ps, cuerpo):
    """La primera letra de un capítulo, muy grande, que el PDF guarda aparte: «S» «i bien…»."""
    out = []
    for q in ps:
        a = out[-1] if out else None
        if a and re.fullmatch(r'[A-ZÁÉÍÓÚÑ]', a['t']) and a['c'] > 1.6 * cuerpo and re.match(r'^[a-záéíóúüñA-ZÁÉÍÓÚÑ]', q['t']) and q['c'] < .7 * a['c']:
            w = re.match(rf'^[{LET}]+', q['t']).group()
            if w[0].islower() or palabras().conocida((a['t'] + w).lower()):
                it = list(q['it'])
                if it:
                    it[0] = (a['t'] + it[0][0], *it[0][1:])
                out[-1] = dict(q, t=a['t'] + q['t'], it=it)
                continue
        out.append(q)
    return out


def _ritmo(bs, minimo=10):
    """Cuánto baja, en tamaños de letra, un renglón que sigue la oración del de arriba. None: no alcanza para saberlo."""
    pares = [(a, r) for b in bs for a, r in zip(b, b[1:])] + [(b[-1], q[0]) for b, q in zip(bs, bs[1:]) if b and q and abs(b[-1]['x0'] - q[0]['x0']) < 6 * q[0]['c']]      # los renglones muy separados van cada uno en su bloque
    v = [(r['y0'] - a['y0']) / r['c'] for a, r in pares if r['t'][:1].islower() and not FIN.search(a['t']) and abs(a['c'] - r['c']) < .05 * r['c'] and .7 * r['c'] < r['y0'] - a['y0'] < 3 * r['c']]
    v.sort()
    return v[len(v) // 2] if len(v) >= minimo else None


def _seguidos(bs, ritmo):
    """Digital: si los renglones van muy separados (interlineado de 1,5), el PDF guarda cada uno en su bloque; otras veces corta porque el que
    sigue empieza medio punto más allá. Se juntan los que bajan lo mismo que un renglón que sigue la oración del de arriba y empiezan en el mismo
    lugar, y así deciden las mismas reglas que en cualquier bloque."""
    suyo = _ritmo(bs, 4) or ritmo
    if not suyo:
        return bs
    out = []
    for b in bs:
        a, r = out[-1][-1] if out else None, b[0]
        if a and a.get('celda') == r.get('celda') and abs(a['c'] - r['c']) < .05 * r['c'] and .7 * r['c'] < r['y0'] - a['y0'] < 1.1 * suyo * r['c'] + .5 and abs(a['x0'] - r['x0']) < .1 * r['c'] + .5 and a['n'] == r['n'] and \
                not tablas.CARACTER.search(a['t'] + r['t']):
            out[-1] = out[-1] + b
        else:
            out.append(b)
    return out


def parrafos(bs, cuerpo=None, ritmo=None, vista=None):
    """Junta los renglones en párrafos: [{'t', 'tit'}]. Une las palabras cortadas por el guion. «vista»: en un escaneo, el alto de la letra
    del texto, medido en la imagen como el de cada renglón (rasgos.py)."""
    out = []
    cortes = [0, 0]
    if cuerpo:
        bs = _por_items(_seguidos(bs, ritmo))
    pasos = sorted(r['y0'] - a['y0'] for b in bs for a, r in zip(b, b[1:]) if r['y0'] > a['y0'] + 2)
    paso = pasos[len(pasos) // 2] if len(pasos) >= 4 else 0      # de un renglón al que sigue, en casi toda la página
    todos, paso2 = [r for b in bs for r in b], _paso(bs) if cuerpo else 0
    lista_bib = sum(1 for r in todos if ENTRADA.match(r['t'])) >= 4
    lleno = max((r['x1'] - r['x0'] for r in todos), default=1)   # el ancho de un renglón completo
    hoja = min((r['x0'] for r in todos), default=0)              # y el margen izquierdo
    largos = [r for r in todos if r['x1'] - r['x0'] > .6 * lleno]
    justo = bool(cuerpo) and _justificado(largos)
    borde = sorted(r['x1'] for r in largos)[-1 - len(largos) // 10] if largos else hoja + lleno      # hasta dónde llega el texto, a la derecha
    rotulos = collections.Counter(k for r in todos for k in [_rotulo(r['t'])] if k)
    resumen = bool(cuerpo) and sum(1 for r in todos if re.match(DE_RESUMEN, r['t'])) >= 2 and not any(re.search(r'[.)]\s' + DE_RESUMEN, r['t']) for r in todos)      # un resumen con partes, cada una en su renglón
    grande = lambda r: r['h'] / vista if vista and r.get('h') else 1.0
    cima = [r for r in todos if r['y0'] < min(x['y0'] for x in todos) + .6 * max(1, r['y1'] - r['y0'])] if vista else []      # el encabezado de la hoja, o su primer renglón
    for b, adentro in zip(bs, _francesa(bs, bool(vista))):
        izq = sorted(r['x0'] for r in b)[len(b) // 4]
        der = max(r['x1'] for r in b)
        ancho = max(1, der - izq)
        act = None
        suyo = sorted((r['y0'] - a['y0']) / r['c'] for a, r in zip(b, b[1:]) if r['t'][:1].islower() and not FIN.search(a['t']) and abs(a['c'] - r['c']) < .05 * r['c'] and r['y0'] - a['y0'] > .7 * r['c']) if ritmo else []
        compas = suyo[len(suyo) // 2] if suyo else ritmo
        sueltas = bool(cuerpo) and len(b) >= 3 and all(FIN.search(x['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ¿¡«“"]', x['t']) for x in b) and sum(x['x1'] > max(der, _margen(x, todos)) - 1.2 * (x['y1'] - x['y0']) for x in b[:-1]) <= .34 * (len(b) - 1)
        if vista and len(b) >= 4 and not sueltas:                # escaneo: una lista sin viñetas, cada cosa en su renglón
            d = [_margen(x, todos) - x['x1'] for x in b[:-1]]
            coma = any(x['t'].endswith(',') for x in b[:-1])         # «Entre el hombre y el amor, / Hay la mujer.»: un verso; a todos tiene que sobrarles lugar
            sueltas = all(re.match(r'^[^a-záéíóúüñ]', x['t']) for x in b) and not any(re.search(r'-$|\s(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|and|of|the|in)$', x['t']) for x in b[:-1]) and \
                sum(s > _primera(r) + (3 if coma else 1.5) * r['c'] for s, r in zip(d, b[1:])) >= (1 if coma else .6) * (len(b) - 1)
        if vista and len(b) >= 3 and not sueltas and max(x['x0'] for x in b) - min(x['x0'] for x in b) < .8 * b[0]['c'] \
                and not any(z['x0'] > der - 1 and z['y1'] > b[0]['y0'] and z['y0'] < b[-1]['y1'] for z in todos):
            # un bloque corto y parejo a la izquierda, sin nada a su derecha («Del Nombre del Padre al falo» | «Ser y tener» | «El niño súbdito»): el margen es el de la hoja
            sobra = [borde - x['x1'] > _primera(r) + 1.5 * r['c'] for x, r in zip(b, b[1:])]
            sueltas = all(re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ][^A-ZÁÉÍÓÚÑ]*[a-záéíóúñ]', x['t']) for x in b) and not any(re.search(r'[-,;]$|\s(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|and|of|the|in|que|su|sus|un|una)$', x['t']) for x in b[:-1]) and \
                all(s or FIN.search(x['t']) for s, x in zip(sobra, b)) and sum(sobra) >= .4 * len(sobra)
            # «provocativo» | «destructivo» | «agresivo»: palabras sueltas, una abajo de la otra
            sueltas = sueltas or len({x['t'][:1].islower() for x in b}) == 1 and all(len(x['t'].split()) <= 2 and re.fullmatch(r'[^\W\d_]{4,}(?: \([^()]+\)| [^\W\d_]{4,})?[.,;]?', x['t']) for x in b) and all(sobra) and max(x['x1'] for x in b) - min(x['x0'] for x in b) < .35 * lleno
            if sueltas:
                for x in b[1:]:
                    x['abre'] = True
        if vista and len(b) >= 4 and not sueltas:                # casi una lista: se separan los renglones a los que les sobra lugar («Educación» | «Trabajo» | «Juego» | «Ocio» | «(para las definiciones…»)
            sobra = [max(der, _margen(x, todos)) - x['x1'] > _primera(r) + 1.5 * r['c'] for x, r in zip(b, b[1:])]
            alta = [bool(re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ]', x['t'])) for x in b]
            entraba = [x['x1'] - x['x0'] + _primera(r) + .3 * r['c'] < der - izq for x, r in zip(b, b[1:])]      # «Centro | Editor de | América | Latina»: cada palabra pasó abajo porque no entraba
            if sum(alta) >= .6 * len(b) and sum(not FIN.search(x['t']) for x in b) >= .7 * len(b) and sum(sobra) >= .5 * len(sobra) and sum(bool(re.search(r'-$', x['t'])) for x in b) <= .1 * len(b) and sum(entraba) >= max(1, .15 * len(entraba)):
                for x, r, s, al_ in zip(b, b[1:], sobra, alta[1:]):
                    if s and (al_ or re.match(r'^\(', r['t'])) and not re.search(r'[-,]$', x['t']) and not COLGADA.search(x['t']) and abs(x['x0'] - r['x0']) < 1.2 * r['c'] and r['y0'] > x['y0']:
                        r['abre'] = True
        for i, r in enumerate(b):
            aparte = False
            lleno_ = sueltas and vista and i and not FIN.search(b[i - 1]['t']) and max(der, _margen(b[i - 1], todos)) - b[i - 1]['x1'] < _primera(r)      # en una lista, el ítem que no entró en un renglón: «… Bethesda, MD: American» / «Occupational Therapy Association.»
            nuevo = act is None or sueltas and not lleno_ or r.get('abre') or i and b[i - 1].get('cierra') or b[i - 1].get('celda') != r.get('celda') or bool(tablas.CARACTER.search(r['t'] + b[i - 1]['t'])) or bool(re.match(rf'^[{simbolos.VINETA}]\s', r['t'])) or bool(formulas.CARACTER.fullmatch(r['t'].rstrip('.,;'))) or bool(i and formulas.CARACTER.fullmatch(b[i - 1]['t'].rstrip('.,;')) and re.match(r'[^a-záéíóúñ]', r['t'])) or bool(notas.ABRE.match(r['t']) or notas.ABRE_MIN.match(r['t']) and FIN.search(b[i - 1]['t']))   # cada nota al pie, en su párrafo
            if act is not None and r.get('sigue') and not r.get('abre'):
                act['t'], act['ren'], act['y1'], act['ult'] = _unir(act['t'], r['t'], cortes, bool(vista)), act['ren'] + 1, r['y1'], r      # ya se sabe que es del mismo ítem
                act.update(c=act['c'] + r['c'] * len(r['t']), l=act['l'] + len(r['t']), n=act['n'] and r['n'], it=act['it'] + cursiva.de_renglon(r))
                act['rs'].append(r)
                continue
            if act is not None and re.search(r'\d[-–]$', b[i - 1]['t']) and re.match(r'^\d{1,4}\W', r['t'] + ' ') and r['y0'] > b[i - 1]['y0']:
                nuevo = False                                            # un rango de páginas partido: «313-» «319»
            elif act is not None and not nuevo and _sigue_inciso(act['t'], r['t']) and not b[i - 1]['t'].endswith('-'):
                nuevo = True
            if act is not None and not nuevo and GUION.match(r['t']) and GUION.match(act['t']) and r['t'][0] == act['t'][0] and abs(r['x0'] - act['pri']['x0']) < .6 * max(1, r['y1'] - r['y0']) and not re.search(r'[,;]?\s\w{1,3}$', b[i - 1]['t'].rstrip('-')[-5:]):
                nuevo = True                                             # «− Afirmación», «− Negación»: otro ítem con el mismo guion
            if vista and act is not None and not nuevo and i and len(largos) >= 3:      # una lista metida hacia adentro: «provocativo» | «destructivo» | «agresivo»
                a_ = b[i - 1]
                orilla = borde if sum(z['x0'] > der - 1 for z in largos) < 3 else max(der, _margen(a_, todos))      # con otra columna al lado, el margen es el de la suya
                if abs(a_['x0'] - r['x0']) < .8 * r['c'] and min(a_['x0'], r['x0']) > izq + 2.5 * max(1, r['y1'] - r['y0']) and orilla - a_['x1'] > _primera(r) + 1.5 * r['c'] + .3 * (orilla - izq) and orilla - izq > .6 * lleno \
                        and not (re.match(r'^[a-záéíóúñ]', r['t']) and a_['x1'] - a_['x0'] > .5 * (orilla - izq) and not FIN.search(a_['t'])) \
                        and not re.search(r'[-,;]$', a_['t']) and not COLGADA.search(a_['t']) and not any(z['x0'] > a_['x1'] + 1 and z['y1'] > a_['y0'] + 2 and z['y0'] < a_['y1'] - 2 for z in todos):
                    nuevo = True
                    r['abre'] = True
            if vista and act is not None and (re.fullmatch(r'\(?[\dA-Za-z]{1,3}[.)]|[•*–—-]', b[i - 1]['t']) or re.fullmatch(r'\d{1,2}(?:\.\d{1,2}){1,5}[.,)]?-?', b[i - 1]['t']) and len(r['t']) > 6 and re.match(r'^[«“"(¿¡]*[A-ZÁÉÍÓÚÑ]', r['t'])) and abs(r['y0'] - b[i - 1]['y0']) < .5 * max(1, r['y1'] - r['y0']) and r['x0'] > b[i - 1]['x1']:
                act['t'] = act['t'] + ' ' + r['t']               # «4)» y, muy separado, lo que dice el ítem
                act.update(c=act['c'] + r['c'] * len(r['t']), l=act['l'] + len(r['t']), n=r['n'], ult=r, pri=dict(act['pri'], tx=r['x0'], h=r.get('h')), it=act['it'] + cursiva.de_renglon(r))
                act['rs'] = [dict(act['rs'][0], h=r.get('h')), r] if len(act['rs']) == 1 else act['rs'] + [r]
                continue
            abierto = cuerpo and act is not None and not nuevo and act['t'][-400:].count('(') > act['t'][-400:].count(')') and re.match(r'^[^()]{0,60}\)', r['t']) and not MARCA_DE_ITEM.match(r['t']) or act is not None and re.match(r'^(?:[/,;)\]]|[»”](?!\s))', r['t']) and r['y0'] > b[i - 1]['y0']
            if cuerpo and act is not None and not nuevo and not abierto and MARCA_DE_ITEM.match(r['t']) and FIN.search(b[i - 1]['t']) and not ABREVIADA.search(b[i - 1]['t']) and not _en_linea(act['t'], b, i, max(der, _margen(b[i - 1], todos))):
                nuevo = True                                             # «c) …», «(5) …», «3. …» después de un punto
            if act is not None and not nuevo and not abierto:
                a = b[i - 1]
                alto = max(1, a['y1'] - a['y0'])
                if vista:                                                # en una hoja curva o torcida, la caja del renglón es mucho más alta que su letra
                    alto = min(alto, 1.5 * a['c'])
                corto = a['x1'] < der - .18 * ancho                      # el renglón de antes no llega al margen
                cuelga = _cuelga(a['t']) and not (cuerpo and a['t'].endswith('-') and not _no_entraba(a, r, max(der, _margen(a, todos)) - .15 * lleno))
                sangria = r['x0'] > izq + .9 * alto and r['x0'] < izq + .35 * ancho and a['x0'] <= izq + .9 * alto
                tx = act['pri'].get('tx')
                if tx and abs(r['x0'] - tx) < .45 * alto and r['y0'] - a['y0'] < (1.3 * compas * max(a['c'], r['c']) + 1 if compas else 1.6 * alto) and abs(r['c'] - a['c']) < .12 * r['c'] and (
                        re.match(r'^[a-záéíóúüñ(,;]', r['t']) or a['t'].endswith('-') or _no_entraba(a, r, max(der, _margen(a, todos)))):
                    pass                                                 # el renglón de abajo de un ítem, a la altura de su texto: sigue el mismo
                elif re.match(r'^\(?(?:1[89]|20)\d\d[a-z]?\)[.,:;]', r['t']) and re.match(r"^[A-ZÁÉÍÓÚÑ][\w’'-]+(?: [A-ZÁÉÍÓÚÑ][\w’'-]+)?,? (?:[A-ZÁÉÍÓÚÑ][.,]|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)", act['t']) and not re.search(r'(?:1[89]|20)\d\d', act['t']) and abs(r['c'] - a['c']) < .15 * r['c']:
                    pass                                                 # los autores ocuparon todo el renglón, y el año quedó abajo
                elif lista_bib and ENTRADA.match(act['pri']['t']) and not ENTRADA.match(r['t']) and r['x0'] > act['pri']['x0'] + .8 * alto and abs(r['c'] - a['c']) < .12 * r['c'] and r['y0'] - a['y0'] < 1.7 * alto and not (
                        cuerpo and FIN.search(a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ]', r['t']) and a['x1'] + _primera(r) < max(der, _margen(a, todos)) - 2.5 * alto):
                    pass                                                 # el renglón de abajo de una entrada de la bibliografía
                elif resumen and re.match(DE_RESUMEN, r['t']) and FIN.search(a['t']):
                    nuevo = True                                         # «Method: …», «Results: …»
                elif rotulos[_rotulo(r['t'])] >= 3 and FIN.search(a['t']):
                    nuevo = True                                         # «E: …», «A: …», «MÁRGENES: …»: cada uno empieza su renglón
                elif cuerpo and ROTULADO.match(r['t']) and ROTULADO.match(a['t']) and a['x1'] + _primera(r) < hoja + .8 * lleno:
                    nuevo = True                                         # «Editor: …», «Composición: …», «Impreso en: …»: la página de créditos
                elif re.match(r'^(?:https?://|www\.|\S+@\S+$)', r['t']) and re.match(r'^\S*(?:https?://|www\.|@)\S+$', a['t']):
                    nuevo = True                                         # una lista de direcciones
                elif cuerpo and FIN.search(a['t']) and abs(a['x0'] - r['x0']) > .8 * alto and re.match(r'^[^a-záéíóúüñ]', r['t']) and all(abs((z['x0'] + z['x1']) / 2 - hoja - lleno / 2) < .018 * lleno for z in (a, r)):
                    nuevo = aparte = True                                # dos renglones al medio de la hoja
                elif vista and adentro is not None and r['x0'] < adentro - .5 * alto and re.match(r'^[«“"¿¡(\[]*[A-ZÁÉÍÓÚÑ]', r['t']) and (FIN.search(a['t']) or re.search(r'\d[a-z]?[)\]]?$', a['t'])):
                    nuevo = True                                         # sangría francesa: otro ítem, aunque el de arriba sea de un solo renglón
                elif vista and adentro is not None and r['x0'] < adentro - .5 * alto and _negra(r, 0) and not _negra(a, -1) and sum(z['x0'] < adentro - .5 * alto and _negra(z, 0) for z in b) >= 3:
                    nuevo = True                                         # un glosario: «… y se registran las respuestas, / unidad muestral. Es el elemento base…», el término afuera y en negrita
                    act['t'] = re.sub(r',$', '.', act['t'])
                elif adentro is not None and r['x0'] > adentro - .5 * alto and a['y1'] > r['y0'] - .9 * alto and not (
                        (corto or justo and not (lista_bib and ENTRADA.match(act['pri']['t'])) and _termina(a, r, (), largos)) and FIN.search(a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']) and not _no_entraba(a, r, der)) and not (
                        cuerpo and a['x1'] + _primera(r) < der - .34 * ancho and re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']) and not cuelga and not (lista_bib and ENTRADA.match(act['pri']['t']))):
                    pass                                                 # sangría francesa: sigue el mismo ítem
                elif vista and INCISO.match(act['t']) and len(act['pri'].get('l') or ()) > 1 and abs(r['x0'] - act['pri']['l'][1][0]) < .6 * alto and r['y0'] - a['y0'] < 1.7 * alto and a['x1'] > der - 3 * alto and not (
                        INCISO.match(r['t']) or GUION.match(r['t']) or a['n'] and not r['n']):
                    nuevo = False                            # el ítem sigue debajo de su texto, aunque el renglón de arriba termine con punto: «… N°13. / 2011. ELP. Madrid.»
                elif vista and re.match(r'^[a-záéíóúüñ]{2,}[ ,;]', r['t']) and FIN.search(a['t']) and not re.search(r'\d\s?[.;]?$', a['t']) and r['x0'] > act['pri']['x0'] + .5 * alto and r['y0'] - a['y0'] < 1.7 * alto and not (a['n'] and not r['n']):
                    nuevo = False                            # el segundo renglón de un ítem con sangría francesa no empieza nada: «esquizoides”, / en Desarrollos…»
                elif vista and sangria and i + 1 < len(b) and b[i + 1]['x0'] < r['x0'] - .7 * alto and not corto and len(b[i + 1]['t']) > 20 and b[i + 1]['y0'] - r['y0'] < 1.9 * alto and SIN_SU_PUNTO.search(a['t']) and not SIGUE_SI_O_SI.search(a['t']) and _empieza(r['t']):
                    nuevo = True                                         # «… implicó un sobreesfuerzo, / El “ascenso de género”…», con su sangría: era un punto
                    act['t'] = act['t'].rstrip(',') + '.'
                elif vista and FIN.search(a['t']) and act['ren'] == 1 and re.match(r'^[«“"¿¡(—–-]*[A-ZÁÉÍÓÚÑ]', r['t']) and r['x0'] > izq + .9 * alto and r['x0'] < izq + .2 * ancho and abs(r['x0'] - a['x0']) < .6 * alto and i + 1 < len(b) and b[i + 1]['x0'] < r['x0'] - .7 * alto \
                        and len(r['t']) > 20 and b[i + 1]['y0'] - r['y0'] < 1.9 * max(alto, r['y1'] - r['y0']) and sum(abs(z['x0'] - izq) < .5 * alto for z in b) >= 3:
                    nuevo = True                                         # un párrafo de un solo renglón y otro, los dos con su sangría
                elif FIN.search(a['t']) and (corto or (sangria or adentro is not None) and not (re.match(r'^[a-záéíóúüñàèâêôûç]', r['t']) and re.search(r'[^.:;?!…][»”")\]]$', a['t']))):
                    nuevo = True
                elif adentro is not None and a['x0'] > adentro - .5 * alto and r['x0'] < adentro - .4 * max(1, adentro - min(x['x0'] for x in b)) and re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"—–-]', r['t']) and not re.search(r'[-,]$|(?:^|\s)(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|and|of|the|in|&)$', a['t']):
                    nuevo = True                                         # otro ítem, aunque el de antes termine sin punto (una dirección web)
                elif compas and r['y0'] - a['y0'] > 1.22 * compas * max(a['c'], r['c']) + .8 and re.match(r'^[^a-záéíóúüñ]', r['t']) and not cuelga:
                    nuevo = aparte = True                                # hay más aire que entre los renglones de un mismo párrafo
                elif cuerpo and act['ren'] >= 2 and FIN.search(a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ¿¡]', r['t']) and not re.search(r'[.:;,!?)»”"…\-\d]$', r['t']) and r['x1'] - r['x0'] < .62 * ancho and a['x1'] - a['x0'] > .62 * ancho and len(r['t'].split()) > 1 and not _cuelga(r['t']) and (
                        i == len(b) - 1 and r['y1'] < max(z['y1'] for z in todos) - alto or i < len(b) - 1 and compas and b[i + 1]['y0'] - r['y0'] > 1.5 * compas * r['c']):
                    nuevo = aparte = True                                # un renglón corto y sin punto, después de un punto y antes de un blanco: un subtítulo
                elif justo and re.match(r'^[^a-záéíóúüñ]', r['t']) and not cuelga and _termina(a, r, b[max(0, i - 2):i - 1] + b[i:i + 1], largos):
                    nuevo = aparte = True                                # justificado: el renglón de antes no llega al margen
                elif cuerpo and FIN.search(a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ¿¡«“"]', r['t']) and _parejos(b, i, der):
                    nuevo = aparte = True                                # lo mismo en un solo bloque justificado, aunque el resto de la hoja no lo esté
                elif cuerpo and re.match(r'^[^a-záéíóúüñ]', r['t']) and not cuelga and _corrido(a, r, largos):
                    nuevo = aparte = True                                # un renglón a la derecha (autor, fecha) y lo que sigue
                elif re.match(r'^[^a-záéíóúüñ]', r['t']) and not cuelga and (_en_punta(a, r, hoja, lleno) or cuerpo and _en_punta(a, r, hoja, lleno, b[max(0, i - 2):i - 1] + b[i + 1:i + 2])):
                    nuevo = aparte = True                                # una carátula, una firma: al medio o a la derecha, cada renglón por su lado
                elif lista_bib and ENTRADA.match(r['t']) and re.search(r'[.)\]»”"]$|\d$|/$', a['t']) and not COLGADA.search(a['t']) and not (justo and not _termina(a, r, (), largos) and not re.search(r'(?:1[5-9]|20)\d\d', act['t'])):
                    nuevo = True                                         # otra entrada de la bibliografía
                elif r.get('su', 0) != a.get('su', 0) and 2 in (r.get('su'), a.get('su')) and _titulo_subrayado(b, i, corto):
                    nuevo = aparte = True                                # un renglón subrayado entero: un título
                elif abs(r['c'] - a['c']) > .22 * max(r['c'], a['c']) and cuerpo:
                    nuevo = True
                elif vista and any(a is x for x in cima) and paso and r['y0'] - a['y0'] > 1.22 * paso and not a['t'].endswith('-') and (a['t'].upper() == a['t'] or re.match(r'^\d{1,4}\s|.*\s\d{1,4}$', a['t'])):
                    nuevo = aparte = True                                # escaneo: el encabezado de la hoja
                elif vista and paso and r['y0'] - a['y0'] > 1.45 * paso and re.match(r'^[^a-záéíóúüñ]', r['t']) and not cuelga:
                    nuevo = aparte = True                                # escaneo: más aire que entre los renglones de un párrafo
                elif vista and a.get('h') and r.get('h') and abs(grande(r) - grande(a)) > .17 * max(grande(r), grande(a)) and max(grande(r), grande(a)) > 1.15 and not cuelga and not (
                        abs(a['c'] - r['c']) < .06 * max(a['c'], r['c']) and (a if grande(a) > grande(r) else r)['x1'] - (a if grande(a) > grande(r) else r)['x0'] > .85 * lleno and len(largos) >= 6) and not (
                        re.match(r'^[a-záéíóúüñ]', r['t']) and re.search(r'[a-záéíóúüñ,-]$', a['t']) and abs(a['c'] - r['c']) < .15 * max(a['c'], r['c']) and a['x1'] - a['x0'] > .85 * lleno and len(largos) >= 6 and
                        (not any(a is x for x in cima) or re.match(r'^[a-záéíóúüñ]', a['t']))):
                    nuevo = aparte = True                                # escaneo: un título en letra más grande (en una hoja curva, la altura de un renglón lleno se mide mal)
                elif (cuerpo or vista) and r['n'] and not a['n'] and FIN.search(a['t']) and re.match(rf'^[^{LET}]*[A-ZÁÉÍÓÚÑ¿¡]', r['t']) and not (a.get('it') and int(a['it'][-1][1]) & 4):
                    nuevo = aparte = True                                # un renglón entero en negrita después de un punto: un título
                elif cuerpo and a['t'].endswith(':') and GUION.match(r['t']):
                    nuevo = True
                elif (not r.get('tam') or vista) and a['n'] != r['n'] and (corto or a['n'] and act['n']) and re.match(rf'^[^{LET}]*[A-ZÁÉÍÓÚÑ¿¡]', r['t']) and not (a['n'] and len(r['t'].split()) <= 3 and r.get('it') and int(r['it'][0][1]) & 4):
                    nuevo = True                                         # digital: un título en negrita y lo que sigue
                elif not r.get('tam') and (r['y0'] - a['y0'] > 1.45 * paso and r['y0'] - a['y1'] > .45 * alto if paso else r['y0'] - a['y1'] > .9 * alto) and not (
                        re.match(r'^[a-záéíóúüñ]{2,}', r['t']) and not FIN.search(a['t'])) and not a['t'].endswith('-'):
                    nuevo = True                                         # digital: un renglón en blanco en el medio
                elif r.get('tam') and act['ren'] >= 2 and act['chico'] is not None and FIN.search(a['t']) and all(x['c'] < .86 * act['c'] / act['l'] for x in b[i:i + 2]):
                    nuevo = True                                         # la letra se achica: empiezan las notas
                elif re.match(rf'^(?:[{simbolos.VINETA}\-–—−]\s|\d{{1,2}}[.)]\s|[a-z][.)]\s)', r['t']) and (corto or FIN.search(a['t'])):
                    nuevo = True
                elif r.get('tam') and _corte_a_proposito(b, i, der, ancho) or cuerpo and _corte_a_proposito(b, i, max(der, _margen(a, todos)), max(der, _margen(a, todos)) - izq, len(largos) >= 4):
                    nuevo = aparte = True
            if nuevo:
                act = dict(t=r['t'], c=r['c'] * len(r['t']), l=len(r['t']), n=r['n'], ren=1, y0=r['y0'], y1=r['y1'], chico=r.get('tam'), it=cursiva.de_renglon(r), sep=aparte, pri=r, ult=r, rs=[r], fr=adentro is not None,
                           cont=i == 0 and adentro is not None and r['x0'] > adentro - .5 * max(1, r['y1'] - r['y0']),
                           afu=adentro is not None and r['x0'] < adentro - .5 * max(1, r['y1'] - r['y0']),      # sangría francesa: empieza otro ítem
                           mar=isinstance(r.get('b'), tuple) and r['b'][1:2] == (red.MARGEN,))
                out.append(act)
            else:
                act['t'] = _unir(act['t'], r['t'], cortes, bool(vista))
                act['c'] += r['c'] * len(r['t'])
                act['l'] += len(r['t'])
                act['n'] = act['n'] and r['n']
                act['ren'] += 1
                act['y1'] = r['y1']
                act['ult'] = r
                act['rs'].append(r)
                act['it'] = act['it'] + cursiva.de_renglon(r)
    # un bloque que sigue la oración del anterior
    fin = []
    for q in out:
        q['c'] /= max(1, q['l'])
        if cuerpo and re.fullmatch(rf'[{simbolos.VINETA}]\s*', q['t']):
            continue                                             # una viñeta sin nada al lado
        if fin and not q['sep'] and not tablas.CARACTER.search(fin[-1]['t'] + q['t']) and fin[-1]['ult'].get('celda') == q['pri'].get('celda'):
            a = fin[-1]
            sigue = re.match(rf'^[{notas.CIFRA}]{{0,3}}\s*[a-záéíóúüñ(,;]', q['t']) and not FIN.search(a['t']) and not INCISO.match(q['t'])
            guion = re.search(rf'[{LET}]-$', a['t']) and re.match(r'^[a-záéíóúüñ]', q['t'])
            lista = bool(cuerpo) and _en_punta(a['ult'], q['pri'], hoja, lleno) and not sigue
            if re.match(r'^(?:https?://|www\.|\S+@\S+$)', q['t']) and re.search(r'(?:^|\s)(?:https?://|www\.|\S+@)\S+$', a['t']):
                sigue, lista = None, True                        # una lista de direcciones
            if cuerpo and sigue and q['chico'] is None and q['pri']['y1'] < a['ult']['y0'] and q['pri']['x0'] < a['ult']['x0'] + 1:
                sigue = None
            if cuerpo and sigue and a['ult'].get('fu') != q['pri'].get('fu') and not (0 < q['pri']['y0'] - a['ult']['y0'] < 2.2 * (a['ult']['y1'] - a['ult']['y0']) and min(a['ult']['x1'], q['pri']['x1']) > max(a['ult']['x0'], q['pri']['x0'])):
                sigue = None                                     # otra letra y en otro lugar de la hoja: el rótulo de un gráfico, no la oración que sigue
            tope = .25 if a['chico'] is None or q['chico'] is None else .12 if min(a['ren'], q['ren']) > 1 else .17
            if cuerpo and not sigue and not guion and not lista and not (q['afu'] and a['fr']) and q['chico'] is None and a['n'] == q['n'] and not INCISO.match(q['t']) and not re.match(rf'^[{simbolos.VINETA}\-–—]\s|^\d{{1,3}}[.)]', q['t']):
                u, r = a['ult'], q['pri']                        # digital: el PDF corta un bloque cuando cambia la sangría
                al = max(1, u['y1'] - u['y0'])
                ficha = lista_bib and ENTRADA.match(a['pri']['t']) and not ENTRADA.match(r['t'])      # el renglón de abajo de una entrada de la bibliografía
                item = ficha or INCISO.match(a['t']) or re.match(rf'^[{simbolos.VINETA}]\s', a['t'])
                primero = a['ren'] == 1 and a['pri']['x0'] > r['x0'] + .8 * al and justo and not _termina(u, r, (), largos)      # el renglón con sangría que abre el párrafo, lleno hasta el margen
                otra = r['y1'] < u['y0'] and r['x0'] > u['x1'] - .5 * al and not FIN.search(a['t'])      # sigue arriba, en la columna de al lado
                if otra and abs(u['c'] - r['c']) < .08 * u['c'] and (COLGADA.search(a['t']) or _no_entraba(u, r, _margen(u, todos))):
                    sigue = True
                if .5 * al < r['y0'] - u['y0'] < max(1.45 * al, 1.2 * paso2 + 1) and abs(u['c'] - r['c']) < (.15 if ficha else .08) * u['c'] and (not FIN.search(a['t']) or primero or re.match(r'^[a-záéíóúüñ]{2,}', r['t']) or item and a['pri']['x0'] + .5 * al < r['x0']) and \
                        -5 * al < r['x0'] - a['pri']['x0'] < 5 * al and (_no_entraba(u, r, _margen(r, todos)) or COLGADA.search(a['t']) or ficha):
                    sigue = True
            if q['cont'] and a['fr'] and not guion and not INCISO.match(q['t']) and not re.match(rf'^[{simbolos.VINETA}\-–—]\s', q['t']):
                sigue = True                                     # el bloque empieza adentro: viene del ítem de antes
            if vista and paso and sigue and not guion and q['pri']['y0'] - a['ult']['y0'] > 1.4 * paso and all(any(r is x for x in cima) for r in a['rs']):
                sigue = None                                     # el encabezado de la hoja no sigue en el texto
            if q['rs'] and q['rs'][0].get('abre') or a['rs'] and a['rs'][-1].get('cierra'):
                sigue, guion = None, None                        # en un escaneo: un ítem, o lo que viene después de un renglón de un índice
            if (sigue or guion) and a['mar'] == q['mar'] and a['ren'] >= 1 and abs(a['c'] - q['c']) < tope * max(a['c'], q['c']):
                a['t'] = _unir(a['t'], q['t'], cortes)
                a['ren'] += q['ren']
                a['ult'] = q['ult']
                a['rs'] = a['rs'] + q['rs']
                a['it'] = a['it'] + q['it']
                a['n'] = a['n'] and q['n']
                continue
        fin.append(q)
    if cuerpo:
        fin = _capitulares(_ejes(fin), cuerpo)
    for k, q in enumerate(fin):
        q['tit'] = 0
        if vista and k + 1 < len(fin) and all(any(r is x for x in cima) for r in q['rs']) and re.match(r'^[a-záéíóúüñ]', fin[k + 1]['t']):
            continue                                             # el encabezado de la hoja: lo de abajo sigue la oración de la hoja anterior
        if vista and q['ren'] <= 3 and len(q['t']) <= 180 and q['it']:      # un título entero en negrita, aunque alguna palabra no se haya medido así
            v = [(len(cursiva.nuc(w)), int(l) & 4) for w, l, _ in q['it']]
            si = sum(n for n, l in v if l)
            if si and (si > .6 * sum(n for n, _ in v) and not re.search(r'[.,;]$', q['t']) or sum(grande(r) * len(r['t']) for r in q['rs']) > 1.25 * sum(len(r['t']) for r in q['rs'])):
                si = si > .45 * sum(n for n, _ in v)
                q['it'] = [(w, int(l) | 4 if si else int(l) & ~4, *d) for w, l, *d in q['it']]
                q['n'] = si
        if cuerpo and len(q['t']) <= 180 and q['ren'] <= 4 and re.search(rf'[{LET}]{{3}}', q['t']):
            if q['c'] >= 1.45 * cuerpo:
                q['tit'] = 2
            elif q['c'] >= 1.17 * cuerpo:
                q['tit'] = 3
            elif q['n'] and q['ren'] <= 3 and not q['t'].rstrip().endswith((',', ';')) and all(int(c) & 4 for w, c, _ in q['it'] if cursiva.nuc(w)):
                q['tit'] = 4
        elif vista and len(q['t']) <= 180 and q['ren'] <= 4 and re.search(rf'[{LET}]{{3}}', q['t']) and not q['t'].rstrip().endswith((',', ';')):
            g = sum(grande(r) * len(r['t']) for r in q['rs']) / max(1, sum(len(r['t']) for r in q['rs']))
            firme = all(r.get('h') for r in q['rs']) and len(cursiva.nuc(q['t'])) >= 4
            if firme and g >= 1.4:
                q['tit'] = 2
            elif firme and g >= 1.17 and (q['n'] or g >= 1.25):
                q['tit'] = 3
            elif q['n'] and q['ren'] <= 3 and all(int(c) & 4 for w, c, _ in q['it'] if cursiva.nuc(w)):
                q['tit'] = 4
    return fin, cortes


SIN_SU_PUNTO = re.compile(r'[a-záéíóúñ]{4,}[»”")]?,?$')
SIGUE_SI_O_SI = re.compile(r'\b(?:para|como|sobre|entre|desde|hacia|hasta|según|ante|bajo|contra|cada|est[aeo]s?|es[aeo]s?|tod[ao]s?|nuestr[ao]s?|cuy[ao]s?|cuando|donde|porque|aunque|dicen?|dijo|escribe|afirma|texto|libro|llamad[ao]|titulad[ao]|artículo|capítulo|siguiente)\W*$')


def _empieza(t):
    """¿Empieza con una palabra que abre una oración? («El ascenso de género…», «En este sentido,…»)"""
    from . import raras
    w = t.split(' ')
    return len(w) > 3 and w[0].rstrip(',') in raras.EMPIEZAN and bool(re.match(r'^[«“"(]*[a-záéíóúñ]', w[1]))


INCISO = re.compile(r'^(?!(?:n|p|v|t|f|s|c|ed)\.\s?\d|[a-z]\.[A-ZÁÉÍÓÚÑ])(?:([a-z])|(\d{1,2})|([ivx]{1,5}))([.)])[-–]?(?:\s|(?=[A-ZÁÉÍÓÚÑ¿¡«“"]))')
MARCA_DE_ITEM = re.compile(rf'^(?:[{simbolos.VINETA}]\s|\((?:\d{{1,3}}|[a-z]|[ivx]{{1,5}})\)\s*[^\s.,;:)]|(?:\d{{1,2}}|[a-z])[)]\s*\S|\d{{1,2}}\.(?:\s+|(?=[A-ZÁÉÍÓÚÑ¿¡«“"]))\S|(?![npvtfsc]\.)(?:\d{{1,2}}|[a-z])\.\s?\d{{1,2}}(?:\.\d{{1,2}})*\s?[.)]\s*\S)')
ABREVIADA = re.compile(r'(?:^|[\s(])(?:p[áa]gs?|pp?|cap|caps|art|arts|n[º°]?|n[úu]m|vol|ed|fig|tabla|t|inc|cf|v[ée]ase)\.?$', re.I)
ROMANOS = 'i ii iii iv v vi vii viii ix x xi xii xiii xiv xv'.split()


def _sigue_inciso(a, b):
    """¿«b» empieza con el inciso que sigue al de «a»? («a) …» y «b) …», «1. …» y «2. …»)"""
    m, n = re.match(r'(\d{3})([.)-]{1,2})\s', a), re.match(r'(\d{3})([.)-]{1,2})\s', b)
    if m and n and m.group(2) == n.group(2):                     # las preguntas de un cuestionario largo: «184. …», «185. …»
        return int(n.group(1)) == int(m.group(1)) + 1
    x, y = INCISO.match(a), INCISO.match(b)
    if not x or not y or x.group(4) != y.group(4):
        return False
    u, v = a[:x.start(4)], b[:y.start(4)]
    if u.isdigit() and v.isdigit():
        return int(v) == int(u) + 1
    if u in ROMANOS and v in ROMANOS and ROMANOS.index(v) == ROMANOS.index(u) + 1:
        return True
    return len(u) == len(v) == 1 and ord(v) == ord(u) + 1


SUFIJOS = set('ción ciones sión siones dad dades miento mientos mente nes res les dos das do da ble bles rio ria rios rias tivo tiva tivos tivas'.split())


ROTULADO = re.compile(r'^[A-ZÁÉÍÓÚÑ][^:.;,]{1,40}:(?:\s|$)')
DE_RESUMEN = r'(?:Purposes?|Methods?|Results?|Conclusions?|Objectives?|Background|Aims?|Findings|Design|Setting|Participants|Discussion|Keywords?|Key words|Introducci[óo]n|Antecedentes|Objetivos?|M[ée]todos?|Metodolog[íi]a|Materiales? y [Mm][ée]todos?|Resultados?|Conclusi[óo]n(?:es)?|Discusi[óo]n|Participantes|Palabras [Cc]laves?)\s?[:.]\s'


def _en_linea(antes, b, i, der):
    """«…: (1) los problemas…; (2) los rasgos…»: una enumeración adentro del párrafo, aunque una marca caiga justo al empezar un renglón."""
    m = re.match(r'^(\()?(?:\d{1,3}|[a-z]|[ivx]{1,5})(\)|\.)', b[i]['t'])
    if not m or not _no_entraba(b[i - 1], b[i], der):
        return False
    otra = re.compile(r'\S\s\((?:\d{1,3}|[a-z]|[ivx]{1,5})\)\s*[^\s.,;:)]' if m.group(1) else r'\S\s(?:\d{1,2}|[a-z])' + re.escape(m.group(2)) + r'\s*[^\s\d.,;:)]')
    return bool(otra.search(antes[1:]) or any(otra.search(r['t'][1:]) for r in b[i:i + 6]))


COMPUESTAS = set()                                               # las palabras con guion que el texto trae enteras, adentro de un renglón


# en inglés, «long-» | «term» guarda su guion y «mode-» | «rating» no, aunque las dos mitades sean palabras
CON_GUION = set("""long short self well follow cross high low half non pre post anti one two three four five six first second third full part decision problem goal client evidence family community
    hospital school home work life parent mother father child adult teacher student large small mid middle early late single double multi old new open closed face step role eye hand body mind
    time day year week age sex gender culture theory data task test person patient peer group health care risk drug law market cost word sentence meaning sensory motor visual object subject""".split())
TRAS_GUION = set("""term based centered centred related like up scale specific oriented making solving taking being care esteem control report reports effect effects year old time level day off out in
    down on over by driven focused free rich poor wide range order class quality risk income made defined concept image regulation efficacy help awareness disclosure reported rated blind tailed
    taker takers giving setting seeking sharing building teaching training learning dimensional sectional sided way world""".split())


REVISTAS = set('neurol psychiat psychol physiol neuropsychol pharmacol biol neurosurg psychiatr psychother psychoanal neurosci electroencephalogr pediatr epidemiol sociol anthropol gerontol pathol'.split())
CORTITAS = set('de la el en un se lo no si su tu mi me te le ni ya yo al es he ha va ve da di fe ti sí él tú os as us nos les las los una uno con por que sin son ser'.split())


def _unir(a, b, cortes, esc=False):
    """Dos renglones seguidos de un párrafo. «esc»: de un escaneo, donde el guion del corte pudo leerse como raya o quedar afuera de la fotocopia."""
    if esc:
        m = re.search(r'\s([yaoe])$', a)
        if m and b.startswith(m.group(1) + ' '):                 # «a la enfermedad y» / «y a otros factores»: una de las dos es una mancha del margen
            return a + b[1:]
        m, n = re.search(rf'([{LET}]{{2,}})([–—]?)$', a), re.match(rf'^([{LET}]+)', b)
        if m and n and n.group(1)[:1].islower() and m.group(1)[-1:].islower() and palabras().conocida(m.group(1) + n.group(1)) and len(m.group(1) + n.group(1)) >= 5:
            x, y = m.group(1), n.group(1)
            P, z = palabras(), lexico().z
            if not P.conocida(x) or not P.conocida(y) and len(y) > 2 or len(y) < 5 and y not in CORTITAS and z.get(x.lower(), 0) < 2.8 and z.get((x + y).lower(), 0) >= z.get(x.lower(), 0) + 1.4 or m.group(2) and (z.get((x + y).lower(), 0) >= 3 and (len(x) < 4 or len(y) < 4) or z.get(y, 0) < 3.2):
                cortes[0] += 1
                return a[:len(a) - len(m.group(2))] + b
    if notas.VOLADA.match(b):                                # la llamada que quedó al principio del renglón de abajo
        return a + b
    if re.match(r'^/[a-záéíóúñ]{2}', b) and re.search(r'[a-záéíóúñ]$', a):      # «en la actividad» «/ocupación»
        return a + b
    if re.search(r'\d[-–]$', a) and re.match(r'\d', b):       # «313-» «319»
        return a + b
    if re.search(r'(?:https?://|www\.)\S*[-/_=?&%~+]$', a) and re.match(r'[\w/%&=?#~+-]', b) or re.search(r'(?:https?://|www\.)\S*\.$', a) and re.match(r'[a-z\d]', b):      # una dirección web partida
        return a + b
    if re.search(r'\S/\S*[-/_]$', a) and re.match(r'^[\w./%-]+\.(?:html?|pdf|php|aspx?|docx?)\b', b):      # «…/105-» «ifps-research-report.html»
        return a + b
    u = re.search(r'(?:^|\s)\S*(?:https?://|www\.)(\S*)$', a)
    if u and re.match(r'^[\w%&=?#~/+.-]+$', b.split(' ')[0]) and re.search(r'[?=&%]', u.group(1)) and (re.search(r'\d|[?=&%/_]|[a-z][A-Z]', b.split(' ')[0]) or re.search(r'[?&]\w+=\w{1,20}$', a) and re.fullmatch(r'[a-z]{2,}', b)):      # «…/view?usp=sh» «aring&id=…»
        return a + b
    m = re.search(rf'([{LET}]+)-$', a)
    n = re.match(rf"^[.,·'’‘`´:;_~•*°-]{{1,2}}\s?([a-záéíóúüñ]+)", b)
    if m and n and palabras().conocida(m.group(1) + n.group(1)):   # una manchita antes de la otra mitad de la palabra
        b = b[n.start(1):]
    m = re.search(rf'([{LET}]+)-$', a)
    n = re.match(rf'^([{LET}]+)', b)
    if m and n and n.group(1)[:1].islower():
        x, y = m.group(1), n.group(1)
        P = palabras()
        if (x + '-' + y).lower() in COMPUESTAS:                 # en otra parte del texto está entera y con su guion («cross-cultural»)
            return a + b
        vec = [re.search(rf'([{LET}]+)[^{LET}]*\s[{LET}]+-$', a), re.match(rf'^[{LET}]+[^{LET}]*\s([{LET}]+)', b)]
        if any(v and lenguas.peso(v.group(1), 'en') > lenguas.peso(v.group(1), 'es') + 1 for v in vec) and len(x) > 2 and len(y) > 3 and min(lenguas.lista('en').get(x.lower(), 0), lenguas.lista('en').get(y.lower(), 0)) > 1e-5 and lenguas.lista('en').get((x + y).lower(), 0) < 1e-6 and (
                x.lower() in CON_GUION or y.lower() in TRAS_GUION or not lenguas.esta(x + y, 'en')):
            return a + b                                         # «the long-» | «term effects»
        for l in ('en', 'fr', 'de', 'it'):                       # «Cognitive-» | «behavioral»: las dos mitades son palabras de ese idioma y juntas no; «Geschlechts-» | «wort»: juntas
            if not lexico().es(x.lower()) and not lexico().es(y.lower()) and len(x) > 3 and len(y) > 3:
                if lenguas.esta(x + y, l):
                    cortes[0] += 1
                    return a[:-1] + b
                if l != 'de' and lenguas.lista(l).get(x.lower(), 0) > 1e-6 and lenguas.lista(l).get(y.lower(), 0) > 1e-6 and not P.conocida(x + y):
                    return a + b
        if P.conocida(x + y) or (x + y).lower() in lexico().v or y in SUFIJOS:
            cortes[0] += 1
            return a[:-1] + b
        if P.conocida(x) and P.conocida(y) and len(x) > 2 and len(y) > 2:
            return a + b                                    # palabra compuesta con guion («teórico-práctico»)
        cortes[1] += 1
        return a[:-1] + b
    if m and n and n.group(1)[:1].isupper():
        x, y = m.group(1), n.group(1)
        if x.isupper() and y.isupper() and len(x) > 1 and len(y) > 1 and (palabras().conocida((x + y).lower()) or len(x + y) > 6 and not re.fullmatch(r'[IVXLC]+', y) and not (palabras().conocida(x.lower()) and palabras().conocida(y.lower()))):
            cortes[0] += 1
            return a[:-1] + b                                # un título en mayúsculas: «PSICO-» «LOGÍA»
        return a + b                                         # «ACE-» «III»
    m = re.search(rf'([{LET}]{{2,}})[.,·~=_]$', a)
    if m and n and n.group(1)[:1].islower() and (len(m.group(1) + n.group(1)) >= 5 or len(n.group(1)) == 2 and n.group(1) not in CORTITAS):
        from . import raras
        P = palabras()
        if (m.group(1) + n.group(1)).lower() in REVISTAS and len(m.group(1)) > 2:
            return a[:-1] + b                                    # «J. Neu-» | «rol, Neurosurg & Psychiat»
        if (not P.conocida(m.group(1)) or m.group(1).lower() in raras.PREFIJO_SUELTO and lenguas.castellano().get((m.group(1) + n.group(1)).lower(), 0) > 1e-7) and P.conocida(m.group(1) + n.group(1)) and m.group(1)[-1:].islower():
            cortes[0] += 1
            return a[:-1] + b
    return a + ' ' + b


# ---------------------------------------------------------------- de párrafos a .md
VINETA = re.compile(rf'^[{simbolos.VINETA}]\s*')


def _md(q):
    if q.get('tabla'):
        return tablas.escribir(q['tabla'], _md_celda)
    if RENGLON_VACIO.search(q['t']):
        q = dict(q, t=_vacios(q['t']), it=[(_vacios(w), c, d) for w, c, d in q.get('it') or ()])
    negras = [int(c) & 4 for w, c, _ in q.get('it') or () if cursiva.nuc(w)]
    t = cursiva.poner(q['t'].replace('*', '\\*').replace('\ue00a', '\\*'), q.get('it') or (), 4 if q.get('tit') and negras and all(negras) else 0, bool(q.get('al')))      # un título en negrita no la lleva palabra por palabra
    if q.get('al') and not re.match(VINETA, t) and re.search(r'\w', t):      # al medio o a la derecha: el Markdown no tiene cómo decirlo, el HTML sí
        e = f'h{q["tit"]}' if q.get('tit') and q['tit'] < 4 else 'p'
        t = t.strip().replace('\\*', '*')
        return f'<{e} align="{"center" if q["al"] == "c" else "right"}">{"<strong>" + t + "</strong>" if q.get("tit") == 4 else t}</{e}>'
    if q.get('tit') and re.match(VINETA, t):                     # una viñeta en letra grande o negrita sigue siendo una viñeta
        x = re.sub(VINETA, '', t).strip()
        return '* ' + ('**' + x + '**' if q['tit'] == 4 and x else x)
    if q.get('tit'):
        return ('#' * q['tit'] + ' ' + t.lstrip('#').strip()) if q['tit'] < 4 else '**' + t.strip() + '**'
    if re.match(VINETA, t):
        return '* ' + re.sub(VINETA, '', t)                      # un ítem con viñeta; el que en la hoja lleva un guion queda con su guion
    if re.fullmatch(r'[-=*_ ]{12,}', t):                         # una raya hecha con guiones bajos
        return ''
    if t[:1] in '#>' or re.fullmatch(r'[-=*_ ]{3,}', t):
        return '\\' + t
    return t


RENGLON_VACIO = re.compile(r'_{9,}|[.…]{9,}|-{12,}')             # el lugar para escribir de un formulario: alcanza con que se entienda que está


def _vacios(t):
    t = re.sub(r'_{9,}(?:[ _]*_)?', '________', t)
    return re.sub(r'(?:…[.…]{2,}|[.…]{8,})', lambda m: '………' if '…' in m.group() else '........', t)


def _md_celda(q):
    """Un párrafo adentro de una celda: sin títulos ni alineación; una viñeta queda con su signo."""
    if RENGLON_VACIO.search(q['t']):
        q = dict(q, t=_vacios(q['t']), it=[(_vacios(w), c, d) for w, c, d in q.get('it') or ()])
    t = cursiva.poner(q['t'].replace('*', '\\*').replace('\ue00a', '\\*'), q.get('it') or ())
    return re.sub(VINETA, '• ', t) if re.match(VINETA, t) else t


def impresos(nums):
    """Número de página impreso: {página del archivo: número del libro}. Casi siempre hay una sola cuenta para todo el texto;
    cuando al escaneo le falta una hoja, o la tiene dos veces, la cuenta cambia desde ahí."""
    v = [(i, n) for i, n in enumerate(nums) if n is not None]
    if len(v) < 3:
        return {}
    d, k = collections.Counter(n - i for i, n in v).most_common(1)[0]
    tr = []                                                      # tramos con la misma cuenta: [diferencia, primera, última, cuántas]
    for i, n in v:
        if tr and tr[-1][0] == n - i:
            tr[-1][2:] = i, tr[-1][3] + 1
        else:
            tr.append([n - i, i, i, 1])
    for t in [t for t in tr if t[3] < 2 or (t[3] == 2 and abs(t[0] - d) > 3)]:          # una lectura suelta que no sigue a nadie está mal leída
        tr.remove(t)
    for a in range(len(tr) - 1, 0, -1):
        if tr[a][0] == tr[a - 1][0]:
            tr[a - 1][2:] = tr[a][2], tr[a - 1][3] + tr[a][3]
            del tr[a]
    if sum(t[3] for t in tr) >= max(3, .6 * len(v)) and len(tr) <= max(2, len(v) / 8):
        sal = {}
        for a, (e, i0, i1, _) in enumerate(tr):                 # entre un tramo y otro no se sabe en qué hoja cambió: esas quedan sin número
            for i in range(0 if a == 0 else i0, len(nums) if a == len(tr) - 1 else i1 + 1):
                if i + e > 0:
                    sal[i] = i + e
        return sal
    if k < 3 or k < .5 * len(v):                                 # un escaneo con dos páginas del libro en cada hoja: vale lo que coincide con lo que tiene cerca
        bien = {i: n for i, n in v if any(j != i and abs(j - i) <= 5 and (m - n == j - i or m - n == 2 * (j - i)) for j, m in v)}
        return bien if len(bien) >= max(3, .6 * len(v)) else {}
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
def _raras(ws, mate=False):
    """Palabras en minúscula que no existen (ni en las listas ni en el vocabulario técnico) y letras sueltas (en un texto de
    matemática, las letras sueltas y las de dos son variables)."""
    P, v = palabras(), lexico().v
    return (sum(1 for w in ws if len(w) > (2 if mate else 1) and w.islower() and not P.conocida(w) and w not in v) +
            sum(1 for w in ws if len(w) == 1 and w.lower() not in 'aeouy') * (not mate))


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


SIN_SIGNO = re.compile('[\ufffd\ue00b-\uf8ff\x00-\x08\x0b-\x1f\x7f-\x9f]')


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


MATE = re.compile(r'[=√∑∫±≤≥≠≈∞∂∆∈∉∪∩⊂→⇒]')


def _parece_mate(bs, mate):
    """¿Hay fórmulas en esta página escaneada? Cuenta los signos que no aparecen en un texto común."""
    n = sum(1 for b in bs for r in b for w in r['t'].split() if MATE.search(w))
    return n >= (1 if mate else 5)


def leer_pdf(ruta, tmp, idioma='spa', con_ocr=True, limite=None, cons=False, mate=False):
    """Páginas del PDF: [{'k' (tipo), 'bs' (bloques), 'alto', …}].
    Tipo: d digital · s escaneo con su capa · o leída acá · c leída por consenso · b en blanco · i imagen sin letras ·
    x con letras y sin leer. «cons»: las páginas escaneadas, y las digitales que guardan mal su texto, se leen por consenso."""
    d = pymupdf.open(ruta)
    if d.needs_pass and not d.authenticate(''):
        raise ValueError('tiene contraseña')
    prod = ((d.metadata or {}).get('producer') or '')
    nuestra = 'edi-apuntes-texto' in prod
    P = palabras()
    pags, t0, cola, rep = [], time.time(), [], None
    for i in range(len(d)):
        p = d[i]
        nue = nuestra and not texto_propio(p)                    # «nue»: un escaneo que ya pasó por nuestro programa
        try:
            bs = _doble(bloques(p, nue))
        except Exception:
            bs = []
        tx = ' '.join(r['t'] for b in bs for r in b)
        ws = PALABRA.findall(tx)
        vis = clasificar.texto_visible(p) if not nue else 0
        img = clasificar.cobertura_imagen(p)
        k = 's' if (nue or (img > .6 and vis < 200) or vis and clasificar.ocr_a_la_vista(p)) else 'd'
        if k == 'd' and clasificar.texto_oculto(p) > max(200, 3 * vis):      # la foto de la hoja está en muchos pedacitos, y casi todo el texto es invisible: es el de un OCR viejo
            k = 's'
        q = dict(k=k, bs=bs, alto=p.rect.height, ancho=p.rect.width, n=len(ws))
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
            base, tabs, movida = None, [], False
            try:
                if rep is None:
                    rep = _de_borde(d)
                base, tabs = _con_tablas(p, _dict(p), rep)
                base, movida = cajas_.acomodar(p, base, _cajas(p))      # una hoja con recuadros: cada cosa en el orden en que se ve
            except Exception as e:                               # las tablas son un agregado: si fallan, la página sale como antes
                if DEPURA is not None:
                    raise
                q['falla'] = 'tablas ' + type(e).__name__
            if base is not None and (tabs or movida or any(l.get('celda') for x in base for l in x['lines'])):
                q['tab'] = tabs
                bs = _doble(bloques(p, nue, bs=base))
            else:
                base = None
            q['bs'], q['orde'] = (bs, True) if movida else en_orden(p, nue, bs, base=base)
            nos = len(SIN_SIGNO.findall(tx))
            q['bs'] = _pie_abajo(q['bs'], p.rect.height)
            if nos > max(12, .03 * len(tx)) or '\ufffd' * 4 in tx or nos > .1 * len(tx.replace(' ', '')):
                leer = True                                      # la letra no dice qué signo es cada dibujo: se lee la imagen
            elif nos:
                q['nos'] = nos                                   # pocas letras sin nombre: se busca cada palabra en la imagen
            if len(ws) >= 25:
                malas = sum(1 for w in ws if not P.conocida(w))
                if malas > .45 * len(ws) or len(tx) > 200 and sum(c.isalpha() for c in tx) < .45 * len(tx.replace(' ', '')):
                    leer = True                                  # la letra se ve bien, pero el texto que guarda es basura
                    q['malas'] = malas / len(ws)
        pags.append(q)
        if cons and con_ocr and not leer and q['k'] == 'd' and formulas.hay() and time.time() - t0 < CONS_MAX_SEG and (
                mate or any(r.get('mat', 0) for b in q['bs'] for r in b) or rayas_de(p)[1]) and (sentido_de(p) or (1, 0)) == (1, 0):
            try:                                                 # digital con fórmulas: el texto que guarda las trae desarmadas
                cajas, leidas, ocultas = formulas_digitales(p, *rayas_de(p), mate)
                if cajas:
                    base, tabs = _con_tablas(p, _dict_sin(p, cajas, ocultas), rep or frozenset())
                    base, movida = cajas_.acomodar(p, base, _cajas(p))
                    q['tab'], bs = tabs, _doble(bloques(p, nue, bs=base))
                    q['bs'], q['orde'] = (bs, True) if movida else en_orden(p, nue, bs, cajas, ocultas, base=base)
                    q['form'] = leidas
                    ws = PALABRA.findall(formulas.CARACTER.sub(' ', ' '.join(r['t'] for b in q['bs'] for r in b)))
                    q['n'] = len(ws)
            except Exception as e:
                q['falla'] = type(e).__name__
        hacer = leer or k == 's' and q['k'] == 's'
        if cons and not hacer and k == 'd' and len(ws) >= 25:    # digital: solo si el texto que guarda no se entiende
            unido = _texto(q['bs'])                              # con las palabras que corta el guion, enteras
            juntas, otra = PALABRA.findall(unido), idioma_de(unido) not in ('', 'es')
            q['pro'] = _raras(juntas, mate or bool(q.get('form'))) + desorden(q['bs'])
            nf, zf = sentido.fluidez(unido)
            if nf >= 15 and zf < .8 * nf and not otra:           # los renglones no se siguen: orden roto o palabras que faltan
                q['pro'] += round(1.6 * nf - zf)
            hacer = q['pro'] >= 5 and q['pro'] >= (.2 if otra else .06) * len(juntas)      # lo que se ve es lo mismo que dice el PDF: leerlo de la imagen no agrega nada
        if hacer and (leer or cons):
            cola.append((i, leer, ws))

    def a_tiempo(tope):
        return (limite is None or time.time() < limite) and time.time() - t0 < tope

    def releer(x):
        i, leer, ws = x
        q = pags[i]
        if not a_tiempo(CONS_MAX_SEG):
            return False
        capa = len(ws) >= MINIMO and q['k'] == 's'
        try:
            with CANDADO:
                p = d[i]
            r = por_consenso(p, tmp, idioma, capa=capa)
            if r and cons and formulas.hay() and _parece_mate(r['bs'], mate):
                try:
                    r2 = por_consenso(p, tmp, idioma, capa=capa, mate=dict(todas=mate))
                    if r2 and not r2.get('nada'):                # solo si no se perdió texto por el camino
                        todo = lambda z: ' '.join(x['t'] for b in z['bs'] for x in b)
                        if formulas.perdidas(todo(r), todo(r2), r2['form'], P.conocida) <= max(1, .004 * len(todo(r).split())):
                            r = r2
                        else:
                            r['form'] = [('', 0.0, 0.0)]         # quedó sin sacar: la página no se da por perfecta
                except Exception as e:
                    if DEPURA is not None:
                        raise
                    q['falla'] = 'fórmulas ' + type(e).__name__
                    r['form'] = [('', 0.0, 0.0)]
        except Exception as e:
            q['falla'] = type(e).__name__
            return False
        ok = sum(1 for w in ws if len(w) > 2 and P.conocida(w))
        if not r:
            return False
        if q['k'] == 'd' and not leer:                           # digital: se cambia solo si la lectura nueva es claramente mejor
            nw = PALABRA.findall(' '.join(x['t'] for b in r['bs'] for x in b))
            nf, zf = sentido.fluidez(_texto(r['bs']))
            nuevo = _raras(nw, mate or bool(q.get('form'))) + desorden(r['bs']) + (round(1.6 * nf - zf) if nf >= 15 and zf < .8 * nf else 0)
            if not (r['buenas'] >= .85 * ok and nuevo < .5 * q['pro']):
                return False
        else:                                                    # escaneo: si la capa que traía se entiende mejor, queda esa
            def vale(bs):
                w = PALABRA.findall(' '.join(x['t'] for b in bs for x in b))
                return sum(1 for z in w if len(z) > 2 and (P.conocida(z) or z in lexico().v)) - 2 * _raras(w) - 4 * desorden(bs) + orden_puntos(bs)
            if not leer and vale(r['bs']) < vale(q['bs']) - (max(8, .04 * len(ws)) if r['red'] else 2):
                q.update(dud=r['dud'], dis=r['dist'], conf=r['conf'], red=r['red'], lec=r['lecturas'], queda=1)
                return True
        q['ancho'], q['alto'] = r['mide']                        # una hoja de costado: la medida es la de la hoja ya girada
        q.pop('tab', None)
        q.update(bs=r['bs'], k='c', giro=r['giro'], rayas=r['rayas'], dud=r['dud'], dis=r['dist'], conf=r['conf'], sin=r['sin'], form=r['form'], red=r['red'], arr=r['arr'], lec=r['lecturas'], orde=r['orde'],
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
    propias = tercero.con_el_texto(pags) if cons and tercero.hay() else 0
    toc = []
    try:
        toc = d.get_toc()
    except Exception:
        pass
    d.close()
    return pags, dict(productor=prod[:60], nuestra=nuestra, indice=len(toc), propias=propias)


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


MOTA = re.compile(r'(?<!, )(?<!\b[ec][tlrfi] )\b(de|del|la|el|los|las|en|con|por|un|una|al|su|sus|se|que)[.;:] (?=[a-záéíóúñA-ZÁÉÍÓÚÑ]{2,})')   # «del. Programa»: ninguna oración termina así
# «libro 111», «tomo 11»: números romanos leídos como unos
ROMANO = re.compile(r'\b([Ll]ibro|[Tt]omo|[Cc]apítulo|[Cc]ap\.|[Ss]iglo|[Pp]arte|[Vv]olumen|[Vv]ol\.|[Aa]cto|[Tt]ítulo|[Ss]ección|[Gg]rado|Congreso|Juan Pablo|Napoleón|Guerra) (111|11)\b(?![.,]?\d)')


# «Fantasma Il.», «tomo Ill»: números romanos leídos como eles
DOS_I = re.compile(r'(\b(?:[Ll]ibro|[Tt]omo|[Cc]apítulo|[Cc]ap\.|[Ss]iglo|[Pp]arte|[Vv]olumen|[Vv]ol\.|[Aa]cto|[Tt]ítulo|[Ss]ección|[Gg]rado|Juan Pablo|Napoleón|Guerra) )I(l{1,2})\b|(?<=[a-záéíóúñ:;.] )I(l{1,2})(?=[.,:;)])')


def _dos_i(m):
    return (m.group(1) or '') + 'I' + 'I' * len(m.group(2) or m.group(3))


def _romano(m):
    return m.group() if m.group(2) == '11' and not re.match(r'(?:[Ss]iglo|[Tt]omo|Juan Pablo|Napoleón)', m.group(1)) else m.group(1) + ' ' + 'I' * len(m.group(2))


CORTADA = re.compile(rf'([{LET}]+)-$')
LO_QUE_SIGUE = re.compile(rf'^(?:[-–—]\s*)?([{LET}]+)([)\]»”"’]*[.,;:]?[)\]»”"’]*[{notas.CIFRA}]{{0,3}}[.,;:]?)(?=\s|$)\s*')


def _cuadro_parejo(t):
    """El encabezado de un cuadro va todo igual («Ítem | **1 Punto** | **0 Punto**»), y «O Punto» al lado de «1 Punto» es un cero."""
    fs = t['filas']
    if len(fs) < 3 or t.get('tipo') == 'puntas':
        return
    primera = [y for c_ in fs[0] for y in c_ if re.search(r'\w', y['t'])]
    negra = lambda y: bool(y.get('it')) and all(int(c) & 4 for w, c, *_ in y['it'] if cursiva.nuc(w))
    si = [y for y in primera if negra(y)]
    if len(primera) >= 3 and len(si) < len(primera) and sum(len(y['t']) for y in si) >= .6 * sum(len(y['t']) for y in primera) and len(si) >= 2 and not any(negra(y) for f in fs[1:] for y in f[0]):
        for y in primera:
            if y.get('it'):
                y['it'] = [(w, int(c) | 4, *d) for w, c, *d in y['it']]
    mezcla = [y for y in primera if y.get('it') and any(int(c) & 4 for w, c, *_ in y['it'] if cursiva.nuc(w))]
    if len(primera) >= 3 and mezcla and sum(len(y['it']) for y in mezcla) and len(mezcla) < .5 * len(primera) and sum(bool(c_) for c_ in fs[0]) >= 3:      # una sola celda del encabezado en negrita: no lo está
        uno = [y for y in fs[0][0] if re.search(r'\w', y['t'])]   # salvo que lo que esté en negrita sea el nombre de la fila: «**Objetivos** | Diagnóstico, tratamiento y…»
        nombre = uno and (any(negra(y) for f in fs[1:] for y in f[0]) or max((len(y['t']) for c_ in fs[0][1:] for y in c_), default=0) > 4 * sum(len(y['t']) for y in uno))
        for y in mezcla:
            if not (nombre and any(y is z for z in uno)):
                y['it'] = [(w, int(c) & ~4, *d) for w, c, *d in y['it']]
    todas = [y for f in fs for c_ in f for y in c_]
    if any(re.match(r'^\d Puntos?$', y['t']) for y in todas):
        for y in todas:
            if re.match(r'^[Oo] Puntos?$', y['t']):
                y['t'] = '0' + y['t'][1:]


PORCIENTO = re.compile(r'^(\(?[<>]?\d{1,3}(?:[.,]\d{1,2})?)\s?%(\)?)$')


def _porcientos(t):
    """«38,2096» y «35,80» en una columna donde todo lo demás es «41,15%» o «35,8%»: el «%» se leyó como «96», como «0» o no se leyó."""
    fs = t['filas']
    for c_ in range(max((len(f) for f in fs), default=0)):
        col = [y for f in fs if c_ < len(f) for y in f[c_] if re.search(r'\d', y['t']) and not re.search(r'[^\W\d]{2}', y['t'])]
        bien = [PORCIENTO.match(y['t'].strip()) for y in col]
        n = sum(bool(m) for m in bien)
        if n < 3 or n < .6 * len(col):
            continue
        dec = collections.Counter(len(re.split(r'[.,]', m[1])[1]) if re.search(r'[.,]', m[1]) else 0 for m in bien if m and m[1].strip('(<>') not in ('100', '0'))
        if not dec:
            continue
        d = dec.most_common(1)[0][0]
        for y, m in zip(col, bien):
            x = y['t'].strip()
            if m or not re.fullmatch(r'\(?[<>]?[\d.,]+(?:\s?[9%o0]?/?[6oO0])?\)?', x):
                continue
            k = re.match(r'^(\(?[<>]?\d{1,3}' + (rf'[.,]\d{{{d}}}' if d else '') + r')\s?(?:96|9%|0/0|o/o|%|/0|0)?(\)?)$', x)
            if not k or dec[d] < .8 * sum(dec.values()) or not d and len(re.sub(r'\D', '', k[1])) == 3 and not k[1].endswith('100'):
                continue
            z = k[1] + '%' + k[2]
            if y.get('it') and len(y['it']) == 1:
                y['it'] = [(z,) + tuple(y['it'][0][1:])]
            elif y.get('it'):
                continue
            y['t'] = z


def _con_tilde(j, X):
    """«aná-» y «lisis»: la mitad suelta pudo perder la tilde; la palabra entera la dice."""
    if not X or not j.islower() or X.es(j):
        return j
    y = X.esq.get(j.translate(consenso.ACENTOS))
    return y if y and len(y) == len(j) and X.es(y) else j


def _cosida(u, v, X):
    """Si el final de «u» y el comienzo de «v» son las dos mitades de una palabra: (la palabra con su signo, dónde empieza en u, dónde termina en v)."""
    m, n = CORTADA.search(u), LO_QUE_SIGUE.match(v)
    if not m or not n or not (n.group(1)[:1].islower() or m.group(1).isupper() and n.group(1).isupper() and len(m.group(1)) > 1):
        return None
    j = m.group(1) + n.group(1)
    if not palabras().conocida(j) and not (X and X.existe(j)):
        y = X.nucleo(j) if X and len(j) >= 7 else j
        if y == j or ' ' in y or not X.existe(y):                # «orien-» «todas»: orientadas
            return None
        j = y
    return _con_tilde(j, X) + n.group(2), m.start(1), n.end()


def notas_despues(ps):
    """Dos columnas, o dos páginas en una hoja, con una nota al pie de la primera: «…es necesario advertir, tam-» / «¹⁰ Para reforzar…» / «bien, la articulación…». El
    texto sigue de largo y las notas van después; y la nota que pasa a la otra columna se une con su final. Devuelve cuántas movió."""
    import statistics
    v = [q for q in ps if not q.get('tabla') and not q.get('mar') and len(q['t']) > 60 and q.get('rs')]
    if len(v) < 3:
        return 0
    cuerpo = statistics.median([q['c'] for q in v for _ in range(max(1, len(q['t']) // 60))])
    texto = lambda q: not q.get('tabla') and not q.get('mar') and not q.get('tit') and q.get('rs') and q['c'] > .955 * cuerpo
    chica = lambda q: not q.get('tabla') and not q.get('mar') and not q.get('tit') and q.get('rs') and q['c'] < .94 * cuerpo
    n, k = 0, 1
    while k < len(ps) - 1:
        a = k
        nota = re.match(rf'^(?:[{notas.CIFRA}]|\*|\(?\d{{1,3}}[).]?\s)', ps[a]['t'])
        cola = not nota and re.match(r'^[a-záéíóúüñ]', ps[a]['t'])      # el final de una nota que viene de la hoja anterior
        if not (chica(ps[a]) and texto(ps[a - 1]) and (nota or cola)):
            k += 1
            continue
        b = a
        while b < len(ps) and chica(ps[b]):
            b += 1
        k = b
        if b >= len(ps) or not texto(ps[b]):
            continue
        if cola and not any(chica(q) and abs(q['c'] - ps[a]['c']) < .1 * q['c'] and re.match(rf'^(?:[{notas.CIFRA}]|\*|\(?\d{{1,3}}[).]?\s)', q['t']) for q in ps[a + 1:]):
            continue
        u, v_ = ps[a - 1], ps[b]
        der = max(r['x1'] for q in ps[a:b] for r in q['rs'])
        r0 = v_['rs'][0]
        izq = min(r['x0'] for q in ps[a:b] for r in q['rs'])
        bajo = max(r['y1'] for r in ps[b - 1]['rs'])
        if not (r0['x0'] > der - .1 * (der - izq) and r0['y0'] < ps[a]['rs'][0]['y0']) or any(r['y0'] > bajo and r['x0'] < der and r['x1'] > izq for q in ps if len(q['t']) > 12 for r in q.get('rs') or ()):
            continue                                             # la nota está en su lugar
        e, cn = b, sum(q['c'] * len(q['t']) for q in ps[a:b]) / sum(len(q['t']) for q in ps[a:b])
        while e < len(ps) and not chica(ps[e]) and not (e > b and ps[e].get('rs') and not ps[e].get('tabla') and not ps[e].get('tit') and abs(ps[e]['c'] - cn) < abs(ps[e]['c'] - cuerpo) and (any(chica(q) for q in ps[e + 1:]) or re.match(rf'^(?:[{notas.CIFRA}]|\*|\d{{1,3}}[).]?\s)', ps[e]['t']))):
            e += 1
        cu, no, re_ = ps[b:e], ps[a:b], ps[e:]
        if re.match(r'^[a-záéíóúüñ]', v_['t']) and (re.search(rf'[{LET}]-$', u['t']) or not FIN.search(u['t'])):
            u['t'] = _unir(u['t'], v_['t'], [0, 0], True)
            u['it'], u['rs'] = list(u.get('it') or ()) + list(v_.get('it') or ()), list(u['rs']) + list(v_['rs'])
            u['ren'] = (u.get('ren') or 1) + (v_.get('ren') or 1)
            u['ult'] = v_.get('ult', u.get('ult'))
            cu = cu[1:]
        if re_ and re.match(r'^[a-záéíóúüñ]', re_[0]['t']) and not FIN.search(no[-1]['t']):
            x, y = no[-1], re_[0]
            x['t'] = _unir(x['t'], y['t'], [0, 0], True)
            x['it'], x['rs'] = list(x.get('it') or ()) + list(y.get('it') or ()), list(x['rs']) + list(y['rs'])
            x['ren'] = (x.get('ren') or 1) + (y.get('ren') or 1)
            x['ult'] = y.get('ult', x.get('ult'))
            re_ = re_[1:]
        ps[:] = ps[:a] + cu + no + re_
        n += 1
        k = a + len(cu) + len(no)
    return n


def coser(sal, pags, X):
    """Une las palabras que quedaron cortadas en un escaneo porque entre las dos mitades había otra cosa: el número de página, una nota, un epígrafe,
    el cambio de hoja. Devuelve cuántas."""
    n = 0
    suelto = lambda q: len(q['t']) < 12 and not re.search(rf'[{LET}]{{3}}', q['t'])
    def candidatos(ps, pie):                                     # lo que puede seguir: salteando números, encabezados cortos y epígrafes
        v = [q for q in ps if not q.get('tabla') and not suelto(q) and not q.get('celda')]
        cerca = [q for q in v if bool(q.get('pie')) == pie][:4]
        otros = [q for q in v if not any(q is x for x in cerca)]
        return cerca + [q for q in otros if mitad(q['t'])] + [q for q in v[:3] if any(q is x for x in otros) and re.match(r'^[a-záéíóúüñ]', q['t'])]      # «daba ac-», una nota al pie de la primera columna, «ceso a una…»
    def mitad(t):                                                # «ción de sentido…»: el principio no es una palabra, así que es la otra mitad de una
        m = LO_QUE_SIGUE.match(t)
        w = m.group(1) if m else ''
        return len(w) >= 2 and w.islower() and (w in ('miento', 'mientos') or not palabras().conocida(w) and not (X and X.es(w)))
    for i, ps in enumerate(sal):
        if pags[i]['k'] == 'd':
            continue
        k = 0
        while k < len(ps):
            u = ps[k]
            if not CORTADA.search(u['t']) or u.get('tabla'):
                k += 1
                continue
            hecho = False
            for v in candidatos(ps[k + 1:], bool(u.get('pie'))):
                r = _cosida(u['t'], v['t'], X)
                if r:
                    u['t'] = (u['t'][:r[1]] + r[0] + ' ' + v['t'][r[2]:]).strip()
                    u['it'], u['rs'] = list(u.get('it') or ()) + list(v.get('it') or ()), list(u.get('rs') or ()) + list(v.get('rs') or ())
                    u['ren'] = (u.get('ren') or 1) + (v.get('ren') or 1)
                    ps[:] = [q for q in ps if q is not v]
                    n, hecho = n + 1, True
                    break
            if not hecho:
                k += 1
        sig = next((j for j in range(i + 1, min(len(sal), i + 3)) if sal[j]), None)
        if sig is None or pags[sig]['k'] == 'd':
            continue
        for pie in (False, True):
            fin = [q for q in ps if bool(q.get('pie')) == pie and not suelto(q) and not q.get('tabla')]
            cortadas = [q for q in reversed(fin[-3:]) if CORTADA.search(q['t'])][:1]
            cortadas += [q for q in reversed(fin) if CORTADA.search(q['t']) and not any(q is x for x in cortadas)]
            for z, u in enumerate(cortadas):
                for v in candidatos(sal[sig], pie):
                    if z and not mitad(v['t']):                  # más arriba en la hoja: solo si lo que sigue no es una palabra
                        continue
                    r = _cosida(u['t'], v['t'], X)
                    if r:
                        u['t'], v['t'] = u['t'][:r[1]] + r[0], v['t'][r[2]:]
                        sal[sig][:] = [q for q in sal[sig] if q['t']]
                        n += 1
                        break
            if not cortadas and fin:                             # «del grado de la persevera.» / «ción. Squire cree…»: el guion se leyó como un punto, o se perdió
                u, v = fin[-1], next((q for q in sal[sig] if bool(q.get('pie')) == pie and not suelto(q) and not q.get('tabla')), None)
                m, k_ = re.search(rf'([{LET}]{{2,}})[.,]?$', u['t']), LO_QUE_SIGUE.match(v['t']) if v else None
                if m and k_ and mitad(v['t']) and m.group(1)[-1:].islower() and (palabras().conocida(m.group(1) + k_.group(1)) or X and X.existe(m.group(1) + k_.group(1))):
                    u['t'], v['t'] = u['t'][:m.start(1)] + _con_tilde(m.group(1) + k_.group(1), X) + k_.group(2), v['t'][k_.end():]
                    sal[sig][:] = [q for q in sal[sig] if q['t']]
                    n += 1
    return n


def _a_ritmo(bs):
    """Una hoja escaneada con los renglones muy separados: cada uno había quedado en un bloque aparte. Los que siguen al mismo paso van juntos."""
    medio = lambda r: (r['y0'] + r['y1']) / 2
    al = sorted(r['y1'] - r['y0'] for b in bs for r in b)
    if len(al) < 6 or len(bs) < 4:
        return bs
    al = max(3.0, al[len(al) // 2])
    encima = lambda a, r: min(a['x1'], r['x1']) - max(a['x0'], r['x0']) > .5 * min(a['x1'] - a['x0'], r['x1'] - r['x0'])
    todos = [r for b in bs for r in b]
    dys = sorted(medio(r) - medio(a) for a, r in zip(todos, todos[1:]) if encima(a, r) and .7 * al < medio(r) - medio(a) < 4 * al)
    if len(dys) < 6:
        return bs
    paso = max(dys, key=lambda d: sum(abs(x - d) < .1 * al for x in dys))
    if sum(abs(x - paso) < .16 * paso for x in dys) < .5 * len(dys):
        return bs
    out = [list(bs[0])]
    for b in bs[1:]:
        a, r = out[-1][-1], b[0]
        if encima(a, r) and .8 * paso < medio(r) - medio(a) < 1.18 * paso and not tablas.CARACTER.search(a['t'] + r['t']):
            out[-1] += b
        else:
            out.append(list(b))
    return out


def _ultimo_repaso(x, cast, q, celda=False):
    """Las palabras de un párrafo escaneado (o de la celda de un cuadro), ya enteras: lo que se puede arreglar sin dudas. Devuelve si está en castellano."""
    X = lexico()
    cast = sentido.en_castellano(x['t'].split(), cast)
    if not cast:
        try:
            x['t'] = repaso.parrafo(x['t'], X, palabras(), False)
        except Exception:
            if DEPURA is not None:
                raise
        return cast
    v = [X.ficha(t, True) if len(t) > 3 else (t, False) for t in x['t'].split(' ')]
    q['arr'] = q.get('arr', 0) + sum(1 for _, b in v if b)
    v = [(re.sub(r'^(\W*¿)([Pp])orqué$', r'\1\2or qué', a), b) for a, b in v]      # «¿Porqué se habla…?»
    if not celda and len(v) < 14 and re.fullmatch(r'[O0Q@©€eo][.,]?', v[0][0]) and len(v) > 1 and re.match(r'^(?:19|20)\d\d\b', v[1][0]):
        v[0] = ('©', False)                                  # «O 2018, Eudeba»
    x['t'] = DOS_I.sub(_dos_i, ROMANO.sub(_romano, LO.sub(r'\1lo \2', MOTA.sub(r'\1 ', ' '.join(a for a, _ in v)))))
    try:
        x['t'] = repaso.parrafo(x['t'], X, palabras())
    except Exception:
        if DEPURA is not None:
            raise
    return cast


_RARAS = []


def _en_cursiva(it):
    """Las palabras en cursiva que pueden ser de otro idioma: no las de una oración entera en castellano («La transversalidad en el grupo es una dimensión…»)."""
    es, out, k = lexico().es, set(), 0
    while k < len(it):
        e = k
        while e < len(it) and int(it[e][1]) & 1:
            e += 1
        ws = [w for w in (re.sub(r'^\W+|\W+$', '', x[0]) for x in it[k:e]) if w]
        if ws and not (len(ws) >= 7 and sum(es(w.lower()) for w in ws) >= .75 * len(ws)):
            out.update(ws)
        k = max(e, k + 1)
    return out


def repasar_raras(pags, sal):
    """Con el escaneo entero ya armado, las palabras que no existen y se dibujan como una que sí: el propio texto dice cuál usa. Las que siguen sin existir
    quedan en q['raras'], para mirarlas en la hoja."""
    from . import raras as raras_
    if not _RARAS:
        _RARAS.append(raras_.Raras(lexico(), palabras()))
    R, cast = _RARAS[0], True
    partes = lambda x: [y for f in x['tabla']['filas'] for c in f for y in c if not y.get('tabla')] if x.get('tabla') else [x]
    todos = [(q, x) for q, ps in zip(pags, sal) if q['k'] == 'c' for x in ps]
    textos = [y['t'] for _, x in todos for y in partes(x)]
    doc, siglas, flechas = R.contar(textos), R.acronimos(textos), sum(len(raras_.FLECHA.findall(t)) for t in textos)
    R.del_texto(doc)
    flechas = flechas >= 12 and any('→' in t for t in textos)
    mayus = collections.Counter(m.group() for t in textos for m in re.finditer(rf'(?<![{LET}])[A-ZÁÉÍÓÚÑ][a-zà-ÿ]{{3,}}(?![{LET}])', t))
    for q, ps in zip(pags, sal):
        if q['k'] == 'c':
            q['arr'] = q.get('arr', 0) + raras_.primero_de_lista([x for x in ps if not x.get('tabla')])
    junto = ''.join(textos)
    angulares, de_hoja = junto.count('«') > junto.count('“'), {}
    for q, ps in zip(pags, sal):
        if q['k'] == 'c':
            ts = [y['t'] for x in ps for y in partes(x)]
            de_hoja[id(q)] = dict(abiertas={n for t in ts for n in [notas._abre({'t': t})] if n is not None}, con_asterisco=any(re.match(r'^\W{0,2}\*', t) for t in ts), casillas=sum(len(re.findall(r'\( \)', t)) for t in ts) >= 3)
    for q, x in todos:
        for y in partes(x):
            t = raras_.et_al(raras_.referencia(raras_.signos(y['t'], R.conocida, angulares, **de_hoja.get(id(q), {}))))
            if t != y['t']:
                q['arr'] = q.get('arr', 0) + 1
                y['t'] = t
            cast = sentido.en_castellano(y['t'].split(), cast)
            if cast:
                cur = _en_cursiva(y.get('it') or ())
                t = R.propios(R.siglas(R.parrafo(R.frases(y['t'], cur, flechas), doc, cur), siglas), doc, mayus, cur)
                if t != y['t']:
                    q['arr'] = q.get('arr', 0) + 1
                    y['t'] = t
                q.setdefault('raras', set()).update(R.faltan(t, doc, cur))
        if x.get('tabla'):
            x['t'] = tablas.texto(x['tabla'])


def en_otro_idioma(pags, sal):
    """Los títulos y las citas en inglés, francés, alemán o italiano, con el vocabulario de su idioma. Lo que ese vocabulario confirma deja de estar en duda."""
    X, P = lexico(), palabras()
    for q, ps in zip(pags, sal):
        if q['k'] != 'c':
            continue
        for x in ps:
            for y in ([y for f in x['tabla']['filas'] for c in f for y in c if not y.get('tabla')] if x.get('tabla') else [x]):
                t, firmes, cambios = lenguas.corregir(y['t'], y.get('it'), X.es, P.conocida, X.nombres)
                if cambios:
                    y['t'] = t
                    if y.get('it'):
                        y['it'] = lenguas.en_marcas(y['it'], cambios)
                if firmes:
                    q.setdefault('firmes', set()).update(firmes)
                    q['raras'] = {w for w in q.get('raras') or () if re.sub(r'^\W+|\W+$', '', w) not in firmes}
            if x.get('tabla'):
                x['t'] = tablas.texto(x['tabla'])


def enderezar(q):
    """Una hoja fotocopiada torcida: los renglones, las palabras y las rayas, como si estuviera derecha; si no, el final de un renglón queda más arriba que el
    principio del anterior y se mezclan. Deja en q['torcida'] cómo volver al lugar que tienen en la hoja."""
    rs = [r for b in q['bs'] for r in b]
    if q.get('torcida') or len(rs) < 6 or not all(r.get('eje') and r.get('l') for r in rs):
        return
    alt = consenso._altura
    v = sorted((alt(r['eje'], r['x1']) - alt(r['eje'], r['x0'])) / (r['x1'] - r['x0']) for r in rs if r['x1'] - r['x0'] > 100)
    if len(v) < 5:
        return
    a = v[len(v) // 2]
    if not .006 < abs(a) < .2 or v[3 * len(v) // 4] - v[len(v) // 4] > .5 * abs(a) + .004:
        return
    cx, cy = (q.get('ancho') or max(r['x1'] for r in rs)) / 2, (q.get('alto') or max(r['y1'] for r in rs)) / 2
    ida = lambda x, y: (x + a * (y - cy), y - a * (x - cx))
    for r in rs:
        ys = {w: alt(r['eje'], w) for q_ in r['l'] for w in q_[:2]}
        m0, m1 = alt(r['eje'], r['x0']), alt(r['eje'], r['x1'])
        alto = max(1.0, r['y1'] - r['y0'] - abs(m1 - m0))
        r['orig'] = (r['x0'], r['y0'], r['x1'], r['y1'])
        r['l'] = [(ida(w[0], ys[w[0]])[0], ida(w[1], ys[w[1]])[0]) + tuple(w[2:]) for w in r['l']]
        r['eje'] = [ida(x, y) for x, y in r['eje']]
        r['x0'], y0 = ida(r['x0'], m0)
        r['x1'], y1 = ida(r['x1'], m1)
        ym = (y0 + y1) / 2
        r['y0'], r['y1'] = ym - .53 * alto, ym + .47 * alto
    ray = q.get('rayas')
    if ray:
        H = [(ida(x0, ya), ida(x1, yb), g) for x0, x1, ya, yb, g in ray.get('h') or ()]
        V = [(ida(xa, y0), ida(xb, y1), g) for xa, xb, y0, y1, g in ray.get('v') or ()]
        q['rayas'] = dict(ray, h=[[p[0], s[0], p[1], s[1], g] for p, s, g in H], v=[[p[0], s[0], p[1], s[1], g] for p, s, g in V])
    q['torcida'] = a
    nb = [b for g in sentido.ordenar(consenso.tramos(rs)) for b in sentido.en_bloques(g)]
    if nb and sum(map(len, nb)) == len(rs):
        q['bs'], q['orde'] = nb, True


def armar(pags, castellano=True):
    """Texto de cada página, ya limpio, y los datos de cortes y encabezados."""
    for q in pags:                                           # los cuadros del texto viejo de una hoja que después se leyó de nuevo: ya no son de ella
        if q['k'] == 'c' and q.get('tab') and not any(tablas.CARACTER.fullmatch(r['t']) for b in q['bs'] for r in b):
            q.pop('tab')
        if q['k'] == 'c' and not q.get('tab'):
            try:
                repaso.repetidos(q)
            except Exception:
                if DEPURA is not None:
                    raise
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
        if q['k'] == 'c' and not q.get('tab'):
            try:
                enderezar(q)
            except Exception:
                if DEPURA is not None:
                    raise
    if any(q['k'] == 'c' for q in pags):
        try:
            cursiva.por_texto(pags, lexico().es if castellano else None)
        except Exception:
            if DEPURA is not None:
                raise
    sueltos = sacar_numeros(pags) if len(pags) >= 4 else {}
    COMPUESTAS.clear()
    for q in pags:
        if q['k'] == 'd':
            for b in q['bs']:
                for r in b:
                    COMPUESTAS.update(w.lower() for w in re.findall(rf'(?<![{LET}-])[{LET}]{{3,}}-[{LET}]{{3,}}(?![{LET}-])', r['t']))
    if COMPUESTAS:                                           # si también la trae toda junta, o junta es una palabra conocida, el guion es de un corte viejo («ele-mental»)
        juntas = {w.lower() for q in pags if q['k'] == 'd' for b in q['bs'] for r in b for w in re.findall(rf'[{LET}]{{6,}}', r['t'])}
        for w in [w for w in COMPUESTAS if w.replace('-', '') in juntas or palabras().conocida(w.replace('-', ''))]:
            COMPUESTAS.discard(w)
    for i, q in enumerate(pags):
        if q['k'] == 'd':                                    # los ejes de un gráfico quedan en la ficha, como lo que no pasa al .md
            q['bs'] = [b for b in q['bs'] if not (len(b) == 1 and b[0].get('eje'))]
        q['bs'], n = sacar_bordes(q['bs'], q['alto'], rep, i)
        nums.append(sueltos.get(i, n))
    if len(pags) >= 4:
        for i, n in numeros_de_escaneo(pags).items():
            nums[i] = nums[i] if nums[i] is not None else n
    # cuerpo de letra del texto (solo páginas digitales: en un escaneo el tamaño no es confiable)
    c = collections.Counter()
    for q in pags:
        if q['k'] == 'd':
            for b in q['bs']:
                for r in b:
                    c[round(r['c'] * 2) / 2] += len(r['t'])
    cuerpo = c.most_common(1)[0][0] if c else None
    cortes, sal, ant = [0, 0], [], None
    ritmo = _ritmo([b for q in pags if q['k'] == 'd' for b in q['bs']])
    cuantas = repaso.contar_rayas(pags)
    repaso.LLAVES[0] = sum(r['t'].count('{') for q in pags if q['k'] == 'c' for b in q.get('bs') or () for r in b) >= 5
    altos = [(r['h'], len(r['t'])) for q in pags if q['k'] != 'd' for b in q['bs'] for r in b if r.get('h')]
    for q in pags:
        vista = None
        if q['k'] != 'd' and altos:                          # el alto de la letra del texto: el de esta hoja, o el de todo el escaneo si acá hay poco
            v = [(r['h'], len(r['t'])) for b in q['bs'] for r in b if r.get('h')]
            v = v if sum(n for _, n in v) > 600 else altos
            vista = float(np.median(np.repeat([h for h, _ in v], [n for _, n in v])))
        rotulos = []
        if q['k'] == 'c' and not q.get('tab'):
            try:
                repaso.hoja(q, lexico() if castellano else None, castellano, cuantas)
                repaso.manuscrito(q, palabras(), lexico() if castellano else None)
                repaso.ejes(q)
            except Exception:                                # el repaso es una ayuda
                if DEPURA is not None:
                    raise
        if q['k'] == 'c' and not q.get('tab'):
            try:
                catalogo(q)
            except Exception:
                if DEPURA is not None:
                    raise
        if q['k'] == 'c' and not q.get('tab') and not q.get('lista_'):
            todos = [r for b in q['bs'] for r in b]
            if todos and all(r.get('l') for r in todos):
                lomo = None if q.get('orde') else sentido.dos_paginas(todos, q['ancho'], q['alto'])
                if lomo:                                         # dos páginas en una hoja: primero una y después la otra
                    lados = [[r for r in todos if (r['x0'] + r['x1']) / 2 < lomo], [r for r in todos if (r['x0'] + r['x1']) / 2 >= lomo]]
                    pos = {id(r): k for k, r in enumerate(todos)}
                    seguido = sum(pos[id(a)] > pos[id(b)] for a in lados[0][::3] for b in lados[1][::3])
                    if seguido:                                  # si ya venía una página y después la otra, se deja
                        q['bs'] = [b for v in lados if v for g in sentido.ordenar(consenso.tramos(v)) for b in sentido.en_bloques(g)]
                        todos = [r for b in q['bs'] for r in b]
                antes = sentido.BAJADAS[0]
                nb = [b for g in sentido.ordenar(consenso.tramos(todos)) for b in sentido.en_bloques(g)] if not lomo else None
                if nb and not q.get('orde') and (sentido.mezcladas(todos) or orden_puntos(nb) > orden_puntos(q['bs']) + 4):
                    q['bs'], q['orde'] = nb, True
                elif nb and sentido.BAJADAS[0] > antes and orden_puntos(nb) > orden_puntos(q['bs']) - 3.5:
                    q['bs'] = nb                                 # una figura que empieza debajo de las dos columnas, o el encabezado arriba de la segunda
                partidos, n = sentido.partir_en_calles([r for b in q['bs'] for r in b], palabras().conocida) if not lomo else (None, 0)
                if n:                                        # una calle angosta: renglones que pasan de una columna a la otra
                    nb = [b for g in sentido.ordenar(consenso.tramos(partidos)) for b in sentido.en_bloques(g)]
                    corta = lambda bs: sum(len(re.findall(r'[a-záéíóúñ]-\s+(?!(?:y|o|e|u)\b)[a-záéíóúñA-Z]', r['t'])) for b in bs for r in b)
                    c0, c1, p0, p1 = corta(q['bs']), corta(nb), orden_puntos(q['bs']), orden_puntos(nb)
                    if nb and (c0 - c1 >= 2 and p1 > p0 - 8 or p1 > p0 + 4 or c0 > c1 and p1 > p0 - 1):
                        q['bs'], q['orde'] = nb, True
                nb = sentido.franjas_mezcladas(q['bs']) if not lomo else None
                if nb:
                    q['bs'], q['orde'] = nb, True
        if q['k'] == 'c' and not q.get('tab'):
            q['bs'] = _a_ritmo(q['bs'])
        if q['k'] == 'c' and not q.get('tab'):
            try:
                if len((q.get('rayas') or {}).get('h') or ()) < 2:      # sin rayas dibujadas, los números de un índice no son la columna de un cuadro
                    repaso.numeros_de_indice(q)
            except Exception:
                if DEPURA is not None:
                    raise
            antes = q['bs']
            if not q.get('lista_'):
                cuadros_de_escaneo(q, vista)
            if q.get('tab') and all(t['tipo'] == 'puntas' for t in q['tab']):      # solo renglones con algo en cada punta: primero, los rótulos del margen
                luego, tab, con_numero = q['bs'], q.pop('tab'), 0
                q['bs'] = antes
                try:
                    con_numero = repaso.numeros_de_indice(q)
                    rotulos = repaso.rotulos(q)
                except Exception:
                    if DEPURA is not None:
                        raise
                if rotulos or con_numero:
                    cuadros_de_escaneo(q, vista)
                else:
                    q['bs'], q['tab'] = luego, tab
        if q['k'] == 'c' and q.get('tab') and not rotulos:       # lo que quedó afuera de los cuadros también puede ser un índice
            try:
                repaso.numeros_de_indice(q)
            except Exception:
                if DEPURA is not None:
                    raise
        if q['k'] == 'c':
            repaso.unir_filas(q['bs'])
            try:
                if not q.get('lista_'):
                    repaso.etiquetas_de_figura(q)
            except Exception:
                if DEPURA is not None:
                    raise
        if q['k'] == 'c' and not rotulos:
            try:
                rotulos = repaso.rotulos(q)
            except Exception:
                if DEPURA is not None:
                    raise
        ps, co = parrafos(q['bs'], cuerpo if q['k'] == 'd' else None, ritmo if q['k'] == 'd' else None, vista)
        if q.get('ancho'):
            alinear(ps, q['bs'], q['ancho'])
        if rotulos:                                          # los rótulos del margen, al lado de su párrafo
            repaso.ubicar(ps, [x for g in rotulos for x in parrafos([g], None, None, vista)[0]])
        for x in ps if q.get('tab') else ():
            if tablas.CARACTER.fullmatch(x['t']):
                x['tabla'] = q['tab'][ord(x['t']) - tablas.CERO]
                if q['k'] == 'c':
                    _cuadro_parejo(x['tabla'])
                    _porcientos(x['tabla'])
                x.update(t=tablas.texto(x['tabla']), it=(), tit=0, al=None, n=False)
        cortes[0] += co[0]
        cortes[1] += co[1]
        if q['k'] == 'c':
            try:
                q['notas_despues'] = notas_despues(ps)
            except Exception:
                if DEPURA is not None:
                    raise
        for k in range(len(ps) - 1, 0, -1) if q['k'] == 'c' else ():      # «…una tercera guerra mundial?” y el propósito…»: la frase sigue
            u, v = ps[k - 1], ps[k]
            if re.match(r'^[a-záéíóúñ]{1,3} [a-záéíóúñ]|^[a-záéíóúñ]{4,}', v['t']) and re.search(r'[?!]["”»)]*$', u['t']) and len(u['t'].split()) >= 12 and not any(x.get('tabla') or x.get('tit') or x.get('mar') or x.get('al') for x in (u, v)):
                u['t'] += ' ' + v['t']
                u['it'], u['rs'] = list(u.get('it') or ()) + list(v.get('it') or ()), list(u.get('rs') or ()) + list(v.get('rs') or ())
                u['ren'] = (u.get('ren') or 1) + (v.get('ren') or 1)
                del ps[k]
        for x in ps if q['k'] == 'c' else ():
            if x.get('it') and not x.get('tabla'):
                x['it'] = cursiva.completar(x['it'], bool(repaso.FICHA.match(x['t'])))
        if q['k'] == 'c' and castellano:                     # las palabras que el guion partía ya están enteras: último repaso
            cast = True
            for x in ps:
                if x.get('tabla'):                           # y adentro de cada celda
                    for c_ in (c_ for f in x['tabla']['filas'] for c_ in f):
                        for y in c_:
                            if re.search(rf'[{LET}]{{2}}', y['t']) and not y.get('tabla'):
                                cast = _ultimo_repaso(y, cast, q, True)
                    x['t'] = tablas.texto(x['tabla'])
                else:
                    cast = _ultimo_repaso(x, cast, q)
        for x in ps:
            x['t'] = simbolos.con_y(x['t'], q['k'] in 'cso')
            if castellano:
                x['t'] = LETRA_NUM.sub(_letra, x['t'])
        if q['k'] == 'c' and ps:
            try:
                repaso.llamadas(ps)
                repaso.coma_final(ps)
            except Exception:
                if DEPURA is not None:
                    raise
        pie = next((k for k, x in enumerate(ps) if k and notas.ABRE.match(x['t'])), len(ps))
        for k, x in enumerate(ps):
            x['pie'] = k >= pie                              # las notas al pie no cortan la oración que sigue en la otra hoja
        if 1 < pie < len(ps) and ps[pie - 1]['chico'] and ps[pie - 1]['c'] < .9 * max(x['c'] for x in ps[:pie - 1]) and re.match(r'^[a-záéíóúüñ(]', ps[pie - 1]['t']):
            ps[pie - 1]['pie'] = True                        # el final de una nota que viene de la hoja anterior
            u, v = next((x for x in reversed(ant or []) if x['pie']), None), ps[pie - 1]
            m, n = re.search(rf'([{LET}]+)-$', u['t']) if u else None, re.match(rf'^([{LET}]+)([)\]»”"’]*[.,;:]?)\s*', v['t'])
            if m and n and palabras().conocida(m.group(1) + n.group(1)):
                u['t'], v['t'] = u['t'][:-1] + n.group(1) + n.group(2), v['t'][n.end():]
        if q['k'] == 'c':
            notas.al_pie(ps)
        u = next((x for x in reversed(ant or []) if not x['mar'] and not x['pie']), None)
        if ps and u and u['t'].rfind('“') > u['t'].rfind('”'):      # la cita que empezó en la hoja anterior
            ps[0]['viene'] = True
        q['repuestas'] = notas.completar(ps)
        u, v = next((x for x in reversed(ant or []) if not x['mar'] and not x['pie']), None), next((x for x in ps if not x['mar']), None)
        if u and v:                                          # la palabra cortada entre dos páginas queda en la primera
            m = re.search(rf'([{LET}]+)-$', u['t'])
            n = re.match(rf'^([{LET}]+)([)\]»”"’]*[.,;:]?[{notas.CIFRA}]{{0,3}}[.,;:]?)(?=\s|$)\s*', v['t']) or re.match(rf'^([{LET}]+)([)\]»”"’]*[.,;:]?)\s*', v['t'])
            if m and n and n.group(1)[:1].islower() and palabras().conocida(m.group(1) + n.group(1)):
                u['t'] = u['t'][:m.start(1)] + _con_tilde(m.group(1) + n.group(1), lexico() if castellano and q['k'] == 'c' else None) + n.group(2)
                v['t'] = v['t'][n.end():]
                ps = [x for x in ps if x['t']]
        sal.append(ps)
        if ps:
            ant = ps
    if any(q['k'] in 'cso' for q in pags):
        for q, ps in zip(pags, sal):
            if q['k'] in 'cso':                              # una mota sola no es un párrafo
                ps[:] = [x for x in ps if x.get('tabla') or re.search(r'\w', x['t']) and not re.fullmatch(r'\W*[a-zà-ÿ]\W*', x['t']) or re.fullmatch(r'\W*(?:\*\s*){3}\W*|…|\.{3}', x['t']) or
                         any(formulas.CERO <= ord(ch) for ch in x['t'])]
        try:
            coser(sal, pags, lexico() if castellano else None)
        except Exception:
            if DEPURA is not None:
                raise
    if any(q['k'] == 'c' for q in pags):
        try:
            notas.por_texto([ps for q, ps in zip(pags, sal) if q['k'] == 'c'])
        except Exception:
            if DEPURA is not None:
                raise
    if castellano and any(q['k'] == 'c' for q in pags):
        try:
            repasar_raras(pags, sal)
        except Exception:
            if DEPURA is not None:
                raise
    if castellano and any(q['k'] == 'c' for q in pags):
        try:
            en_otro_idioma(pags, sal)
        except Exception:
            if DEPURA is not None:
                raise
    if any(q['k'] == 'c' for q in pags):
        todos = [y for q, ps in zip(pags, sal) if q['k'] == 'c' for x in ps for y in ([z for f in x['tabla']['filas'] for c_ in f for z in c_] if x.get('tabla') else [x])]
        for f in (repaso.comillas, repaso.comilla_perdida, repaso.subrayados_ajenos, repaso.iniciales):
            try:
                f(todos)
            except Exception:
                if DEPURA is not None:
                    raise
    if castellano and any(q['k'] == 'c' for q in pags):
        for f in (cursiva.siglas, cursiva.anios, cursiva.objeto_a, cursiva.de_amorrortu):
            f(todos)
    if any(q['k'] == 'c' for q in pags):
        cursiva.sin_cola(todos)
        cursiva.titulos(todos)
    if castellano and repaso.LLAVES[0]:
        cursiva.llaves([x for q, ps in zip(pags, sal) if q['k'] == 'c' for x in ps], lexico().es)
    for abre in (False, True):                               # las llamadas van de a una: se corrige la que rompe la serie
        ls = [(q, m, pq['k'] == 'd') for pq, ps in zip(pags, sal) for q in ps for m in re.finditer(f'[{notas.CIFRA}]{{1,3}}', q['t']) if bool(m.start() == 0 and notas.ABRE.match(q['t'])) == abre]
        ns = [notas.numero(m.group()) for _, m, _ in ls]
        for (q, m, digital), a, b in reversed(list(zip(ls, ns, notas.corregir(ns)))):
            if a != b and not digital:                           # en un digital, el número que trae el PDF es el que es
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
    """LibreOffice, con varios a la vez en la misma máquina, a veces no llega a arrancar: se prueba de nuevo, con un perfil limpio."""
    f = os.path.join(tmp, os.path.splitext(os.path.basename(ruta))[0] + '.' + a.split(':')[0])
    for k in range(4):
        casa = tempfile.mkdtemp(dir=tmp)
        try:
            r = subprocess.run(['soffice', f'-env:UserInstallation=file://{casa}/perfil', '--headless', '--convert-to', a, '--outdir', tmp, ruta],
                               capture_output=True, timeout=300, env=dict(os.environ, HOME=casa)).returncode
        except subprocess.TimeoutExpired:
            r = 'tarda'
        shutil.rmtree(casa, ignore_errors=True)
        if os.path.exists(f):
            return f
        print('LibreOffice no arrancó:', r, flush=True)
        time.sleep(1 + 2 * k)
    return None


def de_word(ruta):
    """(texto en Markdown, cuántas fotos tiene) de un .docx. Si el archivo está raro, lo lee pandoc."""
    from . import word
    try:
        ps, fo, fotos = word.leer(ruta)
        rotas = sum(_sanar(q) for q in ps)                       # si venía de un PDF, las palabras cortadas son muchas: «directa mente»
        if rotas >= 3:
            for q in ps:
                _sanar(q, True)
        v = [notas.visible(formulas.escribir(_md(q), fo)) for q in ps]
        t = '\n\n'.join(x for x in v if x.strip())
        if t.strip():
            return unicodedata.normalize('NFC', t), fotos
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, zipfile.BadZipFile) as e:
        print('Word raro:', type(e).__name__, flush=True)
    return _pandoc(ruta, 'docx'), 0


def _sanar(q, todas=False):
    """Un Word hecho a partir de un PDF: la viñeta «·» y las palabras partidas por un espacio («disca pacidad»). Devuelve cuántas juntó."""
    if q.get('tabla'):
        return sum(_sanar(x, todas) for f in q['tabla']['filas'] for c in f for x in c)
    q['t'] = PUNTO_LISTA.sub('• ', q['t'])
    P, ws, out = palabras(), q['t'].split(' '), []
    for w in ws:
        m, n = re.search(rf'(?:^|[^{LET}])([{LET}]{{2,}})$', out[-1]) if out else None, re.match(rf'([a-záéíóúüñ]{{2,}})', w)
        if m and n:
            x, y = m.group(1), n.group(1)
            sabe = P.conocida(x) and P.conocida(y)
            if len(x + y) >= 5 and P.conocida(x + y) and (not sabe or todas and y in SUFIJOS and len(y) > 3):
                out[-1] += w
                continue
        out.append(w)
    n = len(ws) - len(out)
    if n:
        q['t'] = ' '.join(out)
    return n


def _pandoc(ruta, de):
    r = subprocess.run(['pandoc', '-f', de, '-t', 'gfm-raw_html', '--wrap=none', ruta], capture_output=True, text=True, timeout=300)
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', r.stdout)
    return unicodedata.normalize('NFC', t).strip()


CURSIVA = re.compile(r'(?<![\w*\\])\*(?=[^\s*])[^*\n]+?(?<=[^\s\\])\*(?![\w*])')


def sin_confirmar(ps, pags, id_):
    """(tira con los recortes de las palabras en duda, {id, an, d: [[página, párrafo, palabra, texto, confirmaciones, qué vieron, qué
    vieron los nuevos, antes, después, alto donde empieza, ancho]]}), para que alguien las mire y se corrijan en el .md. Las que
    tienen de 12 para arriba en «confirmaciones» se dan por buenas: van para controlar. La tira tiene una o más columnas de «an»
    píxeles de ancho; el alto lleva sumado 16.000 por cada columna. Si las dudosas son muchas no se guarda nada: ese texto
    necesita otra lectura, no que lo miren palabra por palabra."""
    n = sum(1 for q in pags for u in q.get('sin') or [] if not u.get('listo'))
    fo = [(p, i, l) for p, q in enumerate(pags) for i, l in enumerate(q.get('form') or []) if len(l) > 3 and l[3] is not None]
    total = sum(len(r['t'].split()) for q in pags if q['k'] == 'c' for b in q['bs'] for r in b)
    hay = any(q.get('sin') for q in pags) or fo
    if n > MAX_PALABRAS and n > MAX_PARTE * total or not hay:
        return None
    filas, ims, vistas = [], [], set()
    for p, i, l in fo[:5 * MAX_PALABRAS]:                        # las fórmulas en duda: [página, -1, número, LaTeX, seguridad, …, alto donde empieza, ancho, alto]
        filas.append([p, -1, i, l[0], round(l[1], 2), [], [], '', '', 0, l[3].shape[1], l[3].shape[0]])
        ims.append(l[3])
    for p, x in enumerate(ps):
        for k, q in enumerate(x):
            for (pg, d), w in sorted(cursiva.dudas(q['t'], q.get('it') or ()).items(), key=lambda z: z[1]):
                u = pags[pg]['sin'][d] if pg < len(pags) and pags[pg].get('sin') and d < len(pags[pg]['sin']) else None
                if not u or (pg, d) in vistas or len(filas) >= MAX_FILAS:
                    continue
                vistas.add((pg, d))
                filas.append([p, k, w, notas.visible(q['t'].split(' ')[w]), u['n'], u['vio'][:5], u['ex'], notas.visible(u['antes']), notas.visible(u['sigue']), 0, u['im'].shape[1]])
                ims.append(u['im'])
    if not ims:
        return None
    an, y, c, lugar = max(i.shape[1] for i in ims), 0, 0, []
    for f, i in zip(filas, ims):
        if y + i.shape[0] > ALTO_TIRA:
            y, c = 0, c + 1
        lugar.append((c, y))
        f[9] = y + ALTO_TIRA * c
        y += i.shape[0]
    a = np.full((max(y + i.shape[0] for (_, y), i in zip(lugar, ims)), an * (c + 1)), 255, np.uint8)
    for (c, y), i in zip(lugar, ims):
        a[y:y + i.shape[0], c * an:c * an + i.shape[1]] = i
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray((np.round(a / 85) * 85).astype(np.uint8)).save(b, 'WEBP', lossless=True, quality=80, method=4)
    return b.getvalue(), dict(id=id_, an=an, d=filas)


def renglones_de(q):
    """Los renglones de una página leída: [(x0, y0, x1, y1, texto)]. Los de un cuadro están adentro de sus celdas."""
    rar = {cursiva.nuc(w) for w in q.get('raras') or ()}         # las palabras que no están en ningún diccionario, también en duda
    marcar = lambda r: ' '.join('\x01' + x[2] if len(x) > 3 and x[3] or rar and cursiva.nuc(x[2]) in rar else x[2] for x in r['l']) if r.get('l') else r['t']
    def todos():
        for r in [r for b in q['bs'] for r in b]:
            if q.get('tab') and tablas.CARACTER.fullmatch(r['t']):
                yield from (z for f in q['tab'][ord(r['t']) - tablas.CERO]['filas'] for c in f for x in c for z in x['rs'])
            else:
                yield r
    return [(*(r.get('orig') or (r['x0'], r['y0'], r['x1'], r['y1'])), marcar(r)) for r in todos()]


def convertir(item, tmp, limite=None, con_ocr=True, cons=False):
    """Devuelve (texto .md, datos). Levanta ValueError si el archivo no es un texto."""
    t0 = time.time()
    tipo, id_ = item['tipo'], item['id']
    if tipo in ('Video', 'Audio'):
        raise ValueError('no es un texto')
    if item.get('solo_ocr') and tipo != 'PDF':
        raise ValueError('igual')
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
    if item.get('solo_ocr'):                                  # de los digitales, solo los que por dentro son un escaneo
        if b'%PDF' not in magia[:8] or not clasificar.con_ocr_a_la_vista(ruta):
            raise ValueError('igual')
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
            cuerpo, fotos = de_word(con)
        cuerpo = simbolos.con_y('\n'.join(SUAVE.sub('', simbolos.llanas(simbolos.traducir(x, '', True))) for x in cuerpo.split('\n')))
        n, raras, mez, sig = medir(cuerpo)
        if clase in ('docx', 'doc', 'rtf') and (n < 5 or n < 45 * fotos):      # un Word que solo tiene fotos (de un libro, por ejemplo): se lee como PDF
            pdf = _soffice(con, 'pdf', tmp)
        if not pdf:
            datos = dict(paginas=1, tipos='d', w=[n], r={0: dict(raras)} if raras else {}, m={0: mez[:60]} if mez else {},
                         s=[sig], sim=[len(SIN_SIGNO.findall(cuerpo))], cortes=[0, 0], mayus=mayusculas(cuerpo), idioma=idioma_de(cuerpo), clase=clase,
                         de_donde='archivo original')
            md = re.sub(r'\n{3,}', '\n\n', cabecera(item, datos) + '\n' + cuerpo + '\n')
            if cons and os.environ.get('CON_FICHAS') and clase in ('docx', 'doc', 'rtf'):
                try:
                    from . import fichas
                    datos['ficha'] = fichas.de_word(_soffice(con, 'pdf', tmp), id_)
                except Exception as e:
                    datos['sin_ficha'] = type(e).__name__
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
    if item.get('hojas'):                                     # solo algunas hojas, que se leen de nuevo para poner en lugar de las guardadas
        with pymupdf.open(pdf) as d, pymupdf.open() as o:
            for n in item['hojas']:
                o.insert_pdf(d, from_page=n - 1, to_page=n - 1)
            pdf = os.path.join(tmp, 'hojas.pdf')
            o.save(pdf)
    mate = any(re.search(r'estad[ií]st|matem[aá]t|biof[ií]s|f[ií]sica\b|qu[ií]mica', u.get('materia', ''), re.I) for u in item['usos'])
    pags, inf = leer_pdf(pdf, tmp, idioma, con_ocr, limite, cons, mate)
    if not pags:
        raise ValueError('sin páginas')
    # los renglones como se leyeron, para la ficha; con una marca, las palabras que los dos programas vieron distinto
    crudas = [renglones_de(q) for q in pags] if cons else None
    guardado = None
    if cons and os.environ.get('CON_FICHAS') and any(q['k'] == 'c' for q in pags):      # lo leído, para poder armar el texto otra vez sin volver a leer
        guardado = hojas.guardar(pags, inf, idioma=idioma, clase=clase, id=id_, **({'de': item['hojas']} if item.get('hojas') else {}))
    md, datos = redactar(item, pags, inf, idioma, clase, cons, pdf, crudas)
    if guardado:
        datos['hojas'] = (guardado, dict(id=id_, pags=len(pags)))
    datos['seg'] = round(time.time() - t0, 1)
    return md, datos


def redactar(item, pags, inf, idioma='spa', clase='pdf', cons=True, pdf=None, crudas=None):
    """Con las páginas leídas, el .md y sus datos. Sin «pdf» (armado de nuevo con lo guardado), no hay ficha ni recortes."""
    id_ = item['id']
    ps, imp, cortes, rep = armar(pags, idioma == 'spa')
    volados = sum(len(re.findall(f'[{notas.CIFRA}]+', q['t'])) for x in ps for q in x)
    textos = [notas.visible('\n\n'.join(formulas.escribir(_md(q), pags[i].get('form') or []) for q in x)) for i, x in enumerate(ps)]
    med = [medir(formulas.CARACTER.sub(' ', ' '.join(q['t'] for q in x))) for x in ps]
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
    fo = [q.get('form') or [] for q in pags]                         # fórmulas de cada página: cuántas y cuántas quedaron dudosas
    datos['form'] = [[len(v), sum(map(formulas.dudosa, v))] if v else 0 for v in fo]
    datos['cur'] = sum(1 for t in textos for _ in CURSIVA.finditer(t))
    if cons:
        datos.update(repu=sum(q.get('rep', 0) for q in pags))
        if tercero.hay():                                        # de las palabras revisadas de cada página, cuántas confirmaron 0, 1, 2 y 3 lectores
            datos['conf'] = [q.get('conf') or 0 for q in pags]
        datos.update(cons=2 if red.hay() else 1, dud=[q.get('dud', 0) for q in pags], dis=[q.get('dis', 0) for q in pags],
                     red=sum(1 for q in pags if q.get('red')), arr=sum(q.get('arr', 0) for q in pags),
                     orde=sum(1 for q in pags if q.get('orde')), mac=int(any(q.get('mac') for q in pags)),
                     lec=dict(collections.Counter(q.get('lec', 0) for q in pags if q['k'] == 'c')), solas=sum(1 for q in pags if q.get('sola')),
                     quedan=sum(1 for q in pags if q.get('queda')))
    if cons and pdf and tercero.hay():                           # las palabras que nadie confirmó: dónde quedaron y cómo se ven
        try:
            datos['palabras'] = sin_confirmar(ps, pags, id_)
        except Exception as e:                                   # los recortes son una ayuda: el texto sale igual
            datos['palabras'], datos['sin_tira'] = None, f'{type(e).__name__}: {str(e)[:80]}'
        datos['npal'] = sum(1 for q in pags for u in q.get('sin') or [] if not u.get('listo'))
        datos['mirar'] = sum(1 for f in datos['palabras'][1]['d'] if f[4] < 2) if datos['palabras'] else 0      # las que van en la tira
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
    if cons and pdf and os.environ.get('CON_FICHAS'):            # la página más difícil, en imagen, para revisarla a ojo
        try:
            from . import fichas
            datos['ficha'] = fichas.de_texto(pdf, pags, crudas, datos, id_)
        except Exception as e:
            datos['sin_ficha'] = type(e).__name__
    datos['letras'] = sum(map(len, textos))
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


CADA_TANTO = 30 * 60                                     # segundos: cada cuánto se manda lo que haya


class Paquete:
    def __init__(self, parte):
        self.parte, self.n, self.enviados = parte, 0, 0
        self.fichas = None
        if os.environ.get('CON_FICHAS'):
            from . import fichas
            self.fichas = fichas.Paquete(os.environ.get('TANDA', 'base') + 'f', parte)
        from . import fichas as fi
        self.palabras = fi.Paquete(os.environ.get('TANDA', 'base') + 'w', parte)
        self.hojas = fi.Paquete(os.environ.get('TANDA', 'base') + 'h', parte, 'json.gz')
        self.vaciar()

    def vaciar(self):
        self.md, self.filas, self.bytes, self.desde = [], [], 0, time.time()

    def sumar(self, id_, md, fila):
        fi = fila.pop('ficha', None)
        if fi and self.fichas:
            self.fichas.sumar(id_, *fi)
        pal = fila.pop('palabras', None)
        if pal:
            self.palabras.sumar(id_, *pal)
        ho = fila.pop('hojas', None)
        if ho:
            self.hojas.sumar(id_, *ho)
        self.filas.append(fila)
        if md:
            self.md.append((id_, md))
            self.bytes += len(md.encode())
        if self.bytes > PAQUETE_MB * 2 ** 20:
            self.cerrar()
        elif time.time() - self.desde > CADA_TANTO and len(self.filas) >= 2:      # si la máquina se cae, que no se pierda todo
            self.cerrar()
            if self.fichas:
                self.fichas.cerrar()
            self.palabras.cerrar()
            self.hojas.cerrar()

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
                if fila['estado'] == 'no: igual':             # un digital que no hacía falta leer de nuevo
                    cuenta['igual'] += 1
                    continue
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
    paq.palabras.cerrar()
    paq.hojas.cerrar()
    print('Resumen:', dict(cuenta), flush=True)
