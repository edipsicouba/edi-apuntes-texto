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

from . import buzon, clasificar, consenso, cursiva, formulas, notas, red, sentido, simbolos, tercero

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
SUAVE = re.compile(rf'(?<=[{LET}])¬(?=[a-záéíóúüñ])')        # el guion de corte de un Word viejo, que quedó en medio del renglón


def _limpio(t):
    t = unicodedata.normalize('NFC', SUAVE.sub('', simbolos.llanas(t.replace('\u00ad', '-')).replace('\ufb01', 'fi').replace('\ufb02', 'fl')
                              .replace('\ufb00', 'ff').replace('\ufb03', 'ffi').replace('\ufb04', 'ffl')
                              .replace('\u200b', '').replace('\ufeff', '')))
    return re.sub(r'[ \t\u00a0\u2002-\u200a\u202f\u205f\u3000]+', ' ', t).strip()


LIGA = re.compile('[\ufb00-\ufb04] \\w')


def _falso(a, c, x1, z):
    """¿El espacio «c» está encima de la letra de antes? «Classiﬁ cación»: algunos programas guardan uno después de cada «ﬁ», que no se ve."""
    return c['c'] == ' ' and a is not None and a['c'].isalpha() and c['bbox'][0] < x1 - .12 * z


def _dict(p):
    bs = [b for b in p.get_text('dict', flags=FLAGS)['blocks'] if b['type'] == 0]
    if LIGA.search(p.get_text('text', flags=FLAGS | pymupdf.TEXT_PRESERVE_LIGATURES)):
        bs = [b for b in p.get_text('rawdict', flags=FLAGS | pymupdf.TEXT_PRESERVE_LIGATURES)['blocks'] if b['type'] == 0]
        for b in bs:
            for l in b['lines']:
                for s in l['spans']:
                    t, a, x1 = '', None, 0
                    cs = s.pop('chars')
                    for c, d in zip(cs, cs[1:] + [None]):
                        if not (_falso(a, c, x1, s['size']) and '\ufb00' <= a['c'] <= '\ufb04' and (d is None or d['bbox'][0] < x1 + .1 * s['size'])):
                            t += c['c']
                            a, x1 = c, c['bbox'][2]
                    s['text'] = t
                    if cs:
                        s['origin'] = cs[0]['origin']
    if all(l['dir'][0] > .99 for b in bs for l in b['lines']) and not any(s['font'].endswith('GlyphLessFont') for b in bs for l in b['lines'] for s in l['spans']):
        _pegar(bs)
        bs = [b for b in bs if b['lines']]
    return bs


MARCA_ITEM = re.compile(r'\(?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,5})[.)\]]-?|\[\d{1,3}\]')
LLAMADA = re.compile(r'\d{1,3}(?:\s?[,;–-]\s?\d{1,3})?|\*{1,3}')


def _pegar(bs):
    """El PDF guarda cada pedazo de un renglón por su lado cuando cambia la altura o la sangría, y a veces en otro orden. Acá se pegan a su
    renglón las llamadas de nota (chicas y levantadas) y los números, las letras y las viñetas de las listas."""
    ls = []
    for b in bs:
        for l in b['lines']:
            sp = [s for s in l['spans'] if s['text'].strip()]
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
    M = p.rotation_matrix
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
                    if tramo is None or tramo['text'][-1:].isspace() and not c['c'].isspace():
                        tramo = {k: v for k, v in s.items() if k != 'chars'}
                        tramo.update(text='', bbox=list(c['bbox']))
                        sp.append(tramo)
                    tramo['text'] += c['c']
                    t = tramo['bbox']
                    t[0], t[1], t[2], t[3] = min(t[0], c['bbox'][0]), min(t[1], c['bbox'][1]), max(t[2], c['bbox'][2]), max(t[3], c['bbox'][3])
            l['spans'] = sp
            v = [s['bbox'] for s in sp if s['text'].strip()]
            if v:
                l['bbox'] = (min(x[0] for x in v), min(x[1] for x in v), max(x[2] for x in v), max(x[3] for x in v))
            l['viva'] = bool(v)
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
    return [b for b in bs if b['lines']]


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
        elif s['flags'] & 1 and s['size'] < .93 * cuerpo and not (sigue.isalpha() and not t.endswith(' ')) and re.fullmatch(r'\s*(?:\d{1,3}|\*{1,3})(?:\s?[,;–-]\s?\d{1,3})*\s*', t):
            t = re.sub(r'[\d*]', lambda m: notas.propio(m.group()), t)
        out.append(t)
    return ''.join(out)


CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]')
JI = re.compile(r'\ufffd(?=(?:²|2)\s*(?:=|\(|[<>]))')            # «�² = 6,95»: ji cuadrado
VINETA_MALA = re.compile(r'^(?:\ufffd{1,2}(?:\s+(?=\S)|(?=[A-ZÁÉÍÓÚÑ¿¡«"“(]))|[λνυϖ]\s*(?=[A-ZÁÉÍÓÚÑ¿¡«"“(][a-záéíóúñA-ZÁÉÍÓÚÑ])|[§Øüø]\s+(?=[^\W\d]{2}))')   # un dibujo sin nombre al empezar el renglón: una viñeta


def bloques(p, nuestra, unir=True, cajas=None, ocultas=()):
    """Bloques de la página, cada uno con sus renglones: [{'t', 'x0', 'y0', 'x1', 'y1', 'c' (cuerpo), 'n' (negrita)}].
    En nuestros escaneos mejorados se usa solo la capa que pusimos (la última): el original puede traer otra vieja."""
    out = []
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
            t = JI.sub('χ', VINETA_MALA.sub('• ', CONTROL.sub('\ufffd', t)))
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
    return formulas.CARACTER.sub(' ', ' ¶ '.join(q['t'] for q in ps))


def desorden(bs, cuerpo=None):
    """Cuánto de la página no tiene sentido: pares imposibles y mayúsculas en mitad de la oración."""
    return sentido.desorden(_texto(bs, cuerpo))


def orden_puntos(bs):
    """Qué tan bien se siguen los renglones en este orden (más es mejor)."""
    t = ' '.join(r['t'] for b in bs for r in b)
    return .8 * sentido.fluidez(t)[1] - 2 * sentido.mayusculas(t)


def en_orden(p, nuestra, bs, cajas=None, ocultas=()):
    """La página leída por columnas, si así los renglones se siguen mejor que en el orden en que la guarda el PDF."""
    if sum(len(b) for b in bs) < 6:
        return bs, False
    sueltos = [r for b in bloques(p, nuestra, unir=False, cajas=cajas, ocultas=ocultas) for r in b]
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
    return dict(bs=bs, dud=dud, conf=conf, sin=sin, form=leidas, arr=arr, buenas=ok, lecturas=len(ls), orde=orde, red=con_red, dist=dist, notas=n_notas, giro=giro)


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
        if len(g) >= 4 and len(pares) >= 3 and sum(0 < b[0] - a[0] == b[1] - a[1] for a, b in pares) >= .8 * len(pares):
            for i, n, _, _, r in g:
                out.setdefault(i, n)
                pags[i]['bs'] = [b for b in ([z for z in b if z is not r] for b in pags[i]['bs']) if b]
    return out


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
        n = _de_hoja(r['t'])
        if n is not None:
            fuera.add(id(r))
            numero = n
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


def _corte_a_proposito(b, i, der, ancho):
    """¿El renglón de antes se cortó a propósito? Si la primera palabra de este entraba en lo que sobró, no es un párrafo que sigue:
    es una lista sin viñetas, una dirección, un verso. Un texto angosto al lado de un dibujo no cuenta: ahí el margen es otro."""
    a, r = b[i - 1], b[i]
    w = r['t'].split(' ')[0]
    entra = (r['x1'] - r['x0']) * (len(w) + 1) / max(1, len(r['t']))
    hueco = der - a['x1']
    if hueco < entra + .1 * ancho or a['t'].endswith('-') or len(r['t']) < 2 or r['y0'] < a['y0'] + .5 * (a['y1'] - a['y0']):   # o es el mismo renglón, muy separado
        return False
    cerca = [x['x1'] for x in (b[i - 2:i - 1] if i > 1 else []) + [r]]
    if any(abs(a['x1'] - x) < .025 * ancho for x in cerca):
        return False
    if re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']):
        return not re.search(r'(?:^|\s)(?:[A-ZÁÉÍÓÚÑ]\.|de|del|la|el|los|las|y|e|o|en|a|por|con|para|que|se|al|un|una)$', a['t'])
    return not re.search(r'[,;]$', a['t']) and hueco > entra + .2 * ancho and not re.search(r'(?:^|\s)(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|que|se|al|un|una|su|sus|no|es)$', a['t'])


def _francesa(bs):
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
                no += not fin                                    # afuera, en mitad de la oración: es un párrafo común
            elif abs(r['x0'] - x) < .5 * alto:
                si += (not fin) + (a['x0'] > izq + .8 * alto)    # adentro, en mitad de la oración o después de otro de adentro
        v.append((True if si and si > 3 * no else None if si or no else False, izq, x, alto))
    return [x if s or s is False and any(t and abs(i - izq) < alto and abs(y - x) < .6 * alto for t, i, y, _ in v) else None for s, izq, x, alto in v]


def _por_items(bs):
    """Digital: el PDF corta los bloques donde cambia la sangría, y en una bibliografía eso cae en mitad de cada ítem. Los bloques seguidos
    de una columna que van con sangría francesa se vuelven a cortar: uno por ítem."""
    dy = [r['y0'] - a['y0'] for b in bs for a, r in zip(b, b[1:]) if r['y0'] > a['y0'] + 2]
    dy += [q[0]['y0'] - b[-1]['y0'] for b, q in zip(bs, bs[1:]) if 2 < q[0]['y0'] - b[-1]['y0'] < 2.6 * (b[-1]['y1'] - b[-1]['y0'])]
    dy.sort()
    if len(dy) < 3:
        return bs
    paso = dy[len(dy) // 2]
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


def _margen(r, todos):
    """Hasta dónde llega el texto en la columna del renglón."""
    alto = max(1, r['y1'] - r['y0'])
    return max((x['x1'] for x in todos if abs(x['x0'] - r['x0']) < 5 * alto and abs(x['c'] - r['c']) < .15 * max(x['c'], r['c'])), default=r['x1'])


def _no_entraba(a, r, der):
    """¿El renglón «a» está lleno? La primera palabra de «r» no entraba en lo que sobró hasta el margen."""
    w = r['t'].split(' ')[0]
    return a['x1'] + (r['x1'] - r['x0']) * (len(w) + 1) / max(1, len(r['t'])) > der + .15 * (a['y1'] - a['y0'])


def parrafos(bs, cuerpo=None):
    """Junta los renglones en párrafos: [{'t', 'tit'}]. Une las palabras cortadas por el guion."""
    out = []
    cortes = [0, 0]
    if cuerpo:
        bs = _por_items(bs)
    pasos = sorted(r['y0'] - a['y0'] for b in bs for a, r in zip(b, b[1:]) if r['y0'] > a['y0'] + 2)
    paso = pasos[len(pasos) // 2] if len(pasos) >= 4 else 0      # de un renglón al que sigue, en casi toda la página
    for b, adentro in zip(bs, _francesa(bs)):
        izq = sorted(r['x0'] for r in b)[len(b) // 4]
        der = max(r['x1'] for r in b)
        ancho = max(1, der - izq)
        act = None
        for i, r in enumerate(b):
            aparte = False
            nuevo = act is None or bool(re.match(rf'^[{simbolos.VINETA}]\s', r['t'])) or bool(formulas.CARACTER.fullmatch(r['t'].rstrip('.,;'))) or bool(i and formulas.CARACTER.fullmatch(b[i - 1]['t'].rstrip('.,;')) and re.match(r'[^a-záéíóúñ]', r['t'])) or bool(notas.ABRE.match(r['t']) or notas.ABRE_MIN.match(r['t']) and FIN.search(b[i - 1]['t']))   # cada nota al pie, en su párrafo
            if act is not None and not nuevo and _sigue_inciso(act['t'], r['t']) and not b[i - 1]['t'].endswith('-'):
                nuevo = True
            if act is not None and not nuevo:
                a = b[i - 1]
                alto = max(1, a['y1'] - a['y0'])
                corto = a['x1'] < der - .18 * ancho                      # el renglón de antes no llega al margen
                sangria = r['x0'] > izq + .9 * alto and r['x0'] < izq + .35 * ancho and a['x0'] <= izq + .9 * alto
                if adentro is not None and r['x0'] > adentro - .5 * alto and a['y1'] > r['y0'] - .9 * alto and not (
                        corto and FIN.search(a['t']) and re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"]', r['t']) and not _no_entraba(a, r, der)):
                    pass                                                 # sangría francesa: sigue el mismo ítem
                elif FIN.search(a['t']) and (corto or sangria or adentro is not None):
                    nuevo = True
                elif adentro is not None and a['x0'] > adentro - .5 * alto and re.match(r'^[A-ZÁÉÍÓÚÑ0-9¿¡«“"—–-]', r['t']) and not re.search(r'[-,]$|(?:^|\s)(?:de|del|la|el|los|las|y|e|o|en|a|por|con|para|and|of|the|in|&)$', a['t']):
                    nuevo = True                                         # otro ítem, aunque el de antes termine sin punto (una dirección web)
                elif abs(r['c'] - a['c']) > .22 * max(r['c'], a['c']) and cuerpo:
                    nuevo = True
                elif not r.get('tam') and a['n'] != r['n'] and (corto or a['n'] and act['n']) and re.match(rf'^[^{LET}]*[A-ZÁÉÍÓÚÑ¿¡]', r['t']):
                    nuevo = True                                         # digital: un título en negrita y lo que sigue
                elif not r.get('tam') and (r['y0'] - a['y0'] > 1.45 * paso and r['y0'] - a['y1'] > .45 * alto if paso else r['y0'] - a['y1'] > .9 * alto) and not (
                        re.match(r'^[a-záéíóúüñ]{2,}', r['t']) and not FIN.search(a['t'])) and not a['t'].endswith('-'):
                    nuevo = True                                         # digital: un renglón en blanco en el medio
                elif r.get('tam') and act['ren'] >= 2 and act['chico'] is not None and FIN.search(a['t']) and all(x['c'] < .86 * act['c'] / act['l'] for x in b[i:i + 2]):
                    nuevo = True                                         # la letra se achica: empiezan las notas
                elif re.match(rf'^(?:[{simbolos.VINETA}\-–—]\s|\d{{1,2}}[.)]\s|[a-z][.)]\s)', r['t']) and (corto or FIN.search(a['t'])):
                    nuevo = True
                elif r.get('tam') and _corte_a_proposito(b, i, der, ancho):
                    nuevo = aparte = True
            if nuevo:
                act = dict(t=r['t'], c=r['c'] * len(r['t']), l=len(r['t']), n=r['n'], ren=1, y0=r['y0'], y1=r['y1'], chico=r.get('tam'), it=cursiva.de_renglon(r), sep=aparte, pri=r, ult=r, fr=adentro is not None,
                           cont=i == 0 and adentro is not None and r['x0'] > adentro - .5 * max(1, r['y1'] - r['y0']),
                           mar=isinstance(r.get('b'), tuple) and r['b'][1:2] == (red.MARGEN,))
                out.append(act)
            else:
                act['t'] = _unir(act['t'], r['t'], cortes)
                act['c'] += r['c'] * len(r['t'])
                act['l'] += len(r['t'])
                act['n'] = act['n'] and r['n']
                act['ren'] += 1
                act['y1'] = r['y1']
                act['ult'] = r
                act['it'] = act['it'] + cursiva.de_renglon(r)
    # un bloque que sigue la oración del anterior
    fin = []
    todos = [r for b in bs for r in b]
    for q in out:
        q['c'] /= max(1, q['l'])
        if fin and not q['sep']:
            a = fin[-1]
            sigue = re.match(rf'^[{notas.CIFRA}]{{0,3}}\s*[a-záéíóúüñ(,;]', q['t']) and not FIN.search(a['t']) and not INCISO.match(q['t'])
            guion = re.search(rf'[{LET}]-$', a['t']) and re.match(r'^[a-záéíóúüñ]', q['t'])
            tope = .25 if a['chico'] is None or q['chico'] is None else .12 if min(a['ren'], q['ren']) > 1 else .17
            if cuerpo and not sigue and not guion and q['chico'] is None and a['n'] == q['n'] and not INCISO.match(q['t']) and not re.match(rf'^[{simbolos.VINETA}\-–—]\s|^\d{{1,3}}[.)]', q['t']):
                u, r = a['ult'], q['pri']                        # digital: el PDF corta un bloque cuando cambia la sangría
                al = max(1, u['y1'] - u['y0'])
                item = INCISO.match(a['t']) or re.match(rf'^[{simbolos.VINETA}]\s', a['t'])
                if u['y0'] + .5 * al < r['y0'] < u['y1'] + .45 * al and abs(u['c'] - r['c']) < .08 * u['c'] and (not FIN.search(a['t']) or item and a['pri']['x0'] + .5 * al < r['x0']) and \
                        -.5 * al < r['x0'] - a['pri']['x0'] < 5 * al and _no_entraba(u, r, _margen(r, todos)):
                    sigue = True
            if q['cont'] and a['fr'] and not guion and not INCISO.match(q['t']) and not re.match(rf'^[{simbolos.VINETA}\-–—]\s', q['t']):
                sigue = True                                     # el bloque empieza adentro: viene del ítem de antes
            if (sigue or guion) and a['mar'] == q['mar'] and a['ren'] >= 1 and abs(a['c'] - q['c']) < tope * max(a['c'], q['c']):
                a['t'] = _unir(a['t'], q['t'], cortes)
                a['ren'] += q['ren']
                a['ult'] = q['ult']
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


INCISO = re.compile(r'^(?:([a-z])|(\d{1,2})|([ivx]{1,5}))([.)])[-–]?\s')
ROMANOS = 'i ii iii iv v vi vii viii ix x xi xii xiii xiv xv'.split()


def _sigue_inciso(a, b):
    """¿«b» empieza con el inciso que sigue al de «a»? («a) …» y «b) …», «1. …» y «2. …»)"""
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
    if re.fullmatch(r'[-=*_ ]{12,}', t):                         # una raya hecha con guiones bajos
        return ''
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
        k = 's' if (nuestra or (img > .6 and vis < 200) or vis and clasificar.ocr_a_la_vista(p)) else 'd'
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
            nos = len(SIN_SIGNO.findall(tx))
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
                    q['bs'], q['orde'] = en_orden(p, nuestra, _doble(bloques(p, nuestra, cajas=cajas, ocultas=ocultas)), cajas, ocultas)
                    q['form'] = leidas
                    ws = PALABRA.findall(formulas.CARACTER.sub(' ', ' '.join(r['t'] for b in q['bs'] for r in b)))
                    q['n'] = len(ws)
            except Exception as e:
                q['falla'] = type(e).__name__
        hacer = leer or k == 's' and q['k'] == 's'
        if cons and not hacer and k == 'd' and len(ws) >= 25:    # digital: solo si el texto que guarda no se entiende
            q['pro'] = _raras(ws, mate or bool(q.get('form'))) + desorden(q['bs'])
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
        q.update(bs=r['bs'], k='c', giro=r['giro'], dud=r['dud'], dis=r['dist'], conf=r['conf'], sin=r['sin'], form=r['form'], red=r['red'], arr=r['arr'], lec=r['lecturas'], orde=r['orde'],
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
    sueltos = sacar_numeros(pags) if len(pags) >= 4 else {}
    for i, q in enumerate(pags):
        q['bs'], n = sacar_bordes(q['bs'], q['alto'], rep)
        nums.append(sueltos.get(i, n))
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
            cuerpo = _pandoc(con, 'docx')
        cuerpo = simbolos.con_y('\n'.join(SUAVE.sub('', simbolos.llanas(simbolos.traducir(x, '', True))) for x in cuerpo.split('\n')))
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
    mate = any(re.search(r'estad[ií]st|matem[aá]t|biof[ií]s|f[ií]sica\b|qu[ií]mica', u.get('materia', ''), re.I) for u in item['usos'])
    pags, inf = leer_pdf(pdf, tmp, idioma, con_ocr, limite, cons, mate)
    if not pags:
        raise ValueError('sin páginas')
    # los renglones como se leyeron, para la ficha; con una marca, las palabras que los dos programas vieron distinto
    marcar = lambda r: ' '.join('\x01' + x[2] if len(x) > 3 and x[3] else x[2] for x in r['l']) if r.get('l') else r['t']
    crudas = [[(r['x0'], r['y0'], r['x1'], r['y1'], marcar(r)) for b in q['bs'] for r in b] for q in pags] if cons else None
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
    if cons and tercero.hay():                                   # las palabras que nadie confirmó: dónde quedaron y cómo se ven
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
    print('Resumen:', dict(cuenta), flush=True)
