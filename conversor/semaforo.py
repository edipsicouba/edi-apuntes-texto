"""Semáforo de calidad de la versión en texto (6/12/2026).

Se mide sobre el Word que sale de la conversión, antes de reemplazar el PDF de la web:
  - palabras por página del original: muy pocas = el original era casi todo imágenes.
  - palabras desconocidas: palabras en minúscula que no existen en castellano ni en inglés
    (OCR sucio, palabras pegadas o cortadas).
  - mayúsculas a mitad de oración: palabra común con mayúscula después de una palabra en minúscula y sin
    punto («... los objetivos previstos puede Cuando los equipos ...»): huella de renglones mezclados.
  - signos raros: fichas con letras y números mezclados o símbolos extraños.
Rojo = no se reemplaza (queda el escaneo). Amarillo = se reemplaza, pero conviene mirarlo.
En los registros de GitHub (públicos) nunca se escribe texto de los apuntes: solo números y colores.
"""
import glob
import re
import unicodedata
from collections import Counter

# letras del castellano y del francés (sin las francesas, «symptômes» se partía en «sympt» + «mes»)
LETRAS = "A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÂÇÈÊËÎÏÔÙÛŸŒÆàâçèêëîïôùûÿœæ"
PALABRA = re.compile(rf"[{LETRAS}]+(?:-[{LETRAS}]+)*")
RARO = re.compile(r"[A-Za-zÁ-ú][0-9]|[0-9][A-Za-zÁ-ú]|[^\w\s.,;:¿?¡!()«»\"'“”‘’\-–—/%°\[\]·…*+=<>&@#]")
MARCA = re.compile(r'\[(?:\d+|·)\]')
CABECERA = 'Apuntes digitales · EDI Psicología UBA'
AVISO = 'Versión en texto hecha a partir del escaneo'
COMUNES = set('''el la los las un una unos unas lo al del de en con por para sin sobre entre desde hasta hacia
según tras ante bajo y e o u ni que como cuando donde mientras si no se es son era fue ser está están este esta
estos estas ese esa esos esas aquel aquella su sus mi mis tu tus nos les le me te ya pero sino aunque porque pues
también tampoco así más menos muy todo toda todos todas otro otra otros otras cada cual cuales quien quienes
hay ha han había puede pueden debe deben tiene tienen hace hacen dicho dicha uno dos tres'''.split())

LIMITES = dict(min_palabras_hoja=60, rojo_desconocidas=8.0, amarillo_desconocidas=4.0,
               rojo_mayusculas=4.0, amarillo_mayusculas=2.0, amarillo_raros=3.0,
               rojo_parrafos=4.0, amarillo_parrafos=2.0)
# palabras cortas que existen (las demás de una o dos letras en minúscula suelen ser restos del OCR)
CORTAS = set('''a e o u y de el la lo le me te se si no ya mi tu su en es un al ni ha he va da di ve vi ir yo os ti fe ah oh
eh ex del los las les nos con por sin una uno qué que más mas muy tan son fue ver dar han hay ser era fui vez dos tal
sea sus mis tus ese esa eso así aún ahí acá allá of to in on at is it as an or by be we he me my us do go if no so up'''.split())


class Diccionario:
    """Castellano + inglés + francés (hunspell, leído con spylls; muchos textos citan en francés). Cachea cada palabra."""
    def __init__(self):
        from spylls.hunspell import Dictionary
        self.dic = []
        for patron in ('es_AR', 'es_ES', 'es_*', 'es', 'en_US', 'fr_FR', 'fr'):
            for f in sorted(glob.glob(f'/usr/share/hunspell/{patron}.dic')):
                base = f[:-4]
                if any(d[0] == base for d in self.dic):
                    continue
                idioma = patron[:2]
                if any(d[0].split('/')[-1].startswith(idioma) for d in self.dic):
                    continue
                self.dic.append((base, Dictionary.from_files(base)))
        if not self.dic:
            raise RuntimeError('faltan los diccionarios de hunspell (apt: hunspell-es hunspell-en-us)')
        self.cache = {}

    def existe(self, w):
        if w not in self.cache:
            ok = any(d.lookup(w) for _, d in self.dic)
            if not ok and '-' in w:
                ok = all(any(d.lookup(p) for _, d in self.dic) for p in w.split('-') if p)
            self.cache[w] = ok
        return self.cache[w]


_DIC = None


def diccionario():
    global _DIC
    if _DIC is None:
        _DIC = Diccionario()
    return _DIC


def parrafos(ruta):
    if ruta.endswith('.docx'):
        from docx import Document
        ps = [p.text for p in Document(ruta).paragraphs]
    else:
        import pymupdf
        ps = [b[4].replace('\n', ' ') for p in pymupdf.open(ruta) for b in p.get_text('blocks') if b[6] == 0]
    ps = [unicodedata.normalize('NFC', re.sub(r'\s+', ' ', t)).strip() for t in ps]
    return [t for t in ps if t and not t.startswith(CABECERA) and not t.startswith(AVISO)]


def medir(ruta, hojas=None):
    dic = diccionario()
    pars = parrafos(ruta)
    texto = MARCA.sub(' ', ' '.join(pars))
    palabras = PALABRA.findall(texto)
    minus = [w for w in palabras if len(w) >= 3 and w.islower()]
    desconocidas = sum(1 for w in minus if not dic.existe(w))
    mayus = 0
    for t in pars:
        toks = MARCA.sub(' ', t).split()
        for a, b in zip(toks, toks[1:]):
            if re.fullmatch(r'[a-záéíóúüñ]{2,}', a) and b[:1].isupper() and b.lower() in COMUNES and b[1:].islower():
                mayus += 1
    fichas = texto.split()
    raros = sum(1 for x in fichas if RARO.search(x))
    # párrafos ilegibles: más del 30 % de sus palabras en minúscula no existen (o son restos de una o dos letras)
    medidos = ilegibles = 0
    for t in pars:
        mm = [w for w in re.findall(rf'[{LETRAS}]+', MARCA.sub(' ', t)) if w.islower()]
        if len(mm) < 12:
            continue
        medidos += 1
        malas = sum(1 for w in mm if (len(w) <= 2 and w not in CORTAS) or (len(w) >= 3 and not dic.existe(w)))
        if malas / len(mm) > .30:
            ilegibles += 1
    n = max(1, len(palabras))
    hojas = int(hojas) if str(hojas or '').isdigit() and int(hojas) > 0 else None
    m = dict(palabras=len(palabras), n_mayusculas=mayus, n_desconocidas=desconocidas,
             palabras_por_hoja=round(len(palabras) / hojas, 1) if hojas else None,
             desconocidas=round(100 * desconocidas / max(1, len(minus)), 2),
             mayusculas=round(1000 * mayus / n, 2),
             raros=round(100 * raros / max(1, len(fichas)), 2),
             parrafos_ilegibles=round(100 * ilegibles / max(1, medidos), 1), n_ilegibles=ilegibles)
    m['color'], m['motivo'] = color(m)
    return m


def color(m):
    L = LIMITES
    motivos, rojo, amarillo = [], False, False
    if m['palabras_por_hoja'] is not None and m['palabras_por_hoja'] < L['min_palabras_hoja']:
        rojo = True; motivos.append('poco texto por página: casi todo imágenes')
    # en textos cortos unos pocos casos no alcanzan para decidir
    nm, nd = m.get('n_mayusculas', 99), m.get('n_desconocidas', 99)
    if m['mayusculas'] >= L['rojo_mayusculas'] and nm >= 5:
        rojo = True; motivos.append('renglones en desorden')
    elif m['mayusculas'] >= L['amarillo_mayusculas'] and nm >= 3:
        amarillo = True; motivos.append('posibles renglones en desorden')
    if m['desconocidas'] >= L['rojo_desconocidas'] and nd >= 10:
        rojo = True; motivos.append(f"muchas palabras que no existen ({m['desconocidas']:.1f} %)")
    elif m['desconocidas'] >= L['amarillo_desconocidas'] and nd >= 5:
        amarillo = True; motivos.append(f"bastantes palabras que no existen ({m['desconocidas']:.1f} %)")
    ni = m.get('n_ilegibles', 99)
    if m.get('parrafos_ilegibles', 0) >= L['rojo_parrafos'] and ni >= 3:
        rojo = True; motivos.append(f"párrafos ilegibles ({m['parrafos_ilegibles']:.1f} %)")
    elif m.get('parrafos_ilegibles', 0) >= L['amarillo_parrafos'] and ni >= 2:
        amarillo = True; motivos.append(f"algunos párrafos ilegibles ({m['parrafos_ilegibles']:.1f} %)")
    if m['raros'] >= L['amarillo_raros']:
        amarillo = True; motivos.append('signos raros')
    return ('rojo' if rojo else 'amarillo' if amarillo else 'verde'), '; '.join(motivos)


def parecido(ruta_a, ruta_b):
    """Cuánto del texto nuevo coincide con el viejo (pares de palabras seguidas), en %."""
    def pares(r):
        w = re.findall(r'[a-záéíóúüñ]{2,}', MARCA.sub(' ', ' '.join(parrafos(r))).lower())
        return Counter(zip(w, w[1:]))
    a, b = pares(ruta_a), pares(ruta_b)
    return round(100 * sum((a & b).values()) / max(1, sum(b.values())), 1)


def color_antes(mv, r, par):
    """Cómo estaba la versión vieja: lo que dice la geometría del escaneo (columnas, cortes, imágenes),
    cuánto cambió el texto al rehacerlo y las medidas del texto viejo."""
    motivos, rojo, amarillo = [], False, False
    if r.get('paginas_columnas'):
        rojo = True; motivos.append(f"{r['paginas_columnas']} págs. a dos columnas leídas mezcladas")
    if r.get('dobles_descartadas'):
        rojo = True; motivos.append(f"{r['dobles_descartadas']} págs. cortadas al medio")
    if r.get('paginas_imagen'):
        amarillo = True; motivos.append(f"{r['paginas_imagen']} págs. con imágenes perdidas")
    if par is not None:
        if par < 80:
            rojo = True; motivos.append(f'el texto cambió mucho al rehacerlo ({par:.0f} % igual)')
        elif par < 90:
            amarillo = True; motivos.append(f'el texto cambió al rehacerlo ({par:.0f} % igual)')
    if mv:
        if mv['color'] == 'rojo': rojo = True
        elif mv['color'] == 'amarillo': amarillo = True
        if mv['motivo']: motivos.append(mv['motivo'])
    return ('rojo' if rojo else 'amarillo' if amarillo else 'verde'), '; '.join(motivos)
