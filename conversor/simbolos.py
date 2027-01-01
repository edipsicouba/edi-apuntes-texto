"""Símbolos (1/1/2027): viñetas y signos que los PDF guardan con letras de símbolos (Symbol, Wingdings) y que salían como un
cuadradito o como «�», las letras matemáticas y la «&» que los programas leen como «€» o «£».

Word escribe las viñetas y las fórmulas viejas con letras de símbolos: el PDF guarda el lugar del dibujo (U+F0B7), no el signo.
Acá está qué signo es cada uno. Lo que no se sabe qué es queda como «�»: esas palabras se leen de la imagen (base_md.reponer)."""
import re
import unicodedata

NO = '\ufffd'
_S = {0x20: ' !∀#∃%&∋()∗+,−./0123456789:;<=>?', 0x40: '≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_', 0x60: '‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼',
      0xA0: '€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…|—↵', 0xC0: 'ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓', 0xE0: '◊⟨®©™∑(((⌈⌊⌊{{{|'}
SYMBOL = {b + i: c for b, v in _S.items() for i, c in enumerate(v)}
SYMBOL.update({0xF1: '⟩', 0xF2: '∫', 0xF3: '⌠', 0xF4: '|', 0xF5: '⌡', 0xF6: ')', 0xF7: ')', 0xF8: ')', 0xF9: '⌉', 0xFA: '|', 0xFB: '⌋',
               0xFC: '}', 0xFD: '}', 0xFE: '}'})
TROZOS = {0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF, *range(0xF2, 0xFF)}   # pedazos de paréntesis, llaves e integrales
WINGDINGS = {0x21: '✏', 0x22: '✂', 0x28: '☎', 0x2A: '✉', 0x3E: '☛', 0x46: '☞', 0x4A: '☺', 0x4C: '☹', 0x6C: '●', 0x6D: '○', 0x6E: '■', 0x6F: '□',
             0x70: '□', 0x71: '❑', 0x72: '❒', 0x73: '◆', 0x74: '◆', 0x75: '◆', 0x76: '❖', 0x77: '◆', 0x78: '☒', 0x9E: '•', 0x9F: '•', 0xA0: '▪', 0xA1: '○',
             0xA7: '▪', 0xA8: '□', 0xAB: '★', 0xB6: '★', 0xD8: '➢', 0xDC: '➲', 0xDF: '←', 0xE0: '→', 0xE1: '↑', 0xE2: '↓', 0xE7: '⇐', 0xE8: '➔', 0xE9: '⬆',
             0xEA: '⬇', 0xEF: '⇦', 0xF0: '⇨', 0xF1: '⇧', 0xF2: '⇩', 0xF3: '⇔', 0xFB: '✗', 0xFC: '✓', 0xFD: '☒', 0xFE: '☑', **{0x80 + i: f'{i}' for i in range(0, 1)},
             **{0x81 + i: f'{i + 1})' for i in range(10)}, **{0x8C + i: f'{i + 1})' for i in range(10)}}
W3 = {0x75: '►', 0x7D: '►', 0x84: '►', 0x67: '←', 0x22: '↑', 0x21: '←', 0x23: '→', 0x24: '↓', 0x70: '▲', 0x71: '▼', 0x74: '◄'}
W2 = {0x50: '✓', 0x52: '☑', 0x53: '☒', 0x4F: '✗', 0x97: '●', 0x95: '•', 0x96: '•', 0x98: '●', 0xA2: '■', 0xA3: '□', 0xF2: '★'}
# ancho de cada letra de Symbol, en milésimos del cuerpo: muchos PDF guardan uno cualquiera, y sin él no se ve el espacio que sigue
_A = {32: '250 333 713 500 549 833 778 439 333 333 500 549 250 549 250 278 500 500 500 500 500 500 500 500 500 500 278 278 549 549 549 444 549 722 667 722 612 611 763 603 '
          '722 333 631 722 686 889 722 722 768 741 556 592 611 690 439 768 645 795 611 333 863 333 658 500 500 631 549 549 494 439 521 411 603 329 603 549 549 576 521 549 549 '
          '521 549 603 439 576 713 686 493 686 494 480 200 480 549',
      160: '750 620 247 549 167 713 500 753 753 753 753 1042 987 603 987 603 400 549 411 549 549 713 494 460 549 549 549 549 1000 603 1000 658 823 686 795 987 768 768 823 768 '
           '768 713 713 713 713 713 713 713 768 713 790 790 890 823 549 250 713 603 603 1042 987 603 987 603 494 329 790 790 786 713 384 384 384 384 384 384 494 494 494 494',
      241: '329 274 686 686 686 384 384 384 384 384 384 494 494 494'}
ANCHOS = {b + i: int(w) / 1000 for b, v in _A.items() for i, w in enumerate(v.split())}


def ancho(c, fuente):
    """Ancho verdadero de una letra de Symbol, en cuerpos (0: no es de Symbol)."""
    if 'symbol' not in fuente.lower() or 'opensymbol' in fuente.lower():
        return 0
    n = ord(c)
    return ANCHOS.get(n - 0xF000 if 0xF000 <= n <= 0xF0FF else n if n < 256 else 0, 0)


VINETA = '•▪■●○►✓➢➔❖◆❑❒□➲★☞☛✗'
ES_SIMBOLO = re.compile(r'symbol|wingding|webding|dingbat|zapfd|monotypesorts', re.I)
PRIVADA = re.compile('[\ue00b-\uf8ff]')                  # las U+E000 a U+E00A son las cifras voladas de notas.py
MATE = re.compile('[\U0001d400-\U0001d7ff∫√∑∏∂]')


def _tabla(fuente):
    f = fuente.lower()
    if 'wingdings3' in f or 'wingdings 3' in f:
        return W3
    if 'wingdings2' in f or 'wingdings 2' in f:
        return W2
    return WINGDINGS if 'wing' in f or 'ding' in f or 'opensymbol' in f or 'monotypesorts' in f else SYMBOL   # LibreOffice: las viñetas de Word


def traducir(t, fuente, abre=False):
    """Texto de un tramo escrito con «fuente», con sus signos. «abre»: está al principio del renglón (ahí es una viñeta)."""
    if not t.strip():
        return t
    simb = bool(ES_SIMBOLO.search(fuente))
    if not simb and not PRIVADA.search(t):
        return t
    tab, out = _tabla(fuente), []
    for c in t:
        n = ord(c)
        if 0xF000 <= n <= 0xF0FF:
            n -= 0xF000
            if not simb:                                  # letra privada en una fuente común: casi siempre una viñeta
                r = {0xB7: '•', 0xA7: '▪', 0xD8: '➢', 0xFC: '✓', 0xE0: '→', 0x76: '❖'}.get(n) or SYMBOL.get(n, NO)
            else:
                r = tab.get(n) or (NO if tab is not SYMBOL else SYMBOL.get(n, NO))
            if r == NO and abre and not ''.join(out).strip():
                r = '•'
            out.append(' ' if n == 0x20 else r)
        elif 0xE00B <= n <= 0xF8FF:
            out.append('•' if abre and not ''.join(out).strip() else NO)
        elif simb and tab is not SYMBOL and n > 0x20 and c not in VINETA and unicodedata.category(c)[0] != 'S':
            out.append(tab.get(n) or ('•' if abre and not ''.join(out).strip() else NO))   # «§», «ü», «Ø» en Wingdings: una viñeta
        elif c == NO and simb and abre and not ''.join(out).strip():
            out.append('•')
        else:
            out.append(c)
    return ''.join(out)


_LLANAS = {ord(c): unicodedata.normalize('NFKC', c) for c in map(chr, range(0x1D400, 0x1D800)) if unicodedata.normalize('NFKC', c) != c}
_LLANAS.update({0x210E: 'h', 0x2061: None, 0x2062: None, 0x2063: None, 0x2010: '-', 0x2011: '-', 0xA0: ' ', 0xAD: None, 0xFB00: 'ff', 0xFB01: 'fi', 0xFB02: 'fl', 0xFB03: 'ffi', 0xFB04: 'ffl'})


def llanas(t):
    """Las letras matemáticas, como letras comunes («𝑥» es una x)."""
    return t.translate(_LLANAS)


Y = re.compile(r"(?<=[^\W\d_]|[.,)’'])( ?)[€£][:ecxz]?(?= ?[A-ZÁÉÍÓÚÑ][\w.])")
# «Beck, A. 8 Clark»: después de una inicial, lo que sigue no puede ser un número
Y8 = re.compile(r"(?<=\b[A-Z])(\.,?|,) (?:8|[86S£ÓG$€][cxzrtCe:]|[©$£€]|éz|éx|dr) (?=[A-ZÁÉÍÓÚÑ][\w.])")


def con_y(t, escaneo=False):
    """«Lash, S. € Urry»: la «&» leída como otro signo. Un precio lleva un número al lado."""
    if '€' in t or '£' in t:
        t = Y.sub(lambda m: (m.group(1) or ' ') + '&', t)
    return Y8.sub(r'\1 & ', t) if escaneo else t


def formulas(sp):
    """Cuántos signos de fórmula hay en el renglón: letras matemáticas, pedazos de paréntesis o raíces. Un libro con fórmulas
    no se puede escribir de corrido: se anota para no darlo por perfecto."""
    n = 0
    for s in sp:
        t = s.get('crudo', s['text'])
        n += len(MATE.findall(t))
        if 'symbol' in s['font'].lower():
            n += sum(1 for c in t if (ord(c) - 0xF000 if 0xF000 <= ord(c) <= 0xF0FF else 0) in TROZOS)
    return n


def es_trozo(c, fuente):
    """¿Es un pedazo de un paréntesis, una llave o una integral altos?"""
    return 'symbol' in fuente.lower() and (ord(c) - 0xF000 if 0xF000 <= ord(c) <= 0xF0FF else 0) in TROZOS or c in '⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦⎧⎨⎩⎪⎫⎬⎭⎮'


def zonas(p, flags):
    """Dónde tiene la página letras de fórmula: [(x0, y0, x1, y1)] en puntos, con la hoja como se ve."""
    import pymupdf
    out = []
    for b in p.get_text('dict', flags=flags)['blocks']:
        for l in b.get('lines', ()):
            for s in l['spans']:
                if formulas([s]) or 'math' in s['font'].lower():
                    r = pymupdf.Rect(s['bbox']) * p.rotation_matrix
                    out.append((r.x0, r.y0, r.x1, r.y1))
    return out
