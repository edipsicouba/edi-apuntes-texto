"""Word (.docx) leído directo, sin pasar por el PDF (1/1/2027): los párrafos son los que marcó quien lo escribió, no hay nada que adivinar.

De cada párrafo se toma la alineación, el número o la viñeta de la lista, las negritas, cursivas y subrayados (también los que vienen de un
estilo), las llamadas voladas, las notas al pie y los cuadros. Devuelve los mismos diccionarios que base_md arma con un PDF: t (texto),
it (letra de cada palabra), tit (título), al (alineación) y tabla."""
import collections
import json
import re
import subprocess
import zipfile

from lxml import etree

from . import cursiva, formulas, notas, simbolos

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
MC = '{http://schemas.openxmlformats.org/markup-compatibility/2006}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
PASA = {W + x for x in 'hyperlink ins smartTag sdt sdtContent fldSimple moveTo customXml dir bdo ruby rubyBase'.split()}      # adentro está el texto
FIN = re.compile(r'[.:;!?…»”")\]]$')
RAYA = '-–—−‒―'
MAX_CELDA = 1400


def _hijo(e, tag):
    return None if e is None else e.find(W + tag)


def _val(e, tag, a='val'):
    x = _hijo(e, tag)
    return None if x is None else x.get(W + a, '')


def _si(e, tag):
    x = _hijo(e, tag)
    return None if x is None else (x.get(W + 'val') or 'true').lower() not in ('0', 'false', 'off', 'none')


def _ent(t, d=None):
    try:
        return int(float(t))
    except (TypeError, ValueError):
        return d


def _letra(e):
    """Lo que dice un w:rPr, nada más que lo que está puesto."""
    d = {}
    if e is None:
        return d
    for k, t in (('b', 'b'), ('i', 'i'), ('caps', 'caps'), ('oculto', 'vanish')):
        v = _si(e, t)
        if v is not None:
            d[k] = v
    u = _hijo(e, 'u')
    if u is not None:
        d['u'] = (u.get(W + 'val') or 'single') != 'none'
    v = _val(e, 'vertAlign')
    if v is not None:
        d['alto'] = v
    v = _ent(_val(e, 'position'))
    if v is not None:
        d['sube'] = v
    v = _ent(_val(e, 'sz'))
    if v:
        d['z'] = v / 2
    f = _hijo(e, 'rFonts')
    if f is not None:
        v = f.get(W + 'ascii') or f.get(W + 'hAnsi') or f.get(W + 'cs')
        if v:
            d['f'] = v
    return d


def _forma(e):
    """Lo que dice un w:pPr: alineación, lista, nivel de título."""
    d = {}
    if e is None:
        return d
    v = _val(e, 'jc')
    if v:
        d['jc'] = v
    n = _hijo(e, 'numPr')
    if n is not None:
        i, l = _val(n, 'numId'), _ent(_val(n, 'ilvl'))
        if i is not None:
            d['num'] = i
        if l is not None:
            d['nivel'] = l
    v = _ent(_val(e, 'outlineLvl'))
    if v is not None:
        d['esquema'] = v
    t = _hijo(e, 'tabs')
    if t is not None and any(x.get(W + 'val') in ('right', 'end') and x.get(W + 'leader', 'none') in ('none', '') for x in t):
        d['der'] = True
    return d


SUBE = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
VOLADAS = str.maketrans('ivxlcdm-', 'ⁱᵛˣˡᶜᵈᵐ⁻')


def _volado(t):
    return ''.join(chr(notas.CERO + int(c)) if c.isdigit() and c.isascii() else c for c in t.translate(VOLADAS))


ROM = [(1000, 'm'), (900, 'cm'), (500, 'd'), (400, 'cd'), (100, 'c'), (90, 'xc'), (50, 'l'), (40, 'xl'), (10, 'x'), (9, 'ix'), (5, 'v'), (4, 'iv'), (1, 'i')]


def _numero(n, como):
    if como in ('lowerLetter', 'upperLetter'):
        t = chr(97 + (n - 1) % 26) * (1 + (n - 1) // 26) if n > 0 else ''
        return t.upper() if como == 'upperLetter' else t
    if como in ('lowerRoman', 'upperRoman'):
        t, r = '', n
        for v, c in ROM:
            while r >= v:
                t, r = t + c, r - v
        return t.upper() if como == 'upperRoman' else t
    if como == 'decimalZero':
        return f'{n:02d}'
    if como == 'ordinal':
        return f'{n}º'
    return '' if como == 'none' else str(n)


class Word:
    def __init__(self, ruta):
        self.z = zipfile.ZipFile(ruta)
        self.nombres = set(self.z.namelist())
        doc = next((n for n in self.nombres if re.fullmatch(r'word/document\d*\.xml', n)), None)
        if not doc:
            raise ValueError('un Word sin texto')
        self.doc = self._xml(doc)
        est, num = self._xml('word/styles.xml'), self._xml('word/numbering.xml')
        self.estilos = {s.get(W + 'styleId'): s for s in est.iter(W + 'style')} if est is not None else {}
        self.comun = next((s.get(W + 'styleId') for s in self.estilos.values() if s.get(W + 'type') == 'paragraph' and s.get(W + 'default') in ('1', 'true')), None)
        d = est.find(f'{W}docDefaults/{W}rPrDefault/{W}rPr') if est is not None else None
        self.base = _letra(d)
        d = est.find(f'{W}docDefaults/{W}pPrDefault/{W}pPr') if est is not None else None
        self.basep = _forma(d)
        self.hechos, self.cuadros = {}, {}
        self._listas(num)
        self.pies = {k: {x.get(W + 'id'): x for x in r if x.get(W + 'type') in (None, 'normal')} if r is not None else {}
                     for k, r in (('footnote', self._xml('word/footnotes.xml')), ('endnote', self._xml('word/endnotes.xml')))}
        self.cuenta = collections.Counter()
        self.como, self.alfinal = {'footnote': 'decimal', 'endnote': 'lowerRoman'}, {'footnote': False, 'endnote': True}
        aj = self._xml('word/settings.xml')
        for k in self.como:
            for e in ([aj] if aj is not None else []) + [x for x in self.doc.iter(W + 'sectPr')]:
                p = _hijo(e, k + 'Pr')
                self.como[k] = _val(p, 'numFmt') or self.como[k]
                if _val(p, 'pos'):
                    self.alfinal[k] = _val(p, 'pos') in ('docEnd', 'sectEnd')
        self.pend, self.ultimas = [], []                     # notas llamadas en el párrafo, que van abajo de él; y las que van al final del texto
        self.formulas = self._formulas(ruta) if self.doc.find(f'.//{M}oMath') is not None else []
        self.nf = 0
        self.fotos = 0

    def _xml(self, n):
        if n not in self.nombres:
            return None
        b = self.z.read(n).replace(b'http://purl.oclc.org/ooxml/wordprocessingml/main', W[1:-1].encode()).replace(b'http://purl.oclc.org/ooxml/officeDocument/math', M[1:-1].encode())
        return etree.fromstring(b, etree.XMLParser(huge_tree=True, recover=True, resolve_entities=False, no_network=True))

    # ------------------------------------------------------------ estilos
    def estilo(self, i):
        """(letra, forma, nombre) de un estilo, con lo que hereda."""
        if i not in self.hechos:
            cad, s = [], self.estilos.get(i)
            while s is not None and len(cad) < 15 and s not in cad:
                cad.append(s)
                s = self.estilos.get(_val(s, 'basedOn'))
            l, f = {}, {}
            for s in reversed(cad):
                l.update(_letra(_hijo(s, 'rPr')))
                f.update(_forma(_hijo(s, 'pPr')))
            self.hechos[i] = (l, f, (_val(cad[0], 'name') or '').lower() if cad else '')
        return self.hechos[i]

    def de_cuadro(self, i):
        """La letra que pone el estilo de un cuadro: {'': para todo, 'firstRow': …}."""
        if i not in self.cuadros:
            cad, s = [], self.estilos.get(i)
            while s is not None and len(cad) < 15 and s not in cad:
                cad.append(s)
                s = self.estilos.get(_val(s, 'basedOn'))
            d = collections.defaultdict(dict)
            for s in reversed(cad):
                d[''].update(_letra(_hijo(s, 'rPr')))
                for x in s.findall(W + 'tblStylePr'):
                    d[x.get(W + 'type')].update(_letra(_hijo(x, 'rPr')))
            self.cuadros[i] = d
        return self.cuadros[i]

    # ------------------------------------------------------------ listas
    def _listas(self, num):
        self.abs, self.num = {}, {}
        if num is None:
            return
        for a in num.findall(W + 'abstractNum'):
            self.abs[a.get(W + 'abstractNumId')] = a
        enl = {_val(a, 'styleLink'): i for i, a in self.abs.items() if _val(a, 'styleLink')}
        for n in num.findall(W + 'num'):
            i = _val(n, 'abstractNumId')
            a = self.abs.get(i)
            if a is not None and _val(a, 'numStyleLink') in enl:      # una lista con estilo propio: los niveles están en otra
                i = enl[_val(a, 'numStyleLink')]
            niv, ini = {}, {}
            for l in (self.abs[i].findall(W + 'lvl') if i in self.abs else ()):
                niv[_ent(l.get(W + 'ilvl'), 0)] = l
            for o in n.findall(W + 'lvlOverride'):
                k = _ent(o.get(W + 'ilvl'), 0)
                if _hijo(o, 'lvl') is not None:
                    niv[k] = _hijo(o, 'lvl')
                v = _ent(_val(o, 'startOverride'))
                if v is not None:
                    ini[k] = v
            self.num[n.get(W + 'numId')] = (i, niv, ini)
        self.van, self.usadas = collections.defaultdict(dict), set()

    def rotulo(self, n, k):
        """El número o la viñeta de un ítem, como se ve en la hoja. None: no es un ítem."""
        if n not in self.num:
            return None
        a, niv, ini = self.num[n]
        if k not in niv:
            return None
        van = self.van[a]
        for q, v in ini.items():
            if (n, q) not in self.usadas:
                self.usadas.add((n, q))
                van[q] = v - 1
        for q in range(k):
            if q in niv and q not in van:
                van[q] = _ent(_val(niv[q], 'start'), 1)
        van[k] = van.get(k, _ent(_val(niv[k], 'start'), 1) - 1) + 1
        for q in [q for q in van if q > k]:
            del van[q]
        como, t = _val(niv[k], 'numFmt') or 'decimal', _val(niv[k], 'lvlText')
        f = (_letra(_hijo(niv[k], 'rPr')).get('f') or '')
        if como == 'bullet':
            if not (t or '').strip():
                return '•' if _hijo(niv[k], 'lvlPicBulletId') is not None else None
            t = simbolos.traducir(t.strip(), f, True).strip()[:1]
            return '-' if t and t in RAYA else '•' if not t or t in simbolos.VINETA or not t.isalnum() or t in 'oOlnqvuØüwxypm' else t
        if t is None or como == 'none' and not re.sub(r'%\d', '', t).strip():
            return None
        legal = _si(niv[k], 'isLgl')
        def pone(m):
            q = int(m.group(1)) - 1
            if q not in niv:
                return ''
            return _numero(van.get(q, _ent(_val(niv[q], 'start'), 1)), 'decimal' if legal else (_val(niv[q], 'numFmt') or 'decimal'))
        return re.sub(r'\s+', ' ', re.sub(r'%(\d)', pone, t)).strip() or None

    # ------------------------------------------------------------ fórmulas
    def _formulas(self, ruta):
        """Las ecuaciones en LaTeX, en el orden del texto: pandoc las sabe pasar."""
        try:
            r = subprocess.run(['pandoc', '-f', 'docx', '-t', 'json', ruta], capture_output=True, text=True, timeout=300)
            out = []
            def ver(x):
                if isinstance(x, dict):
                    if x.get('t') == 'Math':
                        out.append(x['c'][1].strip())
                    else:
                        for v in x.values():
                            ver(v)
                elif isinstance(x, list):
                    for v in x:
                        ver(v)
            ver(json.loads(r.stdout)['blocks'])
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            return []
        return out if len(out) == sum(1 for x in self.doc.iter(M + 'oMath') if not any(y.tag in (W + 'del', W + 'txbxContent') for y in x.iterancestors())) else []

    # ------------------------------------------------------------ un párrafo
    def _tramos(self, e, par, out):
        """Los pedazos de un párrafo: (texto, letra, tamaño), '\\n' un renglón nuevo, '\\t' un tabulador."""
        for x in e:
            if x.tag == W + 'r':
                self._tramo(x, par, out)
            elif x.tag == M + 'oMath':
                self._formula(x, out)
            elif x.tag == M + 'oMathPara':
                for y in x.iter(M + 'oMath'):
                    self._formula(y, out)
            elif x.tag in PASA:
                self._tramos(x, par, out)
            elif x.tag == MC + 'AlternateContent':
                self._alternativa(x, lambda y: self._tramos(y, par, out))

    def _formula(self, x, out):
        if self.nf < len(self.formulas) and len(self.leidas) < 1000:
            t = self.formulas[self.nf]
            self.nf += 1
            if t:
                self.leidas.append([t, 1.0, 1, None])
                out.append((' ' + chr(formulas.CERO + len(self.leidas) - 1) + ' ', 0, None))
        else:
            out.append((''.join(y.text or '' for y in x.iter(M + 't')), 0, None))

    def _alternativa(self, x, sigue):
        v = x.findall(MC + 'Choice') + x.findall(MC + 'Fallback')
        for y in v:
            if next(y.iter(W + 't'), None) is not None:
                return sigue(y)
        if v:
            sigue(v[0])

    def _tramo(self, r, par, out):
        pr = _hijo(r, 'rPr')
        d = dict(self.base)
        d.update(par['cuadro'])
        d.update(par['letra'])
        l = self.estilo(_val(pr, 'rStyle'))[0] if pr is not None and _val(pr, 'rStyle') else {}
        for k, v in l.items():
            d[k] = d.get(k, False) != v if k in ('b', 'i', 'caps') and v and par['letra'].get(k) else v      # negrita sobre negrita: la saca
        d.update(_letra(pr))
        if d.get('oculto'):
            return
        bits = bool(d.get('i')) + 2 * bool(d.get('u')) + 4 * bool(d.get('b'))
        vol = d.get('alto') == 'superscript' or d.get('sube', 0) >= .2 * 2 * d.get('z', 11)
        def pone(t):
            if d.get('caps'):
                t = t.upper()
            if vol and re.fullmatch(r'\s*(?:[-−–]?\d{1,3}|\*{1,3}|\(\d{1,3}\))(?:\s?[,;–-]\s?\d{1,3})*[.,]?\s*', t):
                t = re.sub(r'^(\s*)[-−–](?=\d)', r'\1⁻', t)
                t = re.sub(r'[\d*]', lambda m: chr(notas.CERO + (10 if m.group() == '*' else int(m.group()))), t)
            elif d.get('alto') == 'subscript' and re.fullmatch(r'\s*\d{1,2}\s*', t):
                t = t.translate(SUBE)
            out.append((t, bits, d.get('z', 10)))
        for x in r:
            if x.tag == W + 't':
                t = x.text or ''
                if d.get('f') and (simbolos.ES_SIMBOLO.search(d['f']) or simbolos.PRIVADA.search(t)):
                    t = simbolos.traducir(t, d['f'], not ''.join(y[0] for y in out).strip())
                pone(t)
            elif x.tag == W + 'tab' or x.tag == W + 'ptab':
                out.append(('\t', bits, None))
            elif x.tag in (W + 'br', W + 'cr'):
                out.append(('\n', 0, None))
            elif x.tag == W + 'noBreakHyphen':
                pone('-')
            elif x.tag == W + 'sym':
                n = _ent(None)
                try:
                    n = int(x.get(W + 'char', ''), 16)
                except ValueError:
                    continue
                c = chr(n if n >= 0xF000 or n > 0xFF else 0xF000 + n)
                pone(simbolos.traducir(c, x.get(W + 'font', ''), not ''.join(y[0] for y in out).strip()))
            elif x.tag in (W + 'footnoteReference', W + 'endnoteReference'):
                k = 'footnote' if x.tag == W + 'footnoteReference' else 'endnote'
                i = x.get(W + 'id')
                if i not in self.pies[k]:
                    continue
                if _si(x, 'x') is None and x.get(W + 'customMarkFollows') in ('1', 'true'):
                    (self.ultimas if self.alfinal[k] else self.pend).append((None, self.pies[k][i]))
                    continue
                self.cuenta[k] += 1
                n = _volado(_numero(self.cuenta[k], self.como[k]) or str(self.cuenta[k]))
                out.append((n, bits & 1, None))
                (self.ultimas if self.alfinal[k] else self.pend).append((n, self.pies[k][i]))
            elif x.tag == MC + 'AlternateContent':
                self._alternativa(x, self._dibujo)
            elif x.tag in (W + 'drawing', W + 'pict', W + 'object'):
                self._dibujo(x)

    def _dibujo(self, x):
        """Un dibujo: si es un cuadro de texto, lo que dice va abajo del párrafo."""
        cajas = [y for y in x.iter(W + 'txbxContent') if not any(z.tag == W + 'txbxContent' for z in y.iterancestors())]
        if not cajas:
            self.fotos += sum(1 for _ in x.iter(A + 'blip')) or sum(1 for y in x.iter() if isinstance(y.tag, str) and y.tag.endswith('}imagedata'))
        for c in cajas:
            self.abajo.append(c)

    def parrafo(self, p, cuadro=()):
        """Los párrafos de un w:p: uno, o varios si adentro tiene renglones cortados a propósito."""
        pr = _hijo(p, 'pPr')
        est = _val(pr, 'pStyle') or self.comun
        letra, forma, nombre = self.estilo(est)
        f = dict(self.basep)
        f.update(forma)
        f.update(_forma(pr))
        par, out = dict(letra=letra, cuadro=dict(cuadro)), []
        antes, self.abajo = getattr(self, 'abajo', None), []
        self._tramos(p, par, out)
        abajo, self.abajo = self.abajo, antes
        if pr is not None and (_si(_hijo(pr, 'rPr'), 'vanish') and not ''.join(t for t, _, _ in out).strip()):
            return [], abajo
        rot = self.rotulo(f['num'], f.get('nivel', 0)) if f.get('num') not in (None, '0') and (''.join(t for t, _, _ in out).strip()) else None
        ren = [[]]
        for t in out:
            if t[0] == '\n':
                ren.append([])
            else:
                ren[-1].append(t)
        v = []
        for r in ren:
            q = self._armar(r, f, nombre)
            if q:
                v.append(q)
        v = self._renglones(v)
        if rot and v:
            q = v[0]
            if rot in '•-':
                q['t'] = rot + ' ' + re.sub(r'^[•·-]\s+', '', q['t'])
            else:
                q['t'] = rot + ' ' + q['t']
            q['it'] = [(rot, 4 if q['it'] and all(c & 4 for w, c, _ in q['it'] if cursiva.nuc(w)) else 0, ())] + q['it']
            q['item'] = True
        return v, abajo

    def _armar(self, r, f, nombre):
        t = ''.join(x[0] for x in r)
        if not t.strip():
            return None
        if f.get('der') and t.strip().count('\t') == 1:          # «a la izquierda ⇥ a la derecha», en un mismo renglón
            n = t.index('\t', len(t) - len(t.lstrip()))
            a, b, c = [], [], 0
            for x in r:
                if c + len(x[0]) <= n:
                    a.append(x)
                elif c > n:
                    b.append(x)
                c += len(x[0])
            a, b = (self._armar(y, dict(f, der=False, jc=''), nombre) for y in (a, b))
            if a and b:
                return dict(t=a['t'] + ' ' + b['t'], it=(), tit=0, al=None, z=a['z'], tabla=dict(tipo='puntas', filas=[[[a], [b]]]))
        sp = [dict(text=x[0].replace('\t', ' ').replace('\xa0', ' ').replace('\xad', ''), flags=2 * (x[1] & 1) | 16 * bool(x[1] & 4), font='x', sub=bool(x[1] & 2)) for x in r]
        it = cursiva.de_tramos(sp)
        t = ' '.join(''.join(s['text'] for s in sp).split())
        z = collections.Counter()
        for x in r:
            if x[2]:
                z[x[2]] += len(x[0].strip())
        jc = f.get('jc', '')
        q = dict(t=t, it=[w for w in it], al='c' if jc == 'center' else 'd' if jc in ('right', 'end') else None, tit=0, z=z.most_common(1)[0][0] if z else 0, n=len(t))
        m = re.match(r'(?:heading|título|titulo|titre|überschrift)\s*(\d)', nombre)
        q['esq'] = int(m.group(1)) if m else 1 if nombre in ('title', 'título', 'titulo', 'puesto') else f['esquema'] + 1 if f.get('esquema', 9) < 9 else 0
        return q

    def _renglones(self, v):
        """Los renglones de un párrafo cortados con Mayús+Enter: cada uno por su lado, salvo que el texto venga de un PDF, con un corte
        en cada renglón."""
        if len(v) < 2:
            return v
        out = [v[0]]
        larg = sorted(len(q['t']) for q in v)
        lleno = larg[int(.8 * (len(larg) - 1))]
        for q in v[1:]:
            a = out[-1]
            sigue = not FIN.search(a['t']) and re.match(r'^[a-záéíóúüñ(,;]', q['t']) and not re.match(r'^(?:[a-z]|[ivx]{1,4})[.)]\s', q['t'])
            if sigue or len(v) >= 4 and lleno >= 45 and a.get('ren', len(a['t'])) >= .78 * lleno and not FIN.search(a['t']):
                _unir(a, q)
            else:
                out.append(q)
        return out

    # ------------------------------------------------------------ cuadros y bloques
    def bloques(self, e, cuadro=(), hondo=0):
        """Todos los párrafos y cuadros de adentro de «e», en orden."""
        out = []
        for x in e:
            if x.tag == W + 'p':
                n = len(self.pend)
                v, abajo = self.parrafo(x, cuadro)
                out += v
                for c in abajo:
                    out += self.bloques(c, (), hondo)
                if not hondo:
                    out += self.notas()
                del n
            elif x.tag == W + 'tbl':
                out += self.cuadro(x, hondo)
                if not hondo:
                    out += self.notas()
            elif x.tag in PASA:
                out += self.bloques(x, cuadro, hondo)
            elif x.tag == MC + 'AlternateContent':
                self._alternativa(x, lambda y: out.extend(self.bloques(y, cuadro, hondo)))
        return out

    def notas(self, todas=False):
        out, v, self.pend = [], self.pend, []
        if todas:
            v, self.ultimas = v + self.ultimas, []
        for n, e in v:
            ps = self.bloques(e, (), 1)
            if ps and n:
                ps[0]['t'] = n + ' ' + re.sub(rf'^[{notas.CIFRA}\d]{{1,3}}\s*(?=\D)', '', ps[0]['t'])
                ps[0]['it'] = [(n, 0, ())] + list(ps[0]['it'])
            for q in ps:
                q['nota'] = True
            out += ps
        return out

    def cuadro(self, t, hondo=0):
        pr = _hijo(t, 'tblPr')
        est = self.de_cuadro(_val(pr, 'tblStyle')) if _val(pr, 'tblStyle') else {}
        look = _hijo(pr, 'tblLook')
        usa = lambda k, bit: look is None or look.get(W + k, '') in ('1', 'true') or look.get(W + k) is None and (int(look.get(W + 'val', '0') or '0', 16) & bit)
        filas, cab = [], False
        def rs(e):
            for x in e:
                if x.tag == W + 'tr':
                    yield x
                elif x.tag in PASA:
                    yield from rs(x)
        def cs(e):
            for x in e:
                if x.tag == W + 'tc':
                    yield x
                elif x.tag in PASA:
                    yield from cs(x)
        todas = [r for r in rs(t) if _hijo(_hijo(r, 'trPr'), 'del') is None]
        propias = len(list(cs(todas[0]))) if todas else 0        # cuántas celdas tiene de verdad la primera fila: una combinada es una sola
        for nr, r in enumerate(todas):
            tr, f = _hijo(r, 'trPr'), []
            if not nr and _si(tr, 'tblHeader'):
                cab = True
            f += [[] for _ in range(_ent(_val(tr, 'gridBefore'), 0) or 0)]
            for nc, c in enumerate(cs(r)):
                tc, letra = _hijo(c, 'tcPr'), dict(est.get('', {})) if est else {}
                if est and nc == 0 and usa('firstColumn', 0x80):
                    letra.update(est.get('firstCol', {}))
                if est and nr == 0 and usa('firstRow', 0x20):
                    letra.update(est.get('firstRow', {}))
                vm = _hijo(tc, 'vMerge')
                sigue = vm is not None and vm.get(W + 'val', 'continue') == 'continue'
                f.append([] if sigue else self.bloques(c, letra, hondo + 1))
                f += [[] for _ in range((_ent(_val(tc, 'gridSpan'), 1) or 1) - 1)]
            filas.append(f)
        n = max((len(f) for f in filas), default=0)
        filas = [f + [[] for _ in range(n - len(f))] for f in filas if any(f)]
        cols = [k for k in range(n) if any(f[k] for f in filas)]
        filas = [[f[k] for k in cols] for f in filas]
        if not filas or not cols:
            return []
        suelto = [q for f in filas for c in f for q in c]
        if len(cols) == 1 or hondo > 1 or len(filas) == 1 and len(cols) == 2 and any(len(q['t']) > 400 for q in suelto) or max(sum(len(q['t']) for q in c) for f in filas for c in f) > MAX_CELDA:
            if hondo > 1 and len(cols) > 1:                      # un cuadro adentro de otro: cada fila, un renglón
                out = []
                for f in filas:
                    v = [q for c in f for q in c]
                    out.append(dict(v[0], t=' · '.join(' '.join(q['t'] for q in c) for c in f if c), it=[w for q in v for w in q['it']], tabla=None))
                return out
            return suelto                                        # un recuadro, o una página armada en columnas
        filas = [[[y for q in c for y in (self._sin_cuadro(q))] for c in f] for f in filas]
        negra = lambda q: bool(q['it']) and all(c & 4 for w, c, _ in q['it'] if cursiva.nuc(w))
        cab = cab or len(filas) > 1 and sum(map(bool, filas[0])) >= max(2, propias) and all(negra(q) for c in filas[0] for q in c) and not all(negra(q) for f in filas[1:] for c in f for q in c)
        q = dict(t=' ¶ '.join(q['t'] for f in filas for c in f for q in c), it=(), tit=0, al=None, z=suelto[0]['z'], tabla=dict(tipo='lineas', filas=filas, titulo=cab))
        return [q]

    @staticmethod
    def _sin_cuadro(q):
        if not q.get('tabla'):
            return [q]
        return [y for f in q['tabla']['filas'] for c in f for y in c]

    def encabezado(self, ps):
        """Lo que dice el encabezado de la primera hoja, si no lo repite el texto: a veces el título está ahí."""
        s, rel = next(self.doc.iter(W + 'sectPr'), None), self._xml('word/_rels/document.xml.rels')
        if s is None or rel is None:
            return []
        R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
        h = {x.get(W + 'type'): x.get(R) or next((v for k, v in x.attrib.items() if k.endswith('}id')), None) for x in s.findall(W + 'headerReference')}
        i = h.get('first') if _si(s, 'titlePg') and 'first' in h else h.get('default')
        e = self._xml(next(('word/' + x.get('Target', '').lstrip('/').removeprefix('word/') for x in rel if x.get('Id') == i), '')) if i else None
        if e is None:
            return []
        fo = self.fotos
        v = self.bloques(e, (), 1)
        self.fotos = fo
        nuc = lambda t: re.sub(r'[\W\d_]', '', t.lower())
        arriba = nuc(' '.join(q['t'] for q in ps[:12]))
        out = []
        for q in v:
            k = nuc(q['t'])
            if len(k) < 4 or k in arriba or re.fullmatch(r'\W*(?:p[áa]g(?:ina|\.)?)?\W*\d*(?:\W*(?:de|/)\W*\d+)?\W*', q['t'], re.I):
                continue
            out.append(dict(q, enc=True))
        return out

    # ------------------------------------------------------------ todo
    def leer(self):
        self.leidas = []
        cuerpo = _hijo(self.doc, 'body')
        ps = self.bloques(cuerpo if cuerpo is not None else self.doc) + self.notas(True)
        ps = self.encabezado(ps) + ps
        z = collections.Counter()
        for q in ps:
            z[q['z']] += 0 if q.get('nota') else len(q['t'])
        comun = z.most_common(1)[0][0] if z else 0
        ps = _seguidos(ps)
        for q in ps:
            if q.get('tabla') or len(q['t']) > 180 or not re.search(r'[^\W\d_]{3}', q['t']) or q.get('nota'):
                continue
            k = q['z'] / comun if comun else 1
            negra = bool(q['it']) and all(c & 4 for w, c, _ in q['it'] if cursiva.nuc(w))
            estilo = 0 < q.get('esq', 0) <= 3 and not q.get('item') and len(q['t']) <= 140 and not re.search(r'[.,;]$', q['t'])      # un título de estilo, aunque no se vea distinto
            q['tit'] = 2 if k >= 1.45 else 3 if k >= 1.17 or estilo and not negra else 4 if negra and not q['t'].endswith((',', ';')) else 0
            if estilo and negra and q['tit'] == 4:
                q['tit'] = 3
        return ps, self.leidas


def _unir(a, b):
    """Pega «b» atrás de «a»: la oración seguía."""
    from . import base_md
    a['ren'] = len(b['t'])
    a['t'] = base_md._unir(a['t'], b['t'], [0, 0]) if re.search(r'[^\W\d_]-$', a['t']) else a['t'] + ' ' + b['t']
    a['it'] = list(a['it']) + list(b['it'])


RELLENO = re.compile(r'_{7,}(?:\s*_{3,})*')


def _seguidos(ps):
    """Un Word copiado de un PDF trae un párrafo por renglón: se juntan. Y una oración cortada por un Enter de más, también."""
    larg = sorted(len(q['t']) for q in ps if not q.get('tabla') and len(q['t']) >= 30)
    sin = sum(1 for q in ps if not q.get('tabla') and len(q['t']) >= 30 and not FIN.search(q['t']))
    lleno = larg[int(.85 * (len(larg) - 1))] if larg else 0
    de_pdf = len(larg) >= 15 and sin >= .45 * len(larg) and lleno <= 130
    out = []
    for q in ps:
        a = out[-1] if out else None
        if a and not a.get('tabla') and not q.get('tabla') and not q.get('item') and not q.get('nota') and not a.get('nota') and a['al'] == q['al'] and abs(a['z'] - q['z']) < .6 and not FIN.search(a['t']):
            u = a.get('ren', len(a['t']))
            if re.match(r'^[a-záéíóúüñ(,;]', q['t']) and not re.match(r'^(?:[a-z]|[ivx]{1,4})[.)-]\s?', q['t']) and (u >= 40 or a['t'].endswith('-')) or de_pdf and u >= .8 * lleno and not re.match(r'^(?:[•-]\s|\d{1,2}[.)]\s)', q['t']):
                _unir(a, q)
                continue
        out.append(q)
    return out


def leer(ruta):
    """(párrafos, fórmulas, cuántas fotos tiene)"""
    w = Word(ruta)
    ps, fo = w.leer()
    return ps, fo, w.fotos
