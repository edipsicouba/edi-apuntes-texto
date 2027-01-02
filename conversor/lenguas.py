"""Lo que está en otro idioma adentro de un texto en castellano (2/1/2027): títulos en inglés, citas en francés, palabras de Freud en alemán. Las lecturas
están hechas para el castellano y ahí ponen acentos que no van («rue du Dragón»), cambian letras («inrolontaire», «Kinderfebler») o pegan las palabras
(«Thereliability ofpsychiatric diagnosis»). Acá cada tramo se mira con el vocabulario de su idioma."""
import functools
import math
import re
import unicodedata

LENGUAS = ('en', 'fr', 'de', 'it', 'pt')
MINIMO = dict(en=-7.0, fr=-6.8, de=-6.9, it=-6.6, pt=-6.6)                # qué tan usada tiene que ser una palabra
SOLAS = dict(en='a i', fr='a à y', de='', it='a e i o', pt='a e o é à')
CORTAS = dict(en='of to in an at on by is it as or be we he no so do if us my up', fr='de la le du un en et au ce se sa ne il je on ou où les des', de='zu an am im in es er so da ob um wo', it='di la le lo il un in e da al del si se', pt='da do de em um no na os as ao se é')
PARES = [('b', 'h'), ('c', 'e'), ('r', 'v'), ('n', 'u'), ('i', 'l'), ('l', 't'), ('f', 't'), ('o', 'c'), ('o', 'e'), ('a', 'o'), ('u', 'ü'), ('o', 'ö'), ('a', 'ä'), ('ú', 'ü'), ('ó', 'ö'), ('á', 'ä'), ('ú', 'ö'), ('ii', 'ü'),
         ('rn', 'm'), ('ni', 'm'), ('cl', 'd'), ('li', 'h'), ('s', 'f'), ('g', 'q'), ('y', 'v'), ('t', 'i'), ('e', 'é'), ('a', 'à'), ('v', 'y'), ('k', 'h'), ('B', 'ß'), ('fi', 'h'), ('m', 'n')]
LET = 'A-Za-zÀ-ÖØ-öø-ÿŒœ'
PREFIJO = re.compile(r'^(?:trans|inter|intra|non|anti|multi|co|pre|post|re|un|sub|super|meta|micro|macro|neuro|psycho|psych|bio|geo|self|pro|over|under|out|mis|dis|de|semi|mono|poly|auto|electro|hyper|hypo|ultra|extra|para|counter|cross|mid|socio|ethno|photo|radio|tele|thermo|cardio|gastro|immuno|ex|en|im|in|il|ir) ')
SUFIJO = re.compile(r' (?:ness|ment|ship|hood|less|ful|able|ible|ism|ist|ists|ity|ing|ed|er|ers|ly|al|ive|ous|ion|ions|ability|like|wise|ward|men|man|son|ton|ville)$')
PEGADAS = {a + b: len(a) for a in 'of in to on by at for and with from as is'.split() for b in ('the', 'a', 'an') if a + b not in ('toa', 'ina', 'ona', 'asa', 'isa', 'foran', 'ata', 'bya')}
ABREVIADA = re.compile(r'^(?:págs?|pags?|pp|caps?|vols?|eds?|núms?|nº|trad|comp|art|op|cit|cf|ibid|ibíd)$', re.I)
UNEN = set('the of and in to for with on by at from as is a an der die das und im des du de la le les et un une il lo della di'.split())
INICIAL = re.compile(r'^(?:[A-ZÁÉÍÓÚÑÖÜ]\.-?)+[,;:)]*$|^[A-ZÁÉÍÓÚÑ]{1,3}[,;]$')
IDIOMAS = set('francés inglés alemán italiano latín español portugués catalán'.split())
CORTITAS = {'en': {'lo': 'to', 'lhe': 'the', 'ihe': 'the', 'tbe': 'the', 'ihc': 'the', 'ol': 'of', 'oí': 'of', 'wilh': 'with', 'wiih': 'with', 'witb': 'with', 'lhis': 'this', 'tbis': 'this', 'lhat': 'that', 'tbat': 'that', 'lor': 'for', 'írom': 'from',
                  'bis': 'his', 'bas': 'has', 'bave': 'have', 'ber': 'her', 'lheir': 'their', 'tbeir': 'their', 'bow': 'how', 'whal': 'what', 'wbat': 'what', 'ás': 'as', 'án': 'an', 'ís': 'is', 'ín': 'in', 'ón': 'on', 'ánd': 'and', 'arid': 'and'}}
FUNCION = set('of an to in on at by is it as or the and du et au le les des und die der das zu am im'.split())      # las que dicen el idioma, aunque alguna también sea del castellano


def llana(w):
    return ''.join(c for c in unicodedata.normalize('NFD', w.lower()) if unicodedata.category(c) != 'Mn').replace('œ', 'oe').replace('ß', 'ss')


@functools.lru_cache(None)
def lista(l):
    import wordfreq
    m = 10 ** MINIMO[l]
    return {w: f for w, f in wordfreq.get_frequency_dict(l, wordlist='best').items() if f >= m and (len(w) > 1 or w in SOLAS[l].split()) and re.fullmatch(rf"[{LET}]+", w) and (len(w) > 2 or len(w) == 1 or w in CORTAS[l].split())}


@functools.lru_cache(None)
def sin_acentos(l):
    d = {}
    for w, f in lista(l).items():
        u = llana(w)
        if u not in d or f > lista(l)[d[u]]:
            d[u] = w
    return d


@functools.lru_cache(None)
def _dudosas(l):
    """Las que tienen más de una forma con acento («âges», «âgés»): sin el acento no se sabe cuál es."""
    d = {}
    for w, f in lista(l).items():
        if llana(w) != w:
            d.setdefault(llana(w), []).append(f)
    return {u for u, v in d.items() if len(v) > 1 and sorted(v)[-1] < 3 * sorted(v)[-2]}


@functools.lru_cache(200000)
def _alemana(w):
    f = lista('de').get(w, 0)
    return len(w) > 3 and f > 2e-7 and f > lista('en').get(w, 0) and f > lista('fr').get(w, 0)


@functools.lru_cache(50000)
def compuesta(w):
    """Una palabra alemana armada con otras: «Geschlechtsgefühl», «Kinderfehler»."""
    if len(w) < 9:
        return False
    for k in range(4, len(w) - 3):
        if _alemana(w[k:]):
            a = w[:k]
            if any(_alemana(x) for x in (a, a[:-1] if a[-1] in 'sne' else a, a[:-2] if a.endswith(('en', 'es', 'er')) else a, a + 'e', a + 'en')) or len(a) > 8 and compuesta(a):
                return True
    return False


def esta(w, l):
    x = w.lower()
    return x in lista(l) or l == 'de' and compuesta(x) or l == 'fr' and bool(re.match(r"^[ldjnmtscq]u?['’]", x)) and re.split(r"['’]", x, maxsplit=1)[1] in lista(l)


def _como(w, x):
    """«x» con las mayúsculas de «w»."""
    return x.upper() if w.isupper() and len(w) > 1 else x[:1].upper() + x[1:] if w[:1].isupper() else x


@functools.lru_cache(50000)
def partir(w, l):
    """«ofpsychiatric» → «of psychiatric»; None si no se puede."""
    L, x, n = lista(l), w.lower(), len(w)
    if l == 'en' and x in PEGADAS:
        return w[:PEGADAS[x]] + ' ' + w[PEGADAS[x]:]
    if n < 6:
        return None
    mejor = [None] * (n + 1)
    mejor[0] = (0.0, ())
    for j in range(1, n + 1):
        for i in range(max(0, j - 20), j):
            if mejor[i] is None:
                continue
            p = x[i:j]
            f = L.get(p)
            if not f or len(p) == 1 and not (p == 'a' and j < n and (i or w[0] == 'A') or p == 'i' and w[i] == 'I' or l == 'it' and p in 'eo' and 0 < i < n - 1) or len(p) == 2 and f < 1e-3 or len(p) == 3 and f < 3e-5:
                continue
            c = mejor[i][0] - math.log10(f) + 1.2 + (1.5 if len(p) == 3 and f < 1e-4 else 0)
            if mejor[j] is None or c < mejor[j][0]:
                mejor[j] = (c, mejor[i][1] + ((i, j),))
    if mejor[n] is None or not 2 <= len(mejor[n][1]) <= 7:
        return None
    if PREFIJO.match(ps_ := ' '.join(x[i:j] for i, j in mejor[n][1])) or SUFIJO.search(ps_):
        return None                                              # «transactive» no es «trans active»
    if any(L.get(x + s, 0) > 1e-6 for s in 'gesdtnyr'):           # «Understandin»: le falta la última letra, no son dos palabras
        return None
    u = [x[i:j] for i, j in mejor[n][1]]
    if not (l == 'en' and len(u) == 2 and min(map(len, u)) >= 4 and min(L[p] for p in u) >= 2e-6 or u[0] in UNEN and len(u[-1]) >= (4 if l == 'en' else 6) and all(p in UNEN or len(p) >= 3 for p in u) or u[-1] in ('the', 'and', 'of') and len(u[0]) >= 5 and all(p in UNEN for p in u[1:])):
        return None                                              # «histochemical» no es «his to chemical»
    ps = [w[i:j] for i, j in mejor[n][1]]
    if mejor[n][0] / len(ps) > 6.3 or sum(len(p) < 3 for p in ps) > .6 * len(ps) or max(map(len, ps)) < 4:
        return None
    return ' '.join(ps)


@functools.lru_cache(50000)
def parecida(w, l):
    """La palabra del idioma que se dibuja casi igual."""
    x, L = w.lower(), lista(l)
    u = sin_acentos(l).get(llana(x))
    if u and u != x:
        return u
    if len(x) < 5:
        return None
    can = {}
    for a, b in PARES:
        for de, a_ in ((a, b), (b, a)):
            for m in re.finditer(re.escape(de), x):
                y = x[:m.start()] + a_ + x[m.end():]
                if x.count(de) > 1 and len(x) > 6 and len(de) == 1 and x.replace(de, a_) in L and y not in L:      # «Pallerns»: las dos
                    y = x.replace(de, a_)
                if y in L:
                    can[y] = L[y]
                elif l == 'de' and len(y) > 9 and compuesta(y):
                    can[y] = 2e-7
                else:
                    z = sin_acentos(l).get(llana(y))
                    if z and len(z) == len(y) and len(x) > 6:
                        can[z] = L[z] / 4
    if not can:
        return None
    v = sorted(can.items(), key=lambda t: -t[1])
    return v[0][0] if len(v) == 1 or v[0][1] > 8 * v[1][1] else None


@functools.lru_cache(None)
def _puntas(l):
    """Las palabras del idioma por sus primeras y sus últimas cinco letras."""
    ini, fin = {}, {}
    for w, f in lista(l).items():
        if len(w) >= 6 and f > 2e-7:
            ini.setdefault(w[:5], []).append(w)
            fin.setdefault(w[-5:], []).append(w)
    return ini, fin


@functools.lru_cache(50000)
def completa(w, l, abreviada=False):
    """Le faltan una o dos letras en una punta: «ychiatry», «therap:»."""
    x, L = w.lower(), lista(l)
    if len(x) < 6 or existe(x) > (3e-8 if abreviada else 1e-6):
        return None
    m = re.match(r'(?:un|in|re|non|dis|over|under|mis|self|inter|super)(?=.{5})', x) if l == 'en' else None
    if m and x not in L:
        z = parecida(x[m.end():], l)
        if z:
            return m[0] + z                                      # «unasserlive»
    ini, fin = _puntas(l)
    v = [y for y in fin.get(x[-5:], ()) if y.endswith(x) and len(y) - len(x) <= (2 if len(x) > 6 else 1)] if not w[0].isupper() else []
    v += [y for y in ini.get(x[:5], ()) if y.startswith(x) and len(y) - len(x) == 1]
    v.sort(key=lambda y: -L[y])
    return v[0] if v and L[v[0]] > 30 * existe(x) and (len(v) == 1 or L[v[0]] > 20 * L[v[1]]) else None


@functools.lru_cache(None)
def castellano():
    import wordfreq
    return {w: f for w, f in wordfreq.get_frequency_dict('es', wordlist='best').items() if f >= 1e-8}


@functools.lru_cache(100000)
def existe(x):
    import wordfreq
    return max(wordfreq.word_frequency(x, l, wordlist='best') for l in LENGUAS)


@functools.lru_cache(200000)
def peso(w, l):
    """Qué tan de ese idioma es la palabra (logaritmo de lo que se usa)."""
    x = w.lower()
    f = castellano().get(x) if l == 'es' else lista(l).get(x) or l == 'fr' and re.match(r"^[ldjnmtscq]u?['’]", x) and lista(l).get(re.split(r"['’]", x, maxsplit=1)[1])
    return max(-8.0, math.log10(f)) if f else -6.8 if l == 'de' and compuesta(x) else -5.0 if castellano().get(x, 0) > 3e-3 else -8.0      # «la American Medical Association»: el artículo castellano no dice nada


def idioma(ws, es, conocida=None):
    """El idioma de un grupo de palabras, o None si es castellano o no se sabe."""
    ws = [w for w in ws if re.fullmatch(rf"[{LET}'’-]+", w)]
    propias = [w for w in ws if not es(w.lower()) or len(w) < 4 and w.lower() in FUNCION or max(peso(w, l) for l in LENGUAS) > peso(w, 'es') + 1]
    n = {l: sum(esta(w, l) and not (w[:1].isupper() and len(w) > 2 and w.lower() not in FUNCION and sum(esta(w, k) for k in LENGUAS) > 2 and peso(w, l) < -5) for w in propias) for l in LENGUAS}
    if conocida and max(n.values()) < 3:                         # «“Thereliability ofpsychiatric diagnosis: Anewlook”», «Die Kinderfebler»
        raras = [w for w in propias if len(w) > 7 and not conocida(w)]
        for l in LENGUAS:
            n[l] += sum(bool(compuesta(w.lower()) or parecida(w, l) if l == 'de' else partir(w, l)) for w in raras) if n[l] or any(esta(w, l) for w in ws) else 0
    S = {l: sum(peso(w, l) for w in ws) for l in LENGUAS}
    v = sorted(LENGUAS, key=lambda l: (-S[l], -n[l]))
    l = v[0] if n[v[0]] >= 2 else max(n, key=n.get)
    otra = max(S[k] for k in LENGUAS if k != l)
    caste = sum(es(w.lower()) and not esta(w, l) for w in ws)
    if n[l] < 2 or n[l] < 2 * caste or S[l] < otra + .5 and n[l] <= max(n[k] for k in LENGUAS if k != l) or S[l] < sum(peso(w, 'es') for w in ws) + 1:
        return None
    return l


def tramos(t, it):
    """Los grupos de palabras que pueden estar en otro idioma: entre comillas, en cursiva, o seguidas: [(desde, hasta)] en palabras de «t»."""
    ws = t.split(' ')
    out, k = [], 0
    cur = {re.sub(r'^\W+|\W+$', '', w) for w, b, *_ in it or () if int(b) & 1}
    while k < len(ws):                                           # en cursiva
        j = k
        while j < len(ws) and re.sub(r'^\W+|\W+$', '', ws[j]) in cur:
            j += 1
        if j - k >= 2:
            out.append((k, j))
        k = max(j, k + 1)
    for m in re.finditer(r'[“«"]([^“”«»"]{8,400})[”»"]', t):       # entre comillas
        a = t[:m.start()].count(' ')
        out.append((a, a + m.group().count(' ') + 1))
    return out


def corregir(t, it, es, conocida, nombres=()):
    """(el texto corregido, las palabras que su idioma confirma)."""
    ws = t.split(' ')
    nu = lambda w: re.sub(rf"^[^{LET}]+|[^{LET}]+$", '', w)
    hechas, firmes, cambios = set(), set(), {}

    caste_ = lambda x: es(x) or castellano().get(x, 0) > 1e-5

    def unidad(a, b, l):
        for k in range(a, b):
            w = nu(ws[k])
            if k in hechas or len(w) < 2 or ABREVIADA.match(w):
                continue
            if w[:1].isupper() and (k + 1 < len(ws) and INICIAL.match(ws[k + 1]) and not re.search(r'[.:?!]$', ws[k]) or k + 1 < len(ws) and re.search(r',$', ws[k]) and INICIAL.match(ws[k + 1]) or k and re.fullmatch(r'(?:[A-ZÁÉÍÓÚÑÖÜ]\.-?)+', ws[k - 1])
                                    or w.isupper() and (k + 1 < len(ws) and INICIAL.match(ws[k + 1]))):
                hechas.add(k)                                    # «DOMESICK, V. B.», «M. Callon»: un apellido
                continue
            if w.lower() in ('lo', 'las', 'bas', 'ás') and any(0 <= h < len(ws) and nu(ws[h]) and es(nu(ws[h]).lower()) and not esta(nu(ws[h]), l) and len(nu(ws[h])) > 2 for h in (k - 1, k + 1)):
                continue                                         # «… at another» {«En suma, nuestros sueños son lo inverso…»: ya terminó el inglés
            if w.lower() in CORTITAS.get(l, ()) and b - a >= 4 and (w.lower() != 'bow' or k > a):
                cambios[k] = _como(w, CORTITAS[l][w.lower()])
                hechas.add(k)
                continue
            if l == 'en' and w.lower() == 'be' and k + 1 < b and nu(ws[k + 1]) in ('is', 'was', 'has', 'had', 'would', 'will', 'could', 'does', 'did', 'said', 'says', 'must', 'may', 'can'):
                cambios[k] = _como(w, 'he')                      # «Yes, be is alive»
                hechas.add(k)
                continue
            if esta(w, l):
                x = w.lower()
                y = sin_acentos(l).get(llana(x))
                hechas.add(k)
                vec = [nu(ws[z]) for z in (k - 1, k + 1) if 0 <= z < len(ws) and nu(ws[z])]
                propio = any(esta(z, l) and castellano().get(z.lower(), 0) < 1e-4 and peso(z, l) > peso(z, 'en') + .5 for z in vec)      # al lado tiene una palabra que es solo de ese idioma
                if y and y != x and l == 'de' and lista(l)[y] > 50 * lista(l).get(x, 1):
                    cambios[k] = _como(w, y)                     # «Zeitgemässes uber Krieg»: über
                elif y and y != x and l == 'fr' and x == llana(x) and x not in _dudosas(l) and lista(l)[y] > 5 * lista(l).get(x, 1) and (propio or not caste_(x) and lista('en').get(x, 0) < lista(l)[y]):      # «Resume du cours»: résumé
                    cambios[k] = _como(w, y)
                else:
                    firmes.add(w)
                continue
            if not re.fullmatch(rf"[{LET}]+", w) or w.isupper() and len(w) < 6 or 'ñ' in w:
                continue
            x, caste = w.lower(), es(w.lower())
            propio_ = w[:1].isupper() and k > a and (w in nombres or conocida(w) and not caste)
            if propio_:
                continue
            y = sin_acentos(l).get(llana(x))
            ajena = lambda z: bool(re.fullmatch(rf"[{LET}'’-]+", z)) and esta(z, l) and not es(z.lower()) and castellano().get(z.lower(), 0) < 1e-4      # del otro idioma y de ninguna manera del castellano
            antes = k > a and ws[k][:1] == w[:1] and ajena(ws[k - 1]) or k + 1 < b and ws[k][-1:] == w[-1:] and ajena(nu(ws[k + 1]))
            otro = any(0 <= z < len(ws) and nu(ws[z]) and not esta(nu(ws[z]), l) and any(esta(nu(ws[z]), m) for m in LENGUAS) and not es(nu(ws[z]).lower()) for z in (k - 1, k + 1))
            if y and y != x and 'ñ' not in x and x not in IDIOMAS and not (x == llana(x) and x in _dudosas(l)) and not (l != 'en' and not antes and lista('en').get(x, 0) > lista(l)[y]) and not (otro and any(lista(m).get(x, 0) > 1e-6 for m in LENGUAS if m != l)) and (not w[:1].isupper() or lista(l)[y] > 1e-6) and (not caste or antes and (x != llana(x) or lista(l)[y] > 3e-6)):
                cambios[k] = _como(w, y)
            elif not caste and not conocida(w):
                y = parecida(w, l) if not w[:1].isupper() or l == 'de' or k == a or len(w) > 7 and w not in nombres else None
                if not y and l == 'de' and 'b' in x:             # «aussehlieblich»: la ß
                    y = next((z for m in re.finditer('b', x) for s in [x[:m.start()] + 'ss' + x[m.end():]] for z in [s if s in lista(l) else parecida(s, l)] if z), None)
                y = y or completa(w, l, bool(re.search(r'\.[\W]*$', ws[k])))
                p = None if y else partir(w, l)
                if p and w[:1].isupper() and not (l == 'en' and p.split(' ')[0] in ('The', 'A', 'An') and len(p.split(' ')[-1]) >= 4 or k == a and ws[k][:1] in '“"«‘'):
                    p = None                                     # «Freeling», «Anhung»: un apellido, o algo que no está en la lista
                if y and existe(x) and lista(l).get(y, 1e-8) < 3000 * existe(x):
                    y = None                                     # «mulatta», «basalis»: se usa poco, pero existe
                if y or p:
                    cambios[k] = _como(w, y) if y else p
            hechas.add(k)
    for a, b in tramos(t, it):
        l = idioma([nu(w) for w in ws[a:b]], es, conocida)
        if l:
            unidad(a, b, l)
    # por oraciones: lo que va entre dos signos («(1977). Asserlion Training: A Review of the Lilerature.»)
    corte, k = [], 0
    for j, w in enumerate(ws):
        if re.search(r'[.;:)\]”»?!]$', w) and not re.fullmatch(r'\W*(?:[A-ZÁÉÍÓÚÑ]\.)+,?', w) or j + 1 == len(ws) or re.match(r'^[(\[“«]', ws[j + 1]):
            corte.append((k, j + 1))
            k = j + 1
    dice = {}
    for a, b in corte:
        g = [nu(w) for w in ws[a:b]]
        if sum(len(w) > 1 for w in g) >= 3:
            l = idioma(g, es, conocida)
            if l and sum(esta(w, l) for w in g if w) >= .6 * sum(bool(w) for w in g):
                dice[a, b] = l
    todo_ = {l: sum(b - a for (a, b), k in dice.items() if k == l) for l in LENGUAS}
    suyo = max(todo_, key=todo_.get)
    if todo_[suyo] >= 5:                                         # y los pedazos cortos de la misma cita, si tienen alguna palabra que no existe
        for a, b in corte:
            g = [w for w in (nu(w) for w in ws[a:b]) if len(w) > 1]
            if (a, b) not in dice and g and any(not es(w.lower()) and not conocida(w) and w not in nombres for w in g) and sum(peso(w, suyo) for w in g) >= sum(peso(w, 'es') for w in g) and any(esta(w, suyo) for w in g):
                dice[a, b] = suyo
    for (a, b), l in dice.items():
        unidad(a, b, l)
    for k in range(len(ws) - 1):                                 # «Oxford Universily Press»
        if re.match(r'^(?:Press|Books)\b', ws[k + 1]) and re.match(r'^[A-Z][a-z]{5,}$', ws[k]) and not esta(ws[k], 'en') and not conocida(ws[k]) and k not in cambios and parecida(ws[k], 'en'):
            cambios[k] = _como(ws[k], parecida(ws[k], 'en'))
    for k in range(1, len(ws) - 1):                              # «Differential Effects for. Males and Females»: una mota
        if re.fullmatch(r'(?:for|of|the|and|to|with|by|from|des|les|und|der|die)\.', ws[k]) and k not in cambios and any(esta(nu(ws[k - 1]), l) and esta(nu(ws[k + 1]), l) and not (es(nu(ws[k + 1]).lower()) and es(nu(ws[k - 1]).lower())) for l in ('en', 'fr', 'de')):
            cambios[k] = ''
    # de corrido, sin comillas ni cursiva: cinco palabras seguidas o más que no son del castellano
    k = 0
    while k < len(ws):
        j = k
        while j < len(ws) and nu(ws[j]) and not (es(nu(ws[j]).lower()) and not any(esta(nu(ws[j]), l) for l in LENGUAS)) and not re.search(r'[.;:]$', ws[j - 1] if j > k else ''):
            j += 1
        if j - k >= 4:
            l = idioma([nu(w) for w in ws[k:j]], es, conocida)
            if l and sum(esta(nu(w), l) for w in ws[k:j]) >= .6 * (j - k):
                unidad(k, j, l)
        k = max(j, k + 1)
    lista_ = []
    for k, y in sorted(cambios.items()):
        if y == '':
            antes, ws[k] = ws[k], ws[k][:-1]
            lista_.append((antes, ws[k]))
            continue
        w, antes = nu(ws[k]), ws[k]
        i = ws[k].index(w)
        ws[k] = ws[k][:i] + y + ws[k][i + len(w):]
        lista_.append((antes, ws[k]))
        firmes.update(y.split(' '))
    return ' '.join(ws), firmes, lista_


def en_marcas(it, lista_):
    """Los mismos cambios en las palabras que llevan la cursiva y la negrita."""
    out, n = list(it), 0
    for antes, desp in lista_:
        k = next((k for k in range(n, len(out)) if out[k][0] == antes), None)
        if k is None:
            continue
        ps = desp.split(' ')
        out[k:k + 1] = [(p,) + tuple(out[k][1:]) for p in ps]
        n = k + len(ps)
    return out
