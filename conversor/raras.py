"""Palabras que no existen y se dibujan casi igual que una que sí («guarnccida», «inicialinenle», «llucluanie»).

Se trabaja con el texto entero ya armado: una palabra que el propio texto usa muchas veces pesa más que otra parecida, y una que no está en ningún
diccionario pero se repite es un término del autor y no se toca. Para buscar candidatas, cada palabra se pasa a sus trazos (la «n» son dos palitos; la
«m», tres; la «c», la «e», la «o» y la «a», una curva): dos palabras que un escaneo confunde tienen los mismos trazos, o casi. Se cambia solo si la
candidata gana con claridad; si no, queda como estaba."""
import collections
import math
import re

from . import consenso, lenguas, notas

ACENTOS = consenso.ACENTOS
LETRA = 'A-Za-zÁÉÍÓÚÜÑáéíóúüñàèìòùâêîôûäëïöçÇãõÀÈÌÒÙÂÊÎÔÛÄËÏÖ'
TOKEN = re.compile(rf"[{LETRA}0-9]+(?:['’][{LETRA}]+)?")
TRAZOS = dict(a='o', c='o', e='o', o='o', s='o', i='i', l='i', t='i', f='i', r='i', j='i', n='ii', u='ii', m='iii', h='ii', b='io', d='oi', v='v', y='v')
TRAZOS.update({'ñ': 'ii', 'ç': 'o', '1': 'i', '0': 'o', '5': 'o', '6': 'o', '8': 'o', 'I': 'i'})

# lo que cuesta cada confusión: cerca de 0, dos letras que una fotocopia no distingue
PAR = {}
for costo, pares in ((.2, 'ce li lt'), (.25, 'un hb ti nñ ft 1l 1i ij'), (.3, 'eo co vy gq fl uv'), (.35, 'ao cé 0o 5s'), (.45, 'ea ca as es ua oa yg rt ri 8a 6o'), (.5, 'os cs na nr mn uo ue fr tr lr sz'), (.6, 'cd')):
    for p in pares.split():
        PAR[p[0], p[1]] = PAR[p[1], p[0]] = min(costo, PAR.get((p[0], p[1]), 9))
GRUPOS = {}
for costo, pares in ((.2, 'rn:m cl:d'), (.3, 'in:m ni:m li:h il:h nn:m ii:n ii:u ri:n un:im im:un lt:h ll:h'), (.4, 'ti:u it:u tr:u ll:u li:u ir:n tt:n ti:n fi:h fi:n ie:k lo:b io:b ol:d oi:d ci:d')):
    for p in pares.split():
        a, b = p.split(':')
        GRUPOS[a, b] = GRUPOS[b, a] = costo
NO_TOCAR = re.compile(r'refacci|requilib|inflingi|comuniza|protrac|autosóm|regimenta|compunci|subsidiar')
MITADES = ('es', 'in', 'im', 'de', 'des', 'dis', 'con', 'com', 're', 'pre', 'pro', 'a', 'as', 'ac', 'ad', 'o', 'e', 'en', 'em', 'ex', 'trans', 'su', 'sub', 'ob', 'op', 'per', 'inter', 'ca', 'co', 'pa', 'po', 'ma', 'me', 'mo', 'psi', 'ana', 'ano', 'i')
SUELTAS = [(a, b, q) for (a, b), q in PAR.items() if q <= .3 and b.isalpha()] + [(a, b, q) for (a, b), q in GRUPOS.items() if q <= .3]
FINA = set('iltrfj1')
MAYUS = 'cg ef oq oc it il pf rb vy nm hn uv do sb lt co ao'.split()


def trazos(w):
    return ''.join(TRAZOS.get(ch, ch) for ch in w.lower().translate(ACENTOS))


def costo(a, b, tope=2.5):
    """Cuánto cuesta leer «a» donde dice «b»."""
    x, y = a.lower(), b.lower()
    u, v = x.translate(ACENTOS), y.translate(ACENTOS)
    n, m = len(u), len(v)
    if abs(n - m) > 3:
        return 9.0
    D = [[9.0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        fila = 9.0
        for j in range(m + 1):
            d = D[i][j]
            if i and j:
                if u[i - 1] == v[j - 1]:
                    d = min(d, D[i - 1][j - 1] + (0 if x[i - 1] == y[j - 1] else .06))
                else:
                    d = min(d, D[i - 1][j - 1] + PAR.get((u[i - 1], v[j - 1]), 1.0))
            if i:                                                # sobra una letra
                ch = u[i - 1]
                d = min(d, D[i - 1][j] + (.55 if ch in FINA else .6 if i > 1 and u[i - 2] == ch else 1.0))
            if j:                                                # falta una letra
                ch = v[j - 1]
                d = min(d, D[i][j - 1] + (.25 if ch in 'il' and j > 1 and v[j - 2] == 'f' else .55 if ch in FINA else .6 if j > 1 and v[j - 2] == ch else .9))
            if j > 1 and v[j - 2:j] in ('fi', 'fl', 'ff'):       # la ligadura que no se leyó: «signicado», «identicar»
                d = min(d, D[i][j - 2] + .45)
            for k, l in ((2, 1), (1, 2), (2, 2)):
                if i >= k and j >= l:
                    g = GRUPOS.get((u[i - k:i], v[j - l:j]))
                    if g is not None:
                        d = min(d, D[i - k][j - l] + g)
            D[i][j] = d
            fila = min(fila, d)
        if fila > tope:
            return 9.0
    return D[n][m]


EMPIEZAN = set("""El La Los Las En Para Mientras Pero No Se Es Este Esta Estos Estas Esto Si Cuando También Así Por De A Con Como Sin Entonces Ahora Según Un Una
    Todo Todos Todas Hay Ya Al Lo Aunque Además Tampoco Su Sus Y Aquí Porque Cada Después Luego Son Ese Esa Eso Dicho Dicha Aún Aun Sólo Solo""".split())
DE_A = set('pesar partir través medida veces menudo su sus la las los continuación diferencia lo este esta estos propósito cada nivel modo fin raíz diferencia causa'.split())
NO_CIERRAN = set("""libro libros obra obras revista artículo texto textos seminario película diario periódico novela cuento poema conferencia capítulo título titulado titulada llamado
    llamada denominado denominada editorial barrio colección serie programa proyecto cátedra escuela instituto hospital colegio club grupo ciudad provincia teatro bar calle avenida
    estación existe existen escribe dice decir dijo llama nombra ensayo tragedia ópera canción cuadro tratado curso informe ley sección parte punto apartado inciso artículos números número
    nota notas página páginas figura cuadro tabla gráfico lámina ficha caso eje opción ítem clase categoría grupo tipo factor fase etapa nivel célula células letra sigla variable hipótesis
    fundación universidad facultad asociación sociedad centro museo biblioteca banco empresa san santa""".split())
DETERMINAN = set('el la los las un una su sus mi mis tu tus este esta estos estas ese esa esos esas nuestro nuestra nuestros nuestras cada del al dicho dicha dichos dichas aquel aquella'.split())
PEDAZO = set('con en in im des dis re pro pre sub inter trans'.split())
IGUALES = [set(g.split()) for g in ('I T L J', 'O Q', 'C G', 'E F')]
FLECHA = re.compile(r'(?<=[a-záéíóúñ]) ([>→]) (?=[a-záéíóúñ])')


VOSEO = {'podes': 'podés', 'queres': 'querés', 'tenes': 'tenés', 'sabés': 'sabés', 'venis': 'venís', 'decis': 'decís', 'sentis': 'sentís', 'elegis': 'elegís', 'pensas': 'pensás', 'hablas vos': 'hablás vos', 'creés': 'creés', 'vivis': 'vivís', 'salis': 'salís', 'perdes': 'perdés', 'entendes': 'entendés', 'volves': 'volvés'}
PARTICIPIO = re.compile(r'^(?:[a-záéíóúñ]{2,}(?:ado|ido|ída|ído)|hecho|dicho|visto|puesto|escrito|abierto|muerto|vuelto|sido|roto|cubierto|resuelto|impreso)s?\W*$')
ROMANO_MAL = {'IT': 'II', 'Il': 'II', 'lI': 'II', 'I1': 'II', '1I': 'II', 'll': 'II', 'Ill': 'III', 'IIl': 'III', 'lII': 'III', 'III': 'III', 'IH': 'III', 'HI': 'III', 'IU': 'III', 'UI': 'III', 'ITI': 'III', 'TIT': 'III', 'IIT': 'III', 'I11': 'III', 'TII': 'III', 'IIII': 'III', 'Iv': 'IV', 'IY': 'IV', 'TV': 'IV', 'lV': 'IV', '1V': 'IV', 'V1': 'VI', 'Vl': 'VI', 'VT': 'VI', 'VIl': 'VII', 'VII1': 'VIII', 'VIll': 'VIII', 'lX': 'IX', '1X': 'IX', 'TX': 'IX', 'XT': 'XI', 'Xl': 'XI', 'XIl': 'XII', 'XIll': 'XIII'}
CORTAS_MAL = dict(ne='no', eu='en', dc='de', ios='los', ias='las', ia='la', sc='se', cn='en', qne='que', uu='un', dei='del', nn='un', qnc='que', cl='el', cs='es', lns='los', dcl='del', sns='sus')
LLEVAN_A = set('''respecto frente debido gracias junto igual conforme relación cuanto torno vuelta referencia llega llegar llegó acceso lugar atención referirse refiere remite responde
    responder corresponde pertenece perteneciente dedica dedicar contrario acerca asiste asistir apela apelar recurre recurrir accede acceder conduce opone enfrenta une suma dirige dirigida
    dirigido vinculada vinculado ligada ligado orientada orientado sujeta sujeto pasa pasar tiende somete expuesto expuesta inherente próximo cercano anterior posterior superior inferior'''.split())
FEMENINAS = re.compile(r'^(?:[a-záéíóúñ]{2,}(?:ción|sión|xión|dad|tad|tud|umbre)|experiencia|conciencia|consciencia|violencia|existencia|inteligencia|ciencia|infancia|adolescencia|instancia|sustancia|importancia|esencia|ausencia|tendencia|consecuencia|dependencia|resistencia|transferencia|creencia|herencia|historia|familia|escuela|clase|mujer|madre|hija|niña|palabra|persona|vida|muerte|teoría|psicología|terapia|sociedad|obra|idea|lengua|cultura|naturaleza|manera|forma|parte|causa)$')
PREPO = set('por de en con para sin sobre hacia desde hasta entre contra ante bajo tras según mediante durante'.split())
SIN_TILDE = str.maketrans('áéíóú', 'aeiou')
MITADES_FIN = set('ción ciones sión siones miento mientos dades lidad lidades tivo tiva tivos tivas cional cionales tación taciones tividad ferencia ferencias cia cias dor dores dora doras mente damente blemente ramente'.split())
DETER = set('el la los las un una unos unas del su sus este esta estos estas ese esa esos esas aquel aquella cada todo toda todos todas mi mis tu tus nuestro nuestra'.split())
PREFIJO_SUELTO = set('''psico socio bio neuro co ex pre post pos anti auto inter trans sub super tele hiper hipo multi semi pseudo seudo vice contra extra intra infra macro micro no mini
    mono bi tri poli pluri uni ultra sobre entre des re in ego yo etno geo histo electro foto cardio gastro musico logo fono eco'''.split())
MOTA = re.compile(r"(?!\.+$|:$|;$|,$|.*=)[+:;.,=~^•·´`'\"|\\_<>]{2,3}$")
SIGUE_LA_FRASE = set('o y e u ni que pero sino porque aunque'.split())


def menudas(v, es, conocida):
    """Las confusiones que se resuelven con la palabra de al lado. Cambia la lista de palabras."""
    nuc = lambda w: re.sub(r'^[^\w]+|[^\w]+$', '', w)
    def pone(k, x):
        n = nuc(v[k])
        v[k] = v[k].replace(n, x, 1)
    k = 0
    while k < len(v):
        w, n = v[k], nuc(v[k])
        a, b = nuc(v[k - 1]) if k else '', nuc(v[k + 1]) if k + 1 < len(v) else ''
        if n in ('be', 'ba', 'bemos', 'ban', 'babía', 'babían', 'baya', 'bayan', 'bubo', 'bubiera', 'babrá', 'babía') and w == n and a != 'b-a' and k + 1 < len(v) and (PARTICIPIO.match(v[k + 1]) or b == 'de' and n not in ('be', 'ba')):
            pone(k, 'h' + n[1:])                                 # «que be leído», «se ba dicho»
        elif w in CORTAS_MAL and a and b and es(a.lower()) and es(b.lower()) and v[k - 1][-1:].isalpha() and not (a[0].isupper() and k > 1) and CORTAS_MAL[w] != a:
            v[k] = CORTAS_MAL[w]                                    # «ya ne hay leyes», «casos eu los que»
            if w == 'ne' and a == 'yo' and b in ('hay', 'existe', 'existen', 'había'):
                v[k - 1] = 'ya'                                  # «yo ne hay»: ya no hay
        elif w == 'yo' and b == 'no' and k + 2 < len(v) and nuc(v[k + 2]) in ('hay', 'existe', 'existen', 'había'):
            v[k] = 'ya'
        elif w == 'ala' and a and (a in LLEVAN_A or re.search(r'(?:ción|sión|dad|tud|[aeoi]nte|ie)$', b) and a not in DETERMINAN and a not in ('de', 'gran', 'cierta', 'otra')) and b and b[0].islower() and b not in ('izquierda', 'derecha') and es(b):
            v[k] = 'a la'                                        # «con respecto ala narración»
        elif re.search(r'[a-záéíóúñ]{3}[»”)]?\.\.$', w) and (k + 1 == len(v) or re.match(r'^[«“"(¿¡]*[A-ZÁÉÍÓÚÑ]', v[k + 1])):
            v[k] = w[:-1]                                        # «un elemento de información..»
        elif n == 'basta' and b in ('ahora', 'hoy', 'entonces', 'aquí', 'allí', 'qué', 'cierto', 'ese', 'esa', 'ahí'):
            pone(k, 'hasta')
        elif n in ('otto', 'otta', 'ottos', 'ottas'):
            pone(k, n.replace('tt', 'tr'))                       # «el otto sexo»
        elif n.lower() in VOSEO and VOSEO[n.lower()] != n.lower():
            x = VOSEO[n.lower()]
            pone(k, x.capitalize() if n[0].isupper() else x)     # «podes morirte que no me importa»
        elif n == 'ma' and w == 'ma' and b and es(b) and a and es(a.lower()):
            v[k] = 'más'                                         # «el que ma le influyó»
        elif n in ('mula', 'nuia', 'nuía') and a in ('hipótesis', 'hipotesis'):
            pone(k, 'nula')
        elif n == 'es' and w in ('es,', 'es;', 'es.') and k > 1 and re.search(r'(?:[aeoáéó]s|[oa]nes),?$', v[k - 2]) and re.fullmatch(r'[a-záéíóúñ]{4,}[óo]n', v[k - 1]) and es(v[k - 1][:-2] + 'ones') and not re.match(r'^(?:decir|por|en|que|el|la|un|una)$', b):
            v[k - 1:k + 1] = [v[k - 1][:-2] + 'ones' + w[2:]]    # «ansiedades, depresión es, corajes»
            continue
        elif n in ROMANO_MAL and n != ROMANO_MAL[n] and re.fullmatch(r'(?:[Aa]p[ée]ndice|[Ll]ibro|[Tt]omo|[Pp]arte|[Cc]ap[íi]tulo|[Cc]ap|[Vv]ol|[Vv]olumen|[Uu]nidad|[Mm][óo]dulo|[Ss]ecci[óo]n|[Ss]iglo|[Aa]cto|[Ee]scena|[Nn]ivel|[Ff]ase|[Tt]ipo|[Ee]stadio|[Cc]uadro|[Tt]abla|[Ee]je)', a):
            pone(k, ROMANO_MAL[n])                               # «Apéndice IT,»
        m = re.fullmatch(r'([(\[]?)1((?:1[5-9]|20)\d\d)1([).,;:]*)', w)
        if m:
            v[k] = '[' + m[2] + ']' + m[3]                       # «(118821,»: [1882],
        m = re.fullmatch(r'(\d{1,2}(?:[.,]\d{1,2})?)96([).,;:]*)', w)
        if m and a.lower() in ('el', 'un', 'del', 'al', 'casi') and (b in ('de', 'del') or m[2]) and (len(m[1]) > 2 or b == 'de' and k + 2 < len(v) and nuc(v[k + 2]) in ('los', 'las', 'la', 'sus', 'estos', 'estas')):
            v[k] = m[1] + '%' + m[2]                             # «el 38,2096 de», «el 4596 de los casos»
        m = re.fullmatch(r'(\d{2,3})1\](\W*)', w)
        if m and a.rstrip('.').lower() in ('pág', 'págs', 'pag', 'pags', 'p', 'pp') and len(m[1]) == 3:
            v[k] = m[1] + ']' + m[2]                             # «[pág. 3301]»: 330]
        if k and v[k] in SIGUE_LA_FRASE and re.fullmatch(r'[«“"(]*[a-záéíóúñ]{5,}\.', v[k - 1]) and conocida(nuc(v[k - 1])) and nuc(v[k - 1]) not in consenso.ABREV and k + 1 < len(v) and re.match(r'^[a-záéíóúñ]', v[k + 1]):
            v[k - 1] = v[k - 1][:-1] + ','                       # «por un musicoterapeuta. o bien por un psicólogo»
        w = v[k]
        n, a, b = nuc(w), nuc(v[k - 1]) if k else '', nuc(v[k + 1]) if k + 1 < len(v) else ''
        if k and k + 1 < len(v) and MOTA.match(w) and a and b and (a[-1].islower() or a[-1].isdigit()) and b[0].islower():
            del v[k]                                             # «que analizaremos más +: detenidamente»
            continue
        if w == '.' and k and k + 1 == len(v) and re.search(r'[:;,.!?)»”]$', v[k - 1]) and v[k - 1] != '.':
            del v[k]                                             # «Esquemáticamente: .»
            continue
        if k + 1 < len(v) and re.search(r'[a-záéíóúñ]-$', w) and re.match(r'^-[a-záéíóúñA-ZÁÉÍÓÚÑ]', v[k + 1]):
            v[k:k + 2] = [w[:-1] + v[k + 1]]                     # «España- -Cuba»
            continue
        if k + 1 < len(v) and w[-1:] != '-' or k + 1 < len(v) and re.match(r'^[^\w\s(«“"‘—–-]', v[k + 1]):
            m = re.fullmatch(r'([«“"(]*)([a-záéíóúñA-ZÁÉÍÓÚÑ][a-záéíóúñ]+)-[^\w\s]?[A-Z]?[^\w\s]?', w)
            n_ = re.fullmatch(r'[^\w\s]{0,2}([a-záéíóúñ]{2,})(\W*)', v[k + 1])
            if m and n_ and (conocida((m[2] + n_[1]).lower()) or es((m[2] + n_[1]).lower())) and not (conocida(m[2].lower()) and conocida(n_[1]) and n_[1] not in MITADES_FIN and n_[1] not in ('ría', 'rían', 'ríamos', 'rán', 'ron', 'ban')):
                v[k:k + 2] = [m[1] + m[2] + n_[1] + n_[2]]       # «éstas varia-T ciones», «la exten- ¿sión»
                continue
        m = re.fullmatch(r'([«“"(]*)([a-záéíóúñA-ZÁÉÍÓÚÑ][a-záéíóúñ]+)-', w)
        if m and b and v[k + 1][:1].islower() and len(b) > 1 and not conocida(m[2].lower()) and m[2].lower() not in PREFIJO_SUELTO and conocida((m[2] + b).lower()):
            v[k:k + 2] = [m[1] + m[2] + v[k + 1]]                # «puede respon- der»
            continue
        if k and n in MITADES_FIN and w[:1].isalpha():           # «Nuestro movi miento», «produjeron un crecí miento», «del pensa, miento»
            x = re.fullmatch(r'([«“"(]*)([a-záéíóúñA-ZÁÉÍÓÚÑ][a-záéíóúñ]+)[,.]?', v[k - 1])
            if x and n == 'mente' and (len(x[2]) < 4 or x[2].lower() in DETER or x[2].lower() in PREPO or v[k - 1][-1:] in ',.'):
                x = None                                         # «que los absorba la mente consciente»
            j = [y for y in ((x[2] + n, x[2].translate(SIN_TILDE) + n) if x else ()) if conocida(y.lower()) or es(y.lower())]
            if j and (not n.startswith('miento') or x[2][-1:] in 'iíaá' and lenguas.castellano().get(j[0].lower(), 0) > 1e-7):
                v[k - 1:k + 1] = [x[1] + j[0] + w[len(n):]]
                continue
        m = re.fullmatch(r'([«“"(]*)([a-záéíóúñA-ZÁÉÍÓÚÑ][a-záéíóúñ]+)-[.,:;·]', w)
        if m and len(b) > 2 and b[0].islower() and v[k + 1][0].islower() and b not in DETER and b not in PREPO and (conocida((m[2] + b).lower()) or lenguas.existe((m[2] + b).lower())):
            v[k:k + 2] = [m[1] + m[2] + v[k + 1]]                # «Journal of Persona-. lity»
            continue
        if w in ('8&', '&8', '$&', '&&') and a and b:
            v[k] = w = '&'
        if re.search(r'\w[)»”]?,\.$', w) and k + 1 < len(v):
            v[k] = w = w[:-1]                                    # «Human development and education,. New York»
        if k and k + 1 < len(v) and n.lower() in PREPO and re.fullmatch(r'[a-záéíóúñ]+[,.;:]', w) and (b in DETER) and v[k + 1][:1].islower():
            v[k] = w = w[:-1]                                    # «adquirido por, el niño»: una mota
        if w == 'por' and b == 'del' and k + 1 < len(v):
            v[k + 1] = v[k + 1].replace('del', 'el', 1)
        if w.rstrip(',;)') in ('Lid.', 'Lld.', 'Lid', 'Lrd.', 'Ltd,') and a[:1].isupper():
            v[k] = w = 'Ltd.' + w[len(w.rstrip(',;)')):]         # «Collier-Macmillan Ltd.»
        m = re.fullmatch(r"['’‘`´](a|as|os)", w)
        if m and k and b and es(b.lower()) and v[k + 1][0].islower() and b not in DETER and (b.endswith(m[1]) or m[1] == 'a' and FEMENINAS.match(b)) and not any(x in ' '.join(v[k + 1:k + 12]) for x in "’'"):
            v[k] = w = 'l' + m[1]                                # «que afecta 'a cadera»
        if w == 'lo' and k + 1 < len(v) and FEMENINAS.match(b) and v[k + 1][0].islower() and b not in ('parte', 'causa', 'forma', 'historia'):
            v[k] = w = 'la'                                      # «Pero lo experiencia demuestra»
        if re.fullmatch(r'P\.?U\.?[EP]\.?[,.;]?', w) and a in ('Paris', 'París'):
            v[k] = w = re.sub(r'[EP](?=\.?[,.;]?$)', 'F', w)     # «Paris, PUF, 1991»
        m = re.fullmatch(r"(de|en|que|con|por|para|las|los|del|una|un|sus?|como|entre|sobre)['’´`]([a-záéíóúñ]{2,}[.,;:)»”]*)", w)
        if m and conocida(nuc(m[2])):
            v[k:k + 1] = [m[1], m[2]]                            # «y de'la psicología»
            continue
        m = re.fullmatch(rf'(.*[.!?][»”")]?[{notas.CIFRA}]{{1,3}})\.', w) or re.fullmatch(r'(.*[^\W_][)»”]?\.)\.', w)
        if m:
            v[k] = w = m[1]                                      # «internacional.²⁰.», «pág.. 179»
        if w == '.' and k and re.search(rf'[.!?…][»”")]?[{notas.CIFRA}]{{0,3}}$', v[k - 1]) and not re.fullmatch(r'[.…]+', v[k - 1]) and (k + 1 == len(v) or v[k + 1] != '.'):
            v[k:k + 1] = []                                      # «valorada...⁶ . El aparato»
            continue
        m = re.fullmatch(rf'(.*[^\W\d_])\.\.([»”")]?[{notas.CIFRA}]{{1,3}})', w)
        if m:
            v[k] = w = m[1] + '...' + m[2]
        if re.fullmatch(r'\d{1,3}', w) and k + 1 < len(v) and re.fullmatch(r'\.\d{3}[.,;:)]*', v[k + 1]):
            v[k:k + 2] = [w + v[k + 1]]                          # «11 .000»
            continue
        m = re.fullmatch(r'(put)([oa]s?)([.,;:)»”]*)', w)
        if m and a and a.isalpha() and a.islower() and len(a) > 3 and (a.endswith(m[2]) or m[2] == 'a' and a.endswith(('zón', 'ción', 'sión', 'dad'))) and a not in DETER and a not in ('otra', 'otro', 'otras', 'otros', 'misma', 'mismo', 'hijo', 'hija', 'hijos', 'hijas', 'madre', 'como'):
            v[k] = w = 'pur' + m[2] + m[3]                       # «formas putas de neurosis»
        if w == 'und' and b in ('de', 'del') and (not a or conocida(a.lower()) and a.islower()):
            v[k] = w = 'uno'                                     # «es und de los problemas»
        if w in ('No', 'NO', 'Ne', 'N0', 'No.', 'N"', "N'", 'N?', 'N*') and re.match(r'^\d', v[k + 1] if k + 1 < len(v) else ''):
            v[k] = w = 'Nº'                                      # «No 3.186/07»
        if w in ('trans', 'inter', 'sub', 'des', 'dis', 'infra', 'hiper', 'psico', 'multi') and b and v[k + 1][0].islower() and len(b) > 3 and conocida(w + b) and (w == 'psico' or lenguas.castellano().get((w + b).lower(), 0) > 1e-7) and a not in ('in',):
            v[k:k + 2] = [w + v[k + 1]]                          # «para trans formar»
            continue
        if w in ('F', 'Fr', 'F.', 'Fre', 'Fi') and b in ('eud', 'reud', 'ud', 'éud', 'ieud'):
            v[k:k + 2] = ['Freud' + v[k + 1][v[k + 1].index(b) + len(b):]]
            continue
        if n in ('Fieud', 'Freúd', 'Fréud', 'Freüd', 'Ereud', 'Frend', 'Freucl', 'Freuda', 'Ffeud', 'Frcud', 'Freid') and n in w:
            v[k] = w = w.replace(n, 'Freud')
        if n == 'leves' and a in ('las', 'hay', 'sus', 'estas', 'esas', 'tales', 'unas', 'dos', 'tres', 'nuevas', 'otras', 'aquellas', 'mismas', 'propias') and b in ('de', 'del', 'que', 'y', 'generales', 'naturales', 'universales', 'sociales'):
            v[k] = w = w.replace('leves', 'leyes')               # «ya no hay “leyes” de la historia»
        if k > 2 and v[k - 1] == 'y' and re.fullmatch(r'(?:se|as|88|sa|sé|s8|8s|aa)[.,]+[);]*', w) and re.fullmatch(r'\d+', v[k - 2]) and re.search(r'^(?:pp?|págs?|pags?)\.?$', v[k - 3]):
            v[k] = w = 'ss.' + re.sub(r'^\w+[.,]+', '', w)       # «pp. 20 y ss.»
        m = re.fullmatch(r'¡[jil1]([aeiouáéíóúh][a-záéíóúñ]*)(!\W*)', w)
        if m and not conocida(w[1:-len(m[2])]) and (conocida(m[1]) or m[1] in ('eh', 'ah', 'oh', 'ay', 'uy', 'uh')):
            v[k] = w = '¡' + m[1] + m[2]                         # «¡eh!»
        if k and re.fullmatch(r'[a-z]\.[,;:]?', w) and re.fullmatch(r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ’'-]{2,},", v[k - 1]) and (k == 1 or re.search(r'[;,&]$', v[k - 2]) or v[k - 2] in ('y', '&', 'and', 'e')) and (k + 1 == len(v) or not v[k + 1][:1].islower() or v[k + 1] in ('y', 'e')) and not (w[0] in 'tpsvnfcla' and k + 1 < len(v) and re.match(r'^(?:\d|[IVXLC]+\b)', v[k + 1])):
            v[k] = w = w.upper()                                 # «Tap, p., La socialisation»
        m = re.fullmatch(r"([«“\"(¿¡]*)([a-záéíóúñ]{2,})[:;·.'’]{1,2}-?([a-záéíóúñ]{3,})(\W*)", w) or re.fullmatch(r"([«“\"(¿¡]*)([a-záéíóúñ]{2,})-([a-záéíóúñ]{4,})(\W*)", w)
        solo_guion = bool(re.search(r'[a-záéíóúñ]-[a-záéíóúñ]', w))
        if m and not (conocida(m[2]) and conocida(m[3])) and not re.search(r'https?|www|@', w) and (not a or conocida(a.lower()) or a[0].isupper()):
            f = lenguas.castellano()
            j = sorted((x for x in (m[2] + x + m[3] for x in ('', *'srnldtcpmbgivxzfaeiou')) if conocida(x)), key=lambda x: -f.get(x, 0) * (20 if x == m[2] + m[3] else 1))
            if j and not (solo_guion and (m[2] in PREFIJO_SUELTO or m[2][-1:] in 'oi' and len(m[2]) > 2 or j[0] == m[2] + m[3] and conocida(m[3]))) and (len(j) == 1 or f.get(j[0], 0) > 5 * f.get(j[1], 0)):
                v[k] = w = m[1] + j[0] + m[4]                    # «dispositivos ada:-tados», «di-minuir»
        if k and re.fullmatch(r'[)\]»”]+[.,;:)]*', v[k]) and re.search(r'\w[.]?$', v[k - 1]):
            v[k - 1:k + 1] = [v[k - 1] + v[k]]                   # «(eds. )»
            continue
        if re.fullmatch(r'«|£|€|@|ε|\$|[\w&é£€$]:|[éêè&]\.?|[6-8]', v[k]) and v[k] != '&' and k and k + 2 < len(v) and re.fullmatch(r'(?:[A-ZÁÉÍÓÚÑ]\.)+,?', v[k - 1]) and re.fullmatch(r"[A-ZÁÉÍÓÚÑ][\w’'-]+,", v[k + 1]) and re.match(r'^[A-ZÁÉÍÓÚÑ]\.', v[k + 2]):
            v[k] = '&'                                           # «Hinojosa, J., « Kramer, P. (2007)»
        if v[k] in ('¡', '¿') and k + 1 < len(v) and re.match(r'^[a-záéíóúñ]', v[k + 1]) and not any(('!' if v[k] == '¡' else '?') in y for y in v[k + 1:k + 60]):
            del v[k]                                             # «no se puede ¡ imaginar fácilmente»: una mota
            continue
        if re.fullmatch(r'[(\[¿¡«“]', v[k]) and k + 1 < len(v) and re.match(r'^[\w¿¡(«“]', v[k + 1]):
            v[k:k + 2] = [v[k] + v[k + 1]]                       # «( como auditivos»
            continue
        m = re.fullmatch(r'(\d{1,4})[-–]', v[k])
        if m and k + 1 < len(v) and re.match(r'^\d{1,4}\b', v[k + 1]) and (len(nuc(v[k + 1])) <= len(m[1])) and k and re.fullmatch(r'(?:pp?|págs?|pags?)\.?', v[k - 1]):
            v[k:k + 2] = [v[k] + v[k + 1]]                       # «pp. 339- 358»
            continue
        if re.fullmatch(r'[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{3,}-', v[k]) and k + 1 < len(v) and re.fullmatch(r'[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{3,}[.,:;)]*', v[k + 1]):
            v[k:k + 2] = [v[k] + v[k + 1]]                       # «Jossey- Bass»
            continue
        k += 1
    while len(v) > 3 and re.fullmatch(r'[=~_^]{1,3}', v[-1]):
        v.pop()                                                  # «…y Adriana Taboada ==»: el ruido del borde
    if len(v) > 2 and re.fullmatch(r'[:;,.·´`\']', v[0]) and re.match(r'^[«“"¿¡(]*[A-ZÁÉÍÓÚÑ]', v[1]):
        del v[0]                                                 # «: Schein, E. H. (1983)»: una mota
    return v


NO_APELLIDO = set("""Cfr Cf Cfs Vid Ver Véase Véanse Ibid Ibíd Ibidem Apud Según Op Loc Nota Tel Apdo Ref Resp Obs Trads Coords Comps Ej Ejs Aprox Máx Mín Prov Depto Rep Cit Sra Sras Sres Dra Dras Dres Prof Profs Lic Mrs Ing Col Gral Fig Figs Cap Caps Art Arts Vol Vols Trad Univ Edit Núm Nro Pág Págs Cía Inc Ltd Mass Calif Penn Conn
    San Santa Hist Rev Arch Ann Journ Proc Trans Psychol Psychiat Amer Brit Int Nat Soc Sci Med Dir Comp Coord Eds Sec Dept Depto Hosp Inst Nac Nueva Buenos Santo Fac Obs Gen Bol Ref Refs
    Mod Med Clin Exp Phys Phil Biol Chem Acad Assoc Bull Suppl Supl Ther Psych Neurol Neurosci Physiol Anat Pharmacol Lit Rehabil Occup""".split())
SUELTO = '[\u0001-\u001f*]*'
ANIO_ = r'(?:1[5-9]|20)\d\d'


def referencia(t):
    """Lo que en una entrada de la bibliografía se sabe por cómo se escribe: «Adams. R. D. y Victor», «21(12): 1179» leído «2112): 1179», «930~940», «et al.»
    leído «el al.»."""
    if not re.search(ANIO_, t[:900]):
        return t
    m = re.match(r'^(?:[-•*–]\s*|\[?\d{1,3}[\].)]\s*)?' + SUELTO + r"([A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,}(?: [A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,})?|(?:Mc|Mac|De|Di|La|Le|Van|O’|O')[A-Z][a-zà-ÿ]{2,}|[A-ZÁÉÍÓÚÑ]{3,})([.,]?) ([A-ZÁÉÍÓÚÑ])(?:\.|(?= (?:y|&|and|e) )|,)", t)
    if m and m[1].split()[-1] not in NO_APELLIDO:
        if m[2] == '.':
            t = t[:m.start(2)] + ',' + t[m.end(2):]              # «Adams. R. D.»
        corte = re.search(ANIO_ + '|:', t)                       # los otros autores, hasta el año o los dos puntos
        corte = corte.start() if corte else 0
        cab = re.sub(r"(?<=[,;&] )([A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,})\. (?=[A-ZÁÉÍÓÚÑ]\.(?:[ ,;(:&-]|$))", lambda x: x[0] if x[1] in NO_APELLIDO else x[1] + ', ', t[:corte])
        cab = re.sub(r"(?<=\b(?:y|e|&) )([A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,})\. (?=[A-ZÁÉÍÓÚÑ]\.(?:[ ,;(:&-]|$))", lambda x: x[0] if x[1] in NO_APELLIDO else x[1] + ', ', cab)
        cab = re.sub(r"(?<=\band )([A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,})\. (?=[A-ZÁÉÍÓÚÑ]\.(?:[ ,;(:&-]|$))", lambda x: x[0] if x[1] in NO_APELLIDO else x[1] + ', ', cab)
        cab = re.sub(r"(?<=\bund )([A-ZÁÉÍÓÚÑ][a-zà-ÿ’'-]{2,})\. (?=[A-ZÁÉÍÓÚÑ]\.(?:[ ,;(:&-]|$))", lambda x: x[0] if x[1] in NO_APELLIDO else x[1] + ', ', cab)
        t = cab + t[corte:]

        def numero(x):                                           # «2112): 1179-1185»: el volumen y el número, sin el paréntesis
            antes, d = x.string[max(0, x.start() - 60):x.start()], x[1]
            if antes.count('(') > antes.count(')') or re.search(r'(?:no|n[º°]|p?p|págs?|suppl|supl|fig|cap)[.]?\W*$', antes, re.I) or re.fullmatch(r'(?:1[89]|20)\d\d', d):
                return x[0]
            k = len(d) - 1 if len(d) == 3 or len(d) == 4 and int(d[2:]) > 24 else len(d) - 2
            return d[:k] + '(' + d[k:] + x[2]
        t = re.sub(r'(?<![\d(.-])(\d{3,5})(\)' + SUELTO + r'[:,.] ?' + SUELTO + r'\d+[A-Z]?\s?[-–—~]\s?\d)', numero, t)
        t = re.sub(r'(?<=\d)\s?~\s?(?=\d)', '–' if '–' in t else '-', t)
        t = re.sub(r'(?<=[\d)\w])[.,]{2,}$', lambda x: '.' if set(x[0]) == {'.', ','} else x[0], t)
    return t


ET_AL = re.compile(r"(?<=[\w.,’'-] )(" + SUELTO + r")(?:el|ct|cl|ef|ei|er|et|st|cet|ec|e1) (?:al|a1|aI|ai|a!|el|ol|at)(?=" + SUELTO + r"[.,:;)])")


PRIMERO = re.compile(r'^(' + SUELTO + r')(?:([Il|i1])\.|(a)) (?=' + SUELTO + r'[«“"¿¡(\[]*[A-ZÁÉÍÓÚÑ])')


def primero_de_lista(ys):
    """El primer ítem, por los que siguen: «I. Bannister…», «2. Brain…», «3. …»; «a Distintos…», «b. …», «c. …». ys: los párrafos seguidos de una hoja."""
    n = 0
    ini = lambda y, x: re.match(r'^' + SUELTO + re.escape(x) + r'[.)] ', y['t'])
    for k, y in enumerate(ys):
        m = PRIMERO.match(y['t'])
        if not m or k + 2 >= len(ys):
            continue
        sig = [z for z in ys[k + 1:k + 9]]
        if m[2] and m[2] != '1' and not (k and ini(ys[k - 1], 'H')):
            dos = next((i for i, z in enumerate(sig) if ini(z, '2')), None)
            if dos is not None and any(ini(z, '3') for z in sig[dos + 1:]) and not any(ini(z, 'II') for z in sig):
                y['t'] = y['t'][:m.end(1)] + '1.' + y['t'][m.end(2) + 1:]
                n += 1
        elif m[3] and ini(sig[0], 'b') and ini(sig[1], 'c'):
            y['t'] = y['t'][:m.end(3)] + re.match(r'^' + SUELTO + r'b([.)])', sig[0]['t'])[1] + y['t'][m.end(3):]      # «a Distintos»: a.
            n += 1
    return n


def et_al(t):
    """«Gersten, J. W., el al.», «Mlsuraca er al (2012)»."""
    def pone(m):
        antes = t[:m.start()].split()[-2:]
        return m[1] + 'et al' if antes and (re.match(r"^[«“\"(\[]?[A-ZÁÉÍÓÚÑ]", antes[-1].lstrip('*\x01\x02\x03\x04')) or antes[-1] in ('8', '&')) else m[0]
    return ET_AL.sub(pone, t)


CASILLA = re.compile(r'\((?:[O0oCQ]|\s{2,}|)\)')
PARES_ = {'“': '”', '«': '»', '‘': '’'}


def signos(t, conocida, angulares=False, abiertas=(), con_asterisco=False, casillas=False):
    """Los signos que se corrigen mirando el párrafo entero. angulares: el texto usa «»; abiertas: los números de las notas de la hoja; con_asterisco: hay una nota
    con asterisco; casillas: la hoja tiene casillas vacías para marcar."""
    C = notas.CIFRA
    if casillas:
        t = CASILLA.sub('( )', t)
    t = re.sub(r'([“«])\1+(?=[\w¿¡(])', r'\1', t)                # «““El discurso capitalista”»
    t = re.sub(r'“«(?=[\w¿¡(])(?=[^»]*(?:”|$))', '“', t)
    t = re.sub(rf'(?<=\w) [-–—·.]([{C}]{{1,3}})(?=$|[\s.,;:)])', r'\1', t)      # «LA ESCUCHA -³»
    if not con_asterisco:
        t = re.sub(r'(?<=[a-záéíóúñ]) \*(?= [«“"(a-záéíóúñ])', '', t)      # «cuyos efectos * “iniciáticos”»
    t = re.sub(r'(?<![\w./@-])([a-záéíóúñ]{3,}|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{3,})\.([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,})(?![\w/@-]|\.\w)', lambda m: m[1] + '. ' + m[2] if conocida(m[1].lower()) else m[0], t)      # «Habilidades Sociales.Bilbao»
    def junta(m):                                                # «Internationaler Psychoana. lytischer»: el guion del corte, leído como un punto
        x, y = m[1], m[2]
        z = (x + y).lower()
        if conocida(x.lower()) and conocida(y) or x.lower() in consenso.ABREV or len(z) < 7 or x[0].isupper() and conocida(y) or y in consenso.ABREV:
            return m[0]
        if m[0][len(x)] == ',' and (conocida(x.lower()) or conocida(y) or not x.islower() or x in PREFIJO_SUELTO):
            return m[0]                                          # «Lindenhof, en», «infra, págs.»
        if conocida(z) or any(lenguas.esta(z, l) and not (lenguas.esta(x, l) and lenguas.esta(y, l)) for l in ('en', 'fr', 'de', 'it')):
            return x + y
        return m[0]
    t = re.sub(r'(?<![\w.-])([A-Za-zÀ-ÿ]{3,})-?[.,~·•] ([a-zà-ÿ]{2,})(?![\w-])', junta, t)
    # lo que abre y lo que cierra
    pila, cambia = [], {}
    for k, ch in enumerate(t):
        if ch in PARES_ and ch != '‘':
            pila.append(k)
        elif ch == '"' and not (pila and t[pila[-1]] in '“«"'):
            pila.append(k)
        elif ch in '”»"' and pila:
            j = pila.pop()
            if pila and PARES_.get(t[j], '"') != ch and PARES_.get(t[pila[-1]], '"') == ch:
                pila.pop()                                       # «… “salí enseguida…»: la de adentro quedó sin cerrar
                continue
            if t[j] != '"' and ch != '"' and PARES_[t[j]] != ch and not re.search(r'[“”«»"]', t[j + 1:k]):
                if angulares:
                    cambia[j], cambia[k] = '«', '»'
                else:
                    cambia[j], cambia[k] = '“', '”'
    if pila and len(pila) == 1 and t[pila[0]] != '"':
        j = pila[0]
        m = [m for m in re.finditer(rf'(?<=[\w.,;:!?)])([{C}])\1(?=$|[\s.,;:)])', t[j:]) if not (notas.numero(m.group()).isdigit() and int(notas.numero(m.group())) in abiertas)]
        if len(m) == 1 and m[0].start() > 3:
            k = j + m[0].start()
            cambia[k], cambia[k + 1] = PARES_[t[j]], ''          # «“Lacan y los discursos²² en Laurent»: era la comilla que cierra
    if cambia:
        t = ''.join(cambia.get(k, ch) for k, ch in enumerate(t))
    return t


class Raras:
    def __init__(self, X, P):
        self.X, self.P = X, P
        self.indice = collections.defaultdict(list)
        for w, z in X.z.items():
            if len(w) >= 3 and z >= 1.8 and (z >= 4.6 or X.es(w) or w in X.v):
                self.indice[trazos(w)].append(w)
        self.cache = {}
        self.propias = []
        self.sabe = {}
        tri = collections.Counter()                              # de a tres letras, cómo son las palabras del castellano
        for ws in self.indice.values():
            for w in ws:
                v = f'^{w.translate(ACENTOS)}$'
                for k in range(len(v) - 2):
                    tri[v[k:k + 3]] += 1
        self.tri = tri

    def rara(self, w):
        """La combinación de tres letras menos usada en castellano que tiene (0: ninguna palabra la lleva)."""
        v = f'^{w.lower().translate(ACENTOS)}$'
        return min((self.tri[v[k:k + 3]] for k in range(len(v) - 2)), default=0)

    def conocida(self, w):
        """¿Existe, así en minúscula? Un apellido que también está en la lista de palabras no cuenta («pasco»)."""
        r = self.sabe.get(w)
        if r is None:
            X, x = self.X, w.lower()
            r = X.es(x) or x in X.v or X.z.get(x, 0) >= 4.0 or x in consenso.VIEJAS or bool(consenso.UIDO.fullmatch(x)) or self.derivada(x)
            self.sabe[w] = r
        return r

    def derivada(self, x):
        """«resignificó», «fetichísticamente», «contraagresividad»: no están en el diccionario, pero se arman con palabras que sí."""
        X, es = self.X, lambda t: len(t) > 3 and (self.X.es(t) or t in self.X.v)
        for k in range(2, min(9, len(x) - 3)):
            if x[:k] in consenso.PREFIJOS or x[:k] in ('des', 're', 'in', 'no', 'bio', 'hidro', 'termo', 'crono', 'filo', 'freudo', 'post', 'anti', 'contra', 'extra', 'para', 'peri', 'endo', 'exo', 'equi', 'omni', 'pan', 'noso', 'grafo', 'logo', 'somato', 'crimino', 'sexo', 'vaso', 'corticoo', 'cortico', 'espino', 'tecno'):
                r = x[k:]
                if es(r) or r[:2] == 'rr' and es(r[1:]):
                    return True
        if x.endswith('mente'):
            r = x[:-5]
            if es(r) or r.endswith('a') and es(r[:-1] + 'o') or X.esq.get(r.translate(ACENTOS)) and es(X.esq[r.translate(ACENTOS)]):
                return True
        m = re.fullmatch(r'(.{3,}?(?:[aeiáéí]r|[áé]ndo|ad|ed|id))(?:se|me|te|nos)?(?:le|les|lo|la|los|las|se|me|te|nos)', x)
        if m:                                                    # «introyectarse», «quitándoles»
            r = m[1]
            r = r[:-4] + {'á': 'a', 'é': 'e'}[r[-4]] + r[-3:] if r[-3:] == 'ndo' else r.translate(ACENTOS)
            if es(r) or r.endswith('ando') and es(r[:-4] + 'ar') or r.endswith('iendo') and (es(r[:-5] + 'er') or es(r[:-5] + 'ir')):
                return True
        for fin, otros in (('ador', ('ar',)), ('adora', ('ar',)), ('adores', ('ar',)), ('adoras', ('ar',)), ('edor', ('er',)), ('edora', ('er',)), ('idor', ('ir',)), ('idora', ('ir',)), ('ante', ('ar',)), ('antes', ('ar',)), ('atorio', ('ar',)), ('atoria', ('ar',)),
                           ('atorios', ('ar',)), ('atorias', ('ar',)), ('ativo', ('ar',)), ('ativa', ('ar',)), ('ativos', ('ar',)), ('ativas', ('ar',)), ('amiento', ('ar',)), ('imiento', ('er', 'ir')), ('amientos', ('ar',)), ('itos', ('o',)), ('itas', ('a',)), ('ecito', ('e', 'o')), ('ecita', ('e', 'a')), ('ecitos', ('e', 'o')), ('ecitas', ('e', 'a')), ('able', ('ar',)), ('ables', ('ar',)), ('ible', ('ir', 'er')), ('ibles', ('ir', 'er')),
                           ('abilidad', ('ar',)), ('ibilidad', ('ir', 'er')), ('ísimos', ('o',)), ('ísimas', ('o',)), ('s', ('',)), ('es', ('',)), ('as', ('o', 'a')), ('os', ('o',)), ('a', ('o',)), ('ces', ('z',)), ('ísimo', ('o',)), ('ísima', ('o',)), ('ito', ('o', 'a')), ('ita', ('a', 'o')), ('iana', ('', 'e')), ('iano', ('', 'e')), ('ianas', ('',)), ('ianos', ('',)),
                           ('izado', ('izar',)), ('izada', ('izar',)), ('izados', ('izar',)), ('izadas', ('izar',)), ('ización', ('izar',)), ('ista', ('ismo', 'ista')), ('istas', ('ismo',)), ('ística', ('ismo',)), ('ístico', ('ismo',)), ('idades', ('idad',)), ('ó', ('ar',)), ('a', ('ar',)), ('an', ('ar',)), ('ando', ('ar',)), ('aron', ('ar',)), ('ado', ('ar',)), ('ados', ('ar',)), ('ada', ('ar',)), ('adas', ('ar',))):
            if x.endswith(fin) and len(x) - len(fin) > 3 and not (fin == 'es' and x[-3] in 'aeious') and any(es(x[:len(x) - len(fin)] + o) for o in otros):
                return True
        return False

    def candidatas(self, w):
        """[(palabra, costo)] de las que se dibujan parecido."""
        r = self.cache.get(w)
        if r is not None:
            return r
        s = trazos(w)
        v = {s}
        if len(w) >= 4:
            for k in range(len(s)):
                v.add(s[:k] + s[k + 1:])                         # un trazo de más
                if s[k:k + 2] == 'ii':
                    v.add(s[:k] + 'o' + s[k + 2:])               # «u» por «a»
                if s[k] == 'o':
                    v.add(s[:k] + 'ii' + s[k + 1:])
                if s[k] not in 'io':
                    for o in ('o', 'i', 'v', 'g', 'p', 'q'):
                        v.add(s[:k] + o + s[k + 1:])
                if s[k:k + 2] == 'ii' and len(w) >= 7:
                    v.add(s[:k] + s[k + 2:])
            for k in range(len(s) + 1):
                for o in ('i', 'o', 'ii') if len(w) >= 7 else ('i', 'o'):
                    v.add(s[:k] + o + s[k:])                     # uno de menos, o una letra
        out = []
        for t in v:
            for y in self.indice.get(t, ()):
                if abs(len(y) - len(w)) <= 3:
                    c = costo(w, y)
                    if c < 1.7:
                        out.append((y, c))
        out = sorted(set(out), key=lambda q: q[1])[:40]
        ya = {y for y, _ in out}
        for y, c in out[:6]:                                     # «diencelalicos»: la lista trae «diencefálicas», pero también existe «diencefálicos»
            for a, b in (('a', 'o'), ('o', 'a'), ('as', 'os'), ('os', 'as'), ('', 's'), ('s', ''), ('', 'es'), ('n', ''), ('', 'n')):
                if y.endswith(a):
                    q = y[:len(y) - len(a)] + b
                    if q not in ya and len(q) > 4 and self.X.es(q):
                        k = costo(w, q)
                        if k < c:
                            ya.add(q)
                            out.append((q, k))
        if len(w) >= 7:
            x = w
            for i in range(len(x)):
                for a, b, q in SUELTAS:
                    if x.startswith(a, i):
                        y = x[:i] + b + x[i + len(a):]
                        if y not in ya and self.conocida(y):
                            ya.add(y)
                            out.append((y, q))
        self.cache[w] = out
        return out

    def del_texto(self, doc):
        """Las palabras que el texto repite y no están en ningún diccionario: «respondiente», en un libro de conducta."""
        self.propias = [(w, 2.4 + .3 * math.log2(q)) for w, q in doc.items() if q >= 5 and len(w) >= 6 and w.isalpha() and w not in self.X.z and not self.P.conocida(w)][:400]

    def mejor(self, w, doc, n=1):
        """(palabra, ventaja, costo, ventaja sobre la segunda) de la que más probablemente dice ahí, o None. doc: cuántas veces usa el texto cada palabra."""
        x = w.lower()
        z = self.X.z
        pr = self.rara(x)
        propia = .6 * min(z.get(x, 0), 4) + 1.5 * math.log2(max(1, n)) + (1.0 if pr >= 25 else .3 if pr >= 5 else -1.0)
        can = self.candidatas(x)
        if len(x) >= 6:
            ya = {y for y, _ in can}
            can = can + [(y, k) for y, _ in self.propias if y != x and y not in ya and abs(len(y) - len(x)) <= 2 for k in [costo(x, y, 1.2)] if k < 1.2]
        pts = sorted(((z.get(y, 2.2) + 1.1 * math.log2(1 + min(40, doc.get(y, 0))) - 5 * k, y, k) for y, k in can if y != x), reverse=True)
        if not pts:
            return None
        s, y, k = pts[0]
        raiz = lambda t: t.translate(ACENTOS)
        otra = next((p for p in pts[1:] if raiz(p[1]) != raiz(y)), None)
        return y, s - propia, k, (s - otra[0]) if otra else 9.0

    def sirve(self, w, b, n=1):
        """¿Se cambia «w» por lo que dijo «mejor»? Cuanto más corta la palabra, más parecida tiene que ser y más clara la ventaja."""
        if not b:
            return False
        (y, gana, k, otra), x = b, w.lower()
        largo, u, v = len(x), x.translate(ACENTOS), y.translate(ACENTOS)
        if k <= .07:                                             # solo la tilde
            return n <= 3 and gana > 0 and self.X.z.get(y, 0) >= max(2.6, self.X.z.get(x, 0) + .7)
        if v == u + 'e' and u.endswith('ment') and largo > 7:
            return True                                          # «eficazment»
        if NO_TOCAR.match(x) or u[1:] == v and self.tri['^' + u[:2]] >= 5:
            return False                                         # «apsicológico», «relevación»: no le sobra la primera letra
        if largo >= 6 and v[-len(u):] != u and v[1:] != u and any(self.X.z.get(p + x, 0) >= 3 for p in MITADES):
            return False                                         # «pecíficas»: lo que falta de «específicas» está en el renglón de arriba
        if u.startswith(v) or v.startswith(u) or len(u) == len(v) and u[:-1] == v[:-1] and u[-1] in 'aeo' and v[-1] in 'aeo':
            return False                                         # «supervivencial», «vivenció», «dirigó»: otra forma de la palabra, no un error de lectura
        if largo < 4 or n > 2 and k > .3:
            return False
        if largo <= 5:
            return k <= .35 and gana >= 3.5 and otra >= 2 or largo == 5 and k <= .5 and gana >= 6 and otra >= 3
        tope = .55 if largo == 6 else .65 if largo == 7 else .8 if largo < 10 else 1.1
        final = x[:-2] == y[:len(x) - 2] and len(x) == len(y)    # cambia solo el final: puede ser otra forma de la misma palabra
        una = len(u) == len(v) + 1 and any(u[:i] + u[i + 1:] == v for i in range(len(u))) or len(v) == len(u) + 1 and any(v[:i] + v[i + 1:] == u for i in range(len(v))) or len(u) == len(v) and k <= .65 and sum(a != b for a, b in zip(u, v)) == 1
        if largo >= 9 and una and n == 1 and otra >= 1.5 and self.X.z.get(y, 0) >= 2.8 and gana > -3 and (x[-3:] == y[-3:] or self.rara(x) < 5):
            return True                                          # una palabra larga, con una letra de más o de menos: «lamentción», «modificanciones»
        return k <= tope and gana >= (1.5 if k <= .5 else 2.5) and otra >= (1.0 if not final else 2.0)

    def contar(self, textos):
        return collections.Counter(m.group().lower() for t in textos for m in TOKEN.finditer(t))

    def parrafo(self, t, doc, cursivas=(), cambios=None):
        """El párrafo con sus palabras arregladas; en «cambios» quedan (antes, después, contexto)."""
        ws = t.split(' ')
        nucleos = [re.fullmatch(rf'([^{LETRA}0-9]*)([{LETRA}]+)([^{LETRA}0-9]*)', w) for w in ws]
        sabe = lambda w: self.conocida(w.lower()) or self.P.conocida(w) or w in self.X.nombres
        mal = [bool(m) and len(m[2]) > 2 and not sabe(m[2]) for m in nucleos]
        anota = lambda k, a, b: cambios is not None and cambios.append((a, b, ' '.join(ws[max(0, k - 4):k + 5])[:140]))
        out, k = [], 0
        while k < len(ws):
            w, m = ws[k], nucleos[k]
            out.append(w)
            k += 1
            if not m:                                            # «que-eparecían»: una mota en el espacio
                a = re.fullmatch(rf'(que|del|los|las|por|una|con)-([a-záéíóúñ]{{5,}})([^{LETRA}0-9]*)', w)
                if a and not self.conocida(a[2]) and not self.conocida(a[1] + a[2]):
                    b = self.mejor(a[2], doc, 1)
                    if self.sirve(a[2], b, 1):
                        anota(k - 1, w, a[1] + ' ' + b[0])
                        out[-1] = a[1] + ' ' + b[0] + a[3]
                continue
            if not mal[k - 1]:
                continue
            j, x = k - 1, m[2]
            if x.isupper() and len(x) >= 7 and doc[x.lower()] <= 2 and sum(mal[q] for q in range(max(0, j - 3), min(len(ws), j + 4)) if q != j) < 1:      # «ENFERMEDAD ARTICULAR DECENERATIVA»
                llano = lambda s: s.translate(ACENTOS)
                esta = lambda s: bool(self.X.esq.get(s)) or self.conocida(s)
                u = llano(x.lower())
                if not esta(u):                                  # una letra que en mayúscula se confunde con otra
                    can = {u[:i] + b_ + u[i + 1:]: i for i, ch in enumerate(u) for p_ in MAYUS for a_, b_ in (p_, p_[::-1]) if ch == a_ for s in [u[:i] + b_ + u[i + 1:]] if esta(s)}
                    if len(can) > 1:
                        v = sorted(can, key=lambda s: -self.X.z.get(self.X.esq.get(s, s), 0))
                        can = {v[0]: can[v[0]]} if self.X.z.get(self.X.esq.get(v[0], v[0]), 0) > self.X.z.get(self.X.esq.get(v[1], v[1]), 0) + 1.5 else {}
                    for s, i in can.items():
                        y = x[:i] + s[i].upper() + x[i + 1:]
                        anota(j, x, y)
                        out[-1] = m[1] + y + m[3]
                continue
            if x.isupper() or not x[1:].islower() or x in cursivas or x.lower() in consenso.ABREV or x.lower() in consenso.FRAGMENTOS:
                continue
            antes, luego = ws[j - 1] if j else '', ws[j + 1] if j + 1 < len(ws) else ''
            if m[3][:1] == '.' and re.match(r'^[a-záéíóúñ0-9(,;]', luego) or sum(mal[q] for q in range(max(0, j - 4), min(len(ws), j + 5)) if q != j) >= 2:
                continue                                         # una abreviatura, o un pedazo en otro idioma
            a, z = nucleos[j - 1] if j else None, nucleos[j + 1] if j + 1 < len(ws) else None
            junta = None
            suelta = self.sirve(x, self.mejor(x, doc, doc[x.lower()]), doc[x.lower()])
            if x.islower() and not m[1] and a and not a[3] and len(out) > 1 and out[-2] == antes and len(a[2]) > 1:      # «en fermo», «medici na»
                y = a[2] + x
                if self.X.es(y.lower()) and len(y) >= 5 and not (a[2].lower() in ('no', 'si', 'un', 'al', 'lo', 'se')) and (a[2].lower() not in consenso.CORTAS_SP or not suelta and self.X.z.get(y.lower(), 0) >= 3.2):
                    junta = (-1, y)
            if not junta and z and not m[3] and not z[1] and z[2].islower() and len(x) > 1:
                y = x + z[2]
                if self.X.es(y.lower()) and len(y) >= 5 and z[2].lower() not in consenso.CORTAS_SP and not (len(z[2]) > 3 and sabe(z[2])):
                    junta = (1, y)
            if junta:
                if junta[0] < 0:
                    anota(j, antes + ' ' + w, junta[1])
                    out[-2:] = [a[1] + junta[1] + m[3]]
                else:
                    anota(j, w + ' ' + luego, junta[1])
                    out[-1] = m[1] + junta[1] + z[3]
                    k += 1
                continue
            if x[:1].isupper() and j and not re.search(r'[.:!?…][)»”"]*$', antes):
                continue                                         # un nombre propio
            if w.endswith('-') or antes.endswith('-') or a and not a[3] and len(a[2]) <= 3 and a[2].lower() not in consenso.CORTAS_SP and not a[2].isdigit() and not sabe(a[2]):
                continue                                         # un pedazo de palabra: «In uficiencia»
            n = doc[x.lower()]
            b = self.mejor(x, doc, n)
            if self.sirve(x, b, n) and not (x[:1].isupper() and (b[2] > .5 or b[1] < 3)):
                y = self.X._forma(x, b[0])
                anota(j, x, y)
                out[-1] = m[1] + y + m[3]
        return ' '.join(out)

    def faltan(self, t, doc, cursivas=()):
        """Las palabras en minúscula que siguen sin existir y que el texto usa una o dos veces: hay que mirarlas en la hoja."""
        ws, out = t.split(' '), []
        for k, w in enumerate(ws):
            if w == 'e' and k and k + 1 < len(ws) and ws[k + 1] in ('la', 'las', 'los', 'el', 'un', 'una', 'su', 'sus', 'este', 'esta', 'estos', 'estas', 'que', 'lo'):
                out.append('e')                                  # «los órdenes jerárquicos e las letras»: «de», o «a»
            m = re.fullmatch(rf'[^{LETRA}0-9]*([{LETRA}]{{3,}})([^{LETRA}0-9]*)', w)
            if not m:
                continue
            x = m[1]
            if x in cursivas or x[1:] != x[1:].lower() or doc[x.lower()] > 2 or self.conocida(x.lower()) or self.P.conocida(x) or x in self.X.nombres or x.lower() in consenso.ABREV:
                continue
            if x[:1].isupper() and not (k == 0 or re.search(r'[.:!?…][)»”"]*$', ws[k - 1])) or x[:1].isupper() and x.capitalize() in self.X.nombres:
                continue                                         # un nombre propio
            if m[2][:1] == '.' and k + 1 < len(ws) and re.match(r'^[a-záéíóúñ0-9(,;]', ws[k + 1]):
                continue                                         # una abreviatura
            out.append(x)
        return out

    def frases(self, t, cursivas=(), flechas=0):
        """Los signos y los espacios que se leyeron mal y que la frase deja ver: «un sobreesfuerzo, El ascenso», «modo alguno Al contrario», «por sus con secuencias»,
        «Loinaz, 1. (2011)», «$ 12», «inicial > para ampliarse», «la mutación de ¡os preexistentes»."""
        es, z = self.X.es, self.X.z
        v = t.split(' ')
        pela = lambda w: re.sub(r'^[^\w]+|[^\w]+$', '', w)
        v[0] = re.sub(r'^\$(\d{1,3})\.$', r'§ \1.', v[0])
        if len(v) > 2 and v[0] in ('$', '8', '$$') and re.fullmatch(r'\d{1,3}\.', v[1]) and re.match(r'^[«“"(]?[A-ZÁÉÍÓÚÑ]', v[2]) and v[0] != '8':
            v[0] = '§'
        k = 1
        while k < len(v):                                        # una mota o una flecha entre dos palabras
            a, b = pela(v[k - 1]), pela(v[k + 1]) if k + 1 < len(v) else ''
            if flechas and v[k] in ('>', '→'):                   # un diccionario que remite a otras entradas: «la → delegación»
                v[k] = '→'
            elif re.fullmatch(r'[><~^_=\\→←•·]{1,2}', v[k]) and re.fullmatch(r'[a-záéíóúñ]+', a) and re.fullmatch(r'[a-záéíóúñ]+', b) and v[k - 1].endswith(a) and v[k + 1].startswith(b) and es(a) and es(b) and (
                    a in consenso.CORTAS_SP or b in consenso.CORTAS_SP and v[k] not in ('→', '←')):
                del v[k]
                continue
            k += 1
        for k, w in enumerate(v):
            if w == '$' and k + 1 < len(v) and re.fullmatch(r'\d{1,3}[.,;)\]]*', v[k + 1]) and re.search(r'(?:^|[\[(])(?:cap\.?|caps\.?|ver|véase|cf\.|parágrafo|parte|[IVXLC]+,|\d+,)$', v[k - 1] if k else '', re.I) and not re.search(r'pesos|dólares|U\$S', t):
                v[k] = '§'
            m = re.fullmatch(r'([«“"(]*)¡([a-záéíóúñ]+)([^\w!]*)', w)
            if m and '!' not in ' '.join(v[k:k + 16]) and es('l' + m[2]) and (m[2] in ('a', 'as', 'os', 'o', 'e', 'es') or not es(m[2])):
                v[k] = m[1] + 'l' + m[2] + m[3]                  # «¡os preexistentes»
            if w == '1.' and k and re.fullmatch(r'[*(]*[A-ZÁÉÍÓÚÑ][\w’\'-]+,', v[k - 1]) and k + 1 < len(v) and re.match(r'^(?:\((?:19|20)\d\d|y|e|&|[A-Z]\.)', v[k + 1]):
                v[k] = 'I.'                                      # «Loinaz, 1. (2011)»
            m = re.fullmatch(r'(\d)6', w)
            if m and k > 1 and k + 1 < len(v) and re.fullmatch(r'\d+,', v[k - 1]) and re.fullmatch(r'\d+,', v[k - 2]) and re.fullmatch(r'\d+[.,;)]*', v[k + 1]):
                a, b, c_, d = int(v[k - 2][:-1]), int(v[k - 1][:-1]), int(m[1]), int(re.match(r'\d+', v[k + 1])[0])
                if a - b == b - c_ == c_ - d != 0:
                    v[k] = m[1] + ' ó'                           # «con 15, 10, 56 0 según corresponda»
            if w in ('QUE', 'QUÉ', 'DE', 'EN', 'POR', 'CON', 'PARA', 'DEL', 'AL', 'LOS', 'LAS') and k and k + 1 < len(v) and re.search(r'[a-záéíóúñ][,;)”"]?$', v[k - 1]) and re.match(r'^[«“"(]?[a-záéíóúñ]', v[k + 1]) and not any(
                    re.sub(r'[\W\d_]', '', x).isupper() and len(re.sub(r'[\W\d_]', '', x)) > 1 for x in v[max(0, k - 3):k] + v[k + 1:k + 4]):
                v[k] = 'que' if w == 'QUÉ' else w.lower()
            if w == 'si' and k and k + 1 < len(v) and re.match(r'mism[oa]s?\b', v[k + 1]) and pela(v[k - 1]).lower() in ('de', 'a', 'para', 'por', 'en', 'hacia', 'sobre', 'entre', 'contra', 'tras', 'ante', 'sin', 'desde', 'con') and not re.search(r'[.,;:]$', v[k - 1]):
                v[k] = 'sí'                                      # «responsabilidad de si mismo»
            if w in ('TA', 'TAS') and k and v[k - 1] in ('DE', 'EN', 'A', 'POR', 'CON', 'Y', 'PARA', 'TODA', 'SOBRE', 'QUE', 'ES') and k + 1 < len(v) and re.match(r'^[A-ZÁÉÍÓÚÑ]{4,}', v[k + 1]) and (es(pela(v[k + 1]).lower()) or self.X.esq.get(pela(v[k + 1]).lower().translate(ACENTOS))):
                v[k] = 'L' + w[1:]                               # «CARACTERÍSTICAS DE TA ORGANIZACIÓN»
            if k and re.match(r'^¿[a-záéíóúñ]', w) and re.search(r'[a-záéíóúñ]\.$', v[k - 1]) and es(pela(v[k - 1]).lower()) and pela(v[k - 1]).lower() not in consenso.ABREV:
                v[k - 1] = v[k - 1][:-1] + ','                   # «los que allí se encuentran. ¿han sido capacitados?»
            if 'ü' in w and re.fullmatch(r'[(\[]?[ivxlcü]{1,7}[.,;:)\]-]*', w):
                v[k] = w.replace('ü', 'ii')                      # «pág. xüi»
            if re.search(r'[?!][-–_]$', w) and k + 1 == len(v):
                v[k] = w[:-1]
            if w == 'alas' and k and pela(v[k - 1]).lower() in ('cuanto', 'respecto', 'debido', 'frente', 'gracias', 'junto', 'acerca', 'relación', 'acceso', 'referencia', 'contrario', 'todas', 'así', 'conforme'):
                v[k] = 'a las'
        for k in range(len(v) - 3, -1, -1):                      # «uervoseabatesobreel ninoocurre cuervo se abate sobre el niño»: el mismo renglón, dos veces
            w = pela(v[k]).lower().translate(ACENTOS)
            if len(w) >= 13 and w.isalpha() and not es(pela(v[k]).lower()) and not self.conocida(pela(v[k]).lower()):
                otras = [pela(x).lower().translate(ACENTOS).replace('ñ', 'n') for x in v[k + 1:k + 14]]
                sigue, w = ''.join(otras), w.replace('ñ', 'n')
                if (w in sigue or w[1:] in sigue or w[:-1] in sigue) and not any(w[1:-1] in x for x in otras):      # «Knödelargumenten», dos veces en la misma nota, no
                    del v[k]
                    s = pela(v[k]).lower().translate(ACENTOS).replace('ñ', 'n') if k < len(v) else ''
                    if len(s) >= 9 and s.isalpha() and not self.conocida(pela(v[k]).lower()) and s in ''.join(otras[1:]) and not any(s in x for x in otras[1:]):
                        del v[k]
        k = 1
        while k + 1 < len(v):                                    # «reforzada por sus con secuencias»
            a, b, n = v[k - 1].lower().strip('«“"(¿¡'), v[k], re.fullmatch(r'([a-záéíóúñ]{4,})([^\w]*)', v[k + 1])
            if b in PEDAZO and n and a in DETERMINAN:
                j = b + n[1]
                if es(j) and z.get(j, 0) >= 2.6 and (b != 'en' or z.get(j, 0) > z.get(n[1], 0) + .5 or not es(n[1])) and not (a in ('dicho', 'dicha', 'aquel', 'aquella') and b == 'con'):
                    v[k:k + 2] = [j + n[2]]
                    continue
            k += 1
        menudas(v, es, lambda w: es(w) or self.conocida(w))
        if len(v) < 12:
            return ' '.join(v)
        mucha = sum(pela(w) in cursivas for w in v) > .7 * len(v)
        cita = lambda k: bool(re.search(r'(?:\b(?:1[89]|20)\d\d\b|\bpp?\.|págs?\.|\bvol|\bEd\.|Paidós|Editorial|Buenos Aires|\bMadrid\b|Barcelona|México)', ' '.join(v[max(0, k - 9):k + 10])))
        desde = 0                                                # dónde empieza la oración
        for k in range(1, len(v) - 1):
            p, w, s = v[k - 1], v[k], v[k + 1]
            if re.search(r'[.:;?!…]["”»\')\]]*$', p):
                desde = k
            if w not in EMPIEZAN and not (w in ('Mientras,', 'Entonces,', 'Además,', 'Así,', 'Ahora,', 'También,', 'Luego,', 'Después,', 'Aquí,') and p.endswith(',')) or not re.match(r'^[«“"(]*[a-záéíóúñ]', s) or w == 'A' and pela(s) not in DE_A or w == 'Y' and not es(pela(s)):
                continue
            m = re.fullmatch(rf'([«“"(¿¡‘]*)([a-záéíóúñ]{{2,}})([»”"’)\]]*[{chr(0xE000)}-{chr(0xE0FF)}]*)(,?)', p)
            if not m or not (es(m[2]) or m[4] and (len(m[2]) >= 9 or self.conocida(m[2]))) or m[2] in consenso.CORTAS_SP or not mucha and pela(w) in cursivas and (m[4] == '' or m[2] in cursivas):
                continue
            if m[4]:                                             # una coma y después mayúscula: era un punto
                if not cita(k) and k - desde >= 3:
                    v[k - 1] = p[:-1] + '.'
                    desde = k
            elif w not in ('A', 'Y', 'De') and len(m[2]) > 3 and m[2] not in NO_CIERRAN and k - desde >= 5 and len(v) - k >= 5 and not cita(k) and es(pela(s)) and not any(x[:1].isupper() for x in (pela(q) for q in v[k + 1:k + 3])):
                v[k - 1] = p + '.'                               # no hay nada: el punto no se vio
                desde = k
        return ' '.join(v)

    def acronimos(self, textos):
        """{como se leyó: como va} de las siglas: «ET» una sola vez en un texto que dice «EI» todo el tiempo; «CATA», donde siempre va «CAT-A»."""
        n = collections.Counter(m.group() for t in textos for m in re.finditer(r'(?<![\w-])[A-Z][A-Z0-9]{1,3}(?:-[A-Z])?(?![\w-])', t))
        out = {}
        if len(n) > 120 or sum(len(x) == 2 for x in n) > 40:     # un atlas, con cientos de rótulos
            n = {x: q for x, q in n.items() if x in ('EI', 'EC', 'RI', 'RC', 'ET', 'EL') or '-' in x}
            n = collections.Counter(n)
        for a, k in n.items():
            g = [x for x, q in n.items() if '-' in x and x.replace('-', '') == a and q >= 4 and q >= 4 * k]
            if g:
                out[a] = g[0]                                    # «CATA», donde siempre va «CAT-A»
                continue
            if k > 3 or '-' in a or a.isdigit() or self.X.es(a.lower()) or a in self.X.nombres:
                continue
            b = [x for x, q in n.items() if q >= 6 and q >= 8 * k and len(x) == len(a) and sum(u != v for u, v in zip(x, a)) == 1 and any({u, v} <= g for u, v in zip(x, a) if u != v for g in IGUALES)]
            b = [x for x in b if not self.X.es(x.lower()) and (len(a) > 2 or x in ('EI', 'EC', 'RI', 'RC') and n['EC'] + n['EI'] >= 8)]
            if len(b) == 1 and not re.fullmatch(r'[IVXLC]+', a) and not re.fullmatch(r'[IVXLC]+', b[0]):
                out[a] = b[0]
        if n['EC'] + n['RI'] + n['RC'] + n['EI'] >= 5 and n['RC'] and n['EC']:      # condicionamiento: «El» por «EI», el estímulo incondicionado
            out['El'] = 'EI'
            if n['ET'] <= 2:
                out['ET'] = 'EI'
        return out

    def siglas(self, t, cambios):
        if not cambios:
            return t
        v = t.split(' ')
        for k, w in enumerate(v):
            m = re.fullmatch(r'([^\w]*)([A-Z][A-Za-z0-9]{1,3})([^\w]*)', w)
            if not m or m[2] not in cambios:
                continue
            if m[2] == 'El':
                a, s = v[k - 1].lower() if k else '', v[k + 1] if k + 1 < len(v) else ''
                if not (a in ('el', 'un', 'del', 'al', 'este', 'cada', 'otro', 'y', 'con', 'como', '+') and w != v[0] and not re.match(r'^[«“"]?[a-záéíóúñ]', s) or m[3] or s.startswith('(') or re.match(r'^(?:es|ya|deja|fue|era|se|está|no|provoca|elicita|produce|sigue|debe|puede|aparece|ocurre)\b', s) and not a):
                    continue
            v[k] = m[1] + cambios[m[2]] + m[3]
        return ' '.join(v)

    def propios(self, t, doc, mayus, cursivas=(), cambios=None):
        """Los nombres propios: uno que no existe y aparece una vez, casi igual a otro que el texto repite («Winnicot»), o a uno muy conocido («Amérüca»)."""
        v, pela = t.split(' '), lambda w: re.sub(r'^[^\w]+|[^\w]+$', '', w)
        for k, w in enumerate(v):
            m = re.fullmatch(rf'([^{LETRA}0-9]*)([A-ZÁÉÍÓÚÑ][a-zà-ÿ]{{3,}})([^{LETRA}0-9]*)', w)
            if not m or doc[m[2].lower()] > 1 or m[2] in self.X.nombres or self.P.conocida(m[2]) or self.conocida(m[2].lower()):
                continue
            x = m[2]
            if 'ü' in x and not re.search('[gG]ü', x):           # «Amérüca»
                y = next((y for y in (x.replace('ü', 'i'), x.replace('ü', 'u')) if self.X.es(y.lower()) or self.X.z.get(y.lower(), 0) > 4.3), None)
                if y:
                    v[k] = m[1] + y + m[3]
                    continue
            if len(x) < 6:
                continue
            cerca = [pela(w) for w in v[max(0, k - 3):k] + v[k + 1:k + 4]]
            if sum(len(w) > 3 and w.isalpha() and not self.X.es(w.lower()) and not self.P.conocida(w) and w not in self.X.nombres for w in cerca) >= 1:
                continue                                         # un título en otro idioma: «Institut de Ciencies de l'Educació»
            b = self.mejor(x.lower(), doc, 1)                    # un rótulo con mayúscula: «Fasciculo», «Maxllar»
            if self.sirve(x.lower(), b, 1) and b[2] <= .5 and b[1] >= 4 and b[3] >= 2 and self.X.z.get(b[0], 0) >= 2.6 and b[0].capitalize() not in mayus:
                v[k] = m[1] + b[0].capitalize() + m[3]
                continue
            firme = lambda y: y in self.X.nombres or self.P.conocida(y) or self.conocida(y.lower()) or mayus[y] >= 6
            can = [(costo(x.lower(), y.lower()), y) for y in mayus if abs(len(y) - len(x)) <= 2 and y != x and (y[0] == x[0] or costo(x[0], y[0]) < .5) and firme(y)]
            can = sorted((q, y) for q, y in can if q <= (.3 if len(x) == 6 else .6))
            if can and (len(can) == 1 or can[1][0] > can[0][0] + .15) and (mayus[can[0][1]] >= 3 or mayus[can[0][1]] >= 1 and self.X.z.get(can[0][1].lower(), 0) >= 4):
                v[k] = m[1] + can[0][1] + m[3]
                if cambios is not None:
                    cambios.append((x, can[0][1], ' '.join(v[max(0, k - 4):k + 5])))
        return ' '.join(v)
