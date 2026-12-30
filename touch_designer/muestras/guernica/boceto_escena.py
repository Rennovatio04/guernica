"""Boceto de la escena de Guernica con la logica de Argel: la persona es la mujer de la lampara y su gesto puebla el cuarto.
Usa el pincel de boceto_grupo_pintado.py sin modificarlo. La escena se pinta dos veces con los mismos trazos, alumbrada y a oscuras,
y la luz de la lampara (rectas) decide cual se ve: por eso corta los cuerpos sin respetar su contorno.
Como en Las Meninas, el lugar de quien mira pertenece al cuadro: quieta, la persona esta en el espejo y todos la miran; al moverse sale del espejo y vive en la escena.
Uso: .venv/bin/python touch_designer/muestras/guernica/boceto_escena.py  ->  escena_1_espejo, escena_2_entra, escena_3_vive"""
import sys, cv2, numpy as np
from pathlib import Path
AQUI = Path(__file__).resolve().parent; sys.path.insert(0, str(AQUI.parent))
import boceto_grupo_pintado as B
W, H, v2, curva, abierta = B.W, B.H, B.v2, B.curva, B.abierta
g_ = lambda v, a=0: np.array([v + 3 + a, v, v - 4 - a], 'float32')                      # BGR: oscuros al azul, claros a la crema
NEGRO, HUMO, PLOMO, MEDIO, PLATA, CREMA = np.array([26, 20, 17], 'float32'), g_(52, 3), g_(88, 2), g_(128), g_(172, -4), np.array([205, 220, 228], 'float32')
BL = np.array([224, 236, 241], 'float32'); lum = lambda c: float(np.dot(c, (.114, .587, .299)))

class Gris(B.Pintura):
    oscuro = False
    def _t(s, c):
        if c is None or not s.oscuro: return c
        x = 17 + lum(c) * .20; return np.array([x + 8, x + 2, x - 1], 'float32')
    def plano(s, P, col, ang=0., g=8, dib=None, dc=NEGRO, paso=26, seco=.12, dentro=None, fig=0, luz=None, trans=None):
        return super().plano(P, s._t(col), ang, g, dib, dc, paso, seco, dentro, fig, s._t(luz), s._t(trans))
    def linea(s, P, g=8, col=NEGRO, dentro=None, seco=.5, duda=0.):
        if s.oscuro: col = np.array([158, 164, 166], 'float32') if lum(col) < 70 else np.array([70, 62, 58], 'float32'); g = g * .62
        super().linea(P, g, col, dentro, seco, duda)

def en(cx, cy, k=1., rot=0., esp=1): return B.marco((cx, cy), k, rot, esp)
def pts(q, P): return [(*q(*p[:2]), 1) if len(p) > 2 else tuple(q(*p)) for p in P]
def miembro(L, A, C, D, ra, rc, rd, c1, c2, g=9):
    """Brazo o pierna en dos cuñas: hombro A, codo C, muñeca D."""
    for a, b, r0, r1, c in ((A, C, ra, rc, c1), (C, D, rc, rd, c2)):
        a, b = v2(*a), v2(*b); d = (b - a) / np.linalg.norm(b - a); n = v2(-d[1], d[0]); m = a + (b - a) * .38
        L.plano(curva([(*(a + n * r0), 1), m + n * (r0 * .75 + r1 * .5), (*(b + n * r1), 1), (*(b - n * r1), 1), (*(a - n * r0), 1)]), c, np.arctan2(d[1], d[0]), g)
def mano(L, c, rumbo, r, abre=1., col=CREMA, lado=1, g=6):
    """Mano grande: palma y cinco dedos como cuñas. abre 0 = cerrada."""
    c = v2(*c); d = v2(np.cos(rumbo), np.sin(rumbo)); n = v2(-d[1], d[0]) * lado; q = lambda x, y: c + d * x * r + n * y * r
    for k, (y, a, l) in enumerate(((-.50, -.34, 1.0), (-.17, -.10, 1.18), (.17, .12, 1.12), (.48, .36, .92))):
        a *= .35 + abre; l *= .35 + .65 * abre; b0 = q(.55, y); f = d * np.cos(a) + n * np.sin(a); m = v2(-f[1], f[0]); p = b0 + f * l * r
        L.plano(curva([(*(b0 + m * .17 * r), 1), p + m * .13 * r, p + f * .14 * r, p - m * .13 * r, (*(b0 - m * .17 * r), 1)]), col, a, g, seco=.05)
        L.linea([p + m * .07 * r - f * .05 * r, p + f * .07 * r, p - m * .07 * r - f * .05 * r], g * .5)
    L.plano(curva([(*q(-.35, -.42), 1), q(.3, -.68), q(.72, -.5), q(.75, .5), q(.3, .62), (*q(-.35, .4), 1)]), col, rumbo, g, seco=.05)
    t = d * .55 - n * .83; m = v2(-t[1], t[0]); b0 = q(.1, -.5); p = b0 + t * r * (.4 + .45 * abre)
    L.plano(curva([(*(b0 + m * .2 * r), 1), p + m * .13 * r, p + t * .13 * r, p - m * .13 * r, (*(b0 - m * .2 * r), 1)]), col, rumbo, g, seco=.05)
    L.linea([q(.1, -.3), q(.35, .1), q(.2, .4)], g * .6); L.linea([q(.5, -.35), q(.45, .3)], g * .5)
MIRAN = False          # True: todos miran a quien esta enfrente
def ojo(L, x, y, t, giro=0., g=6, mira=0., abre=1.):
    if MIRAN: mira, abre = 0., 1.
    p = lambda a, b: (x + t * (a * np.cos(giro) - b * np.sin(giro)), y + t * (a * np.sin(giro) + b * np.cos(giro)))
    m = L.plano(curva([(*p(-1.05, .05), 1), p(-.2, -.62 * abre), (*p(1.1, 0), 1), p(.1, .55 * abre)]), BL, 0, g, seco=0.)
    L.plano(curva([p(.36 * np.cos(z) + mira, .40 * np.sin(z)) for z in np.linspace(0, 6.28, 9)[:-1]]), NEGRO, 1, 3, seco=0., dentro=m)
def dientes(L, P, n, alto, g=4):
    P = abierta(P, 10); i = np.linspace(0, len(P) - 1, n + 1).astype(int)
    for a, b in zip(i[:-1], i[1:]): d = P[b] - P[a]; m = v2(-d[1], d[0]) / (np.linalg.norm(d) + 1e-6) * alto; L.plano([P[a], P[b], P[b] + m * .85, P[a] + m], BL, 0, g, seco=0.)

# ------------------------------------------------------------------ el lugar: cuarto y calle a la vez
def lugar(L):
    L.plano([(-20, -20), (1620, -20), (1620, 660), (-20, 660)], HUMO, .05, 0)
    L.plano([(-20, -20), (150, 40), (150, 600), (-20, 720)], PLOMO, 1.5, 7)                     # muro de adentro
    L.plano([(150, 40), (560, 40), (520, 610), (150, 600)], HUMO, .8, 7)
    L.plano([(560, 40), (1130, 40), (1130, 620), (520, 610)], PLOMO, 1.2, 7)
    L.plano([(206, 84), (478, 92), (470, 372), (212, 380)], PLATA, .3, 10); L.plano([(232, 112), (452, 118), (446, 346), (236, 352)], NEGRO, .8, 7)      # el espejo
    L.linea([(262, 300), (330, 150)], 5, PLOMO); L.linea([(300, 318), (350, 214)], 4, PLOMO)
    for x in range(200, 1130, 116): L.plano([(x, -20), (x + 34, -20), (x + 60, 44), (x + 18, 44)], NEGRO, 1.3, 5)      # vigas: es techo...
    L.plano([(1130, 130), (1360, 20), (1620, 120), (1620, 660), (1130, 620)], HUMO, 1.5, 9)            # ...y a la derecha la casa vista desde la calle
    L.plano([(1085, 150), (1360, 0), (1640, 122), (1640, 72), (1360, -50), (1070, 96)], MEDIO, .4, 8, 'rayas', NEGRO, 40)
    L.plano([(-20, 700), (150, 600), (520, 610), (1130, 620), (1620, 660), (1620, 920), (-20, 920)], MEDIO, .1, 8)
    for a, b in (((60, 655), (-20, 830)), ((230, 604), (90, 920)), ((420, 608), (350, 920)), ((620, 612), (640, 920)), ((820, 615), (920, 920)), ((1010, 618), (1200, 920)), ((1200, 626), (1480, 920)), ((1400, 640), (1640, 860))): L.linea([a, b], 4)
    for y in (668, 742, 836): L.linea([(-20, y + 34 if y < 700 else y + 10), (500, y - 4), (1620, y + 26)], 4)

# ------------------------------------------------------------------ la protagonista: la persona ante la camara
def foco(L, x, y):
    # lampara propia: foco desnudo con su cable, cosa de cualquier casa
    L.linea(abierta([(x, y + 14), (x + 26, y + 90), (x - 30, y + 190), (x + 10, y + 300)]), 6)
    L.plano([(x - 15, y - 14), (x + 15, y - 14), (x + 18, y - 52), (x - 18, y - 52)], NEGRO, 0, 5); L.plano(curva([(*(x - 15, y - 52), 1), (x - 38, y - 92), (x - 22, y - 128), (x + 22, y - 128), (x + 38, y - 92), (*(x + 15, y - 52), 1)]), BL, 0, 8, seco=0.); L.linea([(x - 9, y - 56), (x - 12, y - 88), (x, y - 76), (x + 12, y - 88), (x + 9, y - 56)], 4)

def protagonista(L, u, lampara, otra):
    """u: 0 quieta, 1 despierta. lampara / otra: (codo, mano) de cada brazo."""
    hI, hD = (706, 452), (908, 452)
    L.plano(curva([(640, 262), (672, 132), (800, 88), (930, 130), (972, 268), (958, 420), (1000, 520), (900, 500), (700, 500), (612, 528), (652, 410)]), NEGRO, 1.3, 9)      # pelo
    for k in range(5): L.linea(abierta([(652 + k * 9, 210 + k * 14), (640 + k * 12, 340), (664 + k * 8, 470)]), 4, PLATA); L.linea(abierta([(958 - k * 9, 210 + k * 14), (962 - k * 12, 340), (944 - k * 6, 480)]), 4, PLATA)
    L.plano([(690, 640), (930, 640), (1070, 930), (560, 930)], PLOMO, 1.4, 10); L.plano([(690, 640), (810, 640), (790, 930), (560, 930)], CREMA, 1.4, 9, 'rayas', NEGRO, 44)      # falda
    L.plano(curva([(*hI, 1), (760, 420), (806, 440), (*hD, 1), (926, 560), (*(934, 650), 1), (*(684, 650), 1), (690, 560)]), PLATA, 1.3, 10)
    L.plano([hI, (806, 440), (812, 650), (684, 650)], CREMA, 1.5, 7); L.plano([(806, 440), hD, (870, 560)], MEDIO, .6, 7)
    for x in (748, 868): L.linea(abierta([(x - 38, 520), (x - 22, 560), (x + 18, 564), (x + 38, 524)]), 6)
    L.plano([(766, 380), (846, 380), (862, 456), (806, 492), (748, 456)], MEDIO, 1.5, 8)                 # cuello
    # cara: entera en la quietud; al moverse, el perfil se separa del frente
    d = 30 * u
    L.plano(curva([(712, 210), (756, 140), (846, 136), (902, 206), (896, 306), (850, 380), (806, 408), (752, 378), (716, 304)]), PLATA, 1.2, 9)
    L.plano(curva([(*(806, 138), 1), (870, 146), (904, 214), (894, 310), (850, 380), (*(806, 408), 1)]), MEDIO, 1.0, 7)
    if u < .5: L.linea([(806, 214), (782, 298), (812, 306)], 8); ojo(L, 760, 232, 27, 0, 7, .1, .7); ojo(L, 856, 232, 27, 0, 7, -.1, .7); L.linea(abierta([(772, 350), (806, 343), (842, 352)]), 8); L.linea(abierta([(786, 364), (808, 370), (828, 363)]), 5); L.linea(abierta([(728, 200), (758, 186), (790, 198)]), 8); L.linea(abierta([(824, 198), (856, 186), (884, 200)]), 8)
    else:                                                                                                # perfil hacia la escena; los dos ojos del mismo lado
        L.plano([(812, 132), (752, 136), (706, 188), (700, 236), (652 - d * .2, 300), (690, 314), (680, 332), (700, 342), (686, 372), (716, 398), (782, 410), (812, 384)], CREMA, 1.1, 9)
        ojo(L, 742, 226, 27, -.12, 7, -.3); ojo(L, 800, 262, 27, .25, 7, -.3); ojo(L, 868, 220, 20, .1, 5, -.4, .8)
        L.linea(abierta([(712, 200), (742, 178), (780, 190)]), 9); L.linea(abierta([(780, 226), (806, 216), (834, 236)]), 8)
        L.plano([(686, 334), (742, 326), (736, 352), (690, 366)], NEGRO, 0, 5); L.linea([(664, 302), (678, 298)], 7)
    for (h, (c, m), ra, a, b) in ((hD, otra, 38, MEDIO, PLATA), (hI, lampara, 40, CREMA, CREMA)): miembro(L, h, c, m, ra, 28, 19, a, b)
    c, m = v2(*lampara[0]), v2(*lampara[1]); foco(L, *m)
    mano(L, m, np.arctan2(*(m - c)[::-1]), 40, .12, CREMA, 1, 6); a, b = v2(*otra[0]), v2(*otra[1]); mano(L, b, np.arctan2(*(b - a)[::-1]), 44, .35 + .65 * u, PLATA, -1, 6)

# ------------------------------------------------------------------ quienes llegan
def madre(L, p):
    """No grita al cielo: se dobla y tapa al nino con todo el cuerpo."""
    q = en(-330 * (1 - p), 0); P = lambda *a: pts(q, a)
    L.plano(curva(P((60, 800, 1), (40, 620), (96, 450), (232, 372), (352, 430), (392, 560), (350, 640), (380, 790, 1))), HUMO, 1.0, 11)
    L.plano(P((60, 800), (62, 600), (140, 430), (232, 560), (190, 800)), PLOMO, 1.3, 7, 'rayas', NEGRO, 34); L.plano(P((232, 372), (352, 430), (300, 540), (190, 470)), PLATA, .5, 7)
    L.plano(P((190, 800), (232, 600), (350, 640), (392, 800)), CREMA, 1.4, 9)                              # regazo
    L.plano(curva(P((176, 640, 1), (262, 604), (388, 650), (420, 700, 1), (300, 716), (180, 700))), PLATA, .2, 8)      # nino tendido
    L.plano(curva(P((398, 660), (440, 640), (482, 668), (484, 716), (446, 742), (402, 722))), CREMA, 0, 8); L.linea(P((428, 690), (446, 698), (440, 676)), 5); L.linea(abierta(P((454, 676), (464, 684), (474, 678))), 5); L.linea(abierta(P((420, 723), (436, 715), (450, 721))), 5); L.linea(abierta(P((416, 668), (426, 674), (436, 666))), 5)
    miembro(L, q(300, 690), q(330, 770), q(322, 836), 20, 14, 10, PLATA, PLATA, 7); mano(L, q(322, 840), 1.6, 22, .6, PLATA, 1, 4)
    L.plano(curva(P((292, 420, 1), (372, 396), (446, 436), (472, 520), (440, 566, 1), (424, 552, 1), (420, 590, 1), (386, 596, 1), (380, 622, 1), (340, 606), (300, 540))), CREMA, 1.0, 9)      # cabeza doblada
    L.plano(curva(P((280, 430, 1), (330, 368), (424, 384), (462, 452, 1), (380, 432), (330, 500), (306, 600), (270, 560))), NEGRO, .6, 8)
    for k in range(4): L.linea(abierta(P((330 + k * 22, 388 + k * 4), (300 + k * 10, 450), (292 + k * 5, 556))), 4, PLATA)
    ojo(L, *q(420, 500), 23, .9, 6, .3); ojo(L, *q(374, 520), 21, 1.2, 6, .3); L.plano(P((420, 590), (384, 580), (366, 604), (384, 620)), NEGRO, 0, 5); L.linea(P((398, 536), (392, 566)), 4); L.linea(P((440, 524), (446, 548)), 4)
    miembro(L, q(130, 500), q(120, 700), q(286, 744), 48, 34, 20, PLATA, CREMA, 9); mano(L, q(300, 744), .15, 40, .9, CREMA, 1, 5)

def caballo(L, p):
    """Cae sobre las manos; el cuello baja por la pendiente derecha del triangulo."""
    q = en(46 + 360 * (1 - p), 60 * (1 - p)); P = lambda *a: pts(q, a)
    miembro(L, q(1420, 560), q(1500, 690), q(1440, 830), 62, 34, 22, HUMO, PLOMO); L.plano(P((1410, 822), (1466, 822), (1480, 868), (1390, 868)), NEGRO, 0, 7)
    L.linea(abierta(P((1470, 450), (1560, 470), (1572, 600), (1530, 700))), 16); L.linea(abierta(P((1470, 456), (1580, 500), (1560, 640))), 8, PLATA)
    L.plano(curva(P((1120, 440, 1), (1220, 372), (1330, 420), (1440, 390), (1510, 500), (1480, 620), (1340, 660), (1200, 690, 1), (1110, 600))), PLATA, .2, 11, 'rayas', NEGRO, 30)
    L.plano(P((1220, 372), (1330, 420), (1300, 668), (1200, 690), (1160, 520)), CREMA, 1.3, 8); L.plano(P((1440, 390), (1510, 500), (1480, 620), (1392, 646), (1380, 480)), PLOMO, .8, 8)
    for k in range(4): L.linea(abierta(P((1240 + k * 6, 470 + k * 44), (1276, 456 + k * 46), (1312, 476 + k * 44))), 6)                        # costillas
    L.plano(P((1330, 470), (1352, 560), (1322, 640), (1312, 556)), NEGRO, 1.4, 6)                                         # herida
    miembro(L, q(1230, 640), q(1130, 760), q(1290, 836), 50, 30, 20, CREMA, PLATA); L.plano(P((1280, 812), (1340, 822), (1344, 868), (1272, 862)), NEGRO, 0, 7)
    L.plano(curva(P((1240, 380, 1), (1130, 344), (1030, 420), (990, 530, 1), (1070, 610, 1), (1120, 560), (1180, 600, 1))), CREMA, .9, 10)      # cuello
    L.plano(P((1240, 380), (1130, 420), (1080, 600), (1180, 600)), MEDIO, 1.0, 7)
    for k in range(7): a = q(1226 - k * 34, 366 + k * k * 3.2 - (k > 2) * 4 * k); L.plano([a, a + (-34, 6 + k * 3), a + (-2 - k * 4, -58 + k * 4)], NEGRO, 1, 4)      # crin
    L.plano(P((1040, 440), (1096, 402), (1086, 480)), PLATA, 0, 7); L.plano(P((994, 462), (1022, 398), (1046, 468)), CREMA, 0, 7)
    L.plano(P((994, 470), (1080, 500), (1070, 610), (1000, 672), (950, 742), (904, 748), (890, 712), (926, 640)), CREMA, 1.0, 10)      # craneo
    L.plano(P((1070, 604), (1086, 660), (1030, 760), (976, 806), (950, 786), (984, 716), (1010, 662)), PLATA, 1.0, 9)                  # quijada
    L.plano(P((1052, 622), (1010, 668), (956, 742), (946, 786), (990, 716), (1040, 664)), NEGRO, 1.0, 4)
    dientes(L, P((936, 744), (964, 716), (992, 684)), 4, -20); dientes(L, P((962, 780), (986, 742), (1012, 704)), 4, 18); L.plano(P((1040, 650), (984, 722), (930, 800), (1000, 716)), MEDIO, 1, 5)
    ojo(L, *q(990, 552), 24, 1.0, 6, .1); ojo(L, *q(1036, 560), 20, .7, 6, .1); L.plano(curva(P((908, 706), (924, 690), (934, 704), (918, 724))), NEGRO, 0, 4)

def caida(L, p):
    """La base del triangulo: tendida, la mano abierta hacia quien mira."""
    q = en(0, 230 * (1 - p)); P = lambda *a: pts(q, a)
    L.plano(P((560, 800), (760, 768), (900, 806), (890, 900), (560, 910)), PLATA, .1, 10, 'rayas', NEGRO, 32); L.plano(P((560, 800), (680, 780), (700, 910), (560, 910)), CREMA, 1.2, 8)
    miembro(L, q(870, 850), q(1010, 834), q(1130, 862), 40, 30, 20, CREMA, PLATA); mano(L, q(1146, 864), .05, 50, 1., CREMA, -1, 6)
    L.plano(P((520, 816), (590, 806), (592, 888), (516, 884)), MEDIO, 0, 7)
    L.plano(curva(P((540, 800, 1), (470, 764), (392, 782), (350, 836), (384, 890, 1), (470, 906), (548, 884, 1))), CREMA, .1, 10); L.plano(curva(P((350, 836), (340, 780), (430, 742), (520, 772, 1), (440, 786), (384, 890, 1))), NEGRO, .4, 8)
    ojo(L, *q(434, 822), 21, 1.5, 6, 0, .8); ojo(L, *q(438, 872), 20, 1.7, 6, 0, .8); L.linea(P((452, 846), (490, 838), (492, 856)), 7); L.plano(curva(P((508, 832), (528, 846), (510, 868), (500, 850))), NEGRO, 0, 5)

def ventana(L, p, brazos):
    """La de la casa de enfrente. Sus brazos son los de la persona."""
    m = L.plano([(1290, 150), (1530, 176), (1526, 392), (1286, 372)], NEGRO, 1.3, 10)
    if p > .05:
        dy = 210 * (1 - p); q = en(0, dy); P = lambda *a: pts(q, a)
        z = np.zeros((H, W), 'uint8'); cv2.fillPoly(z, [np.int32([(1180, -20), (1620, -20), (1620, 398), (1180, 366)])], 255); marca = L.i.copy()
        L.plano(P((1356, 330), (1470, 336), (1500, 420), (1330, 420)), PLATA, 1.3, 9)
        for h, (c, w_), k in (((1366, 340), brazos[0], 1), ((1462, 344), brazos[1], -1)): miembro(L, q(*h), q(*c), q(*w_), 24, 17, 12, CREMA, PLATA, 7); a = v2(*w_) - v2(*c); mano(L, q(*w_), np.arctan2(a[1], a[0]), 29, 1., CREMA, k, 4)
        L.plano(P((1392, 300), (1440, 304), (1446, 346), (1384, 342)), MEDIO, 0, 6)
        L.plano(curva(P((1376, 262), (1380, 206), (1420, 184), (1462, 206), (1468, 262), (1430, 316), (1398, 310))), CREMA, 1, 8); L.plano(curva(P((1420, 184, 1), (1466, 196), (1484, 262), (1476, 322, 1), (1454, 262), (1440, 210))), NEGRO, 1, 6)
        ojo(L, *q(1404, 226), 14, -.2, 4); ojo(L, *q(1438, 236), 14, .2, 4); L.linea(P((1420, 236), (1408, 262), (1424, 264)), 5); L.plano(curva(P((1402, 284), (1420, 272), (1436, 286), (1418, 306))), NEGRO, 0, 5)
        L.i = np.where(z[..., None] > 0, L.i, marca)
    L.plano([(1270, 372), (1546, 394), (1548, 420), (1266, 398)], PLATA, 0, 8)

def espejo(i, oscuro):
    """La persona, entera y quieta, en el espejo del fondo."""
    L = Gris(7); L.recorte = True; L.suelto = .5; L.i[:] = MEDIO; protagonista(L, 0., ((640, 600), (742, 640)), ((964, 600), (880, 700))); r = L.fin()[70:690, 502:1110]
    r = cv2.resize(r, (240, 245), interpolation=cv2.INTER_AREA); m = np.zeros((H, W), 'uint8'); cv2.fillPoly(m, [np.int32([(236, 116), (449, 122), (443, 343), (240, 348)])], 255)
    c = i.copy(); c[110:355, 222:462] = r; return np.where(m[..., None] > 0, c, i)

def pinta(oscuro, e, semilla=26):
    global MIRAN
    MIRAN = e['miran']; L = Gris(semilla); L.recorte = True; L.oscuro = oscuro; L.suelto = .5 + 1.2 * e['u']; lugar(L); ventana(L, 1., e['brazos']); madre(L, 1.); caballo(L, 1.)
    if e['dentro']: protagonista(L, e['u'], e['lampara'], e['otra'])
    caida(L, 1.); i = L.fin(); return i if e['dentro'] else espejo(i, oscuro)

ESTADOS = dict(
    escena_1_espejo=dict(u=0., miran=True, dentro=False, brazos=(((1322, 420), (1386, 364)), ((1504, 420), (1440, 368))), luz=[[(236, 116), (449, 122), (443, 343), (240, 348)]]),
    escena_2_entra=dict(u=.6, miran=False, dentro=True, brazos=(((1322, 300), (1300, 214)), ((1504, 310), (1530, 226))), lampara=((588, 430), (556, 300)), otra=((1010, 560), (920, 640)), luz=[[(556, 208), (-60, 560), (-60, 930), (1010, 930)]]),
    escena_3_vive=dict(u=1., miran=False, dentro=True, brazos=(((1300, 250), (1250, 130)), ((1530, 250), (1560, 120))), lampara=((600, 330), (590, 170)), otra=((1010, 380), (1090, 260)), luz=[[(590, 70), (-90, 930), (1620, 930), (1620, 640)]]))
def escena(n):
    e = ESTADOS[n]; c, o = pinta(False, e).astype('float32'), pinta(True, e).astype('float32'); m = np.zeros((H, W), 'uint8')
    for P in e['luz']: cv2.fillPoly(m, [np.int32(np.array(P) * 16)], 255, cv2.LINE_AA, 4)
    if e['dentro']: x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 92 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    m = m[..., None] / 255.; i = np.clip(o * (1 - m) + c * m, 0, 255).astype('uint8'); cv2.imwrite(str(AQUI / f'{n}.png'), i); return i
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: r = list(ex.map(escena, ESTADOS))
    z = np.zeros((14, W, 3), 'uint8'); cv2.imwrite(str(AQUI / 'escena_tres_estados.png'), np.vstack([r[0], z, r[1], z, r[2]]))
