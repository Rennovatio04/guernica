"""Mochilas, ninos, llave y casa como rompecabezas de puntos de vista: pocos planos grandes, cada uno con sentido propio. Cada trozo tiene dos caras: mochila|nino, llave|casa.
El trozo sale de lo pequeno, crece por su cuenta hasta su lugar grande y ahi se voltea. Al final no embona del todo, y los elementos se cambian trozos.
Videos de Focusarte: «de frente y de perfil a la vez» (algunos trozos se quedan mochila); la guerra viene del cielo (caen de arriba); todos apuntan a la madre, a la izquierda.
Fuente: Steinberg (trabar, no dispersar), Zervos 1935 («nada se pierde»). Lo demas es propuesta nuestra."""
import cv2, numpy as np
import prueba_transforma as P
from prueba_transforma import E, Vivo
from boceto_escena import curva, abierta
HU, PL, ME, PA, CR, NE, BL = E.HUMO, E.PLOMO, E.MEDIO, E.PLATA, E.CREMA, E.NEGRO, E.BL
FILO = .03                                                                     # que tan delgado se ve un trozo al voltearse
R = 250; CX, CY = 800, 450                                                       # cada dibujo cabe en un cuadro de 500 puntos
def loc(esp=1): return lambda *a: [(CX + esp * p[0], CY + p[1], *p[2:]) for p in a]
suave = lambda x: (lambda z: z * z * (3 - 2 * z))(np.clip(x, 0, 1))

def mochila(L, a, b, esp=1):
    q = loc(esp)
    L.plano(q((-60, -150), (-74, -226), (-20, -244), (10, -170)), BL, .1, 8, seco=0.); L.plano(q((-8, -160), (24, -238), (84, -214), (60, -140)), a, .4, 8)                       # cuadernos que asoman
    for k in range(3): L.linea(q((-58 + k * 2, -212 + k * 18), (-22, -222 + k * 18)), 4)
    L.linea(abierta(q((-130, -90), (-216, -20), (-206, 110), (-140, 190))), 26, NE); L.linea(abierta(q((-130, -90), (-216, -20), (-206, 110), (-140, 190))), 13, PA)                  # correa suelta
    L.plano(curva(q((-160, 214, 1), (-172, -30), (-104, -166), (96, -172), (170, -40), (164, 214, 1))), a, 1.5, 12); L.plano(q((14, -172), (100, -172), (168, -40), (164, 214), (-24, 214)), b, 1.1, 8)
    L.plano(q((-120, 40), (118, 28), (128, 190), (-126, 196)), b, .1, 11); L.plano(q((-120, 40), (118, 28), (96, 88), (-90, 102)), a, .1, 9)                                           # bolsillo
    L.linea(abierta(q((-128, -40), (-60, -104), (60, -108), (132, -46))), 10)
    for z in np.linspace(.08, .92, 9): x = -128 + 260 * z; y = -44 - 84 * np.sin(z * np.pi) ** .8; L.linea(q((x, y - 11), (x + 3, y + 11)), 5)
    L.plano(q((-14, 84), (16, 82), (18, 128), (-12, 130)), BL, 0, 7, seco=0.)

def nino_oidos(L, a, b, esp=1):
    """Se tapa los oidos. Un ojo apretado, otro abierto."""
    q = loc(esp); u = lambda p: q(p)[0]; an = lambda z: z if esp > 0 else np.pi - z
    L.plano(q((-150, 248), (-112, 104), (110, 104), (156, 248)), b, 1.3, 11, 'rayas', NE, 34)
    L.plano(curva(q((-128, 20), (-140, -120), (-70, -222), (60, -228), (142, -120), (130, 20))), NE, 1.2, 10)
    L.plano(curva(q((-104, -70), (-84, -160), (0, -184), (92, -152), (108, -50), (70, 70), (0, 118), (-72, 70))), a, 1.4, 11)
    L.plano(q((4, -184), (92, -152), (108, -50), (70, 70), (0, 118), (24, 20), (-14, 6), (20, -70)), b, 1.0, 9)                                                                    # la cara partida por el perfil
    L.linea(abierta(q((-76, -58), (-46, -76), (-16, -56))), 11); L.linea(q((-80, -88), (-22, -104)), 9); L.linea(q((-62, -44), (-58, -28)), 6); L.linea(q((-38, -46), (-36, -30)), 6)
    E.ojo(L, *u((60, -62)), 31, .1 * esp, 8, -.4, 1.); L.linea(abierta(q((26, -112), (62, -118), (98, -92))), 9)
    L.plano(curva(q((-34, 62), (0, 44), (36, 60), (22, 86), (-20, 88))), NE, 0, 6)
    for s in (-1, 1): E.miembro(L, u((s * 116, 214)), u((s * 206, 132)), u((s * 150, -2)), 32, 27, 20, PA, a if s < 0 else b, 10); E.mano(L, u((s * 140, -24)), an(-1.57 - s * .32), 62, .3, a if s < 0 else PA, s * esp, 8)

def nino_rodillas(L, a, b, esp=1):
    """Hecho bola: espalda, cabeza metida, un brazo que se abraza."""
    q = loc(esp); u = lambda p: q(p)[0]; an = lambda z: z if esp > 0 else np.pi - z
    L.plano(curva(q((-170, 246, 1), (-222, 60), (-150, -90), (-10, -120), (60, -10), (50, 246, 1))), b, 1.4, 12); L.plano(q((-150, -90), (-60, -30), (-96, 246), (-196, 246), (-216, 60)), HU, 1.3, 8, 'rayas', PL, 36)
    L.plano(curva(q((-90, -120), (-60, -214), (50, -240), (140, -190), (166, -90), (120, 0), (30, 24), (-60, -30))), a, 1.2, 11)
    L.plano(q((-90, -120), (-60, -214), (50, -240), (140, -190), (60, -166), (6, -110), (-20, -30), (-66, -40)), NE, .8, 9)
    L.linea(abierta(q((60, -92), (92, -74), (122, -92))), 12); L.linea(q((66, -132), (128, -124)), 9); L.linea(q((150, -80), (176, -40), (146, -34)), 10); L.linea(abierta(q((90, -14), (112, -26), (134, -16))), 9)
    L.plano(q((10, 246), (30, 90), (150, 0), (222, 60), (190, 246)), PA, 1.2, 12); L.plano(q((150, 0), (222, 60), (190, 246), (130, 246)), b, 1.4, 9)
    E.miembro(L, u((-96, 20)), u((10, 150)), u((138, 110)), 44, 32, 22, a, a, 11); E.mano(L, u((154, 104)), an(-.15), 48, .5, a, esp, 8)

def llave(L):
    q = loc()
    L.plano(q((-26, -72), (26, -72), (24, 236), (-22, 236)), BL, 1.5, 11, seco=0.)
    L.plano(q((22, 104), (118, 100), (118, 142), (84, 144), (84, 158), (22, 160)), BL, .1, 11, seco=0.); L.plano(q((22, 180), (138, 176), (138, 234), (100, 236), (100, 212), (66, 212), (66, 236), (22, 236)), BL, .1, 11, seco=0.); [L.plano(q(*[(r * np.cos(z), -142 + r * np.sin(z)) for r, z in ((92, k * .785), (96, k * .785 + .39), (92, k * .785 + .785), (40, k * .785 + .785), (40, k * .785))]), (BL, PA, BL, CR)[k % 4], k, 9, seco=0.) for k in range(8)]; L.plano(q((4, -72), (26, -72), (24, 236), (4, 236)), PA, 1.5, 5)

def casa(L):
    """La casa que la llave abria: puerta, ventana, escalera. Adentro no hay nadie."""
    q = loc(); L.plano(q((-214, -70), (206, -96), (214, 246), (-206, 246)), CR, 1.4, 12); L.plano(q((60, -88), (206, -96), (214, 246), (80, 246)), ME, 1.4, 9)
    L.plano(q((-214, -70), (-206, -176), (40, -196), (206, -96), (60, -88)), PL, .3, 12, 'rayas', NE, 44); L.plano(q((-232, -58), (-228, -92), (60, -112), (222, -120), (222, -88), (60, -78)), PA, 0, 10)      # azotea
    for x, y in ((-196, -236), (-150, -226), (-96, -244), (24, -240), (70, -210)): L.linea(q((x + 6, y + 70), (x, y + 24), (x - 8, y)), 8)
    L.plano(q((-58, 24), (58, 14), (62, 246), (-60, 246)), NE, 1.5, 10); L.plano(q((-58, 24), (6, 52), (4, 246), (-60, 246)), PA, 1.5, 9); L.plano(curva(q((-20, 130), (-10, 120), (0, 130), (-4, 160), (-16, 160))), NE, 0, 4)
    for x in (-164, 112): L.plano(q((x - 26, -28), (x + 48, -34), (x + 48, 70), (x - 26, 72)), NE, .8, 10); L.linea(q((x + 11, -30), (x + 11, 70)), 7, PA); L.linea(q((x - 24, 20), (x + 46, 18)), 7, PA)
    for k in range(3): L.plano(q((-90 - k * 26, 178 + k * 26), (-58, 178 + k * 26), (-58, 204 + k * 26), (-90 - k * 26, 204 + k * 26)), BL, 0, 7, seco=0.)

def mujer(L):
    """La casa hecha cara: techo = panuelo, ventanas = ojos, la llave queda de nariz. De frente y, por la boca, de perfil hacia la madre."""
    q = loc(); u = lambda p: q(p)[0]
    L.plano(curva(q((-206, 246, 1), (-236, 20), (-210, -150), (-60, -240), (110, -232), (226, -110), (238, 60), (216, 246, 1))), HU, 1.2, 13)
    for a in (((-196, -120), (-60, -206), (120, -196)), ((-170, -96), (-40, -168), (150, -150)), ((150, -190), (206, -80), (214, 60))): L.linea(abierta(q(*a)), 8, PA)
    L.plano(q((-186, -84), (-60, -132), (62, -128), (62, 246), (-120, 246), (-196, 214), (-232, 188), (-204, 168), (-236, 138), (-200, 112), (-214, 40)), CR, 1.4, 12)
    L.plano(q((62, -128), (176, -84), (196, 60), (150, 200), (62, 246)), ME, 1.2, 10)
    E.ojo(L, *u((-128, 8)), 60, .06, 11, -.4); E.ojo(L, *u((128, -8)), 54, -.22, 10, -.4)
    L.linea(abierta(q((-196, -44), (-130, -78), (-70, -50))), 13); L.linea(abierta(q((74, -58), (126, -92), (184, -58))), 13)
    for x, y in ((104, 40), (136, 38), (164, 30)): L.linea(q((x, y), (x - 6, y + 60), (x + 4, y + 118)), 7)
    L.plano(q((-236, 138), (-120, 126), (-78, 160), (-116, 200), (-232, 188), (-190, 168)), NE, 0, 9); E.dientes(L, q((-196, 134), (-150, 130), (-104, 138)), 4, 20)
    for y in (0, 34): L.linea(q((-20, y - 60), (24, y - 64)), 6)

def caballo(L):
    """Moto de reparto y caballo a la vez: faro = ojo, manubrio = orejas, aletas del motor = pelaje. Picasso a Seckler, 1945: el caballo es el pueblo."""
    q = loc(); u = lambda p: q(p)[0]; aro = lambda x, y, r, n=9: curva(q(*[(x + r * np.cos(z), y + r * np.sin(z)) for z in np.linspace(0, 6.283, n)[:-1]]))
    L.plano(q((24, 110), (140, 10), (220, 60), (240, 248), (-70, 248), (-36, 150)), ME, 1.4, 12)
    for f in range(5):
        for k in range(6): x = -20 + k * 42 + f * 5; y = 142 + f * 22 - k * 4; L.linea(q((x, y), (x + 20, y + 5)), 6)                       # pelaje / aletas
    L.linea(abierta(q((-128, -198), (-60, -186), (60, -170), (150, -192), (222, -174))), 30, NE); L.linea(abierta(q((-128, -198), (-60, -186), (60, -170), (150, -192), (222, -174))), 13, PA)
    for a, b in (((-150, -207), (-92, -191)), ((184, -190), (238, -170))): L.linea(q(a, b), 34, NE); L.linea(q(a, b), 19, BL)               # punos
    L.plano(q((40, -178), (58, -246), (92, -180)), CR, 1.2, 9); L.plano(q((98, -176), (136, -236), (140, -160)), PA, 1.2, 9)                 # orejas
    L.plano(q((-20, 26), (-10, 70), (-110, 84), (-196, 118), (-190, 150), (-92, 152), (30, 124), (100, 60)), PA, .2, 11)                      # quijada
    L.plano(q((-204, 0), (-90, -14), (10, 20), (-6, 70), (-110, 84), (-190, 116)), NE, 0, 8)                                                  # grito
    L.plano(q((60, -192), (-30, -160), (-200, -84), (-240, -36), (-206, 6), (-90, -10), (10, 24), (60, 40)), CR, .4, 12); L.plano(q((60, -192), (134, -126), (142, 14), (30, 124), (10, 24), (40, -60)), PL, 1.3, 11)
    L.plano(q((4, 44), (-62, 28), (-168, 50), (-60, 58)), BL, 0, 7, seco=0.)                                                                 # lengua en punta
    E.dientes(L, q((-196, 6), (-140, -4), (-92, -8)), 4, 22); E.dientes(L, q((-104, 84), (-150, 96), (-186, 112)), 3, 20)
    for x, y in ((-214, -42), (-184, -62)): L.plano(q((x - 9, y + 12), (x, y - 12), (x + 11, y + 6)), NE, 0, 4)
    E.ojo(L, *u((-72, -92)), 26, .5, 8, -.3); L.plano(aro(48, -86, 50), PA, 0, 11); L.plano(aro(48, -86, 32), BL, 0, 7, seco=0.); L.plano(aro(42, -84, 13), NE, 0, 3)
    for z in (-2.5, -1.9, -1.2, -.5): L.linea(q((48 + 56 * np.cos(z), -86 + 56 * np.sin(z)), (48 + 78 * np.cos(z), -86 + 78 * np.sin(z))), 7)

def garra(L, x, y, rumbo, t, cols, dedos, esp=1):
    """Mano hecha de cunas: palma partida en luz y sombra, dedos de distinto largo vistos desde lados distintos, lineas de la palma en estrella."""
    d = np.array([np.cos(rumbo), np.sin(rumbo)]); n = np.array([-d[1], d[0]]) * esp; w = lambda *P: loc()(*[tuple(np.array([x, y]) + d * a * t + n * b * t) for a, b in P]); A, B, C = cols
    L.plano(w((-2.3, -.34), (-.3, -.22), (-.3, .3), (-2.4, .5)), B, rumbo, 9); L.plano(w((-2.3, -.34), (-.3, -.22), (-1.5, .16)), C, rumbo, 6)
    for b, l, g in dedos: L.plano(w((.45, b - .2), (.62 + l * .55, b + g * .5 - .24), (.62 + l, b + g), (.66 + l * .4, b + g * .4 + .2), (.45, b + .2)), A if l > .9 else C, rumbo, 8); L.linea(w((.5 + l * .62, b + g * .6 - .08), (.5 + l * .62, b + g * .6 + .12)), 5)
    L.plano(w((-.2, -.5), (.1, -1.15), (.62, -1.2), (.3, -.5)), A, rumbo, 8)
    L.plano(w((-.4, -.36), (.1, -.62), (.62, -.6), (.7, .52), (.1, .62), (-.4, .36)), A, rumbo, 10); L.plano(w((-.4, .36), (.1, .62), (.7, .52), (.66, -.04)), B, rumbo, 6)
    for z in (.3, 1.4, 2.5): L.linea(w((.18 - .3 * np.cos(z), -.3 * np.sin(z)), (.18 + .3 * np.cos(z), .3 * np.sin(z))), 5)

def votos(L):
    """Tres manos, no una multitud: cada una con otra cuenta de dedos y otro punto de vista."""
    garra(L, 146, 40, -1.42, 84, (ME, PL, CR), ((-.42, 1.3, -.3), (.02, .75, .1), (.44, 1.1, .5)), -1)
    garra(L, -134, 66, -1.72, 80, (PA, ME, PL), ((-.44, .7, -.5), (-.1, 1.35, -.1), (.36, .95, .45)))
    garra(L, 4, -32, -1.55, 106, (CR, PA, PL), ((-.46, 1., -.45), (-.16, 1.45, -.12), (.18, .8, .1), (.48, 1.15, .55)))
    q = loc(); L.plano(q((-96, -150), (-70, -236), (-58, -140)), BL, 1.4, 8); L.plano(q((92, -96), (120, -190), (132, -100)), NE, 1.4, 5); L.plano(q((-250, 226), (-100, 180), (-60, 246), (-250, 246)), PL, .2, 7)      # dedos sueltos

def llamas(L):
    """Las mismas cunas, ya sin mano: fuego en triangulos desiguales, solo sobre el techo. La fachada y las dos ventanas quedan libres: la casa se tiene que leer."""
    q = loc()
    for x, y, w, h, i, a in ((206, -112, 78, 118, -40, ME), (112, -122, 104, 104, -62, CR), (28, -128, 46, 48, -22, NE), (-52, -124, 100, 112, -50, BL), (-134, -120, 44, 56, 12, ME), (-200, -112, 76, 126, -26, CR)):
        L.plano(q((x - w / 2, y), (x + i, y - h), (x + w / 2, y + 8), (x + w * .1, y + 20)), a, 1.4, 10); L.plano(q((x + w * .1, y + 20), (x + i, y - h), (x + w / 2, y + 8)), PL if a is not ME else NE, 1.4, 6)
    L.plano(q((-70, 206), (-22, 132), (46, 214), (0, 246)), BL, .4, 10); [L.linea(q((-12 - 24 * np.cos(z), 196 - 24 * np.sin(z)), (-12 + 24 * np.cos(z), 196 + 24 * np.sin(z))), 6) for z in (.3, 1.4, 2.5)]      # una palma queda en el umbral

def consejo(L, v, t):
    """Mesa y losa; quienes votan van aparte. La mano que veta tambien es de cunas. v: cae. t: 0 mesa, 1 losa."""
    if t < .5: L.plano(curva([(*(1120, 560), 1), (1160, 492), (1390, 456), (1640, 480), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), PA, .1, 11); L.plano(curva([(*(1120, 560), 1), (1360, 530), (*(1640, 566), 1), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), PL, .1, 8)
    else:
        for k in range(7): x = 1316 + k * 40; L.linea(abierta([(x, 700), (x + 6, 640), (x - 14 + 7 * (k % 3), 590 - 11 * (k % 4))]), 9)
        L.plano([(1210, 770), (1400, 806), (1640, 760), (1640, 930), (1190, 930)], PL, .1, 11); L.plano([(1210, 770), (1290, 668), (1640, 630), (1640, 760), (1400, 806)], PA, .1, 8); L.linea([(1400, 806), (1372, 930)], 6); L.linea([(1530, 782), (1570, 930)], 6)
    garra(L, 1500 - CX, (250 + 290 * v + 110 * t) - CY, 2.75, 66, (CR, PA, NE), ((-.36, .8, -.2), (0, 1.1, 0), (.38, .8, .25)))

# nombre: (antes, despues, lugar pequeno, escala, lugar grande, escala, cortes, trozo que NO se voltea, trozo que se va a otro, semilla)
OIDOS = [((10, -250), (-22, 250)), ((-250, 100), (250, 78)), ((-104, -250), (-84, 250)), ((112, -250), (92, 250)), ((-250, -112), (250, -138))]
COSAS = dict(muro=((mochila, PA, ME, 1), (nino_oidos, CR, ME, 1), (338, 806), .42, (292, 246), .92, OIDOS, (30, 180), (-190, 180), 3, (caballo,), (296, 250), 1.0),
             centro=((mochila, CR, PL, 1), (nino_rodillas, PA, PL, -1), (585, 800), .46, (585, 672), .92, [((-250, 20), (250, -50)), ((-14, -250), (-44, 250)), ((104, -250), (64, 250)), ((-250, 150), (250, 128))], (130, 60), (-190, 210), 8),
             derecha=((mochila, PA, PL, 1), (nino_oidos, PA, PL, 1), (1000, 802), .44, (1010, 672), .92, OIDOS, (-50, 180), (190, 180), 5),
             llave=((llave,), (casa,), (1172, 728), .36, (1346, 300), 1.08, [((-250, -78), (250, -96)), ((60, -250), (70, 250)), ((-72, -250), (-62, 250)), ((-250, 96), (250, 80))], (0, 170), (-150, -160), 11),
             votos=((votos,), (llamas,), (1336, 300), .96, (1330, 300), 1.06, [((-250, -60), (250, -84)), ((-100, -250), (-116, 250)), ((108, -250), (122, 250)), ((0, -250), (-6, 250)), ((-250, 110), (250, 96))], (-900, 0), (0, 0), 21))      # la mujer (funcion mujer) queda guardada como variante
CAMBIO = {('muro', 1): 'llave', ('llave', 1): 'derecha', ('derecha', 1): 'centro', ('centro', 1): 'muro'}      # un trozo de cada uno termina en el hueco de otro

def cortar(rectas, pinta):
    """Parte el cuadro con rectas; no hace el corte si deja un trozo sin nada que ver."""
    T = [np.array([(-R, -R), (R, -R), (R, R), (-R, R)], float)]
    def lado(t, a, n, sg):
        o = []; d = (t - a) @ n * sg
        for k in range(len(t)):
            j = (k + 1) % len(t)
            if d[k] >= 0: o.append(t[k])
            if d[k] * d[j] < 0: o.append(t[k] + (t[j] - t[k]) * d[k] / (d[k] - d[j]))
        return np.array(o)
    def ve(t):
        if len(t) < 3: return 0
        m = np.zeros((2 * R, 2 * R), 'uint8'); cv2.fillPoly(m, [np.int32(t + R)], 1); return float((pinta * m).sum())
    for a, b in rectas:
        a, b = np.array(a, float), np.array(b, float); n = np.array([a[1] - b[1], b[0] - a[0]]); N = []
        for t in T: u, v = lado(t, a, n, 1), lado(t, a, n, -1); N += [u, v] if min(ve(u), ve(v)) > 7500 else [t]
        T = N
    return T

class Cosa:
    def __init__(s, nom, oscuro):
        s.nom = nom; f, g, s.p0, s.k0, s.p1, s.k1, cortes, queda, va, sem, *luego = COSAS[nom]; s.imp = np.zeros(2); s.p0, s.p1 = np.array(s.p0, float), np.array(s.p1, float); L = Vivo.nuevo(oscuro, 1.5); z = np.s_[CY - R:CY + R, CX - R:CX + R]; s.caras = []
        s.p2, s.k2 = (np.array(luego[1], float), luego[2]) if luego else (None, None)
        for d in (f, g, *luego[:1]):
            r = []
            for fondo in (0., 255.): L.i = np.full((900, 1600, 3), fondo, 'float32'); L.n = 3000 + sem * 100; d[0](L, *d[1:]); r.append(L.i[z].copy())
            s.caras.append(np.dstack([r[0], (1 - (r[1] - r[0]) / 255.).mean(2)]))                     # color ya multiplicado por su transparencia
        s.trozos = []; r = np.random.default_rng(sem + 50); linea = (150, 156, 158) if oscuro else (26, 20, 17)
        for t in cortar(cortes, np.max([x[..., 3] for x in s.caras], 0)):
            m = np.zeros((2 * R, 2 * R), 'uint8'); cv2.fillPoly(m, [np.int32((t + R) * 16)], 255, cv2.LINE_AA, 4); y, x = np.nonzero(m)
            if len(x) < 500: continue
            b = np.zeros_like(m); cv2.polylines(b, [np.int32((t + R) * 16)], True, 255, 7 if oscuro else 11, cv2.LINE_AA, 4); q = np.s_[max(y.min() - 1, 0):y.max() + 2, max(x.min() - 1, 0):x.max() + 2]; mf, bf = m[q][..., None] / 255., b[q][..., None] / 255.; lados = []
            for c in s.caras: v = c[q]; a = v[..., 3:]; w = np.dstack([v[..., :3] * (1 - bf) + np.array(linea) * a * bf, a]) * mf; lados.append(w.astype('float32'))
            area = [float(w[..., 3].sum()) for w in lados]
            if max(area) < 700: continue
            cen = np.array([x.mean(), y.mean()]) - R; s.trozos.append(dict(lados=lados, area=area, cen=cen, esq=np.array([q[1].start, q[0].start]) - R, dist=np.hypot(*(cen - s.imp)), gira=r.uniform(-.07, .07), empuja=r.uniform(4, 16), vuelo=r.uniform(110, 260), tuerce=r.uniform(-.8, .8), mas=r.uniform(.96, 1.12), vuelo2=r.uniform(60, 190), gira2=r.uniform(-.05, .05)))
        D = [t['cen'][1] + r.uniform(-90, 90) for t in s.trozos]; o = np.argsort(np.argsort(D)) / max(len(D) - 1, 1); [t.update(orden=float(v)) for t, v in zip(s.trozos, o)]
        cerca = lambda p, no=-1: min((k for k in range(len(s.trozos)) if k != no), key=lambda k: np.hypot(*(s.trozos[k]['cen'] - p))); s.queda = cerca(queda) if queda[0] > -900 else -1; s.viaja = cerca(va, s.queda)
    def destino(s): t = s.trozos[s.viaja]; return s.p1 + t['cen'] * s.k1
    def capa(s, T, otra=None):
        """Color y transparencia de todo el lienzo segun T (0 entero y pequeno, 1 grande y vuelto). Devuelve (zona, color, transparencia)."""
        M = np.zeros((900, 1600, 4), 'float32'); lim = [1600, 900, 0, 0]
        def pon(v, A):
            h, w = v.shape[:2]; e = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ A[:, :2].T + A[:, 2]; a = np.maximum(np.floor(e.min(0)).astype(int) - 1, 0); b = np.minimum(np.ceil(e.max(0)).astype(int) + 2, (1600, 900))
            if (b - a).min() < 2: return
            B = A.copy(); B[:, 2] -= a; d = cv2.warpAffine(v, B.astype('float32'), tuple(int(x) for x in b - a), flags=cv2.INTER_AREA if abs(np.linalg.det(A[:, :2])) < .4 else cv2.INTER_LINEAR); z = np.s_[a[1]:b[1], a[0]:b[0]]; M[z] = M[z] * (1 - d[..., 3:]) + d; lim[:] = min(lim[0], a[0]), min(lim[1], a[1]), max(lim[2], b[0]), max(lim[3], b[1])
        if T < 0: return np.s_[0:1, 0:1], M[:1, :1, :3].copy(), M[:1, :1, 3:].copy()
        if T <= 0: pon(cv2.GaussianBlur(s.caras[0], (0, 0), .7).astype('float32'), np.array([[s.k0, 0, s.p0[0] - R * s.k0], [0, s.k0, s.p0[1] - R * s.k0]]))
        else:
            for k, t in sorted(enumerate(s.trozos), key=lambda x: -x[1]['orden']):
                o = t['orden'] * .5; g = float(suave((T - o) / .32)); f = 0. if k == s.queda else float(suave((T - .16 - o) / .34)); fuera = (t['cen'] - s.imp) / max(t['dist'], 1); golpe = float(np.clip(T / .04, 0, 1)); esc = s.k0 + (s.k1 * t['mas'] - s.k0) * g; va = otra is not None and k == s.viaja; fin = (otra if va else s.p1 + t['cen'] * s.k1) + fuera * t['empuja'] * (0 if va else 1)
                lados = t['lados'][int(f > .5)]
                c = (s.p0 + t['cen'] * s.k0 + fuera * 4 * golpe) * (1 - g) + fin * g + np.array([0, -t['vuelo']]) * np.sin(np.pi * g); an = t['gira'] * g + t['tuerce'] * np.sin(np.pi * g); rot = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]); ej = np.arctan2(*fuera[::-1]); e1 = np.array([np.cos(ej), np.sin(ej)]); ancho = max(abs(np.cos(np.pi * f)), FILO)
                if T > 1 and s.p2 is not None:                                       # segundo golpe: cada trozo vuelve a saltar y cae siendo otra cosa
                    o = t['orden'] * .5; g2 = float(suave((T - 1 - o) / .4)); f2 = 0. if k == s.queda or va else float(suave((T - 1.05 - o) / .4)); fin2 = c if va else s.p2 + t['cen'] * s.k2 + fuera * t['empuja'] * .6
                    c = c * (1 - g2) + fin2 * g2 - np.array([0, t['vuelo2']]) * np.sin(np.pi * g2); esc += (s.k2 * 1.02 - esc) * g2; an = an * (1 - g2) + t['gira2'] * g2 + .5 * t['tuerce'] * np.sin(np.pi * g2); rot = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]); ancho = max(abs(np.cos(np.pi * f2)), FILO)
                    if f2 > .5: lados = t['lados'][2]
                S = np.eye(2) + (ancho - 1) * np.outer(e1, e1); A2 = esc * rot @ S; pon(lados, np.hstack([A2, (c + A2 @ (t['esq'] - t['cen']))[:, None]]))
        x0, y0, x1, y1 = lim; z = np.s_[y0:y1, x0:x1]; return z, M[z][..., :3].copy(), M[z][..., 3:].copy()
def todas(oscuro):
    C = {n: Cosa(n, oscuro) for n in COSAS}; return C, {a: C[b].destino() for (a, _), b in CAMBIO.items()}

if __name__ == '__main__':
    import sys, time
    C, D = todas(False); o = []
    for n in C: o.append(np.hstack([np.clip(c[..., :3] + 110 * (1 - c[..., 3:]), 0, 255) for c in C[n].caras])); print(n, len(C[n].trozos), 'trozos')
    cv2.imwrite(str(P.AQUI / 'repinta/caras.png'), cv2.resize(np.vstack([np.hstack(o[:2]), np.hstack(o[2:])]).astype('uint8'), None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA)); t = time.time(); [C[n].capa(.5, D[n]) for n in C]; print('las cuatro a medio volar, ms', round((time.time() - t) * 1e3))
