"""Prueba aparte: la misma casa y la misma logica de boceto_escena.py, con cosas y papeles de hoy.
espejo -> pantalla apagada; foco -> luz del telefono; caballo -> moto de reparto; caido -> quien reparte; tejado -> edificio de losas;
la de la ventana ya no clama al cielo: busca senal. Sale en xxi/"""
import cv2, numpy as np
import boceto_escena as E
from boceto_escena import *
HU, PL, ME, PA, CR, NE = E.HUMO, E.PLOMO, E.MEDIO, E.PLATA, E.CREMA, E.NEGRO
PANT = [(196, 92), (512, 100), (508, 292), (200, 296)]

def lugar(L):
    L.plano([(-20, -20), (1620, -20), (1620, 660), (-20, 660)], HU, .05, 0)
    L.plano([(-20, -20), (150, 40), (150, 600), (-20, 720)], PL, 1.5, 7); L.plano([(150, 40), (560, 40), (520, 610), (150, 600)], HU, .8, 7); L.plano([(560, 40), (1130, 40), (1130, 620), (520, 610)], PL, 1.2, 7)
    L.plano([(-20, -20), (1010, -20), (930, 52), (700, 34), (560, 62), (150, 44), (-20, 20)], ME, .1, 8)                # losa rota
    for x, l, d in ((640, 70, 18), (720, 120, -16), (800, 60, 26), (872, 134, 20), (946, 84, 44)): L.linea(abierta([(x, 30), (x + d * .3, 30 + l * .6), (x + d, 30 + l)]), 7)   # varillas
    L.plano([(172, 66), (538, 74), (534, 318), (176, 324)], NE, .3, 10); L.plano(PANT, HU, .8, 5); L.linea(abierta([(350, 322), (356, 420), (330, 600)]), 6)      # pantalla apagada y su cable
    L.linea([(232, 262), (300, 124)], 4, PL); L.linea([(268, 272), (316, 176)], 3, PL)
    # el edificio de enfrente: pisos de losa que ya no estan a nivel
    L.plano([(1130, 60), (1620, 20), (1620, 660), (1130, 620)], HU, 1.5, 9)
    for P, c in (([(1096, 74), (1640, 22), (1640, 66), (1104, 116)], ME), ([(1100, 404), (1640, 432), (1640, 474), (1106, 444)], ME)): L.plano(P, c, .1, 9)
    L.plano([(1168, 150), (1252, 146), (1248, 330), (1166, 326)], NE, 1.4, 7); L.linea([(1210, 148), (1207, 328)], 5)
    L.plano(curva([(*(1400, 40), 1), (1396, -20), (*(1500, -30), 1), (*(1504, 30), 1)]), PA, 1.4, 8)                      # tinaco
    L.plano([(-20, 700), (150, 600), (520, 610), (1130, 620), (1620, 660), (1620, 920), (-20, 920)], ME, .1, 8)
    for a, b in (((60, 655), (-20, 830)), ((230, 604), (90, 920)), ((420, 608), (350, 920)), ((620, 612), (640, 920)), ((820, 615), (920, 920)), ((1010, 618), (1200, 920)), ((1200, 626), (1480, 920))): L.linea([a, b], 4)
    for y in (668, 742, 836): L.linea([(-20, y + 34 if y < 700 else y + 10), (500, y - 4), (1620, y + 26)], 4)

def telefono(L, x, y, k=1., rot=.12):
    q = E.en(x, y - 52 * k, k, rot); L.plano([q(-31, -62), q(31, -62), q(31, 62), q(-31, 62)], NE, 0, 7 * k); L.plano([q(-23, -52), q(23, -52), q(23, 48), q(-23, 48)], PL, 0, 3)
    L.plano(curva([q(-10 + 15 * np.cos(a), -34 + 15 * np.sin(a)) for a in np.linspace(0, 6.28, 9)[:-1]]), E.BL, 0, 5 * k, seco=0.)

def ventana(L, p, brazos):
    E_ventana(L, p, brazos); x, y = brazos[0][1]
    if y < 300: telefono(L, x - 2, y - 14, .62, -.2); E.mano(L, (x, y), -1.7, 24, .15, CR, 1, 4)

def rueda(L, c, a, b, rot, rota=False):
    q = E.en(*c, 1., rot); an = np.linspace(0, 2 * np.pi, 25)[:-1]; f = lambda k: [q(a * k * np.cos(z), b * k * np.sin(z)) for z in an]
    P = f(1.); 
    if rota: P[4] = q(a * .62, b * .74); P[5] = q(a * .30, b * .80)                                               # aplastada, como un casco vencido
    L.plano(curva(P, 4), NE, 0, 9); L.plano(curva(f(.74), 4), PA, .4, 6)
    for z in np.linspace(0, np.pi, 5)[:-1] + .3: L.linea([q(a * .72 * np.cos(z), b * .72 * np.sin(z)), q(-a * .72 * np.cos(z), -b * .72 * np.sin(z))], 5)
    L.plano(curva(f(.17), 4), CR, 0, 5)

def moto(L, p):
    """Cae como animal: el manubrio es cornamenta, el faro un ojo, las aletas del motor costillas. Picasso ya habia sacado un toro de una bicicleta (1942)."""
    q = E.en(1290, 640, 1., -.13); P = lambda *a: E.pts(lambda x, y: q(x - 1290, y - 640), a); Q = lambda x, y: tuple(q(x - 1290, y - 640))
    rueda(L, Q(1480, 742), 104, 112, .2); L.plano(P((1350, 640), (1500, 730), (1480, 768), (1330, 700)), PL, .4, 8)
    L.plano(P((1420, 392), (1590, 408), (1580, 556), (1410, 540)), PA, .1, 10); L.plano(P((1420, 392), (1590, 408), (1586, 448), (1416, 434)), NE, .1, 6); L.linea(P((1500, 450), (1494, 546)), 6)      # caja de reparto
    L.plano(curva(P((1190, 540, 1), (1300, 520), (1420, 548), (1530, 556, 1), (1490, 606), (1360, 612), (1240, 604, 1))), NE, .1, 9)      # asiento
    L.plano(P((1200, 590), (1370, 606), (1400, 700), (1300, 760), (1190, 720)), CR, 1.2, 10)                         # motor
    for k in range(5): L.linea(abierta(P((1214, 622 + k * 24), (1262, 610 + k * 25), (1330, 632 + k * 22))), 8)
    L.plano(P((1370, 606), (1400, 700), (1350, 728), (1344, 640)), PL, 1.2, 6)
    L.plano(curva(P((1290, 750, 1), (1400, 772), (1590, 712, 1), (1604, 750, 1), (1420, 816), (1284, 786, 1))), ME, .1, 8)      # escape
    L.plano(curva(P((1090, 500, 1), (1160, 446), (1270, 462), (1310, 534, 1), (1240, 610, 1), (1130, 588))), CR, .8, 11); L.plano(P((1160, 452), (1270, 462), (1310, 534), (1200, 560)), PA, .8, 6)      # tanque: cuello
    rueda(L, Q(1046, 756), 108, 92, -.35, True)
    for d in (0, 34): L.plano(P((1076 + d, 520), (1102 + d, 526), (1062 + d * .8, 760), (1036 + d * .8, 752)), PA if d else CR, 1.4, 8)      # horquilla
    L.plano(P((1010, 480), (1096, 440), (1150, 500), (1120, 590), (1040, 606)), CR, 1., 10); L.plano(P((1096, 440), (1150, 500), (1120, 590), (1080, 530)), ME, 1., 6)
    L.plano(P((1040, 606), (1120, 590), (1108, 634), (1062, 648)), NE, 0, 6); E.dientes(L, P((1050, 606), (1080, 600), (1112, 594)), 4, 18)
    E.ojo(L, *Q(1062, 524), 36, -.5, 8, -.1)
    for P_, g in ((((1080, 460), (1010, 420), (930, 440), (896, 382)), 20), (((1110, 452), (1190, 390), (1200, 330), (1290, 316)), 20)): L.linea(abierta(P(*P_)), g); L.linea(abierta(P(*P_)), 7, PA)
    for c in ((966, 376), (1186, 296)): L.linea(P((c[0], c[1] + 56), (c[0] + 6, c[1] + 20)), 6); L.plano(curva([Q(c[0] + 34 * np.cos(z), c[1] + 23 * np.sin(z)) for z in np.linspace(0, 6.28, 9)[:-1]]), PA, .4, 7)      # retrovisores: orejas

def reparte(L, p):
    q = E.en(0, 0); P = lambda *a: E.pts(q, a); E_caida(L, 1.)
    L.plano(curva(P((548, 776, 1), (470, 738), (376, 762), (330, 836), (368, 906, 1), (548, 916, 1))), PL, .1, 11); L.plano(P((470, 740), (548, 776), (548, 812), (430, 800)), CR, .3, 6)
    m = L.plano(curva(P((398, 800, 1), (500, 806, 1), (512, 880, 1), (404, 890, 1), (384, 846))), CR, 0, 9)
    E.ojo(L, 430, 826, 20, 1.5, 6, 0, .8); E.ojo(L, 434, 868, 19, 1.7, 6, 0, .8); L.linea([(452, 848), (486, 842), (488, 858)], 7)
    L.linea(abierta(P((520, 790), (560, 830), (528, 892))), 9)

def pantalla(i, oscuro):
    L = E.Gris(7); L.recorte = True; L.suelto = .5; L.i[:] = PL; E.protagonista(L, 0., ((640, 600), (742, 640)), ((964, 600), (880, 700))); r = L.fin()[74:474, 480:1132]
    r = (cv2.resize(r, (326, 200), interpolation=cv2.INTER_AREA) * .86).astype('uint8'); m = np.zeros((H, W), 'uint8'); cv2.fillPoly(m, [np.int32(PANT)], 255); c = i.copy(); c[96:296, 190:516] = r
    for x in (0, 26): cv2.fillPoly(c, [np.int32([(236 + x, 296), (250 + x, 296), (330 + x, 96), (316 + x, 96)])], (96, 90, 86))                 # brillo del vidrio
    return np.where(m[..., None] > 0, c, i)

E_ventana, E_caida = E.ventana, E.caida
def pon(): E.lugar, E.ventana, E.caballo, E.caida, E.foco, E.espejo = lugar, ventana, moto, reparte, telefono, pantalla
ESTADOS = dict(
    escena_1_espejo=dict(E.ESTADOS['escena_1_espejo'], luz=[PANT]),
    escena_2_entra=dict(E.ESTADOS['escena_2_entra'], brazos=(((1322, 290), (1306, 210)), ((1500, 400), (1450, 380)))),
    escena_3_vive=dict(E.ESTADOS['escena_3_vive'], brazos=(((1310, 260), (1290, 150)), ((1520, 380), (1450, 372)))))
def una(n): pon(); E.ESTADOS[n] = ESTADOS[n]; A = E.AQUI; E.AQUI = AQUI / 'xxi'; E.AQUI.mkdir(exist_ok=True); return E.escena(n)
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: r = list(ex.map(una, ESTADOS))
    z = np.zeros((14, W, 3), 'uint8'); cv2.imwrite(str(AQUI / 'xxi/tres_estados.png'), np.vstack([r[0], z, r[1], z, r[2]]))
