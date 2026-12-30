"""La piedad: el recibo-venda crece y es manto; el halo pintado se endurece en el recuadro de la maquina. La madre y los ninos no cambian.
Fuente: video 2, 9:42-10:02 (Picasso toma la piedad y la deconstruye). Manto-recibo y halo-recuadro son propuesta nuestra."""
import numpy as np, cv2
from rompecabezas import E, PA, ME, CR, PL, NE, BL, curva, abierta
HALO, RADIO, CUADRO = np.array([372., 466.]), 168., (296, 360, 196, 262)

def halo(L):
    aro = lambda r, a, b, n: [tuple(HALO + r * np.array([np.cos(z), np.sin(z)])) for z in np.linspace(a, b, n)]
    L.plano(curva(aro(RADIO, 0, 2 * np.pi, 13)[:-1]), CR, .6, 11); L.plano([*aro(RADIO - 6, -1.2, .9, 9)], PA, .6, 5); L.plano(curva(aro(RADIO - 42, 0, 2 * np.pi, 13)[:-1]), ME, .6, 6)
    for z in np.linspace(-2.9, -.2, 12): L.linea([tuple(HALO + r * np.array([np.cos(z), np.sin(z)])) for r in (RADIO - 34, RADIO - 10)], 6)

def manto(L):
    L.plano([(262, 430), (150, 486), (54, 640), (34, 822), (196, 822), (238, 640), (268, 600)], CR, 1.35, 11); L.plano([(150, 486), (54, 640), (34, 822), (104, 822), (128, 640)], PA, 1.35, 8)      # cae por la espalda
    L.plano([(196, 640), (398, 636), (412, 800), (300, 884), (150, 850)], CR, 1.4, 10); L.plano([(300, 700), (398, 690), (412, 800), (300, 884)], PA, 1.4, 7)                                          # regazo: recibe al nino
    L.plano([(256, 604), (250, 452), (316, 356), (424, 352), (478, 436), (458, 448), (398, 400), (338, 432), (306, 506), (300, 606)], BL, .6, 11, seco=0.); L.plano([(256, 604), (250, 452), (316, 356), (330, 430), (300, 506), (300, 606)], CR, 1.3, 7)      # sobre la cabeza; la cara queda libre
    for a, b in (((236, 470), (150, 800)), ((206, 500), (88, 800)), ((262, 560), (206, 800)), ((330, 720), (306, 860)), ((240, 700), (236, 850))): L.linea([a, b], 5)                                  # dobleces rectos
    x = 60
    for k, w in enumerate((9, 4, 13, 4, 6, 15, 4, 9, 4, 12)): L.linea([(x, 770 - k), (x - 3, 806 - k)], w); x += w + 7                                                                              # la barra del recibo sigue en la orilla: es el mismo papel
    E.miembro(L, (130, 520), (120, 700), (286, 744), 40, 34, 20, PA, CR, 9); E.mano(L, (300, 744), .15, 40, .9, CR, 1, 5)                                                                          # su brazo, encima

def endurece(i, u):
    """El halo ya no es de pincel: linea exacta que pasa de circulo a recuadro y al final solo deja las esquinas."""
    if u <= 0 or u >= 1: return i
    g = u * u * (3 - 2 * u); x, y, w, h = CUADRO; c = HALO * (1 - g) + np.array([x + w / 2, y + h / 2]) * g; m = np.array([RADIO, RADIO]) * (1 - g) + np.array([w / 2, h / 2]) * g; p = 2 / (2 + 40 * g ** 3); z = np.linspace(0, 2 * np.pi, 241); C, S = np.cos(z), np.sin(z)
    P = c + m * np.stack([np.sign(C) * np.abs(C) ** p, np.sign(S) * np.abs(S) ** p], 1); i = i.copy(); hueco = float(np.clip((u - .8) / .2, 0, 1)); k = np.abs(np.minimum(np.abs(C), np.abs(S)))
    for a in range(240):
        if k[a] >= hueco * .62: cv2.line(i, tuple(int(v * 16) for v in P[a]), tuple(int(v * 16) for v in P[a + 1]), (238, 240, 240), max(2, round(9 - 7 * g)), cv2.LINE_AA, 4)
    return i
