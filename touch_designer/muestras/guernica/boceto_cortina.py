"""Lluvia de ideas, variante 3. La ONU tapo el tapiz de Guernica con una cortina azul (5-feb-2003): aqui la persona la corre.
Hechos y ligas: docs_md/fuentes/elementos_hoy.md. Uso: .venv/bin/python boceto_cortina.py -> cortina/"""
import cv2, numpy as np
import boceto_escena as E, boceto_escena_xxi as X
from boceto_escena import *
HU, PL, ME, PA, CR, NE = E.HUMO, E.PLOMO, E.MEDIO, E.PLATA, E.CREMA, E.NEGRO
SAL = AQUI / 'cortina'

def lugar(L):
    X.lugar(L); L.plano([(1060, -20), (1640, -20), (1640, 664), (1060, 618)], HU, 1.2, 0); L.linea([(1130, 40), (1130, 620)], 7)
    L.plano([(560, -20), (1640, -20), (1640, 40), (1180, 66), (930, 40), (700, 34), (560, 62)], ME, .1, 8)
    # la pantalla vende: torres frente al mar sobre el mismo suelo
    L.plano(X.PANT, CR, .1, 5); L.plano([(200, 236), (510, 230), (508, 292), (200, 296)], ME, 0, 4)
    for x, h, c in ((222, 92, PA), (262, 124, ME), (312, 74, PA), (352, 138, PL), (404, 104, PA), (448, 78, ME)): L.plano([(x, 238), (x + 4, 238 - h), (x + 34, 230 - h), (x + 36, 238)], c, 1.5, 5); [L.linea([(x + 8, 238 - k), (x + 32, 236 - k)], 2) for k in range(14, h - 8, 16)]
    for k in range(3): L.linea(abierta([(214, 256 + k * 13), (300, 250 + k * 13), (390, 258 + k * 13), (496, 250 + k * 13)]), 3)

def recibo(L):
    """La cuenta que crece mientras se mira."""
    L.plano([(516, 300), (572, 302), (566, 470), (582, 610), (560, 742), (500, 736), (520, 606), (506, 468)], E.BL, 1.5, 7, seco=0.)
    for k in range(17): y = 322 + k * 24; dx = 8 * np.sin(k / 2.6); L.linea([(522 + dx, y), (522 + dx + 14 + (k * 7) % 15, y + 1)], 3); L.linea([(556 + dx - min(3 + k, 12), y), (560 + dx, y + 1)], 4)

def consejo(L):
    """Catorce manos arriba y una que basta."""
    r = np.random.default_rng(4)
    for k in range(14):
        f = k >= 7; x = 1188 + (k % 7) * 62 + (28 if f else 0); y = (330 if f else 236) + 14 * np.sin(k * 1.7); b = 520 if f else 440
        E.miembro(L, (x + 6, b), (x + r.uniform(-8, 8), (b + y) / 2), (x, y), 17, 13, 10, (PL, ME, PA)[k % 3], (PA, CR, ME)[k % 3], 6); E.mano(L, (x, y), -1.57 + r.uniform(-.15, .15), 23, .9, (CR, PA, CR)[k % 3], 1 if k % 2 else -1, 4)
    L.plano(curva([(*(1120, 560), 1), (1160, 492), (1390, 456), (1640, 480), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), PA, .1, 11); L.plano(curva([(*(1120, 560), 1), (1360, 530), (*(1640, 566), 1), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), PL, .1, 8)
    E.miembro(L, (1640, 400), (1560, 420), (1470, 512), 44, 34, 24, NE, HU, 9); E.mano(L, (1462, 520), 2.6, 46, .55, CR, 1, 7)

def costal(L):
    L.plano(curva([(*(24, 640), 1), (50, 560), (120, 548), (*(160, 600), 1), (178, 760), (*(160, 812), 1), (*(20, 806), 1)]), CR, 1.4, 10, seco=.2); L.linea([(40, 584), (150, 580)], 5); [L.linea([(46 + k * 14, 572), (52 + k * 14, 594)], 4) for k in range(8)]
    L.linea(abierta([(96, 760), (92, 700), (102, 640)]), 5); [L.linea(abierta([(98, 650 + k * 20), (98 + s * 14, 640 + k * 20), (98 + s * 20, 624 + k * 20)]), 5) for k in range(4) for s in (-1, 1)]

def mochilas(L):
    """Las de una escuela. Nadie las carga."""
    for k, x in enumerate(range(330, 1110, 112)):
        q = E.en(x + 50, 838 + 8 * np.sin(k * 2.3), .92 + .1 * np.sin(k * 4.1), .09 * np.sin(k * 5.)); c, d = ((CR, ME), (PA, PL), (PL, PA), (ME, CR))[k % 4]
        L.linea(abierta([q(-20, -56), q(0, -84), q(20, -56)]), 8); L.plano(curva([(*q(-44, 52), 1), q(-48, -20), q(-30, -58), q(30, -58), q(48, -20), (*q(44, 52), 1)]), c, 1.5, 9)
        L.plano(curva([(*q(-32, 44), 1), q(-32, 6), q(32, 6), (*q(32, 44), 1)]), d, 0, 6); L.linea([q(-34, -12), q(34, -12)], 5); L.linea([q(20, -12), q(22, 2)], 6)

def llave(L):
    """Bajo la losa, una mano que no suelta la llave de su casa."""
    L.plano([(1170, 790), (1290, 690), (1640, 660), (1640, 930), (1180, 930)], ME, .3, 11); L.plano([(1290, 690), (1640, 660), (1640, 720), (1330, 756)], PA, .1, 8); L.linea([(1420, 750), (1390, 930)], 6); L.linea([(1530, 734), (1570, 930)], 5)
    for a in ((1300, 700, 1250, 640), (1390, 690, 1372, 624), (1500, 676, 1520, 616)): L.linea(abierta([a[:2], ((a[0] + a[2]) / 2 + 8, (a[1] + a[3]) / 2), a[2:]]), 7)
    E.miembro(L, (1330, 850), (1240, 830), (1160, 770), 32, 26, 19, PA, CR, 9); x, y = 1136, 744
    L.linea([(x - 6, y - 30), (x - 6, y - 118)], 13); L.linea([(x - 6, y - 108), (x + 24, y - 108)], 10); L.linea([(x - 6, y - 88), (x + 18, y - 88)], 10); L.plano(curva([(x - 6 + 24 * np.cos(z), y + 34 + 22 * np.sin(z)) for z in np.linspace(0, 6.28, 9)[:-1]]), PL, 0, 9)
    E.mano(L, (x + 8, y + 12), -2.4, 40, .2, CR, 1, 6)

AZ = [np.array(c, 'float32') for c in ((176, 122, 74), (150, 100, 58), (198, 146, 98))]
def cortina(i, x0, agarre=None):
    L = E.Gris(11); L.recorte = True; L.suelto = .3; L.i = i.astype('float32').copy(); x, k = x0, 0; ancho = 86 if W - x0 > 300 else 34
    while x < W + 20:
        a = ancho * (.8 + .4 * abs(np.sin(k * 2.1))); f = lambda y: 0 if agarre is None else -60 * np.exp(-((y - agarre[1]) / 130) ** 2) * np.exp(-(x - x0) / 260); ys = (-20, 160, 300, 420, 540, 680, 792 + 10 * np.sin(k * 1.9))
        L.plano([(x + f(y) + 5 * np.sin(y / 90 + k), y) for y in ys] + [(x + a + 8 + f(y) + 5 * np.sin(y / 90 + k), y) for y in ys[::-1]], AZ[k % 3], 1.5, 6, seco=.1); x += a; k += 1
    if agarre: E.mano(L, agarre, .1, 44, .15, PA, -1, 6)
    return np.clip(L.i, 0, 255).astype('uint8')

def cuadros(i, C):
    """La linea exacta de la maquina que reconoce personas; lo unico que no esta pintado a mano."""
    i = i.copy(); c = (238, 240, 240)
    for x, y, w, h, t in C:
        for a, b, sx, sy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)): cv2.line(i, (a, b), (a + sx * 26, b), c, 2, cv2.LINE_AA); cv2.line(i, (a, b), (a, b + sy * 26), c, 2, cv2.LINE_AA)
        cv2.rectangle(i, (x, y - 24), (x + 11 * len(t) + 8, y - 5), c, -1); cv2.putText(i, t, (x + 4, y - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
    return i

def pinta(oscuro, e):
    L = E.Gris(26); L.recorte = True; L.oscuro = oscuro; L.suelto = .5 + 1.2 * e['u']; lugar(L); consejo(L); costal(L); E.madre(L, 1.); recibo(L)
    if e['lampara']: E.protagonista(L, e['u'], e['lampara'], e['otra'])
    llave(L); mochilas(L); return L.fin()
ESTADOS = dict(
    cortina_1_tapada=dict(u=0., lampara=None, luz=[], corre=-10, agarre=None, cuadros=[]),
    cortina_2_la_corre=dict(u=.6, lampara=((588, 430), (556, 300)), otra=((1010, 500), (1060, 420)), luz=[[(556, 208), (-60, 560), (-60, 930), (1060, 930)]], corre=1100, agarre=(1052, 414), cuadros=[(628, 78, 356, 344, 'persona .98')]),
    cortina_3_abierta=dict(u=1., lampara=((600, 330), (590, 170)), otra=((1000, 380), (1080, 300)), luz=[[(590, 70), (-90, 930), (1620, 930), (1620, 560)]], corre=1548, agarre=None, cuadros=[(628, 78, 356, 344, 'persona .98'), (296, 360, 196, 262, 'persona .91'), (386, 626, 112, 124, 'persona .62'), (1080, 610, 150, 200, 'persona .37')]))
def escena(n):
    E.foco = X.telefono; e = ESTADOS[n]; c, o = pinta(False, e).astype('float32'), pinta(True, e).astype('float32'); m = np.zeros((H, W), 'uint8')
    for P in e['luz'] + [X.PANT]: cv2.fillPoly(m, [np.int32(np.array(P) * 16)], 255, cv2.LINE_AA, 4)
    m = m[..., None] / 255.; i = cuadros(np.clip(o * (1 - m) + c * m, 0, 255).astype('uint8'), e['cuadros']); i = cortina(i, e['corre'], e['agarre']); SAL.mkdir(exist_ok=True); cv2.imwrite(str(SAL / f'{n}.png'), i); return i
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: r = list(ex.map(escena, ESTADOS))
    z = np.zeros((14, W, 3), 'uint8'); cv2.imwrite(str(SAL / 'tres_estados.png'), np.vstack([r[0], z, r[1], z, r[2]]))
