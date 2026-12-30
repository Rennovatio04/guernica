"""Prueba en movimiento: en que se convierte cada cosa. Gesto SIMULADO (no hay camara). Se apoya en los otros bocetos sin modificarlos.
  mochila -> nino encogido      mesa del Consejo -> losa      manos alzadas -> varillas      recibo -> venda      «persona» -> «objetivo»
Uso: .venv/bin/python prueba_transforma.py [segundo ...]   (con segundos: solo esos cuadros; sin nada: el video)"""
import sys, subprocess, cv2, numpy as np
import boceto_escena as E, boceto_escena_xxi as X, boceto_cortina as K
from boceto_escena import *
HU, PL, ME, PA, CR, NE = E.HUMO, E.PLOMO, E.MEDIO, E.PLATA, E.CREMA, E.NEGRO
SAL = AQUI / 'transforma'; FPS, DUR = 15, 22
S = lambda t, a, b: (lambda z: z * z * (3 - 2 * z))(float(np.clip((t - a) / (b - a), 0, 1)))
me = lambda a, b, t: tuple(np.array(a, float) * (1 - t) + np.array(b, float) * t)

class Vivo(E.Gris):
    """El azar se siembra con el numero del trazo: lo quieto no parpadea."""
    molde = None
    @classmethod
    def nuevo(c, oscuro=False, suelto=1.):
        if c.molde is None: c.molde = c(26); c.molde.base0 = c.molde.i.copy()
        L = c.molde; L.i = L.base0.copy(); L.fig[:] = 0; L.recorte, L.oscuro, L.suelto, L.n = True, oscuro, suelto, 0; return L
    def _s(s): s.n += 1; s.r = np.random.default_rng(9000 + s.n)
    def plano(s, *a, **k): s._s(); return super().plano(*a, **k)
    def linea(s, *a, **k): s._s(); return super().linea(*a, **k)

def parejo(P, n=48):
    P = np.array([p[:2] for p in P], float); P = np.vstack([P, P[:1]]); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; u = np.linspace(0, d[-1], n, endpoint=False); return np.stack([np.interp(u, d, P[:, k]) for k in (0, 1)], 1)
area = lambda P: float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
def mz(A, C, t):
    """A mitad de camino entre dos contornos, sin torcerse."""
    if t <= 0: return parejo(A)
    a, c = parejo(A), parejo(C); c = c[::-1] if area(a) * area(c) < 0 else c; z = lambda p: (p - p.mean(0)) / (np.ptp(p, 0).max() + 1); k = min(range(48), key=lambda j: ((z(np.roll(c, j, 0)) - z(a)) ** 2).sum()); return a * (1 - t) + np.roll(c, k, 0) * t

def lugar(L):
    L.plano([(-20, -20), (1620, -20), (1620, 660), (-20, 660)], HU, .05, 0); L.plano([(-20, -20), (150, 40), (150, 600), (-20, 720)], PL, 1.5, 7); L.plano([(150, 40), (560, 40), (520, 610), (150, 600)], HU, .8, 7); L.plano([(560, 40), (1130, 40), (1130, 620), (520, 610)], PL, 1.2, 7); L.plano([(1130, 40), (1640, -20), (1640, 664), (1130, 620)], HU, 1.2, 7)
    L.plano([(-20, -20), (1640, -20), (1640, 40), (1180, 66), (930, 46), (700, 34), (560, 62), (150, 44), (-20, 20)], ME, .1, 8); L.linea([(250, 46), (286, 130), (262, 190), (310, 290)], 5)
    L.plano([(-20, 700), (150, 600), (520, 610), (1130, 620), (1620, 660), (1620, 920), (-20, 920)], ME, .1, 8)
    for a, b in (((60, 655), (-20, 830)), ((230, 604), (90, 920)), ((420, 608), (350, 920)), ((620, 612), (640, 920)), ((820, 615), (920, 920)), ((1010, 618), (1200, 920)), ((1200, 626), (1480, 920))): L.linea([a, b], 4)
    for y in (668, 742, 836): L.linea([(-20, y + 34 if y < 700 else y + 10), (500, y - 4), (1620, y + 26)], 4)

def mochila(L, k, x, t):
    q = E.en(x + 50, 836 + 8 * np.sin(k * 2.3), .96 + .1 * np.sin(k * 4.1), .09 * np.sin(k * 5.)); P = lambda *a: [tuple(q(*p)) for p in a]; c, d = ((CR, ME), (PA, PL), (ME, PA), (PA, CR))[k % 4]; m = 1 if k % 2 else -1; Z = lambda *a: P(*[(m * u, v) for u, v in a])
    aro = lambda cx, cy, r: Z(*[(cx + r * np.cos(z), cy + r * np.sin(z)) for z in np.linspace(0, 6.28, 17)[:-1]])
    L.plano(mz(P((-22, -52), (-20, -74), (-6, -86), (6, -86), (20, -74), (22, -52), (12, -52), (8, -72), (-8, -72), (-12, -52)), aro(14, -64, 30), t), c * (1 - t) + CR * t, 1.2, 7)      # asa -> cabeza
    L.plano(mz(curva([(*q(-44, 52), 1), q(-48, -20), q(-30, -58), q(30, -58), q(48, -20), (*q(44, 52), 1)]), curva([(*Z((-46, 54))[0], 1), *Z((-56, 6), (-30, -40), (12, -40)), (*Z((26, 0))[0], 1), (*Z((30, 54))[0], 1)]), t), c, 1.5, 9)      # bolsa -> espalda
    L.plano(mz(curva([(*q(-32, 44), 1), q(-32, 6), q(32, 6), (*q(32, 44), 1)]), curva([(*Z((-10, 54))[0], 1), *Z((10, 4), (40, -14), (54, 6)), (*Z((58, 54))[0], 1)]), t), d, 0, 6)      # bolsillo -> rodillas
    L.linea(abierta([me(q(-34, -12), Z((-24, -18))[0], t), me(q(0, -12), Z((4, 16))[0], t), me(q(34, -12), Z((46, 2))[0], t)]), 5 + 5 * t)      # cierre -> brazo que abraza
    a, b = q(20, -12), q(22, 2); L.linea(abierta([me(a, Z((8, -59))[0], t), me((a + b) / 2, Z((16, -66))[0], t), me(b, Z((24, -59))[0], t)]), 5)      # jareta -> ojo cerrado

def consejo(L, v, t):
    """v: cae la mano que veta. t: la mesa es losa y las manos, varillas."""
    r = np.random.default_rng(4)
    for k in range(14):
        f = k >= 7; x = 1172 + (k % 7) * 50 + (24 if f else 0); y = (330 if f else 236) + 14 * np.sin(k * 1.7); b = 520 if f else 440; g = S(t, .05 * (k % 5), .7 + .05 * (k % 5)); i, j = r.uniform(-8, 8), r.uniform(-.15, .15)
        x2 = 1300 + k * 23; A, C, D = me((x + 6, b), (x2, 700), g), me((x + i, (b + y) / 2), (x2 + 3 * i, 590), g), me((x, y), (x2 + 7 * i, 490 + 9 * i), g)
        E.miembro(L, A, C, D, 17 - 12 * g, 13 - 8 * g, 10 - 6 * g, (PL, ME, PA)[k % 3], (PA, CR, ME)[k % 3], 6 - g); E.mano(L, D, -1.57 + j + (3 * j + .5 * np.sign(i)) * g, 23 - 15 * g, .9 * (1 - g) + .02, (CR, PA, CR)[k % 3], 1 if k % 2 else -1, 4)
    L.plano(mz(curva([(*(1120, 560), 1), (1160, 492), (1390, 456), (1640, 480), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), [(1210, 770), (1400, 806), (1640, 760), (1640, 930), (1190, 930)], t), PA * (1 - t) + PL * t, .1, 11)
    L.plano(mz(curva([(*(1120, 560), 1), (1360, 530), (*(1640, 566), 1), (*(1640, 650), 1), (1400, 612), (*(1130, 640), 1)]), [(1210, 770), (1290, 650), (1640, 600), (1640, 760), (1400, 806)], t), PL * (1 - t) + PA * t, .1, 8)
    for a, b in (((1400, 806), (1372, 930)), ((1530, 782), (1570, 930))):
        if t > .02: L.linea([a, me(a, b, t)], 6)
    y = 300 + 212 * v + 100 * t; E.miembro(L, (1660, y - 130), (1580, y - 92), (1500, y), 44, 34, 24, NE, HU, 9); E.mano(L, (1492, y + 8), 2.6, 46, .55, CR, 1, 7)

def llave(L, t):
    d = 210 * (1 - t); E.miembro(L, (1330, 860 + d), (1240, 850 + d), (1168, 800 + d), 32, 26, 19, PA, CR, 9); x, y = 1140, 760 + d
    L.plano([(x - 9, y), (x - 9, y - 112), (x + 34, y - 112), (x + 34, y - 94), (x + 20, y - 94), (x + 20, y - 84), (x + 30, y - 84), (x + 30, y - 66), (x + 9, y - 66), (x + 9, y)], E.BL, 0, 7, seco=0.); L.plano(curva([(x + 30 * np.cos(z), y + 48 + 26 * np.sin(z)) for z in np.linspace(0, 6.28, 9)[:-1]]), E.BL, 0, 8, seco=0.); E.mano(L, (x + 12, y + 16), -2.4, 38, .15, CR, 1, 6)

def recibo(L, m, crece, t):
    x, y = m[0] - 4, m[1] + 6; h = max(8., (742 - y) * crece); s = lambda v: 7 * np.sin(v * 5); A = [(x - 26 + s(v), y + h * v) for v in np.linspace(0, 1, 7)] + [(x + 26 + s(v), y + h * v) for v in np.linspace(1, 0, 7)]
    V = [(172, 652), (240, 620), (310, 646), (360, 636), (396, 654), (392, 694), (356, 676), (306, 688), (244, 664), (184, 700)]; L.plano(mz(A, V, t), E.BL, 1.5, 7, seco=0.)
    for k in range(16):      # renglones -> dobleces de la venda
        v = (k + .7) / 17; w = 8 + (k * 7) % 15; f = 188 + k * 12.5; g = 640 + 14 * np.sin(k * .9); L.linea([me((x - 19 + s(v), y + h * v), (f, g - 8), t), me((x - 19 + s(v) + w, y + h * v + 1), (f + 7, g + 14), t)], 3)

AZ = K.AZ
def cortina(i, x0, agarre, fz):
    L = Vivo.nuevo(suelto=.3); L.n = 5000; L.i = i.astype('float32').copy(); w = np.array([.8 + .4 * abs(np.sin(k * 2.1)) for k in range(20)]); X_ = x0 + np.r_[0, np.cumsum(w)] / w.sum() * (W + 30 - x0); f = lambda x, y: -60 * fz * np.exp(-((y - agarre[1]) / 130) ** 2) * np.exp(-abs(x - x0) / 260)
    for k in range(20):
        ys = (-20, 160, 300, 420, 540, 680, 792 + 10 * np.sin(k * 1.9)); L.plano([(X_[k] + f(X_[k], y) + 5 * np.sin(y / 90 + k), y) for y in ys] + [(X_[k + 1] + 3 + f(X_[k + 1], y) + 5 * np.sin(y / 90 + k), y) for y in ys[::-1]], AZ[k % 3], 1.5, float(np.clip(6 * (1620 - x0) / 700, 1.6, 6)), seco=.1)
    if fz > .02: E.mano(L, agarre, .1, 44, .15, PA, -1, 6)
    return np.clip(L.i, 0, 255).astype('uint8')

def estado(t):
    c1, c2 = S(t, 1.5, 5), S(t, 5, 6.6); cierra = S(t, 19, 21.6); x0 = -20 + 1130 * c1 + 440 * c2 - 1570 * cierra; sube = S(t, 3.4, 5.4); alto = S(t, 6, 8.5)
    lam = (me(me((640, 600), (588, 430), sube), (600, 330), alto), me(me((742, 640), (556, 300), sube), (590, 170), alto)); g = (float(np.clip(x0 - 48, 700, 1056)), 414.); otra = (me((960, 520), (1000, 380), c2), me(g, (1080, 300), c2))
    return dict(u=.55 + .45 * alto, lampara=lam, otra=otra, x0=x0, agarre=me(g, (1080, 300), c2), fz=S(x0, 640, 760) * (1 - S(t, 4.9, 5.3)) if t < 10 else 0., luz=[(-60, 640 + 290 * alto), (-60, 930), (820 + 800 * alto, 930), (820 + 800 * alto, 930 - 370 * alto)], alto=alto,
                nino=[S(t, 6.2 + .75 * k, 8.4 + .75 * k) for k in range(7)], veta=S(t, 9.8, 10.7), losa=S(t, 10.8, 13.2), papel=S(t, 5, 9.5), venda=S(t, 13.6, 16), palabra=t > 16.6)

def pinta(oscuro, e):
    L = Vivo.nuevo(oscuro, .5 + 1.1 * e['u']); lugar(L); L.n = 200; consejo(L, e['veta'], e['losa']); L.n = 700; E.madre(L, 1.); L.n = 900; recibo(L, e['lampara'][1], e['papel'], e['venda']); L.n = 1000
    E.protagonista(L, e['u'], e['lampara'], e['otra']); L.n = 1300; llave(L, e['losa'])
    for k in range(7): L.n = 1400 + k * 20; mochila(L, k, 300 + 112 * k, e['nino'][k])
    return L.fin()
def cuadro(t):
    E.foco = X.telefono; cv2.setNumThreads(1); e = estado(t)
    if e['x0'] < -10: e['x0'] = -20
    c, o = pinta(False, e).astype('float32'), pinta(True, e).astype('float32'); m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32(np.array([(x, y - 90)] + e['luz'][:2] + e['luz'][2:]) * 16)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA); m = m[..., None] / 255.; i = np.clip(o * (1 - m) + c * m, 0, 255).astype('uint8')
    w = 'objetivo' if e['palabra'] else 'persona'; C = [(628, 78, 356, 344, w + ' .98')] + ([(296, 360, 196, 262, w + ' .91')] if t > 5.6 else []) + ([(386, 626, 112, 124, w + ' .62')] if t > 6.4 else []) + ([(1080, 634, 150, 200, w + ' .37')] if t > 13.4 else [])
    C += [(300 + 112 * k, 730, 104, 164, w + f' .{(81, 74, 88, 69, 77, 83, 71)[k]}') for k in range(7) if e['nino'][k] > .97 and e['palabra']]
    return cortina(K.cuadros(i, C if t > 3 else []), e['x0'], e['agarre'], e['fz'])
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    SAL.mkdir(exist_ok=True); T = [float(x) for x in sys.argv[1:]]
    with ProcessPoolExecutor(8) as ex:
        if T:
            r = [cv2.resize(x, (800, 450), interpolation=cv2.INTER_AREA) for x in ex.map(cuadro, T)]; r += [np.zeros_like(r[0])] * (len(r) % 2); cv2.imwrite(str(SAL / 'momentos.png'), np.vstack([np.hstack(r[k:k + 2]) for k in range(0, len(r), 2)]))
        else:
            p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(SAL / 'transforma.mp4')], stdin=subprocess.PIPE)
            for x in ex.map(cuadro, [k / FPS for k in range(FPS * DUR)], chunksize=4): p.stdin.write(x.tobytes())
            p.stdin.close(); print('ffmpeg', p.wait())
