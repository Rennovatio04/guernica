"""Boceto: grupo de cuatro mujeres, mas deformado y pintado. Los gestos salen de gestos.pkl:
los brazos de la persona mueven los brazos de tres de ellas y las PIERNAS de la durmiente. Escribe en muestras/mujeres_pintadas/."""
import pickle, cv2, numpy as np
from pathlib import Path
AQUI = Path(__file__).resolve().parent; W, H = 1600, 900
G = pickle.load(open(AQUI / 'gestos.pkl', 'rb')); v2 = lambda *a: np.array(a, float); hx = lambda h: np.array([int(h[i:i + 2], 16) for i in (4, 2, 0)], 'float32')
TELA, NEGRO, AZUL, CIELO, ROJO, AMAR, VERDE, VIOL, ROSA, OCRE, GRIS, NOCHE, BLANCO = map(hx, 'E9DFCB 17130F 2B57A0 86B2D2 C23A26 E3B53C 8A9440 4A447F E2AE98 B9792A 8D8A84 1E2742 F6F0E2'.split())

VIDA = dict(giro=0., alza=0., cara=1., abre=1., pico=0., mira=0., piernas=None, sala=None, charola=False, boca=0., ojos=(1., 1.), largo=((1., 1.), (1., 1.)), manos=None)          # lo usa boceto_grupo_en_movimiento.py; en 0, las escenas fijas no cambian


def curva(P, n=12):
    P = [np.array(p, float) for p in P]; o = []; N = len(P)
    for i in range(N):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % N], P[(i + 2) % N]; a, c = p1[:2], p2[:2]
        t1 = 0 if len(p1) > 2 else (c - p0[:2]) / 2; t2 = 0 if len(p2) > 2 else (p3[:2] - a) / 2
        for t in np.linspace(0, 1, n, endpoint=False): o.append((2*t**3-3*t*t+1)*a + (t**3-2*t*t+t)*t1 + (-2*t**3+3*t*t)*c + (t**3-t*t)*t2)
    return np.array(o)


def abierta(P, n=12):
    P = [np.array(p, float)[:2] for p in P]; return curva([P[0]] + P + [P[-1]], n)[n:n * (len(P)) + 1]


def gesto(n):
    """Brazos de la persona en alturas de cara: [(brazo, antebrazo) izquierdo, derecho]."""
    R, _, P = G[n][0]; a = R['faceContour'][:, 1].max() - np.vstack([R['leftEye'], R['rightEye']])[:, 1].mean(); o = []
    lados = ('i', 'd') if P['hombro_i'][0] < P['hombro_d'][0] else ('d', 'i')
    for b, s in zip(lados, (-1, 1)):
        h, c, m = P['hombro_' + b], P.get('codo_' + b), P.get('mano_' + b)
        d1 = (c - h) / a if c is not None else v2(.5 * s, 1.6); d2 = (m - c) / a if c is not None and m is not None and np.linalg.norm(m - c) > .7 * a else (d1 * .7 + v2(0, -1.) if c is not None else v2(-1.1 * s, .5)); o.append((d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)))
    return o


class Pintura:
    suelto = 1.; recorte = False           # suelto: cuanto se sale el color de la linea; recorte: pinta solo la zona del plano (rapido)
    def __init__(s, semilla):
        s.r = np.random.default_rng(semilla); s.fig = np.zeros((H, W), 'uint8'); s.base = np.zeros((H, W, 3), 'float32')
        R = lambda sx, sy: cv2.GaussianBlur(s.r.normal(0, 1, (1900, 1900)).astype('float32'), (0, 0), sigmaX=sx, sigmaY=sy)
        nor = lambda x: (x - x.mean()) / x.std(); f, g = nor(R(24, 1.7)), nor(R(48, 7)); s.tex = []
        for k in range(8):                                                  # cerdas del pincel en ocho direcciones
            M = cv2.getRotationMatrix2D((950, 950), k * 22.5, 1); s.tex.append(nor(cv2.warpAffine(f * .55 + g * .55 + nor(R(9, 2.4)) * .4, M, (1900, 1900), borderMode=cv2.BORDER_REFLECT)[500:500 + H, 150:150 + W]))
        s.nube = nor(cv2.resize(R(60, 60), (W, H))); s.mota = nor(R(5, 5)[:H, :W]); s.fino = nor(R(1.2, 1.2)[:H, :W])
        yy, xx = np.mgrid[:H, :W]; s.trama = (np.sin(xx * 1.9) * .5 + np.sin(yy * 1.9) * .5) * 1.6 + s.fino * 3
        s.i = TELA + s.nube[..., None] * 5.; s.yy, s.xx = yy, xx

    def masc(s, P, dx=0, dy=0): m = np.zeros((H, W), 'uint8'); cv2.fillPoly(m, [np.round(np.array(P) + (dx, dy)).astype(np.int32)], 255); return m

    def plano(s, P, col, ang=0., g=8, dib=None, dc=NEGRO, paso=26, seco=.3, dentro=None, fig=0, luz=None, trans=None):
        """Color a pincel: no llega siempre a la linea, deja tela y cambia donde cruza otra figura (trans)."""
        P = np.array(P, float); pura = s.masc(P); m = s.masc(P, *(s.r.normal(0, 3.2, 2) * s.suelto))
        if dentro is not None: pura = cv2.min(pura, dentro); m = cv2.min(m, dentro)
        Z = np.s_[:, :]
        if s.recorte: x, y, w, h = cv2.boundingRect(cv2.max(m, pura)); Z = np.s_[max(y - 20, 0):y + h + 20, max(x - 20, 0):x + w + 20]
        t = s.tex[int(round(np.degrees(-ang) / 22.5)) % 8][Z]; nube, mota = s.nube[Z], s.mota[Z]; borde = cv2.GaussianBlur(m[Z], (0, 0), 5).astype('float32') / 255
        a = np.clip((borde - .5 - .10 * t - .05 * mota) * 7 + .5, 0, 1) * np.clip(1.25 - np.clip((t + .45 * mota - (1.9 - seco * 2.2)) * 1.6, 0, 1), .12, 1)
        c = np.broadcast_to(col, (*t.shape, 3)).copy()
        if luz is not None: q = np.clip(.5 + .45 * nube + .3 * t, 0, 1)[..., None] * .6; c = c * (1 - q) + luz * q
        if trans is not None and fig: z = (s.fig[Z] > 0) & (s.fig[Z] != fig) & (pura[Z] > 0); c[z] = trans
        c = c * (1 + .085 * t[..., None]) + nube[..., None] * 4; s.i[Z] = s.i[Z] * (1 - a[..., None]) + c * a[..., None]
        if dib: s.dibujo(pura, dib, dc, ang, paso)
        if fig: s.fig[pura > 0] = fig
        if g: s.linea(np.vstack([P, P[:1]]), g, dentro=dentro)
        return pura

    def dibujo(s, m, dib, dc, ang, paso):
        yy, xx = np.nonzero(m)
        if not len(xx): return
        c = v2(xx.mean(), yy.mean()); R = np.hypot(np.ptp(xx), np.ptp(yy)) * .6
        if dib in ('rayas', 'rombos'):
            for an in (ang,) if dib == 'rayas' else (ang + .75, ang - .75):
                d = v2(np.cos(an), np.sin(an)); n = v2(-d[1], d[0])
                for k in np.arange(-R, R, paso): q = c + n * (k + s.r.normal(0, paso * .12)); s.linea([q - d * R, q + n * s.r.normal(0, 5), q + d * R], paso * (.24 if dib == 'rayas' else .13), dc, m, .5)
        else:
            for y in np.arange(yy.min(), yy.max() + paso, paso):
                for x in np.arange(xx.min(), xx.max() + paso, paso):
                    p = v2(x + (paso / 2 if int(y / paso) % 2 else 0), y) + s.r.normal(0, paso * .1, 2); z = np.linspace(0, 1, 14)
                    if dib == 'puntos': s.linea([p, p + s.r.normal(0, 3, 2) + .1], paso * .42, dc, m, .2)
                    elif dib == 'bordado': w = s.r.uniform(0, 6.3); s.linea([p + v2(np.cos(w + 7 * k), np.sin(w + 7 * k)) * paso * .42 * (1 - .8 * k) for k in z], paso * .12, dc, m, .2)
                    elif dib == 'zigzag': s.linea([p + v2(-.5, .2) * paso, p + v2(0, -.25) * paso, p + v2(.5, .2) * paso], paso * .16, dc, m, .3)

    def linea(s, P, g=8, col=NEGRO, dentro=None, seco=.5, duda=0.):
        """Trazo de brocha: engorda, adelgaza y se seca. duda: probabilidad de que quede a la vista un trazo anterior."""
        P = np.array(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if d[-1] < .05: return
        if s.r.random() < duda: s.linea(P + s.r.normal(0, 9, 2), g * .4, GRIS, dentro, 1.2)
        n = max(int(d[-1] / 5), 2); u = np.linspace(0, d[-1], n); Q = np.stack([np.interp(u, d, P[:, k]) for k in (0, 1)], 1); K = np.ones(15) / 15; ru = lambda e: np.convolve(np.pad(s.r.normal(0, e, n), 7, 'wrap'), K, 'valid')
        Q += np.stack([ru(3.2), ru(3.2)], 1); w = np.clip(g * (1 + ru(1.25) + .22 * np.sin(u / 70 + s.r.uniform(0, 6))), g * .35, g * 1.9)
        x0, y0 = np.maximum(Q.min(0) - 2 * g - 4, 0).astype(int); x1, y1 = np.minimum(Q.max(0) + 2 * g + 5, (W, H)).astype(int)
        if x1 <= x0 or y1 <= y0: return
        t = np.zeros((y1 - y0, x1 - x0), 'uint8'); Q -= (x0, y0)
        for a, b, e in zip(Q[:-1], Q[1:], w): cv2.line(t, tuple(np.round(a * 8).astype(int)), tuple(np.round(b * 8).astype(int)), 255, max(int(round(e)), 1), cv2.LINE_AA, 3)
        z = np.s_[y0:y1, x0:x1]; a = t.astype('float32') / 255 * np.clip(1.15 - np.clip((s.fino[z] * .7 + s.mota[z] * .8 - 2.1 + seco) * 1.2, 0, .85), 0, 1)
        if dentro is not None: a *= dentro[z] / 255.
        s.i[z] = s.i[z] * (1 - a[..., None]) + col * a[..., None]

    def fin(s): return np.clip(s.i + s.trama[..., None], 0, 255).astype('uint8')


def marco(c, r, rot=0., m=1):
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]); return lambda x, y: np.array(c) + R @ v2(x * m, y) * r


def ojo(L, q, x, y, t, giro=0., iris=NEGRO, cerrado=False, g=6, abre=1., mira=0.):
    n0 = getattr(L, 'n', 0); cerrado = cerrado or abre < .18; p = lambda a, b: q(x + t * (a * np.cos(giro) - b * np.sin(giro)), y + t * (a * np.sin(giro) + b * np.cos(giro)))
    if cerrado:
        L.linea(abierta([p(-1, -.1), p(-.4, .35), p(.4, .35), p(1.1, -.15)]), g + 2)
        for a in (-.6, -.15, .3, .75): L.linea([p(a, .3), p(a * 1.25, .75)], g * .6)
    else:
        m = L.plano(curva([(*p(-1, .05), 1), p(-.35, -.5 * abre), p(.4, -.46 * abre), (*p(1.2, .0), 1), p(.35, .45 * abre), p(-.4, .42 * abre)]), BLANCO, 0, g, seco=.05); L.plano(curva([p(.36 * np.cos(z) + .08 + mira, .42 * np.sin(z)) for z in np.linspace(0, 6.28, 8)[:-1]]), iris, 1, 3, seco=0, dentro=m)
        L.linea([p(.06 + mira, -.05), p(.1 + mira, .02)], g * 1.4, NEGRO, m, .1)
    L.linea(abierta([p(-1.2, -.6), p(-.3, -1.15), p(.7, -1.05), p(1.5, -.5)]), g + 2); L.n = n0 + 10      # siempre cuenta igual, abierto o cerrado


def boca(L, q, x, y, t, giro=0.):
    p = lambda a, b: q(x + t * (a * np.cos(giro) - b * np.sin(giro)), y + t * (a * np.sin(giro) + b * np.cos(giro)))
    L.plano(curva([(*p(-1, 0), 1), p(-.4, -.5), (*p(0, -.2), 1), p(.5, -.45), (*p(1, .05), 1), p(.1, .6)]), ROJO, 0, 5, seco=.1); L.linea([p(-.9, .03), p(0, .1), p(.9, .05)], 4)



def grito(L, q, x, y, t, giro, ab):
    """La boca abierta de la persona: hueco negro, dientes sueltos y lengua en punta, como las que gritan en Guernica. ab: 0 a 1."""
    n0 = getattr(L, 'n', 0); p = lambda a, b: q(x + t * (a * np.cos(giro) - b * np.sin(giro)), y + t * (a * np.sin(giro) + b * np.cos(giro)))
    if ab < .06: boca(L, q, x, y, t, giro)
    else:
        an, up, ba = 1 + .42 * ab, .45 + .5 * ab, .55 + 2.1 * ab
        L.plano(curva([(*p(-an, 0), 1), p(-.5, -up), (*p(0, -up * .75), 1), p(.6, -up), (*p(an, .05), 1), p(an * .92, ba * .7), p(.1, ba), p(-an * .85, ba * .72)]), ROJO, 0, 7, seco=.05)
        m = L.plano(curva([(*p(-an * .74, .02), 1), p(0, -up * .42), (*p(an * .74, .06), 1), p(an * .68, ba * .62), p(.08, ba * .84), p(-an * .62, ba * .64)]), NEGRO, 1.5, 0, seco=0)
        L.plano([p(-.62, ba * 1.0), p(.02, ba * (.8 - .58 * ab)), p(.6, ba * 1.0)], ROSA, 1.4, 5, dentro=m, luz=ROJO, seco=0)
        for k in range(4): a = -an * .7 + an * .36 * k; L.plano([p(a, -.6), p(a + an * .33, -.6), p(a + an * .28, (.14 + .42 * ab) * (1 if k % 2 else .7)), p(a + an * .05, .1 + .36 * ab)], BLANCO, 1.5, 3, dentro=m, seco=0)
    L.n = n0 + 12


def miembro(L, A, B, ra, rb, col, sombra, fig, lado=1, panza=.5, **d):
    """Tramo con una cara que se hincha y otra recta; la recta va en sombra."""
    u = (B - A) / max(np.linalg.norm(B - A), 1); n = v2(-u[1], u[0]) * lado; l = np.linalg.norm(B - A); p = lambda x, y: A + u * l * x + n * y; an = np.arctan2(u[1], u[0])
    P = curva([p(-.08, ra * .3), p(.3, ra * (1 + panza)), p(.75, rb * (1 + .5 * panza)), (*p(1.03, rb), 1), (*p(1.03, -rb), 1), p(.5, -(ra + rb) * .42), p(-.05, -ra * .85)])
    m = L.plano(P, col, an, 0, fig=fig, **d); L.plano([p(-.2, -ra * .15), p(.45, -rb * .1), p(1.1, -rb * .35), p(1.1, -ra * 3), p(-.2, -ra * 3)], sombra, an, 5, dentro=m, seco=.45); L.linea(np.vstack([P, P[:1]]), 9, duda=.45)


def mano(L, M, u, t, col, lado, fig):
    """Paleta grande: los dedos se separan con linea, no con recorte."""
    n = v2(-u[1], u[0]) * lado; p = lambda x, y: M + (u * x + n * y) * t
    L.plano(curva([p(-.15, -.28), p(.5, -.55), p(1.15, -.72), p(1.38, -.52), p(1.32, -.36), p(1.6, -.3), p(1.68, -.08), p(1.5, .02), p(1.62, .16), p(1.5, .36), p(1.3, .36), p(1.28, .56), p(1.05, .62), p(.62, .42), p(.66, .85), p(.42, .98), p(.2, .55), p(-.15, .3)]), col, np.arctan2(u[1], u[0]), 7, fig=fig)
    for a, b in ((-.34, 1.3), (.0, 1.5), (.34, 1.3)): L.linea([p(.72, a * .75), p(b, a)], 5)
    for a, b in ((-.56, 1.2), (-.18, 1.5), (.18, 1.45)): L.linea(abierta([p(b - .06, a - .07), p(b + .06, a), p(b - .06, a + .07)]), 3)



def mano_viva(L, M, u, t, col, lado, fig, dedos, ancho):
    """La mano dedo por dedo, cada uno entre doblado (0) y abierto (1): pulgar, indice, medio, anular, menique. ancho: 1 de frente, -1 volteada, cerca de 0 de canto.
    Los dedos abiertos se dibujan detras de la palma; los doblados, encima, como nudillos."""
    v = v2(-u[1], u[0]) * lado; n = v * ancho; an = np.arctan2(u[1], u[0]); p = lambda x, y: M + (u * x + n * y) * t; n0 = getattr(L, 'n', 0); raiz = ((.82, -.44), (.92, -.14), (.9, .16), (.8, .42)); largo = (.74, .86, .76, .58); rumbo = (-.22, -.05, .10, .28)
    def dedo(b, d, l, r):                                                       # forma de un dedo: grosor propio aunque la mano este de canto
        d = d / np.linalg.norm(d); w = v2(-d[1], d[0]) * r * t; e = b + d * l * t; return curva([b - w, b + (e - b) * .55 - w * .95, e - w * .72, e + d * r * t * .7, e + w * .72, b + (e - b) * .55 + w * .95, b + w])
    g = dedos[0]; L.plano(dedo(p(.28, .26), u * (.25 + .45 * (1 - g)) + n * (.95 - .75 * (1 - g)), .42 + .34 * g, .16), col, an, 6, fig=fig)
    for k in range(4):
        L.n = n0 + 10 + 4 * k; o = dedos[k + 1]
        if o > .35: L.plano(dedo(p(*raiz[k]) - u * .16 * t, u * np.cos(rumbo[k]) + n * np.sin(rumbo[k]) * 1.3, .16 + largo[k] * o, .155), col, an, 6, fig=fig)
    L.n = n0 + 30; L.plano(curva([p(-.15, -.27), p(.35, -.52), p(.86, -.60), p(1.0, -.2), p(.98, .22), p(.84, .56), p(.4, .5), p(-.15, .29)]), col, an, 7, fig=fig)
    for k in range(4):
        L.n = n0 + 40 + 4 * k; o = dedos[k + 1]
        if o <= .35: L.plano(dedo(p(raiz[k][0] + .04, raiz[k][1]), -u, .34, .15), col, an, 5, fig=fig)
    L.n = n0 + 60


def pie(L, M, u, t, col, lado, fig):
    n = v2(-u[1], u[0]) * lado; p = lambda x, y: M + (u * x + n * y) * t
    L.plano(curva([p(-.2, -.35), p(.4, -.4), p(.75, -.1), p(.8, .75), p(.72, 1.55), p(.5, 1.75), p(.18, 1.7), p(.12, .8), p(-.2, .4)]), col, np.arctan2(n[1], n[0]), 8, fig=fig)
    for k in range(4): L.linea(abierta([p(.26 + .13 * k, 1.3), p(.27 + .13 * k, 1.68)]), 4)


def sala(L, g):
    a1, a2 = (np.arctan2(*g[k][0][::-1]) for k in (0, 1)); e = float(np.clip(np.sin(a1) * 90, -90, 90)); f = float(np.clip(np.sin(a2) * 90, -90, 90))
    if VIDA['sala']: e, f = VIDA['sala']
    L.plano([(-9, -9), (560, -9), (500 + e, 470), (-9, 560)], VIOL, .4, 0, luz=NOCHE); L.plano([(-9, -9), (230, -9), (60, 330), (-9, 360)], VERDE, 1.2, 9, 'rayas', NEGRO, 34)
    L.plano([(560, -9), (905, -9), (890, 560), (500 + e, 560)], NOCHE, 1.57, 10, seco=.2); L.plano([(600, 40), (860, 30), (850, 500), (590 + e * .3, 520)], AMAR, 1.57, 9, luz=OCRE, seco=.5)
    L.plano([(905, -9), (1330, -9), (1210 + f, 330), (895, 420)], ROSA, .7, 9, luz=BLANCO, seco=.55); L.plano([(1330, -9), (1609, -9), (1609, 380), (1210 + f, 330)], OCRE, 2.0, 10, 'rayas', ROJO, 40)
    L.plano([(895, 420), (1210 + f, 330), (1609, 380), (1609, 700), (880, 640)], AZUL, .1, 9, luz=CIELO, seco=.5); L.plano([(1420, 350), (1609, 380), (1609, 909), (1480, 909)], NEGRO, 1.4, 9, 'rombos', AMAR, 44)
    L.plano([(-9, 560), (500 + e, 470), (890, 560), (1480, 640), (1500, 909), (-9, 909)], ROJO, .15, 10, 'rombos', NOCHE, 58, luz=hx('9E2A1E'), seco=.35)


def puerta(L, g):
    """La pequena, de espaldas en la puerta: un rombo azul con la columna a la vista."""
    F = 1; q = marco((752, 150), 60); T = lambda x, y: q(x, y)
    L.plano(curva([(*T(-.4, 1.0), 1), T(-1.35, 1.35), T(-.85, 2.3), (*T(-.35, 2.9), 1), T(-1.35, 4.1), (*T(-1.1, 5.1), 1), (*T(1.3, 5.0), 1), T(1.2, 3.9), (*T(.4, 2.9), 1), T(1.05, 2.1), T(1.2, 1.2), (*T(.4, 1.0), 1)]), CIELO, 1.4, 8, luz=AZUL, fig=F); L.plano(curva([(*T(-.4, 2.85), 1), (*T(.45, 2.85), 1), T(1.25, 3.9), (*T(1.35, 5.1), 1), (*T(-1.1, 5.15), 1), T(-1.4, 4.1)]), BLANCO, 1.5, 7, 'rayas', AZUL, 17, fig=F)
    L.linea(abierta([T(.05, 1.0), T(-.12, 1.7), T(.06, 2.8)]), 5); L.linea(abierta([T(-.75, 1.5), T(-.35, 1.75), T(-.45, 2.2)]), 5); L.linea(abierta([T(.75, 1.4), T(.35, 1.7), T(.4, 2.15)]), 5)
    for (d1, d2), s in zip(g, (-1, 1)): A = T(s * 1.05, 1.3); B = A + d1 * 78; C = B + d2 * 72; miembro(L, A, B, 21, 15, CIELO, NOCHE, F, -s); miembro(L, B, C, 16, 10, BLANCO, AZUL, F, s); mano(L, C, d2, 26, BLANCO, -s, F)
    L.plano([T(-.25, .5), T(.25, .5), T(.42, 1.15), T(-.42, 1.15)], CIELO, 1.5, 6, fig=F); L.plano(curva([T(-.75, -.1), T(-.45, -.85), T(.35, -.9), T(.75, -.15), T(.45, .65), T(-.4, .68)]), NEGRO, .6, 6, fig=F); L.plano(curva([T(-.1, -.8), T(.2, -1.45), T(.75, -1.2), T(.55, -.7)]), NEGRO, 1, 6, fig=F)
    for k in (-.4, -.05, .3): L.linea(abierta([T(k, -.75), T(k * 1.5, 0), T(k * .6, .6)]), 3, CIELO)


def sirvienta(L, g):
    """La de la charola: toda cunas; la cabeza es un pico bajo un cono, y el tronco gira sobre la punta de la cintura."""
    F = 2; c = v2(1080, 175); q = marco(c + (24 * VIDA['giro'], 0), 74, -.12 + .22 * VIDA['giro']); T = marco((1070, 300), 100, .10)
    L.plano([T(-.2, 1.55), T(.25, 1.5), T(1.35, 4.2), T(-1.5, 4.3)], VERDE, 1.4, 9, 'rayas', NEGRO, 24, fig=F, luz=AMAR); L.plano([T(.0, 1.5), T(.25, 1.5), T(1.35, 4.2), T(.3, 4.25)], NEGRO, 1.3, 7, seco=.4)
    mt = L.plano([T(-1.35, -.1), T(-.1, .15), T(1.25, -.35), T(.75, .75), T(.18, 1.6), T(-.2, 1.6), T(-.95, .85)], AMAR, .5, 9, luz=VERDE, fig=F); L.plano([T(-1.5, -.2), T(-.1, .15), T(-.25, .9), T(-1.1, 1.1)], VERDE, 2.2, 7, 'puntos', BLANCO, 21, dentro=mt); L.plano([T(.18, .3), T(1.4, -.4), T(.8, .95)], BLANCO, .2, 7, dentro=mt, seco=.55)
    L.linea(abierta([T(.1, .35), T(.4, .85), T(.85, .55), T(.95, .05)]), 6); L.linea(abierta([T(-.95, .3), T(-.75, .9), T(-.25, .8)]), 6)
    ex = []
    for (d1, d2), s in zip(g, (-1, 1)):
        d2 = d2 if s < 0 or VIDA['charola'] else (d2 + v2(.2, -.9)) / np.linalg.norm(d2 + v2(.2, -.9)); A = T(s * 1.15, -.12); l_ = 118 if s > 0 else 74; B = A + d1 * l_; C = B + d2 * l_; n = v2(-d1[1], d1[0]); L.plano([A + n * 24, A - n * 28, B - n * 46, B + d1 * 22, B + n * 40], VERDE if s < 0 else AMAR, np.arctan2(*d1[::-1]), 9, 'rayas', NEGRO if s < 0 else ROJO, 19, fig=F, trans=ROSA)
        miembro(L, B, C, 27, 16, ROSA, VIOL, F, s, .3); mano(L, C, d2, 46 if s > 0 else 32, ROSA, -s, F); ex.append(C + d2 * 58)
    p = ex[1]; L.plano([p + v2(-120, -8), p + v2(125, -26), p + v2(80, 12), p + v2(-75, 22)], BLANCO, 0, 8, seco=.15); L.plano(curva([p + v2(-42, -20), p + v2(-48, -58), p + v2(-5, -80), p + v2(38, -60), p + v2(34, -24)]), AZUL, .5, 7, seco=.2); L.linea(abierta([p + v2(36, -40), p + v2(70, -62), p + v2(78, -84)]), 9); L.linea(abierta([p + v2(-46, -34), p + v2(-82, -52), p + v2(-44, -62)]), 6)
    L.plano([q(-.25, .5), q(.35, .55), T(.25, .08), T(-.22, .12)], ROSA, 1.5, 7, fig=F); L.plano([q(.05, .5), q(.35, .55), T(.25, .08), T(.05, .1)], VIOL, 1.5, 4)
    mp = L.plano([q(-.75, -.4), q(.4, -.62), q(1.45 + VIDA['pico'], .22), q(.5, .28), q(.62, .5), q(.3, .62), q(.36, .95), q(-.35, .8)], ROSA, .5, 0, fig=F, luz=BLANCO); L.plano([q(-.8, -.5), q(-.1, -.6), q(.1, .1), q(-.15, 1), q(-1, 1)], VERDE, 1.4, 6, dentro=mp); L.linea([q(-.75, -.4), q(.4, -.62), q(1.45 + VIDA['pico'], .22), q(.5, .28), q(.62, .5), q(.3, .62), q(.36, .95), q(-.35, .8), q(-.75, -.4)], 9)
    ojo(L, q, .2, -.12, .36, .15, VERDE, mira=VIDA['mira']); ojo(L, q, -.42, .12, .2, -1.1, NEGRO); boca(L, q, .4, .5, .17, -.2)
    L.plano([q(-.95, -.3), q(.62, -.66), q(.1, -1.35), q(-1.5, -2.1)], AZUL, .8, 9, 'zigzag', AMAR, 24, fig=F); L.plano(curva([(*q(-.85, -.2), 1), q(-1.5, .5), (*q(-2.05, 1.75), 1), q(-1.2, 1.4), (*q(-.55, .4), 1)]), NEGRO, 1.2, 7, fig=F)


def fumadora(L, g):
    """La grande: llena el lienzo de arriba abajo. Un hombro es una rueda y el otro una punta; la cara son dos caras que no se ponen de acuerdo."""
    F = 3; c = v2(300, 178); q = marco(c + (46 * VIDA['giro'], 14 * abs(VIDA['giro'])), 118 * (1 + .06 * VIDA['alza']), .06 + .26 * VIDA['giro']); T = marco((300, 400), 120, -.04 - .10 * VIDA['giro'])
    L.plano(curva([q(-1.0, -.7), q(0, -1.35), q(1.1, -.75), q(1.35, .6), (*q(1.75, 2.1), 1), q(.4, 1.9), (*q(-1.65, 2.3), 1), q(-1.35, .5)]), BLANCO, 1.4, 9, 'bordado', AZUL, 42, fig=F, seco=.45)
    L.plano(curva([(*T(-.55, 1.75), 1), T(-1.9, 2.1), T(-2.5, 3.1), (*T(-2.4, 4.4), 1), (*T(1.8, 4.4), 1), T(1.6, 2.7), (*T(.55, 1.75), 1)]), ROJO, 1.3, 10, luz=hx('E0603A'), fig=F); L.plano(curva([T(.3, 2.3), T(1.5, 2.2), T(2.3, 2.9), T(2.3, 3.45), T(1.4, 3.75), T(-.7, 3.7), T(-1.2, 3.1)]), ROJO, .2, 10, 'rayas', AMAR, 30, fig=F, trans=VIOL); L.plano([T(-.5, 2.4), T(.5, 2.9), T(-.6, 3.6), T(-1.5, 3.2)], NEGRO, .8, 7, seco=.45); pie(L, T(2.25, 3.2), v2(.95, .1), 58, ROSA, -1, F)
    tr = curva([(*T(-.35, -.45), 1), T(-1.3, -.35), T(-1.75, .25), T(-1.15, .95), (*T(-.42, 1.75), 1), (*T(.5, 1.8), 1), T(.85, .8), (*T(1.7, -.55), 1), T(.7, -.25), (*T(.35, -.45), 1)]); mt = L.plano(tr, BLANCO, 1.2, 0, 'bordado', OCRE, 40, fig=F, seco=.5)
    L.plano([T(-2, -.6), T(-.3, -.5), T(-.7, .5), T(-.2, 1.9), T(-1.2, 1.9), T(-2, .9)], ROJO, 1.25, 8, 'rayas', AMAR, 24, dentro=mt); L.plano([T(.6, -.5), T(1.9, -.8), T(1.1, .8), T(.55, 1.9), T(.2, 1.4)], AZUL, 2.1, 8, 'puntos', CIELO, 24, dentro=mt)
    L.plano(curva([T(-.62, .35), T(-.2, .1), T(.18, .42), T(.0, .85), T(-.5, .85)]), OCRE, .5, 7, 'bordado', ROJO, 30, dentro=mt); L.plano(curva([(*T(.1, -.12), 1), T(.72, .0), (*T(1.0, .52), 1), T(.45, .62)]), CIELO, .2, 7, dentro=mt); L.linea(np.vstack([tr, tr[:1]]), 10, duda=1)
    L.plano([T(-.55, 1.62), T(.62, 1.66), T(.6, 1.98), T(-.6, 1.95)], AMAR, 0, 8, 'rombos', NEGRO, 22, fig=F)
    L.plano([q(-.32, .85), q(.2, .95), T(.42, -.28), T(-.4, -.25)], ROSA, 1.5, 8, fig=F, luz=BLANCO); L.plano([q(.0, .85), q(.2, .95), T(.42, -.28), T(.05, -.25)], NEGRO, 1.5, 5, seco=.45)
    k = VIDA['cara']; u, z = min(k, 1), max(k - 1, 0); ab = VIDA['boca']; cae = lambda y: y + .52 * ab * min(max((y - .45) / .7, 0), 1.2); qi = lambda x, y: q(x - .16 * z, cae(y) - .20 * z); qd = lambda x, y: q(x + .20 * z, cae(y) + .24 * z); qb = lambda x, y: q(x + .20 * z, y + .24 * z); me = lambda p, o: p + (np.array(o) - p) * u      # 0: una sola cara tranquila; 1: dos caras; mas de 1: se separan
    n0 = getattr(L, 'n', 0)
    if z > .02: L.plano(curva([q(-.75, -.9), q(.7, -.9), q(1.0, .3), q(.55, cae(1.1)), q(-.3, cae(1.1)), q(-.85, .2)]), NEGRO, 1.2, 0, fig=F, seco=.1)
    L.n = n0 + 1
    iz = curva([(*qi(.08, -1.1), 1), qi(-.55, -1.0), qi(-.95, -.3), qi(-.72, .55), (*qi(-.05, 1.15), 1), qi(-.02, .6), (*qi(-.3, .32), 1), qi(.05, -.2)])
    despierta = [(.02, -1.0, 1), (.6, -.95), (.92, -.45), (.72, -.1, 1), (1.18, .42, 1), (.78, .5, 1), (.86, .72), (.62, .82), (.6, 1.12), (-.05, 1.15, 1), (-.28, .34, 1), (.05, -.2)]; calma = [(.02, -1.0), (.56, -.98), (.95, -.42), (.96, -.15), (.95, .12), (.9, .35), (.82, .55), (.68, .75), (.42, 1.0), (-.05, 1.15), (-.28, .34), (.05, -.2)]
    de = curva([(*qd(*me(np.array(c), d[:2])), *d[2:]) for c, d in zip(calma, despierta)])
    L.plano(iz, ROSA, 1.2, 8, fig=F, luz=BLANCO); L.plano(de, me(ROSA, CIELO), .9, 8, fig=F, luz=me(BLANCO, AZUL)); L.plano([qi(-.92, .1), qi(-.45, .25), qi(-.3, .85), qi(-.7, .6)], ROJO, 1, 4, seco=.7)
    ojo(L, qi, -.42, -.32, .30 + .05 * z, -.25 * u, NEGRO, abre=VIDA['abre'] * VIDA['ojos'][0], mira=VIDA['mira']); ex, ey, et, eg = me(np.array([.44, -.32, .30, 0.]), (.44, .02, .44, .42)); ojo(L, qd, ex, ey, et + .12 * z, eg + .5 * z, me(NEGRO, ROJO), abre=VIDA['abre'] * VIDA['ojos'][1], mira=VIDA['mira']); bx, by, bt, bg = me(np.array([.06, .80, .24, 0.]), (.22, .82, .26, -.18)); grito(L, qb, bx - .10 * ab, by - .10 * ab, bt + .05 * z + .06 * ab, bg - .5 * z * (1 - ab), ab); L.linea(abierta([q(-.3, .33), q(-.18, .5), q(.02, .44)]), 7)
    L.plano(curva([(*q(-1.0, -.55), 1), q(-.4, -.95), q(.3, -1.0), (*q(1.0, -.7), 1), q(.75, -1.6), q(.0, -1.85), q(-.8, -1.5)]), AMAR, .1, 9, 'rayas', ROJO, 23, fig=F)
    for s in (-1, 1): z = [q(s * (1.12 + .05 * k) + (.17 if k % 2 else -.17), .05 + .24 * k) for k in range(12)]; L.linea(z, 15); L.linea(z, 3, CIELO); L.plano(curva([q(s * .95, .55), q(s * 1.13, .85), q(s * .95, 1.2), q(s * .78, .85)]), OCRE, 1, 6)
    for (d1, d2), s in zip(g, (-1, 1)):
        A = T(-1.35, .1) if s < 0 else T(1.5, -.35); la, lb = VIDA['largo'][s > 0]; B = A + d1 * (150 if s < 0 else 165) * la; C = B + d2 * 150 * lb; miembro(L, B, C, 44, 27, ROSA if s < 0 else BLANCO, VIOL if s < 0 else GRIS, F, s, .4, trans=OCRE); miembro(L, A, B, (80 if s < 0 else 44) * (1 + .45 * VIDA['alza']), 46, BLANCO, CIELO, F, -s, .55, dib='rayas' if s < 0 else 'bordado', dc=GRIS if s < 0 else AZUL, paso=26 if s < 0 else 34, trans=AMAR); h = VIDA['manos'] and VIDA['manos'][s > 0]; (mano(L, C, d2, 72 if s < 0 else 78, ROSA if s < 0 else BLANCO, -s, F) if not h else mano_viva(L, C, h[0], 90 if s < 0 else 98, ROSA if s < 0 else BLANCO, -s, F, h[1], h[2]))
        for e in (.82, .92): z = B + (C - B) * e; n = v2(-d2[1], d2[0]) * 32; L.linea([z - n, z + n], 8, AMAR)
    for k in range(8): t = k / 7 * 2 - 1; L.plano(curva([T(.5 * t, -.2 + .34 * (1 - t * t)) + v2(np.cos(z), np.sin(z)) * 12 for z in np.linspace(0, 6.28, 6)[:-1]]), ROJO if k % 2 else AMAR, 0, 4, seco=0)


def durmiente(L, g):
    """La que se ve de frente y de espalda. Los brazos de la persona son sus piernas: si los levantas, ella patea el techo."""
    F = 4; hip = v2(1215, 735); tr = curva([(*v2(800, 720), 1), v2(905, 640), v2(1010, 690), (*v2(1090, 650), 1), v2(1250, 590), v2(1370, 690), v2(1330, 850), v2(1190, 895), (*v2(1080, 800), 1), v2(960, 880), (*v2(830, 850), 1)])
    for k, ((d1, d2), s) in enumerate(zip(g, (-1, 1))):
        d1 = v2(d1[0] * .75 + .12 * s, min(d1[1], .25) - .75); d1 /= np.linalg.norm(d1); d2 = v2(d2[0] + .25 * s, d2[1] - .15); d2 /= np.linalg.norm(d2); d1, d2 = VIDA['piernas'][k] if VIDA['piernas'] else (d1, d2); A = hip + v2(95 * s - 10, -35); B = A + d1 * (250 if s < 0 else 285); C = B + d2 * (215 if s < 0 else 245)
        miembro(L, B, C, 52, 30, BLANCO if s < 0 else CIELO, GRIS if s < 0 else NOCHE, F, s, .35, trans=ROSA); miembro(L, A, B, 92, 52, BLANCO if s < 0 else CIELO, NEGRO if s < 0 else AZUL, F, -s, .4, dib=None if s < 0 else 'rayas', dc=BLANCO, paso=30, trans=AMAR if s < 0 else VERDE, seco=.45); pie(L, C, d2, 62, ROSA, s, F)
        n = v2(-d2[1], d2[0]) * 36; z = C - d2 * 16; L.linea([z - n, z + n], 10, ROJO)
    mt = L.plano(tr, BLANCO, .1, 0, fig=F, seco=.55); L.plano([(790, 730), (930, 700), (1010, 780), (1085, 805), (960, 900), (800, 900)], AZUL, .3, 8, 'bordado', BLANCO, 36, dentro=mt); L.plano([(1070, 640), (1240, 700), (1200, 910), (1060, 820)], NEGRO, 1.2, 8, seco=.45, dentro=mt); L.plano([(1240, 700), (1400, 600), (1420, 800)], CIELO, .8, 7, dentro=mt, luz=BLANCO)
    L.plano(curva([v2(880, 668), v2(935, 648), v2(978, 688), v2(940, 742), v2(885, 728)]), AMAR, .4, 7, 'rayas', ROJO, 17, dentro=mt); L.plano(curva([(*v2(960, 800), 1), v2(1030, 792), v2(1040, 850), v2(985, 862)]), OCRE, .6, 7, dentro=mt); L.linea(np.vstack([tr, tr[:1]]), 11, duda=1); L.linea(abierta([(1085, 655), (1130, 730), (1085, 800)]), 8); L.linea(abierta([(1290, 640), (1262, 730), (1300, 820)]), 7)
    q = marco((722, 770), 96, -.95 + .18 * VIDA['giro'], -1)
    for P, col, so, l in (([(850, 700), (760, 622), (640, 640)], CIELO, NOCHE, 1), ([(850, 850), (765, 905), (640, 893)], BLANCO, GRIS, -1)):
        A, B, C = map(lambda p: v2(*p), P); miembro(L, A, B, 42, 32, col, so, F, l, .5, trans=VERDE); miembro(L, B, C, 32, 20, col, so, F, l, .3, trans=VERDE); mano(L, C, (C - B) / np.linalg.norm(C - B), 50, ROSA, -l, F)
    L.plano(curva([q(-.4, -1.0), q(-1.2, -.9), q(-1.5, .2), q(-1.05, 1.1), q(-.55, .7), q(-.5, -.3)]), NEGRO, .4, 8, fig=F)
    for k in range(4): L.linea(abierta([q(-.45 - .13 * k, -.95), q(-.9 - .13 * k, -.2), q(-.75 - .1 * k, .75)]), 3, CIELO)
    ca = curva([q(-.6, -.6), q(.1, -1.0), q(.5, -.7), (*q(.5, -.2), 1), (*q(.98, .25), 1), (*q(.55, .36), 1), q(.7, .6), q(.45, .8), q(.3, 1.1), q(-.4, .85)]); mc = L.plano(ca, ROSA, .6, 0, fig=F, luz=BLANCO); L.plano([q(-.9, -1), q(.0, -1.1), q(.12, -.1), q(-.12, .4), q(.1, 1.3), q(-.9, 1.2)], AZUL, 1.1, 6, dentro=mc, luz=CIELO); L.linea(np.vstack([ca, ca[:1]]), 9)
    ojo(L, q, .28, -.22, .3, .1, cerrado=True); ojo(L, q, -.3, .12, .27, -.4, AMAR, abre=VIDA['abre']); boca(L, q, .45, .62, .22, -.3)


def naturaleza(L):
    c = v2(640, 610); L.plano(curva([c + v2(np.cos(z) * 78, np.sin(z) * 24) for z in np.linspace(0, 6.28, 10)[:-1]]), BLANCO, 0, 7, seco=.2)
    for x, y, k in ((-30, -6, OCRE), (6, 3, ROJO), (36, -7, VERDE)): L.plano(curva([c + v2(x + np.cos(z) * 16, y + np.sin(z) * 13) for z in np.linspace(0, 6.28, 7)[:-1]]), k, 1, 5, seco=0)


def escena(nom, puer, sirv, fum, dur, semilla):
    L = Pintura(semilla); sala(L, gesto(dur)); puerta(L, gesto(puer)); sirvienta(L, gesto(sirv)); durmiente(L, gesto(dur)); fumadora(L, gesto(fum)); naturaleza(L); i = L.fin()
    d = AQUI / 'mujeres_pintadas'; d.mkdir(exist_ok=True); cv2.imwrite(str(d / f'{nom}.png'), i); return i


ESCENAS = [('grupo_1', 9, 26, 145, 9, 4), ('grupo_2', 26, 33, 26, 33, 11), ('grupo_3', 145, 9, 9, 26, 23)]
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: list(ex.map(escena, *zip(*ESCENAS)))
