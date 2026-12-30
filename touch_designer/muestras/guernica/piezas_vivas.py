"""Las piezas de Guernica que nunca quedan de estampa: el gesto de la persona las reacomoda, como en Mujeres de Argel, y ahi se quedan hasta el gesto siguiente.
  1 SUBE   los dos brazos arriba        todo mira al cielo: la madre levanta la cara, el caballo abre la quijada, el fuego crece
  2 ABRE   los brazos a los lados       interior y exterior a la vez: la casa se abre; los ninos se tapan los ojos
  3 PARTE  un brazo arriba, otro abajo  de frente y de perfil: las mitades se deslizan y algun trozo vuelve a ser lo que era
  4 PARTE AL OTRO LADO                lo mismo en espejo: cada brazo tiene su respuesta (Mariano, 29-dic-2026)
Ademas cada figura gira hacia la luz, a su propio paso. Nada oscila: quieta la persona, quieto el cuadro.
Fuentes: Zervos 1935 («terminado, sigue cambiando segun quien lo mira»); video 1, 0:16-0:25 (varios puntos de vista a la vez); video 2, 8:36 (dentro y fuera), 4:51 (la guerra viene del cielo).
Los reacomodos son propuesta nuestra. Usa los dibujos de rompecabezas, piedad, visitas y cuerpo_caballo sin modificarlos."""
import cv2, numpy as np
import prueba_transforma as P, rompecabezas as Q, cuerpo_caballo as Y, piedad as V, visitas as I
from prueba_transforma import E, X
suave = lambda x: (lambda z: z * z * (3 - 2 * z))(float(np.clip(x, 0, 1)))
FIG = dict(centro=0., derecha=.12, madre=.22, caballo=.05, muro=.34, llave=.45, votos=.3, consejo=.55, vecina=.2, reparte=.6, mano=.5, cara=0.)      # segundos que tarda cada quien en contestar el gesto
PASO = dict(centro=.22, derecha=.35, madre=.55, caballo=.30, muro=.45, llave=.9, votos=.18, consejo=.7, vecina=.25, reparte=.8, mano=.4, cara=.14)          # que tan rapido gira hacia la luz
I2 = np.array([[1., 0, 0], [0, 1., 0]])
def af(p, d=(0, 0), r=0., sx=1., sy=None):
    """Girar y crecer alrededor de p, y luego correrse d."""
    sy = sx if sy is None else sy; c, s = np.cos(r), np.sin(r); M = np.array([[c * sx, -s * sy], [s * sx, c * sy]]); p = np.asarray(p, float); return np.hstack([M, (p + d - M @ p)[:, None]])
def por(A, B): return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])
def va(A, p): return A[:, :2] @ np.asarray(p, float) + A[:, 2]

# ---------------------------------------------------------------- figuras que ya vienen en trozos
def _nino(x, y):
    l = -1. if x < 0 else 1.; lejos = abs(x) > 95
    if y > 95: return (l * 12, 24, l * .06, 1.04, 1.04, 0), (l * 26, 6, 0, 1.06, 1.06, 0), (l * -10, 16 * l, .05, 1.04, 1.04, float(not lejos and x > 0))
    if lejos: return (l * 26, -74, l * .42, 1.14, 1.14, 0), (-l * 92, -4, -l * .38, 1.12, 1.12, 0), (l * 14, -62 * l, l * .3, 1.1, 1.1, 0)
    if y < -125: return (l * 14, -44, l * .20, 1.06, 1.06, 0), (0, 16, 0, .96, .96, 0), (l * 8, 44 * l, .10, 1.05, 1.05, 0)
    return (l * 20, -14, -l * .10, 1.06, 1.06, 0), (l * 4, 14, l * .06, .96, .96, 0), (l * 12, 48 * l, .10 * l, 1.08, 1.08, 0)
def _rodillas(x, y):
    if y < -90: return (10 - y * .12, -66, .22, 1.1, 1.1, 0), (8, 44, -.22, .98, .98, 0), (-24 if x < 0 else 30, -30 if x < 0 else 34, .12, 1.06, 1.06, 0)
    if y < 125: return (-12 if x < 0 else 34, -22, .10, 1.06, 1.06, 0), (-x * .2, 14, -.10, 1.04, 1.04, 0), (0, -44 if x < 0 else 40, -.10, 1.05, 1.05, float(-60 < x < 60))
    return (np.sign(x) * 16, 12, 0, 1.03, 1.03, 0), (-x * .1, 0, 0, 1.03, 1.03, 0), (0, -20 if x < 0 else 16, .04, 1.03, 1.03, 0)
def _casa(x, y):
    f = -1 if y < -90 else 1 if y > 90 else 0
    return ((x * .10, -52 if f < 0 else 8, x * .0009, 1.05, 1.05, 0), (x * .30, 10 * f, x * .0005, 1.02, 1.05, float(abs(x) < 60 and f >= 0)),      # se abre y en el hueco esta otra vez la llave
            (-46 * f - 8, 6, -.05, 1.04, 1.04, 0))
def _fuego(x, y):
    alto = y < -60
    return (x * .06, -34 if alto else 0, x * .0012, 1.05, 1.42 if alto else 1.05, 0), (x * .10, 0, 0, 1.05, 1.05, float(alto)), (-44 if alto else -8, -10, -.30 if alto else 0, 1.08, 1.2 if alto else 1., 0)      # al abrir los brazos, las llamas vuelven a ser manos
def _gira(x, y, p, a, dx=0, dy=0): c, s = np.cos(a), np.sin(a); u, v = x - p[0], y - p[1]; return c * u - s * v + p[0] - x + dx, s * u + c * v + p[1] - y + dy, a
def _caballo(x, y):
    n = (90, 120)
    if y > 100: q = (_gira(x, y, (90, 60), -.24 if x < 60 else 0, 0, 26 if x < 60 else 6), _gira(x, y, n, .02, 10, 8), _gira(x, y, n, -.10, -36 if x < 60 else 20, 14)); f = (0, 0, 0)
    elif y < -125: q = (_gira(x, y, n, .20, 0, -18), _gira(x, y, n, -.05, x * .22, -20), _gira(x, y, n, .10, 40, -6)); f = (0, 0, 0)
    else: q = (_gira(x, y, n, .20, 0, -14), _gira(x, y, n, -.12, x * .10, 6), _gira(x, y, n, .06, 34 if x > 0 else -26, -20 if x > 0 else 26)); f = (0, 0, float(0 < x < 100))      # al partirse, en el ojo del caballo se ve al nino que era
    return tuple((*a, 1.05, 1.05, b) for a, b in zip(q, f))
def espejo(f, x, y):
    """Los tres gestos y el cuarto: partir hacia el otro lado."""
    a = f(x, y); dx, dy, r, sx, sy, v = f(-x, y)[2]; return (*a, (-dx, dy, -r, sx, sy, v))
POSE = dict(muro=_nino, derecha=_nino, centro=_rodillas, llave=_casa, votos=_fuego)
ENTERA = dict(centro=((-16, -20, .05), (10, 12, -.05), (-22, 0, .08)), derecha=((12, -26, -.05), (26, 6, .05), (-18, 10, -.09)), muro=((0, 26, .04), (-16, 12, -.05), (20, 10, .08)), llave=((0, -8, 0), (0, 0, 0), (-10, 0, -.03)), votos=((0, -6, 0), (0, 0, 0), (-10, 0, -.02)),
              caballo=((-10, 6, 0), (16, 10, 0), (-20, 0, .03)), madre=((0, 0, 0), (-8, 0, -.02), (10, 0, .03)), vecina=((-16, -20, .04), (-34, 8, -.08), (-22, 14, .10)), reparte=((-10, -26, .03), (-34, 0, 0), (6, -12, -.05)), consejo=((0, 0, 0),) * 3, mano=((0, 0, 0),) * 3, cara=((0, -8, .05), (0, 6, -.05), (-12, 0, .10)))
ENTERA = {n: (*v, (-v[2][0], v[2][1], -v[2][2])) for n, v in ENTERA.items()}
SIGUE = dict(centro=(16, 12, .07), derecha=(18, 12, .08), muro=(16, 10, .07), llave=(8, 5, .015), votos=(12, 8, .03), caballo=(20, 16, .09), madre=(8, 6, .03), vecina=(12, 14, .08), reparte=(16, 8, .05), consejo=(8, 6, .02), mano=(10, 10, .20), cara=(16, 12, .10))      # hacia la luz
PIE = dict(centro=(585, 860), derecha=(1010, 880), muro=(300, 420), llave=(1346, 560), votos=(1330, 430), caballo=(930, 480), madre=(210, 800), vecina=(1190, 390), reparte=(1300, 900), consejo=(1400, 780), mano=(1330, 860), cara=(806, 470))
def entera(n, W, luz, am=1.):
    """El movimiento de la figura completa: su lugar en cada gesto y su giro hacia la luz."""
    w = np.asarray(W[0][1:]) * am; d = w @ np.array(ENTERA[n]); fx, fy, fr = SIGUE[n]; return af(PIE[n], (d[0] + fx * luz[0] * am, d[1] + fy * luz[1] * am), d[2] + fr * luz[0] * am)

class Tex:
    """Un pedazo pintado: color ya multiplicado por su transparencia, y donde va."""
    def __init__(s, a, o): s.a, s.o = np.ascontiguousarray(a, 'float32'), np.array(o, float)
class Viva(Q.Cosa):
    """Un rompecabezas que ya llego y sigue cambiando. Devuelve pedazos con su lugar; quien los pone es el motor."""
    def __init__(s, nom, oscuro):
        super().__init__(nom, oscuro); s.chica = Tex(cv2.GaussianBlur(s.caras[0], (0, 0), .7), (-Q.R, -Q.R)); s.tex = [[Tex(l, t['esq']) for l in t['lados']] for t in s.trozos]; f = POSE[nom]; s.pose = [np.array(espejo(f, *t['cen'])) for t in s.trozos]; s.pose3 = [np.array(espejo(_caballo, *t['cen'])) for t in s.trozos] if s.p2 is not None else None
        arriba = lambda t: nom in ('muro', 'derecha') and abs(t['cen'][0]) > 95 and t['cen'][1] < 95; s.orden = sorted(range(len(s.trozos)), key=lambda k: (arriba(s.trozos[k]), -s.trozos[k]['orden']))      # las manos van encima de la cara
    def piezas(s, T, otra, W, luz, am, W3=None, luz3=None, copia=False):
        """T: 0 pequeno, 1 grande, 2 caballo en el muro, 3 caballo al centro. am: cuanto de la vida propia ya esta despierta. copia: solo el trozo que esta en otra figura (se pinta aparte, junto con ella)."""
        G1 = entera(s.nom, W, luz, 1.)
        if T <= 0: return [] if copia else [(s.chica, por(G1, np.array([[s.k0, 0, s.p0[0]], [0, s.k0, s.p0[1]]])))]
        R = []; g3 = suave((T - 2) / 1.) if T > 2 else 0.; G3 = entera('caballo', W3, luz3, 1.) if T > 2 else None
        for k in s.orden:
            t = s.trozos[k]; vaj = otra is not None and k == s.viaja
            if copia and not vaj or vaj and not copia and T <= 1: continue
            o = t['orden'] * .5; g = suave((T - o) / .32); f = 0. if k == s.queda else suave((T - .16 - o) / .34); fuera = (t['cen'] - s.imp) / max(t['dist'], 1); golpe = float(np.clip(T / .04, 0, 1)); esc = s.k0 + (s.k1 * t['mas'] - s.k0) * g
            fin = (otra if vaj else s.p1 + t['cen'] * s.k1) + fuera * t['empuja'] * (0 if vaj else 1); cara = int(f > .5); ancho = abs(np.cos(np.pi * f)); c = (s.p0 + t['cen'] * s.k0 + fuera * 4 * golpe) * (1 - g) + fin * g - np.array([0, t['vuelo']]) * np.sin(np.pi * g); an = t['gira'] * g + t['tuerce'] * np.sin(np.pi * g)
            if T > 1 and s.p2 is not None and not (vaj and copia):
                o = t['orden'] * .5; g2 = suave((T - 1 - o) / .4); f2 = suave((T - 1.05 - o) / .4); fin2 = s.p2 + t['cen'] * s.k2 + fuera * t['empuja'] * .6; c = c * (1 - g2) + fin2 * g2 - np.array([0, t['vuelo2']]) * np.sin(np.pi * g2); esc += (s.k2 * 1.02 - esc) * g2; an = an * (1 - g2) + t['gira2'] * g2 + .5 * t['tuerce'] * np.sin(np.pi * g2)
                if f2 > 0: ancho = abs(np.cos(np.pi * f2)); cara = 2 if f2 > .5 else cara
            w = np.asarray(W[k % 4][1:]) * am; p = s.pose[k]; G = G1; e0 = s.k1
            if T > 1 and s.p2 is not None and not (vaj and copia): p = p + (s.pose3[k] - p) * suave(T - 1); e0 = s.k2
            if T > 2 and not (vaj and copia):                                              # cruza del muro al centro: es el mismo caballo, no otro
                h = suave((T - 2 - .45 * t['orden']) / .55); fin3 = np.array(Y.C, float) + t['cen'] * Y.K + fuera * 3; c = c * (1 - h) + fin3 * h + np.array([0, -70. + 150 * (k % 2)]) * np.sin(np.pi * h); esc += (Y.K * 1.03 - esc) * h; an = an * (1 - h) + .4 * t['tuerce'] * np.sin(np.pi * h); w = w * (1 - h) + np.asarray(W3[k % 4][1:]) * h; e0 = e0 + (Y.K - e0) * h; G = G1 * (1 - h) + G3 * h
            v = w @ p; q = w.sum(); otra_cara = 0 if s.nom in ('muro', 'derecha', 'centro', 'llave', 'votos') and T <= 1 else 1; fl = suave(v[5])
            if v[5] > 0 and cara != otra_cara and t['area'][otra_cara] > 5000: ancho *= abs(np.cos(np.pi * fl)); cara = otra_cara if fl > .5 else cara
            c = c + e0 * v[:2]; an += v[2]; sx, sy = esc * (1 + v[3] - q), esc * (1 + v[4] - q); ej = np.arctan2(*fuera[::-1]); e1 = np.array([np.cos(ej), np.sin(ej)]); S = np.eye(2) + (max(ancho, .24) - 1) * np.outer(e1, e1); r = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]) @ np.diag([sx, sy]) @ S; R.append((s.tex[k][cara], por(G, np.hstack([r, (c - r @ t['cen'])[:, None]]))))
        return R
def todas(oscuro): C = {n: Viva(n, oscuro) for n in Q.COSAS}; return C, {a: C[b].destino() for (a, _), b in Q.CAMBIO.items()}

# ---------------------------------------------------------------- figuras que venian enteras: se separan por partes con sentido
def separa(L, n, f, a, suelto, mapa):
    """Pinta f una vez y reparte sus trazos en capas. mapa: {parte: indices de trazo}; lo que no se nombra va a la primera."""
    de = {k: p for p, ks in mapa.items() for k in ks}; prim = next(iter(mapa)); r = {p: [] for p in mapa}
    for fondo in (0., 255.):
        B = {p: np.full((900, 1600, 3), fondo, 'float32') for p in mapa}; hondo, k = [0], [0]; viejos = []
        def envuelve(g):
            def h(*x, **y):
                if hondo[0]: return g(*x, **y)
                p = de.get(k[0], prim); hondo[0] += 1; L.i = B[p]
                try: return g(*x, **y)
                finally: B[p] = L.i; hondo[0] -= 1; k[0] += 1
            return h
        L.n, L.suelto = n, suelto; L.plano, L.linea = envuelve(L.plano), envuelve(L.linea)
        for m, q in ((E, 'miembro'), (E, 'mano'), (E, 'ojo'), (E, 'dientes'), (X, 'telefono')): viejos.append((m, q, getattr(m, q))); setattr(m, q, envuelve(getattr(m, q)))
        try: f(L, *a)
        finally: del L.plano, L.linea; [setattr(*v) for v in viejos]
        for p in mapa: r[p].append(B[p])
    o = {}
    for p, (x, y) in r.items():
        A = 1 - (y - x).mean(2, keepdims=True) / 255.; v, h = np.nonzero(A[..., 0] > .003); z = np.s_[max(v.min() - 1, 0):v.max() + 2, max(h.min() - 1, 0):h.max() + 2]; o[p] = Tex(np.dstack([x[z], A[z]]), (z[1].start, z[0].start))
    return o
def _sin(q, f):
    """Llama a f sin que dibuje una parte."""
    def g(L, *a):
        v = getattr(Q, q); setattr(Q, q, lambda *x, **y: None)
        try: f(L, *a)
        finally: setattr(Q, q, v)
    return g
lomo, mesa = _sin('caballo', Y.cuerpo), _sin('garra', Q.consejo)
def veto(L): Q.garra(L, 1500 - Q.CX, 250 - Q.CY, 2.75, 66, (Q.CR, Q.PA, Q.NE), ((-.36, .8, -.2), (0, 1.1, 0), (.38, .8, .25)))
def recibo_mano(L): E.miembro(L, (1330, 860), (1240, 850), (1168, 800), 32, 26, 19, E.PLATA, E.CREMA, 9); E.mano(L, (1166, 790), -1.9, 42, .3, E.CREMA, 1, 6)
r_ = range
SEPARA = dict(madre=(700, E.madre, (1.,), 1., dict(espalda=(0, 1, 2), regazo=(3,), hijo=r_(4, 10), bracito=(10, 11), cabeza=r_(12, 23), brazo=(23, 24))), manto=(1600, V.manto, (), 1.6, dict(espalda=(0, 1, 6, 7, 8, *r_(11, 21)), regazo=(2, 3, 9, 10), velo=(4, 5), brazo=(21, 22))),
              halo=(1600, V.halo, (), 1.6, dict(todo=())), vecina=(1700, I.vecina, (), 1.6, dict(hombro=(0,), brazo=(1, 2, 3), cabeza=r_(4, 11))), reparte=(1750, I.reparte, (), 1.6, dict(pecho=r_(0, 7), cabeza=r_(7, 14))), veto=(260, veto, (), 1.6, dict(todo=())), mano=(1300, recibo_mano, (), 1.6, dict(todo=())), venda=(900, P.recibo, ((590., 170.), 1., 1.), 1.6, dict(todo=())))
# parte: (donde gira, sube, abre, parte, hacia la luz), cada una (dx, dy, giro, escala)
PARTES = dict(
    madre=dict(espalda=((180, 800), (0, -14, .02, 1.02), (-12, 0, -.03, 1.03), (6, 0, .04, 1.), .02), regazo=((210, 800), (0, 0, 0, 1.), (0, 0, 0, 1.03), (0, 0, 0, 1.), 0), hijo=((250, 690), (26, -34, -.10, 1.04), (18, 14, .06, 1.), (0, -12, -.14, 1.04), .03), bracito=((300, 690), (18, -20, -.5, 1.05), (20, 10, .35, 1.1), (0, -8, .55, 1.), .06),
               cabeza=((300, 590), (-6, -26, -.92, 1.06), (-14, 16, .10, 1.), (4, -8, -.42, 1.04), .13), brazo=((120, 690), (14, -26, -.30, 1.04), (10, 14, .12, 1.10), (0, -30, -.52, 1.04), .05)),      # la madre que grita al cielo
    vecina=dict(hombro=((1210, 340), (0, 0, 0, 1.),) + ((0, 0, 0, 1.),) * 2 + (0,), brazo=((1150, 330), (0, -8, .22, 1.18), (0, 0, -.62, 1.12), (0, 0, -1.05, 1.), .22), cabeza=((1180, 290), (-6, -14, .16, 1.06), (-12, 0, -.16, 1.04), (-6, 12, -.34, 1.), .12)),
    reparte=dict(pecho=((1300, 900), (0, 0, .04, 1.05), (0, 0, 0, 1.03), (0, 0, -.05, 1.), .02), cabeza=((1400, 860), (4, -20, -.34, 1.02), (26, 0, .22, 1.), (0, -8, .55, 1.), .12)))
MANTO = dict(espalda='espalda', regazo='regazo', velo='cabeza', brazo='brazo')
PARTES = {n: {p: (c, a, b, d, (-d[0], -d[1] * .7, -d[2] * .8, d[3]), s) for p, (c, a, b, d, s) in v.items()} for n, v in PARTES.items()}
def parte(n, p, W, luz, k, am):
    c, *g, s = PARTES[n][p]; w = np.asarray(W[k % 4][1:]) * am; v = w @ np.array(g); return af(c, v[:2], v[2] + s * luz[0] * am, 1 + v[3] - w.sum())
