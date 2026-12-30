"""Guernica en vivo, cuarta version: nada se queda quieto mientras la persona se mueve, y hay un solo caballo.
Pedido de Mariano tras probarla (29-dic-2026): «deberia existir mas movimiento en cada objeto, personaje; en algun punto todo se queda estatico», y el caballo repetido «es redundante».
La historia y sus ritmos son los de guernica_cuatro.py, que no se toca. Lo nuevo esta en touch_designer/muestras/guernica/piezas_vivas.py

  .venv/bin/python mcp_server/guernica_movimiento.py     (mismas opciones que guernica_viva.py)"""
from collections import deque
import guernica_viva as G, guernica_cuatro as C4
from guernica_viva import np, cv2, H, W, HI, HD, shared_memory
from guernica_cuatro import golpe, pesa, asoma, jala, circulo
import piezas_vivas as Z
FIGS = tuple(Z.FIG); G.CUESTA = dict(G.CUESTA, votos=3000.)


def pintor(oscuro, tubo, nombre):
    import prueba_transforma as P, pinceladas as R, cuerpo_caballo as Y, visitas as I
    from concurrent.futures import ThreadPoolExecutor
    from prueba_transforma import E, X, Vivo
    cv2.setNumThreads(1); hilos = ThreadPoolExecutor(5); mem = shared_memory.SharedMemory(nombre); sale = np.ndarray((H, W, 3), 'uint8', mem.buf); L = Vivo.nuevo(oscuro, 1.6); trama = np.repeat(L.trama[..., None], 3, 2).astype('float32')
    def cuerpo(L, u):
        g = E.miembro, E.mano, E.foco; E.miembro = E.mano = E.foco = lambda *a, **k: None
        try: E.protagonista(L, u, ((0, 0), (1, 1)), ((0, 0), (1, 1)))
        finally: E.miembro, E.mano, E.foco = g
    F = {n: Z.separa(L, *v) for n, v in Z.SEPARA.items()}
    def lleno(t): a = np.zeros((H, W, 4), 'float32'); y, x = (int(v) for v in t.o[::-1]); a[y:y + t.a.shape[0], x:x + t.a.shape[1]] = t.a; return a
    def zona(*A): y, x = np.nonzero(np.max([a[..., 3] for a in A], 0) > .003); return np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    par = lambda a, z: (a[z][..., :3].copy(), a[z][..., 3:].copy())
    c0, c1 = Z.separa(L, 1000, cuerpo, (0.,), .5, dict(cara=(), pelo=range(11), torso=range(11, 18))), Z.separa(L, 1000, cuerpo, (1.,), 1.6, dict(cara=(), pelo=range(11), torso=range(11, 18)))
    lo, m0, m1 = (lleno(Z.separa(L, n, f, a, 1.6, dict(todo=()))['todo']) for n, f, a in ((1050, Z.lomo, ()), (200, Z.mesa, (0., 0.)), (200, Z.mesa, (0., 1.)))); f0, f1, to = lleno(c0['cara']), lleno(c1['cara']), lleno(c1['torso'])
    zc, zt, zm = zona(f0, f1), zona(to, lo), zona(m0, m1); REP = dict(cara=R.Repinta(par(f0, zc), R.pasos(L, 1000, cuerpo, (1.,), 1.6, zc, 4, 21), 7, par(f1, zc)), torso=R.Repinta(par(to, zt), R.pasos(L, 1050, Z.lomo, (), 1.6, zt), 11), mesa=R.Repinta(par(m0, zm), R.pasos(L, 200, Z.mesa, (0., 1.), 1.6, zm), 13)); ZO = dict(cara=zc, torso=zt, mesa=zm); FIN = dict(cara=(f0, f1), torso=(to, lo), mesa=(m0, m1)); FIN = {n: [Z.Tex(a[ZO[n]], (ZO[n][1].start, ZO[n][0].start)) for a in v] for n, v in FIN.items()}; ya = {}
    def rep(n, u):
        """Repintada de un estado a otro, como pedazo que ademas puede moverse."""
        u = round(u, 3)
        if u <= 0 or u >= 1: return FIN[n][int(u >= 1)]
        if ya.get(n, (None,))[0] != u: ya[n] = (u, Z.Tex(np.dstack(REP[n](u)), (ZO[n][1].start, ZO[n][0].start)))
        return ya[n][1]
    L.i = L.base0.copy(); L.n, L.suelto = 0, 1.6; P.lugar(L); lugar = L.i.copy(); C, D = Z.todas(oscuro); base = np.empty_like(lugar); listo = {}
    def calcula(q):
        """Un pedazo ya girado y en su lugar. Si no cambio, sirve el anterior."""
        t, A, lim, op = q; b = np.round(A, 3).tobytes() + repr((lim, round(op, 3))).encode(); v = listo.get(id(t))
        if v is not None and v[0] is t and v[1] == b: return v[2]
        A = np.hstack([A[:, :2], (A[:, :2] @ t.o + A[:, 2])[:, None]]); h, w = t.a.shape[:2]; e = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ A[:, :2].T + A[:, 2]; a = np.maximum(np.floor(e.min(0)).astype(int) - 1, 0); z = np.minimum(np.ceil(e.max(0)).astype(int) + 2, (lim, H)); r = None
        if (z - a).min() > 1 and op > 0:
            B = A.copy(); B[:, 2] -= a; d = cv2.warpAffine(t.a, B.astype('float32'), tuple(int(x) for x in z - a), flags=cv2.INTER_LINEAR); d = d * op if op < 1 else d; r = (np.s_[a[1]:z[1], a[0]:z[0]], cv2.cvtColor(d, cv2.COLOR_BGRA2BGR), cv2.cvtColor(1 - d[..., 3], cv2.COLOR_GRAY2BGR))
        listo[id(t)] = (t, b, r); return r
    def escena(e):
        """Todos los pedazos, de atras hacia adelante."""
        o = []; w, luz, am = e['W'], e['sig'], e['am']; pon = lambda t, A=Z.I2, lim=W, op=1.: o.append((t, A, lim, op)); ent = lambda n: Z.entera(n, w[n], luz[n], am.get(n, 1.)); T = e['muro']
        def cosa(n, T, **k): [pon(*x) for x in C[n].piezas(T, D.get(n), w[n], luz[n], am[n], **k)]
        if e['llave'][1] > 0:
            if e['llave'][1] < 1 and e['llave'][0] <= 0: q = C['llave'].chica; pon(q, Z.por(Z.af((1172, 860), (0, 200 * (1 - Z.suave(e['llave'][1]))), .9 * (1 - Z.suave(e['llave'][1]))), C['llave'].piezas(0, None, w['llave'], luz['llave'], 0.)[0][1]))      # la mano la trae desde abajo
            else: cosa('llave', e['llave'][0])
        for n in ('muro', 'llave', 'derecha', 'centro'):
            t = e['llave'][0] if n == 'llave' else min(e[n], 1.)
            if t > 0: cosa(n, t, copia=True)      # los trozos prestados van con la figura que los recibio
        cosa('votos', e['votos']); A = ent('consejo'); pon(rep('mesa', e['losa']), A if e['losa'] >= 1 else Z.I2)
        v = np.asarray(w['consejo'][1][1:]); pon(F['veto']['todo'], Z.af((1640, 290), (0, 290 * e['veta'] + 110 * e['losa'] - 90 * v[0] + 14 * v[1]), .18 * v[0] - .14 * v[1] + .30 * v[2] - .26 * v[3] + .10 * luz['consejo'][0]))      # la mano que veta cae de verdad; con los brazos arriba amenaza otra vez
        if e['vecina'] > 0:                                                              # al irse ya no deja huella: se leia como mancha
            A = ent('vecina'); dx = round((1 - e['vecina']) * 190)
            for k, p in enumerate(F['vecina']): pon(F['vecina'][p], Z.por(Z.af((0, 0), (dx, 0)), Z.por(A, Z.parte('vecina', p, w['vecina'], luz['vecina'], k, 1.))), I.MARCO)
        if e['reparte'] > 0:
            A = Z.por(Z.af((0, 0), ((1 - e['reparte']) * 346, 0)), ent('reparte')); [pon(F['reparte'][p], Z.por(A, Z.parte('reparte', p, w['reparte'], luz['reparte'], k, am['reparte'])), 1552) for k, p in enumerate(F['reparte'])]
        if e['mano'] > 0: v = np.asarray(w['mano'][0][1:]); pon(F['mano']['todo'], Z.por(Z.af((1330, 880), (0, 200 * (1 - Z.suave(e['mano']))), .9 * (1 - Z.suave(e['mano']))), Z.por(ent('mano'), Z.af((1330, 860), r=.30 * v[0] - .12 * v[1] + (.5 * v[2] - .45 * v[3]) * am['mano'], sx=1.))))
        if T <= 2: cosa('muro', T)
        if e['halo'] > 0 and e['dura'] < .12: g = Z.suave(e['halo']); pon(F['halo']['todo'], Z.af(Z.V.HALO, r=.9 * luz['madre'][0] - 2.2 * (1 - g), sx=.05 + .95 * g), W, 1 - e['dura'] / .12)      # sus rayos giran con la luz
        A = ent('madre'); M = {p: Z.por(A, Z.parte('madre', p, w['madre'], luz['madre'], k, 1.)) for k, p in enumerate(F['madre'])}; [pon(F['madre'][p], M[p]) for p in M]
        if e['venda'] > 0: g = Z.suave(e['venda']); pon(F['venda']['todo'], Z.por(M['hijo'], Z.af((396, 670), (170 * (1 - g), -190 * (1 - g)), -1.2 * (1 - g), .1 + .9 * g)))      # el papel llega de su mano
        for k, p in enumerate(F['manto']):
            g = Z.suave((e['manto'] - .22 * k) / .34)
            if g > 0: c = dict(espalda=(160, 440), regazo=(300, 650), velo=(290, 600), brazo=(130, 520))[p]; pon(F['manto'][p], Z.por(M[Z.MANTO[p]], Z.af(c, r=(-1) ** k * .9 * (1 - g), sx=max(g, .04) if k % 2 else 1., sy=1. if k % 2 else max(g, .04))))      # se desdobla como papel
        A = ent('cara'); y = e['yo']; op = 1 - Z.suave((y - .25) / .45)
        if op > 0: pon(c1['pelo'], A, W, op)
        pon(rep('torso', Z.suave(y / .7) if y < 1 else 1.))
        if op > 0: pon(rep('cara', e['cara']), A, W, op)
        if T > 2: cosa('muro', T, W3=w['caballo'], luz3=luz['caballo'])
        cosa('derecha', e['derecha']); cosa('centro', e['centro']); return o
    antes = None; tubo.send('listo')
    while True:
        e = tubo.recv()
        if e is None: break
        o = escena(e); r = list(hilos.map(calcula, o)); q = [id(x[1]) if x else 0 for x in r]
        if q != antes:
            np.copyto(base, lugar)
            for x in r:
                if x: s, c, d = x; v = base[s]; cv2.multiply(v, d, v); cv2.add(v, c, v)
            antes = q
        if len(listo) > 600: listo.clear(); antes = None
        L.i = base.copy(); L.suelto = 1.6; m = e['lampara'][1]
        if e['papel'] > .02 and e['venda'] < 1:
            x0, x1, y0 = max(int(m[0]) - 70, 0), int(m[0]) + 70, max(int(m[1]) - 10, 0); a = L.i[y0:, x0:x1].copy(); L.n = 900; P.recibo(L, m, e['papel'], 0.)
            if e['venda'] > 0: L.i[y0:, x0:x1] += (a - L.i[y0:, x0:x1]) * Z.suave(e['venda'] * 1.6)
        L.n = 1200; u = e['u']; r = lambda b: np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
        if e['yo'] > .62: Y.horquilla(L, HD, e['otra'], False)
        else: E.miembro(L, HD, *e['otra'], 38, 28, 19, E.MEDIO, E.PLATA)
        if e['yo'] > .4: Y.horquilla(L, HI, e['lampara'], True)
        else: E.miembro(L, HI, *e['lampara'], 40, 28, 19, E.CREMA, E.CREMA)
        X.telefono(L, *m); E.mano(L, m, r(e['lampara']), 40, .12, E.CREMA, 1, 6); E.mano(L, e['otra'][1], r(e['otra']), 44, .35 + .65 * u, E.PLATA, -1, 6)
        sale[:] = cv2.convertScaleAbs(cv2.max(cv2.add(L.i.astype('float32'), trama), 0)); tubo.send(1)


# ---------------------------------------------------------------- la conducta
def lee(lam, otra):
    """El gesto, de las dos manos: 1 sube, 2 abre, 3 parte (arriba la lampara), 4 parte (arriba la otra), 0 abajo, None nada claro (se queda como estaba)."""
    a, b = -(lam[1][1] - HI[1]) / 304, -(otra[1][1] - HD[1]) / 304; x = (HI[0] - lam[1][0] + otra[1][0] - HD[0]) / 304
    if abs(a - b) > .62: return 3 if a > b else 4
    if (a + b) / 2 > .32: return 1
    if (a + b) / 2 < -.45: return 0
    return 2 if x > .75 else None
class Eco:
    """Una figura contesta el gesto a su tiempo: sus cuatro grupos de piezas salen uno tras otro y ahi se quedan (mismo modo que fumadora_metamorfosis)."""
    ESPERA, DURA, MINIMO = np.array([0., .16, .34, .52]), .85, 1.1
    def __init__(s, n): s.eco, s.tau = Z.FIG[n], Z.PASO[n]; s.e, s.t0 = 0, -9.; s.de = np.tile([1., 0, 0, 0, 0], (4, 1)); s.W = s.de.copy(); s.luz = np.zeros(2)
    def __call__(s, t, dt, cola, luz):
        q = next((g for h, g in reversed(cola) if h <= t - s.eco), 0)
        if q != s.e and t - s.t0 > s.MINIMO: s.de, s.e, s.t0 = s.W.copy(), q, t
        meta = np.eye(5)[s.e]; s.W = np.array([a + (meta - a) * Z.suave((t - s.t0 - k) / s.DURA) for a, k in zip(s.de, s.ESPERA)]); d = luz - s.luz; s.luz = luz.copy() if np.abs(d).max() < .004 else s.luz + d * (1 - np.exp(-dt / s.tau))
SOLO = 15.                                                                         # segundos sin que nadie se mueva para cerrar el telon y volver a empezar
class Cuadro(C4.Cuadro):
    hacia = None                                                                       # hacia donde miran todos; un temblor menor de 9 puntos no los mueve
    def __init__(s): super().__init__(); s.t = s.movio = 0.; s.ref = None; s.cola = deque([(-99., 0)], maxlen=60); s.pide = (0, 0.); s.eco = {n: Eco(n) for n in FIGS}
    def nace(s): super().nace(); s.am = dict.fromkeys(FIGS, 0.)
    def dice(s): return super().dice() + f' gesto {s.cola[-1][1]} quieto {s.t - s.movio:.0f}'
    def __call__(s, vida, dt):
        e = super().__call__(vida, dt); s.t += dt; manos = np.r_[e['lampara'][1], e['otra'][1]]
        if s.ref is None or np.abs(manos - s.ref).max() > 25 or s.abre <= 0: s.ref, s.movio = manos, s.t      # un temblor no cuenta
        elif s.t - s.movio > SOLO: s.cierra = True
        T, c = s.T, s.x['cuerpo']; g = lee(e['lampara'], e['otra'])
        if g is None or g == s.cola[-1][1]: s.pide = (g, s.t)
        elif g != s.pide[0]: s.pide = (g, s.t)
        elif s.t - s.pide[1] > .16: s.cola.append((s.t, g))
        m = e['lampara'][1]; s.hacia = m.copy() if s.hacia is None or np.hypot(*(m - s.hacia)) > 9 else s.hacia; luz = np.clip((s.hacia - np.array([605., 440.])) / np.array([190., 260.]), -1, 1); [k(s.t, dt, s.cola, luz) for k in s.eco.values()]; q = s.x['consejo']; v = s.x['venda']
        llego = dict(centro=T['centro'], derecha=T['derecha'], muro=T['muro'], llave=T['llave'], votos=T['votos'], reparte=s.reparte, mano=s.x['mano'][0])
        for n in FIGS: s.am[n] = min(s.am[n] + dt / 1.2, 1.) if llego.get(n, 1.) >= 1 else 0.      # al llegar, su vida propia despierta poco a poco
        u = c[2] if c[0] == 0 else 1. if c[0] == c[1] else 1 - c[2]
        e.update(W={n: k.W.round(4).tolist() for n, k in s.eco.items()}, sig={n: tuple(k.luz.round(3)) for n, k in s.eco.items()}, am={n: Z.suave(a) for n, a in s.am.items()}, muro=e['muro'][0] + (e['yo'] if T['muro'] >= 2 else 0.), veta=1. if q[0] >= 1 else q[2] ** 2, losa=1. if q[0] == 2 else q[2] if q[0] == 1 else 0., halo=s.halo, manto=s.manto, venda=1. if v[0] == 1 else v[2], cara=float(u), mano=1. if s.x['mano'][0] == 1 else s.x['mano'][2])
        return e


def monta(e, c, o, T):
    """Como en guernica_cuatro, pero los recuadros siguen a quien senalan."""
    import boceto_cortina as K
    from piedad import endurece
    m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32(e['luz'] * 16)], 255, cv2.LINE_AA, 4); cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    w = m.astype('float32') / 255. * float(np.clip(e['abre'] * 6, 0, 1)); i = cv2.blendLinear(c, o, w, 1 - w); p = 'objetivo' if e['fin'] else 'persona'
    def caja(n, z, v): a = Z.va(Z.entera(n, e['W'][n], e['sig'][n], 1.), (z[0] + z[2] / 2, z[1] + z[3] / 2)); return int(a[0] - z[2] / 2), int(a[1] - z[3] / 2), z[2], z[3], p + v
    if e['abre'] > .5: i = K.cuadros(i, [caja('caballo' if e['yo'] > .6 else 'cara', (628, 78, 356, 344), ' .98')] + ([(296, 360, 196, 262, p + ' .91'), caja('llave', (1112, 212, 420, 362), ' .58')] if e['fin'] else []) + [caja(n, z, v) for n, z, v in (('muro', (150, 36, 300, 290), ' .81'), ('centro', (505, 470, 250, 240), ' .64'), ('derecha', (872, 470, 280, 290), ' .77')) if .93 < e[n] <= 2])
    i = endurece(i, e['dura']); a = e['abre']; a = a * a * (3 - 2 * a); x0 = int(1552 * a); t, al = (cv2.resize(z, (W - x0, H), interpolation=cv2.INTER_AREA) for z in T); i[:, x0:] = np.clip(i[:, x0:].astype('float32') * (1 - al[..., None]) + t, 0, 255); return i


def correr(*a, **k): G.pintor, G.Cuadro, G.monta = pintor, Cuadro, monta; return G.correr(*a, **k)

if __name__ == '__main__':
    ap = G.argparse.ArgumentParser(); ap.add_argument('--camara', default='FaceTime'); ap.add_argument('--video'); ap.add_argument('--segundos', type=float, default=0); ap.add_argument('--graba'); ap.add_argument('--sin-ventana', action='store_true'); a = ap.parse_args(); import fumadora_viva as F, guernica_movimiento as yo
    try: yo.correr(F.Camara(a.camara, a.video), a.segundos, not a.sin_ventana, a.graba)
    except KeyboardInterrupt: pass
