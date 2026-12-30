"""Guernica en vivo, segunda version: mochilas y llave crecen por todo el cuadro como rompecabezas de un impacto y se voltean en ninos, caballo-moto y casa; las manos que votan son cunas y se vuelven fuego.
Se apoya en guernica_viva.py (camara, luz, cortina, brazos) sin cambiar aquella version.

  .venv/bin/python mcp_server/guernica_rompecabezas.py     (mismas opciones que guernica_viva.py)"""
import guernica_viva as G
from guernica_viva import np, cv2, H, W, HI, HD, shared_memory
ORDEN = ('centro', 'muro', 'derecha', 'llave', 'votos'); G.CUESTA.update(cosa=1800., losa=900., casa=1300., votos=1100., caballo=1500.); G.SITIO.update(centro=(585, 830), muro=(338, 830), derecha=(1000, 860))
PIDE = dict(muro=('centro', .3), derecha=('muro', .3))                                       # cada historia empieza cuando otra ya va en camino


def pintor(oscuro, tubo, nombre):
    import prueba_transforma as P, prueba_repinta as R, rompecabezas as Q
    from prueba_transforma import E, X, Vivo
    cv2.setNumThreads(4); mem = shared_memory.SharedMemory(nombre); sale = np.ndarray((H, W, 3), 'uint8', mem.buf); L = Vivo.nuevo(oscuro, 1.6); trama = np.repeat(L.trama[..., None], 3, 2).astype('float32')
    def capa(n, f, *a, suelto=1.6):
        r = []
        for fondo in (0., 255.): L.i = np.full((H, W, 3), fondo, 'float32'); L.n, L.suelto = n, suelto; f(L, *a); r.append(L.i)
        A = 1 - (r[1] - r[0]).mean(2, keepdims=True) / 255.; y, x = np.nonzero(A[..., 0] > .003); s = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]; return s, r[0][s].copy(), A[s].copy()
    def cuerpo(L, u):
        g = E.miembro, E.mano, E.foco; E.miembro = E.mano = E.foco = lambda *a, **k: None
        try: E.protagonista(L, u, ((0, 0), (1, 1)), ((0, 0), (1, 1)))
        finally: E.miembro, E.mano, E.foco = g
    def junta(C):
        """Varias capas con la misma zona."""
        a = [min(c[0][k].start for c in C) for k in (0, 1)]; b = [max(c[0][k].stop for c in C) for k in (0, 1)]; z = np.s_[a[0]:b[0], a[1]:b[1]]; o = []
        for s, c, t in C: x = np.zeros((b[0] - a[0], b[1] - a[1], 3), 'float32'); y = np.zeros((*x.shape[:2], 1), 'float32'); q = np.s_[s[0].start - a[0]:s[0].stop - a[0], s[1].start - a[1]:s[1].stop - a[1]]; x[q] = c; y[q] = t; o.append((x, y))
        return z, o
    cc = [capa(200, Q.consejo, v, t) for v, t in ((0., 0.), (1., 0.), (1., 1.))]; ve = capa(900, P.recibo, (590., 170.), 1., 1.); mano = capa(1300, lambda L: (E.miembro(L, (1330, 860), (1240, 850), (1168, 800), 32, 26, 19, E.PLATA, E.CREMA, 9), E.mano(L, (1166, 790), -1.9, 42, .3, E.CREMA, 1, 6)))
    Z = dict(consejo=junta(cc), cuerpo=junta([capa(1000, cuerpo, 0., suelto=.5), capa(1000, cuerpo, 1.)]), venda=junta([(ve[0], ve[1] * 0, ve[2] * 0), ve]), mano=junta([(mano[0], mano[1] * 0, mano[2] * 0), mano]))
    madre = capa(700, E.madre, 1.); madre = (madre[0], madre[1].astype('float32'), np.repeat(1 - madre[2], 3, 2).astype('float32')); L.i = L.base0.copy(); L.n, L.suelto = 0, 1.6; P.lugar(L); lugar = L.i.copy(); C, D = Q.todas(oscuro); hecho, base, firma = {}, None, None; CAJA = {**G.CAJA, 'mano': G.CAJA['llave']}
    def rehace(n, e):
        k = tuple(round(v, 3) for v in e) if isinstance(e, tuple) else round(e, 3)
        if hecho.get(n, (None,))[0] != k:
            if n == 'llave':
                r = C[n].capa(k[0], D[n])
                if k[1] < 1: m = R.brocha(CAJA['mano'], k[1], 5).astype('float32')[r[0]]; r = (r[0], r[1] * m, r[2] * m[..., :1])
            elif n in C: r = C[n].capa(k, D.get(n))
            else:
                s, K = Z[n]; a, b, u = k
                if u <= 0 or a == b: r = (s, *K[a])
                else: m = R.brocha(CAJA[n], u, sum(map(ord, n)) + 7 * a + b).astype('float32')[s]; r = (s, *(p + (q - p) * m for p, q in zip(K[a], K[b])))
            hecho[n] = (k, (r[0], np.ascontiguousarray(r[1], 'float32'), np.ascontiguousarray(np.broadcast_to(1 - r[2], r[1].shape), 'float32')))      # guarda lo que deja pasar, ya en tres canales
        return hecho[n][1]
    def pon(i, z): s, c, d = z; i[s] = cv2.add(cv2.multiply(i[s], d), c)
    ABAJO, ARRIBA = ('llave', 'votos', 'consejo', 'mano', 'muro'), ('venda', 'cuerpo', 'derecha', 'centro'); fondo = None; f1 = None
    tubo.send('listo')
    while True:
        e = tubo.recv()
        if e is None: break
        a, b = tuple(e[n] for n in ABAJO), tuple(e[n] for n in ARRIBA)
        if a != f1: fondo = lugar.copy(); [pon(fondo, rehace(n, e[n])) for n in ABAJO]; pon(fondo, madre)
        if (a, b) != firma: base = fondo.copy(); [pon(base, rehace(n, e[n])) for n in ARRIBA]
        f1, firma = a, (a, b); L.i = base.copy(); L.suelto = 1.6; m = e['lampara'][1]
        if e['papel'] > .02 and e['venda'][2] < 1:
            x0, x1, y0 = max(int(m[0]) - 70, 0), int(m[0]) + 70, max(int(m[1]) - 10, 0); antes = L.i[y0:, x0:x1].copy(); L.n = 900; P.recibo(L, m, e['papel'], 0.)
            if e['venda'][2] > 0: q = R.brocha((m[0] - 60, m[1] + 6, m[0] + 60, 760), e['venda'][2], 2).astype('float32')[y0:, x0:x1]; L.i[y0:, x0:x1] += (antes - L.i[y0:, x0:x1]) * q
        L.n = 1200; u = e['u']; r = lambda b: np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
        E.miembro(L, HD, *e['otra'], 38, 28, 19, E.MEDIO, E.PLATA); E.miembro(L, HI, *e['lampara'], 40, 28, 19, E.CREMA, E.CREMA); X.telefono(L, *m)
        E.mano(L, m, r(e['lampara']), 40, .12, E.CREMA, 1, 6); E.mano(L, e['otra'][1], r(e['otra']), 44, .35 + .65 * u, E.PLATA, -1, 6)
        sale[:] = cv2.convertScaleAbs(cv2.max(cv2.add(L.i.astype('float32'), trama), 0)); tubo.send(1)


ALCANCE = np.array([[420., 180.], [790., 700.]])                                           # hasta donde llega de verdad la mano, a medio cuerpo (medido con su grabacion)
MANCHA = np.array([(-400, -60), (-250, -270), (90, -310), (360, -190), (420, 90), (230, 290), (-120, 310), (-350, 190)], 'float64')
class Cuadro(G.Cuadro):
    def nace(s): super().nace(); s.T = dict.fromkeys(ORDEN, 0.); s.x['mano'] = [0, 0, 0.]
    @staticmethod
    def luz(m):
        """El alcance de la mano recorre TODO el cuarto: a donde va la mano va el haz, que sale del telefono y se abre en una mancha angulosa. Quieta la mano, quieta la luz."""
        u = np.clip((np.asarray(m, 'float64') - ALCANCE[0]) / (ALCANCE[1] - ALCANCE[0]), 0, 1); c = np.array([170., 190.]) + u * np.array([1240., 500.])
        return cv2.convexHull(np.float32(np.vstack([c + MANCHA, [[m[0] - 14, m[1] - 78], [m[0] + 14, m[1] - 78]]])))[:, 0]
    def dice(s): return f'cortina {s.abre:.2f} ' + ' '.join(f'{n} {v:.2f}' for n, v in s.T.items()) + f" consejo {s.x['consejo'][0]} venda {s.x['venda'][0]}"
    def avanza(s, d, ve):
        s.papel = min(s.papel + d / G.CUESTA['papel'], 1.); q = s.x['consejo']; T = s.T; f = lambda n: d * (1. if ve(n) else .6)      # a oscuras tambien pasa, mas despacio: la luz ya no esta siempre en el piso
        for n in ORDEN[:3]:
            if (n not in PIDE or T[PIDE[n][0]] > PIDE[n][1]): T[n] = max(T[n], min(T[n] + f(n) / G.CUESTA['cosa'], 1.))
        k = 1. if ve('llave') else .6
        if s.x['mano'][0] == 0: T['centro'] > .15 and s.pinta('mano', 1, d * k / G.CUESTA['llave'])
        elif T['llave'] < 1: T['llave'] = min(T['llave'] + d * k / G.CUESTA['casa'], 1.)
        elif q[0] < 2:                                                                  # con la casa en pie, cae el veto
            s.pinta('consejo', 2, f('consejo') / G.CUESTA['veta' if max(q[:2]) < 2 and q[0] == 0 else 'losa'])
        if q[0] >= 1 and T['votos'] < 1: T['votos'] = min(T['votos'] + d / G.CUESTA['votos'], 1.)      # el veto cae y las manos se vuelven fuego
        if T['muro'] >= 1 and T['derecha'] >= 1: T['muro'] = min(T['muro'] + f('muro') / G.CUESTA['caballo'], 2.)      # el nino del muro se vuelve moto y caballo
        if T['muro'] >= 2 and min(T.values()) >= 1 and s.x['venda'][0] == 0: s.pinta('venda', 1, d / G.CUESTA['venda'])
    def __call__(s, vida, dt): e = super().__call__(vida, dt); m = s.x['mano']; e.update(s.T, mano=tuple(m), llave=(s.T['llave'], 1. if m[0] == 1 else m[2])); return e


def monta(e, c, o, T):
    import boceto_cortina as K
    m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32(e['luz'] * 16)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    w = m.astype('float32') / 255. * float(np.clip(e['abre'] * 6, 0, 1)); i = cv2.blendLinear(c, o, w, 1 - w); p = 'objetivo' if e['fin'] else 'persona'
    if e['abre'] > .5: i = K.cuadros(i, [(628, 78, 356, 344, p + ' .98'), (296, 360, 196, 262, p + ' .91')] + [(*z, p + v) for n, z, v in (('muro', (150, 36, 300, 290), ' .81'), ('centro', (505, 470, 250, 240), ' .64'), ('derecha', (872, 470, 280, 290), ' .77')) if e[n] > .93])
    a = e['abre']; a = a * a * (3 - 2 * a); x0 = int(1552 * a); t, al = (cv2.resize(z, (W - x0, H), interpolation=cv2.INTER_AREA) for z in T); i[:, x0:] = np.clip(i[:, x0:].astype('float32') * (1 - al[..., None]) + t, 0, 255); return i


def correr(*a, **k): G.pintor, G.Cuadro, G.monta = pintor, Cuadro, monta; return G.correr(*a, **k)

if __name__ == '__main__':
    ap = G.argparse.ArgumentParser(); ap.add_argument('--camara', default='FaceTime'); ap.add_argument('--video'); ap.add_argument('--segundos', type=float, default=0); ap.add_argument('--graba'); ap.add_argument('--sin-ventana', action='store_true'); a = ap.parse_args(); import fumadora_viva as F, guernica_rompecabezas as yo
    try: yo.correr(F.Camara(a.camara, a.video), a.segundos, not a.sin_ventana, a.graba)
    except KeyboardInterrupt: pass
