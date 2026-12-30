"""Guernica en vivo, tercera version, en construccion: cosas de hoy que, conforme la persona se mueve, arman Guernica. Guion: docs_md/guernica/guion_cuatro_minutos.md
Nuevo aqui: el caballo-moto baja del muro, deja su huella, y la persona SE VUELVE el caballo al centro. Parte de una copia de guernica_rompecabezas.py, que no se toca.

  .venv/bin/python mcp_server/guernica_cuatro.py     (mismas opciones que guernica_viva.py)"""
import guernica_viva as G
from guernica_viva import np, cv2, H, W, HI, HD, shared_memory
ORDEN = ('centro', 'muro', 'derecha', 'llave', 'votos'); G.CUESTA = dict(G.CUESTA, cortina=1500., cosa=4500., llave=900., casa=4500., veta=500., losa=1800., votos=3000., caballo=5000., yo=6000., halo=4500., venda=2500., manto=5000., dura=8000., papel=9000., vecina=3000., se_va=2500., reparte=4500.)      # recorrido de la mano que pide cada momento
G.SITIO.update(centro=(585, 830), muro=(338, 830), derecha=(1000, 860))
PIDE = dict(muro=('centro', .55), derecha=('muro', .55))                                       # cada historia empieza cuando otra ya va en camino


# cada momento con su ritmo: como se reparte el recorrido de principio a fin
golpe = lambda t: 1 - (1 - t) ** 2.2                                                        # estalla y luego se asienta: mochilas, manos
pesa = lambda t: t ** 1.6                                                                    # le cuesta arrancar: caballo, cuerpo
asoma = lambda t: np.interp(t, (0, .2, .5, .62, 1), (0, .4, .4, 1, 1))                       # se asoma, duda, sale: vecina
jala = lambda t: float((np.floor(t * 5) + np.clip((t * 5 % 1) / .45, 0, 1)) / 5) if t < 1 else 1.      # a jalones, con pausa: quien reparte
circulo = lambda t: np.interp(t, (0, .3, .85, 1), (0, .12, .8, 1))                           # el halo se queda circulo un buen rato antes de cuadrarse


def pintor(oscuro, tubo, nombre):
    import prueba_transforma as P, pinceladas as R, rompecabezas as Q, cuerpo_caballo as Y, piedad as V, visitas as I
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
    Q.FILO = .24                                                                # al voltearse no se vuelve raya
    def junta(C):
        """Varias capas con la misma zona."""
        a = [min(c[0][k].start for c in C) for k in (0, 1)]; b = [max(c[0][k].stop for c in C) for k in (0, 1)]; z = np.s_[a[0]:b[0], a[1]:b[1]]; o = []
        for s, c, t in C: x = np.zeros((b[0] - a[0], b[1] - a[1], 3), 'float32'); y = np.zeros((*x.shape[:2], 1), 'float32'); q = np.s_[s[0].start - a[0]:s[0].stop - a[0], s[1].start - a[1]:s[1].stop - a[1]]; x[q] = c; y[q] = t; o.append((x, y))
        return z, o
    def recibo_mano(L): E.miembro(L, (1330, 860), (1240, 850), (1168, 800), 32, 26, 19, E.PLATA, E.CREMA, 9); E.mano(L, (1166, 790), -1.9, 42, .3, E.CREMA, 1, 6)
    HECHOS = dict(consejo=[(200, Q.consejo, (0., 0.), 1.6), (200, Q.consejo, (1., 0.), 1.6), (200, Q.consejo, (1., 1.), 1.6)], cuerpo=[(1000, cuerpo, (0.,), .5), (1000, cuerpo, (1.,), 1.6), (1050, Y.cuerpo, (), 1.6)],
                  venda=[None, (900, P.recibo, ((590., 170.), 1., 1.), 1.6)], mano=[None, (1300, recibo_mano, (), 1.6)], halo=[None, (1600, V.halo, (), 1.6)], manto=[None, (1600, V.manto, (), 1.6)]); Z, PASOS, REP = {}, {}, {}
    for n, F in HECHOS.items():
        cs = [capa(x[0], x[1], *x[2], suelto=x[3]) if x else None for x in F]; b = next(x for x in cs if x); Z[n] = junta([x or (b[0], b[1] * 0, b[2] * 0) for x in cs]); PASOS[n] = [R.pasos(L, x[0], x[1], x[2], x[3], Z[n][0], *((4, 21) if n == 'cuerpo' and k == 1 else ())) if x else None for k, x in enumerate(F)]
    for n, a, b in (('consejo', 0, 1), ('consejo', 1, 2), ('cuerpo', 0, 1), ('cuerpo', 0, 2), ('cuerpo', 1, 2), ('venda', 0, 1), ('halo', 0, 1), ('halo', 1, 0), ('manto', 0, 1), ('mano', 0, 1)): REP[n, a, b] = R.Repinta(Z[n][1][a], PASOS[n][b], sum(map(ord, n)) * 10, Z[n][1][b] if n == 'cuerpo' and b == 1 else None)      # listo antes de empezar
    L.suelto = 1.6; VI = dict(vecina=capa(1700, I.vecina), reparte=capa(1750, I.reparte)); nada = (np.s_[0:1, 0:1], np.zeros((1, 1, 3), 'float32'), np.zeros((1, 1, 1), 'float32'))
    def corre(z, dx, orilla):
        """La capa entera entra o sale de lado; no se ve lo que pasa de la orilla."""
        (y, x), co, tr = z; w = min(x.stop + dx, orilla) - (x.start + dx)
        return nada if w < 2 else (np.s_[y, x.start + dx:x.start + dx + w], co[:, :w], tr[:, :w])
    madre = capa(700, E.madre, 1.); madre = (madre[0], madre[1].astype('float32'), np.repeat(1 - madre[2], 3, 2).astype('float32')); L.i = L.base0.copy(); L.n, L.suelto = 0, 1.6; P.lugar(L); lugar = L.i.copy(); C, D = Q.todas(oscuro); hecho, base, firma = {}, None, None
    def rehace(n, e):
        k = tuple(round(v, 3) for v in e) if isinstance(e, tuple) else round(e, 3)
        if hecho.get(n, (None,))[0] != k:
            if n == 'vecina': r = corre(VI[n], round((1 - k) * 190), I.MARCO) if k > 0 else nada
            elif n == 'reparte': r = corre(VI[n], round((1 - k) * 346), 1552) if k > 0 else nada
            elif n == 'huella': r = (VI['vecina'][0], VI['vecina'][1] * .17 * k, VI['vecina'][2] * .17 * k) if k > 0 else nada
            elif n == 'llave':
                r = C[n].capa(k[0], D[n])
                if k[1] < 1: r = (r[0], r[1] * k[1], r[2] * k[1])
            elif n == 'muro':
                r = C[n].capa(k[0], D[n])
                if k[1] > 0: m = 1 - .84 * k[1]; r = (r[0], r[1] * m, r[2] * m)      # baja del muro; nada se pierde: queda su huella
            elif n in C: r = C[n].capa(k, D.get(n))
            else:
                s, K = Z[n]; a, b, u = k
                if u <= 0 or a == b: r = (s, *K[a])
                else:
                    if n == 'cuerpo' and (a, b) == (1, 0): a, b, u = 0, 1, 1 - u                 # al aquietarse, el perfil se levanta y la cara de frente estaba debajo
                    r = (s, *REP[n, a, b](u))
            hecho[n] = (k, (r[0], np.ascontiguousarray(r[1], 'float32'), np.ascontiguousarray(np.broadcast_to(1 - r[2], r[1].shape), 'float32')))      # guarda lo que deja pasar, ya en tres canales
        return hecho[n][1]
    def pon(i, z): s, c, d = z; i[s] = cv2.add(cv2.multiply(i[s], d), c)
    ABAJO, ARRIBA = ('llave', 'votos', 'consejo', 'huella', 'vecina', 'reparte', 'mano', 'muro', 'halo'), ('venda', 'manto', 'cuerpo', 'derecha', 'centro'); fondo = None; f1 = None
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
            if e['venda'][2] > 0: L.i[y0:, x0:x1] += (antes - L.i[y0:, x0:x1]) * float(R.suave(e['venda'][2] * 1.6))      # el papel se seca de la mano mientras aparece en el nino
        L.n = 1200; u = e['u']; r = lambda b: np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
        if e['yo'] > .62: Y.horquilla(L, HD, e['otra'], False)
        else: E.miembro(L, HD, *e['otra'], 38, 28, 19, E.MEDIO, E.PLATA)
        if e['yo'] > .4: Y.horquilla(L, HI, e['lampara'], True)
        else: E.miembro(L, HI, *e['lampara'], 40, 28, 19, E.CREMA, E.CREMA)
        X.telefono(L, *m)
        E.mano(L, m, r(e['lampara']), 40, .12, E.CREMA, 1, 6); E.mano(L, e['otra'][1], r(e['otra']), 44, .35 + .65 * u, E.PLATA, -1, 6)
        sale[:] = cv2.convertScaleAbs(cv2.max(cv2.add(L.i.astype('float32'), trama), 0)); tubo.send(1)


ALCANCE = np.array([[420., 180.], [790., 700.]])                                           # hasta donde llega de verdad la mano, a medio cuerpo (medido con su grabacion)
MANCHA = np.array([(-400, -60), (-250, -270), (90, -310), (360, -190), (420, 90), (230, 290), (-120, 310), (-350, 190)], 'float64')
class Cuadro(G.Cuadro):
    previa = None
    def nace(s): super().nace(); s.T = dict.fromkeys(ORDEN, 0.); s.x['mano'] = [0, 0, 0.]; s.vecina = s.se_va = s.reparte = s.yo = s.halo = s.manto = s.dura = 0.; s.era = 0
    @staticmethod
    def luz(m):
        """El alcance de la mano recorre TODO el cuarto: a donde va la mano va el haz, que sale del telefono y se abre en una mancha angulosa. Quieta la mano, quieta la luz."""
        u = np.clip((np.asarray(m, 'float64') - ALCANCE[0]) / (ALCANCE[1] - ALCANCE[0]), 0, 1); c = np.array([170., 190.]) + u * np.array([1240., 500.])
        return cv2.convexHull(np.float32(np.vstack([c + MANCHA, [[m[0] - 14, m[1] - 78], [m[0] + 14, m[1] - 78]]])))[:, 0]
    def dice(s): return f'cortina {s.abre:.2f} ' + ' '.join(f'{n} {v:.2f}' for n, v in s.T.items()) + f" consejo {s.x['consejo'][0]} venda {s.x['venda'][0]} yo {s.yo:.2f} halo {s.halo:.2f} vecina {s.vecina - s.se_va:.2f} reparte {s.reparte:.2f} manto {s.manto:.2f} dura {s.dura:.2f}"
    def sube(s, n, d): setattr(s, n, min(getattr(s, n) + d / G.CUESTA[n], 1.)); return getattr(s, n) >= 1
    def avanza(s, d, ve):
        """Un momento llama al siguiente. Sin tope: cuenta todo lo que recorrio la mano."""
        if s.previa is not None: d = float(np.hypot(*(s.mano - s.previa)))
        s.papel = min(s.papel + d / G.CUESTA['papel'], 1.); q = s.x['consejo']; c = s.x['cuerpo']; T = s.T; f = lambda n: d * (1. if ve(n) else .6)      # a oscuras tambien pasa, mas despacio
        for n in ORDEN[:3]:
            if n not in PIDE or T[PIDE[n][0]] > PIDE[n][1]: T[n] = max(T[n], min(T[n] + f(n) / G.CUESTA['cosa'], 1.))
        if T['centro'] >= 1: s.sube('halo', d)                                             # con el nino en brazos ya es piedad
        if T['muro'] > .8 and s.x['mano'][0] == 0: s.pinta('mano', 1, f('llave') / G.CUESTA['llave'])
        elif s.x['mano'][0] and T['llave'] < 1: T['llave'] = min(T['llave'] + f('llave') / G.CUESTA['casa'], 1.)
        elif T['llave'] >= 1 and q[0] < 2: s.pinta('consejo', 2, f('consejo') / G.CUESTA['veta' if max(q[:2]) < 2 and q[0] == 0 else 'losa'])      # con la casa en pie, cae el veto
        if q[0] >= 1: T['votos'] = min(T['votos'] + d / G.CUESTA['votos'], 1.)             # quienes votaban se van; sus cunas son fuego
        if min(T.values()) < 1 or q[0] < 2: return
        if not s.sube('vecina', d): return                                                  # entra la vecina
        if T['muro'] < 2: T['muro'] = min(T['muro'] + f('muro') / G.CUESTA['caballo'], 2.); return      # el nino del muro se vuelve caballo-moto
        s.sube('se_va', d)                                                                  # la vecina se mete; queda su huella
        if s.yo > 0 or c[2] == 0 and c[0] == c[1]:
            if s.yo == 0: s.era = c[0]
            s.sube('yo', d)                                                                 # el caballo baja y la persona lo encarna
        if s.yo < 1 or not s.sube('reparte', d): return                                     # entra quien reparte: la mano de la llave era suya
        if s.x['venda'][0] == 0: s.pinta('venda', 1, d / G.CUESTA['venda']); return
        if s.sube('manto', d): s.sube('dura', d)                                            # lo que senalaba lo sagrado ahora senala un objetivo
    def __call__(s, vida, dt):
        s.previa = s.mano; e = super().__call__(vida, dt); m = s.x['mano']; T = s.T; y, du = pesa(s.yo), float(circulo(s.dura)); mu = T['muro']; mu = golpe(mu) if mu <= 1 else 1 + pesa(mu - 1)
        e.update(centro=golpe(T['centro']), derecha=golpe(T['derecha']), votos=golpe(T['votos']), muro=(mu, y), llave=(T['llave'], 1. if m[0] == 1 else m[2]), mano=tuple(m), yo=y, dura=du, fin=du >= 1,
                 vecina=float(asoma(s.vecina)) * (1 - s.se_va), huella=s.se_va, reparte=jala(s.reparte), manto=(1, 1, 0.) if s.manto >= 1 else (0, 1, s.manto),
                 halo=(0, 0, 0.) if du >= .12 else (1, 0, du / .12) if du > 0 else (1, 1, 0.) if s.halo >= 1 else (0, 1, s.halo), cuerpo=e['cuerpo'] if y <= 0 else (2, 2, 0.) if y >= 1 else (s.era, 2, y)); return e


def monta(e, c, o, T):
    import boceto_cortina as K
    m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32(e['luz'] * 16)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    w = m.astype('float32') / 255. * float(np.clip(e['abre'] * 6, 0, 1)); i = cv2.blendLinear(c, o, w, 1 - w); p = 'objetivo' if e['fin'] else 'persona'
    if e['abre'] > .5: i = K.cuadros(i, [(628, 78, 356, 344, p + ' .98')] + ([(296, 360, 196, 262, p + ' .91'), (1112, 212, 470, 362, p + ' .58')] if e['fin'] else []) + [(*z, p + v) for n, z, v in (('muro', (150, 36, 300, 290), ' .81'), ('centro', (505, 470, 250, 240), ' .64'), ('derecha', (872, 470, 280, 290), ' .77')) if (e[n][0] * (e['yo'] < .5) if n == 'muro' else e[n]) > .93])
    from piedad import endurece
    i = endurece(i, e['dura']); a = e['abre']; a = a * a * (3 - 2 * a); x0 = int(1552 * a); t, al = (cv2.resize(z, (W - x0, H), interpolation=cv2.INTER_AREA) for z in T); i[:, x0:] = np.clip(i[:, x0:].astype('float32') * (1 - al[..., None]) + t, 0, 255); return i


def correr(*a, **k): G.pintor, G.Cuadro, G.monta = pintor, Cuadro, monta; return G.correr(*a, **k)

if __name__ == '__main__':
    ap = G.argparse.ArgumentParser(); ap.add_argument('--camara', default='FaceTime'); ap.add_argument('--video'); ap.add_argument('--segundos', type=float, default=0); ap.add_argument('--graba'); ap.add_argument('--sin-ventana', action='store_true'); a = ap.parse_args(); import fumadora_viva as F, guernica_rompecabezas as yo
    try: yo.correr(F.Camara(a.camara, a.video), a.segundos, not a.sin_ventana, a.graba)
    except KeyboardInterrupt: pass
