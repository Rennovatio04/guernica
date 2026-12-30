"""Guernica en vivo, primera version. La persona lleva la luz; donde alumbra, el movimiento de SU brazo repinta el cuadro. Sin movimiento no avanza nada.

  .venv/bin/python mcp_server/guernica_viva.py                       (camara FaceTime; F pantalla completa, Esc o Q salir)
  .venv/bin/python mcp_server/guernica_viva.py --video ARCHIVO.mp4 [--graba SALIDA.mp4] [--segundos N] [--sin-ventana]

El cuadro se guarda pintado por capas (color y transparencia). En cada cuadro solo se dibujan brazos, telefono y recibo.
Dos procesos pintan lo mismo, uno alumbrado y otro a oscuras; la luz elige cual se ve. Fundamento: docs_md/fuentes/picasso_metamorfosis.md
Usa los dibujos de touch_designer/muestras/guernica/ y la lectura de brazos de fumadora_viva.py, sin modificarlos."""
import argparse, sys, time, subprocess, cv2, numpy as np
from collections import deque
from multiprocessing import get_context, shared_memory
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ / 'mcp_server'), str(RAIZ / 'touch_designer/muestras/guernica'), str(RAIZ / 'touch_designer/muestras')]
W, H = 1600, 900; HI, HD = np.array([706., 452.]), np.array([908., 452.]); LARGO = 152.
NINOS = [f'nino{k}' for k in range(7)]
# cuanto tiene que recorrer la mano (en puntos del lienzo) para terminar cada repintada
CUESTA = dict(cortina=900., cuerpo=350., nino=240., veta=250., losa=1300., llave=450., venda=900., papel=1500.)
CAJA = dict(consejo=(1090, 170, 1640, 930), llave=(1090, 630, 1350, 910), venda=(160, 606, 410, 712), cuerpo=(590, 80, 1010, 930), **{n: (274 + 112 * k, 722, 426 + 112 * k, 912) for k, n in enumerate(NINOS)})
SITIO = dict(consejo=(1340, 600), llave=(1160, 780), **{n: (350 + 112 * k, 835) for k, n in enumerate(NINOS)})


# ---------------------------------------------------------------- pintar (un proceso por luz)
def pintor(oscuro, tubo, nombre):
    import prueba_transforma as P, prueba_repinta as R
    from prueba_transforma import E, X, Vivo
    cv2.setNumThreads(2); mem = shared_memory.SharedMemory(nombre); sale = np.ndarray((H, W, 3), 'uint8', mem.buf); L = Vivo.nuevo(oscuro, 1.6); trama = np.repeat(L.trama[..., None], 3, 2).astype('float32')
    def capa(n, f, *a, suelto=1.6):
        """El mismo dibujo sobre negro y sobre blanco da su color y su transparencia exactos."""
        r = []
        for fondo in (0., 255.): L.i = np.full((H, W, 3), fondo, 'float32'); L.n, L.suelto = n, suelto; f(L, *a); r.append(L.i)
        return r[0], 1 - (r[1] - r[0]) / 255.
    vacia = lambda: (np.zeros((H, W, 3), 'float32'), np.zeros((H, W, 3), 'float32'))
    def cuerpo(L, u):
        g = E.miembro, E.mano, E.foco; E.miembro = E.mano = E.foco = lambda *a, **k: None
        try: E.protagonista(L, u, ((0, 0), (1, 1)), ((0, 0), (1, 1)))
        finally: E.miembro, E.mano, E.foco = g
    Z = dict(consejo=[capa(200, P.consejo, 0., 0.), capa(200, P.consejo, 1., 0.), capa(200, P.consejo, 1., 1.)], cuerpo=[capa(1000, cuerpo, 0., suelto=.5), capa(1000, cuerpo, 1.)],
             venda=[vacia(), capa(900, P.recibo, (590., 170.), 1., 1.)], llave=[vacia(), capa(1300, P.llave, 1.)], **{n: [capa(1400 + k * 20, P.mochila, k, 300 + 112 * k, v) for v in (0., .5, 1.)] for k, n in enumerate(NINOS)})
    def recorta(n):
        A = sum(c[1].max(2) for c in Z[n]); y, x = np.nonzero(A > .003); s = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]; return s, [(c[0][s].copy(), c[1][s].copy()) for c in Z[n]]
    Z = {n: recorta(n) for n in Z}; madre = capa(700, E.madre, 1.); L.i = L.base0.copy(); L.n, L.suelto = 0, 1.6; P.lugar(L); lugar = L.i.copy(); hecho, base, firma = {}, None, None
    def mezcla(n, e):
        """Capa n a medio repintar: de un estado a otro, a brochazos."""
        k = (e[0], e[1], round(e[2], 3))
        if hecho.get(n, (0,))[0] != k:
            s, C = Z[n]; a, b, u = k
            if u <= 0 or a == b: r = C[a]
            else: m = R.brocha(CAJA[n], u, sum(map(ord, n)) + 7 * a + b).astype('float32')[s]; r = tuple(p + (q - p) * m for p, q in zip(C[a], C[b]))
            hecho[n] = (k, r)
        return hecho[n][1]
    def pon(i, n, e): s = Z[n][0]; c, a = mezcla(n, e); i[s] = i[s] * (1 - a) + c
    tubo.send('listo')
    while True:
        e = tubo.recv()
        if e is None: break
        f = (e['consejo'], e['venda'])
        if f != firma: base = lugar.copy(); pon(base, 'consejo', e['consejo']); base = base * (1 - madre[1]) + madre[0]; pon(base, 'venda', e['venda']); firma = f
        L.i = base.copy(); L.suelto = 1.6; m = e['lampara'][1]
        if e['papel'] > .02 and e['venda'][2] < 1:
            x0, x1, y0 = max(int(m[0]) - 70, 0), int(m[0]) + 70, max(int(m[1]) - 10, 0); antes = L.i[y0:, x0:x1].copy(); L.n = 900; P.recibo(L, m, e['papel'], 0.)
            if e['venda'][2] > 0: q = R.brocha((m[0] - 60, m[1] + 6, m[0] + 60, 760), e['venda'][2], 2).astype('float32')[y0:, x0:x1]; L.i[y0:, x0:x1] += (antes - L.i[y0:, x0:x1]) * q
        pon(L.i, 'cuerpo', e['cuerpo']); L.n = 1200; u = e['u']
        E.miembro(L, HD, *e['otra'], 38, 28, 19, E.MEDIO, E.PLATA); E.miembro(L, HI, *e['lampara'], 40, 28, 19, E.CREMA, E.CREMA); X.telefono(L, *m); r = lambda b: np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
        E.mano(L, m, r(e['lampara']), 40, .12, E.CREMA, 1, 6); E.mano(L, e['otra'][1], r(e['otra']), 44, .35 + .65 * u, E.PLATA, -1, 6)
        pon(L.i, 'llave', e['llave'])
        for n in NINOS: pon(L.i, n, e[n])
        sale[:] = cv2.convertScaleAbs(cv2.max(cv2.add(L.i.astype('float32'), trama), 0)); tubo.send(1)


# ---------------------------------------------------------------- la conducta: el recorrido de la mano es la unica energia
class Cuadro:
    def __init__(s): s.nace(); s.A = None; s.mano = s.otra = None; s.calma = 0.; s.total = 0.
    def nace(s): s.x = {n: [0, 0, 0.] for n in ('consejo', 'cuerpo', 'venda', 'llave', *NINOS)}; s.abre = s.papel = 0.; s.cierra = False
    def dice(s): return f"cortina {s.abre:.2f} ninos {sum(s.x[k][0] == 2 for k in NINOS)}/7 consejo {s.x['consejo'][0]} llave {s.x['llave'][0]} venda {s.x['venda'][0]}"
    @staticmethod
    def luz(m):
        a = float(np.clip((560 - m[1]) / 370, 0, 1)); return np.array([(m[0], m[1] - 90), (-60, 640 + 290 * a), (-60, 930), (820 + 800 * a, 930), (820 + 800 * a, 930 - 370 * a)], 'float32')
    def pinta(s, n, meta, d):
        """Avanza d (0..1) la repintada de n hacia su siguiente estado. Devuelve True mientras le falte."""
        x = s.x[n]
        if x[1] >= meta and x[2] in (0., 1.) and x[0] == x[1]: return False
        if x[0] == x[1]: x[1] += 1; x[2] = 0.
        x[2] = min(x[2] + d, 1.)
        if x[2] >= 1.: x[0], x[2] = x[1], 0.
        return True
    def avanza(s, d, ve):
        s.papel = min(s.papel + d / CUESTA['papel'], 1.); hechos = sum(s.x[n][0] == 2 for n in NINOS); q = s.x['consejo']
        for n in [n for n in NINOS if s.x[n][0] < 2 and ve(n)][:2]: s.pinta(n, 2, d / CUESTA['nino'])
        if q[0] < 2 and ve('consejo') and (hechos >= 3 or q[0] != q[1]): s.pinta('consejo', 2, d / CUESTA['veta' if max(q[:2]) < 2 and q[0] == 0 else 'losa'])
        if q[0] == 2 and s.x['llave'][0] == 0 and ve('llave'): s.pinta('llave', 1, d / CUESTA['llave'])
        elif s.x['llave'][0] == 1 and hechos == 7 and s.x['venda'][0] == 0: s.pinta('venda', 1, d / CUESTA['venda'])
    def __call__(s, vida, dt):
        # el brazo se queda donde la persona lo deja (en Argel bajaba al regazo): aqui sostener la luz es el gesto
        if s.A is None: s.A = vida.CALMA.copy()
        x = (vida.ang - s.A + np.pi) % (2 * np.pi) - np.pi; s.A = s.A + x * (1 - np.exp(-dt / .05)) * ((vida.vel > .12) | (np.abs(x) > .15)); A = s.A; b = lambda h, j: (h + LARGO * np.array([np.cos(A[j, 0]), np.sin(A[j, 0])]), h + LARGO * np.array([np.cos(A[j, 0]) + np.cos(A[j, 1]), np.sin(A[j, 0]) + np.sin(A[j, 1])])); lam, otra = b(HI, 0), b(HD, 1)
        d = do = 0.
        if s.mano is not None and vida.vel > .3 and vida.hay > .5: d, do = float(np.hypot(*(lam[1] - s.mano))), float(np.hypot(*(otra[1] - s.otra)))
        s.mano, s.otra = lam[1], otra[1]; d, do = min(d, 90.), min(do, 90.); s.total += d; luz = s.luz(lam[1]); ve = lambda n: cv2.pointPolygonTest(luz, SITIO[n], False) >= 0
        if vida.hay <= 0 and s.abre > 0: s.cierra = True
        if s.cierra:
            s.abre = max(s.abre - dt / 2.5, 0.)
            if s.abre <= 0: s.nace()
        else:
            s.abre = min(s.abre + max(d, do) / CUESTA['cortina'], 1.); s.calma = s.calma + dt if vida.u < .06 else 0.; c = s.x['cuerpo']
            if c[0] == 0 and c[1] == 1 and s.calma > .5:                                               # se detuvo a media cara: se deshace
                c[2] = max(c[2] - dt / 1.2, 0.)
                if c[2] <= 0: c[1] = 0
            elif c[0] == c[1] == 0 and vida.u > .15 or c[1] == 1 and c[0] == 0: s.pinta('cuerpo', 1, max(d, do) / CUESTA['cuerpo'])
            elif c[0] == 1 and (s.calma > .5 or c[1] == 0):                                            # al detenerse vuelve su cara de frente
                c[1] = 0; c[2] = min(c[2] + dt / 1.2, 1.)
                if c[2] >= 1: c[0], c[2] = 0, 0.
            if s.abre > .55 and d:
                s.avanza(d, ve)
        e = {n: tuple(x) for n, x in s.x.items()}; v = e['venda']; e['venda'] = (0, 1, 1.) if v[0] == 1 else v; e.update(lampara=lam, otra=otra, papel=s.papel, u=float(vida.u), abre=s.abre, luz=luz, fin=v[0] == 1); return e


def tela():
    """La cortina cerrada, con su transparencia; abrir es apretar los pliegues."""
    import prueba_transforma as P
    a, b = (P.cortina(np.full((H, W, 3), f, 'uint8'), -20, (0, 414), 0.).astype('float32') for f in (0, 255)); return a, 1 - np.clip(b - a, 0, 255).max(2) / 255.
def monta(e, c, o, T):
    import boceto_cortina as K
    m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]; cv2.fillPoly(m, [np.int32(e['luz'] * 16)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    w = m.astype('float32') / 255. * float(np.clip(e['abre'] * 6, 0, 1)); i = cv2.blendLinear(c, o, w, 1 - w); p = 'objetivo' if e['fin'] else 'persona'
    if e['abre'] > .5: i = K.cuadros(i, [(628, 78, 356, 344, p + ' .98'), (296, 360, 196, 262, p + ' .91')] + ([(1080, 634, 150, 200, p + ' .37')] if e['llave'][0] else []) + ([(300 + 112 * k, 730, 98, 164, f'.{z}') for k, z in enumerate((81, 74, 88, 69, 77, 83, 71))] if e['fin'] else []))
    a = e['abre']; a = a * a * (3 - 2 * a); x0 = int(1530 * a)
    t, al = (cv2.resize(z, (W - x0, H), interpolation=cv2.INTER_AREA) for z in T); z = i[:, x0:].astype('float32') * (1 - al[..., None]) + t; i[:, x0:] = np.clip(z, 0, 255); return i


def correr(cam, segundos=0, ventana=True, graba=None, cada=None):
    import fumadora_viva as F
    ctx = get_context('spawn'); M = [shared_memory.SharedMemory(create=True, size=W * H * 3) for _ in range(2)]; I = [np.ndarray((H, W, 3), 'uint8', m.buf) for m in M]; T = [ctx.Pipe() for _ in range(2)]
    Q = [ctx.Process(target=pintor, args=(bool(k), T[k][1], M[k].name), daemon=True) for k in range(2)]; [q.start() for q in Q]; TE = tela(); 
    def espera():
        """Si un pintor se cae, avisa y termina; nunca se queda congelada."""
        for q, x in zip(Q, T):
            while not x[0].poll(.5):
                if not q.is_alive(): raise RuntimeError('se cayo un pintor; el error esta arriba')
            x[0].recv()
    espera(); print('listo; ya puedes moverte', flush=True)
    brazos, vida, cu = F.Brazos(), F.Vida(), Cuadro(); vida.t_cara = -9.; A = dict(F.AJUSTES); visto = -1; t0 = tl = ta = time.time(); n = nl = 0; pend = None; ff = None; V = 'Guernica'
    if ventana: cv2.namedWindow(V, cv2.WINDOW_NORMAL); cv2.resizeWindow(V, 1280, 720)
    if graba: ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '20', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', graba], stdin=subprocess.PIPE)
    pasos_ = 0
    try:
        while not segundos or time.time() - t0 < segundos:
            lim = time.time() + .2
            while cam.n == visto and time.time() < lim: time.sleep(.002)
            t = time.time(); nuevo = cam.n != visto and cam.img is not None; visto = cam.n; foto = np.ascontiguousarray(cam.img[:, ::-1]) if nuevo else None
            q = brazos(foto, t) if nuevo else None; vida(dict(cara=False, brazos=q), t, A); e = cu(vida, min(t - ta, .25)); ta = t
            if pend: espera(); i = monta(pend[0], *I, TE)
            for x in T: x[0].send(e)
            if pend:
                if cada: cada(i, pend[0], pend[2], cu, vida)
                if ff:
                    while pasos_ < (t - t0) * 20: ff.stdin.write(i.tobytes()); pasos_ += 1
                if ventana:
                    cv2.imshow(V, i); k = cv2.waitKey(1) & 255
                    if k in (27, ord('q')): break
                    if k == ord('f'): cv2.setWindowProperty(V, cv2.WND_PROP_FULLSCREEN, 1 - cv2.getWindowProperty(V, cv2.WND_PROP_FULLSCREEN))
            retraso = time.time() - pend[1] if pend else 0; pend = (e, t, foto); n += 1; nl += 1
            if time.time() - tl > 5: print(f"{nl / (time.time() - tl):.1f} por segundo, retraso {retraso * 1e3:.0f} ms | {cu.dice()} | recorrido {cu.total:.0f}", flush=True); tl, nl = time.time(), 0
    finally:
        for x in T:
            try: x[0].send(None)
            except OSError: pass
        [q.join(2) for q in Q]; [q.terminate() for q in Q if q.is_alive()]
        if ff: ff.stdin.close(); ff.wait()
        if ventana: cv2.destroyAllWindows()
        del I; [(m.close(), m.unlink()) for m in M]
    return cu


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--camara', default='FaceTime'); ap.add_argument('--video'); ap.add_argument('--segundos', type=float, default=0); ap.add_argument('--graba'); ap.add_argument('--sin-ventana', action='store_true'); a = ap.parse_args(); import fumadora_viva as F
    try: correr(F.Camara(a.camara, a.video), a.segundos, not a.sin_ventana, a.graba)
    except KeyboardInterrupt: pass
