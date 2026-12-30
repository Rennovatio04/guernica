"""Transformar como pintaba Picasso: no se derrite una forma en otra, se REPINTA encima. Gesto SIMULADO (no hay camara).
Fuente (Zervos 1935): «no las etapas, sino las metamorfosis»; «suma de destrucciones»; «el rojo que quite de un lugar aparece en otro».
Propuesta nuestra: brochazos que destruyen lo viejo, restos de lo anterior que se quedan, y el blanco del recibo que reaparece en la venda.
Uso: .venv/bin/python prueba_repinta.py [segundo ...]"""
import sys, subprocess, cv2, numpy as np
import prueba_transforma as P
from prueba_transforma import E, X, K, S, Vivo, W, H, FPS, DUR, AQUI, me
SAL = AQUI / 'repinta'

def brocha(caja, u, sem, ancho=70):
    """Mascara 0..1: una brocha recorre la caja en zigzag, de arriba abajo; entre sus pelos queda lo de antes."""
    m = np.zeros((H, W), 'uint8')
    if u <= 0: return m[..., None] / 255.
    r = np.random.default_rng(sem); x0, y0, x1, y1 = caja; n = max(2, int(np.ceil((y1 - y0) / (ancho * .72)))); paso = (y1 - y0) / n; total = n * u
    for k in range(n):
        v = float(np.clip(total - k, 0, 1)); pelos = np.linspace(-ancho / 2, ancho / 2, 15)
        if v <= 0: break
        for d in pelos:
            a, fin = r.uniform(-14, 10), v * (1 + r.uniform(-.05, .05)) if v < 1 else 1.05; g = int(r.integers(4, 9)); falta = r.random() < .07
            q = np.linspace(0, fin, 14); xs = x0 + a + (x1 - x0) * (q if k % 2 == 0 else 1 - q); ys = y0 + paso * (k + .5) + d + 10 * np.sin(q * 3 + k) - 16 * (q - .5)
            cv2.polylines(m, [np.int32(np.stack([xs, ys], 1) * 16)], False, 0 if falta and v >= 1 else 255, g, cv2.LINE_AA, 4)
    return m[..., None] / 255.

def pasar(L, viejo, nuevo, caja, u, sem):
    """Destruye `viejo` a brochazos y deja `nuevo`. Con u=1 quedan restos."""
    if u <= 0: return viejo()
    n = L.n; i, f = L.i.copy(), L.fig.copy(); nuevo(); i2, f2, n2 = L.i, L.fig, L.n; L.i, L.fig, L.n = i, f, n; viejo(); m = brocha(caja, u, sem)
    L.i = (L.i * (1 - m) + i2 * m).astype(i2.dtype); mf = m if L.fig.ndim == 3 else m[..., 0]; L.fig = np.where(mf > .5, f2, L.fig); L.n = n2

nada = lambda: None
L_ = lambda t, a, b: float(np.clip((t - a) / (b - a), 0, 1))
def tiempos(t):
    e = P.estado(t); e['x0'] = min(e['x0'], 1530.); e['prende'] = L_(t, 2.6, 2.75) * (1 - L_(t, 21, 21.2))
    e['n1'] = [L_(t, 6.2 + .7 * k, 6.9 + .7 * k) for k in range(7)]; e['n2'] = [L_(t, 7.5 + .7 * k, 8.2 + .7 * k) for k in range(7)]
    e['mesa'] = L_(t, 10.9, 12.7); e['clave'] = L_(t, 12.8, 13.5); e['quita'] = L_(t, 13.8, 15.4)
    if e['fz'] > 0: e['otra'] = (e['otra'][0], (e['otra'][1][0] + 110, e['otra'][1][1]))
    return e

def pinta(oscuro, e):
    L = Vivo.nuevo(oscuro, .5 + 1.1 * e['u']); P.lugar(L)
    def en_n(n, f, *a):
        def g(): L.n = n; f(L, *a)
        return g
    pasar(L, en_n(200, P.consejo, e['veta'], 0.), en_n(200, P.consejo, 1., 1.), (1090, 170, 1640, 930), e['mesa'], 1)
    en_n(700, E.madre, 1.)(); c = e['lampara'][1]
    pasar(L, nada, en_n(900, P.recibo, c, 1., 1.), (160, 606, 410, 712), e['quita'], 3)      # el blanco que se quita alla, aparece aqui
    pasar(L, en_n(900, P.recibo, c, e['papel'], 0.), nada, (c[0] - 60, c[1] + 6, c[0] + 60, 760), e['quita'], 2)
    en_n(1000, E.protagonista, e['u'], e['lampara'], e['otra'])()
    pasar(L, nada, en_n(1300, P.llave, 1.), (1090, 630, 1350, 910), e['clave'], 4)
    for k in range(7):
        x = 300 + 112 * k; a, b = e['n1'][k], e['n2'][k]; f = lambda v: en_n(1400 + k * 20, P.mochila, k, x, v); caja = (x - 26, 722, x + 126, 912)
        pasar(L, f(.5) if b > 0 else f(0.), f(1.) if b > 0 else f(.5), caja, b if b > 0 else a, 10 + k + (30 if b > 0 else 0))
    return L.fin()

def cuadro(t):
    E.foco = X.telefono; cv2.setNumThreads(1); e = tiempos(t)
    if e['x0'] < -10: e['x0'] = -20
    c, o = pinta(False, e).astype('float32'), pinta(True, e).astype('float32'); m = np.zeros((H, W), 'uint8'); x, y = e['lampara'][1]
    cv2.fillPoly(m, [np.int32(np.array([(x, y - 90)] + e['luz']) * 16)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m, [np.int32([(x + r * np.cos(a), y - 60 + r * np.sin(a)) for a, r in zip(np.linspace(0, 6.28, 9)[:-1] + .2, (84, 66, 92, 70, 88, 64, 90, 72))])], 255, cv2.LINE_AA)
    m = m[..., None] / 255. * e['prende']; i = np.clip(o * (1 - m) + c * m, 0, 255).astype('uint8'); w = 'objetivo' if e['palabra'] else 'persona'
    C = [(628, 78, 356, 344, w + ' .98')] + ([(296, 360, 196, 262, w + ' .91')] if t > 5.6 else []) + ([(1080, 634, 150, 200, w + ' .37')] if t > 13.6 else [])
    C += [(300 + 112 * k, 730, 98, 164, f'.{(81, 74, 88, 69, 77, 83, 71)[k]}') for k in range(7) if e['palabra']]
    return P.cortina(K.cuadros(i, C if 3 < t else []), e['x0'], e['agarre'], e['fz'])

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    SAL.mkdir(exist_ok=True); T = [float(x) for x in sys.argv[1:]]
    with ProcessPoolExecutor(8) as ex:
        if T:
            r = [cv2.resize(x, (800, 450), interpolation=cv2.INTER_AREA) for x in ex.map(cuadro, T)]; r += [np.zeros_like(r[0])] * (len(r) % 2); cv2.imwrite(str(SAL / 'momentos.png'), np.vstack([np.hstack(r[k:k + 2]) for k in range(0, len(r), 2)]))
        else:
            p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(SAL / 'repinta.mp4')], stdin=subprocess.PIPE)
            for x in ex.map(cuadro, [k / FPS for k in range(FPS * DUR)], chunksize=4): p.stdin.write(x.tobytes())
            p.stdin.close(); print('ffmpeg', p.wait())
