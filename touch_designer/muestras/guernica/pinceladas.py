"""Repintar sin tiras ni cortes: el dibujo nuevo aparece plano por plano, cada uno entero y con su contorno, encima del anterior; lo viejo que sobra se seca y se va.
Sustituye a prueba_repinta.brocha, cuyas tiras horizontales parecian falla de video (Mariano, 29-dic-2026)."""
import cv2, numpy as np
suave = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))

def pasos(L, n, f, a, suelto, zona, grupos=16, omite=0):
    """Estados acumulados del dibujo: tras cada plano con sus lineas. Lista de (color, transparencia) en 8 bits, recortados a la zona. omite: cuantos trazos del principio no se pintan, porque el dibujo anterior ya los tiene."""
    clases, foto = [], []
    def corre(fondo, cortes=None):
        hondo = [0]; k = [0]; sal = []
        def envuelve(g, nombre):
            def h(*x, **y):
                if hondo[0]: return g(*x, **y)
                if cortes is None: clases.append(nombre)
                elif k[0] in cortes: sal.append(L.i[zona].copy())
                hondo[0] += 1; antes = L.i.copy() if k[0] < omite else None
                try:
                    o = g(*x, **y)
                    if antes is not None: L.i = antes
                    return o
                finally: hondo[0] -= 1; k[0] += 1
            return h
        L.i = np.full((900, 1600, 3), fondo, 'float32'); L.n, L.suelto = n, suelto; L.plano, L.linea = envuelve(L.plano, 'p'), envuelve(L.linea, 'l')
        try: f(L, *a)
        finally: del L.plano, L.linea
        sal.append(L.i[zona].copy()); return sal
    corre(0.); P = [k for k, c in enumerate(clases) if c == 'p' and k > omite]; cortes = set(P[int(j)] for j in np.linspace(0, len(P) - 1, min(grupos - 1, len(P)))) if P else set()
    for x, y in zip(corre(0., cortes), corre(255., cortes)): t = 1 - (y - x).mean(2, keepdims=True) / 255.; foto.append((np.clip(x, 0, 255).astype('uint8'), np.clip(t * 255, 0, 255).astype('uint8')))
    return foto

def frente(h, w, u, sem):
    """Una sola orilla de brocha que avanza en diagonal; delante no hay nada y detras todo esta pintado: no deja huecos."""
    r = np.random.default_rng(sem); an = r.choice([-1, 1]) * r.uniform(.5, 1.1) + (np.pi if r.random() < .3 else 0); x, y = np.meshgrid(np.arange(w, dtype='float32'), np.arange(h, dtype='float32')); c, s = np.cos(an), np.sin(an)
    a, b = x * c + y * s, -x * s + y * c; lo, hi = float(a.min()), float(a.max()); b0 = float(b.min()); pelo = cv2.GaussianBlur(r.uniform(-1, 1, (1, int(b.max() - b0) + 4)).astype('float32'), (0, 0), 5)[0] * 60
    q = a + pelo[(b - b0).astype('int32')]; return suave((lo - 40 + (hi - lo + 80) * u - q) / 14 + .5).astype('float32')[..., None]

class Repinta:
    """viejo: (color, transparencia) terminado. nuevos: pasos() del dibujo siguiente, o None si solo se va."""
    def __init__(s, viejo, nuevos, sem, queda=None):
        s.c, s.t = viejo; s.queda = queda; s.N = nuevos; s.sem = sem
        if nuevos is None: return
        antes = np.zeros((*s.c.shape[:2], 4), 'float32'); s.cajas, pesos = [], []
        for c, t in nuevos:
            z = np.dstack([c, t]).astype('float32'); d = np.abs(z - antes).max(2); visto = z[..., :3] + s.c * (1 - z[..., 3:] / 255.); pre = antes[..., :3] + s.c * (1 - antes[..., 3:] / 255.); y, x = np.nonzero(d > 2)
            s.cajas.append((y.min(), y.max() + 1, x.min(), x.max() + 1) if len(x) else None); pesos.append(np.sqrt(float((np.abs(visto - pre).max(2) > 24).sum())) + 1.); antes = z
        s.fin = np.cumsum(pesos) / np.sum(pesos)
    def __call__(s, u):
        if s.N is None: k = 1 - float(suave(u)); return s.c * k, s.t * k
        g = min(u / .86, 1.); k = int(np.searchsorted(s.fin, g)) if g < 1 else len(s.N) - 1; ini = s.fin[k - 1] if k else 0.; v = 1. if g >= 1 else float((g - ini) / (s.fin[k] - ini)); C, T = (x.astype('float32') for x in s.N[k]); T /= 255.
        if v < 1 and s.cajas[k]:
            y0, y1, x0, x1 = s.cajas[k]; z = np.s_[y0:y1, x0:x1]; m = frente(y1 - y0, x1 - x0, v, s.sem + k)
            if k: c, t = s.N[k - 1]; c, t = c[z].astype('float32'), t[z].astype('float32') / 255.
            else: c = t = 0.
            C[z] = c + (C[z] - c) * m; T[z] = t + (T[z] - t) * m
        if s.queda is not None: q = float(suave((u - .45) / .55)); return C + (s.c + (s.queda[0] - s.c) * q) * (1 - T), T + (s.t + (s.queda[1] - s.t) * q) * (1 - T)      # mismo cuerpo: solo cambian los planos de la cara
        seca = (1 - T) * (1 - float(suave((u - .5) / .5))); return C + s.c * seca, T + s.t * seca
