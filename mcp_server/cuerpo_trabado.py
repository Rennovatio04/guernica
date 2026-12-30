"""Boceto 3, segunda parte: el cuerpo trabado. Lo usa vistas_trabadas.py. Dos versiones:

Partido (la vigente): un solo cuerpo armado con vistas distintas. El tramo que se mueve (brazo, antebrazo, medio pecho) se
reemplaza por el mismo tramo visto por otra camara, con corte limpio. Nunca hay un miembro de mas.
Brazos (--doble): el brazo que se mueve se vuelve doble: el mismo brazo, visto por otra camara, gira desde el hombro de la vista de frente,
con el codo y la muneca en su sitio. Cuando el brazo se detiene, el doble se cierra sobre el y desaparece.
"""
from __future__ import annotations
import cv2, numpy as np, Vision

PUNTOS = {"cuello": "neck_1_joint", "hombro_i": "left_shoulder_1_joint", "hombro_d": "right_shoulder_1_joint", "codo_i": "left_forearm_joint",
          "codo_d": "right_forearm_joint", "mano_i": "left_hand_joint", "mano_d": "right_hand_joint"}
SEGURO = .3
SEGURO_MANO = .1     # rapida o borrosa, Vision la encuentra pero con poca seguridad (de frente: 13 de 100 con .3, 38 con .1)


def leer(pedido, w, h, masc=None):
    """Puntos del cuerpo mas grande: nombre -> (x, y). None si no hay cuerpo."""
    mejor, ancho, dudas = None, 0, set()
    for o in pedido.results() or []:
        p = o.recognizedPointsForJointsGroupName_error_(Vision.VNHumanBodyPoseObservationJointsGroupNameAll, None)[0] or {}
        d = {n: np.array([p[v].location().x * w, (1 - p[v].location().y) * h]) for n, v in PUNTOS.items() if v in p and p[v].confidence() > (SEGURO_MANO if n[:4] in ("mano", "codo") else SEGURO)}
        duda = {n for n in ("codo_i", "codo_d", "mano_i", "mano_d") if n in d and p[PUNTOS[n]].confidence() <= SEGURO}
        if len(d) < 2: continue
        t = max(np.ptp([v[0] for v in d.values()]), np.ptp([v[1] for v in d.values()]))
        if t > ancho: mejor, ancho, dudas = d, t, duda
    return confirma(mejor, dudas, masc) if mejor else None


def confirma(pose, dudas, masc=None):
    """Codos y manos dudosos valen solo si forman un brazo creible. Cuando la mano sale de cuadro, Vision la inventa sobre el pecho:
    queda sin codo, o el brazo se dobla sobre si mismo, o el hueso cae fuera de la silueta (visto en 36 cuadros reales).
    El color de piel no sirve de prueba: descarta manos buenas con poca luz."""
    for b in "id":
        nc, nm = "codo_" + b, "mano_" + b; s, c, m = pose.get("hombro_" + b), pose.get(nc), pose.get(nm)
        if nc in dudas:
            ok = s is not None and m is not None and _dentro(masc, s, c) and _dentro(masc, c, m)
            if ok:
                u, v = s - c, m - c; r = np.linalg.norm(v) / max(np.linalg.norm(u), 1)
                ok = .4 < r < 1.8 and (u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1) < .5      # abierto mas de 60 grados
            if not ok: pose.pop(nc); pose.pop(nm, None)
        elif nm in dudas:
            r = np.linalg.norm(m - c) / max(np.linalg.norm(c - s), 1) if c is not None and s is not None else 1.
            if c is None or not .4 < r < 2.2 or not _dentro(masc, c, m): pose.pop(nm)
    return pose


def _dentro(masc, a, b):
    """Verdadero si el hueso cae dentro de la silueta."""
    if masc is None: return True
    p = a + (b - a) * np.linspace(.1, .95, 8)[:, None]; h, w = masc.shape
    return (masc[np.clip(p[:, 1], 0, h - 1).astype(int), np.clip(p[:, 0], 0, w - 1).astype(int)] > 90).sum() >= 7


class Despertar:
    """El comportamiento en el tiempo. Moverse despierta la pieza por etapas: cara, un brazo, los dos, el pecho.
    Si llega a todo el cuerpo, se queda partido entre un gesto y otro. Al quedarse quieta la persona se recompone al reves:
    pecho, brazos y, al final, la cara."""
    CARA, UNO, DOS, PECHO, TODO = .06, .25, .5, .75, .93
    PACIENCIA = 2.      # segundos de pausa entre gestos antes de empezar a recomponerse

    def __init__(self): self.e, self.lleno, self.primero, self.t, self.gesto = 0., False, None, None, -9.

    def paso(self, mueve, vel, t, sube, baja):
        """mueve: 0 a 1, cuanto se mueve la persona. vel: velocidad de cada brazo."""
        dt = 0 if self.t is None else min(t - self.t, .25); self.t = t
        if mueve > .12: self.gesto = t
        if sube < .1: self.e, self.lleno = 1., False; return
        self.e = float(np.clip(self.e + ((.6 + .4 * mueve) * dt / sube if mueve > .12 else 0 if t - self.gesto < self.PACIENCIA else -dt / max(baja, .1)), 0, 1))
        self.lleno = self.e > (0. if self.lleno else self.TODO)
        if self.e < self.UNO * .8: self.primero = None
        elif self.primero is None and self.e >= self.UNO and max(vel.values()) > .4: self.primero = max(vel, key=vel.get)

    def permiso(self, q):
        n, b = q.split("_")
        return self.e >= self.PECHO if n == "pecho" else self.e >= self.DOS or (self.e >= self.UNO and b == self.primero)

    def piso(self): return .62 if self.lleno else 0.

    def piso_cara(self): return .62 if self.lleno or (self.CARA < self.e < 1 and self.t - self.gesto < self.PACIENCIA) else 0.


class Brazos:
    """Estado de los dos brazos: cuanto se mueven, que camara pone el doble y cuanto esta abierto."""
    ABRE, QUEDA = np.radians(42), np.radians(13)       # angulo al entrar y al quedar trabado

    GUARDA = .25

    def __init__(self, n):
        self.P = [{} for _ in range(n)]; self.visto = [{} for _ in range(n)]; self.t = None
        self.pres = {"i": 0., "d": 0.}; self.cam = {"i": None, "d": None}; self.vel = {"i": 0., "d": 0.}; self.lado = {"i": 1., "d": 1.}

    def ver(self, poses, t):
        """Suaviza los puntos; uno que falta se conserva un cuarto de segundo."""
        for P, V, p in zip(self.P, self.visto, poses):
            if p is None: p = {}
            for n, x in p.items():
                if n in P: P[n] = P[n] + (x - P[n]) * float(np.clip(np.linalg.norm(x - P[n]) / 21, .3, 1))
                else: P[n] = x
                V[n] = t
            for n in [n for n in P if t - V[n] > self.GUARDA]: del P[n]

    def _huesos(self, k, b): return [self.P[k].get(f"{n}_{b}") for n in ("hombro", "codo", "mano")]

    def _nota(self, rol, k, b, alto):
        """Que tan bien puede la camara k dar este brazo: sus huesos no deben verse mucho mas cortos ni largos que de frente."""
        A, B = self._huesos(rol, b), self._huesos(k, b)
        if any(x is None for x in A[:2] + B[:2]) or not alto[k] or not alto[rol]: return -1
        e = alto[rol] / alto[k]; n = 1.
        for i in (0, 1):
            if A[i + 1] is None or B[i + 1] is None: return min(n, .3)      # sin mano no empieza un doble nuevo, pero el que esta puede cerrarse
            r = np.linalg.norm(A[i + 1] - A[i]) / max(np.linalg.norm(B[i + 1] - B[i]) * e, 1)
            n = min(n, 1 - abs(np.log(max(r, .01))) / 1.1)
        return n

    def paso(self, rol, alto, t, aj, des=None):
        """rol: camara de frente. alto: de ojos a menton en cada camara, la medida comun entre vistas."""
        dt = 0 if self.t is None else min(t - self.t, .25); ant, self.t = getattr(self, "ant", {}), t; self.ant = {}
        for b in "id":
            q = self._huesos(rol, b); a = alto[rol]; v = 0.
            for n, x in zip(("codo", "mano"), q[1:]):
                if x is None or q[0] is None or not a: continue
                self.ant[(rol, b, n)] = r = (x - q[0]) / a
                if dt and (rol, b, n) in ant: v = max(v, float(np.linalg.norm(r - ant[(rol, b, n)])) / dt)
            self.vel[b] += (v - self.vel[b]) * min(dt / .12, 1)
            meta = float(np.clip((self.vel[b] * aj["Sensibilidad"] - .7) / 1.6, 0, 1))
            notas = {k: self._nota(rol, k, b, alto) for k in range(len(self.P)) if k != rol}; o = max(notas, key=notas.get)
            if self.pres[b] < .03 or self.cam[b] in (None, rol):
                # El doble se abre hacia el lado contrario al movimiento: queda detras, como la vista anterior.
                self.cam[b] = o if notas[o] > .35 else None
                if q[0] is not None and q[1] is not None: 
                    dx, dy = q[1] - q[0]; self.lado[b] = (1. if dx > 0 else -1.) * (-1. if dy > 1.6 * abs(dx) else 1.)   # colgando se abre hacia fuera
            if self.cam[b] is None or notas.get(self.cam[b], -1) < .1: meta = 0.
            p = self.pres[b]; self.pres[b] = p + (meta - p) * (1 - np.exp(-dt / max(aj["Entrada"] * .45 if meta > p else aj["Salida"] * .5, .05)))
            if meta < p and self.pres[b] < .02: self.pres[b] = 0.

    def pesos(self, rol): return [(self.cam[b], self.pres[b]) for b in "id" if self.cam[b] not in (None, rol)]

    def estado(self): return [round(float(self.pres[b]), 2) for b in "id"]

    def activo(self): return {self.cam[b] for b in "id" if self.pres[b] > .02 and self.cam[b] is not None}

    def dibuja(self, f, mf, rol, M, img, masc, alto, tinte):
        """Pone los brazos dobles sobre la vista de frente. M: transformacion que ya lleva esa vista."""
        for b in "id":
            k, p = self.cam[b], self.pres[b]
            if p <= .02 or k is None or k == rol or not alto[k] or not alto[rol]: continue
            A, B = self._huesos(rol, b), self._huesos(k, b)
            if any(x is None for x in A[:2] + B[:2]): continue
            z = M[0, 0]; A = [None if x is None else x * z + M[:, 2] for x in A]; e = z * alto[rol] / alto[k]
            u = p * p * (3 - 2 * p); g = self.lado[b] * (self.ABRE + (self.QUEDA - self.ABRE) * min(u / .7, 1))
            vis = float(np.clip(p / .25, 0, 1)); base = A[0]; capas = []
            for i in (0, 1):
                if A[i + 1] is None or B[i + 1] is None: break
                va, vb = A[i + 1] - A[i], B[i + 1] - B[i]; la, lb = np.linalg.norm(va), np.linalg.norm(vb)
                if lb < 4 or la < 4: break
                s = float(np.clip(la / lb, .6 * e, 1.7 * e)); ga = np.arctan2(va[1], va[0]) + g * (1 + .35 * i); gb = np.arctan2(vb[1], vb[0])
                # A lo largo del hueso se ajusta al de frente; a lo ancho conserva su tamano.
                R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                T = R(ga) @ np.diag([s, e]) @ R(-gb); Mk = np.column_stack([T, base - T @ B[i]]).astype(np.float32)
                capas.append((Mk, self._funda(masc[k], B[i], B[i + 1], alto[k], i))); base = base + R(ga) @ np.array([lb * s, 0])
            if not capas: continue
            if len(capas) == 1:                            # se perdio la mano: el brazo se desvanece hacia el codo, sin munon
                y, x = np.ogrid[:masc[k].shape[0], :masc[k].shape[1]]; v = B[1] - B[0]; q = ((x - B[0][0]) * v[0] + (y - B[0][1]) * v[1]) / max(v @ v, 1)
                capas[0] = (capas[0][0], (capas[0][1] * np.clip((1. - q) / .6, 0, 1)).astype(np.uint8))
            h, w = mf.shape; src = tinte(img[k], k)
            for Mk, m in capas:
                mm = cv2.warpAffine(m, Mk, (w, h)); ii = cv2.warpAffine(src, Mk, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                a = mm.astype(np.float32) * (vis / 255); som = 1 - .5 * cv2.GaussianBlur(a, (0, 0), 7) * (1 - a)
                f = (f * (som * (1 - a))[..., None] + ii * a[..., None]).astype(np.uint8); mf = np.maximum(mf, (a * 255).astype(np.uint8))
        return f, mf

    @staticmethod
    def _funda(masc, a, b, alto, i):
        """Silueta del tramo de brazo entre dos articulaciones; el antebrazo incluye la mano."""
        r0, r1 = ((.5, .42), (.42, .6))[i]; d = (b - a) / max(np.linalg.norm(b - a), 1); fin = b + d * alto * (1.05 if i else .1)
        c = np.zeros_like(masc); n = np.array([-d[1], d[0]]); r0, r1 = r0 * alto, r1 * alto
        cv2.fillPoly(c, [np.round([a + n * r0, fin + n * r1, fin - n * r1, a - n * r0]).astype(np.int32)], 255)
        cv2.circle(c, tuple(int(v) for v in a), int(r0), 255, -1); cv2.circle(c, tuple(int(v) for v in fin), int(r1), 255, -1)
        c = cv2.GaussianBlur(c, (5, 5), 0)
        if i == 0:                                         # en el hombro nace poco a poco del cuerpo, sin borde
            y, x = np.ogrid[:c.shape[0], :c.shape[1]]; q = ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / alto
            c = (c * np.clip((q + .1) / .45, 0, 1)).astype(np.uint8)
        return cv2.min(masc, c)


class Partido(Brazos):
    """Un solo cuerpo: cada tramo en movimiento cambia de vista. Brazo y antebrazo procuran venir de camaras distintas."""
    GUARDA, GIRO = .5, np.radians(16)
    TRAMOS = {"pecho_i": ("cuello", "hombro_i"), "pecho_d": ("cuello", "hombro_d"), "brazo_i": ("hombro_i", "codo_i"), "brazo_d": ("hombro_d", "codo_d"),
              "ante_i": ("codo_i", "mano_i"), "ante_d": ("codo_d", "mano_d")}

    def __init__(self, n):
        super().__init__(n); self.ant, self.falla = {}, {}
        self.pres, self.cam, self.vel = {q: 0. for q in self.TRAMOS}, {q: None for q in self.TRAMOS}, {q: 0. for q in self.TRAMOS}

    def _hueso(self, k, q): return [self.P[k].get(n) for n in self.TRAMOS[q]]

    def _nota(self, rol, k, q, alto):
        """De 0 a 1: que tan parecido mide el tramo en las dos vistas. Negativo: no se puede usar."""
        A, B = self._hueso(rol, q), self._hueso(k, q)
        if any(x is None for x in A + B) or not alto[k] or not alto[rol]: return -1
        a, b = A[1] - A[0], (B[1] - B[0]) * alto[rol] / alto[k]
        if self._estorbo(rol, q, alto[rol]) or self._estorbo(k, q, alto[k]): return -1
        if q.startswith("pecho"): return -1 if a[0] * b[0] <= 0 else 1 - abs(np.log(max(abs(a[0]) / max(abs(b[0]), 1), .01))) / 1.1
        for c in (rol, k):                                 # brazo plegado: sus tramos se enciman y el corte tomaria lo que no es
            h, m = self.P[c].get("hombro_" + q[-1]), self.P[c].get("mano_" + q[-1])
            if h is not None and m is not None and np.linalg.norm(m - h) < 1.5 * alto[c]: return -1
        return 1 - abs(np.log(max(np.linalg.norm(a) / max(np.linalg.norm(b), 1), .01))) / 1.0

    def _estorbo(self, c, q, alto):
        """Verdadero si en la vista c algo se cruza con el tramo: una mano sobre el pecho, el otro brazo o la cabeza."""
        P = self.P[c]; x0, x1 = self._hueso(c, q); l = q[-1]; otro = "d" if l == "i" else "i"
        if q.startswith("pecho"):
            i, d = P.get("hombro_i"), P.get("hombro_d")
            if i is None or d is None: return True
            a, b = min(i[0], d[0]) - .1 * alto, max(i[0], d[0]) + .1 * alto; y = min(i[1], d[1])
            return any(m is not None and a < m[0] < b and m[1] > y - .3 * alto for m in (P.get("mano_i"), P.get("mano_d")))
        # Brazo por delante del pecho, o sin los dos hombros para saberlo: no se parte, taparia la cara o el tronco.
        i, d = P.get("hombro_i"), P.get("hombro_d")
        if i is None or d is None: return True
        a, b = min(i[0], d[0]) + .1 * alto, max(i[0], d[0]) - .1 * alto; y = min(i[1], d[1]) - .3 * alto
        if any(P.get(n + l) is not None and a < P[n + l][0] < b and P[n + l][1] > y for n in ("codo_", "mano_")): return True
        def cerca(p): u = np.clip((p - x0) @ (x1 - x0) / max((x1 - x0) @ (x1 - x0), 1), 0, 1); return np.linalg.norm(p - x0 - u * (x1 - x0)) < .75 * alto
        if any(P.get(n + otro) is not None and cerca(P[n + otro]) for n in ("codo_", "mano_")): return True
        cu = P.get("cuello"); return q.startswith("ante") and cu is not None and np.linalg.norm(x1 - (cu - (0, 1.1 * alto))) < 1.5 * alto

    def _completo(self, k, q, masc, alto):
        """El hueso debe caer dentro de la silueta de la camara k; si no, esa vista no ve el tramo entero."""
        a, b = self._hueso(k, q); h, w = masc.shape; p = a + (b - a) * np.linspace(.1, 1, 8)[:, None]; d = (p[:, 0] >= 2) & (p[:, 0] < w - 2) & (p[:, 1] >= 2) & (p[:, 1] < h - 2)
        x, y = np.clip(p[:, 0], 0, w - 1).astype(int), np.clip(p[:, 1], 0, h - 1).astype(int); 
        if q.startswith("ante"):                           # la mano entera debe estar en cuadro: si no, sale cortada en recto
            u = b + (b - a) / max(np.linalg.norm(b - a), 1) * .5 * alto
            if not (4 <= u[0] < w - 4 and 4 <= u[1] < h - 4): return False
        return ((masc[y, x] > 110) & d).sum() >= 7

    def paso(self, rol, alto, t, aj, des=None):
        dt = 0 if self.t is None else min(t - self.t, .25); ant, self.t, self.ant = self.ant, t, {}; a = alto[rol]; meta = {}
        for q, (n0, n1) in self.TRAMOS.items():
            x0, x1 = self._hueso(rol, q); v = 0.
            if x1 is not None and x0 is not None and a:
                # Los brazos se miden contra su hombro; el pecho, contra el cuadro, porque es el tronco el que se mueve.
                h = np.zeros(2) if q.startswith("pecho") else self.P[rol].get("hombro_" + q[-1], x0); self.ant[(rol, q)] = r = (x1 - h) / a
                if dt and (rol, q) in ant: v = float(np.linalg.norm(r - ant[(rol, q)])) / dt
            self.vel[q] += (v - self.vel[q]) * min(dt / .12, 1)
            meta[q] = float(np.clip((self.vel[q] * aj["Sensibilidad"] - (.35 if q.startswith("pecho") else .6)) / 1.4, 0, 1))
        for b in "id":                                     # un brazo que se mueve arrastra entero a su brazo y, menos, a su lado del pecho
            m = max(meta["brazo_" + b], meta["ante_" + b]); meta["brazo_" + b] = meta["ante_" + b] = m; meta["pecho_" + b] = max(meta["pecho_" + b], .8 * m)
        if des: meta = {q: max(m, des.piso()) if des.permiso(q) else 0. for q, m in meta.items()}
        p1, p2 = sorted(("pecho_i", "pecho_d"), key=lambda q: -max(self.pres[q], .5 * meta[q])); meta[p2] = 0.   # solo medio pecho a la vez: el otro queda de frente
        for q in self.TRAMOS:
            notas = {k: self._nota(rol, k, q, alto) for k in range(len(self.P)) if k != rol}
            if self.pres[q] < .03 or self.cam[q] in (None, rol):
                otra = self.cam["brazo_" + q[-1]] if q.startswith("ante") else None
                o = max(notas, key=lambda k: notas[k] - (.35 if k == otra else 0) - (2 if t - self.falla.get((q, k), -9) < .5 else 0)); self.cam[q] = o if notas[o] > .4 else None
            k = self.cam[q]; perdido = k is None or notas.get(k, -1) < .05 or t - self.falla.get((q, k), -9) < .5 or any(t - self.visto[c].get(n, -9) > .12 for c in (rol, k) for n in self.TRAMOS[q])
            # Sin saber donde esta la mano, el brazo no se parte: quedaria un munon.
            perdido = perdido or (q.startswith("brazo") and "mano_" + q[-1] not in self.P[rol])
            m = 0. if perdido else meta[q]; p = self.pres[q]
            tau = .07 if perdido else aj["Entrada"] * .4 if m > p else aj["Salida"] * .5
            self.pres[q] = p + (m - p) * (1 - np.exp(-dt / max(tau, .05)))
            if m < p and self.pres[q] < .02: self.pres[q] = 0.

    def pesos(self, rol): return [(self.cam[q], self.pres[q]) for q in self.TRAMOS if self.cam[q] not in (None, rol)]

    def estado(self): return [round(float(self.pres[q]), 2) for q in self.TRAMOS]

    def activo(self): return {self.cam[q] for q in self.TRAMOS if self.pres[q] > .02 and self.cam[q] is not None}

    def dibuja(self, f, mf, rol, M, img, masc, alto, tinte):
        h, w = mf.shape; z = M[0, 0]; pon = lambda x: x * z + M[:, 2]; P = {n: pon(x) for n, x in self.P[rol].items()}; af = alto[rol] * z
        vivos = []
        for q in self.TRAMOS:
            k, p = self.cam[q], self.pres[q]
            if p <= .05 or k is None or k == rol or not alto[k] or not af: continue
            A, B = [P.get(n) for n in self.TRAMOS[q]], self._hueso(k, q)
            if any(x is None for x in A + B): continue
            if not self._completo(k, q, masc[k], alto[k]): self.falla[(q, k)] = self.t; continue
            vivos.append((q, k, float(np.clip((p - .05) / .3, 0, 1)), A, B, af / alto[k]))
        if not vivos: return f, mf
        f = f.copy()
        # 1. Se retira de la vista de frente el tramo que sera reemplazado, salvo donde pasa por delante del tronco.
        tronco = np.zeros((h, w), np.uint8); hi, hd, cu = P.get("hombro_i"), P.get("hombro_d"), P.get("cuello")
        if hi is not None and hd is not None:
            u, v = (hi, hd) if hi[0] < hd[0] else (hd, hi); g = .12 * af
            cv2.fillPoly(tronco, [np.round([u + (-g, -g), v + (g, -g), (v[0] + g * .6, h), (u[0] - g * .6, h)]).astype(np.int32)], 255)
            c = (u + v) / 2; cv2.ellipse(tronco, tuple(int(x) for x in c - (0, 1.0 * af)), (int(.95 * af), int(1.5 * af)), 0, 0, 360, 255, -1)       # y la cabeza
        quita = np.zeros((h, w), np.float32)
        for q, k, vis, A, B, e in vivos:
            if q.startswith("pecho"): continue
            pl = self._plano(h, w, A[0], A[1], af, q.startswith("ante"), 1.45)
            c, m = P.get("codo_" + q[-1]), P.get("mano_" + q[-1])
            if q.startswith("brazo") and c is not None and m is not None and not any(v[0] == "ante_" + q[-1] for v in vivos):
                u = (m - c) / max(np.linalg.norm(m - c), 1); r = np.zeros((h, w), np.uint8); cv2.circle(r, tuple(int(v) for v in m + u * .5 * af), int(1.3 * af), 255, -1)
                pl = pl * (1 - np.maximum(self._plano(h, w, c - u * .45 * af, m, af, True, 1.3), r / 255.))      # antebrazo y mano que no se reemplazan se quedan
            elif q.startswith("ante"):                     # la mano puede ir doblada: se retira en redondo
                u = (A[1] - A[0]) / max(np.linalg.norm(A[1] - A[0]), 1); r = np.zeros((h, w), np.uint8); cv2.circle(r, tuple(int(v) for v in A[1] + u * .5 * af), int(1.45 * af), 255, -1); pl = np.maximum(pl, r / 255.)
            quita = np.maximum(quita, pl * min(vis * 5, 1))
        mf = (mf * (1 - quita * (tronco < 128))).astype(np.uint8)
        # 2. Se ponen los tramos: pecho, brazos y antebrazos, en ese orden.
        listo = {}
        for q, k, vis, A, B, e in vivos:
            if k not in listo: listo[k] = tinte(img[k], k)
            a, b = A[1] - A[0], B[1] - B[0]
            if q.startswith("pecho"):
                T = np.column_stack([a, (0, e)]) @ np.linalg.inv(np.column_stack([b, (0, 1.)])); lado = np.sign(a[0]); an = abs(a[0]); D = 1.35 * an * (1 - vis) * lado
                Mk = np.column_stack([T, A[0] + (D, 0) - T @ B[0]]).astype(np.float32); plano = np.zeros((h, w), np.uint8); n0 = A[0]
                cv2.fillPoly(plano, [np.round([n0 + (lado * .1 * an, -.25 * af), A[1] + (lado * .22 * an, -.5 * af), (A[1][0] + lado * .22 * an, h), (n0[0] - lado * .55 * an, h)]).astype(np.int32)], 255)
                plano = cv2.GaussianBlur(plano, (3, 3), 0); m = masc[k].copy(); r = h // 10; m[-r:] = (m[-r:] * np.linspace(1, 0, r)[:, None]).astype(np.uint8)
            else:
                la, lb = np.linalg.norm(a), np.linalg.norm(b)
                if la < 4 or lb < 4: continue
                g = self.GIRO * (1 - vis) * (1 if a[0] > 0 else -1); ga, gb = np.arctan2(a[1], a[0]) + g, np.arctan2(b[1], b[0]); R = lambda x: np.array([[np.cos(x), -np.sin(x)], [np.sin(x), np.cos(x)]])
                T = R(ga) @ np.diag([np.clip(la / lb, .5 * e, 2 * e), e]) @ R(-gb); Mk = np.column_stack([T, A[0] - T @ B[0]]).astype(np.float32)
                plano = self._plano(h, w, A[0], A[0] + R(g) @ a, af, q.startswith("ante"), 1., True); m = masc[k]
            x, y, bw, bh = cv2.boundingRect(plano)         # solo se trabaja en el recuadro del tramo
            if bw < 2 or bh < 2: continue
            x0, y0, x1, y1 = max(x - 14, 0), max(y - 14, 0), min(x + bw + 14, w), min(y + bh + 14, h); zona = np.s_[y0:y1, x0:x1]; tam = (x1 - x0, y1 - y0)
            Mk = Mk - np.float32([[0, 0, x0], [0, 0, y0]])
            aa = cv2.multiply(cv2.warpAffine(m, Mk, tam), plano[zona], scale=min(vis * 5, 1) / 65025., dtype=cv2.CV_32F)
            ii = cv2.warpAffine(listo[k], Mk, tam, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            na = 1 - aa; luz = (1 - .45 * cv2.blur(aa, (19, 19)) * na) * na; filo = 1 - 1.6 * aa * na
            f[zona] = cv2.convertScaleAbs(cv2.add(cv2.multiply(f[zona], cv2.merge([luz * filo] * 3), dtype=cv2.CV_32F), cv2.multiply(ii, cv2.merge([aa * filo] * 3), dtype=cv2.CV_32F)))
            mf[zona] = np.maximum(mf[zona], cv2.convertScaleAbs(aa, alpha=255))
        return f, mf

    @staticmethod
    def _plano(h, w, a, b, alto, mano, grueso, entero=False):
        """Plano de corte alrededor de un hueso, con los extremos al sesgo. El del antebrazo alcanza la mano."""
        d = (b - a) / max(np.linalg.norm(b - a), 1); n = np.array([-d[1], d[0]]); s = .16 * alto * d
        r0, r1 = np.array((.46, 1.) if mano else (.62, .46)) * alto * grueso; fin = b + d * alto * (1.25 if mano else .06)
        c = np.zeros((h, w), np.uint8); cv2.fillPoly(c, [np.round([a + n * r0 + s, fin + n * r1 + s, fin - n * r1 - s, a - n * r0 - s]).astype(np.int32)], 255)
        c = cv2.GaussianBlur(c, (3, 3), 0)
        return c if entero else c.astype(np.float32) / 255
