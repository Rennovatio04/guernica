"""La fumadora en vivo. Este programa mira a la persona y calcula solo la FORMA; TouchDesigner (fumadora_viva.toe) pone la pintura.

  .venv/bin/python mcp_server/fumadora_viva.py                       (camara FaceTime)
  .venv/bin/python mcp_server/fumadora_viva.py --video ARCHIVO.mp4   (prueba con una grabacion, en ciclo)

Usa el mismo dibujo de muestras/boceto_grupo_pintado.py. Cara y brazos van al instante; la conducta (cuanto se desarma) es la de Despertar.
Vision lee la cara; MediaPipe lee los brazos: Vision los pierde en 7 de cada 10 cuadros cuando la persona esta cerca.
Escribe touch_designer/live/fumadora.bin: cabecera de 16 enteros + 2 ranuras (imagen 720x1280x4 uint8 y tabla 2x256x4 float32).
  imagen: R color, G linea, B plano (numeros de la tabla).  tabla: fila 0 color y direccion del pincel; fila 1 luz y sequedad (-1: sin luz).
Si la camara deja de dar imagen se vuelve a abrir; el programa no se cierra."""
from __future__ import annotations
import argparse, json, os, sys, threading, time, traceback
from collections import deque
from pathlib import Path
import cv2, numpy as np, objc, Quartz, Vision, mediapipe as mp
from mediapipe.tasks.python import vision as mpv, BaseOptions

RAIZ = Path(__file__).resolve().parents[1]; LIVE = RAIZ / 'touch_designer' / 'live'; sys.path[:0] = [str(RAIZ / 'mcp_server'), str(RAIZ / 'touch_designer' / 'muestras')]
import boceto_grupo_pintado as B
from cuerpo_trabado import Despertar
from vistas_trabadas import _cg, _region, camaras
W, H = 1280, 720; AJUSTES = dict(Sube=10., Baja=6., Eco=0., Espejo=1., Soltura=1.)


# ---------------------------------------------------------------- la forma
class Forma(B.Pintura):
    """Recibe las mismas ordenes que la pintura, pero solo anota que color y que linea hay en cada punto."""
    def __init__(s, x0=-430, y0=-72, ancho=1480):
        s.o, s.e = np.array([x0, y0], float), W / ancho; s.ruido = np.random.default_rng(4).normal(0, 1, (256, 24, 24, 2)); s.R, s.G, s.P = (np.zeros((H, W), 'uint8') for _ in range(3)); s.fijo = False; s.limpia()

    def limpia(s): s.R[:] = 0; s.G[:] = 0; s.P[:] = 0; s.n, s.k, s.suelto = 0, 0, 1.; s.T = np.zeros((2, 256, 4), 'float32'); s._tinta(B.TELA, None, 0, -9)
    def _tinta(s, col, luz, ang, seco):
        k = min(s.k, 255); s.k += 1; s.T[0, k, :3] = col[::-1]; s.T[0, k, 3] = int(round(np.degrees(-ang) / 22.5)) % 8; s.T[1, k, :3] = (-1, -1, -1) if luz is None else luz[::-1]; s.T[1, k, 3] = seco; return k
    def _px(s, P): return (np.asarray(P, float)[:, :2] - s.o) * s.e
    def _zona(s, Q, m):
        a, b = np.floor(Q.min(0) - m).astype(int), np.ceil(Q.max(0) + m).astype(int) + 1; x0, y0, x1, y1 = max(a[0], 0), max(a[1], 0), min(b[0], W), min(b[1], H); return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None
    @staticmethod
    def _llena(m, Q): cv2.fillPoly(m, [np.round(Q * 8).astype(np.int32)], 255, shift=3)
    def masc(s, P, dx=0, dy=0): m = np.zeros((H, W), 'uint8'); s._llena(m, s._px(P) + np.array([dx, dy]) * s.e); return m

    def plano(s, P, col, ang=0., g=8, dib=None, dc=B.NEGRO, paso=26, seco=.3, dentro=None, fig=0, luz=None, trans=None):
        n = s.n % 256; s.n += 1; Q = s._px(P); pura = np.zeros((H, W), 'uint8'); k = s._tinta(col, luz, ang, seco); z = s._zona(Q, 24)
        if z:
            x0, y0, x1, y1 = z; q = np.array([x0, y0]); s._llena(pura, Q); m = np.zeros((y1 - y0, x1 - x0), 'uint8'); s._llena(m, Q - q + np.clip(s.ruido[n, 0, 0] * 3.2 * s.suelto, -11, 11) * s.e)
            if dentro is not None: pura = cv2.min(pura, dentro); m = cv2.min(m, dentro[y0:y1, x0:x1])
            v = m > 0; s.R[y0:y1, x0:x1][v] = k; s.P[y0:y1, x0:x1][v] = k; s.G[y0:y1, x0:x1][pura[y0:y1, x0:x1] > 0] = 0
            if dib: s._motivo(Q, pura, z, dib, dc, ang, paso * s.e, n)
        if g: s.linea(np.vstack([np.asarray(P, float)[:, :2], np.asarray(P, float)[:1, :2]]), g, dentro=dentro)
        return pura

    def _motivo(s, Q, pura, z, dib, dc, ang, paso, n):
        x0, y0, x1, y1 = z; q0 = np.array([x0, y0]); m = np.zeros((y1 - y0, x1 - x0), 'uint8'); ru = s.ruido[n]; trazos = {}
        if dib in ('rayas', 'rombos'):
            c = np.array([W / 2, H / 2]) if s.fijo else Q.mean(0); esq = np.array([(x, y) for x in (Q[:, 0].min(), Q[:, 0].max()) for y in (Q[:, 1].min(), Q[:, 1].max())]) - c; R = 1000 if s.fijo else 420
            for v, an in enumerate((ang,) if dib == 'rayas' else (ang + .75, ang - .75)):
                d = np.array([np.cos(an), np.sin(an)]); nn = np.array([-d[1], d[0]]); p = esq @ nn
                for j in range(int(p.min() // paso), int(p.max() // paso) + 2):
                    r = ru[v + 1, j % 24]; q = c + nn * (j * paso + r[0] * paso * .12) - q0; trazos.setdefault(paso * (.24 if dib == 'rayas' else .13) * (1 + .12 * r[1]), []).append(np.array([q - d * R, q + nn * r[1] * 5, q + d * R]))
        else:
            t = np.linspace(0, 1, 11)[:, None]
            for i, y in enumerate(np.arange(Q[:, 1].min(), Q[:, 1].max() + paso, paso)):
                for j, x in enumerate(np.arange(Q[:, 0].min(), Q[:, 0].max() + paso, paso)):
                    r = ru[i % 24, j % 24]; p = np.array([x + (paso / 2 if i % 2 else 0), y]) - q0 + r * paso * .1
                    if dib == 'puntos': trazos.setdefault(paso * .42, []).append(np.array([p, p + r * 2 + .1]))
                    elif dib == 'bordado': w = r[0] * 9; trazos.setdefault(paso * .13, []).append(p + np.hstack([np.cos(w + 7 * t), np.sin(w + 7 * t)]) * paso * .42 * (1 - .8 * t))
                    else: trazos.setdefault(paso * .16, []).append(p + np.array([(-.5, .2), (0, -.25), (.5, .2)]) * paso)
        for g, L in trazos.items(): cv2.polylines(m, [np.round(x * 8).astype(np.int32) for x in L], False, 255, max(int(round(g)), 1), 8, 3)
        k = s._tinta(dc, None, ang, .35); s.R[y0:y1, x0:x1][cv2.min(m, pura[y0:y1, x0:x1]) > 0] = k

    def linea(s, P, g=8, col=B.NEGRO, dentro=None, seco=.5, duda=0.):
        n = s.n % 256; s.n += 1; Q = s._px(P)
        if duda and s.ruido[n, 1, 0, 0] > .4: s.n -= 1; s.linea(np.asarray(P, float)[:, :2] + s.ruido[n, 1, 1] * 8, g * .4, B.GRIS, dentro, 1.2); s.n = n + 1
        e = max(int(round(g * s.e)), 1); z = s._zona(Q, e + 2)
        if not z: return
        x0, y0, x1, y1 = z; q = [np.round((Q - (x0, y0)) * 8).astype(np.int32)]; negra = col is B.NEGRO
        if negra and dentro is None: cv2.polylines(s.G[y0:y1, x0:x1], q, False, 255, e, cv2.LINE_AA, 3); return
        m = np.zeros((y1 - y0, x1 - x0), 'uint8'); cv2.polylines(m, q, False, 255, e, cv2.LINE_AA, 3)
        if dentro is not None: m = cv2.min(m, dentro[y0:y1, x0:x1])
        if negra: s.G[y0:y1, x0:x1] = cv2.max(s.G[y0:y1, x0:x1], m)
        else: k = s._tinta(col, None, 0, .2); v = m > 127; s.R[y0:y1, x0:x1][v] = k; s.G[y0:y1, x0:x1][v] = 0

    def imagen(s): return cv2.merge([s.R, s.G, s.P, np.full((H, W), 255, 'uint8')])


def fondo(L, e, f):
    """Su cuarto: el mismo de la escena, abierto hacia los lados. Se inclina con los brazos."""
    L.fijo = True
    L.plano([(-460, -130), (-60, -130), (-150 + e * .4, 540), (-460, 560)], B.VERDE, 1.2, 10, 'rayas', B.NEGRO, 40); L.plano([(-60, -130), (560, -130), (500 + e, 480), (-150 + e * .4, 520)], B.VIOL, .4, 10, luz=B.NOCHE)
    L.plano([(560, -130), (840, -130), (815 + f * .3, 600), (500 + e, 560)], B.NOCHE, 1.57, 11, seco=.2); L.plano([(600, 30), (800, 24), (785 + f * .3, 520), (580 + e * .5, 520)], B.AMAR, 1.57, 9, luz=B.OCRE, seco=.5)
    L.plano([(840, -130), (1060, -130), (1060, 620), (815 + f * .3, 600)], B.OCRE, 2.0, 10, 'rayas', B.ROJO, 42); L.plano([(-460, 520), (-150 + e * .4, 500), (500 + e, 480), (815 + f * .3, 560), (1060, 590), (1060, 860), (-460, 860)], B.ROJO, .15, 10, 'rombos', B.NOCHE, 60, luz=B.hx('9E2A1E'), seco=.35)
    L.fijo = False


# ---------------------------------------------------------------- mirar a la persona
class Mirada:
    """Cara, boca, ojos y brazos en un cuadro. Con la cabeza hacia atras usa la ultima caja buena (ver leer_rostro.py)."""
    def __init__(s): s.buena = None; s.ojo = deque(maxlen=250)

    def __call__(s, bgr):
        with objc.autorelease_pool(): return s._mira(bgr)                          # sin esto macOS guarda cada cuadro para siempre

    def _mira(s, bgr):
        h, w = bgr.shape[:2]; V = Vision; nuevo = lambda: V.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None); img = _cg(bgr); man = nuevo()
        r, q = V.VNDetectFaceRectanglesRequest.alloc().init(), V.VNDetectFaceLandmarksRequest.alloc().init(); r.setRevision_(3); man.performRequests_error_([q], None); nuevo().performRequests_error_([r], None)      # separados a proposito
        mayor = lambda F: max(F, key=lambda f: f.boundingBox().size.width) if F else None; f, g = mayor(r.results()), mayor(q.results()); caja = lambda o: np.array([o.boundingBox().origin.x, o.boundingBox().origin.y, o.boundingBox().size.width, o.boundingBox().size.height])
        d = dict(cara=False); yaw = float(f.yaw() or 0) if f else 0; normal = g is not None and g.landmarks() is not None
        if normal:
            C = [g]
            if f and abs(yaw) < .5: s.buena = (caja(g), caja(f))
        elif f and s.buena:
            a, b = s.buena; e = caja(f); m = a.copy(); m[:2] += e[:2] + e[2:] / 2 - b[:2] - b[2:] / 2; C = []
            for k in (a, m, (a + m) / 2): q = V.VNDetectFaceLandmarksRequest.alloc().init(); q.setInputFaceObservations_([V.VNFaceObservation.observationWithBoundingBox_(Quartz.CGRectMake(*k))]); man.performRequests_error_([q], None); C += [o for o in q.results() or [] if o.landmarks()]
        else: C = []
        if not C: return d
        ancho = (caja(C[0]) if normal else s.buena[0])[2] * w; L = C[0].landmarks(); boca = float(np.median([np.ptp(_region(o.landmarks().innerLips(), w, h)[:, 1]) for o in C])) / ancho
        ojos = [float(np.ptp(p[:, 1]) / max(np.ptp(p[:, 0]), 1)) for p in sorted((_region(L.leftEye(), w, h), _region(L.rightEye(), w, h)), key=lambda p: p[:, 0].mean())]; x = _region(L.faceContour(), w, h)[:, 0]
        frente = normal and f is not None and abs(yaw) < .4
        if frente: s.ojo.append(ojos)
        d.update(cara=True, boca=boca if abs(yaw) < .75 else None, ojos=np.array(ojos) / np.median(s.ojo, axis=0) if frente and len(s.ojo) > 8 else None, giro=float(np.clip((_region(L.noseCrest(), w, h)[:, 0].mean() - (x.min() + x.max()) / 2) / max(np.ptp(x) / 2, 1), -1, 1)) if normal else None)
        return d


class Brazos:
    """Angulo y escorzo de brazo y antebrazo: [lado de la imagen: izquierda, derecha][brazo, antebrazo]. Estima tambien lo que sale del cuadro."""
    def __init__(s):
        o = mpv.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(RAIZ / 'mcp_server/modelos/pose_landmarker_full.task')), running_mode=mpv.RunningMode.VIDEO, min_pose_detection_confidence=.5, min_pose_presence_confidence=.5, min_tracking_confidence=.5); s.l, s.t, s.antes = mpv.PoseLandmarker.create_from_options(o), 0, deque()

    def cambio(s, bgr, t):
        """Que % de la imagen cambio en .2 s. Quieto, aun con grano y respiracion, da 0; moviendose, casi siempre mas de 9."""
        g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype('f4'), (0, 0), 1); s.antes.append((t, g))
        while len(s.antes) > 2 and t - s.antes[1][0] >= .2: s.antes.popleft()
        d = g - s.antes[0][1]; return float((np.abs(d - np.median(d)) > 14).mean() * 100)

    def __call__(s, bgr, t):
        s.t = max(s.t + 1, int(t * 1000)); cam = s.cambio(bgr, t); r = s.l.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), s.t)
        if not r.pose_landmarks: return None
        p = np.array([(q.x * bgr.shape[1], q.y * bgr.shape[0], q.visibility) for q in r.pose_landmarks[0]]); m = np.array([(q.x, q.y, q.z) for q in r.pose_world_landmarks[0]])
        if min(p[0, 2], max(p[11, 2], p[12, 2])) < .6: return None                       # sin nariz ni hombros claros: no es una persona
        a, l, v, f = np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)); alto, ancho = bgr.shape[:2]
        for j, H in enumerate(((12, 14, 16), (11, 13, 15))):
            for k in (0, 1): u = p[H[k + 1], :2] - p[H[k], :2]; w = m[H[k + 1]] - m[H[k]]; a[j, k] = np.arctan2(u[1], u[0]); l[j, k] = np.hypot(*w[:2]) / max(np.linalg.norm(w), 1e-6); v[j, k] = min(p[H[k], 2], p[H[k + 1], 2]); x, y = p[H[k + 1], :2]; f[j, k] = float(np.clip(min(x, ancho - x, y, alto - y) / 70, 0, 1))
        return dict(ang=a, largo=l, vis=v, dentro=f, cambio=cam, mun=p[[16, 15], :2])                                          # dentro: 1 si esa articulacion se ve, 0 si salio del cuadro y es una estimacion, que tiembla


class Manos:
    """Hasta dos manos: muneca, rumbo, cinco dedos (0 doblado, 1 abierto) y rumbo del costado del pulgar."""
    def __init__(s): s.l, s.t = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(RAIZ / 'mcp_server/modelos/hand_landmarker.task')), running_mode=mpv.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=.4, min_hand_presence_confidence=.4, min_tracking_confidence=.4)), 0

    def __call__(s, bgr, t):
        s.t = max(s.t + 1, int(t * 1000)); r = s.l.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), s.t); O = []
        for h, w in zip(r.hand_landmarks, r.hand_world_landmarks):
            p = np.array([(a.x * bgr.shape[1], a.y * bgr.shape[0]) for a in h]); g = np.array([(a.x, a.y, a.z) for a in w]); d = lambda a, b: np.linalg.norm(g[a] - g[b]); u = p[9] - p[0]; l = np.linalg.norm(u)
            if l < 8: continue
            O.append(dict(mun=p[0], tam=l, ang=np.arctan2(u[1], u[0]), canto=(p[5] - p[17]) / l / .62, dedos=np.clip([(d(4, 17) / max(d(5, 17), 1e-6) - 1.05) / .85] + [(d(k + 3, 0) / max(d(k, 0), 1e-6) - 1.12) / .5 for k in (5, 9, 13, 17)], 0, 1)))
        return O


# ---------------------------------------------------------------- la conducta
class Vida:
    """De lo que se ve a como esta ella. Todo depende de segundos, no de cuadros."""
    CALMA = np.arctan2([[.95, .43], [.94, .78]], [[-.30, .90], [.35, -.62]])      # manos en el regazo
    GIRO = [[1.9, 1.2], [1.2, .3]]                                                  # rumbo por el que un brazo baja del gesto a la calma

    def __init__(s):
        s.des, s.t, s.ang, s.g = Despertar(), None, s.CALMA.copy(), 0.; s.dedos, s.canto, s.gira, s.t_mano = np.full((2, 5), .85), np.ones(2), np.zeros(2), [-9., -9.]; s.largo, s.ub, s.peso, s.pos, s.rastro, s.crudo, s.vels = np.ones((2, 2)), 0., np.zeros((2, 2)), None, deque(), s.CALMA.copy(), deque(); s.cara, s.w, s.vel, s.boca, s.ojos, s.hay = 0., 0., 0., 0., np.ones(2), 0.; s.t_cara = -9.
        s.bocas, s.cola, s.A = deque(maxlen=5), deque(), None; s.u = 0.

    def __call__(s, d, t, A):
        dt = 0. if s.t is None else min(t - s.t, .25); s.t = t; suave = lambda tau: 1 - np.exp(-dt / tau); q = d.get('brazos'); vuelta = lambda r: (r + np.pi) % (2 * np.pi) - np.pi
        if d['cara'] or q: s.t_cara = t
        if q:                                                                       # rapido se sigue casi crudo; lento se suaviza para que no tiemble
            for i in np.ndindex(2, 2):
                if q['vis'][i] < .25: continue
                x = vuelta(q['ang'][i] - s.ang[i])
                if abs(x) > .9 and abs(vuelta(q['ang'][i] - s.crudo[i])) > .6: s.crudo[i] = q['ang'][i]; continue      # un salto grande vale si se repite
                s.crudo[i] = q['ang'][i]; s.ang[i] = vuelta(s.ang[i] + x * suave(float(np.interp(abs(x), (.03, .35), (.11, .018))) * q['dentro'][i] + .16 * (1 - q['dentro'][i]))); seguro = q['dentro'][i] * float(np.clip(max((q['vis'][i] - .8) / .12, (q['largo'][i] - .6) / .3), 0, 1)); s.peso[i] += (seguro - s.peso[i]) * suave(.25);      # una mano fuera de cuadro a veces se inventa dentro, con poca seguridad: no cuenta como movimiento
                s.largo[i] += (np.clip(q['largo'][i] * 1.12, .5, 1) - s.largo[i]) * suave(.08)
        suya = [None, None]                                                         # cada mano va con la muneca mas cercana
        for h in d.get('manos') or [] if q else []:
            c = np.linalg.norm(q['mun'] - h['mun'], axis=1); j = int(c.argmin())
            if c[j] < 2.2 * h['tam'] and (suya[j] is None or c[j] < suya[j][0]): suya[j] = (c[j], h)
        for j in (0, 1):
            if suya[j]:
                h = suya[j][1]; s.t_mano[j] = t; s.dedos[j] += (h['dedos'] - s.dedos[j]) * suave(.05); x = np.clip(vuelta(h['ang'] - q['ang'][j, 1]), -1.3, 1.3); lado = 1 - 2 * j
                s.gira[j] += (x - s.gira[j]) * suave(.06); s.canto[j] += (np.clip((h['canto'] @ np.array([-np.sin(h['ang']), np.cos(h['ang'])])) * -lado, -1, 1) - s.canto[j]) * suave(.07)
            elif t - s.t_mano[j] > .35: s.dedos[j] += (.85 - s.dedos[j]) * suave(.35); s.gira[j] -= s.gira[j] * suave(.35); s.canto[j] += (1 - s.canto[j]) * suave(.35)
        # Cuanto se mueve: recorrido de cada tramo en .35 s, ya promediado. Un tramo escorzado o fuera de cuadro pesa poco: ahi el angulo tiembla solo.
        z = (np.stack([np.cos(s.ang), np.sin(s.ang)], -1) * np.array([1.6, 1.4])[:, None]) * (np.clip(q['largo'], 0, 1)[..., None] if q else 1); s.pos = z if s.pos is None else s.pos + (z - s.pos) * suave(.12); s.rastro.append((t, s.pos.copy()))
        while len(s.rastro) > 2 and t - s.rastro[1][0] >= .35: s.rastro.popleft()
        real = float(np.clip((q.get('cambio', 100) - .4) / 1.2, 0, 1)) if q else 1.      # si la imagen no cambio, nadie se movio, diga lo que diga el detector
        s.vels.append((t, real * float((np.linalg.norm(s.pos - s.rastro[0][1], axis=-1) * s.peso).sum(1).max() / max(t - s.rastro[0][0], .2))))
        while t - s.vels[0][0] > .4: s.vels.popleft()
        s.vel = float(np.median([x for _, x in s.vels]))                              # un brinco aislado del detector no la despierta
        m = float(np.clip((s.vel - .45) / 1.6, 0, 1)); s.des.paso(m, dict(i=s.vel, d=s.vel), t, A['Sube'], A['Baja']); e = s.des.e
        u = np.clip((e - .02) / .55, 0, 1); s.u = float(u * u * (3 - 2 * u)); s.ub = max(s.u, s.ub + (1 - s.ub) * suave(.10) if s.vel > .64 and q else s.ub if t - s.des.gesto < s.des.PACIENCIA else s.ub - dt / 2.5); s.w += (np.clip((s.vel - 1) / 5, 0, 1) - s.w) * suave(.3)
        s.hay = float(np.clip(s.hay + (dt / .8 if t - s.t_cara < 2.5 else -dt / 3), 0, 1))
        if d.get('giro') is not None: s.g += (d['giro'] - s.g) * suave(.12)
        s.bocas.append(d.get('boca') if d['cara'] else None); b = [x for x in s.bocas if x is not None]; meta = float(np.clip((np.median(b) - .045) / .10, 0, 1)) if b else 0.; s.boca += (meta - s.boca) * suave(.05 if b else .3)
        o = np.ones(2) if d.get('ojos') is None else np.clip((d['ojos'] - .45) / .4, 0, 1.12); o = o * .4 + o.min() * .6; s.ojos += (o - s.ojos) * np.array([suave(.03 if x < y else .12) for x, y in zip(o, s.ojos)])
        s.cola.append((t, s.ang.copy(), s.w))
        while len(s.cola) > 1 and t - s.cola[1][0] >= A['Eco']: s.cola.popleft()
        _, g, w = s.cola[0]; ref = np.array(s.GIRO) - np.pi; M = ref + (g - ref) % (2 * np.pi) * s.ub + (s.CALMA - ref) % (2 * np.pi) * (1 - s.ub)
        tope = np.radians(1200) * dt; s.A = M if s.A is None else s.A + np.clip(vuelta(M - s.A), -tope, tope); s.largo_ya = 1 + (s.largo - 1) * s.ub
        return w * s.u

    def _mano(s, j):
        b = s.ub; a = s.A[j, 1] + s.gira[j] * b; c = 1 + (s.canto[j] - 1) * b; c = float(np.copysign(max(abs(c), .5), c)); return B.v2(np.cos(a), np.sin(a)), tuple(float(x) for x in .9 + (s.dedos[j] - .9) * b), c

    def pinta(s, L, w, A):
        u, ab = s.u, s.boca if s.boca > .02 else 0.; G = [tuple(np.array([np.cos(s.A[j, k]), np.sin(s.A[j, k])]) for k in (0, 1)) for j in (0, 1)]; g = s.g * max(u, .35) * s.hay
        L.limpia(); L.suelto = (.4 + .3 * u) * A['Soltura']; fondo(L, *(float(np.clip(np.sin(s.A[j, 0]) * x * 150 * u, -110, 110)) for j, x in ((0, 1), (1, -1)))); L.n = 100; L.suelto = (.4 + 1.6 * u + 1.2 * w) * A['Soltura']
        B.VIDA.update(giro=float(np.clip(g * 1.5, -1, 1)), mira=.28 * g, alza=float(np.clip(-G[0][0][1], 0, 1)) * u, boca=ab, cara=max(u, ab) * (1 + .85 * w * (1 - .8 * ab)) + .25 * ab, abre=(.62 + .38 * u) * s.hay, ojos=tuple(float(x) for x in s.ojos), largo=tuple(map(tuple, s.largo_ya)), manos=[s._mano(j) for j in (0, 1)]); B.fumadora(L, G); return L


# ---------------------------------------------------------------- camara, salida y ciclo
class Camara:
    """Entrega siempre el ultimo cuadro. Si se queda sin imagen, cierra y vuelve a abrir hasta que regrese."""
    def __init__(s, nombre=None, video=None): s.nombre, s.video, s.img, s.n, s.caidas = nombre, video, None, 0, 0; threading.Thread(target=s._vive, daemon=True).start()
    def _vive(s):
        while True:
            try:
                que = s.video or next((i for i, n in camaras() if s.nombre.lower() in n.lower()), None); cap = cv2.VideoCapture(que) if que is not None else None
                if cap is None or not cap.isOpened(): print('no encuentro la camara; reintento', flush=True); time.sleep(2); continue
                if not s.video:
                    for p, v in ((3, W), (4, H), (5, 30)): cap.set(p, v)
                fps = cap.get(5) or 25; mal = 0; t0 = time.time(); k = 0
                while mal < 45:
                    ok, i = cap.read()
                    if not ok:
                        if s.video: break
                        mal += 1; time.sleep(.03); continue
                    mal = 0; s.img = i if i.shape[:2] == (H, W) else cv2.resize(i, (W, H)); s.n += 1; k += 1
                    if s.video: time.sleep(max(0, t0 + k / fps - time.time()))
                cap.release()
                if not s.video: s.caidas += 1; print(f'la camara dejo de dar imagen ({s.caidas}); la abro de nuevo', flush=True); time.sleep(1)
            except Exception: traceback.print_exc(); time.sleep(2)


class Salida:
    TAM = H * W * 4 + 2 * 256 * 4 * 4
    def __init__(s):
        LIVE.mkdir(parents=True, exist_ok=True); f = LIVE / 'fumadora.bin'; n = 64 + 2 * s.TAM
        if not f.exists() or f.stat().st_size != n: f.write_bytes(bytes(n))
        s.m = np.memmap(f, 'uint8', 'r+'); s.c = s.m[:64].view('int32'); s.k = int(s.c[0])
    def __call__(s, img, tabla): s.k += 1; o = 64 + (s.k % 2) * s.TAM; s.m[o:o + H * W * 4] = img.reshape(-1); s.m[o + H * W * 4:o + s.TAM] = np.frombuffer(tabla.tobytes(), 'uint8'); s.c[0] = s.k      # primero los datos, al final el aviso


def ajustes(c={'m': 0, 'a': dict(AJUSTES)}):
    try:
        f = LIVE / 'fumadora_ajustes.json'; m = f.stat().st_mtime_ns
        if m != c['m']: c['a'] = {**AJUSTES, **json.loads(f.read_text())}; c['m'] = m
    except (OSError, ValueError): pass
    return c['a']


def correr(cam, segundos=0):
    from concurrent.futures import ThreadPoolExecutor
    mira, brazos, manos, vida, L, sal = Mirada(), Brazos(), Manos(), Vida(), Forma(), Salida(); mira(np.zeros((H, W, 3), 'uint8')); t0 = tl = time.time(); n = nl = 0; visto = -1; T = np.zeros(2); fallas = 0; nada = dict(cara=False)
    def toma():
        nonlocal visto; lim = time.time() + .2
        while cam.n == visto and time.time() < lim: time.sleep(.002)
        nuevo = cam.n != visto; visto = cam.n; return cam.img[:, ::-1] if nuevo and cam.img is not None and ajustes()['Espejo'] > .5 else cam.img if nuevo else None, time.time()
    with ThreadPoolExecutor(3) as h:
        def pide():
            i, t = toma()
            if i is None: return t, None
            i = np.ascontiguousarray(i); return t, (h.submit(mira, i), h.submit(brazos, i, t), h.submit(manos, i, t))
        enc = pide()
        while not segundos or time.time() - t0 < segundos:
            t, tarea = enc; a = time.perf_counter()
            try: d = {**tarea[0].result(), 'brazos': tarea[1].result(), 'manos': tarea[2].result()} if tarea else nada
            except Exception: d = nada; fallas += 1; traceback.print_exc()
            enc = pide(); b = time.perf_counter(); A = ajustes()
            try: w = vida(d, t, A); vida.pinta(L, w, A); sal(L.imagen(), L.T)
            except Exception: fallas += 1; traceback.print_exc()
            T += (b - a, time.perf_counter() - b); n += 1; nl += 1
            if time.time() - tl > 5: print(f'{n} cuadros, {nl / (time.time() - tl):.1f} por segundo; mirar {T[0] / nl * 1e3:.0f} ms, dibujar {T[1] / nl * 1e3:.0f} ms, retraso {(time.time() - t) * 1e3:.0f} ms; energia {vida.des.e:.2f} boca {vida.boca:.2f}; colores {L.k}; fallas {fallas}, caidas {cam.caidas}', flush=True); tl, nl, T[:] = time.time(), 0, 0
    return vida, L


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--camara', default='FaceTime'); ap.add_argument('--video'); ap.add_argument('--segundos', type=float, default=0); A = ap.parse_args()
    try: correr(Camara(A.camara, A.video), A.segundos)
    except KeyboardInterrupt: pass
