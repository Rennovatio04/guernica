"""Boceto 3, la cabeza doble: una camara de frente y una o dos a los lados, trabadas en una sola cabeza.

Encuentra los rasgos de cada vista con Vision (el detector de macOS, que si lee perfiles; MediaPipe no) y deforma
una vista de lado para que sus rasgos caigan en los de la vista de frente. El perfil entra con su propio contorno
cuando la cabeza gira o se mueve, y se retira cuando la persona se queda quieta. Las camaras intercambian papeles:
la que ve la cara de frente pone la cara. Un lado es frio y otro calido; en la quietud el color es natural.
Escribe en touch_designer/live/: cara.jpg (frente | perfil embonado), cara_mascara.jpg y cara.json.

  python mcp_server/vistas_trabadas.py --listar
  python mcp_server/vistas_trabadas.py                          (FaceTime de frente, C920 fria, Blackmagic calida)
  python mcp_server/vistas_trabadas.py --frio C920 --calido ""  (solo dos camaras)

Los controles viven en TouchDesigner (/project1/cara), que los escribe en touch_designer/live/cara_ajustes.json.
"""
from __future__ import annotations

import argparse, json, os, threading, time
from pathlib import Path

import cv2
import numpy as np
import objc
import Quartz
import Vision

SALIDA = Path(__file__).resolve().parents[1] / "touch_designer" / "live"
W, H = 1280, 720
Z = H / 480          # los margenes en pixeles se pensaron para 480 de alto
AJUSTES = dict(Reposo=0., Avance=.22, Sensibilidad=1., Entrada=.8, Salida=2.5, Temperatura=1., Sube=10., Baja=6.)


def camaras():
    """[(indice de OpenCV, nombre)]. OpenCV ordena las camaras por su identificador unico."""
    import AVFoundation as AV
    d = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo))
    d += list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
    return [(i, str(c.localizedName())) for i, c in enumerate(sorted(d, key=lambda c: str(c.uniqueID())))]


def _cg(bgr):
    b = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA); h, w = b.shape[:2]; datos = b.tobytes()
    prov = Quartz.CGDataProviderCreateWithCFData(datos)      # NO usar CreateWithData: desde Python nunca suelta la copia (3.5 MB por cuadro)
    return Quartz.CGImageCreate(w, h, 8, 32, w * 4, Quartz.CGColorSpaceCreateDeviceRGB(),
                                Quartz.kCGImageAlphaNoneSkipFirst | Quartz.kCGBitmapByteOrder32Little,
                                prov, None, False, Quartz.kCGRenderingIntentDefault)


def _region(r, w, h):
    n = r.pointCount(); p = r.pointsInImageOfSize_((w, h))
    return np.array([(p[i].x, h - p[i].y) for i in range(n)], np.float32)


def mirar(bgr, con_silueta=True, con_cuerpo=False):
    with objc.autorelease_pool(): return _mirar(bgr, con_silueta, con_cuerpo)      # sin esto macOS guarda cada cuadro para siempre


def _mirar(bgr, con_silueta, con_cuerpo):
    """Rasgos de la cara mas grande (None si no hay), silueta de la persona y puntos del cuerpo (None si no se pidieron)."""
    h, w = bgr.shape[:2]
    cara = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    seg = Vision.VNGeneratePersonSegmentationRequest.alloc().initWithCompletionHandler_(None)
    seg.setQualityLevel_(Vision.VNGeneratePersonSegmentationRequestQualityLevelBalanced)
    seg.setOutputPixelFormat_(Quartz.kCVPixelFormatType_OneComponent8)
    man = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(_cg(bgr), None)
    cuerpo = Vision.VNDetectHumanBodyPoseRequest.alloc().init()
    man.performRequests_error_([cara] + [seg] * bool(con_silueta) + [cuerpo] * con_cuerpo, None)
    masc = np.zeros((h, w), np.uint8) if con_silueta else None
    if con_silueta and seg.results():
        pb = seg.results()[0].pixelBuffer(); Quartz.CVPixelBufferLockBaseAddress(pb, 1)
        mw, mh, bpr = Quartz.CVPixelBufferGetWidth(pb), Quartz.CVPixelBufferGetHeight(pb), Quartz.CVPixelBufferGetBytesPerRow(pb)
        crudo = np.frombuffer(Quartz.CVPixelBufferGetBaseAddress(pb).as_buffer(bpr * mh), np.uint8).reshape(mh, bpr)[:, :mw].copy()
        Quartz.CVPixelBufferUnlockBaseAddress(pb, 1); masc = cv2.resize(crudo, (w, h))
    pose = leer(cuerpo, w, h, masc) if con_cuerpo else None
    caras = cara.results() or []
    if not caras:
        return None, masc, pose
    f = max(caras, key=lambda c: c.boundingBox().size.width); L = f.landmarks()
    if L is None:
        return None, masc, pose
    R = {n: _region(getattr(L, n)(), w, h) for n in ("leftEye", "rightEye", "nose", "noseCrest", "outerLips", "faceContour")}
    R["giro"] = float(np.degrees(f.yaw() or 0))
    return R, solo_persona(masc, R, pose) if con_silueta else None, pose


def junto_al_cuerpo(R, pose):
    """Zona (a 1/8) donde puede haber persona, segun sus huesos: lo que el brazo toca al pasar (mochila, ropa) queda fuera.
    Si de un lado falta una articulacion, ese lado no se recorta. None si no hay hombros."""
    e = 8; c = R["faceContour"]; a = (c[:, 1].max() - np.vstack([R["leftEye"], R["rightEye"]])[:, 1].mean()) / e
    P = {k: v / e for k, v in (pose or {}).items()}; hi, hd = P.get("hombro_i"), P.get("hombro_d")
    if hi is None or hd is None or a < 2: return None
    z = np.zeros((H // e, W // e), np.uint8); pt = lambda p: (int(round(p[0])), int(round(p[1])))
    cv2.circle(z, pt(R["nose"].mean(0) / e - (0, .25 * a)), int(1.75 * a), 255, -1)
    u, v = (hi, hd) if hi[0] < hd[0] else (hd, hi); g = .55 * a
    cv2.fillPoly(z, [np.round([u + (-g, -g), v + (g, -g), (v[0] + 1.3 * g, H // e), (u[0] - 1.3 * g, H // e)]).astype(np.int32)], 255)
    for b in "id":
        h, co, m = P["hombro_" + b], P.get("codo_" + b), P.get("mano_" + b)
        if co is None: cv2.circle(z, pt(h), int(7 * a), 255, -1); continue
        cv2.line(z, pt(h), pt(co), 255, max(int(1.5 * a), 1)); cv2.circle(z, pt(co), int(.8 * a), 255, -1)
        if m is None: cv2.circle(z, pt(co), int(4.5 * a), 255, -1); continue
        d = (m - co) / max(np.linalg.norm(m - co), 1); cv2.line(z, pt(co), pt(m), 255, max(int(1.4 * a), 1)); cv2.circle(z, pt(m + d * .6 * a), int(1.5 * a), 255, -1)
    return cv2.blur(z, (3, 3))


def solo_persona(masc, R, pose):
    """Deja solo las partes de la silueta que tocan la cara, los codos o las manos: fuera munecos, mochilas y ropa suelta."""
    z = junto_al_cuerpo(R, pose)
    if z is not None: masc = cv2.min(masc, cv2.resize(z, (W, H), interpolation=cv2.INTER_LINEAR))
    e = 8; ch = cv2.resize(masc, (W // e, H // e), interpolation=cv2.INTER_AREA); n, et = cv2.connectedComponents((ch > 70).astype(np.uint8))
    if n <= 2: return masc
    c = R["faceContour"]; pts = [(c.min(0) + c.max(0)) / 2, R["nose"].mean(0)] + [v for k, v in (pose or {}).items()]; si = set()
    for x, y in pts:
        x, y = int(x) // e, int(y) // e; si |= set(np.unique(et[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]).tolist())
    si.discard(0)
    if not si: return masc
    k = cv2.dilate(np.isin(et, list(si)).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return cv2.min(masc, cv2.resize(k, (W, H), interpolation=cv2.INTER_LINEAR))


def anclas_frente(R):
    a, b = R["leftEye"].mean(0), R["rightEye"].mean(0)
    izq, der = (a, b) if a[0] < b[0] else (b, a)
    c = R["faceContour"]
    medio, semi = (c[:, 0].min() + c[:, 0].max()) / 2, max((c[:, 0].max() - c[:, 0].min()) / 2, 1)
    return dict(giro=float((R["noseCrest"][:, 0].mean() - medio) / semi), izq=izq, der=der, eje=float(R["noseCrest"][0][0]), ojos=float((a[1] + b[1]) / 2), nariz=float(R["nose"][:, 1].max()),
                boca=float(R["outerLips"][:, 1].mean()), menton=float(c[:, 1].max()), orillas=(float(c[:, 0].min()), float(c[:, 0].max())))


def anclas_lado(R):
    """mira: +1 si el perfil ve hacia la derecha de la imagen, -1 a la izquierda."""
    c = R["faceContour"]; punta = R["noseCrest"][:, 0]
    mira = 1 if punta.mean() > c[:, 0].mean() else -1
    ojos = np.vstack([R["leftEye"], R["rightEye"]])
    ex = float((R["leftEye"] if mira * (R["rightEye"][:, 0].mean() - R["leftEye"][:, 0].mean()) > 0 else R["rightEye"])[:, 0].mean())
    y = float(ojos[:, 1].mean())
    # El puente sale de los rasgos, no de la silueta: con lentes, la silueta marca el armazon.
    puente = float(R["noseCrest"][0][0])
    return dict(mira=mira, puente=puente, ojo=ex, ojos=y, nariz=float(R["nose"][:, 1].max()), boca=float(R["outerLips"][:, 1].mean()),
                menton=float(c[:, 1].max()), oreja=float(c[:, 0].min() if mira > 0 else c[:, 0].max()), punta=float(max(punta * mira) * mira), contorno=c.ravel())


def _tramos(x, de, a, m):
    """Interpola por tramos; fuera de ellos sigue con la escala m, para no exagerar la nariz."""
    o = np.argsort(de); de, a = np.asarray(de, float)[o], np.asarray(a, float)[o]
    y = np.interp(x, de, a)
    return np.where(x < de[0], a[0] + (x - de[0]) * m, np.where(x > de[-1], a[-1] + (x - de[-1]) * m, y)).astype(np.float32)


def solo_cabeza(masc, L):
    """Recorta la silueta de lado por debajo de la mandibula y por detras de la oreja: fuera cuello, hombro y silla.
    Por delante sigue la forma de la cara, para que una mano cercana no entre como un recuadro."""
    h, w = masc.shape; m, alto = L["mira"], L["menton"] - L["ojos"]
    c = L["contorno"].reshape(-1, 2); i = int(c[:, 1].argmax())
    # De la barbilla hacia la oreja: los puntos que quedan detras de la barbilla y debajo de la nariz.
    q = c[((c[:, 0] - c[i, 0]) * m < 0) & (c[:, 1] > L["nariz"])]
    q = q[np.argsort(-q[:, 0] * m)] + (0, .05 * alto)
    ore = L["oreja"]; b = c[i] + (0, .07 * alto)
    pts = [(b[0] + m * .12 * alto, b[1] - .06 * alto), b, *q,
           (ore - m * .14 * alto, L["nariz"] + .16 * alto), (ore - m * .32 * alto, L["nariz"] + .06 * alto), (ore - m * .44 * alto, (L["nariz"] + L["ojos"]) / 2),
           (ore - m * .8 * alto, L["ojos"]), (ore - m * 3 * alto, L["ojos"] - .1 * alto), (ore - m * 3 * alto, -h), (L["puente"] + m * .1 * alto, -h),
           (L["puente"] + m * .12 * alto, L["ojos"] - .3 * alto), (L["puente"] + m * .14 * alto, L["ojos"]),
           (L["punta"] + m * .08 * alto, L["nariz"] - .2 * alto), (L["punta"] + m * .08 * alto, L["nariz"] + .03 * alto),
           (max(m * (L["punta"] - m * .05 * alto), m * (b[0] + m * .12 * alto)) * m, L["boca"])]
    lejos = max(float((c[:, 0] * m).max()) + .06 * alto, m * L["puente"] + .14 * alto) * m
    pts = [(lejos if y < L["ojos"] + 1 and (x - L["puente"]) * m > 0 else x, y) for x, y in pts]
    r = np.zeros_like(masc); cv2.fillPoly(r, [np.round(np.array(pts)).astype(np.int32)], 255)
    k = max(int(alto * .06) | 1, 3)
    return cv2.multiply(masc, cv2.GaussianBlur(r, (k, k), 0), scale=1 / 255)


def embonar(lado, masc_lado, F, L, forma, pres, avance):
    """Lleva la vista de lado a la de frente. pres 0: el perfil esta fuera; .6: trabado en el eje; 1: cruza y avanza."""
    h, w = forma; m = L["mira"]; ancho = F["orillas"][1] - F["orillas"][0]
    e = (L["menton"] - L["ojos"]) / (F["menton"] - F["ojos"])     # misma escala a lo ancho que a lo alto: conserva su tamano
    d = np.interp(pres, (0, .6, 1), (-1.15, 0, avance)); traba = float(np.exp(-(d / .12) ** 2))
    puente = F["eje"] + m * d * ancho
    ojo = puente - abs(L["puente"] - L["ojo"]) / e * m; orilla = puente - abs(L["puente"] - L["oreja"]) / e * m
    fo, fe = (F["izq"][0], F["orillas"][0]) if m > 0 else (F["der"][0], F["orillas"][1])
    # Al llegar al eje, el ojo y la oreja del perfil se acercan a los de la cara de frente.
    ojo += (fo - ojo) * .6 * traba; orilla += (fe - orilla) * .6 * traba
    if (puente - ojo) * m < 2 or (ojo - orilla) * m < 2: return np.zeros_like(lado), np.zeros_like(masc_lado)
    xs = _tramos(np.arange(w), (orilla, ojo, puente), (L["oreja"], L["ojo"], L["puente"]), e)
    ys = _tramos(np.arange(h), (F["ojos"], F["nariz"], F["boca"], F["menton"]), (L["ojos"], L["nariz"], L["boca"], L["menton"]), e)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(lado, mx, my, cv2.INTER_LINEAR), cv2.remap(masc_lado, mx, my, cv2.INTER_LINEAR)


class Presencia:
    """La reaccion: girar o mover la cabeza trae el perfil; detenerse lo retira, mire hacia donde mire."""
    def __init__(self): self.v, self.antes, self.vel, self.base = 0., None, 0., None

    def __call__(self, F, hay, t, A):
        dt = 0. if self.antes is None else min(max(t - self.antes[0], 1e-3), .25); meta = 0.
        if F and hay:
            ancho = F["orillas"][1] - F["orillas"][0]
            pos = np.array([(F["izq"][0] + F["der"][0]) / 2, F["ojos"]]) / ancho
            if dt and self.antes[1] is not None:
                self.vel += (float(np.linalg.norm(pos - self.antes[1])) / dt - self.vel) * (1 - np.exp(-dt / .2))
            # La postura de reposo se aprende mientras la persona esta quieta: casi nadie descansa mirando derecho.
            if self.base is None: self.base = float(np.clip(F["giro"], -.3, .3))
            elif self.vel < .3: self.base += (F["giro"] - self.base) * (1 - np.exp(-dt / 1.5))
            giro = np.clip((abs(F["giro"] - self.base) - .12) / .25 * A["Sensibilidad"], 0, 1)
            mueve = np.clip((self.vel * A["Sensibilidad"] - .25) / .9, 0, 1)
            meta = max(giro, .8 * mueve); self.antes = (t, pos)
        else: self.antes = (t, None); self.vel = 0.
        tau = max(A["Entrada"] if meta > self.v else A["Salida"], .05) / 3
        self.v += (meta - self.v) * (1 - np.exp(-dt / tau))
        return A["Reposo"] + (1 - A["Reposo"]) * self.v


def ajustes(memo={}):
    try:
        r = SALIDA / "cara_ajustes.json"; m = r.stat().st_mtime_ns
        if m != memo.get("m"): memo.update(m=m, v={**AJUSTES, **{k: float(x) for k, x in json.loads(r.read_text()).items() if k in AJUSTES}})
    except (OSError, ValueError): pass
    return memo.get("v", AJUSTES)


def valido(F, L):
    a = F["orillas"][0] < F["izq"][0] < F["eje"] < F["der"][0] < F["orillas"][1]
    b = L["mira"] * (L["puente"] - L["ojo"]) > 1 and L["mira"] * (L["ojo"] - L["oreja"]) > 1
    return a and b and all(d["ojos"] + 2 < d["nariz"] < d["boca"] - 1 and d["boca"] + 1 < d["menton"] for d in (F, L))


# Ganancias azul, verde, rojo. El lado frio es tambien el oscuro.
FRIO, CALIDO = np.float32([1.12, .80, .55]), np.float32([.58, .98, 1.30])


def templar(t):
    """Matriz de color; t de -1 (frio) a 1 (calido), 0 deja el color natural."""
    a = abs(t); m = np.eye(3) * (1 - .5 * a) + .5 * a * np.array([.114, .587, .299])
    return np.diag(1 + ((CALIDO if t > 0 else FRIO) - 1) * a) @ m


def sin_huecos(m):
    """Rellena los agujeros interiores de la silueta de frente."""
    c, _ = cv2.findContours((m > 100).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    r = np.zeros_like(m); cv2.drawContours(r, c, -1, 255, -1)
    return np.maximum(m, cv2.erode(r, np.ones((5, 5), np.uint8)))


class Fuente:
    """Camara en su propio hilo (siempre el ultimo cuadro) o foto fija."""
    def __init__(self, que, nativa=False):
        self.n, self.img, self.vivo = 0, None, True
        if isinstance(que, str):
            i = cv2.imread(que)
            if i is None: raise SystemExit(f"No pude leer {que}")
            self.img, self.n, self.cap = self._caja(i), 1, None
            return
        self.cap = cv2.VideoCapture(que)
        if not self.cap.isOpened(): raise SystemExit(f"No pude abrir la camara {que}")
        for p, v in () if nativa else ((cv2.CAP_PROP_FRAME_WIDTH, W), (cv2.CAP_PROP_FRAME_HEIGHT, H), (cv2.CAP_PROP_FPS, 30)): self.cap.set(p, v)
        threading.Thread(target=self._leer, daemon=True).start()

    @staticmethod
    def _caja(i):
        h, w = i.shape[:2]; e = min(W / w, H / h); r = cv2.resize(i, (round(w * e), round(h * e)))
        o = np.zeros((H, W, 3), np.uint8); y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
        o[y:y + r.shape[0], x:x + r.shape[1]] = r
        return o

    @staticmethod
    def _cubre(i, zoom=1.):
        """Llena el cuadro recortando lo que sobre."""
        h, w = i.shape[:2]; b = int(h / zoom); a = min(b * W // H, w); y, x = (h - b) // 2, (w - a) // 2
        return cv2.resize(i[y:y + b, x:x + a], (W, H), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _limpia(i):
        """Camara Sony por HDMI: su salida trae cuadricula y letreros que no se pueden apagar.
        La cuadricula (lineas a tercios) se rellena con lo que tiene a los lados, la grafica con la pared vecina, y el encuadre deja fuera lo demas."""
        i = i.copy()
        for c in (360, 720):
            a, b = c - 6, c + 6; p = np.linspace(0, 1, b - a, dtype=np.float32)[:, None, None]
            i[a:b] = i[a - 2:a - 1] * (1 - p) + i[b + 1:b + 2] * p
        for c in (640, 1280):
            a, b = c - 6, c + 6; p = np.linspace(0, 1, b - a, dtype=np.float32)[None, :, None]
            i[:, a:b] = i[:, a - 2:a - 1] * (1 - p) + i[:, b + 1:b + 2] * p
        i[92:318, 1318:1628] = i[92:318, 1312:1313]
        return cv2.resize(i[88:930, 200:1697], (W, H), interpolation=cv2.INTER_AREA)

    def _leer(self):
        mal = 0
        while self.vivo and mal < 60:
            ok, i = self.cap.read()
            if not ok: mal += 1; time.sleep(.03); continue
            mal = 0; self.img, self.n = (i if i.shape[:2] == (H, W) else self._limpia(i) if i.shape[:2] == (1080, 1920) else self._cubre(i)), self.n + 1
        self.vivo = False


def _escribe(nombre, datos):
    t = SALIDA / (nombre + ".tmp"); t.write_bytes(datos); os.replace(t, SALIDA / nombre)


class Suave:
    """Quita el temblor de los puntos sin arrastrarlos cuando la cabeza se mueve."""
    def __init__(self): self.v = None
    def __call__(self, d):
        ll = [k for k in d if k != "mira"]; x = np.concatenate([np.ravel(d[k]) for k in ll]).astype(float)
        if self.v is None or self.v[0] != d.get("mira"): self.v = [d.get("mira"), x]
        g = np.clip(np.abs(x - self.v[1]) / (12 * Z), .25, 1); self.v[1] = self.v[1] + (x - self.v[1]) * g
        o, i = dict(d), 0
        for k in ll:
            n = np.size(d[k]); s = self.v[1][i:i + n]; o[k] = float(s[0]) if np.ndim(d[k]) == 0 else s.copy(); i += n
        return o


def _mover(F, M):
    """Lleva los puntos de frente con la misma transformacion que su imagen."""
    e, dx, dy = M[0, 0], M[0, 2], M[1, 2]; o = dict(F)
    for k in ("izq", "der"): o[k] = F[k] * e + (dx, dy)
    for k in ("ojos", "nariz", "boca", "menton"): o[k] = F[k] * e + dy
    o["eje"] = F["eje"] * e + dx; o["orillas"] = np.asarray(F["orillas"]) * e + dx
    return o


from cuerpo_trabado import Brazos, Despertar, Partido, leer   # noqa: E402


class Horma:
    """Aprende la forma de la cabeza vista desde un lado y deja fuera lo que se sale de ella: manos, codos, brazos.
    Guarda muestras del borde delantero y trasero por fila, en alturas de cara, y usa la mediana: una mano que pasa no la cambia."""
    FILAS, CADA, MIN, MAX, AIRE = np.linspace(-1.9, 1.15, 90), .4, 4, 41, .07

    def __init__(self): self.m, self.t = {}, -9.

    def __call__(self, cab, L, giro, t):
        m, alto = L["mira"], max(L["menton"] - L["ojos"], 5); clave = (m, int(np.digitize(abs(giro), (.35, .6, .85))))
        y = np.round(L["ojos"] + self.FILAS * alto).astype(int); si = (y >= 0) & (y < H)
        if t - self.t >= self.CADA and alto > 20:
            b = cab[np.clip(y, 0, H - 1)] > 127; hay = b.any(1) & si
            izq, der = b.argmax(1), W - 1 - b[:, ::-1].argmax(1); x = (der, izq) if m > 0 else (izq, der)
            d = np.stack([(v - L["puente"]) * m / alto for v in x]); d[:, ~hay] = (-9, 9)[0]; d[1, ~hay] = 9     # fila vacia: no deja pasar nada
            d[:, ~si] = np.nan                                                                          # fuera del encuadre: no se sabe
            v = self.m.setdefault(clave, []); v.append(d); del v[:-self.MAX]; self.t = t
        v = self.m.get(clave, [])
        if len(v) < self.MIN: return cab
        v = np.array(v); nada = np.isnan(v).all(0); v = np.where(nada, np.array([9., -9.])[:, None], v); f, a = np.nanmedian(v, 0)
        x0, y0, w, h = cv2.boundingRect(cab)
        if not w: return cab
        q = (np.arange(y0, y0 + h) - L["ojos"]) / alto
        f, a = np.interp(q, self.FILAS, f) + self.AIRE, np.interp(q, self.FILAS, a) - self.AIRE
        x = (np.arange(x0, x0 + w)[None] - L["puente"]) * m / alto; g = alto / 4
        k = np.clip(np.minimum(f[:, None] - x, x - a[:, None]) * g + .5, 0, 1)
        o = np.zeros_like(cab); o[y0:y0 + h, x0:x0 + w] = (cab[y0:y0 + h, x0:x0 + w] * k).astype(np.uint8)
        return o


class Cabeza:
    """Une las vistas. Camara 0: la Mac; las demas, a los lados. Todo se dibuja donde la camara 0 ve la cabeza."""
    CAMBIO, ESPERA, MARGEN, PAUSA = 1.1, .35, .3, 2.     # segundos del corte, segundos de certeza, ventaja de giro, pausa minima entre cambios
    VACIO = 2.5                                          # segundos sin ninguna cara para dejar el cuadro en negro

    def __init__(self, temp=(0, -1), cuerpo=False):
        self.brazos = {"partido": Partido, "doble": Brazos}[cuerpo](len(temp)) if cuerpo else None
        self.temp, self.N = temp, len(temp); N = self.N
        self.sf, self.sl, self.sd = [Suave() for _ in temp], [Suave() for _ in temp], Suave()
        self.F, self.L, self.masc, self.piel = [None] * N, [None] * N, [None] * N, [None] * N
        self.rol, self.antes, self.perfil, self.mal, self.salio = 0, 0, 1, None, False
        self.duda, self.t_cambio, self.cambios, self.pr = None, -9., 0, Presencia()
        self.des = Despertar()
        self.horma, self.giro, self.cab, self.n = [Horma() for _ in temp], [0.] * N, {}, 0
        self.sitio = self.corte = None; self.t_cara, self.t, self.hay_alguien, self.pres, self.piso = -9., None, 0., 0., 0.

    def usa(self):
        """Camaras cuya silueta hace falta: las que se dibujan, una mas de vez en cuando para aprender su horma y, si se esta por cambiar, todas."""
        self.n += 1
        if self.duda is not None or self.mal is not None or self.corte is not None: return set(range(self.N))
        u = {self.rol, self.perfil} if self.pres > .005 else {self.rol}
        if self.brazos: u |= self.brazos.activo() | ({c for c in self.brazos.cam.values() if c is not None} if max(self.brazos.vel.values()) > .4 else set())
        return u | {self.n // 5 % self.N} if self.n % 5 == 0 else u

    def _solo(self, k, masc):
        """Silueta de la cabeza vista por la camara k, sin cuerpo ni manos. Se calcula una vez por cuadro."""
        if k not in self.cab: self.cab[k] = self.horma[k](solo_cabeza(masc[k], self.L[k]), self.L[k], self.giro[k], self.t)
        return self.cab[k]

    def _papel(self, Fn, t):
        """Decide que camara pone la cara: la que la ve mas de frente, con margen para no titubear."""
        ok = lambda f: f is not None and f["orillas"][0] < f["izq"][0] < f["eje"] < f["der"][0] < f["orillas"][1]
        yo = self.rol; otras = [k for k in range(self.N) if k != yo and ok(Fn[k])]
        o = min(otras, key=lambda k: abs(Fn[k]["giro"])) if otras else None
        # Taparse la cara no basta para cambiar: sin cara aqui, la otra camara tiene que verla casi de frente.
        mejor = o is not None and (abs(Fn[o]["giro"]) < abs(Fn[yo]["giro"]) - self.MARGEN if Fn[yo] else abs(Fn[o]["giro"]) < .35)
        if not mejor: self.duda = None
        elif self.duda is None: self.duda = t
        elif t - self.duda >= self.ESPERA and t - self.t_cambio > self.PAUSA:
            self.antes, self.rol, self.duda, self.t_cambio, self.cambios = yo, o, None, t, self.cambios + 1
            self.viejo, self.perfil, self.mal = self.perfil, yo, None
            self.pr.antes = self.pr.base = None      # el cambio de camara no cuenta como movimiento de la persona

    def _elige_perfil(self, Fn, Ln, t):
        """Los lados se turnan: cada vez que el perfil se retira, el siguiente entra por el otro lado si su vista sirve.
        Solo se cambia con el perfil retirado, para que nunca salte a la vista."""
        r = self.rol
        nota = lambda k: 1 - abs(abs(Fn[k]["giro"]) - .95) if Fn[k] and Ln[k] and Fn[r] and valido(Fn[r], Ln[k]) else -1
        if self.pres > .5: self.salio = True
        o = max((k for k in range(self.N) if k != r and k != self.perfil), key=nota, default=None)
        turno = self.salio and o is not None and nota(o) > .4          # ya se vio este lado: le toca al otro
        if o is None or not (turno or nota(self.perfil) < .3 < nota(o)): self.mal = None; return
        if self.mal is None: self.mal = t
        if self.pres < .06 and t - self.mal > .2: self.perfil, self.mal, self.salio = o, None, False

    def _tinte(self, i, k, t):
        """Lleva la piel de cada camara a la luz de la Mac y le pone su temperatura, en un solo paso."""
        g = np.ones(3) if k == 0 or self.piel[k] is None or self.piel[0] is None else np.clip(self.piel[0] / np.maximum(self.piel[k], 1), .5, 3)
        return i if abs(t) < .02 and np.allclose(g, 1) else cv2.transform(i, templar(t) @ np.diag(g))

    def _arma(self, rol, per, img, masc, A):
        """Mitad izquierda: vista de frente en su sitio. Mitad derecha: perfil embonado."""
        F, L, pres = self.F[rol], self.L[per], self.pres
        f, mf, M = img[rol], sin_huecos(masc[rol]), np.float32([[1, 0, 0], [0, 1, 0]])
        if F is None: return self._tinte(f, rol, 0), mf, np.zeros_like(f), np.zeros_like(mf), False
        if rol and self.sitio:
            z = self.sitio; e = float(np.clip(z["alto"] / max(F["menton"] - F["ojos"], 5), .4, 2.5)); c = (F["orillas"][0] + F["orillas"][1]) / 2
            M = np.float32([[e, 0, z["x"] - c * e], [0, e, z["ojos"] - F["ojos"] * e]])
            # Si el borde del encuadre queda a la vista, el cuerpo se desvanece en vez de cortarse.
            x0, x1, y1 = M[0, 2], M[0, 2] + e * W, M[1, 2] + e * H; g = np.arange(W) / (90. * Z); v = np.ones((H, W), np.float32)
            if x0 > 2: v *= np.clip(g, 0, 1)
            if x1 < W - 2: v *= np.clip(g[::-1], 0, 1)
            if y1 < H - 2: v *= np.clip(np.arange(H)[::-1, None] / (90. * Z), 0, 1)
            mf = (mf * v).astype(np.uint8)
            f, mf, F = cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(mf, M, (W, H)), _mover(F, M)
        # Cada lado tiene su temperatura; el frente toma la contraria conforme entra el perfil.
        tp = self.temp[per] or -self.temp[rol] or 1; q = float(np.clip((pres - .04) / .4, 0, 1))
        mezcla = tp * q * q * (3 - 2 * q); br = self.brazos
        if br: mezcla = float(np.clip(mezcla + sum(self.temp[k] * min(p * 1.5, 1) for k, p in br.pesos(rol)), -1, 1))
        f = self._tinte(f, rol, -mezcla * A["Temperatura"])
        if br: f, mf = br.dibuja(f, mf, rol, M, img, masc, self.alto, lambda i, k: self._tinte(i, k, self.temp[k] * A["Temperatura"]))
        if L is None or pres <= .02 or F["menton"] - F["ojos"] <= 5: return f, mf, np.zeros_like(f), np.zeros_like(mf), False
        p, mp = embonar(img[per], self._solo(per, masc), F, L, (H, W), pres, A["Avance"])
        mp = cv2.convertScaleAbs(mp, alpha=float(np.clip((pres - .2) / .12, 0, 1)))   # con poca presencia no asoma ninguna astilla
        return f, mf, self._tinte(p, per, tp * A["Temperatura"]), mp, True

    def paso(self, img, vistas, t, A, fija=None):
        self.cab = {}; N = range(self.N); R = [v[0] for v in vistas]
        for k in N:
            if vistas[k][1] is not None: self.masc[k] = vistas[k][1]
        masc = [m if m is not None else np.zeros((H, W), np.uint8) for m in self.masc]
        Fn, Ln = [anclas_frente(x) if x else None for x in R], [anclas_lado(x) if x else None for x in R]
        self._papel(Fn, t); self._elige_perfil(Fn, Ln, t); rol, per = self.rol, self.perfil
        hay = bool(Fn[rol] and Ln[per] and valido(Fn[rol], Ln[per]))
        for k in N:
            if Fn[k]: self.giro[k] = Fn[k]["giro"]
            if Fn[k] and Fn[k]["orillas"][0] < Fn[k]["eje"] < Fn[k]["orillas"][1]: self.F[k] = self.sf[k](Fn[k])
            if Ln[k] and Ln[k]["ojos"] + 2 < Ln[k]["nariz"] < Ln[k]["boca"] < Ln[k]["menton"]: self.L[k] = self.sl[k](Ln[k])
            if Fn[k] and vistas[k][1] is not None:
                y0, y1, x0, x1 = (int(max(v, 0)) for v in (Fn[k]["ojos"], Fn[k]["menton"], *Fn[k]["orillas"])); m = masc[k][y0:y1, x0:x1] > 200
                if m.sum() > 200:
                    c = img[k][y0:y1, x0:x1][m].mean(0); self.piel[k] = c if self.piel[k] is None else self.piel[k] + (c - self.piel[k]) * .05
        if Fn[0]: self.sitio = self.sd(dict(x=sum(Fn[0]["orillas"]) / 2, ojos=Fn[0]["ojos"], alto=max(Fn[0]["menton"] - Fn[0]["ojos"], 5)))
        # Sin nadie, el cuadro se apaga: asi no queda la silla en pantalla.
        if any(R): self.t_cara = t
        dt = 0 if self.t is None else min(t - self.t, .25); self.t = t
        self.hay_alguien = float(np.clip(self.hay_alguien + (dt / .4 if t - self.t_cara < self.VACIO else -dt / .8), 0, 1))
        if t - self.t_cara > self.VACIO: self.horma = [Horma() for _ in N]     # se fue: la siguiente persona trae otra cabeza
        self.alto = [(self.L[k] or self.F[k] or dict(menton=0, ojos=0)) for k in N]; self.alto = [a["menton"] - a["ojos"] for a in self.alto]
        if self.brazos: self.brazos.ver([v[2] for v in vistas], t); self.brazos.paso(rol, self.alto, t, A, self.des)
        F = self.F[rol] if Fn[rol] else None
        self.pres = fija if fija is not None else self.pr(F, hay, t, A)
        if self.brazos:
            v = self.brazos.vel; b = {l: max(v.get("ante_" + l, 0), v.get("brazo_" + l, v.get(l, 0))) for l in "id"}
            self.des.paso(float(np.clip(max((max(b.values()) - .35) / 1.6, (self.pr.vel - .12) / .7), 0, 1)) if any(R) else 0., b, t, A["Sube"], A["Baja"])
            if fija is None and hay and self.des.piso_cara(): self.piso += (self.des.piso_cara() - self.piso) * min(dt / .5, 1)
            else: self.piso = max(self.piso - dt / 1.2, 0.)
            if fija is None: self.pres = max(self.pres, self.piso)
        q = (t - self.t_cambio) / self.CAMBIO
        partes = self._arma(rol, per, img, masc, A)
        if q < 1:
            o = self.antes
            if self.corte is None: self.corte = filo_de(self._solo(o, masc), self.L[o]) if self.L[o] else (1, np.array([-1., 1.]), np.zeros(2))
            z = self.sitio or dict(x=W / 2, ojos=H * .4, alto=H * .25)
            partes = cortar(self._arma(o, self.viejo, img, masc, A), partes, self.corte, z, q)
        else: self.corte, self.antes = None, rol
        for k in N:
            if vistas[k][1] is not None and Ln[k] and self.L[k]: self._solo(k, masc)    # aprende aunque no se dibuje
        f, mf, p, mp, ok = partes; L = self.L[per]
        if self.hay_alguien < 1: mf = cv2.convertScaleAbs(mf, alpha=self.hay_alguien)
        d = dict(trabada=int(ok), vistas=int(hay), presencia=round(float(self.pres), 3), giro=round(F["giro"], 3) if F else 0, mira=L["mira"] if L else 0,
                 rol=rol, perfil=per, cambios=self.cambios, energia=round(self.des.e, 2), brazos=self.brazos.estado() if self.brazos else [], giros=[round(x["giro"], 2) if x else None for x in Fn])
        return np.hstack([f, p]), np.hstack([mf, mp]), d


def filo_de(cab, L):
    """Contorno delantero del perfil, fila por fila, medido desde el puente y en alturas de cara (ojos a menton)."""
    m, alto = L["mira"], max(L["menton"] - L["ojos"], 5); b = cab > 127
    filas = np.flatnonzero(b.any(1)); filas = filas[(filas > L["ojos"] - 1.1 * alto) & (filas < L["menton"] + .04 * alto)]
    if len(filas) < alto * .8: return m, np.array([-1., 1.]), np.zeros(2)
    x = (W - 1 - b[filas, ::-1].argmax(1)) if m > 0 else b[filas].argmax(1)
    d = np.clip((x - L["puente"]) * m / alto, -.9, .9); k = np.ones(5) / 5
    y, d = (filas - L["ojos"]) / alto, np.convolve(np.pad(d, 2, "edge"), k, "valid")
    # Bajo el menton sigue una linea de cuello y pecho, dibujada, para que el filo no caiga recto.
    t = np.linspace(0, 1, 40); c = d[-1]
    return m, np.r_[y, y[-1] + .01 + 1.9 * t], np.r_[d, np.interp(t, np.linspace(0, 1, 9), c + np.array([0, -.3, -.42, -.44, -.38, -.24, -.08, .04, .1]))]


def cortar(viejas, nuevas, corte, sitio, q):
    """El perfil cruza el cuadro hacia donde mira: detras de su filo queda la vista nueva, delante la anterior."""
    m, ys, xs = corte; alto = sitio["alto"]
    d = np.interp((np.arange(H) - sitio["ojos"]) / alto, ys, xs) * alto
    x0, x1 = (-d.max() - 30 * Z, W - d.min() + 2) if m > 0 else (W + d.max() + 30 * Z, d.min() - 2)
    delante = (np.arange(W)[None] - (x0 + (x1 - x0) * q + m * d)[:, None]) * m      # pixeles por delante del filo
    n = np.clip(.5 - delante / 1.5, 0, 1).astype(np.float32)
    sombra = np.where(delante > 0, 1 - .45 * np.clip(1 - delante / (26 * Z), 0, 1), 1) * (1 - .6 * np.clip(1.6 - np.abs(delante), 0, 1))
    o = []
    for v, u in zip(viejas[:4], nuevas[:4]):
        c = v.ndim == 3; w = n[..., None] if c else n; z = v * (1 - w) + u * w
        o.append((z * sombra[..., None] if c else z).astype(np.uint8))
    return (*o, viejas[4] or nuevas[4])


def correr(fuentes, temp, cuadros=0, fija=None, cuerpo=False):
    from concurrent.futures import ThreadPoolExecutor
    SALIDA.mkdir(parents=True, exist_ok=True); cab = Cabeza(temp, cuerpo)
    mirar(np.zeros((H, W, 3), np.uint8))   # carga Vision una vez: varios hilos a la vez la rompen
    n, t0, visto, dos, viejas = 0, time.time(), None, 0, [(None, None, None)] * len(fuentes); quieta = [None] * len(fuentes)

    def pide():
        """Toma el cuadro nuevo y encarga su deteccion. La camara que pone el frente se mira siempre; las otras se turnan.
        La que no toca conserva su imagen, su silueta y sus puntos del mismo instante, para que sigan coincidiendo."""
        nonlocal visto
        while all(f.vivo for f in fuentes) and (any(f.img is None for f in fuentes) or (fuentes[0].cap and fuentes[0].n == (visto or [None])[0])): time.sleep(.002)
        visto = [f.n for f in fuentes]; usa = cab.usa(); t = time.time(); otras = [k for k in range(len(fuentes)) if k != cab.rol]
        toca = {cab.rol, otras[cab.n % len(otras)]} if quieta[0] is not None else set(range(len(fuentes)))
        for k in toca: quieta[k] = fuentes[k].img
        return list(quieta), t, [hilos.submit(mirar, quieta[k], k in usa or k != cab.rol and cab.pres > .005, bool(cuerpo)) if k in toca else None for k in range(len(fuentes))]

    with ThreadPoolExecutor(len(fuentes)) as hilos:
        enc = pide()
        while all(f.vivo for f in fuentes) and (not cuadros or n < cuadros):
            img, t, tareas = enc
            viejas = [x.result() if x else (viejas[k][0], None, viejas[k][2]) for k, x in enumerate(tareas)]
            enc = pide()                                   # mientras se dibuja este cuadro, Vision ya mira el siguiente
            hoja, masc, d = cab.paso(img, viejas, t, ajustes(), fija)
            _escribe("cara.jpg", cv2.imencode(".jpg", hoja, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
            _escribe("cara_mascara.jpg", cv2.imencode(".jpg", masc, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            n += 1; dos += d["vistas"]; _escribe("cara.json", json.dumps(dict(cuadro=n, retraso=round(time.time() - t, 3), **d)).encode())
            if n % 60 == 0: print(f"{n} cuadros, {n / (time.time() - t0):.1f} por segundo, con frente y perfil {dos}, cambios {cab.cambios}", flush=True)
    muertas = [k for k, f in enumerate(fuentes) if not f.vivo]
    print(f"fin: {n} cuadros en {time.time() - t0:.1f} s" + (f"; dejo de dar imagen la camara {muertas}" if muertas else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--listar", action="store_true"); ap.add_argument("--fotos", nargs="+", help="frente, lado frio y, si hay, lado calido")
    ap.add_argument("--frente", default="FaceTime"); ap.add_argument("--frio", default="C920"); ap.add_argument("--calido", default="Blackmagic")
    ap.add_argument("--presencia", type=float); ap.add_argument("--cuadros", type=int, default=0)
    ap.add_argument("--solo-cara", action="store_true", help="sin el cuerpo")
    ap.add_argument("--doble", action="store_true", help="el brazo que se mueve se vuelve doble, en vez de partirse")
    A = ap.parse_args(); C = camaras()
    if A.listar: print("\n".join(f"{i}: {n}" for i, n in C)); raise SystemExit
    if A.fotos: correr([Fuente(f) for f in A.fotos], (0, -1, 1)[:len(A.fotos)], A.cuadros or 1, A.presencia); raise SystemExit
    usa = []
    for papel, nombre, t in (("frente", A.frente, 0), ("lado frio", A.frio, -1), ("lado calido", A.calido, 1)):
        if not nombre: continue
        hall = [(i, n) for i, n in C if nombre.lower() in n.lower()]
        if hall: usa.append((*hall[0], t)); print(f"{papel}: {hall[0][1]}", flush=True)
        else: print(f"{papel}: no encontre «{nombre}»", flush=True)
    if len(usa) < 2 or usa[0][2] != 0: raise SystemExit("Hacen falta la camara de frente y al menos una de lado. Conectadas: " + ", ".join(n for _, n in C))
    # Las capturadoras HDMI solo entregan su tamano propio: se recortan aqui.
    try: correr([Fuente(i, "blackmagic" in n.lower()) for i, n, _ in usa], tuple(t for *_, t in usa), A.cuadros, A.presencia, None if A.solo_cara else "doble" if A.doble else "partido")
    except KeyboardInterrupt: pass
