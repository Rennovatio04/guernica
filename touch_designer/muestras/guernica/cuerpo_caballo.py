"""La persona se vuelve el caballo-moto, al centro del cuadro como en Guernica. Usa el mismo dibujo del caballo del muro (aprobado), mas grande: es el mismo que bajo.
Fuente: a Seckler, 1945, el caballo es el pueblo. La moto y que la persona lo encarne son propuesta nuestra."""
import rompecabezas as Q
from rompecabezas import np, E, PA, ME, CR, PL, NE, BL
C, K = (822, 318), 1.22

def cuerpo(L):
    # lomo y tanque: plano claro y plano oscuro cortados por una recta que no respeta el cuerpo; rayado = pelaje y aletas del motor
    L.plano([(690, 470), (930, 452), (1010, 640), (1000, 930), (590, 930), (610, 640)], ME, 1.4, 14)
    L.plano([(690, 470), (800, 462), (742, 930), (590, 930), (610, 640)], PA, 1.4, 9)
    for f in range(9):
        for k in range(8): x = 640 + k * 44 + f % 2 * 16; y = 560 + f * 40 - k * 3; L.linea([(x, y), (x + 22, y + 6)], 7)
    viejo = Q.loc
    Q.loc = lambda esp=1: (lambda *a: [(C[0] + esp * K * p[0], C[1] + K * p[1], *p[2:]) for p in a])
    try: Q.caballo(L)
    finally: Q.loc = viejo

def horquilla(L, hombro, brazo, claro):
    """El antebrazo como pata y horquilla: tubo con anillos. Sigue de verdad el brazo de la persona."""
    codo, m = np.array(brazo[0], float), np.array(brazo[1], float); d = m - codo; n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1)
    E.miembro(L, hombro, tuple(codo), tuple(m), 46, 34, 15, ME if claro else PL, CR if claro else PA)
    for t in (.22, .36, .5, .64): c = codo + d * t; r = 30 - 14 * t; L.linea([tuple(c - n * r), tuple(c + n * r)], 9)
