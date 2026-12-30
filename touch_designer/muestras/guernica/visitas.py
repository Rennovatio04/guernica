"""Quienes entran y salen. La vecina se asoma por la ventana y busca senal: ocupa el lugar de la mujer de la lampara. Quien reparte entra a jalones y queda tendido: la mano de la llave era suya.
Los lugares vienen de Guernica; los personajes son propuesta nuestra (variante XXI). Sin sangre ni heridas."""
from rompecabezas import np, E, PA, ME, CR, PL, NE, BL, curva, abierta
import prueba_transforma as P
MARCO = 1232                                                                   # orilla derecha de la ventana: detras de ella no se ve

def vecina(L):
    L.plano([(1232, 300), (1232, 392), (1150, 392), (1120, 330), (1160, 286)], ME, .3, 9)                                  # hombro que sale del marco
    E.miembro(L, (1150, 330), (1096, 262), (1052, 176), 26, 19, 13, PA, CR, 8); P.X.telefono(L, 1050, 158, .62, -.2) if hasattr(P.X, 'telefono') else None; E.mano(L, (1052, 168), -1.8, 25, .15, CR, 1, 4)
    L.plano([(1160, 268), (1204, 262), (1222, 312), (1168, 322)], PL, .2, 6)                                                # cuello
    L.plano(curva([(1096, 214, 1), (1112, 168), (1160, 146), (1204, 170), (1214, 226), (1186, 276), (1140, 284), (1112, 262, 1), (1122, 244, 1)]), CR, .8, 9)      # cara: perfil adelantado, como quien corre a ver
    L.plano(curva([(1112, 168, 1), (1160, 134), (1216, 160), (1232, 232), (1222, 290, 1), (1196, 240), (1180, 190)]), NE, .8, 7)
    E.ojo(L, 1130, 200, 15, -.2, 4, -.3); E.ojo(L, 1160, 214, 14, .2, 4, -.3); L.plano(curva([(1120, 254), (1138, 244), (1152, 258), (1134, 272)]), NE, 0, 4); L.linea([(1140, 212), (1126, 232), (1138, 236)], 4)

def reparte(L):
    q = [(1214, 806), (1366, 776), (1394, 900), (1212, 908)]; L.plano(q, ME, .1, 11); L.plano([q[0], (1288, 790), (1266, 906), q[3]], CR, .1, 8)      # pecho partido en luz y sombra
    for k in range(4): L.linea([(1304 + k * 20, 800 - k * 4), (1296 + k * 22, 892)], 7)
    L.plano([(1362, 812), (1408, 806), (1410, 874), (1366, 880)], PL, 0, 6)
    L.plano(curva([(1396, 770, 1), (1456, 742), (1526, 772), (1546, 838), (1518, 902, 1), (1402, 908, 1)]), PL, .1, 11); L.plano([(1396, 772), (1458, 744), (1486, 790), (1400, 806)], CR, .3, 6)      # casco
    L.plano(curva([(1400, 802, 1), (1486, 796, 1), (1502, 846), (1482, 896, 1), (1404, 892, 1)]), CR, 0, 9); E.ojo(L, 1462, 822, 18, 1.5, 5, 0, .8); E.ojo(L, 1458, 868, 17, 1.7, 5, 0, .8); L.linea([(1442, 846), (1414, 840), (1416, 856)], 6)
    L.linea(abierta([(1400, 800), (1374, 840), (1402, 900)]), 8)
