"""Guernica, pieza en vivo de Jifrex Estudio. Encender: bash abrir.sh
Elige la camara y abre la pieza.  --camara NOMBRE (o parte del nombre)  --lista (dice que camaras hay)  --video ARCHIVO (sin camara)"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'mcp_server'))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--camara'); ap.add_argument('--video'); ap.add_argument('--lista', action='store_true'); ap.add_argument('--segundos', type=float, default=0); ap.add_argument('--sin-ventana', action='store_true'); a = ap.parse_args(); nombre = None
    if not a.video:
        from vistas_trabadas import camaras
        hay = [n for _, n in camaras()]; print('Camaras:', ', '.join(hay) or 'ninguna')
        if a.lista: sys.exit()
        if a.camara: nombre = next((n for n in hay if a.camara.lower() in n.lower()), None)
        else: nombre = next((n for n in hay if 'facetime' in n.lower() or 'macbook' in n.lower()), None) or next((n for n in hay if 'iphone' not in n.lower() and 'ipad' not in n.lower()), hay[0] if hay else None)
        if not nombre: sys.exit('No encontre esa camara. Conecta una o elige otra con --camara NOMBRE.')
        print('Uso:', nombre, '\nLa primera vez, la Mac pide permiso de camara para la Terminal: acepta y vuelve a abrir.')
    import fumadora_viva as F, guernica_movimiento as G
    print('Preparando la pintura... tarda unos segundos. En la ventana: f pantalla completa, q cierra.')
    try: G.correr(F.Camara(nombre, a.video), a.segundos, not a.sin_ventana)
    except KeyboardInterrupt: pass
