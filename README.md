# Guernica, con tu cuerpo

![La pieza: una escena en grises que se arma con el movimiento de quien mira](imagenes/pieza.jpg)

Cuentan que un oficial nazi le preguntó a Picasso frente a una foto del *Guernica*: ¿usted hizo esto? Y él respondió: no, lo hicieron ustedes.

Esta es nuestra versión. No copia el cuadro: lo vuelve a mirar desde hoy, y **tu cuerpo es quien enciende la escena**.

## Tu cuerpo es el dato

![De la cámara a los puntos del cuerpo y de ahí a la pieza](imagenes/como_se_conecta.jpg)

1. **La cámara te mira.** Eres una persona.
2. **La computadora te reduce** a puntos y líneas. Ahora eres un dato: eso es un cuerpo para un sistema de control.
3. **La pieza usa ese dato al revés:** en vez de vigilarte, mueve la luz y arma la escena.

## Lo que vas a encontrar

![Tres momentos: la cara doble, la madre con manto y halo, y el recuadro que la señala](imagenes/momentos.jpg)

| Si haces esto | Pasa esto |
|---|---|
| Mueves una mano | La luz del teléfono recorre el cuarto y alumbra lo que toca |
| Subes los brazos, los abres, o subes uno y bajas el otro | Las figuras se rompen y se vuelven a armar, cada una a su tiempo |
| Sigues moviéndote | Entran la madre, la casa, el caballo-moto. Al final, «persona» cambia a «objetivo» |
| Te quedas quieto unos 15 segundos | Se cierra el telón y todo vuelve a empezar |

El enemigo nunca aparece. Sólo se ve lo que él ve.

## Abrirla

Necesitas una **Mac con Apple Silicon** (M1 o posterior), una cámara y [Python 3.11](https://www.python.org/downloads/release/python-3119/).

1. Descarga el proyecto (**Code → Download ZIP**) y descomprímelo.
2. Abre la app **Terminal**, escribe `cd ` con un espacio al final, arrastra la carpeta a la ventana y oprime Enter.
3. Escribe esto y oprime Enter:

```
bash abrir.sh
```

La primera vez instala lo necesario y tarda unos minutos. La Mac pedirá permiso de cámara para la Terminal: acéptalo y vuelve a escribir `bash abrir.sh`.

Colócate de la cintura para arriba, con espacio para abrir los brazos. En la ventana, `f` es pantalla completa y `q` cierra.

**Si algo falla**
- Usa otra cámara: `bash abrir.sh --lista` dice cuáles hay y `bash abrir.sh --camara NOMBRE` elige una.
- Si la ventana no obedece las teclas, haz clic en ella primero.
- En Windows y Linux no funciona: usa partes de macOS.

**Tu imagen:** la pieza no guarda fotos ni video.

## Créditos

Pieza: **Jifrex Estudio**, 2026. A partir de *Guernica*, de Pablo Picasso (1937). Este proyecto no incluye reproducciones del cuadro.
Algunas ideas vienen del curso de historia del arte de Ter, en Focusarte.
Los modelos que leen el cuerpo (`mcp_server/modelos/`) son de Google MediaPipe, con licencia Apache 2.0.

Puedes descargarla y activarla para uso personal. Para exhibirla, modificarla o usarla en otro proyecto, escríbenos antes a [contacto@jifrex.com](mailto:contacto@jifrex.com). Todos los derechos reservados.
