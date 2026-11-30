# Medición del ancho del cordón por visión: código

Este paquete de Python, `argos_vision`, mide en tiempo real el ancho de un cordón de concreto impreso a partir de las imágenes de una cámara montada en el cabezal. Tiene cuatro partes:

1. **El algoritmo de Kazemian et al. (2019)**, implementado paso a paso como lo describe el artículo ([Kazemian et al., 2019](https://doi.org/10.1016/j.autcon.2019.01.022), §3 y fig. 2). Viene en dos modos: `fiel`, que sigue el texto al pie de la letra, y `robusto`, que añade las comprobaciones necesarias para que funcione fuera del laboratorio.
2. **La calibración de la cámara** como el problema de optimización (P1) de la primera entrega, es decir, el paso 6 del método de [Zhang (2000)](https://doi.org/10.1109/34.888718). Se resuelve con un Levenberg–Marquardt que respeta todas las restricciones (R1) a (R6), y se comprueba resolviendo además el problema literal con SLSQP.
3. **La rectificación métrica**, que convierte la imagen de una cámara oblicua en una vista cenital en milímetros. Con ella los dos algoritmos, pensados para una cámara que mira el cordón de frente, sirven para la cámara inclinada del Reto 4.
4. **El algoritmo de Barjuei et al. (2022)** ([Barjuei et al., 2022](https://doi.org/10.1016/j.aime.2022.100094), §2.1 y figs. 3 y 4), también en dos modos. El modo `fiel` detecta los bordes como las herramientas de LabVIEW que usa el artículo y calcula el ancho con su ecuación (3). El modo `robusto` sustituye esa ecuación por el ajuste robusto de dos rectas paralelas, el problema de programación no lineal del capítulo 4 del documento de visión del proyecto, desarrollado completo en el §8.

Ninguno de los dos grupos de autores publicó código, y no se encontró ninguna implementación pública. Por eso todo se escribió a partir de los textos. Sobre imágenes sintéticas con ancho conocido, los modos robustos miden con sesgos de −0.04 mm (Kazemian) y −0.05 mm (Barjuei) y desviaciones de 0.07 y 0.11 mm en vista cenital, y con sesgos de +0.05 mm y desviaciones de 0.03 y 0.07 mm con la cámara oblicua calibrada. En ningún caso dan por buena una medida falsa, y detectan los huecos del cordón (§9).

El código forma parte de un proyecto más amplio sobre el control del ancho del cordón. Los documentos de análisis de ese proyecto que se citan aquí (el documento de visión, el documento de control y la primera entrega del curso de Programación No Lineal, que plantea el problema (P1)) no están en este repositorio; este README explica todo lo que el código necesita de ellos. Los artículos se citan por su DOI, y sus PDF tampoco se incluyen, porque tienen derechos de autor.

---

## 1. Contenido

| Ruta | Qué contiene |
|---|---|
| `argos_vision/modelo_camara.py` | Modelo de cámara de la entrega 1 (intrínsecos, distorsión radial), proyección con jacobianos analíticos, exponencial y logaritmo de rotaciones. |
| `argos_vision/optimizacion.py` | Levenberg–Marquardt con retracción en rotaciones, cotas de caja, prueba de factibilidad y pérdida de Huber. |
| `argos_vision/calibracion.py` | Calibración de Zhang: detección del tablero, homografías, solución cerrada, distorsión y refinamiento (P1). Estimación de la pose de un plano. |
| `argos_vision/p1_literal.py` | El problema (P1) escrito tal cual, con sus restricciones explícitas, resuelto con SLSQP (comprobación independiente). |
| `argos_vision/rectificacion.py` | Plano del cordón y vista métrica rectificada. |
| `argos_vision/kazemian.py` | El algoritmo de Kazemian y el monitor que procesa la secuencia de fotogramas (sirve para los dos algoritmos). |
| `argos_vision/barjuei.py` | El algoritmo de Barjuei y el ajuste robusto de dos rectas paralelas. |
| `argos_vision/_comun.py` | Piezas que comparten los dos algoritmos: estimadores de Huber, estadísticas de Otsu, corrección de la iluminación, interpolación subpíxel, polaridad y conversión a gris. |
| `argos_vision/sintetico.py` | Generador de imágenes sintéticas con verdad conocida (tableros y cordones), usado por la demostración y las pruebas. |
| `scripts/` | Programas de línea de órdenes: `generar_tablero.py`, `calibrar_camara.py`, `medir_ancho.py`, `demo_sintetico.py`. |
| `tableros/` | Tableros de calibración listos para imprimir, en carta, doble carta, A4 y A3. |
| `tests/` | 74 pruebas automáticas (`pytest`), 23 de ellas del algoritmo de Barjuei y 2 del tablero ChArUco. |
| `ejemplos/` | Salidas de la demostración: calibración, plano, mosaicos de fotogramas, vista rectificada, series CSV, figura y resultados. |

---

## 2. Instalación

Se necesita Python 3.9 o posterior, NumPy y OpenCV. SciPy solo se usa para la comprobación con SLSQP; matplotlib, pytest y pypdf solo para la demostración y las pruebas.

En un PC:

```bash
git clone https://github.com/jcastanoch/BOD2visionSystem.git
cd BOD2visionSystem
python3 -m pip install -r requirements.txt
```

En una Raspberry Pi con Raspberry Pi OS (Bookworm o posterior), el sistema no deja instalar con `pip` fuera de un entorno virtual. Lo más sencillo es usar los paquetes del sistema y un entorno que los vea:

```bash
sudo apt install python3-numpy python3-opencv python3-scipy
python3 -m venv --system-site-packages ~/argos-env
source ~/argos-env/bin/activate
```

El código no se ha probado todavía en una Raspberry Pi. En la máquina de desarrollo, un fotograma tarda en el modo robusto unos 6 ms con Kazemian y unos 8 ms con Barjuei; aunque la Raspberry fuera diez veces más lenta, cabrían los 10 fotogramas por segundo de Barjuei, y con más razón el uno de cada diez de Kazemian.

---

## 3. Uso en la máquina

Todas las órdenes se ejecutan desde la raíz del repositorio. Cada programa explica sus opciones con `--help`.

### 3.0 Primera visita a la máquina: qué anotar y qué grabar

En la primera visita no hace falta ejecutar nada en la máquina: basta con traer datos completos para procesarlos en un PC. El código necesita cuatro cosas: la cámara con una configuración fija, imágenes del tablero para calibrarla, la pose de la cama con las alturas, y video del cordón con anchos medidos a mano para comparar.

**Qué averiguar.**

* *Cámara.* Cuántas cámaras tiene el cabezal y qué ve cada una; modelo de cámara y de objetivo; si el foco es fijo o automático y si hay zoom; cómo se conecta a la Raspberry Pi (USB o cinta CSI); con qué programa, resolución y fotogramas por segundo graba; si se pueden fijar el foco, la exposición, la ganancia y el balance de blancos. Tienen que quedar fijos: el autofoco cambia la calibración, y la exposición automática cambia el contraste de un fotograma a otro.
* *Montaje.* Si el soporte es rígido o se mueve con la vibración o al limpiar; la distancia vertical del objetivo a la punta de la boquilla, la horizontal y hacia qué lado, y la inclinación aproximada. La calibración calcula todo esto; las medidas a mano sirven para comprobarla.
* *Qué tramo de cordón ve la cámara, y en qué direcciones de avance.* La cámara viaja con el cabezal, así que solo ve cordón recién depositado cuando el cabezal se aleja de la zona que ella mira. Hay que saber en cuáles de las direcciones (+X, −X, +Y, −Y) se ve el cordón y si el cabezal o la boquilla giran. De eso depende la ventana de medida de cada dirección.
* *Proceso.* Forma y medidas de la salida de la boquilla; altura de capa; ancho objetivo y rango normal de anchos; velocidades típicas de avance (mm/s) y del tornillo (rpm).
* *Escena.* Material y color de la cama y color del concreto; iluminación (luz fija en el cabezal, luz de la nave o sol); dónde caen las sombras del cabezal y de la boquilla. En capas superiores, qué rodea al cordón en la imagen: en vista oblicua se ve también la pared de las capas de abajo, del mismo color que el cordón, así que la corrección de pared de §7.3 tendría que usar la altura de toda la pared visible, que crece con cada capa.
* *Control y sensores, para el modelo y el control.* Modelo y firmware de la tarjeta DUET; cómo se conecta con la Raspberry Pi; si se pueden leer en tiempo real la posición y la velocidad del cabezal, la del tornillo y la capa actual; cómo se ordena la velocidad del tornillo. Qué sensores hay y si se registran: altura de la boquilla, presión en la bomba o la manguera, corriente o par del motor del tornillo, caudal, temperatura del concreto. Conviene pedir una copia de la configuración de la DUET (`config.g`) y del G-code de una pieza.
* *Raspberry Pi.* Modelo, sistema operativo, versión de Python y acceso a la red.

**Qué llevar.** El tablero impreso al 100 % (§3.1) y pegado a algo rígido y plano (MDF, acrílico o cartón pluma grueso); un calibrador (pie de rey), un flexómetro, una escuadra, tiza o marcador y cinta; una pieza recta de ancho conocido, de unos 40 mm, que contraste con la cama (un listón o una regleta medidos con el calibrador); y espacio para unos 2 a 4 GB de video.

**Qué grabar, en este orden y sin tocar la cámara entre un paso y otro.**

1. *Fijar la cámara*: foco, exposición, ganancia y balance de blancos fijos, y la resolución y los fotogramas por segundo definitivos. Limpiar el objetivo, anotar los valores y marcar con cinta la posición del soporte.
2. *Calibración*: entre 15 y 25 vistas del tablero sostenido bajo la cámara, a la distancia de trabajo, inclinado hacia todos los lados (hasta unos 45°) y recorriendo toda la imagen, también las esquinas. En cada vista, el tablero debe verse completo, nítido y sin reflejos. Lo mejor es un video de 1 a 2 minutos **en el mismo modo de la cámara que se usará para el cordón**, moviendo el tablero despacio y deteniéndolo 1 o 2 s en cada posición. La calibración solo vale para la resolución y el encuadre con que se hizo, y muchas cámaras recortan la imagen de forma distinta en modo foto y en modo video.
3. *Pose de la cama*: con el cabezal a la altura de impresión de la primera capa (anotar la Z que marca el controlador), apoyar el tablero plano sobre la cama, completo en la imagen y en la zona donde se verá el cordón, con sus bordes paralelos al eje X de la máquina, y tomar 3 fotos. Antes, marcar en la cama o en el tablero el punto que queda justo debajo del centro de la boquilla, de modo que se vea en las fotos. Medir el grosor del tablero con su soporte: el plano que se mide es su cara de arriba, no la cama.
4. *Pieza de ancho conocido* sobre la cama: 10 s de video quieta y 10 s moviendo el cabezal a lo largo de ella. Comprueba toda la cadena sin imprimir.
5. *Impresión*, con la cámara grabando desde antes de empezar: en la primera capa, al menos un tramo recto de 1.5 a 2 m en cada dirección de avance en que la cámara vea el cordón; lo mismo en una capa superior (la tercera o más alta); si los operarios lo permiten, cambios de velocidad o de caudal a mitad de tramo, para tener varios anchos, y un corte breve del material, para probar la detección de rasgado; y 30 s moviendo el cabezal sin material, para comprobar que no aparecen medidas falsas.
6. *Anchos de referencia*: en esos tramos, escribir con tiza un número cada 10 cm junto al cordón, donde la cámara lo vea, y medir con el calibrador el ancho de la cara superior en cada marca, anotando la hora de la medida. Un flexómetro extendido sobre la cama junto al cordón sirve además para comprobar la escala.
7. *Sincronización*: anotar la hora de inicio de cada video y, si se puede, registrar del controlador la posición y las velocidades del cabezal y del tornillo con su hora. Una señal visible a una hora anotada (la mano frente a la cámara) permite alinear los relojes.
8. Si la cámara se movió en algún momento, repetir los pasos 2 y 3.

**Cuántas imágenes.**

| Para qué | Cantidad |
|---|---|
| Calibración | 15 a 25 vistas del tablero (1 a 2 min de video) |
| Pose de la cama | 3 fotos, más el grosor del tablero y la Z del cabezal |
| Pieza de ancho conocido | 20 s de video |
| Cordón | 5 a 10 min de video en total; a 30 fotogramas por segundo son entre 9 000 y 18 000 fotogramas |
| Anchos a mano | 15 a 20 por tramo, entre 60 y 100 en total |
| Sin material | 30 s de video |

Los mismos videos servirán más adelante para etiquetar entre 200 y 500 fotogramas y entrenar la segmentación con IA que propone la guía del Reto 4. El video debe quedar con poca compresión (un MP4 H.264 de alta calidad sirve), a la resolución nativa, sin estabilización ni zoom digital; las fotos, en PNG o en JPG de máxima calidad.

### 3.1 Imprimir un tablero

En `tableros/` hay cuatro tableros de 9 × 6 esquinas interiores listos para imprimir, uno por tamaño de papel: `tablero_9x6_23mm_carta.pdf` (casillas de 23 mm), `tablero_9x6_25mm_A4.pdf` (25 mm), `tablero_9x6_34mm_doble_carta.pdf` (34 mm) y `tablero_9x6_34mm_A3.pdf` (34 mm). Cada archivo debe imprimirse en su propio tamaño de papel: un PDF de A4 impreso en carta sale recortado o reducido. Conviene que el tablero ocupe entre un tercio y la mitad del ancho de la imagen a la distancia de trabajo; si la cámara ve más de unos 600 mm de ancho, mejor el de 34 mm. Para otros tamaños:

```bash
python3 scripts/generar_tablero.py --columnas 9 --filas 6 --lado-mm 25 --pagina A4 --salida tablero.pdf
```

Las columnas y filas cuentan **esquinas interiores**, no casillas. Hay que imprimirlo al 100 % (sin «ajustar a la página»), comprobar con una regla que la barra impresa mide 100 mm, pegarlo sobre algo rígido y plano, y medir con calibrador el lado real de una casilla: esa medida, no la nominal, es la que se pasa a `--lado-mm`.

**Tablero ChArUco (recomendado en la BOD2).** La boquilla ocupa el centro de la imagen, justo donde se mide el cordón, así que un tablero de ajedrez casi nunca se ve completo allí, y un tablero de ajedrez incompleto no sirve: como todas las casillas son iguales, no se sabe qué esquina es cuál. Un tablero ChArUco lleva un marcador ArUco (un pequeño código cuadrado) dentro de cada casilla blanca, y cada esquina queda identificada por sus marcadores vecinos; por eso cada foto aporta las esquinas que se ven, aunque la boquilla, una mano o el texto de la cámara tapen el resto. En `tableros/` hay tres: `charuco_7x5_32mm_carta.pdf` y `charuco_7x5_32mm_A4.pdf` (7 × 5 casillas de 32 mm, marcadores de 24 mm) y `charuco_9x6_40mm_doble_carta.pdf` (9 × 6 casillas de 40 mm, marcadores de 30 mm). Se imprimen igual que los otros, y se miden con calibrador la casilla y el marcador. Para otros tamaños:

```bash
python3 scripts/generar_tablero.py --charuco 7x5 --lado-mm 32 --marcador-mm 24 --pagina carta --salida charuco.pdf
```

Con ChArUco, `C x F` cuenta **casillas**, no esquinas. Hace falta OpenCV 4.7 o posterior.

### 3.2 Calibrar la cámara

Se toman entre 10 y 20 fotos del tablero con la cámara ya montada y enfocada como se usará, con el tablero en orientaciones distintas (inclinado hacia varios lados, no siempre paralelo a la imagen) y cubriendo entre todas la imagen entera, también las esquinas.

```bash
python3 scripts/calibrar_camara.py "fotos/*.jpg" --columnas 9 --filas 6 --lado-mm 25 \
        --salida calibracion.json --guardar-esquinas revision/
```

Con un tablero ChArUco se cambian `--columnas` y `--filas` por `--charuco` y se añade el lado del marcador:

```bash
python3 scripts/calibrar_camara.py "fotos/*.jpg" --charuco 7x5 --lado-mm 32 --marcador-mm 24 \
        --salida calibracion.json --guardar-esquinas revision/
```

Una foto se usa si se ven al menos 8 esquinas que no estén alineadas.

El programa muestra la tabla de convergencia, los parámetros con su error estándar, el estado de cada restricción y avisos si la calibración es dudosa: pocas orientaciones distintas, imagen mal cubierta, distorsión no significativa, problema mal condicionado o error de reproyección alto. Un RMS por debajo de 0.5 px es normal; uno mayor de 1 px indica un problema (tablero no plano, desenfoque, esquinas mal detectadas). Las fotos cuyo error es muy superior al de las demás se descartan solas y se avisa de ello. Con `--huber 1` se usa la pérdida robusta de §6.4. Si algún aviso es grave, la calibración se marca como **no fiable** (§6.5): el programa lo dice al guardarla y termina con el código de salida 2, para que un guion que lo llame no siga adelante sin darse cuenta.

### 3.3 Medir la pose de la cama

Con la cámara en su soporte, se deja el tablero apoyado **sobre la cama de impresión**, dentro del campo de visión, y se toma una foto:

```bash
python3 scripts/calibrar_camara.py "fotos/*.jpg" --columnas 9 --filas 6 --lado-mm 25 \
        --foto-plano cama.jpg --altura-mm 0 --salida-plano plano.json
```

Como la cámara viaja con el cabezal, esta pose no cambia mientras no se mueva el soporte. Al medir, `--altura-mm` sitúa el plano medido a la altura de la cara superior de la capa que se está imprimiendo.

### 3.4 Medir el ancho

**Como en el artículo (cámara cenital y razón fija).** Primero se calcula la razón fija con una pieza de ancho conocido (en el artículo, una capa moldeada de 38.1 mm):

```bash
python3 scripts/medir_ancho.py "referencia/*.jpg" --roi 200,0,240,480 --referencia-mm 38.1
python3 scripts/medir_ancho.py video.mp4 --mm-por-px 0.605 --roi 200,0,240,480 \
        --objetivo-mm 38.1 --csv medidas.csv --video-salida anotado.mp4
```

La razón fija solo vale si la cámara mira el cordón de frente y a la misma distancia que durante la calibración.

**Con la cámara calibrada (sirve para la cámara oblicua).** La ventana `--ventana X0,Y0,ancho,largo` es un rectángulo del plano del cordón, en mm y en las coordenadas del tablero de la cama; `--eje-x` es la dirección transversal al cordón en esas coordenadas.

```bash
python3 scripts/medir_ancho.py 0 --calibracion calibracion.json --plano plano.json \
        --altura-mm 25 --ventana=-60,40,120,110 --objetivo-mm 38.1 --mostrar
```

La ventana se escribe con `=` cuando empieza por un número negativo; si no, el programa la confunde con una opción. La fuente puede ser un video, un número de cámara (`0`) o un patrón de imágenes. En una vista oblicua, `--altura-pared-mm` con la altura de capa corrige la pared lateral visible (§7.3). Cada fila del CSV es un fotograma procesado, con la medida del fotograma, la medida informada, el estado y el motivo de cada descarte.

**Con el algoritmo de Barjuei.** Se añade `--algoritmo barjuei` a cualquiera de las órdenes anteriores, y `--modo fiel` para seguir el artículo al pie de la letra:

```bash
python3 scripts/medir_ancho.py video.mp4 --algoritmo barjuei --mm-por-px 0.605 --roi 200,0,240,480 \
        --objetivo-mm 40 --csv medidas.csv
```

Con Barjuei, por defecto no se descarta ningún fotograma inicial y se procesan todos (el artículo mide a 10 Hz; con una cámara de 30 fotogramas por segundo, `--paso 3` da esa frecuencia). La polaridad por defecto es `claro` en modo fiel, como en la figura 3 del artículo, y `auto` en modo robusto. La razón del artículo, 0.126582 mm/px, solo vale para su montaje; la propia se obtiene con `--referencia-mm`, igual que para Kazemian.

### 3.5 Desde Python

```python
from argos_vision import (cargar_camara, PlanoCordon, Rectificador, PreparadorCalibrado,
                          ParametrosKazemian, MonitorExtrusion)

camara = cargar_camara("calibracion.json")
plano = PlanoCordon.cargar("plano.json").con_altura(25.0)          # cara superior de la capa
rect = Rectificador(camara, plano, origen_mm=(-60, 40), tam_mm=(120, 110))
monitor = MonitorExtrusion(PreparadorCalibrado(rect), ParametrosKazemian(ancho_objetivo_mm=38.1))

for fotograma in fuente_de_video:
    rep = monitor.procesar(fotograma)          # None si el muestreo salta este fotograma
    if rep is not None and rep.ancho_mm is not None:
        print(rep.ancho_mm, rep.estado, rep.estable)
```

Para usar el algoritmo de Barjuei basta cambiar los parámetros: `MonitorExtrusion(PreparadorCalibrado(rect), ParametrosBarjuei(ancho_objetivo_mm=38.1))`. Un solo fotograma se mide con `ParametrosBarjuei().medir(roi_gris, mm_por_px)`, que devuelve un `MedidaBarjuei` con el ancho, los puntos de borde, las rectas ajustadas y, para comparar, la ecuación (3) del artículo sobre los mismos puntos (`ancho_ec3_px`).

`procesar` nunca lanza una excepción por culpa de la imagen: un fotograma ausente, vacío, con una forma inesperada o que haga fallar a OpenCV cuenta como fotograma sin medida y queda anotado el motivo, para que el bucle de control no se detenga. Las imágenes pueden ser en gris, en gris con un canal, BGR o BGRA.

### 3.6 Demostración y pruebas

```bash
python3 scripts/demo_sintetico.py            # unos 3.5 minutos; --rapido para una versión corta
python3 -m pytest tests -q                   # 74 pruebas, unos 10 s
```

Dos de las 74 pruebas miden la figura 5 del artículo de Kazemian, que se extrae de su PDF. Como el PDF no está en el repositorio, esas dos pruebas se saltan salvo que se indique dónde está: `ARGOS_PDF_KAZEMIAN=/ruta/al/articulo.pdf python3 -m pytest tests -q`.

La demostración genera las imágenes, calibra, mide y escribe todo en `ejemplos/`; el texto completo de sus resultados está en [`ejemplos/resultados_demo.txt`](ejemplos/resultados_demo.txt).

---

### 3.7 Medir con la cámara oblicua de la BOD2: método de las estrías

Con la cámara del cabezal, el cordón y el piso tienen el mismo gris, así que Kazemian y Barjuei rechazan los fotogramas. En cambio, la boquilla deja en la cara de arriba del cordón 4 ranuras longitudinales separadas 10 mm, y las caras laterales quedan lisas. `argos_vision/estrias.py` aprovecha esas ranuras:

1. Busca la zona estriada cerca de la punta de la boquilla. Para eso usa los valles de la hessiana y la coherencia del tensor de estructura, que además da la dirección del cordón.
2. En varias estaciones toma un perfil de brillo perpendicular al cordón y exige exactamente 4 ranuras regulares más un borde a cada lado, con las posiciones refinadas a subpíxel.
3. Calcula el ancho con la separación entre ranuras como regla local, que no depende de la perspectiva:

$$
W = 10\ \mathrm{mm} \cdot \frac{d_{\mathrm{bordes}}}{p}
$$

4. Acepta el fotograma solo si al menos 4 estaciones coinciden entre sí con menos de 10 % de diferencia.

```bash
python scripts/medir_ancho_estrias.py videosMedicion1/videoAncho1.mp4 --cada 5 --csv anchos_estrias.csv --video-salida anotado_estrias.mp4
```

Sobre 83 fotogramas del video real aceptó 22, con 51.3 ± 1.4 mm (nominal 50 mm), y rechazó todos los fotogramas sin impresión. Hay dos cosas que todavía no están comprobadas: la exactitud con cordones más anchos o más angostos que el nominal, y que siempre mida el tramo más reciente. Los parámetros de la boquilla se cambian con `--paso-mm`, `--surcos` y `--boquilla`.

### 3.8 Versión con IA compacta: PerfilNet (red 1D sobre perfiles)

`argos_vision/ia_perfil.py` sustituye la lectura de cada perfil del método de las estrías (§3.7) por una red convolucional 1D de **5 363 parámetros (21 kB)**. Todo lo demás se mantiene: el mapa de estriado, las estaciones alrededor de la boquilla, la dirección transversal y el consenso entre estaciones. Para cada muestra del perfil, la red da la probabilidad de *borde*, de *ranura* y de *dentro del cordón*. El ancho sale igual que en §3.7, $W = 10\ \mathrm{mm}\cdot d_{\mathrm{bordes}}/p$. No usa PyTorch ni ONNX: entrena y corre solo con NumPy y OpenCV.

**Etiquetas.** Son pseudo-etiquetas del método de las estrías. `scripts/ia_generar_dataset.py` recorre el video y, en cada fotograma que ese método acepta, guarda los perfiles de las estaciones del consenso con sus bordes y ranuras. Como ejemplos negativos toma perfiles en puntos sin estriado. Sobre `videoAncho1.mp4`, con uno de cada 5 fotogramas, salieron 17 197 perfiles con cordón y 19 756 sin cordón. El entrenamiento (`scripts/ia_entrenar.py`) agrega estos aumentos: escala de 0.7 a 1.4, desplazamiento, espejo, ruido, desenfoque, contraste y oclusiones. Tarda unos 15 minutos en la CPU de un portátil. La prueba se separa en el tiempo: los fotogramas desde el 19 215 quedan para prueba.

**Resultado por perfil, en la parte de prueba.** Lee 2 979 de 3 019 perfiles válidos, con un error medio de 0.50 mm frente al método de las estrías (p95 1.05 mm). Da 53 falsos positivos en 4 384 perfiles sin cordón.

```bash
python scripts/ia_generar_dataset.py videosMedicion1/videoAncho1.mp4 --cada 5 --salida datos/perfiles.npz
python scripts/ia_entrenar.py datos/perfiles.npz --salida modelos/perfilnet.npz --epocas 25
python scripts/medir_ancho_ia.py videosMedicion1/videoAncho1.mp4 --modelo modelos/perfilnet.npz --cada 5 --comparar
```

**Comparación por fotograma.** Se compara con el método de las estrías y con la U-Net de la rama `ancho-ia` (A). El conjunto "video" son 988 fotogramas, uno de cada 5 desde el 19 755, que PerfilNet no vio al entrenar. "Fuera" es la fracción de medidas fuera de 45 a 57 mm, con un nominal de 50 mm. No hay verdad medida con metro, así que "fuera" y la diferencia con las estrías son solo indicadores.

| | Estrías | A: U-Net 2D | B: PerfilNet 1D |
|---|---|---|---|
| Fotogramas con medida, 83 fotogramas | 22 (27 %) | 32 (39 %) | 33 (40 %) |
| Fotogramas con medida, video | 150 (15 %) | 266 (27 %) | 261 (26 %) |
| Mediana, video | 51.3 mm | 50.6 mm | 51.2 mm |
| p5–p95, video | 49.4–53.7 | 48.7–60.8 | 49.1–63.6 |
| Fuera de 45–57 mm, video | 1 % | 21 % | 13 % |
| \|IA − estrías\| mediana (p90), video | — | 1.46 (8.9) mm | 0.57 (2.4) mm |
| Parámetros / tamaño del modelo | — | 31 585 / 135 kB | 5 363 / 21 kB |
| Tiempo por fotograma, 1 hilo, PC x86 | 72 ms | 65 ms | 65 ms (la red: 9 ms) |
| Dependencias en la Pi | NumPy, OpenCV | OpenCV DNN + ONNX | NumPy, OpenCV |

Las dos redes miden en casi el doble de fotogramas que el método de las estrías. PerfilNet se queda mucho más cerca de su maestro (0.57 mm de diferencia mediana) y tiene menos medidas atípicas que la U-Net. En las dos IA, las medidas atípicas vienen de las esquinas y de los anillos curvos cerca de la boquilla, y de estaciones que caen sobre la pared lateral de capas apiladas. Ahí el perfil cruza el cordón en diagonal y el ancho se infla. En tiempo, PerfilNet no gana: el 85 % del tiempo es el mapa de estriado clásico. Su ventaja está en el tamaño (21 kB) y en no depender de ONNX.

**Pendiente.** Hay que comprobarla con anchos medidos con metro, incluidos cordones más anchos y más angostos que el nominal. También falta etiquetar a mano bordes en curvas, para que la red deje de heredar los límites de su maestro, y descartar estaciones en las curvas comparando la dirección de estaciones vecinas.

#### Mejoras en la parte común: curvas, ranuras de más y velocidad

La elección de estaciones pasó a una función compartida, `estaciones_candidatas` en `argos_vision/estrias.py`, así que las mejoras sirven tanto al método de las estrías como a PerfilNet. Cada una se puede desactivar en `ParametrosEstrias` para volver al comportamiento original.

1. **Recorte** (`recorte=True`). El mapa de estriado, que es la parte cara, se calcula solo en un recorte alrededor de la boquilla y no en toda la imagen.
2. **Curvas y esquinas** (`max_dif_direccion=12`). Una estación se descarta si su dirección difiere más de 12° de la media de sus vecinas a menos de 30 px.
3. **Franja curva** (`franja_curva`, `max_giro=15`). La franja que se promedia sigue la tangente local del cordón paso a paso, y cada punto se corta con su propia normal. Si la dirección gira más de 15° dentro de la franja, la estación se descarta. Está activada para PerfilNet. En el método clásico le quitaba cobertura sin mejorar la exactitud, así que ahí queda desactivada.
4. **Exactamente 4 ranuras en PerfilNet** (`max_ranuras="n_surcos"`). Fue el cambio decisivo. La mayoría de las medidas atípicas que quedaban venían de estaciones sobre la pared lateral de capas apiladas, donde las líneas entre capas parecen ranuras. El método clásico ya exigía exactamente 4, porque es lo que deja la boquilla.

Resultados con los mismos conjuntos que la tabla anterior. Video: 988 fotogramas desde el 19 755.

| | Estrías antes | Estrías ahora | A: U-Net | B antes | **B ahora** |
|---|---|---|---|---|---|
| Con medida, 83 fotogramas | 22 (27 %) | 22 (27 %) | 32 (39 %) | 33 (40 %) | **38 (46 %)** |
| Con medida, video | 150 (15 %) | 148 (15 %) | 266 (27 %) | 261 (26 %) | **260 (26 %)** |
| p5–p95, video | 49.4–53.7 | 49.6–53.9 | 48.7–60.8 | 49.1–63.6 | **48.8–53.1** |
| Fuera de 45–57 mm, video | 1.3 % | 1.4 % | 20.7 % | 13.0 % | **0.8 %** |
| \|B − estrías\| mediana (p90), video | — | — | 1.55 (8.9) | 0.56 (2.5) | **0.45 (1.6)** |
| Salto entre fotogramas seguidos, mediana (p90) | 0.41 (1.2) | 0.40 (1.3) | 0.61 (5.4) | 0.76 (4.1) | **0.48 (1.4)** |
| Tiempo por fotograma, 1 hilo | 72 ms | 36 ms | 65 ms | 65 ms | **38 ms** |
| Memoria pico de Python/NumPy | 29 MB | 13 MB | — | 29 MB | **13 MB** |

Con esto, PerfilNet mide en 1.7 veces más fotogramas que el método de las estrías en el video, y 1.7 veces más también en los 83 fotogramas, con la misma dispersión y la misma estabilidad entre fotogramas. Además tarda la mitad que antes.

**Advertencia.** Los umbrales (4 ranuras, 12° y 15°) se eligieron mirando el mismo conjunto de video con el que se evalúa. Los de 12° y 15° casi no cambian el resultado. El de 4 ranuras es una restricción física de la boquilla. Aun así, conviene confirmarlos con otro video y, sobre todo, con anchos medidos con metro.

### 3.9 Medir con la cámara oblicua: líneas y distancias (adaptación de Rill-García et al., 2022)

[Rill-García et al. (2022)](https://doi.org/10.1016/j.addma.2022.103175) vigilan la impresión 3D de concreto con una cámara lateral junto a la boquilla. Segmentan las líneas oscuras entre capas con una red neuronal (U-VGG19), adelgazan esa segmentación hasta un esqueleto de 1 píxel y miden el ancho local con una transformada de distancia. La transformada de distancia asigna a cada píxel la distancia al píxel de línea más cercano, así que la medida no necesita conocer la dirección de las capas y sirve igual en las curvas. De todas las fuentes revisadas es la que mejor encaja con lo que se vio en este video: Kazemian y Barjuei separan el cordón del piso por el color, y aquí tienen el mismo gris; los métodos con Mask R-CNN o con cámaras de profundidad necesitan modelos grandes u otro hardware.

`argos_vision/rill_garcia.py` adapta esa idea a la cámara del cabezal de la BOD2:

1. **Líneas.** Las líneas son las 4 ranuras y los 2 bordes de la cara superior. Se buscan con los valles de la hessiana y un umbral con histéresis, y se adelgazan con el algoritmo de Zhang y Suen (1984). El esqueleto se corta en las uniones para que una ranura que toca un borde cuente como dos líneas.
2. **Saltos.** Desde un punto de una línea (una "estación") se salta al punto más cercano de la línea no visitada más cercana, con la transformada de distancia de OpenCV, y así hasta cruzar el cordón hacia un lado y luego hacia el otro. Cada salto es la distancia perpendicular local entre dos líneas vecinas. Una estación sirve solo si da exactamente 5 saltos (6 líneas), sin giros de más de 35° entre saltos y con los saltos interiores parecidos entre sí.
3. **Escala.** Como las ranuras están separadas 10 mm, la media $\bar{s}$ de los 3 saltos interiores hace de regla local:

$$
W = 10\ \mathrm{mm} \cdot \frac{s_1 + s_2 + s_3 + s_4 + s_5}{\bar{s}}
$$

4. **Consenso.** Igual que en §3.7, el fotograma se acepta solo si al menos 4 estaciones coinciden con menos de 10 % de diferencia.

```bash
python scripts/medir_ancho_rill_garcia.py videosMedicion1/videoAncho1.mp4 --cada 5 --csv anchos_rill.csv --video-salida anotado_rill.mp4
```

Sobre los mismos 83 fotogramas aceptó 24, con 50.7 ± 1.5 mm, y no aceptó ningún fotograma sin impresión. En los 16 fotogramas que también acepta el método de las estrías, la diferencia es −0.4 ± 1.5 mm. Tarda unos 130 ms por fotograma en un PC. Los parámetros (por ejemplo, el margen de 12 px a las puntas de las líneas) se ajustaron con estos mismos fotogramas, así que hace falta probarlo en otros videos.

La red U-VGG19 del artículo se probó sin reentrenar sobre fotogramas de la BOD2, a escala 1 y 2, y no marca las ranuras: fue entrenada con otra cámara, otra escala y líneas entre capas, no con ranuras en la cara de arriba. Además tiene 39 millones de parámetros, demasiado para una Raspberry Pi. Sus pesos tienen licencia CC BY-NC-SA ([repositorio de los autores](https://github.com/Sutadasuto/3dcp_cv_monitoring_inline)) y no se incluyen aquí.

### 3.10 Perspectiva exacta (opcional, `--perspectiva`)

La regla $W = 10\ \mathrm{mm} \cdot d_{\mathrm{bordes}} / p$ supone que, a lo largo del corte, las ranuras están igualmente espaciadas en la imagen. La cara superior es un plano y el corte es una recta, así que la relación exacta entre la posición $u$ en el corte (px) y la posición $X$ sobre el cordón (mm) es una homografía de la recta:

$$
X = \frac{a u + b}{c u + 1}
$$

Tiene 3 incógnitas, y las 4 ranuras, en $X = 0, 10, 20, 30$ mm, dan 4 ecuaciones; la que sobra sirve de control. Por el teorema de Tales, rectas paralelas equidistantes cortan cualquier transversal en segmentos iguales, así que esta asignación vale aunque el corte no sea perpendicular. El ancho es la diferencia de $X$ entre los dos bordes (`argos_vision/perspectiva.py`). En los 83 fotogramas cambia el ancho en unos +0.3 mm (0.6 %), menos que el ruido de la posición de las líneas, y aumenta la dispersión porque los bordes se extrapolan fuera de las ranuras. Por eso queda apagada hasta tener imágenes más nítidas o medidas con metro que digan si ese 0.6 % es real. Está disponible en `scripts/medir_ancho_estrias.py`, `scripts/medir_ancho_ia.py` y `scripts/medir_ancho_rill_garcia.py`.

## 4. El algoritmo de Kazemian et al. (2019)

En el artículo, una cámara Logitech de 720p va sujeta al extrusor, mirando de frente la cara superior de la capa a 40 cm, y una Raspberry Pi 3 procesa el video con OpenCV ([Kazemian et al., 2019](https://doi.org/10.1016/j.autcon.2019.01.022), §2). La tabla resume el algoritmo de su §3, dónde está en el código y qué valores publica el artículo.

| Paso | Qué dice el artículo | Dónde | Valor |
|---|---|---|---|
| 1 | Descartar los primeros fotogramas (transitorio y aceleración de la boquilla) y procesar solo uno de cada diez | `MonitorExtrusion.procesar` | 120; 1 de cada 10 |
| 2 | Reducir el fotograma a 640 × 480, pasar a gris y recortar la región de interés (ROI), el tramo de capa más cercano a la boquilla | `PreparadorRazonFija.preparar` | 640 × 480 |
| 3 | Suavizar con un filtro gaussiano | `medir_fotograma` | no publicado; núcleo 5 × 5 |
| 4 | Binarizar con el umbral de Otsu, invertido, para que la capa (oscura) quede en blanco | `medir_fotograma` | automático |
| 5 | Extraer los contornos | `cv2.findContours` | — |
| 6 | Descartar contornos por tamaño (área) y por forma (*extent*: área del contorno entre área de su rectángulo envolvente) | `medir_fotograma` | no publicados; área entre 3 % y 85 % de la ROI, *extent* ≥ 0.75 |
| 7 | Medir el ancho del contorno en varias filas y promediar | `medir_fotograma` | no publicado; 10 filas |
| 8 | Pasar de píxeles a pulgadas con una razón fija medida con una pieza de ancho conocido | `calibrar_razon_fija` | 63 px para 1.5 in: 42 px/in |
| 9 | Informar el promedio de los últimos 10 fotogramas válidos (unos 20 cm de capa) | `MonitorExtrusion._agregar` | 10 |
| 10 | Si 5 fotogramas procesados seguidos no tienen un contorno válido, declarar «rasgado o sin depósito» | `MonitorExtrusion._agregar` | 5 |

El artículo usa además dos reglas para el control, que aquí se calculan pero no se aplican, porque este paquete solo mide: el ancho objetivo con una tolerancia de ±10 % (estados `SOBREEXTRUSION`, `OK` y `SUBEXTRUSION`) y la regla de estabilidad, según la cual la extrusión solo se corrige si las tres últimas medidas difieren entre sí menos de 0.1 in = 2.54 mm (campo `Reporte.estable`). La ley de control proporcional del artículo (ganancia 25, ajustada a mano) se analiza en el documento de control del proyecto.

**Comprobación con la figura 5 del artículo.** La prueba `tests/test_figura_articulo.py` extrae del PDF la figura 5, que muestra tres capas de anchos distintos con su medida, y les aplica el algoritmo con la razón de 42 px/in. Mide 2.11, 1.56 y 1.42 in en modo fiel y 2.13, 1.58 y 1.43 in en modo robusto, frente a las etiquetas 2.2, 1.5 y 1.3 in del artículo. Las diferencias, de 0.06 a 0.13 in, son razonables: las etiquetas son promedios de diez fotogramas que no están en el PDF, y la figura impresa está reescalada y comprimida.

---

## 5. El modo robusto: qué añade y por qué

El modo fiel funciona en las condiciones del artículo (luz LED constante, cámara de frente, capa recta y contraste alto), pero tiene puntos débiles que el modo robusto corrige. Cada añadido se puede desactivar con un parámetro de `ParametrosKazemian`.

### 5.1 Comprobar que hay algo que segmentar

Sea $h(g)$ el histograma normalizado de los niveles de gris $g\in\{0,\dots,255\}$ de la ROI. Para un umbral $t$, las dos clases son $C_0=\{g\le t\}$ y $C_1=\{g>t\}$, con probabilidades $\omega_0(t),\omega_1(t)$, medias $\mu_0(t),\mu_1(t)$ y desviaciones $\sigma_0(t),\sigma_1(t)$. El **umbral de Otsu** es el que maximiza la varianza entre clases ([Otsu, 1979](https://doi.org/10.1109/TSMC.1979.4310076)):

$$
t^\ast=\arg\max_{t}\ \omega_0(t) \omega_1(t) (\mu_1(t)-\mu_0(t))^2 .
$$

Ese máximo siempre existe, haya cordón o no: en una imagen de la cama vacía, Otsu parte el ruido en dos y produce manchas que pueden pasar por un cordón. Por eso el modo robusto exige que las dos clases estén de verdad separadas. Mide el contraste $\mu_1-\mu_0$ y el índice de separabilidad

$$
d'=\frac{\mu_1-\mu_0}{\sqrt{(\sigma_0^2+\sigma_1^2)/2}},
$$

que es la distancia entre las medias en unidades de la dispersión de las clases. Si el contraste es menor que 20 niveles de gris o $d'<3.5$, el fotograma se descarta con el motivo `sin_contraste`.

Antes de Otsu se compensa la iluminación desigual: el brillo de la cama se estima con un cierre morfológico tan ancho como la ROI, que borra el cordón oscuro, y la imagen se divide por esa estimación. Después de Otsu, una apertura y un cierre morfológicos quitan salpicaduras, poros y brillos pequeños de la máscara.

### 5.2 Exigir la forma de un cordón

Además del área y del *extent* del artículo, el contorno elegido debe cruzar la ROI de arriba abajo (al menos el 85 % de su alto) y no tocar sus bordes laterales, porque un cordón que se sale por un lado no se puede medir. El *extent* se calcula con el rectángulo girado de área mínima en vez del rectángulo alineado con los ejes, que penaliza injustamente a un cordón inclinado. Cada descarte queda anotado con su motivo (`no_cruza_la_roi`, `toca_borde_lateral`, `forma_no_rectangular`, etc.), lo que permite diagnosticar en la máquina por qué no se mide.

### 5.3 Bordes con precisión subpíxel

En el modo fiel, el ancho de una fila es el número de píxeles blancos de la máscara, que es un entero y depende del umbral. Esto tiene dos defectos: una resolución de un píxel (0.6 mm en el artículo) y un sesgo cuando hay sombras, porque una sombra junto al cordón queda por debajo del umbral y se cuenta como cordón. En las pruebas, una sombra de intensidad 0.6 añadía 3.8 mm al ancho.

El modo robusto sitúa cada borde donde el gris cambia más deprisa al cruzar el cordón. Sea $I$ la ROI y $g=G_{\sigma_x,\sigma_y}*I$ la imagen suavizada con un núcleo gaussiano anisótropo ($\sigma_x=1$ px a través del cordón y $\sigma_y=3$ px a lo largo, porque el canto es coherente a lo largo del cordón y la textura del concreto no). Sea $e(x)=\partial g/\partial x$, calculada con el operador de Sobel, en la fila $y$. Para el borde izquierdo, donde el gris baja al entrar en el cordón, se busca el máximo de $-e$ en una ventana alrededor del borde de la máscara, y en el derecho, el de $+e$.

La justificación es la siguiente. Un borde ideal es un escalón; la óptica y el suavizado lo convolucionan con una función de dispersión simétrica, y la derivada del resultado es esa función centrada en el escalón. Su máximo está, por tanto, en la posición del borde, sea cual sea el contraste. Una sombra, en cambio, es una rampa suave con una derivada pequeña, que desplaza el cruce de cualquier umbral fijo pero no el máximo de la derivada del escalón. Donde no hay un máximo claro (la derivada no supera un mínimo proporcional al contraste), se usa como respaldo el cruce subpíxel del nivel medio entre el cordón y la cama. La diferencia entre ambos bordes se informa como `halo_px`, un diagnóstico de sombras o reflejos.

**Interpolación gaussiana del máximo.** El máximo se encuentra en un píxel entero $j$ y se afina con sus vecinos. Sean $e_{-1},e_0,e_{+1}>0$ los valores de la derivada en $j-1,j,j+1$, con $e_0$ el mayor, y $\ell_k=\ln e_k$. La posición del borde es

$$
x_{\mathrm{borde}}=j+\delta,\qquad \delta=\frac{\ell_{-1}-\ell_{+1}}{2 (\ell_{-1}-2\ell_0+\ell_{+1})},\qquad \lvert\delta\rvert\le\frac{1}{2},
$$

el vértice de la parábola que pasa por los tres puntos $(j+k,\ell_k)$. Si alguno de los tres valores no es positivo, se usa la misma fórmula con $e_k$ en lugar de $\ell_k$.

*Por qué el logaritmo.* Si la función de dispersión es gaussiana, la derivada cerca del borde es $e(x)=a\exp(-(x-x^\ast)^2/(2\sigma^2))$, con $a>0$, y entonces $\ln e(x)=\ln a-(x-x^\ast)^2/(2\sigma^2)$ es exactamente una parábola. Sustituyendo, $\ell_{-1}-\ell_{+1}=2(j-x^\ast)/\sigma^2$ y $\ell_{-1}-2\ell_0+\ell_{+1}=-1/\sigma^2$, así que $\delta=x^\ast-j$: la fórmula devuelve la posición exacta. La parábola ajustada a $e$ directamente no tiene esta propiedad y desplaza el borde hacia el centro del píxel (el sesgo llamado *pixel locking*); en las pruebas, ese sesgo llegaba a 0.2 px, y con el logaritmo queda por debajo de 0.06 px.

**Todo en coma flotante.** La imagen corregida de iluminación y la imagen suavizada se guardan con decimales. Si se redondearan a enteros de 0 a 255 antes de derivar, el redondeo movería el máximo una fracción de píxel que depende de dónde cae el borde.

**Bordes difusos.** El canto del cordón es un escalón de todo el contraste $\mu_1-\mu_0$, y la derivada de un escalón desenfocado por una gaussiana de desviación $\sigma$ tiene un máximo de $(\mu_1-\mu_0)/(\sqrt{2\pi} \sigma)$; con un desenfoque total de 4 px, todavía cerca de una décima del contraste. Por eso, si en uno de los dos lados menos de la mitad de las filas alcanzan una derivada de $0.08(\mu_1-\mu_0)$, ese borde no es el canto sino una rampa, y el fotograma se descarta (`borde_difuso`). El caso típico es una sombra tan intensa que la cama sombreada queda más oscura que el cordón: Otsu la une al cordón, el canto real desaparece y el «borde» pasa a ser el final de la sombra. En las pruebas, sin esta comprobación, el ancho salía unos 11 px mayor; con ella, el fotograma se descarta, mientras que con desenfoque de 4 px, luz muy desigual, contraste bajo o mucho ruido todas las filas pasan la prueba.

### 5.4 Corregir la inclinación

Si el cordón forma un ángulo $\theta$ con la vertical de la ROI y sus bordes son rectas, la cuerda horizontal mide $d=w/\cos\theta$, donde $w$ es el ancho real medido en perpendicular. Para corregirlo, se ajusta por mínimos cuadrados reponderados con pesos de Huber la recta $x_c(y)=a+by$ a los puntos medios $x_c=(x_{\mathrm{izq}}+x_{\mathrm{der}})/2$ de cada fila, de modo que $b=\tan\theta$, y se toma

$$
w=d\cos\theta=\frac{d}{\sqrt{1+b^2}} .
$$

Sin esta corrección, una inclinación de 15° sobrestima el ancho un 3.5 %. Si $\lvert\theta\rvert>25°$, el fotograma se descarta (`inclinacion_excesiva`), porque la ROI ya no contiene un tramo de cordón comparable.

### 5.5 Un estimador robusto del ancho

El modo robusto mide en todas las filas de la ROI, no solo en diez, y en lugar de la media usa el **M-estimador de localización de Huber** ([Huber, 1964](https://doi.org/10.1214/aoms/1177703732)). Dados los anchos por fila $d_1,\dots,d_F$, es

$$
\hat\mu=\arg\min_{\mu}\ \sum_{i=1}^{F}\rho_k\left(\frac{d_i-\mu}{s}\right),\qquad
\rho_k(u)=\begin{cases}u^2/2, & \lvert u\rvert\le k,\\ k\lvert u\rvert-k^2/2, & \lvert u\rvert>k,\end{cases}
$$

con escala $s=1.4826\cdot\mathrm{MAD}$, donde $\mathrm{MAD}$ es la mediana de $\lvert d_i-\mathrm{mediana}(d)\rvert$; el factor 1.4826 hace que $s$ estime la desviación típica si los datos son normales. Como $\rho_k$ es convexa, el mínimo existe y se calcula por mínimos cuadrados reponderados con pesos $w_i=\min\{1,k/\lvert u_i\rvert\}$. Con $k=3$, se comporta como la media cuando todas las filas son normales y deja de dar peso a las filas con una salpicadura o un poro.

### 5.6 Agregación en el tiempo

* **Media recortada.** Con cinco o más medidas válidas, la medida informada es la media de las últimas diez sin la mayor ni la menor; con tres o cuatro, su mediana.
* **Medidas imposibles.** Una medida que no es un número finito y positivo nunca entra en el promedio; el fotograma se descarta con el motivo `medida_no_finita`.
* **Regla de estabilidad.** Se evalúa siempre sobre las tres últimas medidas aceptadas, aunque el promedio use menos (con Barjuei en modo fiel, una sola).
* **Filtro de saltos.** Si una medida se aparta más del 25 % de la mediana de las recientes, se guarda sin usarla. Si la medida válida siguiente la confirma (difiere de ella menos del 12.5 % de la mediana), el cambio es real: entran las dos y se olvida la historia anterior. Si no, se desecha. Un cambio real se retrasa así un solo fotograma procesado, y un fotograma mal segmentado que haya superado todas las pruebas no contamina la medida.
* **Reinicio tras un rasgado.** Cuando el cordón reaparece después de un hueco, las medidas anteriores ya no lo describen y se olvidan.

---

## 6. Calibración de la cámara como problema de optimización (P1)

Esta es la sección que pide la primera entrega (entrega 1, problema (P1); [Zhang, 1998](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/), §3.2 y §3.3).

### 6.1 Modelo de cámara

Un punto $M_j=(X_j,Y_j,0)$ del tablero, visto en la pose $(R_i,t_i)$ de la imagen $i$, con $R_i\in SO(3)$ de columnas $r_{i1},r_{i2},r_{i3}$ y $t_i\in\mathbb{R}^3$, está en el sistema de la cámara en $P_{ij}=X_j r_{i1}+Y_j r_{i2}+t_i$. Sus coordenadas normalizadas son $(x_{ij},y_{ij})=(P_{ij,1}/P_{ij,3},P_{ij,2}/P_{ij,3})$, la distorsión radial las multiplica por $D_{ij}=1+k_1\varrho_{ij}^2+k_2\varrho_{ij}^4$, con $\varrho_{ij}^2=x_{ij}^2+y_{ij}^2$, y el píxel predicho es

$$
\hat m_{ij}=\begin{pmatrix}u_0+D_{ij}(\alpha x_{ij}+\gamma y_{ij})\\ v_0+D_{ij}\beta y_{ij}\end{pmatrix}.
$$

Los intrínsecos son $a=(\alpha,\beta,\gamma,u_0,v_0)$: las focales en píxeles, el sesgo entre los ejes y el punto principal. La distorsión es $k=(k_1,k_2)$.

### 6.2 El problema

Con $m_{ij}$ la esquina detectada en la imagen, el problema (P1) es

$$
\min_{\theta}\ F(\theta)=\sum_{i=1}^{n}\sum_{j=1}^{m}\lVert m_{ij}-\hat m_{ij}(a,k,R_i,t_i)\rVert^2,\qquad \theta=(a,k,R_1,t_1,\dots,R_n,t_n)\in\mathbb{R}^{7+12n},
$$

sujeto a

* (R1) $R_i^\top R_i=I_3$ y (R2) $\det R_i>0$, es decir, $R_i\in SO(3)$;
* (R3) $e_3^\top P_{ij}\ge z_{\min}$ para todo $i,j$: cada punto está delante de la cámara;
* (R4) $a$ en la caja $[\alpha_{\min},\alpha_{\max}]\times[\beta_{\min},\beta_{\max}]\times[-\bar\gamma,\bar\gamma]\times[0,W]\times[0,H]$;
* (R5) $k\in[-\bar k,\bar k]^2$;
* (R6) $\lVert t_i\rVert\le t_{\max}$.

Si los errores de detección son independientes y gaussianos con la misma varianza, el minimizador de $F$ es el estimador de máxima verosimilitud.

### 6.3 Punto inicial: pasos 3 a 5 de Zhang

El problema no es convexo, así que el punto inicial importa. Se obtiene como en Zhang:

1. **Esquinas** (`detectar_esquinas`): `findChessboardCornersSB` de OpenCV, con el detector clásico más `cornerSubPix` como respaldo.
2. **Homografías** (`estimar_homografia`): para cada imagen, la homografía $H_i$ del tablero a la imagen por DLT con coordenadas normalizadas ([Hartley y Zisserman, 2004](https://doi.org/10.1017/CBO9780511811685), §4.4), refinada por Levenberg–Marquardt.
3. **Intrínsecos en forma cerrada** (`intrinsecos_forma_cerrada`): cada $H_i$ da dos ecuaciones lineales en los seis elementos de la matriz simétrica $B=A^{-\top}A^{-1}$; con $n\ge3$ imágenes, $B$ es el vector singular asociado al menor valor singular, y de $B$ se despejan $a$ ([Zhang, 2000](https://doi.org/10.1109/34.888718), §3.1).
4. **Extrínsecos** (`extrinsecos_desde_homografia`): $r_1=\lambda A^{-1}h_1$, $r_2=\lambda A^{-1}h_2$, $r_3=r_1\times r_2$, $t=\lambda A^{-1}h_3$. Por el ruido, la matriz $Q=[r_1\ r_2\ r_3]$ no es exactamente una rotación; se sustituye por la rotación más cercana en norma de Frobenius, $R=U \mathrm{diag}(1,1,\det UV^\top) V^\top$, donde $Q=U\Sigma V^\top$ es su descomposición en valores singulares.
5. **Distorsión** (`distorsion_lineal`): con $a$ y las poses fijos, $\hat m$ es lineal en $(k_1,k_2)$, que se obtienen por mínimos cuadrados lineales.

### 6.4 Paso 6: Levenberg–Marquardt que respeta las restricciones

El método de Levenberg–Marquardt ([Levenberg, 1944](https://doi.org/10.1090/qam/10666); [Marquardt, 1963](https://doi.org/10.1137/0111030); [Moré, 1978](https://doi.org/10.1007/BFb0067700)) resuelve en cada iteración el sistema

$$
(J^\top J+\lambda S) \delta=-J^\top r,
$$

donde $r$ es el vector de residuos $m_{ij}-\hat m_{ij}$, $J$ su jacobiano, $\lambda>0$ el amortiguamiento y $S$ una matriz diagonal de escala. Escrito sobre $\mathbb{R}^{7+12n}$, el paso $\theta+\delta$ no respeta ninguna restricción. La implementación (`optimizacion.levenberg_marquardt`) las trata así.

**(R1) y (R2): retracción en $SO(3)$.** El paso no se suma a las rotaciones. Para cada imagen, el paso tiene tres componentes de rotación $w_i\in\mathbb{R}^3$, y la rotación se actualiza como $R_i\leftarrow\exp([w_i]_\times)R_i$, donde $[w]_\times$ es la matriz antisimétrica con $[w]_\times v=w\times v$. La exponencial se calcula con la fórmula de Rodrigues: si $\phi=\lVert w\rVert>0$,

$$
\exp([w]_\times)=I+\frac{\sin\phi}{\phi}[w]_\times+\frac{1-\cos\phi}{\phi^2}[w]_\times^2 .
$$

> **Proposición.** Si $S\in\mathbb{R}^{3\times3}$ es antisimétrica ($S^\top=-S$) y $R\in SO(3)$, entonces $\exp(S)R\in SO(3)$.
>
> *Demostración.* Como $S$ y $-S$ conmutan, $\exp(S)^\top\exp(S)=\exp(S^\top)\exp(S)=\exp(-S)\exp(S)=\exp(0)=I$. Por la fórmula de Jacobi, $\det\exp(S)=e^{\mathrm{tr} S}=e^0=1$, porque la diagonal de una matriz antisimétrica es nula. Así $\exp(S)\in SO(3)$, y como $SO(3)$ es un grupo, el producto $\exp(S)R$ también lo es. ∎

Por tanto, si $R_i^{(0)}$ es una rotación, (R1) y (R2) se cumplen en todas las iteraciones, salvo por el redondeo (en la demostración, $\max\lVert R_i^\top R_i-I\rVert=8.9\times10^{-16}$). Esta forma de moverse sobre un conjunto curvo es una **retracción** en el sentido de [Absil, Mahony y Sepulchre (2008)](https://doi.org/10.1515/9781400830244), §4.1. El jacobiano respecto a $w_i$ en $w_i=0$ es analítico: como $[w]_\times v=-[v]_\times w$, la derivada de $\exp([w]_\times)R\tilde M$ en $w=0$ es $-[R\tilde M]_\times$. El problema queda con $7+6n$ variables libres en vez de $7+12n$.

**(R4) y (R5): cotas de caja.** Los intrínsecos y la distorsión se actualizan sumando el paso, así que la cota $\ell\le a+\delta_a\le u$ es una cota sobre el paso, $\ell-a\le\delta_a\le u-a$. El subproblema con cotas se resuelve de forma aproximada por conjunto activo: se resuelve el sistema sin cotas, las variables que se salen se fijan en su cota y se repite con las restantes.

**(R3) y (R6): prueba de factibilidad.** Si el candidato viola alguna, se rechaza y se multiplica $\lambda$ por $\nu\ge2$. Esto basta para no salir nunca del conjunto factible, por el siguiente argumento. *Hipótesis:* el iterado actual cumple (R3) y (R6) con desigualdad estricta. Cuando $\lambda\to\infty$, el paso $\delta(\lambda)$ tiende a cero, porque $\lVert\delta(\lambda)\rVert\le\lVert J^\top r\rVert/(\lambda\min_k S_{kk})$; la retracción es continua y vale el iterado actual en $\delta=0$; y las funciones de (R3) y (R6) son continuas. Una desigualdad estricta se conserva en un entorno, así que existe $\bar\lambda$ tal que para todo $\lambda\ge\bar\lambda$ el candidato es factible, y como $\lambda$ crece geométricamente con cada rechazo, ese valor se alcanza en un número finito de rechazos.

**Detalles del método.** $S$ es la diagonal de $J^\top J$, tomada como el máximo de todas las anteriores (Moré, 1978). Un paso se acepta si el cociente de ganancia, el descenso real de $F$ entre el descenso que predice el modelo cuadrático, es positivo; entonces $\lambda\leftarrow\lambda\max\{1/3,1-(2\rho-1)^3\}$, que es la regla de Nielsen ([Madsen, Nielsen y Tingleff, 2004](https://www2.imm.dtu.dk/pubdb/pubs/3215-full.html), §3.2). El método se detiene cuando el gradiente proyectado (sin las componentes que empujan contra una cota activa) es despreciable o cuando el descenso que predice el modelo es menor que $10^{-12}F$.

**Pérdida robusta.** Si alguna esquina está mal detectada, la hipótesis gaussiana falla y el cuadrado le da demasiado peso. Con `perdida="huber"`, cada punto contribuye $\rho_c(s_{ij})$, con $s_{ij}=\lVert m_{ij}-\hat m_{ij}\rVert$, $\rho_c(s)=s^2$ si $s\le c$ y $2cs-c^2$ si $s>c$; se minimiza por mínimos cuadrados reponderados con pesos $\min\{1,c/s_{ij}\}$. En una prueba en la que el 4 % de las esquinas se desplazan 15 px, la solución por mínimos cuadrados se aleja más de 10 px de la obtenida sin esos datos atípicos (en las focales o el punto principal), y la de Huber, menos de 4 px.

**Imágenes malas.** Tras un primer ajuste, se descartan las imágenes cuyo RMS supera $\max\{3\cdot\mathrm{mediana},1\}$ px, siempre que queden al menos tres, y se vuelve a ajustar.

### 6.5 Incertidumbre y diagnóstico

*Hipótesis:* el modelo es correcto, los errores de detección son independientes con distribución $\mathcal N(0,\sigma^2 I_2)$ y $J$ tiene rango completo en la solución $\hat\theta$. Entonces, a primer orden, la covarianza del estimador es

$$
\mathrm{Cov}(\hat\theta)\approx\hat\sigma^2(J^\top J)^{-1},\qquad \hat\sigma^2=\frac{F(\hat\theta)}{N-p},
$$

donde $N=2nm$ es el número de residuos y $p=7+6n$ el de parámetros libres. El error estándar de cada parámetro es la raíz del elemento diagonal correspondiente. `ResultadoCalibracion.resumen()` lo muestra junto con el estado de cada restricción y estos avisos: orientaciones del tablero que difieren menos de 10° (con ellas $B$ queda mal determinada), poca cobertura de la imagen, $k_2$ no significativo, focal mal determinada, número de condición de $J^\top J$ mayor que $10^7$ o RMS mayor que 1 px.

Algunos de esos avisos invalidan la calibración: orientaciones demasiado parecidas, focal mal determinada, problema mal condicionado, RMS alto, forma cerrada de Zhang fallida o convergencia no confirmada. Si aparece alguno, `ResultadoCalibracion.fiable` es falso, se guarda así en el archivo, `calibrar_camara.py` termina con el código de salida 2 y `cargar_camara` vuelve a avisar al cargarla. Los demás (poca cobertura, $k_2$ no significativo) son advertencias que no impiden usarla.

### 6.6 Comprobación independiente: (P1) literal con SLSQP

`p1_literal.resolver_p1_literal` escribe el problema exactamente como en la entrega: las rotaciones como nueve números libres, (R1) como seis igualdades por imagen, (R2) como desigualdad con el gradiente del determinante (la matriz de cofactores), (R3) y (R6) como desigualdades, y (R4) y (R5) como cotas. Lo resuelve con SLSQP, un método de programación cuadrática secuencial ([Kraft, 1988](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html); [Nocedal y Wright, 2006](https://doi.org/10.1007/978-0-387-40065-5), cap. 18), con gradientes analíticos. Con 12 imágenes de 54 esquinas son 151 variables, 72 igualdades y 672 desigualdades. Llega al mismo óptimo, $F=3.474697$, que Levenberg–Marquardt, pero en 98 iteraciones y unos 3 s frente a 10 iteraciones y 0.07 s. Que dos métodos tan distintos coincidan es una buena señal de que ambos están bien implementados, y la diferencia de coste muestra por qué conviene tratar (R1) y (R2) con la retracción.

---

## 7. Del píxel al milímetro: rectificación

El algoritmo de Kazemian supone que la cámara mira el cordón de frente y que un píxel mide lo mismo en toda la ROI. En el Reto 4 la cámara está inclinada, así que un píxel cercano mide menos milímetros que uno lejano y la razón fija no sirve. La solución es transformar la imagen en una vista cenital del plano del cordón, en la que cada píxel mide lo mismo, y aplicar ahí el algoritmo.

### 7.1 El plano del cordón

La foto del tablero apoyado sobre la cama da su pose $(R,t)$ respecto a la cámara (`estimar_pose`: Levenberg–Marquardt sobre los seis parámetros de la pose, con los intrínsecos fijos). La cara superior de la capa $c$ está a una altura $h=c h_{\mathrm{capa}}$ sobre la cama, y en el sistema del tablero es el plano $Z=s h$, donde $s=\pm1$ es el signo que lo acerca a la cámara (el de la coordenada $Z$ del centro óptico $C=-R^\top t$). Un punto $(X,Y)$ de ese plano está, en el sistema de la cámara, en

$$
P=X r_1+Y r_2+s h r_3+t=G\begin{pmatrix}X\\ Y\\ 1\end{pmatrix},\qquad G=\begin{pmatrix}r_1 & r_2 & s h r_3+t\end{pmatrix}.
$$

Sin distorsión, la aplicación del plano a la imagen es la homografía $H=AG$ ([Hartley y Zisserman, 2004](https://doi.org/10.1017/CBO9780511811685), §8.1). Con distorsión ya no es una homografía, pero sigue siendo una función explícita: $P$, luego coordenadas normalizadas, distorsión y píxeles.

### 7.2 Un solo mapa de rectificación

En todo el paquete, el píxel $j$ ocupa el intervalo $[j-1/2,j+1/2]$, de modo que su centro está en la coordenada entera $j$. El píxel $(j,i)$ de la vista rectificada, con $\Delta$ milímetros por píxel, cubre el cuadrado $[j\Delta,(j+1)\Delta]\times[i\Delta,(i+1)\Delta]$ de la ventana y corresponde al punto del plano $O+(j+1/2)\Delta e_x+(i+1/2)\Delta e_y$, su centro, donde $O$ es la esquina de la ventana, $e_x$ la dirección transversal al cordón y $e_y$ la del cordón. Aplicando a ese punto el modelo completo de la cámara se obtiene el píxel de la imagen original que le corresponde. Como la cámara viaja con el cabezal, $G$ solo cambia con la capa, y la tabla de correspondencias se calcula una vez; rectificar cada fotograma es después una sola interpolación bilineal (`cv2.remap`), que deshace a la vez la distorsión y la perspectiva. Por defecto, $\Delta$ es el tamaño del píxel de la cámara en el centro de la ventana, para no inventar ni perder resolución. El rectificador comprueba que la ventana está delante de la cámara, dentro de la imagen y dentro de la región donde el modelo de distorsión es invertible.

### 7.3 La pared lateral visible

En una vista oblicua, la cámara ve, además de la cara superior del cordón, la pared lateral que da hacia ella. Esa pared es tan oscura como el cordón y, proyectada sobre el plano de la cara superior, lo ensancha. Sea $x_c$ la posición transversal del pie de la cámara (el punto del plano bajo el centro óptico), $h_c$ la altura de la cámara sobre la cara superior y $h_p$ la altura de la pared visible. Supóngase que la cámara está a la izquierda del cordón, $x_c<x_{\mathrm{izq}}$. El pie de la pared, en $(x_{\mathrm{izq}},-h_p)$, se proyecta desde la cámara sobre el plano de la cara superior en

$$
x'=x_c+(x_{\mathrm{izq}}-x_c)\frac{h_c}{h_c+h_p},
$$

por semejanza de triángulos. El borde que se ve es $x'<x_{\mathrm{izq}}$, y despejando,

$$
x_{\mathrm{izq}}=x'+(x'-x_c) \frac{h_p}{h_c}.
$$

El borde derecho es simétrico. En una prueba con la cámara inclinada 35° hacia un lado del cordón y una pared de 25 mm, sin esta corrección el ancho salía 16 mm mayor que el verdadero, y con ella, 0.01 mm. La corrección necesita la altura de la pared, que en la práctica es la altura de capa; se activa con `altura_pared_mm`.

---

## 8. El algoritmo de Barjuei et al. (2022)

En el artículo, una cámara industrial monocroma (Basler acA720, con objetivo Fujinon HF16HA-1S) va en el extremo del brazo de un robot, junto al cabezal, y mira el cordón desde arriba; en sus imágenes el cordón se ve claro sobre un fondo oscuro. El programa de visión, escrito en LabVIEW, corre a 10 Hz en un controlador CompactRIO ([Barjuei et al., 2022](https://doi.org/10.1016/j.aime.2022.100094), §2.1 y §3.3, fig. 3). La medida alimenta un controlador proporcional-integral (PI): cada 0.2 s calcula una nueva velocidad de avance del robot como la suma de un término proporcional al error de ancho (la diferencia entre el ancho deseado y el medido) y otro proporcional a la integral de ese error en el tiempo, con $K_p=0.75$ s⁻¹, $K_i=0.6$ s⁻² y la velocidad limitada entre 60 y 150 mm/s (§4.3). Ese lazo no se implementa aquí, porque este paquete solo mide; el control se analiza en el documento de control del proyecto.

### 8.1 Los pasos del artículo

| Paso | Qué dice el artículo | Dónde | Valor |
|---|---|---|---|
| 1 | Cámara monocroma sobre el cordón; cordón claro sobre fondo oscuro (fig. 3) | `ParametrosBarjuei.polaridad` | `"claro"` en modo fiel |
| 2 | Un algoritmo de detección de bordes «developed in LabVIEW» localiza los dos bordes dentro de una ROI rectangular (§2.1.1) | `_medir_fiel` | operador no publicado; ver abajo |
| 3 | $A_i$ y $B_i$ son el principio y el final del borde $i$ dentro de la ROI (fig. 4) | `_extremos` | — |
| 4 | Puntos medios $m_i=(A_i+B_i)/2$ (ecs. 1 y 2) | `_extremos` | — |
| 5 | Ancho $s_{lw}=\lVert m_2-m_1\rVert$ (ec. 3) | `_medir_fiel` | — |
| 6 | De píxeles a milímetros con una razón fija obtenida con la calibración de Zhang; vale solo mientras la distancia entre la cámara y la capa no cambie (§2.1.2 y §4.3.1) | `RAZON_BARJUEI_MM_POR_PX` | 0.126582 mm/px |
| 7 | Una medida cada 0.1 s; el artículo no menciona ningún filtrado temporal (§3.3) | `MonitorExtrusion` con `n_promedio=1` | 10 Hz |

**Cómo se interpretó el detector de LabVIEW.** El artículo no nombra el operador de bordes; en particular, no dice que sea el de Canny, como suponía una nota previa del documento de visión del proyecto. Las herramientas de bordes de la biblioteca de visión de LabVIEW (NI Vision, por ejemplo [IMAQ Rake 3](https://www.ni.com/docs/en-US/bundle/ni-vision-labview-api-ref/page/imaqvision/imaq_rake_3.html) o [IMAQ Find Edge](https://www.ni.com/docs/en-US/bundle/ni-vision-labview-api-ref/page/imaqvision/imaq_find_edge.html)) buscan bordes a lo largo de **líneas de búsqueda** paralelas dentro de un rectángulo. En cada línea promedian unos píxeles en perpendicular (parámetro *width*, 3 por defecto), calculan la fuerza del borde con un núcleo (*kernel size*, 3 por defecto), descartan los bordes más débiles que un mínimo (*minimum edge strength*, 10 por defecto) y devuelven el primer borde con la polaridad pedida (de oscuro a claro o al revés). El modo `fiel` reproduce ese esquema, que es la lectura más probable del artículo, en cuatro pasos.

*Líneas de búsqueda.* Hay una línea horizontal cada 2 filas de la ROI, y su perfil $p$ es el promedio de 3 filas.

*Fuerza del borde.* En la columna $x$ es la pendiente de la recta de mínimos cuadrados ajustada a $p$ en la ventana $x-h,\dots,x+h$ de $2h+1$ píxeles, es decir, el filtro de Savitzky–Golay de orden 1 ([Savitzky y Golay, 1964](https://doi.org/10.1021/ac60214a047)):

$$
e(x)=\frac{\sum_{k=-h}^{h}k p(x+k)}{\sum_{k=-h}^{h}k^2}.
$$

Con $h=1$ es la diferencia central $(p(x+1)-p(x-1))/2$. La documentación de NI no da la fórmula de su núcleo, y esta es la derivada más sencilla de ese tamaño. Para un cordón oscuro se cambia el signo de $e$.

*Primer borde.* El borde izquierdo de cada línea se busca recorriéndola de izquierda a derecha: es el máximo del primer tramo de columnas con $e\ge10$ niveles de gris por píxel, afinado con la interpolación gaussiana de §5.3. El derecho se busca igual, de derecha a izquierda y con $-e$.

*Extremos y ancho.* Con los puntos de cada borde se toman los extremos $A_i$ (la primera línea con borde) y $B_i$ (la última), sus puntos medios y la ecuación (3). Si $m_2$ no queda a la derecha de $m_1$, el fotograma se descarta (`bordes_cruzados`, lo habitual con la polaridad equivocada).

### 8.2 Qué mide de verdad la ecuación (3)

**Proposición (la ecuación 3 nunca subestima).** Sean $\ell_L=\{X\in\mathbb{R}^2:\langle n,X\rangle=c-w/2\}$ y $\ell_R=\{X\in\mathbb{R}^2:\langle n,X\rangle=c+w/2\}$ dos rectas paralelas, con $n\in\mathbb{R}^2$, $\lVert n\rVert=1$, $c\in\mathbb{R}$ y $w>0$, de modo que la distancia entre ellas es $w$. Si $A_1,B_1\in\ell_L$ y $A_2,B_2\in\ell_R$, entonces $s_{lw}=\lVert m_2-m_1\rVert\ge w$, con igualdad si y solo si $m_2-m_1$ es perpendicular a las dos rectas.

*Demostración.* Una recta es un conjunto afín, así que contiene el punto medio de dos de sus puntos: $m_1\in\ell_L$ y $m_2\in\ell_R$. Entonces $\langle n,m_2-m_1\rangle=(c+w/2)-(c-w/2)=w$. Por la **desigualdad de Cauchy–Schwarz**, $w=\langle n,m_2-m_1\rangle\le\lVert n\rVert \lVert m_2-m_1\rVert=s_{lw}$, y la igualdad se da si y solo si $m_2-m_1$ es múltiplo de $n$, es decir, perpendicular a las rectas. ∎

La proposición explica los dos sesgos del capítulo 2, §3.2, del documento de visión del proyecto:

* **Cordón inclinado.** Si el cordón forma un ángulo $\theta$ con las columnas de la ROI y los dos bordes se detectan en las mismas filas, $m_2-m_1$ es horizontal y $s_{lw}=w/\cos\theta$. Con $\theta=10°$ el error es del 1.5 %, y con $15°$, del 3.5 %; en las pruebas, el exceso de la ecuación (3) coincide con $w/\cos\theta-w$ con una diferencia de menos de 0.05 px de media.
* **Bordes detectados en tramos distintos.** Si el cordón es vertical pero un borde se detecta en menos filas que el otro (por un hueco, una sombra o una salpicadura que tapa un tramo), los puntos medios quedan a alturas distintas, separadas $d$, y $s_{lw}=\sqrt{w^2+d^2}$.

Además, la ecuación (3) usa solo cuatro puntos. Si uno de los extremos, por ejemplo $A_1$, cae sobre una salpicadura desplazada $\varepsilon$ del borde, $m_1$ se desplaza $\varepsilon/2$ y el ancho puede cambiar hasta $\varepsilon/2$, por muchas líneas de búsqueda buenas que haya. En la demostración (§9.3), con salpicaduras sobre la cama, el modo fiel llega por esto a errores de 28 mm: en los fotogramas peores, la primera y la última línea de búsqueda encuentran su «primer borde» en una salpicadura oscura a la izquierda del cordón.

### 8.3 El modo robusto: ajuste de dos rectas paralelas

El modo robusto conserva la idea del artículo (bordes a lo largo de líneas de búsqueda y ancho como distancia entre bordes) y cambia dos cosas: cómo se encuentran los puntos de borde y cómo se pasa de los puntos al ancho. Lo segundo es el problema de programación no lineal del capítulo 4, §3, del documento de visión del proyecto.

**Puntos de borde.**

1. *Iluminación y contraste*, como en §5.1: se corrige la luz desigual (en coma flotante) y se exige un contraste de al menos 20 niveles de gris y una separabilidad $d'\ge3$ entre las clases de Otsu, que aquí solo sirven de diagnóstico.
2. *Fuerza del borde*: $E=\pm\partial g/\partial x$, la derivada de Sobel de la imagen suavizada con la gaussiana anisótropa de §5.3 ($\sigma_x=1$ px, $\sigma_y=3$ px), con el signo de la polaridad. El umbral es $\tau=\max\{3, 0.08(\mu_1-\mu_0)\}$ niveles de gris por píxel, proporcional al contraste; como en la prueba de bordes difusos de §5.3, deja fuera las rampas de una sombra más oscura que el cordón, y entonces el fotograma se descarta por falta de bordes en vez de medir la sombra.
3. *Localización aproximada por bandas*: la ROI se divide en entre 3 y 8 bandas horizontales, según su alto. En cada banda se promedia $E$ por columnas y se elige el par formado por un máximo local de $E$ (borde izquierdo) y uno de $-E$ (borde derecho) con una separación plausible que maximiza la menor de las dos fuerzas. Promediar a lo largo del cordón refuerza el canto, que se repite fila tras fila, y diluye una salpicadura, que ocupa pocas filas. Se exige un par en al menos el 60 % de las bandas, se descartan las bandas cuyo ancho se aparta de la mediana más de un 25 %, y por las posiciones de las demás se ajusta en cada lado una recta $x=a+by$ con pesos de Huber.
4. *Borde fino de cada fila*: el máximo de $\pm E$ a menos de $r=\max\{3, 0.15\hat w\}$ px de la recta predicha, donde $\hat w$ es el ancho aproximado, aceptado solo si es un máximo local y supera $\tau$, y afinado con la interpolación gaussiana.
5. *Comprobaciones*: debe haber borde en al menos el 85 % de las filas en cada lado, y ningún borde puede quedar a menos de 2 px de los lados de la ROI. Si un hueco deja ver solo parte del cordón, el fotograma se descarta (`no_cruza_la_roi`) en vez de medir lo que queda. En la vista oblicua, a cada punto se le aplica la corrección de pared de §7.3.

**El problema.** Sean $X_j\in\mathbb{R}^2$, para $j\in J_L$, los puntos del borde izquierdo y, para $j\in J_R$, los del derecho, en píxeles de la ROI. Las variables son $\theta=(n,c,w)\in\mathbb{R}^2\times\mathbb{R}\times\mathbb{R}$: la normal común a los dos bordes, la posición del eje del cordón y el ancho. El borde izquierdo es la recta $\langle n,X\rangle=c-w/2$ y el derecho, $\langle n,X\rangle=c+w/2$. Con una escala $s>0$, los residuos son

$$
u_j(\theta)=\frac{\langle n,X_j\rangle-c+w/2}{s}\quad(j\in J_L),\qquad u_j(\theta)=\frac{\langle n,X_j\rangle-c-w/2}{s}\quad(j\in J_R),
$$

y el problema es

$$
\min_{\theta}\ f(\theta)=\sum_{j\in J_L\cup J_R}\rho_\delta(u_j(\theta))\quad\text{sujeto a}\quad \lVert n\rVert^2=1,\qquad \rho_\delta(u)=\delta^2\left(\sqrt{1+(u/\delta)^2}-1\right).
$$

$\rho_\delta$ es la pérdida **pseudo-Huber** ([Charbonnier et al., 1997](https://doi.org/10.1109/83.551699)): se parece a $u^2/2$ cuando $\lvert u\rvert$ es pequeño frente a $\delta$ y crece como $\delta\lvert u\rvert$ cuando es grande, de modo que un borde espurio pesa poco; además es de clase $C^\infty$ y convexa. Gracias a la restricción $\lVert n\rVert=1$, $w$ es la distancia perpendicular entre los bordes, sea cual sea la inclinación del cordón y la altura a la que se detecte cada uno: los dos sesgos de §8.2 desaparecen. Se usa $\delta=1.5$, y la escala $s=1.4826\cdot\mathrm{MAD}$ de los residuos, como en §5.5.

Respecto al capítulo 4 hay una diferencia: allí el residuo se mide en la imagen original, y aquí en la vista cenital o rectificada, que es una semejanza del plano del cordón. Es el caso de su §4.4, en el que $f$ es convexa en $\theta$ y la única fuente de no convexidad es la igualdad $\lVert n\rVert=1$. Las desigualdades del capítulo 4 se tratan como comprobaciones después del ajuste: el rango del ancho ($g_1$ y $g_2$) con `ancho_min_mm` y `ancho_max_mm`; la alineación con la trayectoria ($g_3$) exigiendo una inclinación de menos de 25° respecto al eje de la ROI, que se orienta a lo largo de la trayectoria; y la posición del eje ($g_4$ y $g_5$) con la propia ROI y su margen lateral. Si el óptimo sin desigualdades viola alguna, el fotograma se descarta en lugar de informar el ancho en la cota, porque un multiplicador positivo significaría que los datos empujan el ancho fuera de lo físicamente posible, señal de un borde mal detectado (capítulo 4, §4.3).

**Paso 1: mínimos cuadrados ponderados, con solución exacta.** Con pesos fijos $\omega_j>0$, el problema

$$
\min_{\theta}\ \sum_{j}\omega_j u_j(\theta)^2\quad\text{sujeto a}\quad\lVert n\rVert=1
$$

se resuelve de forma exacta y global (capítulo 4, proposición 4, aquí con pesos). Para $n$ fijo, el cambio de variables $a_L=c-w/2$, $a_R=c+w/2$ es biyectivo y separa el objetivo en dos problemas de mínimos cuadrados en una variable, cuya solución es la media ponderada: $a_L=\langle n,\bar X_L\rangle$ y $a_R=\langle n,\bar X_R\rangle$, con $\bar X_L=\sum_{j\in J_L}\omega_jX_j/\sum_{j\in J_L}\omega_j$ y $\bar X_R$ definido igual. Sustituyendo, el objetivo que queda es $n^\top S n/s^2$, con

$$
S=\sum_{j\in J_L}\omega_j(X_j-\bar X_L)(X_j-\bar X_L)^\top+\sum_{j\in J_R}\omega_j(X_j-\bar X_R)(X_j-\bar X_R)^\top ,
$$

una matriz de $2\times2$ simétrica y semidefinida positiva.

**Teorema de Rayleigh–Ritz** ([Horn y Johnson, 2012](https://doi.org/10.1017/CBO9781139020411), teorema 4.2.2). Si $S\in\mathbb{R}^{p\times p}$ es simétrica, con valores propios $\lambda_1\le\dots\le\lambda_p$, entonces $\min_{\lVert n\rVert=1}n^\top Sn=\lambda_1$, y el mínimo se alcanza exactamente en los vectores propios unitarios asociados a $\lambda_1$.

Por tanto, $n$ es el vector propio unitario de $S$ del menor valor propio, con el signo que hace $w=\langle n,\bar X_R-\bar X_L\rangle>0$ (cambiar $n$ por $-n$, $c$ por $-c$ y $w$ por $-w$ describe las mismas rectas), y $c=\langle n,\bar X_L+\bar X_R\rangle/2$. El cociente $\lambda_1/\lambda_2$ indica lo bien determinada que está la orientación: si se acerca a 1, los puntos no definen ninguna dirección (por ejemplo, con una ROI muy corta), y el fotograma se descarta cuando supera 0.05 (`orientacion_indeterminada`).

**Paso 2: mínimos cuadrados reponderados.** Se escribe $\rho_\delta(u)=\varphi(u^2)$, con $\varphi(t)=\delta^2(\sqrt{1+t/\delta^2}-1)$ para $t\ge0$, cuya derivada es

$$
\varphi'(t)=\frac{1}{2\sqrt{1+t/\delta^2}} .
$$

Partiendo del ajuste con todos los pesos iguales a 1, en cada iteración $k$ se calculan los pesos $\omega_j^k=\varphi'(u_j(\theta^k)^2)$ y $\theta^{k+1}$ es la solución exacta del paso 1 con ellos ([Holland y Welsch, 1977](https://doi.org/10.1080/03610927708827533)). El código usa el doble de estos pesos, lo que no cambia el minimizador.

**Proposición (el costo nunca aumenta).** Con la escala $s$ fija, la sucesión $f(\theta^k)$ es no creciente y converge.

*Demostración.* $\varphi$ es diferenciable y cóncava en $[0,\infty)$, porque $\varphi''(t)=-\frac{1}{4\delta^2}(1+t/\delta^2)^{-3/2}<0$. Una función cóncava y diferenciable queda por debajo de sus rectas tangentes: $\varphi(t)\le\varphi(t_0)+\varphi'(t_0)(t-t_0)$ para todo $t,t_0\ge0$. Tomando $t=u_j(\theta)^2$ y $t_0=u_j(\theta^k)^2$ y sumando en $j$, la función

$$
Q(\theta\mid\theta^k)=\sum_j\left[\rho_\delta(u_j(\theta^k))+\omega_j^k\left(u_j(\theta)^2-u_j(\theta^k)^2\right)\right]
$$

cumple $Q(\theta\mid\theta^k)\ge f(\theta)$ para todo $\theta$ y $Q(\theta^k\mid\theta^k)=f(\theta^k)$. Salvo términos constantes, minimizar $Q(\cdot\mid\theta^k)$ con $\lVert n\rVert=1$ es el problema del paso 1, y $\theta^{k+1}$ es su minimizador global. Así,

$$
f(\theta^{k+1})\le Q(\theta^{k+1}\mid\theta^k)\le Q(\theta^k\mid\theta^k)=f(\theta^k).
$$

La sucesión $f(\theta^k)$ es no creciente y está acotada inferiormente por 0, y toda sucesión monótona y acotada de números reales converge. ∎

Este esquema es un algoritmo de **mayorización–minimización** ([Hunter y Lange, 2004](https://doi.org/10.1198/0003130042836)): en cada paso se minimiza una función que queda por encima de $f$ y la toca en el iterado actual. La proposición garantiza que el costo baja, no que los iterados lleguen a un minimizador global de $f$. En la práctica, el punto de partida es el ajuste por mínimos cuadrados, que sin datos atípicos ya es casi el óptimo y que no tiene mínimos locales espurios (capítulo 4, §4.4), y el método se detiene en 6 a 11 iteraciones. La escala se estima de nuevo al comenzar una segunda etapa, con los residuos de la primera, y queda fija durante ella.

**Comprobaciones finales y resultado.** Además del condicionamiento, la inclinación y el rango, se exige $w>0$ y, si se pide con `rugosidad_max_rel`, que la desviación entre filas del ancho perpendicular no supere una fracción del ancho. `MedidaBarjuei` devuelve el ancho en milímetros, los puntos de borde, las rectas $(n,c,w)$, la escala de los residuos (`sigma_px`), la inclinación, la fracción de filas con borde, el historial del costo y, para comparar, la ecuación (3) sobre los mismos puntos. En el tiempo, `MonitorExtrusion` agrega las medidas como en §5.6; en el modo fiel no hay filtrado (una medida por informe, sin filtro de saltos), como en el artículo.

**Pruebas.** `tests/test_barjuei.py` comprueba, entre otras cosas, que el paso 1 cumple la condición de primer orden $Sn=\lambda_1n$ del teorema de Rayleigh–Ritz, que el costo no aumenta nunca, que con un 8 % de puntos atípicos el ajuste robusto se equivoca menos de 0.15 px mientras que los mínimos cuadrados se desvían más de 0.5 px, que el error subpíxel es menor de 0.06 px, que con inclinación la ecuación (3) da $w/\cos\theta$ (con un error menor de 0.3 px) mientras que el ajuste da $w$, y que una salpicadura en un extremo engaña a la ecuación (3) en más de 5 px sin mover el ajuste robusto más de 0.15 px.

---

## 9. Resultados con imágenes sintéticas

### 9.1 Por qué imágenes sintéticas

Para saber si un algoritmo de medida funciona hay que compararlo con el valor verdadero, y en una foto real el ancho verdadero no se conoce con precisión submilimétrica. `sintetico.py` genera imágenes con una cámara cuyo modelo es exactamente el de §6.1. Cada píxel se calcula trazando el rayo de la cámara hasta el plano, con supermuestreo. Los cordones tienen bordes rugosos con correlación espacial, textura, brillos, sombra, salpicaduras, luz desigual, un foco de luz, desenfoque, ruido y huecos. El ancho verdadero de cada fotograma se calcula sobre el mismo tramo que ve la cámara.

La secuencia de la demostración imita la del artículo: el cordón pasa de 46 mm (sobreextrusión) a 38.1 mm (objetivo) y a 32 mm (subextrusión), tiene un hueco entre 1300 y 1600 mm y vuelve a 38.1 mm. Son 97 fotogramas procesados.

### 9.2 Calibración (12 imágenes simuladas de un tablero de 9 × 6 esquinas)

| Parámetro | Verdadero | Estimado ± error estándar | OpenCV | (P1) literal |
|---|---|---|---|---|
| α (px) | 992.000 | 991.675 ± 0.366 | 991.713 | 991.675 |
| β (px) | 989.000 | 988.701 ± 0.372 | 988.740 | 988.701 |
| γ (px) | 0 | −0.062 ± 0.061 | 0 (fijo) | −0.062 |
| u0 (px) | 487.000 | 486.946 ± 0.207 | 486.980 | 486.946 |
| v0 (px) | 352.000 | 352.424 ± 0.281 | 352.416 | 352.424 |
| k1 | −0.1200 | −0.1202 ± 0.0008 | −0.1202 | −0.1202 |
| k2 | 0.0500 | 0.0540 ± 0.0038 | 0.0541 | 0.0540 |
| RMS (px) | | 0.0732 | 0.0733 | 0.0732 |

Todas las diferencias con el valor verdadero son del orden de uno o dos errores estándar, como debe ser si los errores estándar están bien calculados. La pose de la cama se recupera con un error de 0.06° en orientación y 0.28 mm en posición.

### 9.3 Ancho del cordón

La demostración mide la misma secuencia en tres escenarios. Los dos primeros tienen cordón oscuro sobre cama clara, con sombra, salpicaduras, brillos y luz desigual: una cámara cenital con razón fija, como en los dos artículos, y la cámara oblicua del cabezal (40°), calibrada y rectificada, como en el Reto 4. El tercero reproduce las condiciones de Barjuei: cordón claro sobre fondo oscuro limpio y luz uniforme.

| Escenario | Algoritmo y modo | Sesgo (mm) | Desviación (mm) | Máx. error (mm) | Medidas falsas | Hueco detectado | ms por fotograma |
|---|---|---|---|---|---|---|---|
| Cenital, razón fija | Kazemian, fiel | −0.09 | 0.16 | 0.55 | 17 | no | 2.5 |
| Cenital, razón fija | Kazemian, robusto | −0.04 | 0.07 | 0.24 | 0 | sí | 6.0 |
| Cenital, razón fija | Barjuei, fiel | +3.51 | 7.17 | 28.08 | 18 | no | 3.1 |
| Cenital, razón fija | Barjuei, robusto | −0.05 | 0.11 | 0.33 | 0 | sí | 7.9 |
| Oblicua 40°, calibrada | Kazemian, robusto | +0.05 | 0.03 | 0.14 | 0 | sí | 6.0 |
| Oblicua 40°, calibrada | Barjuei, robusto | +0.05 | 0.07 | 0.23 | 0 | sí | 7.7 |
| Oblicua 40°, razón fija | Kazemian, robusto | +0.09 | 0.10 | 0.39 | 0 | sí | 6.2 |
| Cordón claro, razón fija | Barjuei, fiel | −0.14 | 0.80 | 2.57 | 8 | sí | 3.5 |
| Cordón claro, razón fija | Barjuei, robusto | −0.09 | 0.10 | 0.37 | 0 | sí | 8.4 |
| Cordón claro, razón fija | Kazemian, robusto | −0.09 | 0.06 | 0.29 | 0 | sí | 5.9 |

El error se calcula sobre los 77 fotogramas en los que el cordón cruza la ROI completo, y ningún algoritmo pierde ninguno de ellos. Una medida falsa es un fotograma al que le falta más de la cuarta parte del cordón y que el algoritmo da por válido.

* **Modos fieles.** El de Kazemian mide bien el cordón completo, pero acepta 17 fotogramas durante el hueco y por eso no llega a declarar el rasgado. El de Barjuei, con salpicaduras sobre la cama, se equivoca hasta 28 mm por el mecanismo de §8.2, y también acepta medidas durante el hueco, porque la ecuación (3) solo mira los extremos. En sus propias condiciones (cordón claro, fondo limpio) funciona, pero con una desviación de 0.80 mm, unas ocho veces la del modo robusto, porque cada medida depende de cuatro puntos de borde rugoso.
* **Modos robustos.** Ninguno acepta una medida falsa, todos detectan el hueco y todos tienen sesgos de menos de 0.1 mm. Con la cámara oblicua calibrada, la secuencia de estados es la esperada con los dos algoritmos: `SOBREEXTRUSION`, `OK`, `SUBEXTRUSION`, `RASGADO_O_SIN_DEPOSITO` y `OK`.

La figura [`ejemplos/secuencia_demo.png`](ejemplos/secuencia_demo.png) muestra las series completas, y los mosaicos `ejemplos/fotogramas_*.jpg`, fotogramas con los bordes detectados.

### 9.4 Condiciones difíciles

Cada condición se aplica sola (salvo la última) a 18 fotogramas en vista cenital: dos semillas, cordones de 30, 38.1 y 46 mm y tres posiciones a lo largo de cada uno. La tabla da el sesgo medio del ancho en mm, con la desviación típica entre paréntesis cuando no es pequeña. La columna «Kazemian, por umbral» es el modo robusto con los bordes en el cruce del umbral, con precisión subpíxel, en vez de en el máximo de la derivada.

| Condición | Kazemian, por umbral | Kazemian, robusto | Barjuei, fiel | Barjuei, robusto |
|---|---|---|---|---|
| Sin perturbaciones | −0.04 | −0.04 | −0.06 (0.39) | −0.03 |
| Sombra de intensidad 0.3 | +0.54 | +0.00 | −0.03 (0.39) | +0.01 |
| Sombra de intensidad 0.6 | +3.73 | +0.23 | +0.10 (0.39) | +0.19; solo 8 de 18 válidos |
| Salpicaduras, 6 veces lo normal | +0.02 | −0.03 | +6.61 (8.22) | −0.02 |
| Inclinación de 10° | −0.03 | −0.03 | +0.54 (0.40) | −0.02 |
| Bordes rugosos (1.5 mm) | −0.05 | −0.05 | +0.11 (1.46) | +0.01 (0.21) |
| Todas las perturbaciones a la vez | +0.31 | +0.02 | +6.25 (7.29) | +0.03 (0.12) |

Con luz desigual, foco de luz, brillos, ruido, desenfoque, contraste bajo o textura intensa, los dos modos robustos se mantuvieron con sesgos de menos de 0.1 mm y todos los fotogramas válidos. Tres observaciones:

* La sombra es lo que más daño hace al umbral (casi 4 mm), y el borde por gradiente lo reduce a 0.2 mm. Con la sombra de 0.6, el modo robusto de Barjuei descarta 10 de los 18 fotogramas porque en ellos el borde junto a la sombra no supera el umbral de fuerza (§8.3), en lugar de medirlos peor.
* El modo fiel de Barjuei confirma §8.2: sobreestima con la inclinación (+0.54 mm a 10°, +1.39 mm a 15°), y las salpicaduras lo desvían hasta 26 mm.
* Con bordes muy rugosos, el ajuste robusto de rectas da menos peso a las protuberancias más salientes, así que su medida se aparta algo más (desviación de 0.21 mm) de la media del ancho, que es el valor verdadero que se usa aquí. Con una inclinación de 15°, la desviación de todos los métodos sube a unos 0.26 mm.

---

## 10. Limitaciones

* **Todo está validado con imágenes sintéticas y con la figura del artículo, no con video de la máquina.** El generador intenta ser realista, pero el siguiente paso imprescindible es grabar el cordón real con la cámara del cabezal, medirlo a mano en varios puntos y comparar.
* **Se supone que el cordón es más oscuro que la cama** (o más claro, con `polaridad="claro"` o `"auto"`). Si la cama y el concreto se parecen mucho, ninguna variante de umbral funciona y hará falta mejorar el contraste con la iluminación o pasar a la segmentación con una red neuronal que propone la guía del Reto 4.
* **El ancho que se mide es el de la cara superior del cordón vista desde arriba.** En una capa con flancos abombados, el ancho máximo puede estar más abajo y quedar oculto.
* **Con sombras muy intensas, los modos robustos dejan de medir en vez de equivocarse.** Si la cama sombreada junto al cordón queda casi tan oscura como él o más, el canto real deja de verse y los dos algoritmos descartan esos fotogramas (§5.3 y §8.3). Es la decisión correcta para el control, pero si ocurre a menudo en la máquina, la solución está en la iluminación: luz difusa o desde más cerca de la vertical de la cámara.
* **El detector de Barjuei es una interpretación.** El artículo no publica el operador ni sus parámetros; el modo fiel usa los valores por defecto de las herramientas de NI Vision. El controlador PI del artículo no se implementa, porque este paquete solo mide.
* **La corrección de pared** supone paredes verticales de altura conocida.
* **La rectificación depende de la pose de la cama.** Si el soporte de la cámara se mueve, hay que repetir la foto del tablero sobre la cama; la calibración de los intrínsecos no cambia mientras no cambien el enfoque ni la resolución.
* **El subproblema con cotas** de §6.4 se resuelve de forma aproximada. En la práctica las cotas solo se activan si están mal puestas, y el programa avisa cuando alguna queda activa.

---

## Referencias

* Absil, P.-A., Mahony, R. y Sepulchre, R. (2008). *Optimization Algorithms on Matrix Manifolds*. Princeton University Press. https://doi.org/10.1515/9781400830244
* Charbonnier, P., Blanc-Féraud, L., Aubert, G. y Barlaud, M. (1997). Deterministic edge-preserving regularization in computed imaging. *IEEE Transactions on Image Processing*, 6(2), 298–311. https://doi.org/10.1109/83.551699
* Hartley, R. y Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2.ª ed. Cambridge University Press. https://doi.org/10.1017/CBO9780511811685
* Holland, P. W. y Welsch, R. E. (1977). Robust regression using iteratively reweighted least-squares. *Communications in Statistics: Theory and Methods*, 6(9), 813–827. https://doi.org/10.1080/03610927708827533
* Horn, R. A. y Johnson, C. R. (2012). *Matrix Analysis*, 2.ª ed. Cambridge University Press. https://doi.org/10.1017/CBO9781139020411
* Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
* Hunter, D. R. y Lange, K. (2004). A tutorial on MM algorithms. *The American Statistician*, 58(1), 30–37. https://doi.org/10.1198/0003130042836
* Kazemian, A., Yuan, X., Davtalab, O. y Khoshnevis, B. (2019). Computer vision for real-time extrusion quality monitoring and control in robotic construction. *Automation in Construction*, 101, 92–98. https://doi.org/10.1016/j.autcon.2019.01.022
* Kraft, D. (1988). *A software package for sequential quadratic programming*. Informe DFVLR-FB 88-28. Implementación usada: [SciPy, método SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html).
* Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164–168. https://doi.org/10.1090/qam/10666
* Madsen, K., Nielsen, H. B. y Tingleff, O. (2004). *Methods for Non-Linear Least Squares Problems*, 2.ª ed. IMM, Universidad Técnica de Dinamarca. https://www2.imm.dtu.dk/pubdb/pubs/3215-full.html
* Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the SIAM*, 11(2), 431–441. https://doi.org/10.1137/0111030
* Moré, J. J. (1978). The Levenberg–Marquardt algorithm: implementation and theory. *Numerical Analysis*, LNM 630, 105–116. https://doi.org/10.1007/BFb0067700
* National Instruments. *NI Vision for LabVIEW API Reference*: [IMAQ Rake 3](https://www.ni.com/docs/en-US/bundle/ni-vision-labview-api-ref/page/imaqvision/imaq_rake_3.html) e [IMAQ Find Edge](https://www.ni.com/docs/en-US/bundle/ni-vision-labview-api-ref/page/imaqvision/imaq_find_edge.html). Consultado en noviembre de 2026.
* Nocedal, J. y Wright, S. J. (2006). *Numerical Optimization*, 2.ª ed. Springer. https://doi.org/10.1007/978-0-387-40065-5
* Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
* Rill-García, R., Dokladalova, E., Dokládal, P., Caron, J.-F., Mesnil, R., Margerit, P. y Charrier, M. (2022). Inline monitoring of 3D concrete printing using computer vision. *Additive Manufacturing*, 60, 103175. https://doi.org/10.1016/j.addma.2022.103175
* Savitzky, A. y Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627–1639. https://doi.org/10.1021/ac60214a047
* Shojaei Barjuei, E., Courteille, E., Rangeard, D., Marie, F. y Perrot, A. (2022). Real-time vision-based control of industrial manipulators for layer-width setting in concrete 3D printing applications. *Advances in Industrial and Manufacturing Engineering*, 5, 100094. https://doi.org/10.1016/j.aime.2022.100094
* Zhang, T. Y. y Suen, C. Y. (1984). A fast parallel algorithm for thinning digital patterns. *Communications of the ACM*, 27(3), 236–239. https://doi.org/10.1145/357994.358023
* Zhang, Z. (1998, revisado en 2008). *A flexible new technique for camera calibration*. Informe técnico MSR-TR-98-71, Microsoft Research. https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/
* Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(11), 1330–1334. https://doi.org/10.1109/34.888718
