# Ancho del cordón con una red neuronal compacta (rama `ancho-ia`)

Esta carpeta mide el ancho del cordón con una red neuronal pequeña, pensada para correr en una Raspberry Pi con poca memoria. Es la continuación del método de estrías ([`argos_vision/estrias.py`](../argos_vision/estrias.py), rama `ancho-estrias`), con la cámara oblicua del cabezal de la BOD2.

## 1. Idea

La boquilla deja en la cara de arriba del cordón 4 ranuras longitudinales separadas 10 mm. El trabajo se reparte en tres partes:

1. **La red (IA)** responde una sola pregunta: qué píxeles son la cara superior estriada del cordón. Es una segmentación binaria.
2. **La geometría** sale de la máscara. La dirección transversal se obtiene con el tensor de estructura del gris, que dentro de la máscara está dominado por las ranuras. Los bordes son los puntos donde la probabilidad de la red cruza 0.5, y luego se ajustan con precisión subpíxel a la línea de sombra del borde más cercana.
3. **La escala** sale de las ranuras: su separación $p$ en píxeles se mide por autocorrelación del perfil de gris entre los bordes, de forma independiente del ancho. Entonces

$$
W = 10\ \mathrm{mm} \cdot \frac{d_{\mathrm{bordes}}}{p}.
$$

En una zona pequeña, el cociente de dos longitudes medidas sobre una misma recta no depende de la perspectiva (teorema de Tales e invariancia afín), así que no hace falta calibrar la cámara.

Cada fotograma se mide en varias estaciones cerca de la boquilla. Se acepta solo si hay consenso: al menos 4 estaciones que coincidan con menos de 10 % de diferencia. Una estación se descarta en cualquiera de estos casos:
- la mancha segmentada es pequeña (menos de 1500 px);
- las ranuras no son claras (autocorrelación menor que 0.4);
- la dirección de las ranuras y la de los bordes de la máscara difieren más de 20°;
- el ancho queda fuera de 43 a 65 mm.

## 2. La red

`modelo.py` define una U-Net ligera con bloques separables en profundidad, al estilo de MobileNet:

| | |
|---|---|
| Parámetros | 31 585 |
| Tamaño en ONNX | 135 kB |
| Entrada | gris de 480 × 272 px: recorte fijo alrededor de la boquilla en la imagen reducida a 960 px |
| Salida | logit de "cara superior" por píxel |
| Tiempo de la red, 1 hilo de un PC x86 | 53 ms |
| Tiempo total por fotograma (lectura de 1920 × 1080, red y medida) | unos 40 ms con varios hilos |
| Memoria máxima del proceso | unos 130 MB, casi todo de Python y OpenCV |

En una Raspberry Pi 4 se espera que la red tarde entre 4 y 6 veces más por núcleo, es decir, unos 0.1 a 0.3 s por fotograma. Es una estimación que hay que medir en la Pi. En la Pi **no hace falta PyTorch**: el modelo corre con `cv2.dnn.readNetFromONNX`. La diferencia entre la salida de OpenCV y la de PyTorch es menor que $10^{-4}$.

## 3. Etiquetas: el método de estrías como maestro

No había imágenes etiquetadas a mano. `etiquetar.py` genera las etiquetas con el método de estrías como maestro, y solo donde es confiable:

- **Cara superior (1):** el rectángulo entre los dos bordes de cada estación que pasa la validación estricta (4 ranuras regulares más 2 bordes). Se rellenan los huecos entre estaciones vecinas de un mismo tramo.
- **Otra cosa (0):** franjas justo afuera de los bordes, y zonas sin nada estriado cerca.
- **Sin etiqueta (255):** todo lo demás, que no entra en la pérdida. Por ejemplo, cordones viejos con ranuras demasiado finas para validarlas.

Entrenamiento:
- 50 fotogramas (f00000 a f14700) para entrenar y 33 (f15000 a f24600) para validar, separados en el tiempo;
- aumentos de escala, giro, espejo, brillo, contraste, gamma, desenfoque, ruido y compresión JPEG;
- pérdida BCE con peso positivo más Dice;
- 130 épocas en CPU, unos 27 minutos.

IoU de validación: 0.89, con precisión 0.95 y exhaustividad 0.93.

## 4. Resultados sobre los 83 fotogramas de `videoAncho1.mp4`

| | Estrías (maestro) | IA |
|---|---|---|
| Fotogramas aceptados | 22 | 32 |
| Ancho medio | 51.3 mm | 51.9 mm |
| Desviación estándar | 1.4 mm | 3.1 mm |
| Diferencia IA − maestro en los 20 fotogramas que ambos aceptan | | −0.5 ± 2.3 mm |

La IA mide en 12 fotogramas que el maestro rechaza. En 7 de ellos da entre 49 y 53 mm. En 5 da entre 57 y 59 mm: son cordones curvos (anillos) y una zona dudosa junto a la boquilla (f03300). **Esos valores no están verificados** y lo más probable es que la curvatura los infle.

Hay dos cosas que todavía **no están comprobadas**:
- la exactitud con anchos distintos del nominal: ningún método lo ha visto todavía, porque falta un tramo con desborde medido con metro;
- el comportamiento con muchos más fotogramas.

## 5. Uso

En la Raspberry Pi o en el PC, solo con OpenCV:

```bash
python ia/medir_ia.py ia/modelos/cordon_v1.onnx videosMedicion1/videoAncho1.mp4 --cada 5 --csv anchos_ia.csv --video-salida anotado_ia.mp4
```

Para reentrenar en un PC (necesita `pip install -r ia/requisitos-entrenamiento.txt`):

```bash
python ia/etiquetar.py "fotogramasAncho1/*.jpg" datos_ia
python ia/entrenar.py datos_ia ia/modelos/cordon_v2.pt --epocas 130
python ia/exportar.py ia/modelos/cordon_v2.pt ia/modelos/cordon_v2.onnx
```

## 6. Cómo mejorarla

1. **Más datos.** Con 83 fotogramas la red ya generaliza en el tiempo, pero sacar uno de cada 30 fotogramas del video (unos 800) costaría lo mismo y daría mucha más variedad.
2. **Etiquetas humanas.** Corregir a mano unas 50 máscaras, por ejemplo con SAM 2 como asistente, para que la red deje de copiar los errores del maestro y aprenda los cordones que el maestro no valida.
3. **Verdad de terreno.** Grabar un tramo con anchos medidos con metro cada 10 cm, también con desborde a propósito. Es la única forma de saber la exactitud real.
4. **Cuantización a int8** si en la Pi hace falta más velocidad.
