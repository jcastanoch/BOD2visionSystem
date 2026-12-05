---
title: "PerfilNet: la red neuronal compacta"
subtitle: "Cómo una red de 5 363 parámetros lee el perfil del cordón para medir su ancho, cómo se entrenó y cómo está programada"
date: "29 de noviembre de 2026, revisado el 5 de diciembre de 2026"
lang: es
---

# Para qué sirve este documento

Este documento explica, desde cero, el método de medición del ancho del cordón que usa inteligencia artificial y que llamamos **PerfilNet** (en las comparaciones del proyecto aparece como "versión B" o "red B"). Es el método que se ve en el último video anotado y el que, por ahora, da los mejores resultados de los cuatro que se probaron.

Está pensado como continuación del documento *El método de rasgado*, porque PerfilNet comparte con ese método toda la primera mitad del cálculo (preparar la imagen, encontrar la zona de ranuras, elegir dónde cortar el cordón y obtener un perfil de brillo) y solo cambia la manera de *leer* ese perfil. Aun así, este documento se puede leer por separado: la sección 2 resume lo que se comparte, y el resto explica lo nuevo suponiendo que el lector sabe matemáticas generales (derivadas, regla de la cadena, matrices, probabilidad básica) pero nunca ha trabajado con redes neuronales.

El contenido es el siguiente. La sección 1 explica por qué se quiso reemplazar las reglas fijas del método de rasgado por una red. La sección 2 resume la parte compartida. La sección 3 explica qué es una red neuronal convolucional y describe la arquitectura de PerfilNet. La sección 4 explica de dónde salieron los datos de entrenamiento y cómo se entrenó la red. La sección 5 explica cómo se pasa de la salida de la red a un ancho en milímetros. La sección 6 describe el código, la 7 los resultados y la 8 las limitaciones.

# 1. Por qué una red neuronal

El método de rasgado lee cada perfil de brillo con reglas escritas a mano: busca los mínimos del brillo que superen cierto umbral, se queda con el grupo regular más largo, añade un borde a cada lado si está a una distancia razonable, y exige que al final haya exactamente seis líneas. Esas reglas son muy confiables cuando el perfil es limpio, pero son frágiles: basta con que una ranura salga un poco menos marcada que el umbral, que el ruido de la compresión cree un mínimo falso, o que un borde quede en sombra, para que la estación se descarte. Por eso el método de rasgado rechaza alrededor del 85 % de los fotogramas.

Una red neuronal es una función con muchos parámetros ajustables que, en lugar de seguir reglas escritas a mano, *aprende* a partir de ejemplos qué patrón de brillo corresponde a un borde y cuál a una ranura. Bien entrenada, reconoce esos patrones también cuando están borrosos, poco contrastados o parcialmente tapados, y por eso puede medir en más fotogramas.

Hay además una restricción práctica fuerte: el sistema debe correr en una **Raspberry Pi**, una computadora del tamaño de una tarjeta, con poca memoria y un procesador modesto, y sin depender de bibliotecas grandes de inteligencia artificial como PyTorch o TensorFlow. Eso descarta las redes que procesan imágenes completas, que tienen millones de parámetros. La decisión de diseño de PerfilNet es darle a la red el trabajo más pequeño posible: no mira la imagen entera, sino solo un perfil de 161 números, y no decide dónde medir, sino solo dónde están las líneas dentro de ese perfil. Con eso basta una red de **5 363 parámetros**, que ocupa **21 kB** y se ejecuta solo con NumPy.

# 2. Lo que comparte con el método de rasgado

Las primeras etapas son idénticas a las del método de rasgado, y están programadas en una sola función, `estaciones_candidatas`, que usan los dos métodos. En resumen:

1. **Preparación.** El fotograma se reduce a $960 \times 540$ píxeles, se pasa a gris y se ignoran las franjas negras de la grabación y el texto de la cámara.
2. **Mapa de rasgado.** En un recuadro alrededor de la punta de la boquilla se calcula, con los valores propios de la matriz hessiana, dónde hay líneas oscuras finas, y con el tensor de estructura, dónde hay muchas líneas paralelas y hacia dónde van. La dirección perpendicular a las ranuras es la dirección en que se debe cruzar el cordón para medir su ancho.
3. **Estaciones.** Se eligen puntos de una malla en un anillo alrededor de la boquilla donde el rasgado es alto, y se descartan los que están en curvas o esquinas (aquellos cuya dirección difiere más de 12° de la de sus vecinos).
4. **Franja y perfil.** En cada estación se toma una franja de 25 cortes paralelos que cruzan el cordón, cada uno de 161 muestras, y se promedian para obtener un **perfil de brillo** $p(u)$, $u = -80, \dots, 80$.

Hay una diferencia en el paso 4. Para PerfilNet la franja es **curva**: su línea central avanza un píxel a la vez siguiendo la tangente local del cordón, y en cada punto el corte se hace en la dirección normal local, de modo que en un tramo curvo los 25 cortes siguen siendo perpendiculares al cordón. Si la dirección gira más de 15° a lo largo de la franja, la estación se descarta. (En el método de rasgado esta opción le quitaba cobertura sin mejorar la medida, y por eso allí la franja es recta.)

A partir de aquí empieza lo propio de PerfilNet: el perfil de 161 números entra a la red, y la red dice, para cada uno de esos 161 puntos, qué tan probable es que allí haya un borde, una ranura, o que el punto esté dentro del cordón.

# 3. La red

## 3.1 Qué es una red neuronal

Una **red neuronal** es una función $f_\theta$ que transforma una entrada $\mathbf{x}$ en una salida $\mathbf{y} = f_\theta(\mathbf{x})$, construida como una composición de funciones sencillas llamadas **capas**, y que depende de un vector de **parámetros** $\theta$ (también llamados *pesos*). Cada capa hace dos cosas: primero una transformación lineal (multiplicar por una matriz y sumar un vector) y después aplica, número por número, una función no lineal fija llamada **función de activación**. Sin la activación, la composición de capas sería otra vez una transformación lineal, y la red no podría representar nada más complicado que eso.

**Entrenar** la red significa elegir los parámetros $\theta$ para que, sobre muchos ejemplos de entrada cuya salida correcta conocemos, la salida de la red se parezca lo más posible a la correcta. Ese parecido se mide con una función llamada **pérdida**, y el entrenamiento es un problema de optimización: minimizar la pérdida promedio sobre los ejemplos, como función de $\theta$. La sección 4 explica cómo se resuelve.

## 3.2 Capas convolucionales de una dimensión

En PerfilNet la entrada es un perfil, una sucesión de $L = 161$ números. Una capa "completamente conectada" mezclaría cada número de entrada con cada número de salida, lo que requeriría $161 \times 161 \approx 26\,000$ pesos por capa y, además, obligaría a la red a aprender por separado cómo se ve una ranura en cada una de las 161 posiciones posibles. La alternativa es la **convolución**: se usa el mismo pequeño conjunto de pesos en todas las posiciones, como una ventana que se desliza a lo largo del perfil. Así una ranura se reconoce igual esté donde esté, y el número de pesos no depende del largo del perfil.

Con precisión, una capa convolucional 1D recibe $C_{\mathrm{in}}$ sucesiones de largo $L$ (llamadas **canales**), $h_c[t]$ con $c = 1, \dots, C_{\mathrm{in}}$ y $t = 1, \dots, L$, y produce $C_{\mathrm{out}}$ sucesiones del mismo largo:

$$
z_o[t] = b_o + \sum_{c=1}^{C_{\mathrm{in}}} \sum_{j=0}^{k-1} W_{o,c,j} \; h_c\!\left[t + d \left(j - \frac{k-1}{2}\right)\right] , \qquad o = 1, \dots, C_{\mathrm{out}} .
$$

Aquí $k$ es el **tamaño del núcleo** (cuántas muestras mira la ventana), $W_{o,c,j}$ son los pesos, $b_o$ es un término constante llamado **sesgo**, y $d$ es la **dilatación**: la ventana no mira muestras contiguas sino muestras separadas $d$ posiciones. Cuando el índice se sale del perfil, se toma el valor 0 (relleno con ceros), de modo que la salida tiene el mismo largo que la entrada. Cada canal de salida se puede pensar como un "detector" de un patrón local: el canal $o$ vale mucho donde el patrón de la entrada se parece a los pesos $W_{o,\cdot,\cdot}$.

## 3.3 Las funciones de activación

Después de cada capa convolucional, salvo la última, se aplica la función **ReLU** (*rectified linear unit*), $\mathrm{ReLU}(z) = \max(z, 0)$, que deja pasar los valores positivos y anula los negativos. Es la activación más usada porque es muy barata de calcular y su derivada (1 si $z > 0$, 0 si $z < 0$) no se hace pequeña para valores grandes, lo que facilita el entrenamiento.

La última capa produce, para cada posición $t$, tres números reales llamados **logits**, uno por clase: borde, ranura y dentro. Para convertirlos en probabilidades se aplica la función **sigmoide** $\sigma(z) = 1/(1 + e^{-z})$, que es creciente, va de 0 a 1, y vale $1/2$ en $z = 0$ (figura 1).

![Figura 1. Las dos funciones de activación de PerfilNet. Izquierda: ReLU, que se usa entre capas. Derecha: sigmoide, que convierte los números de la última capa en probabilidades entre 0 y 1.](fig_funciones.png){width=70%}

Se usa una sigmoide independiente para cada clase, y no una distribución que reparta la probabilidad entre las tres, porque las clases no son excluyentes: un punto del borde del cordón es a la vez "borde" y "dentro". Formalmente, la red modela tres variables de Bernoulli por posición, y $\sigma$ de cada logit es la probabilidad de que esa variable valga 1.

## 3.4 La arquitectura de PerfilNet

PerfilNet tiene seis capas convolucionales:

| Capa | Canales (entrada → salida) | Núcleo $k$ | Dilatación $d$ | Activación | Parámetros |
|---|---|---|---|---|---|
| 1 | 1 → 16 | 7 | 1 | ReLU | $16 \cdot 1 \cdot 7 + 16 = 128$ |
| 2 | 16 → 16 | 5 | 2 | ReLU | $16 \cdot 16 \cdot 5 + 16 = 1\,296$ |
| 3 | 16 → 16 | 5 | 4 | ReLU | 1 296 |
| 4 | 16 → 16 | 5 | 8 | ReLU | 1 296 |
| 5 | 16 → 16 | 5 | 16 | ReLU | 1 296 |
| 6 | 16 → 3 | 1 | 1 | ninguna (logits) | $3 \cdot 16 \cdot 1 + 3 = 51$ |
| | | | | **Total** | **5 363** |

La característica principal es que la dilatación se duplica en cada capa. Para entender por qué, hay que definir el **campo receptivo**: el conjunto de muestras de la entrada de las que depende una muestra de la salida. Una capa con núcleo $k$ y dilatación $d$ amplía el campo receptivo en $(k - 1) \cdot d$ muestras, de modo que el de PerfilNet tiene

$$
1 + 6 \cdot 1 + 4 \cdot 2 + 4 \cdot 4 + 4 \cdot 8 + 4 \cdot 16 = 127 \text{ muestras}
$$

(figura 2). Eso es suficiente para que, al decidir si un punto es un borde, la red "vea" el cordón entero (que ocupa entre 60 y 90 muestras) y pueda distinguir, por ejemplo, el valle oscuro de un borde, que tiene ranuras solo de un lado, del de una ranura, que tiene ranuras de los dos lados. Sin dilatación, conseguir el mismo campo receptivo con núcleos de 5 requeriría unas 30 capas; con dilataciones crecientes bastan 5, con muy pocos parámetros.

![Figura 2. Campo receptivo de PerfilNet. Cada fila es una capa; las marcas azules son las muestras de esa capa que influyen en una sola muestra de la salida (arriba). Al duplicar la dilatación en cada capa, la ventana crece rápidamente: en la entrada abarca 127 muestras.](fig_campo.png){width=95%}

## 3.5 Qué entra y qué sale

Antes de entrar a la red, cada perfil se **normaliza**: se le resta su tendencia lenta (su versión suavizada con una gaussiana de $\sigma = 12$ muestras) y se divide por su desviación estándar. Así la entrada no depende del brillo general de la escena, de que un lado del cordón esté más iluminado que el otro, ni del contraste: lo que llega a la red es solo la forma de los valles y las crestas.

La salida es una matriz de $3 \times 161$ probabilidades: para cada posición $u$ del perfil, $P_{\mathrm{borde}}(u)$, $P_{\mathrm{ranura}}(u)$ y $P_{\mathrm{dentro}}(u)$. La figura 3 muestra un ejemplo real: el perfil de una estación del fotograma 2 100 del video, su versión normalizada, y las tres probabilidades que produce la red. Las ranuras aparecen como cuatro picos rojos bien separados, los bordes como dos picos magenta, y la probabilidad de estar dentro del cordón es casi 1 entre los dos bordes y casi 0 fuera.

![Figura 3. Un perfil real y lo que hace la red con él. a) Perfil de brillo de una estación. b) El mismo perfil normalizado, que es lo que entra a la red. c) Las tres probabilidades de salida, el umbral de 0.6 y las seis líneas elegidas (líneas discontinuas). Resultado de esta estación: $p = 9.8$ px y $W = 51.7$ mm; el método de rasgado da 51.6 mm en la misma estación.](fig_salida.png){width=95%}

# 4. De dónde salen los datos y cómo se entrena

## 4.1 Pseudo-etiquetas: el método de rasgado como maestro

Para entrenar una red hacen falta ejemplos con la respuesta correcta, llamados **etiquetas**: perfiles en los que alguien haya marcado dónde están los bordes y las ranuras. Marcar miles de perfiles a mano sería muy lento, así que se usó un atajo común en aprendizaje automático, las **pseudo-etiquetas**: las etiquetas las pone otro método en el que confiamos en los casos fáciles. Aquí ese "maestro" es el método de rasgado.

El programa `scripts/generar_datos_perfilnet.py` recorre el video `videoAncho1.mp4` tomando uno de cada 5 fotogramas. En cada fotograma que el método de rasgado acepta (es decir, en el que al menos 4 estaciones coinciden), cada estación del consenso aporta un **ejemplo positivo**: su perfil de 161 muestras y las posiciones subpíxel de sus seis líneas. Además, en todos los fotogramas se toman 4 **ejemplos negativos**: perfiles en puntos donde el rasgado es casi nulo (el piso, la boquilla, una persona), cortados en una dirección al azar, cuya etiqueta es "aquí no hay cordón". Con eso salieron **17 197 perfiles positivos y 19 756 negativos**.

La idea es que el maestro solo etiqueta los casos en que está seguro (los que pasan todas sus pruebas), y la red, gracias al aumento de datos de la sección 4.3, aprende a reconocer los mismos patrones en casos más difíciles, que el maestro habría rechazado.

## 4.2 Los objetivos

La red no produce posiciones, sino tres curvas de probabilidad, así que las etiquetas se convierten en tres curvas objetivo $y_c(u)$, que son lo que la red debería producir (figura 4):

- **Borde y ranura.** Una campana gaussiana de altura 1 y desviación $\sigma = 1.5$ muestras centrada en cada línea: $y(u) = \exp\!\left(-(u - u_j)^2 / (2 \cdot 1.5^2)\right)$. Se usa una campana y no un solo punto porque las posiciones son subpíxel y porque así un error de una muestra se penaliza poco, mientras que uno de diez se penaliza mucho.
- **Dentro.** Vale 1 entre los dos bordes y 0 fuera.
- **Ejemplos negativos.** Las tres curvas valen 0 en todas partes.

![Figura 4. Cómo se construyen los objetivos de entrenamiento. a) Un perfil y las seis líneas que encontró el método de rasgado. b) Las tres curvas objetivo: campanas en los bordes (magenta) y en las ranuras (rojo), y un escalón para "dentro" (azul).](fig_objetivos.png){width=95%}

## 4.3 Aumento de datos

Si la red solo viera los perfiles tal como el maestro los aceptó, aprendería solo los casos fáciles. Para que generalice, a cada perfil se le aplican, cada vez que se usa para entrenar, transformaciones al azar que simulan las dificultades reales; esto se llama **aumento de datos** (figura 5). Las transformaciones, y lo que simulan, son:

- **Escala** entre 0.7 y 1.4: el cordón más cerca o más lejos de la cámara, o un cordón más ancho o más angosto.
- **Desplazamiento** de hasta 15 muestras: la estación no está en el centro del cordón.
- **Espejo** (con probabilidad 1/2): el cordón cruzado en el sentido contrario.
- **Desenfoque** con una gaussiana de $\sigma$ entre 0.5 y 1.8 (con probabilidad 1/2): movimiento o mal enfoque.
- **Contraste** multiplicado por un factor entre 0.3 y 1.5, más **ruido** gaussiano de desviación hasta 4: poca luz y compresión del video.
- **Oclusión** (con probabilidad 0.15): un tramo de 10 a 40 muestras fuera del cordón se reemplaza por un valor plano, como si la boquilla o una sombra tapara esa parte.

Las posiciones de las líneas se transforman igual que el perfil (se escalan, se desplazan o se reflejan), de modo que las etiquetas siguen siendo correctas. Si al escalar alguna línea se sale del perfil, se deshace esa transformación.

![Figura 5. Aumento de datos. Arriba a la izquierda, un perfil original con sus seis líneas. Las otras cinco son variaciones al azar del mismo perfil, como las que ve la red durante el entrenamiento: cambian la escala, la posición, el sentido, el contraste y el ruido, y las líneas se mueven con el perfil.](fig_aumento.png){width=100%}

## 4.4 La pérdida

Para medir qué tan lejos está la salida de la red de los objetivos se usa la **entropía cruzada binaria**. Si $z$ es el logit de una clase en una posición, $\sigma(z)$ la probabilidad que predice la red e $y \in [0, 1]$ el objetivo, la pérdida en ese punto es

$$
\ell(z, y) = -\left[ y \log \sigma(z) + (1 - y) \log\left(1 - \sigma(z)\right) \right] = \log\left(1 + e^{z}\right) - y z .
$$

La primera expresión es el negativo del logaritmo de la verosimilitud de una variable de Bernoulli con probabilidad $\sigma(z)$; minimizarla es, por lo tanto, buscar los parámetros que hacen más probables los objetivos observados (principio de **máxima verosimilitud**). La segunda expresión es equivalente (basta usar $\log\sigma(z) = z - \log(1 + e^z)$ y $\log(1 - \sigma(z)) = -\log(1 + e^z)$) y es la que se programa, porque es numéricamente estable para logits grandes. Su derivada es muy simple:

$$
\frac{\partial \ell}{\partial z} = \sigma(z) - y .
$$

Hay un problema de desbalance: en un perfil hay 161 posiciones y solo 2 bordes y 4 ranuras, así que una red que siempre dijera "no hay línea" ya tendría una pérdida baja. Para evitarlo, la pérdida de cada punto se multiplica por un peso $w = 1 + (\alpha_c - 1)\, y$, que vale 1 donde el objetivo es 0 y $\alpha_c$ donde el objetivo es 1, con $\alpha = 8$ para los bordes, 4 para las ranuras y 1 para "dentro". Así equivocarse en un borde cuesta ocho veces más que equivocarse en un punto vacío. La pérdida total es el promedio de $w \cdot \ell$ sobre todas las posiciones, clases y ejemplos del lote.

## 4.5 La optimización: gradientes, retropropagación y Adam

Entrenar es minimizar la pérdida promedio $\mathcal{L}(\theta)$ sobre los ejemplos. Como $\mathcal{L}$ es una función diferenciable (casi en todas partes) de los 5 363 parámetros, se usa el **descenso por gradiente**: se empieza con unos parámetros al azar y se repite muchas veces el paso $\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}$, que mueve los parámetros un poco en la dirección en que la pérdida baja más rápido. El número $\eta > 0$ se llama **tasa de aprendizaje**.

En la práctica no se calcula el gradiente sobre todos los ejemplos a la vez, sino sobre **lotes** de 64 perfiles elegidos al azar; esto se llama **descenso por gradiente estocástico**, y el gradiente de un lote es una estimación sin sesgo del gradiente total.

**Retropropagación.** El gradiente de la pérdida respecto a cada peso se calcula con la **regla de la cadena** aplicada capa por capa, desde la salida hacia la entrada: conociendo $\partial \mathcal{L}/\partial z$ en la salida de una capa, se obtienen los gradientes respecto a los pesos de esa capa y respecto a su entrada, que es la salida de la capa anterior, y así sucesivamente. Para una capa convolucional, como $z$ es lineal en $W$ y en $h$, esas derivadas son otra vez convoluciones; para ReLU, la derivada multiplica por 1 donde $z > 0$ y por 0 donde no. Este procedimiento se llama **retropropagación** y está programado a mano en el método `atras` de la clase `PerfilNet`. Una de las pruebas automáticas comprueba que los gradientes así calculados coinciden con los que se obtienen por diferencias finitas, $\left(\mathcal{L}(\theta + \epsilon e_i) - \mathcal{L}(\theta - \epsilon e_i)\right)/(2\epsilon)$.

**Adam.** En lugar del paso de gradiente simple se usa el método **Adam** (Kingma y Ba, 2015), que para cada parámetro lleva un promedio móvil del gradiente $m$ y de su cuadrado $v$:

$$
m \leftarrow \beta_1 m + (1 - \beta_1) g , \qquad v \leftarrow \beta_2 v + (1 - \beta_2) g^2 , \qquad \theta \leftarrow \theta - \eta \, \frac{\hat{m}}{\sqrt{\hat{v}} + 10^{-8}} ,
$$

con $\beta_1 = 0.9$, $\beta_2 = 0.999$, y donde $\hat{m} = m/(1 - \beta_1^t)$ y $\hat{v} = v/(1 - \beta_2^t)$ corrigen el sesgo hacia cero de los promedios en los primeros pasos $t$. El efecto es que cada parámetro avanza con un paso adaptado a la escala típica de su propio gradiente, lo que hace el entrenamiento mucho más estable que el descenso simple.

**Inicialización y tasa de aprendizaje.** Los pesos iniciales se sortean de una normal de media 0 y varianza $2/(C_{\mathrm{in}} k)$ (inicialización de He et al., 2015), elegida para que, con activaciones ReLU, la magnitud de las señales no crezca ni se apague al atravesar las capas; los sesgos empiezan en 0. La tasa de aprendizaje empieza en $\eta = 0.003$ y baja siguiendo medio coseno hasta casi 0 al final del entrenamiento: pasos grandes al principio para avanzar rápido, pasos pequeños al final para afinar.

**Épocas.** Una **época** es una pasada de entrenamiento: en cada una se eligen al azar 12 000 perfiles, la mitad positivos y la mitad negativos, se les aplica el aumento de datos y se recorren en lotes de 64 (unos 190 pasos de Adam). El comando documentado entrena durante 25 épocas, que en la CPU de un portátil tardan unos 15 minutos.

## 4.6 Cómo se evaluó

Para saber si la red aprendió algo útil, y no solo memorizó los ejemplos, se evalúa con perfiles que no usó para entrenar. La separación es **temporal**: los perfiles de los fotogramas a partir del 19 215 (el último 20 % del video) quedan para prueba. Si la separación fuera al azar, la prueba tendría perfiles casi idénticos a otros de entrenamiento (los de fotogramas vecinos), y el resultado sería engañosamente bueno.

En esa parte de prueba, la red lee correctamente 2 979 de los 3 019 perfiles positivos, con un error medio de 0.50 mm respecto al maestro (el 95 % de los errores es menor que 1.05 mm), y da 53 falsos positivos en 4 384 perfiles sin cordón. Esos falsos positivos no llegan a convertirse en medidas falsas, porque luego se exige el consenso de varias estaciones (sección 5.3).

# 5. De la salida de la red a un ancho

## 5.1 Encontrar las líneas

Para cada estación, la red produce las tres curvas de probabilidad. Las posiciones de las líneas se extraen así:

1. **Picos.** Se buscan los máximos locales de $P_{\mathrm{ranura}}$ y de $P_{\mathrm{borde}}$ que superan **0.6**. Si dos picos están a menos de 3 muestras, se queda el más alto.
2. **Subpíxel.** Cada pico se refina con el vértice de la parábola que pasa por el pico y sus dos vecinos, $u^* = i + \tfrac{1}{2}(a - c)/(a - 2b + c)$, donde $a, b, c$ son las probabilidades en $i - 1$, $i$ e $i + 1$.
3. **Exactamente cuatro ranuras.** Se exige que haya exactamente 4 picos de ranura, porque es lo que deja la boquilla. Esta regla resultó la más importante de todas: las medidas absurdas que daba la primera versión de la red venían de estaciones que caían sobre la pared de capas apiladas, donde las juntas entre capas también parecen ranuras y la red veía cinco, seis o más.
4. **Regularidad.** Las separaciones entre las cuatro ranuras deben tener un coeficiente de variación (desviación estándar dividida por la media) de como mucho 0.2, y su media $p$ debe estar entre 5 y 16 píxeles.
5. **Bordes.** A cada lado se toma el pico de borde más cercano a la ranura extrema que esté entre $0.4p$ y $2.5p$ de ella. Si falta alguno, la estación se descarta.

Con las posiciones de los bordes $e_1 < e_2$ y la separación $p$, la estación da el ancho

$$
W = 10\ \mathrm{mm} \cdot \frac{e_2 - e_1}{p} .
$$

La justificación de esta fórmula es la misma que en el método de rasgado: las ranuras están a 10 mm en la realidad, y por el **teorema de Tales** y la aproximación afín de la perspectiva en una zona pequeña, el cociente entre la distancia de los bordes y la separación de las ranuras es el mismo en la imagen que en el cordón, sin necesidad de calibrar la cámara. (El documento del método de rasgado desarrolla este argumento con detalle.)

## 5.2 Por qué ya no hacen falta las reglas del maestro

Vale la pena comparar este paso con la lectura del perfil en el método de rasgado. Allí había que calcular una "profundidad de valle", elegir umbrales para distinguir valles fuertes y débiles, buscar el grupo regular más largo y luego extenderlo con bordes. Aquí todo eso lo hace la red: sus curvas ya separan bordes de ranuras y ya ignoran los valles que no forman parte del cordón, así que basta con tomar los picos. Las comprobaciones que quedan (cuatro ranuras, regularidad, rango de $p$, distancia de los bordes) no son para encontrar las líneas sino para rechazar los casos en que la red se equivoque.

## 5.3 Consenso y ancho estimado

El resto es igual que en el método de rasgado. El fotograma se acepta solo si al menos 4 estaciones dan un ancho, y al menos 4 (y al menos el 60 % de ellas) están a menos de un 10 % de la mediana; la medida del fotograma es la mediana de esas estaciones. Si no, el fotograma se rechaza con el motivo "pocas estaciones", "sin consenso" o "sin rasgado".

Encima de la medida de cada fotograma, el programa de medición calcula un **ancho estimado**: la mediana de las últimas 10 medidas válidas, siempre que la más antigua no tenga más de 60 fotogramas procesados (si no, dice "sin datos"). La mediana tiene un **punto de ruptura** del 50 %: mientras menos de la mitad de las 10 medidas sean erróneas, no puede desviarse arbitrariamente. Ese valor, que no salta con un fotograma malo y se mantiene cuando un fotograma se rechaza, es el que usaría un sistema de control para corregir la extrusión.

![Figura 6. Resultado de PerfilNet en el fotograma de ejemplo, como lo dibuja el programa. Arriba, el ancho estimado y la medida del fotograma (51.7 mm, con 39 estaciones en el consenso). Sobre el cordón, seis de las estaciones: el corte verde, los bordes en magenta y las ranuras en rojo.](fig_resultado.png){width=80%}

# 6. Cómo está programado

## 6.1 Archivos

| Archivo | Qué contiene |
|---|---|
| `argos_vision/perfilnet.py` | La red (`PerfilNet`), la normalización, las etiquetas, el aumento de datos, la pérdida, el optimizador Adam, la decodificación y la medición de un fotograma. |
| `argos_vision/rasgado.py` | La parte compartida: `estaciones_candidatas`, `consenso` y sus funciones auxiliares. |
| `archivosModelo/perfilnet.npz` | El modelo entrenado: los 12 arreglos de pesos y sesgos, más datos de la evaluación. |
| `scripts/generar_datos_perfilnet.py` | Genera el conjunto de entrenamiento a partir de un video. |
| `scripts/entrenar_perfilnet.py` | Entrena la red, guarda el modelo y dibuja las curvas de entrenamiento. |
| `scripts/medir_ancho.py` | Mide un video completo con PerfilNet y con el método de rasgado, y guarda tablas, gráficas, un video anotado y las imágenes de cada etapa. |
| `tests/test_perfilnet.py` | Pruebas automáticas. |

Todo está escrito en Python con **NumPy** y **OpenCV**. No se usa PyTorch, TensorFlow ni ONNX, ni para entrenar ni para medir: la red, la retropropagación y el optimizador están programados directamente con operaciones de matrices. Eso hace que el código sea más largo que si se usara una biblioteca de aprendizaje automático, pero permite instalarlo en la Raspberry Pi sin nada más que esas dos bibliotecas, y deja a la vista cada cálculo.

## 6.2 La red en código

La arquitectura se describe con una tabla en el propio código, de la que se derivan las formas de los pesos:

```python
CAPAS = [  # (entrada, salida, núcleo, dilatación, relu)
    (1, 16, 7, 1, True),
    (16, 16, 5, 2, True),
    (16, 16, 5, 4, True),
    (16, 16, 5, 8, True),
    (16, 16, 5, 16, True),
    (16, 3, 1, 1, False),
]
```

La clase `PerfilNet` guarda los pesos en un diccionario `self.p` con las claves `W0` a `W5` y `b0` a `b5`. Cada `Wi` es una matriz de tamaño $C_{\mathrm{out}} \times (C_{\mathrm{in}} \cdot k)$. Sus métodos son:

- `adelante(x)`: calcula la salida de la red (los logits) para un lote de perfiles normalizados. Si se le pide, guarda los valores intermedios que luego necesita la retropropagación.
- `atras(dsal, cache)`: recibe la derivada de la pérdida respecto a los logits y devuelve, por la regla de la cadena, el gradiente respecto a cada peso y sesgo.
- `predecir(perfiles)`: normaliza los perfiles, llama a `adelante` y aplica la sigmoide; es lo que se usa al medir.
- `guardar(ruta)` y `cargar(ruta)`: escriben y leen los pesos en un archivo `.npz` de NumPy.

La convolución se programa con un truco estándar llamado **im2col**: para cada posición $t$, la función `_im2col` copia en una fila las $C_{\mathrm{in}} \cdot k$ muestras que la ventana mira (teniendo en cuenta la dilatación y el relleno con ceros). Con todas esas filas juntas, la convolución entera se convierte en un solo producto de matrices,

```python
cols = _im2col(h, k, d)                  # (lote, L, C_in·k)
z = cols @ self.p[f"W{i}"].T + self.p[f"b{i}"]   # (lote, L, C_out)
```

que NumPy calcula muy rápido. La retropropagación usa la operación inversa, `_col2im`, que suma de vuelta cada derivada en la posición de la entrada de la que salió.

## 6.3 Entrenamiento en código

Las piezas del entrenamiento están en `perfilnet.py`, y `scripts/entrenar_perfilnet.py` las combina:

- `objetivos(lineas, L)` construye las tres curvas objetivo de la sección 4.2 a partir de las posiciones de las líneas (o curvas en cero si el ejemplo es negativo).
- `aumentar(perfiles, lineas, rng)` aplica las transformaciones al azar de la sección 4.3 y devuelve los perfiles transformados con sus líneas transformadas.
- `perdida(logits, Y)` calcula la entropía cruzada ponderada y, a la vez, su derivada $w(\sigma(z) - y)$ respecto a los logits, dividida por el número de términos.
- `Adam` guarda los promedios $m$ y $v$ de cada parámetro y, en su método `paso`, actualiza los pesos.

El ciclo de entrenamiento, en esencia, es:

```python
for ep in range(epocas):
    opt.lr = lr * 0.5 * (1 + cos(pi * ep / epocas))      # tasa de aprendizaje en coseno
    orden = mitad de positivos y mitad de negativos, al azar
    for lote in orden, de 64 en 64:
        xb, lb = aumentar(perfiles[lote], lineas[lote], rng)
        Y = objetivos(lb, 161)
        salida, cache = red.adelante(normalizar(xb), guardar=True)
        l, dl = perdida(salida, Y)
        opt.paso(red.p, red.atras(dl, cache))
```

Cada 5 épocas se evalúa la red sobre la parte de prueba con la función `evaluar`, que decodifica cada perfil y lo compara con la pseudo-etiqueta, y al final se guarda el modelo junto con esas cifras de evaluación. El programa deja además, en `archivosSalida/<fecha>_entrenamiento_perfilnet/`, la curva de la pérdida por época, ejemplos de perfiles de prueba con lo que ve la red y el histograma de su error frente a las etiquetas.

## 6.4 Medición en código

La función `medir_fotograma(imagen, red, par, diag)` es la que se usa para medir. Recibe un fotograma, la red cargada y los parámetros (`ParametrosRasgado`, los mismos del método de rasgado, con `franja_curva=True`), y devuelve un `Resultado`, la misma clase que devuelve el método de rasgado. Como allí, el diccionario opcional `diag` se llena con lo calculado en cada etapa (incluidas las tres curvas de probabilidad de cada estación), para dibujar las imágenes de las etapas. Su flujo es:

```text
medir_fotograma(imagen, red, par, diag)
├── estaciones_candidatas(imagen, par, 40)    parte compartida → hasta 40 perfiles
├── red.predecir(perfiles)                    los 40 perfiles de una vez → (40, 3, 161)
├── decodificar_con_motivo(prob, par, 0.6, 4, 4)   por estación: picos, 4 ranuras, bordes, W
│   └── _picos(curva, umbral)                 máximos locales con refinamiento subpíxel
└── consenso(estaciones, par, ...)            el mismo del método de rasgado
```

Un detalle de eficiencia: los perfiles de todas las estaciones se pasan a la red juntos, como un solo lote, de modo que la red se ejecuta una sola vez por fotograma. En un PC, con un solo núcleo, la red tarda unos 9 ms por fotograma; el resto del tiempo se va en la parte clásica compartida.

## 6.5 Los programas de terminal

Los tres programas se usan, en PowerShell y desde la carpeta del repositorio, así (el video va en `archivosEntrada\videos\`, y basta con escribir su nombre):

```text
py -3.12 scripts\generar_datos_perfilnet.py videoAncho1.mp4
py -3.12 scripts\entrenar_perfilnet.py archivosIntermedios\entrenamiento\perfiles_videoAncho1.npz
py -3.12 scripts\medir_ancho.py videoAncho1.mp4
```

Los dos primeros solo hacen falta para volver a entrenar (por ejemplo, con otro video o con etiquetas hechas a mano). El modelo nuevo queda en `archivosModelo/perfilnet_<fecha>.npz` y no reemplaza al que está en uso. Para medir basta el tercero, con el modelo ya entrenado; por defecto mide con los dos métodos, y PerfilNet da el ancho estimado. Sus opciones principales son:

| Opción | Qué hace |
|---|---|
| `--metodo` | `ambos` (por defecto), `perfilnet` o `rasgado`. |
| `--modelo archivo` | Modelo a usar (`archivosModelo/perfilnet.npz` por defecto). |
| `--cada N`, `--desde N`, `--max-fotogramas N` | Qué fotogramas procesar. |
| `--ventana N` | Cuántas medidas válidas usa el ancho estimado (10 por defecto). |
| `--etapas-cada N` | Cada cuántos fotogramas procesados se guardan las imágenes de las etapas (50 por defecto; 0: nunca). |
| `--sin-video` | No escribe el video anotado. |

Cada corrida deja en `archivosSalida/<corrida>/` el video anotado (figura 6; si los dos métodos difieren en más de 2 mm, la medida de rasgado sale en naranja), la tabla `anchos.csv` con una fila por fotograma (medida y motivo de rechazo de cada método y ancho estimado), un resumen, un mosaico de fotogramas y las gráficas (ancho en el tiempo, histograma, motivos de rechazo, PerfilNet contra rasgado y tiempos), juntas en `00_tablero.png`. En `archivosIntermedios/<corrida>/` quedan las imágenes de cada etapa para algunos fotogramas, entre ellas los perfiles de las estaciones con las tres probabilidades de la red, y la tabla `estaciones.csv`.

## 6.6 Las pruebas automáticas

El archivo `tests/test_perfilnet.py` comprueba que los gradientes calculados por retropropagación coinciden con los de diferencias finitas (lo que garantiza que el entrenamiento está bien programado); que la decodificación recupera el ancho correcto a partir de curvas de probabilidad ideales y, cuando rechaza una estación, dice por qué; que el aumento de datos mantiene las líneas dentro del perfil; que el modelo tiene menos de 10 000 parámetros y se guarda y se carga sin cambios; y que el modelo entrenado del repositorio carga y lee bien un perfil ideal.

# 7. Resultados

La tabla compara PerfilNet con el método de rasgado y con la otra red probada en el proyecto (una U-Net, que procesa recortes de la imagen en dos dimensiones y tiene 31 585 parámetros). El conjunto "video" son 988 fotogramas seguidos, uno de cada 5 desde el 19 755, que PerfilNet no vio al entrenar. "Fuera de rango" es la fracción de medidas fuera de 45 a 57 mm, con un nominal de 50 mm.

| | Rasgado | U-Net 2D | PerfilNet |
|---|---|---|---|
| Fotogramas con medida, 83 fotogramas sueltos | 22 (27 %) | 32 (39 %) | **38 (46 %)** |
| Fotogramas con medida, video | 148 (15 %) | 266 (27 %) | **260 (26 %)** |
| Rango del 5 % al 95 % de las medidas, video | 49.6–53.9 mm | 48.7–60.8 mm | **48.8–53.1 mm** |
| Fuera de rango, video | 1.4 % | 20.7 % | **0.8 %** |
| Diferencia con rasgado donde ambos miden, mediana (p90) | — | 1.55 (8.9) mm | **0.45 (1.6) mm** |
| Salto entre fotogramas seguidos, mediana (p90) | 0.40 (1.3) mm | 0.61 (5.4) mm | **0.48 (1.4) mm** |
| Tiempo por fotograma, un núcleo de PC | 36 ms | 65 ms | **38 ms** |
| Tamaño del modelo | — | 135 kB | **21 kB** |

En resumen, PerfilNet mide en 1.7 veces más fotogramas que el método de rasgado, con la misma estabilidad y con menos medidas fuera de rango, tarda lo mismo y su modelo es seis veces más pequeño que el de la U-Net. Por eso es, hoy, el mejor de los métodos probados.

Hay que leer estas cifras con cuidado: no tenemos todavía anchos medidos con metro, así que "fuera de rango" y "diferencia con rasgado" indican coherencia, no exactitud. Además, la red aprendió de su maestro, de modo que comparte sus posibles sesgos: si el método de rasgado ubicara los bordes sistemáticamente un poco hacia afuera, la red haría lo mismo.

# 8. Limitaciones

- **Hereda los límites del maestro.** Las etiquetas vienen del método de rasgado, así que la red nunca vio un ejemplo etiquetado de lo que ese método no sabe medir. Para superarlo hacen falta etiquetas hechas a mano, sobre todo en curvas, esquinas y defectos.
- **Un solo video.** Toda la información viene de `videoAncho1.mp4`: una mezcla, una iluminación, una altura de capa. Hay que probarla con otros videos antes de confiar en ella.
- **Sin medidas reales.** Falta grabar un tramo con anchos medidos con metro, incluyendo cordones más anchos y más angostos que 50 mm, para medir su exactitud real.
- **Depende de que haya ranuras.** Si el concreto no conserva las ranuras, ni el método de rasgado ni esta red pueden medir.
- **No probada en la Raspberry Pi.** Los tiempos son de un PC; en la Pi se espera que sea varias veces más lento, aunque, al no depender de bibliotecas pesadas, debería caber sin problema en su memoria.

# Referencias

- He, K., Zhang, X., Ren, S. y Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 1026–1034. [https://doi.org/10.1109/ICCV.2015.123](https://doi.org/10.1109/ICCV.2015.123) (Inicialización de los pesos para ReLU).
- Kazemian, A., Yuan, X., Davtalab, O. y Khoshnevis, B. (2019). Computer vision for real-time extrusion quality monitoring and control in robotic construction. *Automation in Construction*, 101, 92–98. [https://doi.org/10.1016/j.autcon.2019.01.022](https://doi.org/10.1016/j.autcon.2019.01.022) (Consenso de varias medidas y estabilidad en el tiempo).
- Kingma, D. P. y Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. [https://arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)
- Lee, D.-H. (2013). Pseudo-label: The simple and efficient semi-supervised learning method for deep neural networks. *ICML 2013 Workshop on Challenges in Representation Learning*. (Pseudo-etiquetas).
- Loshchilov, I. y Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations (ICLR)*. [https://arxiv.org/abs/1608.03983](https://arxiv.org/abs/1608.03983) (Tasa de aprendizaje en coseno).
- Rumelhart, D. E., Hinton, G. E. y Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. [https://doi.org/10.1038/323533a0](https://doi.org/10.1038/323533a0) (Retropropagación).
- Yu, F. y Koltun, V. (2016). Multi-scale context aggregation by dilated convolutions. *International Conference on Learning Representations (ICLR)*. [https://arxiv.org/abs/1511.07122](https://arxiv.org/abs/1511.07122) (Convoluciones dilatadas).
