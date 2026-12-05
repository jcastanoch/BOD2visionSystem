---
title: "El método de rasgado"
subtitle: "Cómo se mide el ancho del cordón de concreto con la cámara oblicua del cabezal, y cómo está programado"
date: "29 de noviembre de 2026, revisado el 5 de diciembre de 2026"
lang: es
---

# Para qué sirve este documento

Este documento explica, desde cero, el método con el que medimos el ancho del cordón de concreto en los videos de la cámara que va montada en el cabezal de la impresora, al que llamamos *método de rasgado*. Está escrito pensando en un lector que no conoce el tema: alguien que sabe matemáticas generales (derivadas, matrices, valores propios), pero que nunca ha trabajado con imágenes digitales ni con visión por computador. Por eso cada concepto se define la primera vez que aparece, cada paso del algoritmo se acompaña de la razón por la que se hace, y al final se describe con detalle cómo está organizado el código, de modo que alguien pueda abrir los archivos y reconocer en ellos cada una de las piezas que aquí se explican.

El documento tiene tres partes. La primera (secciones 1 a 3) cuenta el problema, la idea central del método y los conceptos de imágenes que se necesitan para entenderlo. La segunda (sección 4) recorre el algoritmo paso a paso sobre un fotograma real del video de impresión, con figuras de lo que ve el programa en cada etapa. La tercera (secciones 5 a 7) describe la implementación en Python, los resultados obtenidos y las limitaciones que todavía tiene.

# 1. El problema

La impresora deposita el concreto en forma de un cordón continuo, una especie de "chorizo" de concreto fresco que sale por la boquilla y que, capa sobre capa, va formando el muro. El ancho de ese cordón debe ser de 50 mm, y una de las metas del proyecto es medirlo mientras se imprime, para que un sistema de control pueda corregir el caudal de concreto o la velocidad del cabezal cuando el cordón sale más ancho o más angosto de lo debido.

La cámara está fija al cabezal, de modo que se mueve con la boquilla y siempre ve el cordón recién depositado desde la misma posición. Sin embargo, no lo mira desde arriba sino de lado y en diagonal, lo que se llama una *vista oblicua*: las cosas cercanas a la cámara se ven más grandes que las lejanas, y las líneas paralelas del cordón parecen converger, igual que los rieles de un tren en una fotografía. Además, el video del que disponemos es una grabación de la pantalla del navegador, comprimida y con un texto de fecha y hora sobreimpreso.

Los métodos de medición que se encuentran en la literatura, como los de Kazemian et al. (2019) y Barjuei et al. (2022), separan el cordón del piso por su color o por su brillo, y luego miden la distancia entre los dos bordes del cordón. En nuestros videos ese camino falla, porque el cordón y el piso tienen prácticamente el mismo tono de gris (en una escala de 0 a 255, el cordón promedia 149 y el piso 151), de manera que no hay un contraste que permita decidir dónde termina uno y empieza el otro.

La observación que hace posible el método de rasgado es otra: la boquilla de la impresora tiene un perfil que deja sobre la cara superior del cordón **cuatro ranuras longitudinales**, paralelas entre sí y separadas **10 mm**, mientras que las caras laterales del cordón quedan lisas. Esas ranuras se ven en la imagen como líneas oscuras finas y paralelas, y los dos bordes de la cara superior se ven también como líneas oscuras, porque allí la superficie se dobla y queda en sombra. En total, en un corte transversal de la cara superior hay seis líneas oscuras: un borde, cuatro ranuras y el otro borde. A ese dibujo de líneas finas, paralelas y regularmente espaciadas lo llamamos **rasgado**, y de ahí el nombre del método.

# 2. La idea central: las ranuras como regla

## 2.1 La fórmula

Si sabemos que las ranuras están separadas 10 mm en la realidad, y medimos en la imagen que están separadas $p$ píxeles, entonces, al menos cerca de ese lugar, cada píxel equivale a $10/p$ milímetros. Si en el mismo corte medimos que los dos bordes están separados $d$ píxeles, el ancho del cordón es

$$
W = 10\ \mathrm{mm} \cdot \frac{d}{p} .
$$

Por ejemplo, si las ranuras aparecen separadas $p = 10.0$ píxeles y los bordes $d = 51.8$ píxeles, el ancho es $W = 10 \cdot 51.8 / 10.0 = 51.8$ mm. La gran ventaja de esta fórmula es que no necesita saber a qué distancia está la cámara, con qué ángulo mira ni cuál es su lente: la escala sale de la misma imagen, como si en cada fotograma hubiera una regla dibujada sobre el cordón.

## 2.2 Por qué la perspectiva no estropea la medida

Uno podría objetar que, por la perspectiva, las distancias en la imagen no son proporcionales a las distancias reales, y que por lo tanto la fórmula anterior no tendría por qué valer. La respuesta precisa necesita dos definiciones y un teorema.

**Transformación afín.** Una transformación del plano $T(\mathbf{x}) = A\mathbf{x} + \mathbf{b}$, con $A$ una matriz $2 \times 2$ invertible y $\mathbf{b}$ un vector, se llama afín. Las transformaciones afines llevan rectas en rectas y rectas paralelas en rectas paralelas, y tienen una propiedad clave: si tres puntos $P, Q, R$ están sobre una misma recta, la razón de longitudes $\overline{PQ}/\overline{PR}$ es la misma antes y después de transformar. Esto se ve directamente: si $Q = P + s\,\mathbf{v}$ y $R = P + t\,\mathbf{v}$, entonces $T(Q) - T(P) = s\,A\mathbf{v}$ y $T(R) - T(P) = t\,A\mathbf{v}$, de modo que el cociente de longitudes es $|s|/|t|$ en ambos casos.

**Homografía.** Una cámara ideal (el modelo "estenopeico", de agujero) que mira un plano, como la cara superior del cordón, transforma ese plano en la imagen mediante una homografía, que en coordenadas es una función de la forma

$$
\mathbf{x} \mapsto \left( \frac{h_{11} X + h_{12} Y + h_{13}}{h_{31} X + h_{32} Y + h_{33}},\ \frac{h_{21} X + h_{22} Y + h_{23}}{h_{31} X + h_{32} Y + h_{33}} \right) .
$$

El denominador es lo que produce la perspectiva: hace que las cosas lejanas se encojan. Una homografía no conserva las razones de longitudes, pero es una función suave, y por el **teorema de Taylor** se aproxima, alrededor de cualquier punto, por su desarrollo de primer orden, que es justamente una transformación afín. El error de esa aproximación es de segundo orden: crece con el cuadrado del tamaño de la zona que se mira.

**Teorema de Tales (de las paralelas).** Si varias rectas paralelas cortan a dos rectas transversales, los segmentos que determinan sobre una transversal son proporcionales a los que determinan sobre la otra. En particular, si las paralelas están igualmente espaciadas, cortan cualquier transversal en segmentos iguales.

Con estas herramientas el argumento es el siguiente. Las hipótesis son dos:

1. La cara superior del cordón es, en la zona que se mide, un plano, y sobre ese plano los bordes y las ranuras son rectas paralelas, con las ranuras igualmente espaciadas a 10 mm.
2. En la zona del corte (unos 6 cm de cordón), la homografía de la cámara se puede reemplazar por su aproximación afín.

Tomemos un corte cualquiera que cruce el cordón, sea perpendicular a él o no. Por el teorema de Tales, sobre ese corte las ranuras quedan igualmente espaciadas; si el corte es oblicuo, las distancias se alargan, pero se alargan por el mismo factor para las ranuras y para los bordes (figura 1), así que el cociente $d/p$ medido sobre el corte en el plano del cordón es igual a $W/(10\ \mathrm{mm})$. Por la hipótesis 2, la cámara transforma ese corte de manera afín, y una transformación afín conserva las razones de longitudes sobre una recta; por lo tanto el cociente $d/p$ medido en la imagen es el mismo que en el cordón. De ahí la fórmula $W = 10\ \mathrm{mm} \cdot d/p$.

![Figura 1. Bordes (magenta) y ranuras (rojo) vistos desde arriba. Un corte perpendicular y uno oblicuo atraviesan las mismas seis líneas; en el oblicuo todas las distancias se alargan por el mismo factor, así que el cociente entre la distancia de borde a borde y la separación de las ranuras es el mismo.](fig6_tales.png){width=70%}

La hipótesis 2 es una aproximación, y su error es pequeño pero no nulo. Existe una versión exacta del cálculo, que usa la *homografía de la recta* $X = (a u + b)/(c u + 1)$ y el hecho de que la **razón doble** de cuatro puntos alineados no cambia con la perspectiva. Se programó y se probó: en nuestros videos cambia el ancho en unos 0.3 mm (0.6 %), menos que el ruido de la medida, y por eso no se incluyó en la versión final del código.

# 3. Conceptos de imágenes que se necesitan

**Imagen digital.** Para el computador, una imagen en escala de grises es una matriz de números $I(y, x)$: la fila $y$ y la columna $x$ identifican un píxel, y el número, entre 0 (negro) y 255 (blanco), es su brillo. Una imagen en color tiene tres matrices (rojo, verde y azul), y para este método se convierten en una sola de grises con un promedio ponderado. Conviene pensar la imagen como una función $I(x, y)$ de dos variables que solo conocemos en los puntos de una malla.

**Suavizado gaussiano.** Para quitar el ruido de una imagen se reemplaza cada píxel por un promedio ponderado de sus vecinos, con pesos que siguen una campana de Gauss, $G_\sigma(x, y) \propto \exp\!\left(-(x^2 + y^2)/(2\sigma^2)\right)$. Esa operación se llama convolución y se escribe $G_\sigma * I$. El parámetro $\sigma$, en píxeles, dice qué tan ancho es el promedio: con $\sigma$ pequeño se conservan los detalles finos, con $\sigma$ grande solo quedan las variaciones lentas.

**Derivadas de una imagen.** Como la imagen solo se conoce en una malla, sus derivadas se aproximan con diferencias entre píxeles vecinos. El programa usa el operador de Sobel, que calcula diferencias en una ventana de $3 \times 3$ píxeles y las promedia un poco para que sean menos ruidosas. Con él se obtienen la primera derivada en $x$ ($I_x$), la segunda en $x$ ($I_{xx}$), la mixta ($I_{xy}$), y así sucesivamente.

**Interpolación bilineal.** A veces hay que leer el brillo en un punto que no cae exactamente en un píxel, por ejemplo en $(10.3,\ 20.7)$. La interpolación bilineal toma los cuatro píxeles que rodean ese punto y promedia sus valores con pesos proporcionales a la cercanía. Esto permite "trazar" una línea en cualquier dirección sobre la imagen y leer el brillo a lo largo de ella.

**Subpíxel.** Un píxel de la imagen de trabajo corresponde, en el cordón, a aproximadamente 1 mm. Si las posiciones de las líneas solo se conocieran en píxeles enteros, el ancho tendría errores de hasta un par de milímetros. Por eso el método refina cada posición a una fracción de píxel, como se explica en la sección 4.6.

# 4. El algoritmo paso a paso

El método procesa cada fotograma de manera independiente, sin usar los fotogramas anteriores, y produce una de dos respuestas: un ancho en milímetros, o un rechazo con su motivo. Un principio de diseño atraviesa todo el algoritmo: **es preferible rechazar un fotograma que entregar una medida equivocada**, porque un sistema de control que recibe una medida falsa reacciona mal, mientras que uno que no recibe medida simplemente espera la siguiente. Por eso cada paso incluye pruebas que, si fallan, descartan la medida.

Las figuras de esta sección se hicieron con el fotograma 2 100 del video `videoAncho1.mp4`, en el que el cordón recién depositado sale de la boquilla hacia la derecha.

## 4.1 Preparación de la imagen

El fotograma original tiene $1920 \times 1080$ píxeles. Lo primero es reducirlo a 960 píxeles de ancho ($960 \times 540$), porque las ranuras siguen viéndose bien a esa resolución y el cálculo es cuatro veces más rápido; la reducción se hace promediando bloques de píxeles (`INTER_AREA` en OpenCV), que es la forma de reducir sin crear artefactos. Después se convierte a gris.

Luego se marca qué partes de la imagen son útiles. La grabación de pantalla tiene franjas negras arriba y abajo, que se detectan como las filas cuyo brillo medio es menor que 15, y la cámara escribe en la esquina inferior izquierda el texto "Camera 01 / COBOD BOD2" y la fecha; esa zona, definida como una fracción fija de la imagen, también se ignora. Todo lo que está marcado como no útil se pone en cero en los mapas de los pasos siguientes, para que no se confunda con ranuras.

Por último, el método necesita saber dónde está la punta de la boquilla, porque es allí donde se encuentra el cordón recién depositado, que es el que interesa medir. Como la cámara está fija al cabezal, la punta aparece siempre en el mismo lugar de la imagen, que se da como fracción del ancho y del alto: $(0.182,\ 0.639)$, es decir, el píxel $(175,\ 345)$ de la imagen de trabajo. Alrededor de ese punto se toma un recuadro de unos 244 píxeles de radio, y los mapas del paso siguiente solo se calculan dentro de él, lo que reduce el tiempo de cálculo a la mitad.

![Figura 2. Preparación. En rojo, las zonas que se ignoran (franjas negras de la grabación y texto de la cámara). La cruz magenta es la punta de la boquilla, los círculos amarillos delimitan el anillo donde se buscarán las estaciones (sección 4.4) y el rectángulo cian es el recorte donde se calculan los mapas.](fig1_preparacion.png){width=85%}

## 4.2 Dónde hay líneas oscuras: la matriz hessiana

Para encontrar las ranuras hay que resaltar las líneas oscuras y finas de la imagen. La herramienta es la **matriz hessiana**, la matriz de segundas derivadas de la imagen suavizada $I_s = G_{1.6} * I$:

$$
H(x, y) = \begin{pmatrix} I_{xx} & I_{xy} \\ I_{xy} & I_{yy} \end{pmatrix} .
$$

Para entender por qué sirve, pensemos en una sola dimensión. Si recorremos la imagen cruzando una ranura, el brillo baja hasta un mínimo en el centro de la ranura y vuelve a subir: el perfil tiene forma de valle, y en el fondo de un valle la segunda derivada es positiva y grande (la curva es convexa). Si en cambio recorremos la ranura a lo largo, el brillo casi no cambia y la segunda derivada es casi cero. En dos dimensiones, la hessiana resume la curvatura en todas las direcciones a la vez, y lo hace de una forma muy ordenada gracias al siguiente resultado.

**Teorema espectral (para matrices simétricas reales).** Si $H$ es una matriz real y simétrica de $n \times n$, entonces todos sus valores propios son reales y existe una base ortonormal de $\mathbb{R}^n$ formada por vectores propios de $H$.

Como $I_{xy} = I_{yx}$ cuando la imagen suavizada tiene segundas derivadas continuas (teorema de Schwarz), la hessiana es simétrica. Por el teorema espectral tiene dos valores propios reales $\lambda_1 \geq \lambda_2$ con vectores propios perpendiculares: $\lambda_1$ es la mayor curvatura y su vector propio indica la dirección en que se da; $\lambda_2$ es la menor curvatura, en la dirección perpendicular. Para una matriz $2 \times 2$ los valores propios tienen fórmula cerrada,

$$
\lambda_1 = \frac{I_{xx} + I_{yy} + \sqrt{(I_{xx} - I_{yy})^2 + 4 I_{xy}^2}}{2} .
$$

En el centro de una ranura, $\lambda_1$ es grande y positivo (la curvatura del valle, cruzando la ranura) y $\lambda_2$ es casi cero (a lo largo). Por eso el **mapa de valles** se define como $R = \max(\lambda_1, 0)$: vale mucho en las líneas oscuras y poco en el resto. El suavizado previo con $\sigma = 1.6$ píxeles se eligió del tamaño de las ranuras, que en la imagen miden 3 a 4 píxeles de ancho, para que el método responda a ellas y no al ruido de grano fino.

Finalmente $R$ se normaliza dividiéndolo por su percentil 99 dentro de la zona útil (el valor que solo supera el 1 % de los píxeles) y se recorta al intervalo $[0, 1]$. Así el mapa no depende de la iluminación ni del contraste de cada fotograma: un 1 significa "tan oscuro y marcado como las líneas más marcadas de esta imagen".

## 4.3 Dónde hay líneas paralelas, y hacia dónde van: el tensor de estructura

El mapa de valles responde a cualquier línea oscura: ranuras, pero también el contorno de la boquilla, grietas del piso o manchas. Lo que distingue a la zona de ranuras es que allí hay **muchas líneas paralelas** juntas. Para medir eso se usa el **tensor de estructura** del mapa de valles,

$$
J = G_\rho * \left( \nabla R \, \nabla R^{\mathsf{T}} \right) = \begin{pmatrix} G_\rho * R_x^2 & G_\rho * R_x R_y \\ G_\rho * R_x R_y & G_\rho * R_y^2 \end{pmatrix} ,
$$

donde $\nabla R = (R_x, R_y)$ es el gradiente de $R$ (calculado tras un suavizado leve de $\sigma = 1$) y $G_\rho$, con $\rho = 7$ píxeles, promedia sobre una vecindad del tamaño de varias ranuras.

El gradiente de una imagen apunta en la dirección en que el brillo cambia más rápido, que en una zona de líneas es la dirección perpendicular a ellas. Si en una vecindad todas las líneas son paralelas, todos los gradientes apuntan en la misma dirección (o en la opuesta, que para esto da igual), y su promedio "se refuerza"; si las líneas van en direcciones diversas, los gradientes se reparten y su promedio no favorece ninguna. El tensor $J$ es la forma correcta de hacer ese promedio, porque al multiplicar el gradiente por sí mismo, $\nabla R \, \nabla R^{\mathsf{T}}$, un vector y su opuesto dan la misma matriz, y por lo tanto no se cancelan.

$J$ es simétrica y además **semidefinida positiva**: para cualquier vector $\mathbf{v}$, $\mathbf{v}^{\mathsf{T}} J \mathbf{v} = G_\rho * (\nabla R \cdot \mathbf{v})^2 \geq 0$, porque es un promedio con pesos positivos de cuadrados. Por el teorema espectral tiene dos valores propios reales $\mu_1 \geq \mu_2 \geq 0$, con vectores propios perpendiculares, y con ellos se obtienen dos cosas:

- **La dirección.** El vector propio de $\mu_1$ es la dirección en que más cambia $R$, es decir, la **normal a las ranuras**: la dirección en que hay que cruzar el cordón para medir su ancho. Su ángulo tiene la fórmula cerrada $\theta = \tfrac{1}{2} \operatorname{atan2}\!\left(2 J_{xy},\ J_{xx} - J_{yy}\right)$.
- **La coherencia.** El número $c = (\mu_1 - \mu_2)/(\mu_1 + \mu_2)$, que está entre 0 y 1, mide qué tan ordenada es la zona. Si todas las líneas son paralelas, casi toda la variación está en una sola dirección, $\mu_2 \approx 0$ y $c \approx 1$; si no hay una dirección preferida, $\mu_1 \approx \mu_2$ y $c \approx 0$.

Con esto el **mapa de rasgado** se define como $m = c \cdot \min(\bar{R}/0.25,\ 1)$, donde $\bar{R} = G_7 * R$ es la densidad local de valles. El factor de densidad evita que una zona lisa con un poco de ruido ordenado reciba una coherencia alta por casualidad: para que $m$ sea grande hace falta, a la vez, que haya muchas líneas oscuras y que sean paralelas. La figura 3 muestra los tres mapas: en el último, la zona de ranuras del cordón se ilumina claramente y las flechas blancas (la dirección $\theta$) apuntan de través al cordón.

![Figura 3. a) Imagen en gris dentro del recorte. b) Mapa de valles $R$: se iluminan las ranuras, pero también el contorno de la boquilla y otras líneas. c) Mapa de rasgado $m$: solo queda la zona con muchas líneas paralelas; las flechas muestran la dirección normal $\theta$, que es la dirección en que se cruzará el cordón.](fig2_mapas.png){width=100%}

## 4.4 Estaciones: dónde medir

En vez de medir el cordón en un solo lugar, el método lo mide en muchos lugares cercanos, llamados **estaciones**, y luego exige que esas medidas coincidan. Las estaciones se eligen así:

1. Se toma una malla de puntos separados 12 píxeles en toda la imagen.
2. Se conservan los puntos que están dentro de un anillo alrededor de la punta de la boquilla, entre 35 y 140 píxeles de distancia. El radio mínimo evita la zona tapada por la propia boquilla, y el máximo evita medir cordones viejos lejanos.
3. Se conservan los puntos donde el rasgado $m$ es mayor que 0.35.
4. Se descartan los puntos cuya dirección difiere más de 12° de la dirección media de sus vecinos a menos de 30 píxeles. Esto elimina estaciones en esquinas y curvas cerradas, donde un corte recto cruzaría el cordón en diagonal.
5. Se ordenan de la más cercana a la boquilla a la más lejana.

En el paso 4 hay una sutileza: las direcciones no tienen sentido, de modo que un ángulo de 0° y uno de 180° representan la misma dirección, y el promedio ingenuo de ellos (90°) sería absurdo. La solución estándar es promediar los **ángulos dobles**: se suman los vectores $(\cos 2\theta_i,\ \sin 2\theta_i)$ de los vecinos, se toma el ángulo del resultado y se divide por dos. Con ángulos dobles, 0° y 180° se convierten en 0° y 360°, que son el mismo vector, y el promedio funciona. La diferencia entre dos direcciones se mide de forma análoga, módulo 180°.

![Figura 4. Estaciones en el fotograma de ejemplo. Puntos grises: posiciones del anillo sin rasgado suficiente. Cruces naranjas: descartadas porque su dirección no coincide con la de sus vecinas. Círculos rojos: candidatas cuyo perfil no pasó las pruebas de la sección 4.6. Puntos verdes: estaciones que entraron al consenso de la sección 4.7.](fig3_estaciones.png){width=85%}

## 4.5 La franja y el perfil de brillo

En cada estación se traza un corte que cruza el cordón en la dirección normal $\mathbf{n} = (\cos\theta,\ \sin\theta)$. Pero un solo corte de un píxel de grosor es muy ruidoso, así que se toma una **franja**: 25 cortes paralelos, separados un píxel a lo largo del cordón (en la dirección tangente $\mathbf{t} = (-\sin\theta,\ \cos\theta)$), cada uno de 161 muestras, desde $-80$ hasta $+80$ píxeles alrededor de la estación. Las muestras se leen con interpolación bilineal (función `cv2.remap`), y el resultado es una pequeña imagen "enderezada" de $25 \times 161$ en la que el cordón cruza siempre de izquierda a derecha y las ranuras aparecen como bandas verticales (figura 5a).

Antes de usar la franja se hace una prueba de calidad: se divide en su mitad superior y su mitad inferior, se promedian las filas de cada mitad, se le quita a cada promedio su tendencia lenta (su versión suavizada con $\sigma = 8$) y se calcula la correlación entre los dos resultados, $\sum a_1 a_2 / \sqrt{\sum a_1^2 \sum a_2^2}$. Si las dos mitades ven el mismo patrón de ranuras, la correlación es cercana a 1; si la franja cruza algo que cambia a lo largo (el final del cordón, la sombra de la boquilla, una grieta), las mitades difieren y la correlación baja. Se exige una correlación de al menos 0.6.

Si la franja pasa la prueba, se promedian sus 25 filas y se obtiene el **perfil de brillo** $p(u)$, una función de una variable: el brillo a lo largo del corte, en función de la posición $u$ en píxeles (figura 5b). Promediar 25 filas reduce el ruido aleatorio unas $\sqrt{25} = 5$ veces.

## 4.6 Lectura del perfil: bordes y ranuras

Esta es la parte central del método: a partir del perfil hay que decidir dónde están exactamente los dos bordes y las cuatro ranuras. Se hace en siete pasos.

**1. Profundidad de valle.** El perfil se suaviza levemente ($\sigma = 1$) para quitar el ruido de píxel, y se le resta a su versión muy suavizada ($\sigma = 8$):

$$
v(u) = (G_8 * p)(u) - p(u) .
$$

La versión muy suavizada representa el brillo "de fondo" alrededor de cada punto, sin las ranuras; restarle el perfil deja un número positivo donde el perfil está por debajo de su entorno, es decir, en las líneas oscuras. Esta resta además elimina el efecto de que un lado del cordón esté más iluminado que el otro (en la figura 5b, el lado derecho es más claro), porque la tendencia lenta se cancela.

**2. Mínimos del perfil (máximos de $v$).** Se buscan los puntos $i$ donde $v$ es un máximo local en una vecindad de dos muestras a cada lado, es decir, $v_i \geq v_{i-1}$, $v_i > v_{i+1}$, $v_i \geq v_{i-2}$ y $v_i > v_{i+2}$. Los que superan un umbral de $\max(2,\ 0.35 \cdot \max_j v_j)$ son **valles fuertes**, candidatos a ranura; si dos valles fuertes están a menos de 5 píxeles, se queda el más profundo, porque dos ranuras reales nunca están tan juntas. Por separado se guardan los **valles débiles**, los que superan solo $v > 1$, que serán candidatos a borde: los bordes suelen ser menos marcados que las ranuras.

**3. El grupo regular.** Entre los valles fuertes se busca la secuencia consecutiva más larga cuyas separaciones sean regulares, es decir, cuyo **coeficiente de variación** (desviación estándar dividida por la media de las separaciones) sea menor que 0.25. La búsqueda es exhaustiva: se prueban todos los pares de inicio y fin, lo que con 5 a 15 candidatos cuesta menos de un milisegundo. La idea es que las cuatro ranuras, por ser equidistantes, forman un grupo regular, mientras que una grieta o una sombra caen en una posición arbitraria y rompen la regularidad. Si el grupo tiene menos de 4 líneas, la estación se descarta.

**4. Los bordes.** Con la separación provisional $p$ (la mediana de las separaciones del grupo), se busca a cada lado del grupo el valle débil más cercano que esté entre $0.4p$ y $2.5p$ más allá de la última línea, y se añade; se repite mientras el total no pase de 6 líneas. Esto permite que el borde se encuentre aunque sea más débil que las ranuras, pero a una distancia razonable de ellas.

**5. Exactamente seis líneas.** Si al terminar no hay exactamente $4 + 2 = 6$ líneas, la estación se descarta. Esta condición es la más importante del método: la boquilla deja exactamente cuatro ranuras, así que un perfil con más líneas regulares no puede ser un solo cordón (puede ser, por ejemplo, la pared de capas apiladas, cuyas juntas entre capas también parecen ranuras), y uno con menos no tiene la información necesaria.

**6. Posición subpíxel.** Cada línea se conoce hasta ahora en un índice entero $i$. Para afinarla se ajusta una parábola por los tres valores $v_{i-1}$, $v_i$ y $v_{i+1}$ y se toma su vértice. Si la parábola es $q(s) = \alpha s^2 + \beta s + \gamma$ con $s$ medido desde $i$, las condiciones $q(-1) = v_{i-1}$, $q(0) = v_i$ y $q(1) = v_{i+1}$ dan $\alpha = (v_{i-1} - 2v_i + v_{i+1})/2$ y $\beta = (v_{i+1} - v_{i-1})/2$, y el vértice $s^* = -\beta/(2\alpha)$ queda en

$$
u^* = i + \frac{1}{2} \cdot \frac{v_{i-1} - v_{i+1}}{v_{i-1} - 2 v_i + v_{i+1}} .
$$

Como $v_i$ es un máximo, el denominador es negativo y $u^*$ queda entre $i - 1/2$ e $i + 1/2$. Este refinamiento lleva el error de posición de alrededor de medio píxel a una décima de píxel.

**7. Comprobaciones finales y ancho.** Con las posiciones refinadas $u_0 < u_1 < \dots < u_5$ se recalculan las separaciones de las cuatro ranuras ($u_2 - u_1$, $u_3 - u_2$, $u_4 - u_3$); su coeficiente de variación debe ser como mucho 0.2, y su media $p$ debe estar entre 5 y 16 píxeles, que es el rango posible para la cámara y la geometría de la máquina. Si todo se cumple, la estación da el ancho

$$
W = 10\ \mathrm{mm} \cdot \frac{u_5 - u_0}{p} .
$$

![Figura 5. Lectura de un perfil del fotograma de ejemplo. a) Franja enderezada: cada fila cruza el cordón; se ven las cuatro ranuras y los dos bordes como bandas oscuras. b) Perfil promedio $p(u)$ y su tendencia lenta (línea azul). c) Profundidad de valle $v(u)$: triángulos rojos, valles fuertes; círculos naranjas, valles débiles; líneas verticales, las seis líneas elegidas (magenta, bordes; rojo, ranuras). Resultado: $p = 10.0$ px y $W = 51.8$ mm.](fig4_perfil.png){width=95%}

## 4.7 Consenso entre estaciones

Cada estación que pasó todas las pruebas aporta un ancho. Para que el fotograma se acepte, esas medidas tienen que coincidir:

1. Si hay menos de 4 estaciones válidas, el fotograma se rechaza con el motivo **"pocas estaciones"**.
2. Se calcula la mediana de los anchos, y se conservan las estaciones cuyo ancho difiere de ella menos de un 10 %.
3. Si quedan menos de 4, o menos del 60 % de las válidas, el fotograma se rechaza con el motivo **"sin consenso"**: las estaciones vieron cosas distintas y no hay una medida confiable.
4. Si no, el ancho del fotograma es la **mediana** de las estaciones que coinciden, y se informa también su desviación estándar como indicador de dispersión.

Se usa la mediana y no el promedio porque la mediana es robusta: una o dos estaciones equivocadas no la mueven, mientras que pueden arrastrar un promedio. Hay un tercer motivo de rechazo, **"sin rasgado"**, que aparece antes, cuando no hay ningún punto del anillo con rasgado suficiente (por ejemplo, porque no hay cordón fresco cerca de la boquilla).

En el fotograma de ejemplo hubo 65 estaciones candidatas, 33 válidas, y las 33 coincidieron; el resultado es $W = 52.2$ mm (figura 6).

![Figura 6. Resultado sobre el fotograma de ejemplo, como lo dibuja el programa. Arriba, el ancho del fotograma, su dispersión y el número de estaciones del consenso. Sobre el cordón, seis de las estaciones: la línea verde es el corte medido, los puntos magenta los bordes y los rojos las ranuras. El círculo magenta marca la punta de la boquilla.](fig5_resultado.png){width=80%}

# 5. Cómo está programado

## 5.1 Dónde está el código y qué necesita

El método está en el repositorio del proyecto, `BOD2visionSystem`, escrito en Python. Solo necesita dos bibliotecas: **NumPy**, para las operaciones con matrices, y **OpenCV** (`cv2`), para leer videos e imágenes, suavizar, derivar e interpolar (Matplotlib se usa solo para las gráficas de los resultados). No usa redes neuronales ni bibliotecas pesadas, de modo que puede correr en una Raspberry Pi. Los archivos que tienen que ver con este método son:

| Archivo | Qué contiene |
|---|---|
| `argos_vision/rasgado.py` | El método completo: parámetros, mapas, estaciones, lectura de perfiles y consenso. |
| `argos_vision/corrida.py` | La función `correr`, que procesa un video entero y escribe todas las salidas. |
| `argos_vision/visual.py`, `argos_vision/graficas.py` | Las imágenes de cada etapa, el fotograma anotado y las gráficas. |
| `scripts/medir_ancho.py` | El programa que se ejecuta desde la terminal sobre un video o una carpeta de imágenes. |
| `tests/test_rasgado.py` | Pruebas automáticas con perfiles e imágenes sintéticas. |

Todos los nombres del código están en español, y las funciones cuyo nombre empieza por guion bajo (por ejemplo `_valles`) son internas: el módulo las usa, pero no están pensadas para llamarse desde fuera.

## 5.2 Las estructuras de datos

El módulo define cuatro *clases de datos* (`@dataclass` de Python), que son simplemente registros con campos con nombre.

**`ParametrosRasgado`** reúne todos los números ajustables del método, con sus valores por defecto. Tenerlos en un solo lugar permite cambiarlos sin tocar el algoritmo, y deja claro cuáles son las decisiones de diseño:

| Campo | Valor | Significado |
|---|---|---|
| `paso_mm` | 10.0 | Separación real entre ranuras, en mm. |
| `n_surcos` | 4 | Número de ranuras que deja la boquilla. |
| `ancho_trabajo` | 960 | Ancho en píxeles al que se reduce el fotograma. |
| `boquilla` | (0.182, 0.639) | Punta de la boquilla, como fracción del ancho y del alto. |
| `radio_min`, `radio_max` | 35, 140 | Anillo de búsqueda de estaciones, en píxeles. |
| `malla_px` | 12 | Separación de la malla de estaciones. |
| `umbral_rasgado` | 0.35 | Rasgado mínimo para que un punto sea candidato. |
| `esp_px` | (5, 16) | Rango admisible de la separación entre ranuras, en píxeles. |
| `semiancho_perfil`, `semilargo_perfil` | 80, 12 | Media longitud del corte (161 muestras) y media anchura de la franja (25 filas). |
| `min_correlacion` | 0.6 | Correlación mínima entre las dos mitades de la franja. |
| `min_estaciones` | 4 | Estaciones mínimas para aceptar un fotograma. |
| `tolerancia_rel` | 0.10 | Diferencia máxima con la mediana para entrar al consenso. |
| `fraccion_consenso` | 0.6 | Fracción mínima de estaciones válidas que deben coincidir. |
| `zona_texto` | (0, 0.76, 0.30, 1) | Recuadro del texto de la cámara que se ignora. |
| `sigma_valle` | 1.6 | Suavizado antes de la hessiana. |
| `recorte` | verdadero | Calcular los mapas solo alrededor de la boquilla. |
| `max_dif_direccion`, `radio_vecinas` | 12°, 30 px | Descarte de estaciones en curvas y esquinas. |
| `franja_curva`, `max_giro` | falso, 15° | Franja que sigue la curva (la usa PerfilNet; en el método de rasgado está apagada). |

**`Estacion`** guarda lo que se midió en una estación: su punto en la imagen, la dirección normal, las posiciones de las seis líneas a lo largo del corte, la separación $p$ y el ancho.

**`Lectura`** es el resultado de leer un solo perfil: el ancho y las seis líneas si la lectura es válida, o el motivo por el que se rechazó (por ejemplo "pocas ranuras regulares", "5 líneas (se esperan 6)" o "ranuras irregulares"). Guardar el motivo de cada estación permite dibujar, en las imágenes de las etapas, por qué se descartó cada una.

**`Resultado`** es lo que devuelve la medición de un fotograma, y es la misma clase para los dos métodos: si es válido, el motivo del rechazo si no lo es, el ancho, su desviación, la separación mediana, la lista de estaciones del consenso, el número de estaciones válidas, la escala entre la imagen original y la de trabajo, y el método que lo produjo. Los motivos de rechazo de un fotograma son cuatro, y están en el diccionario `MOTIVOS`: `sin_imagen` (imagen negra), `sin_rasgado` (no hay ranuras paralelas cerca de la boquilla), `pocas_estaciones` y `sin_consenso`.

## 5.3 Las funciones y cómo se llaman entre sí

La función principal es `medir_fotograma(imagen, par, diag)`. Recibe un fotograma tal como lo entrega OpenCV (una matriz de $1080 \times 1920 \times 3$) y unos parámetros, y devuelve un `Resultado`. El argumento opcional `diag` es un diccionario vacío que, si se pasa, la función llena con todo lo que calcula por el camino (la imagen en gris, el mapa de valles, la coherencia, el mapa de rasgado, la malla con el estado de cada punto, la lectura de cada estación y el consenso); con eso se dibujan las imágenes de las etapas. Internamente el flujo es este:

```text
medir_fotograma(imagen, par, diag)
├── estaciones_candidatas(imagen, par)          secciones 4.1 a 4.5
│   ├── preparar(imagen, par)                   reducción, gris y zonas útiles
│   │   └── _franjas_utiles(g)                  sin franjas negras
│   ├── mapa_rasgado(g, util, par)              mapa m y ángulo θ
│   │   ├── _valles(g, sigma)                   hessiana → R
│   │   └── _tensor(R)                          tensor de estructura → coherencia, θ
│   ├── _dif_angular(a, b)                      descarte de curvas (ángulos dobles)
│   └── _franja(g, punto, normal, ...)          franja enderezada con cv2.remap
├── correlacion_mitades(franja)                 sección 4.5
├── leer_perfil(perfil, par)                    sección 4.6
│   ├── _ranuras(perfil)                        v(u), valles fuertes y débiles
│   │   ├── _suave(z, s)                        suavizado gaussiano 1D
│   │   └── _minimos(d, umbral)                 máximos locales de v
│   ├── _grupo_regular(idx)                     grupo regular más largo
│   └── _subpixel(d, i)                         vértice de la parábola
└── consenso(estaciones, par, ...)              sección 4.7
```

Las funciones `estaciones_candidatas` y `consenso` merecen un comentario aparte: son las partes que el método de rasgado comparte con la red neuronal compacta del proyecto (PerfilNet). Las dos usan exactamente las mismas estaciones, las mismas franjas y el mismo consenso; la diferencia está en cómo leen el perfil, que en este método se hace con las reglas de la sección 4.6 y en la red con una convolución aprendida. Tener esas partes en una sola función asegura que la comparación entre los dos métodos sea justa.

Algunas de las funciones son tan cortas que vale la pena verlas completas, porque son la traducción directa de las fórmulas. El mapa de valles (sección 4.2) es:

```python
def _valles(g, s):
    gs = cv2.GaussianBlur(g, (0, 0), s)                 # I_s = G_σ * I
    dxx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3)      # I_xx
    dyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3)      # I_yy
    dxy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3)      # I_xy
    l1 = (dxx + dyy + np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)) / 2   # λ1
    return np.maximum(l1, 0)                            # R = max(λ1, 0)
```

El tensor de estructura (sección 4.3) es:

```python
def _tensor(f, s_grad=1.0, s_int=7.0):
    fs = cv2.GaussianBlur(f, (0, 0), s_grad)
    gx = cv2.Sobel(fs, cv2.CV_32F, 1, 0, ksize=3)       # R_x
    gy = cv2.Sobel(fs, cv2.CV_32F, 0, 1, ksize=3)       # R_y
    jxx, jxy, jyy = [cv2.GaussianBlur(a, (0, 0), s_int) for a in (gx * gx, gx * gy, gy * gy)]
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)       # μ1 − μ2
    coh = d / (jxx + jyy + 1e-6)                        # (μ1 − μ2) / (μ1 + μ2)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)         # θ, normal a las ranuras
    return coh, ang
```

Aquí se usa que la traza de $J$ es $\mu_1 + \mu_2$ y que $\mu_1 - \mu_2 = \sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}$, lo que evita calcular los valores propios uno por uno. El término `1e-6` evita dividir por cero en las zonas completamente lisas.

Y el refinamiento subpíxel (sección 4.6, paso 6) es:

```python
def _subpixel(d, i):
    a, b, c = d[i - 1], d[i], d[i + 1]
    den = a - 2 * b + c
    return float(i) if den >= 0 else i + 0.5 * (a - c) / den
```

La condición `den >= 0` protege el caso degenerado en que los tres puntos no forman un máximo (la parábola no tendría vértice máximo); entonces se conserva la posición entera.

Todas estas operaciones trabajan sobre matrices completas de NumPy y OpenCV, sin recorrer los píxeles uno por uno en Python, lo que las hace rápidas. Los únicos ciclos en Python son los que recorren las estaciones (unas decenas por fotograma) y los candidatos de cada perfil (unos pocos).

## 5.4 El programa de terminal y lo que deja

El archivo `scripts/medir_ancho.py` es el que se ejecuta para medir un video completo. Corre los dos métodos (o solo uno, con `--metodo rasgado`) llamando a la función `correr` de `argos_vision/corrida.py`, que lee los fotogramas uno a uno sin cargar el video entero en memoria, mide cada uno, imprime una línea por fotograma y al final escribe todas las salidas. Un ejemplo de uso, en PowerShell desde la carpeta del repositorio y con el video guardado en `archivosEntrada\videos\`, es:

```text
py -3.12 scripts\medir_ancho.py videoAncho1.mp4 --metodo rasgado --cada 5
```

Las opciones principales son:

| Opción | Qué hace |
|---|---|
| `fuente` | Video, carpeta de fotogramas o patrón de imágenes entre comillas. Si no se encuentra tal cual, se busca en `archivosEntrada/videos/`. |
| `--metodo` | `ambos` (por defecto), `rasgado` o `perfilnet`. |
| `--cada N` | Procesa uno de cada N fotogramas (5 por defecto). |
| `--desde N` | Empieza en el fotograma N. |
| `--max-fotogramas N` | Se detiene tras N fotogramas (0: todos). |
| `--paso-mm`, `--surcos`, `--boquilla` | Cambian la geometría de la boquilla y la posición de su punta. |
| `--objetivo-mm` | Ancho nominal, para las gráficas y el resumen (50 mm por defecto). |
| `--etapas-cada N` | Cada cuántos fotogramas procesados se guardan las imágenes de las etapas (50 por defecto; 0: nunca). |
| `--sin-video` | No escribe el video anotado. |

Cada corrida recibe un nombre con la fecha, la hora, el video y los métodos, y deja sus resultados en `archivosSalida/<corrida>/`: el video anotado, la tabla `anchos.csv` (una fila por fotograma, con la medida, la desviación, la separación entre ranuras, el número de estaciones, el motivo de rechazo y el tiempo de cada método), un resumen en texto, un mosaico de fotogramas anotados y las gráficas del ancho en el tiempo, su histograma, los motivos de rechazo y los tiempos, juntas en `00_tablero.png`. En `archivosIntermedios/<corrida>/` quedan, para algunos fotogramas, una imagen por cada etapa de la sección 4 (entrada, valles, dirección, mapa de rasgado, estaciones, lectura de cada estación, perfiles, consenso y resultado), la tabla `estaciones.csv` con cada estación de cada fotograma y los parámetros usados.

Desde otro programa de Python, el método se usa en tres líneas:

```python
import cv2
from argos_vision.rasgado import ParametrosRasgado, medir_fotograma
r = medir_fotograma(cv2.imread("fotograma.jpg"), ParametrosRasgado())
print(r.ancho_mm if r.valido else r.motivo)
```

## 5.5 Las pruebas automáticas

Las pruebas comprueban el método en casos donde la respuesta correcta se conoce de antemano, y se ejecutan con `py -3.12 -m pytest tests`. Las de `tests/test_rasgado.py` construyen perfiles sintéticos, con ranuras y bordes en posiciones conocidas, ruido y un lado más claro como en la vista oblicua, y verifican que `ancho_de_perfil` recupera el ancho correcto con menos de 1.5 mm de error y la separación con menos de 0.5 píxeles; que rechaza un perfil con seis ranuras en vez de cuatro, y dice por qué; que rechaza una imagen de puro ruido sin cordón; que la diferencia angular se calcula módulo 180°; que la franja curva coincide con la recta en un cordón recto y mide el giro en una curva; y que el diccionario de diagnóstico guarda todas las etapas.

# 6. Resultados

Sobre los 83 fotogramas sueltos del video de prueba (uno de cada 300), el método aceptó 22, con un ancho de $51.2 \pm 1.4$ mm (mediana y desviación estándar entre fotogramas), y no aceptó ninguno de los fotogramas en que todavía no se estaba imprimiendo. Sobre 988 fotogramas seguidos del tramo final del video (uno de cada 5), aceptó 148, es decir, el 15 %, y solo el 1.4 % de sus medidas cayó fuera del intervalo de 45 a 57 mm. Con el recorte alrededor de la boquilla, tarda unos 36 ms por fotograma en un solo núcleo de un PC; sin él, unos 72 ms.

El nominal del cordón es 50 mm y el método mide en promedio 51.2 mm. Esa diferencia de 1.2 mm puede ser real (el cordón puede salir algo más ancho que el nominal) o un sesgo del método, por ejemplo si los bordes que encuentra no coinciden exactamente con el borde físico de la cara superior. Para saberlo hace falta comparar con anchos medidos con metro, que todavía no tenemos.

La característica más notable del método es su prudencia: rechaza alrededor del 85 % de los fotogramas, pero cuando acepta uno, la medida casi siempre es razonable. Esa es precisamente la razón por la que se usó para generar las etiquetas con las que se entrenó la red compacta (PerfilNet), que mide en casi el doble de fotogramas y se compara con este método donde ambos miden.

# 7. Limitaciones

- **Depende de que las ranuras se vean.** Si la imagen está borrosa por el movimiento, muy comprimida, mal iluminada, o si el concreto no conserva las ranuras (por ejemplo, porque está demasiado fluido), el método no encuentra las seis líneas y rechaza el fotograma.
- **Mide solo cerca de la boquilla.** El anillo de búsqueda está fijo alrededor de la punta; si la cámara o la boquilla cambian de posición, hay que ajustar `--boquilla`.
- **Las esquinas y curvas cerradas se descartan**, de modo que en esos tramos no hay medida.
- **Los umbrales se ajustaron con un solo video.** El número de ranuras y su separación son propiedades físicas de la boquilla, pero los demás umbrales (rasgado, correlación, tolerancias) deben confirmarse con otros videos.
- **Falta la comparación con medidas reales.** Todavía no sabemos su exactitud absoluta, solo que es estable y coherente con los otros métodos.

# Referencias

- Bigün, J. y Granlund, G. H. (1987). Optimal orientation detection of linear symmetry. *Proceedings of the First International Conference on Computer Vision*, 433–438. (Origen del tensor de estructura).
- Frangi, A. F., Niessen, W. J., Vincken, K. L. y Viergever, M. A. (1998). Multiscale vessel enhancement filtering. *MICCAI 1998*, LNCS 1496, 130–137. [https://doi.org/10.1007/BFb0056195](https://doi.org/10.1007/BFb0056195) (Detección de estructuras lineales con los valores propios de la hessiana).
- Hartley, R. y Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2.ª ed. Cambridge University Press. [https://doi.org/10.1017/CBO9780511811685](https://doi.org/10.1017/CBO9780511811685) (Homografías, transformaciones afines y razón doble).
- Horn, R. A. y Johnson, C. R. (2012). *Matrix Analysis*, 2.ª ed. Cambridge University Press. [https://doi.org/10.1017/CBO9781139020411](https://doi.org/10.1017/CBO9781139020411) (Teorema espectral).
- Kazemian, A., Yuan, X., Davtalab, O. y Khoshnevis, B. (2019). Computer vision for real-time extrusion quality monitoring and control in robotic construction. *Automation in Construction*, 101, 92–98. [https://doi.org/10.1016/j.autcon.2019.01.022](https://doi.org/10.1016/j.autcon.2019.01.022)
- Lindeberg, T. (1998). Edge detection and ridge detection with automatic scale selection. *International Journal of Computer Vision*, 30(2), 117–156. [https://doi.org/10.1023/A:1008097225773](https://doi.org/10.1023/A:1008097225773)
- Shojaei Barjuei, E., Courteille, E., Rangeard, D., Marie, F. y Perrot, A. (2022). Real-time vision-based control of industrial manipulators for layer-width setting in concrete 3D printing applications. *Advances in Industrial and Manufacturing Engineering*, 5, 100094. [https://doi.org/10.1016/j.aime.2022.100094](https://doi.org/10.1016/j.aime.2022.100094)
