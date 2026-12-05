# BOD2visionSystem: ancho del cordón por visión

Este proyecto mide el ancho del cordón de concreto que deposita la impresora BOD2, a partir del video de la cámara montada en el cabezal. La boquilla deja sobre el cordón unas ranuras paralelas separadas una distancia real conocida (10 mm), y esas ranuras sirven de regla dentro de la propia imagen: no hace falta calibrar la cámara.

Hay dos métodos, y los dos parten de las mismas etapas:

* **Rasgado** (`argos_vision/rasgado.py`). Busca la zona de la imagen donde hay muchas líneas finas y paralelas (el «rasgado» de las ranuras), traza perfiles transversales al cordón en varias estaciones alrededor de la boquilla y, en cada perfil, localiza los dos bordes y las cuatro ranuras interiores. Si $d$ es la distancia en píxeles entre los bordes y $p$ la separación media en píxeles entre ranuras vecinas, el ancho es

$$
W = \mathrm{paso\_mm} \cdot \frac{d}{p}.
$$

  Como $d$ y $p$ se miden sobre el mismo perfil, la escala de la imagen se cancela. El fotograma se acepta solo si al menos 4 estaciones coinciden (consenso).
* **PerfilNet** (`argos_vision/perfilnet.py`). Usa las mismas estaciones, pero lee cada perfil con una red neuronal 1D pequeña (5 363 parámetros) que marca en cada píxel la probabilidad de borde, de ranura y de estar dentro del cordón. Se entrenó con las lecturas del método de rasgado como etiquetas y con aumento de datos, así que lee bien perfiles que el rasgado rechaza (ruido, desenfoque, poco contraste). Es el método principal: el «ancho estimado» sale de él.

En los 83 fotogramas de prueba de `videoAncho1.mp4`, PerfilNet midió 38 y rasgado 22, con medianas de 51.0 mm y 51.2 mm; en los fotogramas que midieron los dos, la diferencia media es de −0.19 mm. Cada método tarda unos 35 ms por fotograma en un portátil. Un fotograma rechazado es preferible a una medida falsa, y por eso los dos métodos son exigentes.

La explicación completa de cada método está en `docs/metodo-rasgado.pdf` y `docs/metodo-perfilnet.pdf`.

---

## 1. Instalación

Hace falta Python 3.12. En PowerShell, dentro de la carpeta del proyecto:

```powershell
py -3.12 -m pip install -r requirements.txt
```

`py -3.12` es el lanzador de Python de Windows pidiendo la versión 3.12; `-m pip install` instala paquetes; `-r requirements.txt` le dice que los lea de ese archivo (NumPy, OpenCV, Matplotlib y pytest).

## 2. Carpetas

Todas las carpetas de datos siguen el mismo estándar, `archivos<Algo>` en camelCase. Su contenido no se sube a GitHub (pesa mucho); solo su `LEEME.md` y el modelo en uso.

| Carpeta | Qué guarda |
|---|---|
| `archivosEntrada/videos/` | Los videos que se van a medir, por ejemplo `videoAncho1.mp4`. |
| `archivosEntrada/calibracion/` | Fotos y videos del tablero de calibración (los usa el repositorio CalibracionDeCamara, no este). |
| `archivosFotogramas/<video>/` | Fotogramas sueltos sacados de un video, `f000123.jpg`. |
| `archivosIntermedios/<corrida>/` | Lo que pasa por dentro en cada corrida: imágenes de cada etapa, todas las estaciones, parámetros. |
| `archivosSalida/<corrida>/` | Los resultados de cada corrida: video anotado, CSV, gráficas, resumen. |
| `archivosModelo/` | Los pesos de PerfilNet. `perfilnet.npz` es el modelo en uso. |

Cada corrida se llama `AAAAMMDD_HHMMSS_<video>_<métodos>` (fecha, hora, video y métodos), así que nunca pisa a otra.

## 3. Código

| Ruta | Qué contiene |
|---|---|
| `argos_vision/rasgado.py` | El método de rasgado: mapa de rasgado, estaciones, lectura de cada perfil, consenso. Las etapas que comparte con PerfilNet también están aquí. |
| `argos_vision/perfilnet.py` | La red PerfilNet (adelante, atrás, Adam), el aumento de datos para entrenarla, la decodificación de su salida y la medición de un fotograma. |
| `argos_vision/corrida.py` | `correr(...)`: procesa un video o una carpeta de fotogramas con uno o los dos métodos y escribe todas las salidas. |
| `argos_vision/fuentes.py` | Lectura de videos, carpetas de fotogramas, patrones (`carpeta/*.jpg`) y cámaras `rtsp://`. |
| `argos_vision/visual.py` | Imágenes de cada etapa, fotograma anotado y mosaicos. |
| `argos_vision/graficas.py` | Gráficas de la corrida y el tablero que las junta. |
| `argos_vision/carpetas.py` | Las rutas de las carpetas `archivos…` y los nombres de las corridas. |
| `scripts/` | Los programas que se corren desde la terminal (§4). |
| `tests/` | Pruebas automáticas (§7). |
| `docs/` | Los documentos que explican los dos métodos. |

## 4. Uso

Todos los comandos se escriben en PowerShell, desde la carpeta del proyecto. Si un video no se encuentra tal cual, se busca en `archivosEntrada/videos/`, así que basta con su nombre.

**Medir un video** (los dos métodos):

```powershell
py -3.12 scripts/medir_ancho.py videoAncho1.mp4
```

Opciones útiles (cada una es una «bandera» que se añade al final del comando):

| Bandera | Qué hace |
|---|---|
| `--metodo perfilnet` | Corre solo PerfilNet (o `rasgado`; por defecto, `ambos`). |
| `--cada 5` | Procesa uno de cada 5 fotogramas (por defecto 5; `--cada 1` los procesa todos). |
| `--desde 19750 --max-fotogramas 200` | Procesa solo un tramo: 200 fotogramas desde el 19 750. |
| `--etapas-cada 50` | Guarda las imágenes de las etapas cada 50 fotogramas procesados (0: ninguna). |
| `--max-etapas 30` | Como mucho, etapas de 30 fotogramas. |
| `--sin-video` | No escribe el video anotado (más rápido). |
| `--guardar-fotogramas` | Guarda además cada fotograma procesado, sin anotar, en `archivosFotogramas/<video>/`. |
| `--objetivo-mm 50` | Ancho objetivo que se dibuja en las gráficas. |
| `--ventana 10` | Cuántas medidas válidas promedia el ancho estimado. |
| `--paso-mm 10` | Separación real entre ranuras de la boquilla. |
| `--surcos 4` | Ranuras interiores que deja la boquilla. |
| `--boquilla 0.182,0.639` | Dónde está el punto de depósito, como fracción del ancho y del alto del fotograma. |
| `--modelo archivosModelo/perfilnet_20261205_101500.npz` | Usa otros pesos de PerfilNet. |
| `--nombre prueba1` | Nombre de la corrida en lugar de fecha, video y métodos. |

**Medir una carpeta de fotogramas** (por ejemplo, unos pocos sacados de un video):

```powershell
py -3.12 scripts/medir_ancho.py archivosFotogramas/videoAncho1 --cada 1
```

**Sacar fotogramas de un video** (uno de cada 300, con una hoja de contacto `00_contacto.jpg`):

```powershell
py -3.12 scripts/extraer_fotogramas.py videoAncho1.mp4 --cada 300
```

## 5. Salidas de cada corrida

En `archivosSalida/<corrida>/`:

| Archivo | Qué muestra |
|---|---|
| `00_tablero.png` | Todas las gráficas juntas: lo primero que conviene mirar. |
| `video_anotado.mp4` | Cada fotograma procesado con las estaciones, la medida de cada método y el ancho estimado. |
| `mosaico_fotogramas.jpg` | Una muestra de fotogramas anotados repartidos por el video. |
| `grafica_ancho_tiempo.png` | El ancho de cada método fotograma a fotograma, el ancho estimado, el objetivo y marcas en los fotogramas rechazados. |
| `grafica_histograma.png` | Distribución de los anchos medidos por cada método. |
| `grafica_rechazos.png` | Cuántos fotogramas midió cada método y por qué rechazó los demás. |
| `grafica_comparacion.png` | PerfilNet contra rasgado en los fotogramas que midieron los dos. |
| `grafica_tiempos.png` | Milisegundos por fotograma de cada método. |
| `anchos.csv` | Una fila por fotograma: medida, desviación, estaciones, motivo de rechazo y tiempo de cada método, y el ancho estimado. |
| `resumen.txt` | Cobertura, estadísticas y tiempos, en palabras. |

En `archivosIntermedios/<corrida>/`:

| Archivo | Qué muestra |
|---|---|
| `etapas/fNNNNNN/` | Una imagen por etapa del procesamiento de ese fotograma (lista abajo) y `00_mosaico.jpg`, que las junta. |
| `estaciones.csv` | Cada estación de cada fotograma: posición, dirección, si su lectura fue válida, ancho, separación entre ranuras en píxeles, si entró al consenso y motivo de rechazo. |
| `parametros.json` | Los parámetros con que se corrió, para poder repetirla. |

Las etapas, en el orden en que ocurren:

1. `01_entrada`: el fotograma reducido, con la zona que se ignora (rojo, por ejemplo el texto de la pantalla), el recorte que se analiza (blanco) y el anillo alrededor de la boquilla donde se buscan estaciones (cian).
2. `02_valles`: la respuesta de valle (líneas oscuras finas) de la imagen.
3. `03_direccion`: la dirección de esas líneas y su coherencia, con una rueda de colores como leyenda.
4. `04_mapa_rasgado`: el mapa de rasgado, alto donde hay muchas líneas finas y paralelas.
5. `05_estaciones`: la malla de puntos candidatos y por qué se descartó cada uno, con las estaciones elegidas.
6. `06_lecturas_<método>`: cada estación con su lectura o su motivo de rechazo.
7. `06b_perfiles_<método>`: los perfiles de las estaciones con los bordes y las ranuras encontrados (para PerfilNet, también las probabilidades de la red).
8. `07_consenso_<método>`: los anchos de las estaciones y el consenso.
9. `08_resultado`: el fotograma anotado.

## 6. Entrenar PerfilNet de nuevo

Primero se genera el conjunto de entrenamiento a partir de un video; las etiquetas las pone el método de rasgado, así que no hay que etiquetar a mano:

```powershell
py -3.12 scripts/generar_datos_perfilnet.py videoAncho1.mp4
```

Eso deja `archivosIntermedios/entrenamiento/perfiles_videoAncho1.npz` y una figura con muestras. Luego se entrena (unos 15 minutos en un portátil):

```powershell
py -3.12 scripts/entrenar_perfilnet.py archivosIntermedios/entrenamiento/perfiles_videoAncho1.npz
```

El modelo nuevo queda en `archivosModelo/perfilnet_<fecha>.npz`, sin tocar el modelo en uso, y las curvas de entrenamiento, ejemplos y errores en `archivosSalida/<fecha>_entrenamiento_perfilnet/`. Para probarlo, se pasa con `--modelo` a `medir_ancho.py`; para adoptarlo, se renombra a `perfilnet.npz`.

## 7. Pruebas

```powershell
py -3.12 -m pytest tests -q
```

`pytest` corre todas las pruebas de `tests/` (`-q`: salida corta). Comprueban los dos métodos sobre perfiles e imágenes sintéticas de ancho conocido y una corrida completa sobre un video sintético.

## 8. Calibración

La calibración de la cámara vive por ahora en el repositorio aparte [CalibracionDeCamara](https://github.com/jcastanoch/CalibracionDeCamara). Este proyecto no la necesita, porque las ranuras hacen de regla.
