# archivosIntermedios

Lo que se produce a mitad de camino. Hay una carpeta por corrida, con el mismo nombre que su carpeta en `archivosSalida/`:

* `etapas/f000123/`: para algunos fotogramas, una imagen por etapa del procesamiento (entrada, valles, dirección, mapa de rasgado, estaciones, lectura de perfiles, consenso y resultado) y `00_mosaico.jpg`, que las junta.
* `estaciones.csv`: cada estación de cada fotograma, con su posición, su dirección, si su perfil dio un ancho y por qué no.
* `parametros.json`: los parámetros de la corrida, para poder repetirla.

`entrenamiento/` guarda los conjuntos de perfiles para entrenar PerfilNet (`scripts/generar_datos_perfilnet.py`).
