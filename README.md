# Restauración de prendas con Fashion-MNIST

API para probar un autoencoder que reduce ruido en miniaturas de prendas. Devuelve una imagen PNG en escala de grises de 28 × 28 píxeles. La imagen ideal contiene una sola prenda clara sobre fondo oscuro. Un usuario puede comparar la salida con la entrada para decidir si sirve como miniatura.

## Clasificar y ver el resultado

Abre https://autoencoder-prendas.onrender.com/ y elige Analizar prenda. La página llama a POST /analizar y presenta la etiqueta, el número de clase y la reconstrucción ampliada. Este endpoint invierte los tonos si la mediana del borde supera 150/255 para aproximar el fondo oscuro de Fashion-MNIST. POST /predict conserva la salida PNG del autoencoder original.

El clasificador supervisado tiene dos capas densas de 256 y 128 neuronas y diez salidas. Se entrenó con las etiquetas oficiales, ruido y reflejos horizontales, independientemente del autoencoder. Obtuvo 8.527 aciertos en las 10.000 imágenes oficiales de prueba (85,27 %). Esa cifra corresponde a Fashion-MNIST. Para reproducirlo ejecuta python entrenar_clasificador.py RUTA/archive.zip en el entorno de entrenamiento.

## Probar localmente

Con Python 3.11, desde esta carpeta:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m uvicorn app:app --port 8000

Abre http://127.0.0.1:8000/docs, despliega POST /predict, pulsa “Try it out”, selecciona ejemplos/0_ruido.png y ejecuta. La respuesta contiene el PNG reconstruido. GET /health devuelve {"status":"ok"}. En Windows también puedes guardar la respuesta:

    curl.exe -F "imagen=@ejemplos/0_ruido.png" http://127.0.0.1:8000/predict -o resultado.png

Acepta PNG, JPEG o WebP de hasta 10 MB y 16 millones de píxeles. Convierte a gris, ajusta a 28 × 28, aplana y normaliza dividiendo por 255. La inferencia usa CPU y ONNX Runtime. La API no agrega ruido ni guarda las imágenes. Las imágenes limpias de ejemplos sirven para comparar.

## Publicar en Render

Sube el contenido de esta carpeta a la raíz de un repositorio público en la rama main. En Render crea un Blueprint conectado al repositorio para aplicar render.yaml, o configura un Web Service con plan Free, Python 3.11.9, compilación pip install -r requirements.txt e inicio uvicorn app:app --host 0.0.0.0 --port $PORT. Activa el despliegue automático desde main. Verifica /health y /docs en el dominio que asigne Render.

Para documentar la publicación automática, cambia la versión visible en FastAPI, haz commit en main y espera al estado Live. Guarda el identificador del commit, el registro de despliegue y una captura de /docs mostrando la nueva versión. Incorpora las dos URL y la evidencia al informe.

## Medir la API

Desde la carpeta del proyecto, ejecuta python medir_api.py http://127.0.0.1:8000. Repite desde un equipo externo o Colab con la URL de Render. Usa la misma imagen. El script entrega la primera llamada por separado y la mediana de las 30 siguientes. En Colab puedes subir el ZIP, descomprimirlo y ejecutar el script desde la carpeta que contiene ejemplos/. Copia el JSON al informe y distingue la inferencia pura del viaje HTTP completo.

## Reproducir el modelo y las mediciones

El notebook original implementa dos arquitecturas. entrenar.py reproduce la variante de 64 neuronas en un entorno de entrenamiento independiente. Requiere el archive.zip de Fashion-MNIST con los archivos IDX sin comprimir en su raíz. En un entorno Python 3.11 instala requirements.txt y después tensorflow-cpu==2.18.0 keras==3.8.0 onnx==1.17.0. Ejecuta python entrenar.py RUTA/archive.zip. Esta operación regenera ambos modelos, mediciones.json y las imágenes de ejemplo. original.keras contiene el modelo de referencia. La API carga modelo.onnx y clasificador.onnx.

Fuente de los datos: Zalando Research, Fashion-MNIST, https://github.com/zalandoresearch/fashion-mnist
