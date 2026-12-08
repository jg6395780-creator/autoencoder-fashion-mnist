import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI(title="Restauración y clasificación de prendas", version="2.0",
              description="[Abrir la página para ver la clase y la reconstrucción juntas](/)")
ROOT = Path(__file__).resolve().parent
CLASES = ("Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo", "Sandalia",
          "Camisa", "Zapatilla", "Bolso", "Botín o bota")
options = ort.SessionOptions()
options.intra_op_num_threads = 2
def cargar(nombre):
    return ort.InferenceSession(str(ROOT / nombre), options, providers=["CPUExecutionProvider"])

autoencoder = cargar("modelo.onnx")
clasificador = cargar("clasificador.onnx")

@app.get("/", include_in_schema=False)
def inicio():
    return FileResponse(ROOT / "inicio.html")

@app.get("/health")
def health():
    return {"status": "ok"}

def leer(imagen):
    if imagen.file.seek(0, 2) > 10_000_000:
        raise HTTPException(413, "El archivo supera 10 MB.")
    imagen.file.seek(0)
    try:
        with Image.open(imagen.file) as fuente:
            if fuente.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(415, "Usa una imagen PNG, JPG o WebP.")
            if fuente.width * fuente.height > 16_000_000:
                raise HTTPException(413, "La imagen supera 16 millones de píxeles.")
            return fuente.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "No se pudo leer la imagen.") from exc

def vector(im):
    return np.asarray(im, dtype=np.float32).reshape(1,784) / 255

def reconstruir(im):
    salida = autoencoder.run(None, {"imagen":vector(im)})[0]
    png = BytesIO()
    Image.fromarray(np.rint(salida.reshape(28,28)*255).astype("uint8")).save(png, format="PNG")
    return png.getvalue()

@app.post("/predict", response_class=Response, responses={200: {"content": {"image/png": {}}}},
          summary="Reconstruir una prenda y devolver su imagen PNG")
def predict(imagen: UploadFile = File(...)):
    return Response(reconstruir(leer(imagen)), media_type="image/png")

@app.post("/analizar", summary="Clasificar la prenda y reconstruirla")
def analizar(imagen: UploadFile = File(...)):
    im = leer(imagen)
    pix = np.asarray(im)
    borde = np.concatenate((pix[0],pix[-1],pix[:,0],pix[:,-1]))
    if np.median(borde) > 150:
        im = ImageOps.invert(im)
    probs = clasificador.run(None, {"imagen": vector(im)})[0][0]
    clase = int(np.argmax(probs))
    png = base64.b64encode(reconstruir(im)).decode("ascii")
    return {"clase":clase, "prenda":CLASES[clase], "reconstruccion":"data:image/png;base64,"+png}
