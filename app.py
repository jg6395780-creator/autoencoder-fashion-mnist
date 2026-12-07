from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="Restauración de prendas", version="1.0")
options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(str(Path(__file__).with_name("modelo.onnx")), options,
                               providers=["CPUExecutionProvider"])

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_class=Response, responses={200: {"content": {"image/png": {}}}},
          summary="Reconstruir una prenda y devolver su imagen PNG")
def predict(imagen: UploadFile = File(...)):
    size = imagen.file.seek(0, 2)
    if size > 10_000_000:
        raise HTTPException(413, "El archivo supera 10 MB.")
    imagen.file.seek(0)
    try:
        with Image.open(imagen.file) as source:
            if source.format not in {"PNG", "JPEG"}:
                raise HTTPException(415, "Usa una imagen PNG o JPEG.")
            if source.width * source.height > 16_000_000:
                raise HTTPException(413, "La imagen supera 16 millones de píxeles.")
            gray = source.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "No se pudo leer la imagen.") from exc
    pixels = np.asarray(gray, dtype=np.float32).reshape(1, 784) / 255
    result = session.run(None, {"imagen": pixels})[0]
    png = BytesIO()
    Image.fromarray(np.rint(result.reshape(28,28)*255).astype("uint8")).save(png, format="PNG")
    return Response(png.getvalue(), media_type="image/png")
