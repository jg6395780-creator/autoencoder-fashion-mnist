"""Ejemplo: python medir_api.py https://TU-SERVICIO.onrender.com"""
import json
import statistics
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image

base = sys.argv[1].rstrip("/")
archivo = Path(__file__).resolve().parent/"ejemplos"/"0_ruido.png"
boundary = "LimitePruebaPrendas"
body = (f'--{boundary}\r\nContent-Disposition: form-data; name="imagen"; filename="prenda.png"\r\n'
        'Content-Type: image/png\r\n\r\n').encode() + archivo.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
def probar():
    req = urllib.request.Request(base+"/predict", data=body, headers={
        "Content-Type": "multipart/form-data; boundary="+boundary})
    inicio = time.perf_counter()
    with urllib.request.urlopen(req, timeout=150) as r:
        contenido = r.read()
    ms = (time.perf_counter()-inicio)*1000
    with Image.open(BytesIO(contenido)) as im:
        assert im.size == (28,28) and im.format == "PNG"
    return ms
primera = probar()
times = [probar() for _ in range(30)]
print(json.dumps({"url":base,"primera_ms":primera,"mediana_ms":statistics.median(times),
                  "repeticiones_ms":times},indent=2))
