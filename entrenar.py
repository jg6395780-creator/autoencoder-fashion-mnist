"""Ejecutar desde la raiz del proyecto: python entrenar.py RUTA/archive.zip"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

root = Path(__file__).resolve().parent
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(42)
rng = np.random.RandomState(42)

def cargar(archivo, nombre):
    raw = archivo.read(nombre)
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 784).astype("float32") / 255

def agregar_ruido(x):
    resultado = np.empty_like(x)
    for i in range(0, len(x), 1000):
        lote = x[i:i+1000]
        resultado[i:i+1000] = np.clip(lote + 0.2*rng.normal(size=lote.shape), 0, 1)
    return resultado

with zipfile.ZipFile(sys.argv[1]) as archivo:
    train = cargar(archivo, "train-images-idx3-ubyte")
    test = cargar(archivo, "t10k-images-idx3-ubyte")
train_ruido = agregar_ruido(train)
test_ruido = agregar_ruido(test)
tf.keras.utils.set_random_seed(42)
entrada = tf.keras.Input((784,), name="Entrada_Ruidosa")
cuello = tf.keras.layers.Dense(64, activation="relu", name="Cuello_de_Botella_64")(entrada)
salida = tf.keras.layers.Dense(784, activation="sigmoid", name="Salida_Reconstruida")(cuello)
modelo = tf.keras.Model(entrada, salida, name="Autoencoder_64N")
modelo.compile(optimizer="adam", loss="binary_crossentropy")
modelo.fit(train_ruido, train, epochs=10, batch_size=256, validation_split=0.1, verbose=2)
# Archivo de inferencia sin estado del optimizador para comparar los mismos pesos.
original = tf.keras.models.clone_model(modelo)
original.set_weights(modelo.get_weights())
original.save(root / "original.keras")
pesos = [numpy_helper.from_array(v, n) for v,n in zip(original.get_weights(), ("W1","b1","W2","b2"))]
nodos = [
    helper.make_node("Gemm", ["imagen","W1","b1"], ["z"]),
    helper.make_node("Relu", ["z"], ["h"]),
    helper.make_node("Gemm", ["h","W2","b2"], ["y"]),
    helper.make_node("Sigmoid", ["y"], ["reconstruccion"]),
]
def tensor(nombre):
    return helper.make_tensor_value_info(nombre, TensorProto.FLOAT, [None,784])
grafo = helper.make_graph(nodos, "Autoencoder64", [tensor("imagen")], [tensor("reconstruccion")], pesos)
exportado = helper.make_model(grafo, opset_imports=[helper.make_opsetid("",13)], ir_version=8)
onnx.checker.check_model(exportado)
onnx.save(exportado, root / "modelo.onnx")
opciones = ort.SessionOptions()
opciones.intra_op_num_threads = 4
sesion = ort.InferenceSession(str(root/"modelo.onnx"), opciones, providers=["CPUExecutionProvider"])
def keras(x):
    return original(x, training=False).numpy()
def onnx_pred(x):
    return sesion.run(None, {"imagen": x})[0]
def latencia(f):
    for i in range(20):
        f(test_ruido[i:i+1])
    tiempos = []
    for i in range(200):
        x = test_ruido[i:i+1]
        inicio = time.perf_counter_ns()
        f(x)
        tiempos.append((time.perf_counter_ns()-inicio)/1e6)
    return float(np.median(tiempos))
def mse(x,y):
    return float(np.mean(np.square(x-y), dtype=np.float64))
a = np.concatenate([keras(x) for x in np.array_split(test_ruido,40)])
b = np.concatenate([onnx_pred(x) for x in np.array_split(test_ruido,40)])
np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-5)
res = {"mse_ruido":mse(test_ruido,test),"diferencia_max":float(np.max(np.abs(a-b)))}
for nombre, archivo, pred, f in [("keras","original.keras",a,keras),("onnx","modelo.onnx",b,onnx_pred)]:
    res[nombre] = {"bytes":(root/archivo).stat().st_size,"ms":latencia(f),"mse":mse(pred,test)}
for i in [0,1,2]:
    for nombre, datos in [("ruido",test_ruido),("limpia",test),("salida",b)]:
        Image.fromarray(np.rint(datos[i].reshape(28,28)*255).astype("uint8")).save(root/"ejemplos"/f"{i}_{nombre}.png")
(root/"mediciones.json").write_text(json.dumps(res,indent=2))
print(res)
