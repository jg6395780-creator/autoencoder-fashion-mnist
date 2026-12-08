"""Uso: python entrenar_clasificador.py archive.zip (dependencias de entrenar.py)."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import tensorflow as tf
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

root = Path(__file__).resolve().parent
tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
def leer(z, prefijo):
    x = np.frombuffer(z.read(prefijo+"-images-idx3-ubyte"), np.uint8, offset=16)
    y = np.frombuffer(z.read(prefijo+"-labels-idx1-ubyte"), np.uint8, offset=8)
    return x.reshape(-1, 28, 28).astype("float32") / 255, y
with ZipFile(sys.argv[1]) as z:
    x, y = leer(z, "train")
    xt, yt = leer(z, "t10k")
# Aumentos de orientación y ruido solo en entrenamiento.
mask = rng.random(len(x)) < 0.5
x[mask] = x[mask, :, ::-1]
for i in range(0, len(x), 500):
    a = x[i:i+500]
    a[:] = np.clip(a + rng.normal(0, rng.uniform(0, .18), a.shape), 0, 1)
model = tf.keras.Sequential([tf.keras.Input((784,)), tf.keras.layers.Dense(256, activation="relu"),
                             tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dense(10)])
model.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(x.reshape(-1,784), y, epochs=15, batch_size=256, validation_split=.1, verbose=2)
nodes, weights = [], []
prev = "imagen"
for i, layer in enumerate(model.layers):
    w, b = layer.get_weights()
    weights.extend([numpy_helper.from_array(w,f"W{i}"), numpy_helper.from_array(b,f"b{i}")])
    nodes.append(helper.make_node("Gemm",[prev,f"W{i}",f"b{i}"],[f"z{i}"]))
    prev = f"h{i}" if i<2 else "probabilidades"
    nodes.append(helper.make_node("Relu" if i<2 else "Softmax",[f"z{i}"],[prev]))
def spec(name, dim):
    return helper.make_tensor_value_info(name,TensorProto.FLOAT,[None,dim])
g = helper.make_graph(nodes,"FashionMNIST_clasificador",[spec("imagen",784)],[spec(prev,10)],weights)
out = helper.make_model(g,opset_imports=[helper.make_opsetid("",13)],ir_version=8)
onnx.checker.check_model(out)
onnx.save(out,root/"clasificador.onnx")
sess=ort.InferenceSession(str(root/"clasificador.onnx"),providers=["CPUExecutionProvider"])
p=sess.run(None,{"imagen":xt.reshape(-1,784)})[0]
print("Aciertos sobre 10000 imágenes reservadas:", int((p.argmax(1)==yt).sum()))
