import os
import time

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import tf2onnx
import onnx


def load_keras(keras_path):
    from tensorflow.keras.models import load_model

    print("Loading Model")
    try:
        model = load_model(keras_path, compile=False)
        print("Success! Loaded Model")
        return model
    except Exception as e:
        print(f"Error loading Model: {e}")
        raise e


full_path = input("Path to Keras Model: ")

input_shape = input("Input shape e.g. (None, 256, 256, 3): ")
input_shape = input_shape.strip('()').split(',')
input_shape = [int(i) if i != "None" else None for i in input_shape]

start = time.time()
keras_model = load_keras(full_path)
print(f"Load took {time.time() - start}s")

print()
print("Preparing...")
start = time.time()
in_name = keras_model.inputs[0].name if keras_model.inputs else "input_image"
in_sign = [tf.TensorSpec(input_shape, tf.float32, name=in_name)]
print(f"Using Input name: {in_name}")
onnx_proto, _ = tf2onnx.convert.from_keras(
    keras_model,
    input_signature=in_sign,
    opset=18,
)
print(f"Preparing took {time.time() - start}s")

print()
print("Writing model proto")
start = time.time()
with open(full_path.replace('.keras', '.onnx'), "wb") as f:
    f.write(onnx_proto.SerializeToString())
print(f"Writing proto took {time.time() - start}s")

print()
print("Checking")
start = time.time()
try:
    onnx.checker.check_model(onnx_proto)
    print("Check passed!")
except Exception as e:
    print(f"Check Failed: {e}")
print(f"Checking took {time.time() - start}s")
