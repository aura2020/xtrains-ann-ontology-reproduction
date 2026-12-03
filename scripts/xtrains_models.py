"""Load the authors' legacy Keras-2 .hdf5 main networks.

Keras 3's legacy loader mis-handles these files (5-D input shape, list-valued BatchNorm axis),
so the main networks are loaded with the `tf_keras` package (Keras 2 API on TF 2.x), which
reads them exactly as the authors' TensorFlow would. Verified: first conv kernel equals the raw
h5 array and predictions are produced for all three models (2026-12-03).
Mapping networks (small MLPs on numpy activations) are built with Keras 3 separately.
"""
import tf_keras as keras

def load_main_network(path):
    return keras.models.load_model(path, compile=False)
