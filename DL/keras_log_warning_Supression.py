import os

# Suppress TensorFlow C++ INFO and WARNING logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Optional: Turn off oneDNN custom operations (Note: this may slightly slow down CPU execution)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import tensorflow as tf
