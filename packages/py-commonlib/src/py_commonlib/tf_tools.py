from __future__ import annotations

import tensorflow as tf
from py_commonlib.mcp import mcp # Assuming 'mcp' instance is globally available or passed


# Create a very simple TensorFlow model for demonstration
# In a real application, you would load a pre-trained model
def create_simple_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,)), # Explicitly define input layer
        tf.keras.layers.Dense(units=1)
    ])
    model.compile(optimizer='sgd', loss='mean_squared_error')
    # Train it a little bit to give it some "knowledge"
    xs = tf.constant([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=tf.float32)
    ys = tf.constant([-3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=tf.float32)
    model.fit(xs, ys, epochs=500, verbose=0)
    return model

_simple_model = create_simple_model()

@mcp.register_tool
def predict_with_tensorflow(input_value: float) -> float:
    """
    Uses a simple TensorFlow model to predict an output based on an input value.
    This model is trained to approximate y = 2x - 1.
    """
    prediction = _simple_model.predict(tf.constant([input_value], dtype=tf.float32))[0][0]
    return float(prediction)


# Create a second very simple TensorFlow model for demonstration
def create_another_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,)), # Explicitly define input layer
        tf.keras.layers.Dense(units=1)
    ])
    model.compile(optimizer='sgd', loss='mean_squared_error')
    # Train it a little bit to give it some "knowledge" (e.g., y = 3x + 2)
    xs = tf.constant([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=tf.float32)
    ys = tf.constant([-1.0, 2.0, 5.0, 8.0, 11.0, 14.0], dtype=tf.float32)
    model.fit(xs, ys, epochs=1000, verbose=0)
    return model

_another_simple_model = create_another_model()

@mcp.register_tool
def predict_with_another_tensorflow_model(input_value: float) -> float:
    """
    Uses a second simple TensorFlow model to predict an output based on an input value.
    This model is trained to approximate y = 3x + 2.
    """
    prediction = _another_simple_model.predict(tf.constant([input_value], dtype=tf.float32))[0][0]
    return float(prediction)


