import pytest
import tensorflow as tf
from py_commonlib.mcp import mcp
from py_commonlib.tf_tools import predict_with_tensorflow, predict_with_another_tensorflow_model

# Ensure the tools are registered before tests run
# This is implicitly handled by importing tf_tools, but good to be explicit
# for testing context if mcp was not a global singleton.
# For this setup, simply importing the module is enough to trigger registration.

def test_predict_with_tensorflow_tool_exists():
    tool = mcp.get_tool("predict_with_tensorflow")
    assert tool is not None
    assert tool.name == "predict_with_tensorflow"
    assert "Uses a simple TensorFlow model" in tool.description

def test_predict_with_tensorflow_prediction():
    # The model approximates y = 2x - 1
    input_value = 10.0
    expected_output = 2 * input_value - 1
    prediction = mcp.execute_tool("predict_with_tensorflow", input_value=input_value)
    # Allow for some floating point error due to model training
    assert pytest.approx(prediction, abs=0.5) == expected_output

def test_predict_with_another_tensorflow_model_tool_exists():
    tool = mcp.get_tool("predict_with_another_tensorflow_model")
    assert tool is not None
    assert tool.name == "predict_with_another_tensorflow_model"
    assert "Uses a second simple TensorFlow model" in tool.description

def test_predict_with_another_tensorflow_model_prediction():
    # The model approximates y = 3x + 2
    input_value = 5.0
    expected_output = 3 * input_value + 2
    prediction = mcp.execute_tool("predict_with_another_tensorflow_model", input_value=input_value)
    # Allow for some floating point error due to model training
    # This model had worse convergence, so a larger tolerance might be needed
    assert pytest.approx(prediction, abs=1.0) == expected_output

# You can add more tests, e.g., for edge cases, different inputs, etc.
