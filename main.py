from __future__ import annotations

from py_commonlib.mcp import mcp

import py_commonlib.tf_tools # This import registers the TensorFlow tool

# 2. Define a function and register it as a tool
@mcp.register_tool
def add(a: int, b: int) -> int:
    """Adds two numbers together."""
    return a + b

@mcp.register_tool
def subtract(a: int, b: int) -> int:
    """Subtracts the second number from the first."""
    return a - b

def main():
    """
    Demonstrates the use of the MCP framework.
    """
    # 3. Print the tool prompt that an LLM could use
    print("--- Tool Prompt ---")
    print(mcp.tool_prompt())
    print("-------------------")

    # 4. List the available tools
    print("--- Registered Tools ---")
    tools = mcp.list_tools()
    for tool in tools:
        print(f"- {tool.name}")
    print("------------------------\n")

    # 5. Execute a tool
    print("--- Tool Execution ---")
    result = mcp.execute_tool("add", a=5, b=3)
    print(f"Result of add(5, 3): {result}")

    result = mcp.execute_tool("subtract", a=10, b=4)
    print(f"Result of subtract(10, 4): {result}")

    tf_prediction = mcp.execute_tool("predict_with_tensorflow", input_value=10.0)
    print(f"Result of predict_with_tensorflow(10.0): {tf_prediction}")

    tf_prediction_2 = mcp.execute_tool("predict_with_another_tensorflow_model", input_value=5.0)
    print(f"Result of predict_with_another_tensorflow_model(5.0): {tf_prediction_2}")
    print("----------------------")


if __name__ == "__main__":
    main()