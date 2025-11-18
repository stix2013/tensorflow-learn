import pytest
from py_commonlib.mcp import MCP, Tool

def test_mcp_initialization():
    mcp_instance = MCP(description="Test Assistant")
    assert mcp_instance.description == "Test Assistant"
    assert mcp_instance.list_tools() == []

def test_register_tool():
    mcp_instance = MCP()

    @mcp_instance.register_tool
    def test_func(a: int, b: int) -> int:
        """A test function."""
        return a + b

    tools = mcp_instance.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "test_func"
    assert tools[0].description == "A test function."
    assert tools[0].func == test_func
    assert len(tools[0].params) == 2
    assert tools[0].params[0].name == "a"
    assert tools[0].params[1].name == "b"

def test_register_tool_with_custom_description():
    mcp_instance = MCP()

    @mcp_instance.register_tool(description="Custom description for test func.")
    def another_test_func():
        pass

    tools = mcp_instance.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "another_test_func"
    assert tools[0].description == "Custom description for test func."

def test_register_duplicate_tool_raises_error():
    mcp_instance = MCP()

    @mcp_instance.register_tool
    def duplicate_func():
        pass

    with pytest.raises(ValueError, match="Tool with name 'duplicate_func' is already registered."):
        @mcp_instance.register_tool
        def duplicate_func():
            pass

def test_get_tool():
    mcp_instance = MCP()

    @mcp_instance.register_tool
    def get_this_func():
        pass

    tool = mcp_instance.get_tool("get_this_func")
    assert tool is not None
    assert tool.name == "get_this_func"
    assert mcp_instance.get_tool("non_existent_func") is None

def test_execute_tool():
    mcp_instance = MCP()

    @mcp_instance.register_tool
    def multiply(x: int, y: int) -> int:
        return x * y

    result = mcp_instance.execute_tool("multiply", x=2, y=3)
    assert result == 6

def test_execute_non_existent_tool_raises_error():
    mcp_instance = MCP()
    with pytest.raises(ValueError, match="Tool with name 'non_existent' not found."):
        mcp_instance.execute_tool("non_existent")

def test_tool_prompt_generation():
    mcp_instance = MCP(description="A test AI.")

    @mcp_instance.register_tool
    def greet(name: str) -> str:
        """Greets the given name."""
        return f"Hello, {name}!"

    @mcp_instance.register_tool
    def calculate(a: int, b: int) -> int:
        """Calculates the sum of two numbers."""
        return a + b

    prompt = mcp_instance.tool_prompt()
    assert "A test AI." in prompt
    assert "Available Tools:" in prompt
    assert "- greet(name: str): Greets the given name." in prompt
    assert "- calculate(a: int, b: int): Calculates the sum of two numbers." in prompt
    assert "Any" not in prompt # Ensure no 'Any' if types are specified

def test_tool_prompt_with_empty_tools():
    mcp_instance = MCP()
    prompt = mcp_instance.tool_prompt()
    assert "No tools available." in prompt

def test_tool_prompt_with_no_docstring_or_description():
    mcp_instance = MCP()

    @mcp_instance.register_tool
    def no_doc_func():
        pass

    prompt = mcp_instance.tool_prompt()
    assert "- no_doc_func(): " in prompt # Expect empty description
