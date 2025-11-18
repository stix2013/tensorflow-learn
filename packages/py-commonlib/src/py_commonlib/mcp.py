"""
Core components for the Model Context Protocol (MCP).
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, NamedTuple


class Tool(NamedTuple):
    """Represents a tool that can be executed."""

    name: str
    description: str
    func: Callable[..., Any]
    params: List[inspect.Parameter]


class MCP:
    """A registry for tools that can be executed by the model."""

    def __init__(self, description: str = "A helpful AI assistant."):
        self._tools: Dict[str, Tool] = {}
        self.description = description

    def register_tool(self, func: Callable[..., Any] | None = None, description: str | None = None) -> Callable[..., Any]:
        """A decorator to register a function as a tool."""
        def decorator(f: Callable[..., Any]) -> Callable[..., Any]:
            name = f.__name__
            if name in self._tools:
                raise ValueError(f"Tool with name '{name}' is already registered.")

            sig = inspect.signature(f)

            self._tools[name] = Tool(
                name=name,
                description=description or f.__doc__ or "",
                func=f,
                params=list(sig.parameters.values()),
            )
            return f

        if func is None:
            # Called with arguments, return a decorator
            return decorator
        else:
            # Called without arguments, apply decorator directly
            return decorator(func)

    def get_tool(self, name: str) -> Tool | None:
        """Retrieves a tool by its name."""
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        """Returns a list of all registered tools."""
        return list(self._tools.values())

    def execute_tool(self, name: str, **kwargs: Any) -> Any:
        """Executes a tool by name with the given arguments."""
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool with name '{name}' not found.")

        # You could add more sophisticated argument binding here if needed
        return tool.func(**kwargs)

    def tool_prompt(self) -> str:
        """Generates a prompt describing the available tools."""
        prompt = f"{self.description}\n\n"
        prompt += "Available Tools:\n"
        if not self._tools:
            prompt += "  No tools available.\n"
            return prompt

        for tool in self.list_tools():
            param_str = ", ".join(f"{p.name}: {p.annotation if isinstance(p.annotation, str) else (p.annotation.__name__ if p.annotation != inspect.Parameter.empty else 'Any')}" for p in tool.params)
            prompt += f"- {tool.name}({param_str}): {tool.description}\n"

        return prompt

mcp = MCP()

