"""An agent that lets a tool-calling Ollama model drive the arm through the MCP server."""

from llm_arm.agent.agent import (
    SYSTEM_PROMPT,
    AgentResult,
    ChatClient,
    OllamaAgent,
    ToolCallRecord,
    mcp_tools_to_ollama,
)

__all__ = [
    "SYSTEM_PROMPT",
    "AgentResult",
    "ChatClient",
    "OllamaAgent",
    "ToolCallRecord",
    "mcp_tools_to_ollama",
]
