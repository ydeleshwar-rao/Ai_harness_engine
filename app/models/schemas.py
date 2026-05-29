# app/models/schemas.py
# ─────────────────────────────────────────────────────────────────────────────
# All shared Pydantic models used across the entire AI harness.
# No business logic here — pure data contracts.

from __future__ import annotations
from typing import Any, AsyncIterator, Literal, Optional, Union
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════════
# PROVIDER  — user brings their own LLM, fully provider-agnostic
# ═══════════════════════════════════════════════════════════════════════════════

class ProviderConfig(BaseModel):
    """
    One LLM endpoint.  Works for any provider:
      cloud  → model="claude-sonnet-4-6",  api_key="sk-ant-..."
      openai → model="gpt-4o",             api_key="sk-..."
      gemini → model="gemini/gemini-pro",  api_key="AIza..."
      ollama → model="ollama/llama3.2",    api_base="http://localhost:11434"
      custom → model="openai/my-model",    api_base="http://192.168.1.5:8080/v1"
    """
    model:    str
    api_base: Optional[str] = None   # for local / self-hosted
    api_key:  Optional[str] = None   # user's own key — never stored in plain text


class ModelRouterConfig(BaseModel):
    """
    User maps task complexity levels to providers.
    Complexity 1-3 = simple, 4-6 = medium, 7-10 = complex.
    If only `default` is set, all tasks use the same model.
    """
    default:  Optional[ProviderConfig] = None
    simple:   Optional[ProviderConfig] = None   # complexity 1–3
    medium:   Optional[ProviderConfig] = None   # complexity 4–6
    complex:  Optional[ProviderConfig] = None   # complexity 7–10


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE CONFIGS  — user-defined, zero hardcoding
# ═══════════════════════════════════════════════════════════════════════════════

class PromptEngineConfig(BaseModel):
    """
    Single LLM call with a user-written template.
    Variables in double-braces:  "Hello {{name}}, summarise {{text}}"
    """
    system_prompt:   str
    user_template:   str
    variables:       list[str]              = Field(default_factory=list)
    output_schema:   Optional[dict]         = None  # JSON schema → structured output
    complexity:      int                    = Field(5, ge=1, le=10)
    temperature:     float                  = Field(0.7, ge=0.0, le=2.0)
    max_tokens:      int                    = Field(1024, ge=1)


class ChainStep(BaseModel):
    """One step inside a chain flow."""
    name:           str
    prompt_template: str           # can reference {{input}} and {{prev_step_name}}
    output_schema:  Optional[dict] = None
    complexity:     int            = Field(5, ge=1, le=10)
    temperature:    float          = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int            = Field(1024, ge=1)


class ChainEngineConfig(BaseModel):
    """
    Sequential LLM steps — output of each step feeds into the next.
    """
    steps: list[ChainStep] = Field(min_length=1)


class RagEngineConfig(BaseModel):
    """
    Retrieval-Augmented Generation — user uploads docs, AI answers from them.
    """
    system_prompt:   str   = "Answer using only the provided context. If unsure, say so."
    chunk_size:      int   = Field(512,  ge=128, le=4096)
    chunk_overlap:   int   = Field(50,   ge=0,   le=512)
    top_k:           int   = Field(4,    ge=1,   le=20)
    complexity:      int   = Field(5,    ge=1,   le=10)
    temperature:     float = Field(0.3,  ge=0.0, le=2.0)
    max_tokens:      int   = Field(1024, ge=1)


class CustomTool(BaseModel):
    """A user-defined tool the agent can call (HTTP endpoint)."""
    name:        str
    description: str                  # LLM reads this to decide when to use it
    url:         str                  # POST endpoint
    method:      str = "POST"
    headers:     dict[str, str] = Field(default_factory=dict)
    input_schema: Optional[dict] = None  # JSON schema for tool args


class MCPServer(BaseModel):
    """An MCP (Model Context Protocol) server the agent can call tools from."""
    name:       str
    url:        str                           # e.g. "http://localhost:8080"
    transport:  Literal["http", "stdio"] = "http"
    headers:    dict[str, str] = Field(default_factory=dict)
    auth_token: Optional[str]  = None        # added to Authorization header


class AgentEngineConfig(BaseModel):
    """
    Autonomous AI agent using ReAct (Reason + Act) loop via LangGraph.
    User writes instructions; user picks built-in tools, custom HTTP tools,
    and/or MCP servers (Model Context Protocol).
    """
    instructions:   str
    tools: list[Literal[
        "http_request",
        "calculator",
        "datetime",
        "json_parser",
    ]] = Field(default_factory=list)
    custom_tools:   list[CustomTool] = Field(default_factory=list)
    mcp_servers:    list[MCPServer]  = Field(default_factory=list)
    max_iterations: int   = Field(10, ge=1, le=50)
    complexity:     int   = Field(8,  ge=1, le=10)
    temperature:    float = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int   = Field(2048, ge=1)


# ═══════════════════════════════════════════════════════════════════════════════
# NEW ENGINE CONFIGS  (Phase 1 / 2 / 3)
# ═══════════════════════════════════════════════════════════════════════════════

class StreamEngineConfig(BaseModel):
    """
    Streaming version of PromptEngine.
    Returns tokens via SSE as they arrive instead of waiting for the full reply.
    """
    system_prompt:  str
    user_template:  str
    variables:      list[str]      = Field(default_factory=list)
    complexity:     int            = Field(5, ge=1, le=10)
    temperature:    float          = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int            = Field(1024, ge=1)


class VisionEngineConfig(BaseModel):
    """
    Multimodal engine — accepts an image (URL or base64) + text prompt.
    Works with GPT-4o, Claude 3.x, Gemini 1.5 Pro and above.
    """
    system_prompt:  str            = "Analyze the provided image and respond helpfully."
    user_template:  str            = "{{input}}"
    output_schema:  Optional[dict] = None
    complexity:     int            = Field(7, ge=1, le=10)
    temperature:    float          = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int            = Field(1024, ge=1)


class GraphRagEngineConfig(BaseModel):
    """
    GraphRAG — like RagEngine but builds an entity relationship graph on top
    of chunks so related context is surfaced even when not semantically close.

    On document index: LLM extracts entities + relations, stored as metadata.
    On query: vector search → expand entity neighbors → richer context window.
    """
    system_prompt:      str   = "Answer using only the provided knowledge graph context. If unsure, say so."
    chunk_size:         int   = Field(512, ge=128, le=4096)
    chunk_overlap:      int   = Field(50,  ge=0,   le=512)
    top_k:              int   = Field(4,   ge=1,   le=20)
    hop_depth:          int   = Field(1,   ge=0,   le=3)   # entity neighbor hops
    extract_entities:   bool  = True                        # LLM entity extraction on index
    complexity:         int   = Field(5,   ge=1,   le=10)
    temperature:        float = Field(0.3, ge=0.0, le=2.0)
    max_tokens:         int   = Field(1024, ge=1)


class AgentRole(BaseModel):
    """One agent inside a multi-agent crew."""
    name:           str
    instructions:   str
    tools:          list[str]       = Field(default_factory=list)
    custom_tools:   list[CustomTool]= Field(default_factory=list)
    complexity:     int             = Field(7, ge=1, le=10)
    temperature:    float           = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int             = Field(1024, ge=1)


class MultiAgentEngineConfig(BaseModel):
    """
    Multi-agent engine — a crew of AI agents working together.

    Modes:
      pipeline   — agents run in sequence; each reads the previous output
      parallel   — all agents run concurrently; supervisor merges results
      supervisor — LLM supervisor decides which agent to call next
    """
    supervisor_instructions: str  = "Coordinate the agents to complete the task as thoroughly as possible."
    agents:       list[AgentRole]  = Field(min_length=1)
    mode:         Literal["pipeline", "parallel", "supervisor"] = "pipeline"
    max_rounds:   int              = Field(3, ge=1, le=10)
    complexity:   int              = Field(7, ge=1, le=10)
    temperature:  float            = Field(0.7, ge=0.0, le=2.0)
    max_tokens:   int              = Field(2048, ge=1)


class DSPyEngineConfig(BaseModel):
    """
    DSPy engine — programmatic LLM pipelines with auto-optimized prompts.
    Define input/output fields and optional few-shot examples; DSPy handles
    the rest.

    program_type:
      predict          — single-step LLM call
      chain_of_thought — step-by-step reasoning before the answer
    """
    program_type:   Literal["predict", "chain_of_thought"] = "chain_of_thought"
    task_description: str                               = ""
    input_fields:   list[str]  = Field(default_factory=lambda: ["input"])
    output_fields:  list[str]  = Field(default_factory=lambda: ["output"])
    examples:       list[dict] = Field(default_factory=list)
    complexity:     int        = Field(5, ge=1, le=10)
    temperature:    float      = Field(0.7, ge=0.0, le=2.0)
    max_tokens:     int        = Field(1024, ge=1)


# Union of all engine configs
EngineConfig = Union[
    PromptEngineConfig,
    ChainEngineConfig,
    RagEngineConfig,
    AgentEngineConfig,
    StreamEngineConfig,
    VisionEngineConfig,
    GraphRagEngineConfig,
    MultiAgentEngineConfig,
    DSPyEngineConfig,
]


# ═══════════════════════════════════════════════════════════════════════════════
# FLOW  — top-level user-defined AI flow (stored in Supabase)
# ═══════════════════════════════════════════════════════════════════════════════

class FlowCreateRequest(BaseModel):
    name:          str
    description:   Optional[str]    = None
    engine_type:   Literal["prompt", "chain", "rag", "agent", "stream", "vision", "graph_rag", "multi_agent", "dspy"]
    provider:      ModelRouterConfig
    engine_config: dict             # raw dict — validated by engine at runtime
    is_active:     bool             = True


class FlowUpdateRequest(BaseModel):
    name:          Optional[str]    = None
    description:   Optional[str]    = None
    provider:      Optional[ModelRouterConfig] = None
    engine_config: Optional[dict]   = None
    is_active:     Optional[bool]   = None


class FlowResponse(BaseModel):
    id:            str
    user_id:       str
    name:          str
    description:   Optional[str]
    engine_type:   str
    provider:      dict
    engine_config: dict
    webhook_token: str
    is_active:     bool
    created_at:    str
    updated_at:    str


# ═══════════════════════════════════════════════════════════════════════════════
# EXECUTION  — run a flow
# ═══════════════════════════════════════════════════════════════════════════════

class ExecuteRequest(BaseModel):
    """
    Body for  POST /execute/{flow_id}
    or        POST /webhooks/{webhook_token}
    """
    input:     str                         # main text input
    variables: dict[str, Any]  = Field(default_factory=dict)
    stream:    bool            = False     # stream tokens back via SSE


class ExecuteResponse(BaseModel):
    flow_id:      str
    execution_id: str
    output:       Any                      # string | dict | list
    model_used:   str
    tokens_input: int
    tokens_output: int
    cost_usd:     float
    cache_hit:    bool
    duration_ms:  int
    status:       Literal["success", "failed"]
    error:        Optional[str] = None
