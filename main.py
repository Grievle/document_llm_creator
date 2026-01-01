"""Deepagents come with planning, filesystem, and subagents."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, InterruptOnConfig, TodoListMiddleware
from langchain.agents.middleware.summarization import SummarizationMiddleware
from langchain.agents.middleware.types import AgentMiddleware
from langchain.agents.structured_output import ResponseFormat
# from langchain_anthropic import ChatAnthropic
# from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.cache.base import BaseCache
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from backends.protocol import BackendFactory, BackendProtocol
from middleware.filesystem import FilesystemMiddleware
from middleware.patch_tool_calls import PatchToolCallsMiddleware


# from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from backends import CompositeBackend
from backends.filesystem import FilesystemBackend
from langgraph.checkpoint.memory import InMemorySaver
from middleware.skills import SkillsMiddleware
from langchain.agents.middleware import (
    InterruptOnConfig,
)
from pathlib import Path
import os
from middleware.nodejs import NodejsMiddleware
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from prompt import get_system_prompt
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LANGFUSE_API_KEY = os.getenv("LANGFUSE_API_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")
LANGFUSE_PROJECT = os.getenv("LANGFUSE_PROJECT")

BASE_AGENT_PROMPT = "In order to complete the objective that the user asks of you, you have access to a number of standard tools."


def get_default_model() -> ChatOpenAI:
    """Get the default model for deep agents.

    Returns:
        ChatAnthropic instance configured with Claude Sonnet 4.
    """
    return ChatOpenAI(
        model_name="gpt-5",
        max_tokens=20000,
    )


def create_deep_agent(
    model: str | BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
    *,
    system_prompt: str | None = None,
    middleware: Sequence[AgentMiddleware] = (),
    # subagents: list[SubAgent | CompiledSubAgent] | None = None,
    response_format: ResponseFormat | None = None,
    context_schema: type[Any] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    backend: BackendProtocol | BackendFactory | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
) -> CompiledStateGraph:
    """Create a deep agent.

    This agent will by default have access to a tool to write todos (write_todos),
    seven file and execution tools: ls, read_file, write_file, edit_file, glob, grep, execute,
    and a tool to call subagents.

    The execute tool allows running shell commands if the backend implements SandboxBackendProtocol.
    For non-sandbox backends, the execute tool will return an error message.

    Args:
        model: The model to use. Defaults to Claude Sonnet 4.
        tools: The tools the agent should have access to.
        system_prompt: The additional instructions the agent should have. Will go in
            the system prompt.
        middleware: Additional middleware to apply after standard middleware.
        subagents: The subagents to use. Each subagent should be a dictionary with the
            following keys:
                - `name`
                - `description` (used by the main agent to decide whether to call the
                  sub agent)
                - `prompt` (used as the system prompt in the subagent)
                - (optional) `tools`
                - (optional) `model` (either a LanguageModelLike instance or dict
                  settings)
                - (optional) `middleware` (list of AgentMiddleware)
        response_format: A structured output response format to use for the agent.
        context_schema: The schema of the deep agent.
        checkpointer: Optional checkpointer for persisting agent state between runs.
        store: Optional store for persistent storage (required if backend uses StoreBackend).
        backend: Optional backend for file storage and execution. Pass either a Backend instance
            or a callable factory like `lambda rt: StateBackend(rt)`. For execution support,
            use a backend that implements SandboxBackendProtocol.
        interrupt_on: Optional Dict[str, bool | InterruptOnConfig] mapping tool names to
            interrupt configs.
        debug: Whether to enable debug mode. Passed through to create_agent.
        name: The name of the agent. Passed through to create_agent.
        cache: The cache to use for the agent. Passed through to create_agent.

    Returns:
        A configured deep agent.
    """
    if model is None:
        model = get_default_model()

    if (
        model.profile is not None
        and isinstance(model.profile, dict)
        and "max_input_tokens" in model.profile
        and isinstance(model.profile["max_input_tokens"], int)
    ):
        trigger = ("fraction", 0.85)
        keep = ("fraction", 0.10)
    else:
        trigger = ("tokens", 170000)
        keep = ("messages", 6)

    deepagent_middleware = [
        TodoListMiddleware(),
        FilesystemMiddleware(backend=backend),
        # SubAgentMiddleware(
        #     default_model=model,
        #     default_tools=tools,
        #     subagents=subagents if subagents is not None else [],
        #     default_middleware=[
        #         TodoListMiddleware(),
        #         FilesystemMiddleware(backend=backend),
        #         SummarizationMiddleware(
        #             model=model,
        #             trigger=trigger,
        #             keep=keep,
        #             trim_tokens_to_summarize=None,
        #         ),
        #         AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
        #         PatchToolCallsMiddleware(),
        #     ],
        #     default_interrupt_on=interrupt_on,
        #     general_purpose_agent=True,
        # ),
        SummarizationMiddleware(
            model=model,
            trigger=trigger,
            keep=keep,
            trim_tokens_to_summarize=None,
        ),
        # AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
        PatchToolCallsMiddleware(),
    ]
    if middleware:
        deepagent_middleware.extend(middleware)
    if interrupt_on is not None:
        deepagent_middleware.append(HumanInTheLoopMiddleware(interrupt_on=interrupt_on))

    return create_agent(
        model,
        system_prompt=system_prompt + "\n\n" + BASE_AGENT_PROMPT if system_prompt else BASE_AGENT_PROMPT,
        tools=tools,
        middleware=deepagent_middleware,
        response_format=response_format,
        context_schema=context_schema,
        checkpointer=checkpointer,
        store=store,
        debug=debug,
        name=name,
        cache=cache,
    ).with_config({"recursion_limit": 1000})


def main():

    
    # Initialize Langfuse client
    langfuse = get_client()
    
    # Verify connection
    if langfuse.auth_check():
        print("Langfuse client is authenticated and ready!")
    else:
        print("Authentication failed. Please check your credentials and host.")
    
    # Initialize Langfuse CallbackHandler for LangChain (tracing)
    langfuse_handler = CallbackHandler()

    # model = ChatAnthropic(
    #     model_name="claude-sonnet-4-5-20250929",
    #     max_tokens=20000,
    # )

    model = ChatOpenAI(
        model="gpt-5",
        api_key=OPENAI_API_KEY,
    )

    composite_backend = CompositeBackend(
            default=FilesystemBackend(),  # Current working directory
            routes={},  # No virtualization - use real paths
        )
    agent_middleware = []
    agent_middleware.append(
        SkillsMiddleware(
            skills_dir='skills',
            assistant_id="doc_creator",
        )
    )
    shell_env = os.environ.copy()
    
    agent_middleware.append(
        NodejsMiddleware(
            workspace_root=str(Path.cwd()),
            env=shell_env,
        )
    )
    agent = create_deep_agent(
        model=model,
        system_prompt=get_system_prompt(),
        # tools=tools,
        backend=composite_backend,
        middleware=agent_middleware,
        # interrupt_on=_add_interrupt_on(),
        # checkpointer=InMemorySaver(),
    )# .with_config(config)


    # model.invoke("피피티 한페이지 만들어봐. 홍길동 제목으로", config={"callbacks": [langfuse_handler]})
    import pdb;pdb.set_trace()
    for chunk in agent.stream(
                {"messages": [{"role": "user", "content": """
                PPT 스킬 읽어서 설명해줘.
                
                """.strip()}]},
                stream_mode=["messages", "updates"],  # Dual-mode for HITL support
                subgraphs=True,
                durability="exit",
                config={"callbacks": [langfuse_handler]},
                # callbacks=[langfuse_handler],
            ):

        try:
            if chunk[1] == 'messages':
                message, _metadata, dd = chunk
                print(dd[0].content, end="")
                # if isinstance(dd[0], ToolMessage):
                #     pass
                #     # print("--------------------------------")
                #     # print(dd[0].content)
                #     # print("--------------------------------")
                # elif 'text' in dd[0].content[0].keys():
                #     # print(dd[0].content[0]['text'], end="")
                #     print(dd[0].content, end="")
                # elif 'partial_json' in dd[0].content[0].keys():
                #     print(dd[0].content[0]['partial_json'], end="")
                # else:
                #     pass
            else:
                print(chunk[2])
                    # print(dd[0].content[0], end="")
            
        except:
            pass
            print(chunk[2])
            pass
        # import pdb; pdb.set_trace() 


if __name__ == "__main__":
    main()