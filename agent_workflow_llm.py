"""
Enhanced Agent Workflow with LLM Integration and Thought Streaming.
Supports streaming internal thoughts like Claude Code for full interpretability.
"""
from __future__ import annotations
import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, AsyncIterator, Literal
from contextlib import asynccontextmanager

from pydantic import BaseModel, Field

try:
    from redis.asyncio import Redis
except ImportError:
    Redis = None

from pydantic_graph import BaseNode, End, Graph, GraphRunContext


# ==========================================
# 1. THOUGHT STREAMING SYSTEM
# ==========================================

class ThoughtType(str, Enum):
    """Types of thoughts that can be emitted."""
    REASONING = "reasoning"  # Internal reasoning/planning
    TOOL_USE = "tool_use"  # Using a tool/API
    OBSERVATION = "observation"  # Observing results
    PLANNING = "planning"  # Making a plan
    REFLECTION = "reflection"  # Reflecting on progress
    DECISION = "decision"  # Making a decision
    ERROR = "error"  # Handling an error
    SUCCESS = "success"  # Successful completion


@dataclass
class Thought:
    """A single thought in the agent's reasoning process."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: ThoughtType = ThoughtType.REASONING
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    node_id: str = ""
    node_name: str = ""


class ThoughtStream:
    """Manages streaming thoughts to multiple subscribers."""

    def __init__(self):
        self._subscribers: List[asyncio.Queue] = []
        self._thought_history: List[Thought] = []

    def subscribe(self) -> asyncio.Queue:
        """Subscribe to thought stream."""
        queue = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue):
        """Unsubscribe from thought stream."""
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    async def emit(self, thought: Thought):
        """Emit a thought to all subscribers."""
        self._thought_history.append(thought)

        # Send to all subscribers
        for queue in self._subscribers:
            await queue.put(thought)

    def get_history(self) -> List[Thought]:
        """Get all thoughts emitted so far."""
        return list(self._thought_history)


# ==========================================
# 2. LLM INTEGRATION
# ==========================================

@dataclass
class LLMMessage:
    """A message in LLM conversation."""
    role: Literal["user", "assistant", "system"]
    content: str


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    reasoning: Optional[str] = None  # Extended thinking/reasoning
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(ABC):
    """Abstract LLM provider."""

    @abstractmethod
    async def generate(
            self,
            messages: List[LLMMessage],
            system: Optional[str] = None,
            stream_thoughts: bool = True
    ) -> AsyncIterator[Thought | LLMResponse]:
        """Generate response, optionally streaming thoughts."""
        pass


class MockLLMProvider(BaseLLMProvider):
    """Mock LLM for testing that simulates streaming thoughts."""

    async def generate(
            self,
            messages: List[LLMMessage],
            system: Optional[str] = None,
            stream_thoughts: bool = True
    ) -> AsyncIterator[Thought | LLMResponse]:
        """Simulate LLM thinking process."""

        # Simulate thinking
        if stream_thoughts:
            yield Thought(
                type=ThoughtType.REASONING,
                content="Analyzing the user's request...",
                metadata={"stage": "initial_analysis"}
            )
            await asyncio.sleep(0.1)

            yield Thought(
                type=ThoughtType.PLANNING,
                content="Planning my approach: I'll break this into steps",
                metadata={"stage": "planning"}
            )
            await asyncio.sleep(0.1)

            yield Thought(
                type=ThoughtType.TOOL_USE,
                content="Checking available tools and resources",
                metadata={"stage": "tool_selection"}
            )
            await asyncio.sleep(0.1)

        # Return final response
        user_msg = next((m for m in messages if m.role == "user"), None)
        content = f"Processed request: {user_msg.content if user_msg else 'N/A'}"

        yield LLMResponse(
            content=content,
            reasoning="I analyzed the request and formulated a response",
            metadata={"tokens": 150, "model": "mock-gpt-4"}
        )


class AnthropicLLMProvider(BaseLLMProvider):
    """
    Integration with Anthropic API.
    Uses extended thinking feature for streaming internal reasoning.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        # In production, initialize Anthropic client here

    async def generate(
            self,
            messages: List[LLMMessage],
            system: Optional[str] = None,
            stream_thoughts: bool = True
    ) -> AsyncIterator[Thought | LLMResponse]:
        """
        Generate using Anthropic API with streaming thoughts.

        In production, this would use the actual Anthropic SDK:

        import anthropic
        client = anthropic.AsyncAnthropic(api_key=self.api_key)

        async with client.messages.stream(
            model="claude-opus-4-20250514",
            max_tokens=4096,
            thinking={
                "type": "enabled",
                "budget_tokens": 2000
            },
            messages=[{"role": m.role, "content": m.content} for m in messages]
        ) as stream:
            async for event in stream:
                if event.type == "content_block_start":
                    if event.content_block.type == "thinking":
                        # This is extended thinking
                        pass
                elif event.type == "content_block_delta":
                    if hasattr(event.delta, "thinking"):
                        # Stream thinking as thoughts
                        yield Thought(
                            type=ThoughtType.REASONING,
                            content=event.delta.thinking,
                            metadata={"stream": True}
                        )
                    elif hasattr(event.delta, "text"):
                        # Accumulate text for final response
                        pass
        """

        # For now, fallback to mock behavior
        mock = MockLLMProvider()
        async for item in mock.generate(messages, system, stream_thoughts):
            yield item


class OpenAILLMProvider(BaseLLMProvider):
    """
    Integration with OpenAI API.
    Simulates thinking stream for compatibility.
    """

    def __init__(self, api_key: Optional[str] = None):
        import os
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError(
                "OpenAI library not installed. Run: pip install openai"
            )

    async def generate(
            self,
            messages: List[LLMMessage],
            system: Optional[str] = None,
            stream_thoughts: bool = True
    ) -> AsyncIterator[Thought | LLMResponse]:
        """
        Generate using OpenAI API.
        Simulates thinking stream since OpenAI doesn't have native extended thinking.
        """

        # Emit planning thought
        if stream_thoughts:
            yield Thought(
                type=ThoughtType.PLANNING,
                content="Preparing request to OpenAI GPT-4...",
                metadata={"stage": "initialization"}
            )

            yield Thought(
                type=ThoughtType.REASONING,
                content="Analyzing the query and formulating response strategy...",
                metadata={"stage": "analysis"}
            )

        # Prepare messages for OpenAI
        openai_messages = []

        if system:
            openai_messages.append({
                "role": "system",
                "content": system
            })

        for msg in messages:
            openai_messages.append({
                "role": msg.role,
                "content": msg.content
            })

        if stream_thoughts:
            yield Thought(
                type=ThoughtType.TOOL_USE,
                content=f"Calling OpenAI API with {len(openai_messages)} messages...",
                metadata={"stage": "api_call", "message_count": len(openai_messages)}
            )

        try:
            # Call OpenAI API
            response = await self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=openai_messages,
                temperature=0.7,
                max_tokens=2000
            )

            content = response.choices[0].message.content

            if stream_thoughts:
                yield Thought(
                    type=ThoughtType.OBSERVATION,
                    content=f"Received response from OpenAI ({response.usage.total_tokens} tokens used)",
                    metadata={
                        "stage": "response_received",
                        "tokens": response.usage.total_tokens,
                        "model": response.model,
                        "response_content": content,
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens
                    }
                )

            # Return final response
            yield LLMResponse(
                content=content,
                reasoning=f"Generated using {response.model}",
                metadata={
                    "model": response.model,
                    "tokens": response.usage.total_tokens,
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens
                }
            )

        except Exception as e:
            if stream_thoughts:
                yield Thought(
                    type=ThoughtType.ERROR,
                    content=f"OpenAI API error: {str(e)}",
                    metadata={"stage": "error", "error": str(e)}
                )
            raise


# ==========================================
# 3. ENHANCED STATE WITH THOUGHT TRACKING
# ==========================================

class TraceNode(BaseModel):
    """Enhanced trace node with thought tracking."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    weight: float = 1.0
    children: List[TraceNode] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    status: str = "running"

    # NEW: Thought tracking
    thoughts: List[Dict[str, Any]] = Field(default_factory=list)

    def add_thought(self, thought: Thought) -> TraceNode:
        """Returns new node with thought added."""
        thought_dict = {
            "id": thought.id,
            "type": thought.type.value,
            "content": thought.content,
            "metadata": thought.metadata,
            "timestamp": thought.timestamp.isoformat()
        }
        new_thoughts = [*self.thoughts, thought_dict]
        return self.model_copy(update={"thoughts": new_thoughts})

    def add_child(self, name: str, weight: float = 1.0, **kwargs) -> tuple[TraceNode, TraceNode]:
        """Returns (new_parent, child) tuple."""
        child = TraceNode(name=name, weight=weight, metadata=kwargs)
        new_children = [*self.children, child]
        new_parent = self.model_copy(update={"children": new_children})
        return new_parent, child

    def update_metadata(self, **kwargs) -> TraceNode:
        """Returns new node with updated metadata."""
        new_metadata = {**self.metadata, **kwargs}
        return self.model_copy(update={"metadata": new_metadata})

    def mark_completed(self) -> TraceNode:
        """Returns new node marked as completed."""
        return self.model_copy(update={
            "completed_at": datetime.now(),
            "status": "completed"
        })

    def mark_failed(self, error: str) -> TraceNode:
        """Returns new node marked as failed."""
        return self.model_copy(update={
            "completed_at": datetime.now(),
            "status": "failed",
            "metadata": {**self.metadata, "error": error}
        })

    def find_and_replace(self, node_id: str, replacement: TraceNode) -> TraceNode:
        """Recursively finds and replaces a node."""
        if self.id == node_id:
            return replacement

        new_children = []
        for child in self.children:
            new_children.append(child.find_and_replace(node_id, replacement))

        if new_children != self.children:
            return self.model_copy(update={"children": new_children})
        return self

    def get_descendants_count(self) -> int:
        """Calculates total descendants."""
        count = len(self.children)
        for child in self.children:
            count += child.get_descendants_count()
        return count


@dataclass(frozen=True)
class AgentState:
    """Enhanced immutable state with thought streaming."""
    thread_id: str
    query: str
    trace_root: TraceNode
    current_trace_id: str
    node_index: Dict[str, TraceNode] = field(default_factory=dict)
    execution_metadata: Dict[str, Any] = field(default_factory=dict)

    # NEW: Thought stream
    thought_stream: Optional[ThoughtStream] = None

    def __post_init__(self):
        """Build node index if not provided."""
        if not self.node_index:
            index = self._build_index(self.trace_root)
            object.__setattr__(self, 'node_index', index)

    def _build_index(self, node: TraceNode, index: Optional[Dict[str, TraceNode]] = None) -> Dict[str, TraceNode]:
        """Recursively build node index."""
        if index is None:
            index = {}
        index[node.id] = node
        for child in node.children:
            self._build_index(child, index)
        return index

    def get_current_node(self) -> Optional[TraceNode]:
        """O(1) lookup of current node."""
        return self.node_index.get(self.current_trace_id)

    async def emit_thought(self, thought: Thought):
        """Emit thought to stream and attach to current node."""
        # Set node context
        current = self.get_current_node()
        if current:
            thought.node_id = current.id
            thought.node_name = current.name

        # Emit to stream
        if self.thought_stream:
            await self.thought_stream.emit(thought)

    def with_new_trace_node(self, parent_id: str, name: str, weight: float = 1.0, **metadata) -> tuple[
        AgentState, TraceNode]:
        """Returns (new_state, new_node) with tree updated immutably."""
        parent = self.node_index.get(parent_id)
        if not parent:
            raise ValueError(f"Parent node {parent_id} not found")

        new_parent, child = parent.add_child(name, weight, **metadata)
        new_root = self.trace_root.find_and_replace(parent_id, new_parent)
        new_index = self._build_index(new_root)

        return replace(
            self,
            trace_root=new_root,
            current_trace_id=child.id,
            node_index=new_index
        ), child

    def update_current_node(self, updated_node: TraceNode) -> AgentState:
        """Returns new state with current node updated."""
        new_root = self.trace_root.find_and_replace(self.current_trace_id, updated_node)
        new_index = self._build_index(new_root)

        return replace(
            self,
            trace_root=new_root,
            node_index=new_index
        )

    def with_execution_metadata(self, **kwargs) -> AgentState:
        """Returns new state with updated execution metadata."""
        new_metadata = {**self.execution_metadata, **kwargs}
        return replace(self, execution_metadata=new_metadata)

    def serialize(self) -> Dict[str, Any]:
        """Serialize state for checkpointing."""
        return {
            "thread_id": self.thread_id,
            "query": self.query,
            "trace_root": self.trace_root.model_dump(),
            "current_trace_id": self.current_trace_id,
            "execution_metadata": self.execution_metadata
        }

    @classmethod
    def deserialize(cls, data: Dict[str, Any], thought_stream: Optional[ThoughtStream] = None) -> AgentState:
        """Deserialize state from checkpoint."""
        trace_root = TraceNode(**data["trace_root"])
        return cls(
            thread_id=data["thread_id"],
            query=data["query"],
            trace_root=trace_root,
            current_trace_id=data["current_trace_id"],
            execution_metadata=data.get("execution_metadata", {}),
            thought_stream=thought_stream
        )


# ==========================================
# 4. ENHANCED DEPENDENCIES
# ==========================================

@dataclass
class GraphDeps:
    """Enhanced dependencies with LLM and thought streaming."""
    llm_provider: BaseLLMProvider
    timeout_seconds: float = 300.0

    async def think(
            self,
            ctx: GraphRunContext[AgentState],
            messages: List[LLMMessage],
            system: Optional[str] = None
    ) -> LLMResponse:
        """
        Call LLM and stream thoughts to the current node.
        This is the main interface nodes use to interact with LLM.
        """
        response = None

        async for item in self.llm_provider.generate(messages, system, stream_thoughts=True):
            if isinstance(item, Thought):
                # Emit thought to stream
                await ctx.state.emit_thought(item)

                # Also attach to current node
                current = ctx.state.get_current_node()
                if current:
                    updated = current.add_thought(item)
                    ctx.state = ctx.state.update_current_node(updated)

            elif isinstance(item, LLMResponse):
                response = item

        if response is None:
            raise ValueError("LLM did not return a response")

        return response


# ==========================================
# 5. HELPER FUNCTIONS FOR TRACKING
# ==========================================

async def track_node_entry(ctx: GraphRunContext[AgentState], node_name: str):
    """Helper to track node entry."""
    await ctx.state.emit_thought(Thought(
        type=ThoughtType.PLANNING,
        content=f"Entering {node_name}",
        metadata={"action": "node_enter"}
    ))

    # Update trace tree
    new_state, new_trace_node = ctx.state.with_new_trace_node(
        parent_id=ctx.state.current_trace_id,
        name=node_name
    )
    return new_state


async def track_node_success(ctx: GraphRunContext[AgentState], node_name: str):
    """Helper to track node success."""
    current_node = ctx.state.get_current_node()
    if current_node:
        completed_node = current_node.mark_completed()
        ctx.state = ctx.state.update_current_node(completed_node)

    await ctx.state.emit_thought(Thought(
        type=ThoughtType.SUCCESS,
        content=f"Completed {node_name} successfully",
        metadata={"action": "node_exit"}
    ))


async def track_node_error(ctx: GraphRunContext[AgentState], node_name: str, error: str):
    """Helper to track node error."""
    await ctx.state.emit_thought(Thought(
        type=ThoughtType.ERROR,
        content=f"Error in {node_name}: {error}",
        metadata={"action": "node_error", "error": error}
    ))

    current_node = ctx.state.get_current_node()
    if current_node:
        failed_node = current_node.mark_failed(error)
        ctx.state = ctx.state.update_current_node(failed_node)


# ==========================================
# 6. CONCRETE NODES
# ==========================================

@dataclass
class AnalyzerNode(BaseNode[AgentState, None, GraphDeps]):
    """Analyzes user query using LLM."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> 'PlannerNode':
        node_name = self.__class__.__name__

        try:
            # Track entry
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REASONING,
                content="Starting query analysis...",
                metadata={"stage": "analysis"}
            ))

            # Use LLM to analyze
            response = await ctx.deps.think(
                ctx,
                messages=[
                    LLMMessage(role="user", content=f"Analyze this query: {ctx.state.query}")
                ],
                system="You are a helpful query analyzer."
            )

            # Store analysis
            ctx.state = ctx.state.with_execution_metadata(
                analysis=response.content,
                analysis_metadata=response.metadata
            )

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.OBSERVATION,
                content=f"Analysis complete: {response.content[:100]}...",
                metadata={
                    "stage": "analysis_complete",
                    "analysis": response.content,
                    "tokens": response.metadata.get("tokens", 0),
                    "model": response.metadata.get("model", "unknown")
                }
            ))

            # Track success
            await track_node_success(ctx, node_name)

            return PlannerNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


@dataclass
class PlannerNode(BaseNode[AgentState, None, GraphDeps]):
    """Creates execution plan using LLM."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> 'ExecutorNode':
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.PLANNING,
                content="Creating execution plan based on analysis...",
                metadata={"stage": "planning"}
            ))

            analysis = ctx.state.execution_metadata.get("analysis", "")

            response = await ctx.deps.think(
                ctx,
                messages=[
                    LLMMessage(role="user", content=f"Create a plan for: {analysis}")
                ],
                system="You are a strategic planner."
            )

            ctx.state = ctx.state.with_execution_metadata(
                plan=response.content,
                plan_steps=response.metadata
            )

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.DECISION,
                content=f"Plan created with {len(response.content.split())} words",
                metadata={
                    "stage": "planning_complete",
                    "plan": response.content,
                    "word_count": len(response.content.split()),
                    "tokens": response.metadata.get("tokens", 0),
                    "model": response.metadata.get("model", "unknown")
                }
            ))

            await track_node_success(ctx, node_name)

            return ExecutorNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


@dataclass
class ExecutorNode(BaseNode[AgentState, None, GraphDeps]):
    """Executes the plan."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> End[str]:
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.TOOL_USE,
                content="Executing planned actions...",
                metadata={"stage": "execution"}
            ))

            plan = ctx.state.execution_metadata.get("plan", "")

            # Simulate execution
            await asyncio.sleep(0.2)

            result = f"Executed plan successfully: {plan[:50]}..."

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REFLECTION,
                content="Execution complete, verifying results...",
                metadata={
                    "stage": "verification",
                    "result": result,
                    "plan_snippet": plan[:200] if plan else "No plan available"
                }
            ))

            await track_node_success(ctx, node_name)

            return End(result)

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


# ==========================================
# 7. HELPER FUNCTIONS
# ==========================================

async def create_initial_state(
        thread_id: str,
        query: str,
        enable_thought_streaming: bool = True
) -> AgentState:
    """Factory for creating initial agent state with thought streaming."""
    root_trace = TraceNode(
        name="ExecutionRoot",
        metadata={"source": "user_request", "query": query}
    )

    thought_stream = ThoughtStream() if enable_thought_streaming else None

    return AgentState(
        thread_id=thread_id,
        query=query,
        trace_root=root_trace,
        current_trace_id=root_trace.id,
        thought_stream=thought_stream
    )


# ==========================================
# 8. DEMO
# ==========================================

async def demo_with_thoughts():
    """Demo showing thought streaming in action."""
    print("🚀 Agent Workflow with LLM Thought Streaming\n")
    print("=" * 60)

    # Setup
    llm = MockLLMProvider()
    deps = GraphDeps(llm_provider=llm, timeout_seconds=30.0)

    # Create state with thought streaming
    state = await create_initial_state(
        thread_id="demo_001",
        query="Analyze the market trends for Q4 2024",
        enable_thought_streaming=True
    )

    # Subscribe to thoughts
    thought_queue = state.thought_stream.subscribe()

    # Start graph execution in background
    graph = Graph(
        nodes=[AnalyzerNode, PlannerNode, ExecutorNode],
        state_type=AgentState
    )

    execution_task = asyncio.create_task(
        graph.run(AnalyzerNode(), state=state, deps=deps)
    )

    # Stream thoughts as they arrive
    print("\n💭 Streaming Thoughts:\n")

    thought_count = 0
    while not execution_task.done():
        try:
            thought = await asyncio.wait_for(thought_queue.get(), timeout=0.1)
            thought_count += 1

            icon = {
                ThoughtType.REASONING: "🤔",
                ThoughtType.PLANNING: "📋",
                ThoughtType.TOOL_USE: "🔧",
                ThoughtType.OBSERVATION: "👁️",
                ThoughtType.DECISION: "⚡",
                ThoughtType.REFLECTION: "💡",
                ThoughtType.ERROR: "❌",
                ThoughtType.SUCCESS: "✅"
            }.get(thought.type, "💬")

            print(f"{icon} [{thought.type.value}] {thought.content}")
            if thought.node_name:
                print(f"   └─ In: {thought.node_name}")

        except asyncio.TimeoutError:
            continue

    # Wait for completion
    result = await execution_task

    print(f"\n✅ Final Result: {result.output}\n")
    print("=" * 60)
    print(f"📊 Total Thoughts Streamed: {thought_count}")
    print(f"📊 Execution Trace Nodes: {state.trace_root.get_descendants_count() + 1}")

    # Show thought history
    print("\n📜 Thought History Summary:")
    history = state.thought_stream.get_history()
    by_type = {}
    for thought in history:
        by_type[thought.type] = by_type.get(thought.type, 0) + 1

    for thought_type, count in sorted(by_type.items(), key=lambda x: x[1], reverse=True):
        print(f"   {thought_type.value}: {count}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(demo_with_thoughts())