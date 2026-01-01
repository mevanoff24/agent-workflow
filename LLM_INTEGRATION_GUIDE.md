# Agent Workflow with LLM Integration & Thought Streaming

## 🎯 Overview

A **production-ready agent workflow system** with:
- ✅ **LLM Integration** - Seamless Claude/GPT integration with streaming thoughts
- ✅ **Real-time Thought Streaming** - See internal reasoning like Claude Code
- ✅ **Beautiful Visualization** - Stunning React dashboard with WebSocket streaming
- ✅ **Immutable State** - No race conditions, safe concurrent execution
- ✅ **Full Observability** - Complete execution traces with thought history

---

## 📁 File Structure

```
agent_workflow_llm.py          # Core workflow system with LLM integration
server.py                       # FastAPI WebSocket server
agent_visualizer_live.html     # React visualization dashboard
agent_visualizer.html           # Standalone demo (no backend needed)
```

---

## 🚀 Quick Start

### Option 1: With Real-Time Visualization

```bash
# Install dependencies
pip install fastapi uvicorn websockets pydantic-graph anthropic

# Start the server
python server.py

# Open browser
# Navigate to: http://localhost:9000
```

### Option 2: Programmatic Usage

```python
import asyncio
from agent_workflow_llm import (
    create_initial_state,
    GraphDeps,
    MockLLMProvider,
    AnalyzerNode,
    Graph,
    AgentState
)

async def main():
    # Setup
    llm = MockLLMProvider()
    deps = GraphDeps(llm_provider=llm)
    
    # Create state with thought streaming
    state = await create_initial_state(
        thread_id="demo_001",
        query="Analyze Q4 market trends",
        enable_thought_streaming=True
    )
    
    # Subscribe to thoughts
    thought_queue = state.thought_stream.subscribe()
    
    # Run workflow
    graph = Graph(
        nodes=[AnalyzerNode],
        state_type=AgentState,
        deps_type=GraphDeps
    )
    
    execution_task = asyncio.create_task(
        graph.run(AnalyzerNode(), state=state, deps=deps)
    )
    
    # Stream thoughts
    while not execution_task.done():
        try:
            thought = await asyncio.wait_for(
                thought_queue.get(), 
                timeout=0.1
            )
            print(f"💭 [{thought.type.value}] {thought.content}")
        except asyncio.TimeoutError:
            continue
    
    result = await execution_task
    print(f"✅ Result: {result.output}")

asyncio.run(main())
```

---

## 🧠 LLM Integration

### Using Mock LLM (for testing)

```python
from agent_workflow_llm import MockLLMProvider

llm = MockLLMProvider()
deps = GraphDeps(llm_provider=llm)
```

### Using Anthropic Claude

```python
from agent_workflow_llm import AnthropicLLMProvider
import os

llm = AnthropicLLMProvider(api_key=os.getenv("ANTHROPIC_API_KEY"))
deps = GraphDeps(llm_provider=llm)
```

### Calling LLM from Nodes

```python
from agent_workflow_llm import TrackedNode, LLMMessage

@dataclass
class MyNode(TrackedNode):
    async def execute(self, ctx):
        # Emit a planning thought
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.PLANNING,
            content="Analyzing user query..."
        ))
        
        # Call LLM - automatically streams thoughts
        response = await ctx.deps.think(
            ctx,
            messages=[
                LLMMessage(role="user", content="Analyze this...")
            ],
            system="You are a helpful analyst."
        )
        
        # Emit observation thought
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.OBSERVATION,
            content=f"LLM returned: {response.content[:100]}..."
        ))
        
        return NextNode()
```

---

## 💭 Thought Types

The system supports 8 thought types:

| Type | Icon | Purpose | Example |
|------|------|---------|---------|
| `REASONING` | 🤔 | Internal analysis | "Breaking down the problem into components..." |
| `PLANNING` | 📋 | Planning steps | "Creating execution plan with 3 phases..." |
| `TOOL_USE` | 🔧 | Tool/API calls | "Calling database API with query..." |
| `OBSERVATION` | 👁️ | Results/data | "Retrieved 247 records successfully" |
| `DECISION` | ⚡ | Making choices | "Choosing path A with confidence 0.92" |
| `REFLECTION` | 💡 | Reviewing progress | "Current approach is working well..." |
| `ERROR` | ❌ | Error handling | "Timeout occurred, retrying..." |
| `SUCCESS` | ✅ | Completion | "Task completed successfully!" |

### Emitting Thoughts

```python
# From anywhere in your node
await ctx.state.emit_thought(Thought(
    type=ThoughtType.REASONING,
    content="I'm thinking about how to approach this problem...",
    metadata={"confidence": 0.85}
))
```

---

## 🎨 Visualization Dashboard Features

### Real-Time Thought Stream
- Live streaming of agent's internal thoughts
- Color-coded by thought type
- Shows node context for each thought
- Auto-scrolling to latest thoughts

### Execution Tree
- Visual hierarchy of nodes
- Status indicators (running, completed, failed)
- Thought count per node
- Real-time updates

### Statistics Panel
- Total thoughts emitted
- Nodes executed/completed
- Current execution status
- Live metrics

### Custom Query Input
- Configure your own queries
- Toggle between mock/real LLM
- Start/stop/clear controls

---

## 🏗️ Creating Custom Nodes with Thoughts

### Example: Research Node

```python
from agent_workflow_llm import TrackedNode, ThoughtType, Thought

@dataclass
class ResearchNode(TrackedNode):
    async def execute(self, ctx: GraphRunContext[AgentState]) -> 'SynthesisNode':
        # 1. Planning phase
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.PLANNING,
            content="Planning research strategy: will search academic papers, news, and market data"
        ))
        
        # 2. Tool use phase
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.TOOL_USE,
            content="Searching academic databases for relevant papers..."
        ))
        
        # Simulate tool call
        papers = await search_papers(ctx.state.query)
        
        # 3. Observation phase
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.OBSERVATION,
            content=f"Found {len(papers)} relevant papers from last 2 years"
        ))
        
        # 4. Decision phase
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.DECISION,
            content="Selecting top 5 papers based on citation count and recency"
        ))
        
        # 5. Use LLM to analyze
        response = await ctx.deps.think(
            ctx,
            messages=[
                LLMMessage(
                    role="user", 
                    content=f"Analyze these papers: {papers}"
                )
            ]
        )
        
        # Store results
        ctx.state = ctx.state.with_execution_metadata(
            research_findings=response.content
        )
        
        # 6. Reflection
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.REFLECTION,
            content="Research phase complete, discovered key trends in the literature"
        ))
        
        return SynthesisNode()
```

---

## 🔌 WebSocket API

### Connect to Thought Stream

```javascript
const ws = new WebSocket('ws://localhost:9000/ws');

ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    
    switch(message.type) {
        case 'thought':
            console.log('New thought:', message.data);
            break;
        case 'tree_update':
            console.log('Tree updated:', message.data);
            break;
        case 'execution_complete':
            console.log('Done:', message.data);
            break;
        case 'error':
            console.error('Error:', message.data);
            break;
    }
};
```

### Start Execution

```javascript
ws.send(JSON.stringify({
    type: 'start_execution',
    query: 'Analyze market trends',
    use_real_llm: false
}));
```

---

## 📊 Message Formats

### Thought Message
```json
{
    "type": "thought",
    "data": {
        "id": "thought-123",
        "type": "reasoning",
        "content": "Analyzing the user's query...",
        "metadata": {},
        "timestamp": "2024-12-28T10:30:15.123Z",
        "node_id": "node-456",
        "node_name": "AnalyzerNode"
    }
}
```

### Tree Update Message
```json
{
    "type": "tree_update",
    "data": {
        "name": "ExecutionRoot",
        "status": "running",
        "children": [
            {
                "name": "AnalyzerNode",
                "status": "completed",
                "thoughts": [...],
                "children": []
            }
        ]
    }
}
```

---

## 🎯 Complete Example Workflow

```python
from dataclasses import dataclass
from agent_workflow_llm import *

# 1. Define nodes with thought streaming
@dataclass
class IntakeNode(TrackedNode):
    async def execute(self, ctx):
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.REASONING,
            content="Understanding user intent..."
        ))
        
        response = await ctx.deps.think(
            ctx,
            messages=[LLMMessage(
                role="user",
                content=f"What is the user asking: {ctx.state.query}"
            )]
        )
        
        ctx.state = ctx.state.with_execution_metadata(
            intent=response.content
        )
        
        return AnalysisNode()

@dataclass
class AnalysisNode(TrackedNode):
    async def execute(self, ctx):
        intent = ctx.state.execution_metadata.get("intent")
        
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.PLANNING,
            content=f"Creating analysis plan for: {intent}"
        ))
        
        response = await ctx.deps.think(
            ctx,
            messages=[LLMMessage(
                role="user",
                content=f"Analyze: {intent}"
            )]
        )
        
        return OutputNode()

@dataclass
class OutputNode(TrackedNode):
    async def execute(self, ctx):
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.SUCCESS,
            content="Analysis complete!"
        ))
        
        return End("Analysis finished")

# 2. Run the workflow
async def main():
    llm = MockLLMProvider()
    deps = GraphDeps(llm_provider=llm)
    
    state = await create_initial_state(
        thread_id="workflow_001",
        query="What are the top AI trends?",
        enable_thought_streaming=True
    )
    
    # Subscribe to thoughts
    queue = state.thought_stream.subscribe()
    
    # Create graph
    graph = Graph(
        nodes=[IntakeNode, AnalysisNode, OutputNode],
        state_type=AgentState,
        deps_type=GraphDeps
    )
    
    # Run
    task = asyncio.create_task(
        graph.run(IntakeNode(), state=state, deps=deps)
    )
    
    # Stream thoughts
    while not task.done():
        try:
            thought = await asyncio.wait_for(queue.get(), 0.1)
            print(f"{thought_icons[thought.type]} {thought.content}")
        except asyncio.TimeoutError:
            continue
    
    result = await task
    print(f"Final: {result.output}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 🎨 Customizing the Visualization

### Changing Colors

Edit the CSS variables in `agent_visualizer_live.html`:

```css
:root {
    --bg-primary: #0a0e14;      /* Main background */
    --accent-purple: #b794f6;    /* Primary accent */
    --accent-cyan: #7dd3fc;      /* Secondary accent */
    /* ... more colors ... */
}
```

### Adding Custom Thought Types

1. Add to enum:
```python
class ThoughtType(str, Enum):
    CUSTOM_TYPE = "custom_type"
```

2. Add icon mapping:
```javascript
const thoughtIcons = {
    custom_type: '🎯',
    // ... existing types ...
};
```

3. Add CSS styling:
```css
.thought-card[data-type="custom_type"] { 
    border-left-color: #your-color; 
}
```

---

## 🔧 Production Deployment

### Using with Anthropic API

```python
import os
from agent_workflow_llm import AnthropicLLMProvider

# Set API key
os.environ["ANTHROPIC_API_KEY"] = "your-key-here"

# Use in workflow
llm = AnthropicLLMProvider(api_key=os.getenv("ANTHROPIC_API_KEY"))
deps = GraphDeps(llm_provider=llm, timeout_seconds=120.0)
```

### Deploying Server

```bash
# Production server with Gunicorn
pip install gunicorn

gunicorn server:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:9000
```

### Environment Variables

```bash
export ANTHROPIC_API_KEY="your-api-key"
export WS_HOST="0.0.0.0"
export WS_PORT="9000"
export LOG_LEVEL="info"
```

---

## 📈 Performance Tips

1. **Batch Thoughts**: Don't emit thoughts for every minor step
2. **Limit History**: Clear thought stream periodically for long-running tasks
3. **WebSocket Compression**: Enable for large thought streams
4. **Throttle UI Updates**: Update visualization at max 60fps

---

## 🐛 Troubleshooting

### WebSocket Won't Connect

```bash
# Check server is running
curl http://localhost:9000/api/status

# Check firewall
sudo ufw allow 9000
```

### Thoughts Not Appearing

```python
# Verify thought streaming enabled
state = await create_initial_state(
    ...,
    enable_thought_streaming=True  # ← Make sure this is True
)

# Check subscription
if state.thought_stream:
    queue = state.thought_stream.subscribe()
```

### LLM Not Responding

```python
# Check API key
import os
print(os.getenv("ANTHROPIC_API_KEY"))

# Test LLM directly
llm = AnthropicLLMProvider()
async for item in llm.generate([
    LLMMessage(role="user", content="test")
]):
    print(item)
```

---

## 🎓 Advanced Patterns

### Multi-Agent Collaboration

```python
@dataclass
class CoordinatorNode(TrackedNode):
    async def execute(self, ctx):
        # Spawn sub-agents
        agents = ["ResearchAgent", "AnalysisAgent", "WritingAgent"]
        
        for agent in agents:
            await ctx.state.emit_thought(Thought(
                type=ThoughtType.TOOL_USE,
                content=f"Delegating to {agent}..."
            ))
            
            # Each agent runs in parallel with own thought stream
            # ...
```

### Conditional Branching

```python
@dataclass
class RouterNode(TrackedNode):
    async def execute(self, ctx):
        # Use LLM to decide
        response = await ctx.deps.think(
            ctx,
            messages=[LLMMessage(
                role="user",
                content=f"Should this go to research or analysis? {ctx.state.query}"
            )]
        )
        
        decision = "research" if "research" in response.content.lower() else "analysis"
        
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.DECISION,
            content=f"Routing to {decision} based on query analysis"
        ))
        
        if decision == "research":
            return ResearchNode()
        return AnalysisNode()
```

---

## 📚 API Reference

### Core Classes

- **`Thought`** - Single unit of internal reasoning
- **`ThoughtStream`** - Manages thought subscriptions
- **`ThoughtType`** - Enum of thought categories
- **`LLMMessage`** - Message in LLM conversation
- **`LLMResponse`** - Response from LLM
- **`BaseLLMProvider`** - Abstract LLM interface
- **`TrackedNode`** - Base class for workflow nodes with thought streaming

### Key Methods

- **`emit_thought(thought)`** - Emit a thought to the stream
- **`think(messages, system)`** - Call LLM with automatic thought streaming
- **`create_initial_state()`** - Factory for creating agent state

---

## 🤝 Integration Examples

### With Existing Agentforce Code

```python
# Wrap your existing Agentforce nodes
from agent_workflow_llm import TrackedNode, Thought, ThoughtType

class MyAgentforceNode(TrackedNode):
    async def execute(self, ctx):
        # Add thought streaming to existing logic
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.TOOL_USE,
            content="Querying Salesforce Data Cloud..."
        ))
        
        # Your existing Agentforce code
        result = await query_data_cloud(ctx.state.query)
        
        await ctx.state.emit_thought(Thought(
            type=ThoughtType.OBSERVATION,
            content=f"Retrieved {len(result)} records"
        ))
        
        return NextNode()
```

---

## 📞 Support

For issues:
1. Check server logs: `python server.py` output
2. Check browser console: F12 → Console tab
3. Verify WebSocket connection in Network tab
4. Review thought stream history

**Version**: 2.0.0-llm  
**Last Updated**: 2024-12-28
