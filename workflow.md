# Agent Workflow System - Onboarding Guide

## Overview

This is a production-ready agentic workflow system that executes complex tasks through a structured pipeline of analysis, planning, execution, and reflection. The system features real-time thought streaming, checkpointing for crash recovery, and a modular skill system.

---

## Architecture Diagram

```mermaid
graph TD
    Start([User Query]) --> Init[Initialize State & Dependencies]
    Init --> CheckCP{Checkpoint Exists?}
    CheckCP -->|Yes| Restore[Restore from Checkpoint]
    CheckCP -->|No| Fresh[Create Fresh State]
    Restore --> Analyze
    Fresh --> Analyze
    
    Analyze[Analyzer Node] --> AnalyzeDecision{Needs Planning?}
    AnalyzeDecision -->|Simple Query| Execute
    AnalyzeDecision -->|Complex Query| Plan
    
    Plan[Planner Node] --> LoadSkills[Load Required Skills]
    LoadSkills --> Execute[Executor Node]
    
    Execute --> Checkpoint1[Save Checkpoint]
    Checkpoint1 --> Reflect[Reflector Node]
    
    Reflect --> EvalQuality{Quality Check}
    EvalQuality -->|Score < 0.7| RetryCheck{Retries Left?}
    EvalQuality -->|Score >= 0.7| Success
    
    RetryCheck -->|Yes| Plan
    RetryCheck -->|No| BestEffort[Return Best Effort]
    
    Success[Approved Output] --> FinalCP[Final Checkpoint]
    BestEffort --> FinalCP
    FinalCP --> End([Return Result])
    
    style Start fill:#e1f5e1
    style End fill:#e1f5e1
    style Analyze fill:#fff4e1
    style Plan fill:#fff4e1
    style Execute fill:#fff4e1
    style Reflect fill:#fff4e1
    style Success fill:#d4edda
    style BestEffort fill:#f8d7da
```

---

## System Components

### 1. Thought Streaming System

**What it does:** Broadcasts the agent's internal reasoning in real-time to subscribers.

**Key Classes:**
- `ThoughtType`: Enum defining thought categories (REASONING, PLANNING, TOOL_USE, etc.)
- `Thought`: Individual reasoning step with metadata
- `ThoughtStream`: Pub-sub system with bounded history (default 1000 thoughts)

**Usage Example:**
```python
thought_stream = ThoughtStream(max_history=1000)
queue = thought_stream.subscribe()

async def monitor_thoughts():
    while True:
        thought = await queue.get()
        print(f"[{thought.type}] {thought.content}")
```

---

### 2. Checkpointing System

**What it does:** Saves agent state at critical points for crash recovery.

**Backends Available:**
- `RedisCheckpointBackend`: Production-grade, distributed storage
- `FileCheckpointBackend`: Development/testing, local JSON files

**Critical Checkpoint Points:**
1. After analysis completes
2. After planning completes
3. After execution completes
4. Before returning final result

**Usage Example:**
```python
# Use Redis in production
checkpoint_backend = RedisCheckpointBackend("redis://localhost:6379")

# Use file-based for development
checkpoint_backend = FileCheckpointBackend("./checkpoints")

# Recovery
checkpoint_data = await checkpoint_backend.load(thread_id)
if checkpoint_data:
    state = AgentState.from_checkpoint(checkpoint_data, thought_stream)
```

---

### 3. Skill System

**What it does:** Loads domain-specific instructions and templates from the filesystem.

**File Structure:**
```
skills/
├── market_analysis/
│   ├── metadata.json
│   ├── SKILL.md
│   └── templates/
└── strategic_planning/
    ├── metadata.json
    ├── SKILL.md
    └── templates/
```

**Creating a New Skill:**

1. Create skill directory: `skills/my_skill/`
2. Create `metadata.json`:
```json
{
  "name": "my_skill",
  "description": "What this skill does",
  "version": "1.0.0"
}
```
3. Create `SKILL.md` with instructions:
```markdown
# My Skill

## Objective
What this skill accomplishes

## Guidelines
- Step 1
- Step 2

## Output Format
Expected format
```

**Loading Skills:**
```python
skill_loader = SkillLoader("./skills")
skill_context = skill_loader.get_skill_context("market_analysis")
available_skills = skill_loader.list_skills()
```

---

### 4. Agent State Management

**What it does:** Maintains immutable state using copy-on-write for thread safety.

**Key Design:**
- `AgentState`: Frozen dataclass (immutable)
- `TraceNode`: Tracks execution tree
- `ExecutionMetadata`: Typed storage for analysis, plans, outputs

**State Updates:**
```python
# Create child node (branching execution tree)
new_state, child_id = state.create_child_node(parent_id, "NodeName")

# Update existing node
updated_node = node.add_thought(thought)
new_state = state.update_node(node.id, updated_node)

# Access current node
current_node = state.nodes[state.current_trace_id]
```

---

## Execution Flow

### Phase 1: Analyzer Node

**Purpose:** Understand the query and determine execution strategy

**Outputs:**
- `AnalysisResult`: Summary, key entities, confidence score
- Decision: Does this need planning or can we execute directly?

**Dynamic Routing:**
- Simple queries (e.g., "What is X?") → Skip to Executor
- Complex queries (e.g., "Analyze and plan...") → Go to Planner

**Example:**
```python
analysis = AnalysisResult(
    summary="Query requires market trend analysis",
    key_entities=["Market", "Q4", "Trends"],
    confidence=0.85,
    requires_planning=True
)
```

---

### Phase 2: Planner Node

**Purpose:** Create structured execution plan with required skills

**Outputs:**
- `ExecutionPlan`: Steps, required skills, complexity estimate

**Skill Discovery:**
- Scans available skills
- Matches skills to query requirements
- Falls back to default if none match

**Example:**
```python
plan = ExecutionPlan(
    steps=[
        "Load historical market data",
        "Analyze Q4 trends",
        "Generate projections"
    ],
    required_skills=["market_analysis"],
    estimated_complexity="medium"
)
```

---

### Phase 3: Executor Node

**Purpose:** Execute the plan using loaded skills

**Process:**
1. Load skill contexts from filesystem
2. Inject skill instructions into LLM system prompt
3. Generate output following skill guidelines
4. Store result in `execution_data.last_output`

**Skill Integration:**
```python
skill_contexts = []
for skill_name in plan.required_skills:
    skill_ctx = skill_loader.get_skill_context(skill_name)
    skill_contexts.append(skill_ctx)

combined_context = "\n\n".join(skill_contexts)
# Pass to LLM as system prompt
```

---

### Phase 4: Reflector Node

**Purpose:** Quality control and decision to retry or approve

**Evaluation Criteria:**
- Quality score (0-1): How well does output match requirements?
- Completeness score (0-1): Does it fully address the query?

**Decision Logic:**
```python
if quality_score < 0.7 or completeness_score < 0.7:
    if retry_count < max_retries:
        return PlannerNode()  # Try again
    else:
        return End(output)  # Return best effort
else:
    return End(output)  # Approved!
```

**Retry Protection:**
- Default max retries: 3
- Prevents infinite loops
- Returns best effort if max exceeded

---

## Quick Start Guide

### Basic Setup

```python
import asyncio
from agent_workflow import (
    AgentState, TraceNode, ThoughtStream,
    GraphDeps, MockLLMProvider, SkillLoader,
    FileCheckpointBackend, AnalyzerNode, Graph
)

async def run_agent(query: str):
    # 1. Setup components
    thread_id = f"thread-{uuid.uuid4()}"
    thought_stream = ThoughtStream()
    checkpoint_backend = FileCheckpointBackend()
    skill_loader = SkillLoader()
    llm_provider = MockLLMProvider()  # Replace with real LLM
    
    # 2. Initialize state
    root = TraceNode(name="Root")
    state = AgentState(
        thread_id=thread_id,
        query=query,
        trace_root_id=root.id,
        current_trace_id=root.id,
        nodes={root.id: root},
        thought_stream=thought_stream
    )
    
    # 3. Create dependencies
    deps = GraphDeps(
        llm_provider=llm_provider,
        skill_loader=skill_loader,
        checkpoint_backend=checkpoint_backend
    )
    
    # 4. Run graph
    graph = Graph(
        nodes=[AnalyzerNode, PlannerNode, ExecutorNode, ReflectorNode],
        state_type=AgentState
    )
    
    result = await graph.run(AnalyzerNode(), state=state, deps=deps)
    return result.output

# Run it
asyncio.run(run_agent("Analyze Q4 market trends"))
```

---

### Monitoring Thoughts in Real-Time

```python
async def monitor_agent():
    thought_stream = ThoughtStream()
    queue = thought_stream.subscribe()
    
    # Start monitoring task
    async def print_thoughts():
        while True:
            thought = await queue.get()
            icon = {
                "reasoning": "🧠",
                "planning": "📋",
                "tool_use": "🔧",
                "reflection": "🔍",
                "error": "❌",
                "success": "✅"
            }.get(thought.type.value, "💭")
            
            print(f"{icon} [{thought.node_name}] {thought.content}")
    
    task = asyncio.create_task(print_thoughts())
    
    # ... run agent with this thought_stream ...
    
    task.cancel()
```

---

### Implementing a Real LLM Provider

```python
from anthropic import AsyncAnthropic

class AnthropicProvider(BaseLLMProvider):
    def __init__(self, api_key: str):
        self.client = AsyncAnthropic(api_key=api_key)
    
    async def generate(
        self,
        messages: List[LLMMessage],
        system: Optional[str] = None,
        thought_callback: Optional[Callable] = None
    ) -> LLMResponse:
        
        # Convert messages
        anthropic_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
            if msg.role != "system"
        ]
        
        # Stream response
        async with self.client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system=system,
            messages=anthropic_messages
        ) as stream:
            
            # Emit thinking thoughts
            if thought_callback:
                await thought_callback(Thought(
                    type=ThoughtType.REASONING,
                    content="Processing with Claude..."
                ))
            
            # Collect response
            full_text = ""
            async for text in stream.text_stream:
                full_text += text
        
        return LLMResponse(
            content=full_text,
            metadata={"model": "claude-sonnet-4"}
        )
```

---

## Advanced Usage

### Custom Error Handling

```python
@dataclass
class CustomExecutorNode(BaseNode[AgentState, None, GraphDeps]):
    max_execution_time: int = 300  # 5 minutes
    
    async def run(self, ctx: GraphRunContext[AgentState]):
        try:
            async with asyncio.timeout(self.max_execution_time):
                # ... execution logic ...
                pass
        except asyncio.TimeoutError:
            await ctx.state.emit_thought(Thought(
                type=ThoughtType.ERROR,
                content=f"Execution timeout after {self.max_execution_time}s"
            ))
            # Return partial result
            return ReflectorNode()
        except Exception as e:
            logger.error(f"Execution failed: {e}")
            # Implement retry logic or fallback
            return ReflectorNode()
```

---

### Extending with New Nodes

```python
@dataclass
class ResearchNode(BaseNode[AgentState, None, GraphDeps]):
    """Optional node for deep research before planning."""
    
    async def run(self, ctx: GraphRunContext[AgentState]) -> PlannerNode:
        ctx.state, _ = ctx.state.create_child_node(
            ctx.state.current_trace_id,
            "Researcher"
        )
        
        # Perform web search, database lookup, etc.
        research_data = await self.conduct_research(ctx)
        
        # Store in metadata
        ctx.state.execution_data.research_results = research_data
        
        return PlannerNode()
```

---

## Configuration Reference

### Environment Variables

```bash
# Redis (Production)
REDIS_URL=redis://localhost:6379
REDIS_PASSWORD=your_password

# Checkpointing
CHECKPOINT_DIR=./checkpoints
CHECKPOINT_EXPIRY=86400  # 24 hours

# Skills
SKILLS_DIR=./skills

# Execution
MAX_RETRIES=3
EXECUTION_TIMEOUT=300
```

### Performance Tuning

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_history` | 1000 | Max thoughts stored in memory |
| `max_retries` | 3 | Max reflection retry attempts |
| `checkpoint_expiry` | 86400 | Checkpoint TTL in seconds |
| `thought_queue_size` | Unlimited | Subscriber queue size |

---

## Troubleshooting

### Issue: Memory growing unbounded

**Cause:** Long-running agent with many thoughts
**Solution:** Reduce `max_history` or implement thought pruning:
```python
thought_stream = ThoughtStream(max_history=500)
```

---

### Issue: Checkpoints not restoring

**Cause:** State serialization error
**Solution:** Ensure all custom objects are Pydantic models:
```python
class CustomMetadata(BaseModel):
    field1: str
    field2: int
```

---

### Issue: Skills not loading

**Cause:** Missing metadata.json or SKILL.md
**Solution:** Verify file structure:
```bash
ls -la skills/my_skill/
# Should show: metadata.json, SKILL.md
```

---

### Issue: Infinite retry loops

**Cause:** Reflection always returns needs_revision=True
**Solution:** Implement proper scoring logic or lower threshold:
```python
needs_revision = quality_score < 0.6  # Lower from 0.7
```

---

## Best Practices

1. **Always use checkpointing in production** - Prevents data loss on crashes
2. **Monitor thought streams** - Essential for debugging agent behavior
3. **Set reasonable retry limits** - Prevents runaway costs
4. **Use typed metadata** - Catches errors at development time
5. **Implement proper LLM error handling** - APIs can fail
6. **Version your skills** - Track changes to domain instructions
7. **Log everything** - Use structured logging for production debugging
8. **Test checkpoint recovery** - Simulate crashes in staging

---

## Next Steps

1. Replace `MockLLMProvider` with real LLM integration
2. Add custom skills for your domain
3. Implement monitoring dashboard for thought streams
4. Set up Redis for distributed checkpointing
5. Add tool integrations (web search, databases, APIs)
6. Implement structured output parsing for reflections
7. Add metrics collection (latency, token usage, success rate)

---

## Support & Resources

- **Code Repository:** [Your repo URL]
- **Issues & Questions:** [Issue tracker]
- **Documentation:** [Docs site]
- **Examples:** See `examples/` directory

---

*Last Updated: 2026-01-01*