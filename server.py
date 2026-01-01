"""
FastAPI Backend for Agent Workflow Visualization.
Provides WebSocket streaming of thoughts and execution state.
"""
import asyncio
import json
from typing import List, Set
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Import from the same directory
from agent_workflow_optimized import (
    create_initial_state,
    GraphDeps,
    MockLLMProvider,
    AnthropicLLMProvider,
    OpenAILLMProvider,
    AnalyzerNode,
    PlannerNode,
    ExecutorNode,
    Graph,
    AgentState,
    Thought,
    ThoughtType,
    InMemoryCheckpointer,
    RedisCheckpointer
)

# Import tool nodes
from tool_nodes_example import (
    SmartRouterNode,
    WeatherToolNode,
    StockToolNode,
    DataAnalysisNode,
    ReportGeneratorNode,
    SimpleAnalysisNode
)

app = FastAPI(title="Agent Workflow Visualizer")

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# CONNECTION MANAGER
# ==========================================

class ConnectionManager:
    """Manages WebSocket connections for thought streaming."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        """Accept new WebSocket connection."""
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        """Remove WebSocket connection."""
        self.active_connections.discard(websocket)

    async def broadcast(self, message: dict):
        """Broadcast message to all connected clients."""
        dead_connections = set()

        print(f"   📤 Broadcasting to {len(self.active_connections)} connections: {message['type']}")

        for connection in self.active_connections:
            try:
                await connection.send_json(message)
                print(f"      ✓ Sent to connection")
            except Exception as e:
                print(f"      ✗ Failed to send: {e}")
                dead_connections.add(connection)

        # Clean up dead connections
        self.active_connections -= dead_connections
        if dead_connections:
            print(f"   🧹 Cleaned up {len(dead_connections)} dead connections")


manager = ConnectionManager()


# ==========================================
# THOUGHT BROADCASTER
# ==========================================

class WebSocketThoughtBroadcaster:
    """Broadcasts thoughts via WebSocket as they're emitted."""

    def __init__(self, connection_manager: ConnectionManager):
        self.manager = connection_manager

    async def broadcast_thought(self, thought: Thought):
        """Broadcast a thought to all connected clients."""
        message = {
            "type": "thought",
            "data": {
                "id": thought.id,
                "type": thought.type.value,
                "content": thought.content,
                "metadata": thought.metadata,
                "timestamp": thought.timestamp.isoformat(),
                "node_id": thought.node_id,
                "node_name": thought.node_name
            }
        }
        print(f"   📡 Broadcasting thought to {len(self.manager.active_connections)} clients")
        await self.manager.broadcast(message)

    async def broadcast_tree_update(self, state: AgentState):
        """Broadcast execution tree update."""
        # Get the current tree with all updates from index
        current_tree = state.get_current_tree()
        tree_dict = current_tree.model_dump()

        message = {
            "type": "tree_update",
            "data": json.loads(json.dumps(tree_dict, default=str))
        }
        await self.manager.broadcast(message)

    async def broadcast_execution_complete(self, result: str):
        """Broadcast execution completion."""
        message = {
            "type": "execution_complete",
            "data": {
                "result": result,
                "timestamp": datetime.now().isoformat()
            }
        }
        await self.manager.broadcast(message)

    async def broadcast_error(self, error: str):
        """Broadcast error."""
        message = {
            "type": "error",
            "data": {
                "error": error,
                "timestamp": datetime.now().isoformat()
            }
        }
        await self.manager.broadcast(message)


# ==========================================
# EXECUTION ENGINE
# ==========================================

class ExecutionEngine:
    """Manages agent workflow execution with WebSocket broadcasting."""

    def __init__(self, broadcaster: WebSocketThoughtBroadcaster):
        self.broadcaster = broadcaster
        self.is_running = False
        # Initialize checkpointer (use InMemory by default, can be configured)
        self.checkpointer = InMemoryCheckpointer()
        # For production with Redis:
        # self.checkpointer = RedisCheckpointer("redis://localhost:6379")

    async def execute_workflow(self, query: str, llm_provider: str = "mock"):
        """
        Execute workflow and stream thoughts via WebSocket.

        Args:
            query: User query to process
            llm_provider: Which LLM to use ("mock", "openai", "anthropic")
        """
        if self.is_running:
            await self.broadcaster.broadcast_error("Execution already in progress")
            return

        self.is_running = True

        try:
            print(f"\n🚀 Starting execution with query: {query}")
            print(f"   Using LLM provider: {llm_provider}")

            # Setup LLM provider
            if llm_provider == "openai":
                try:
                    llm = OpenAILLMProvider()
                    print("   ✓ OpenAI provider initialized")
                except Exception as e:
                    error_msg = f"Failed to initialize OpenAI: {str(e)}"
                    print(f"   ❌ {error_msg}")
                    await self.broadcaster.broadcast_error(error_msg)
                    return
            elif llm_provider == "anthropic":
                llm = AnthropicLLMProvider()
                print("   ✓ Anthropic provider initialized")
            else:
                llm = MockLLMProvider()
                print("   ✓ Mock provider initialized")

            deps = GraphDeps(
                llm_provider=llm,
                checkpointer=self.checkpointer,
                checkpoint_frequency=1,  # Checkpoint at every node
                timeout_seconds=60.0
            )

            # Create initial state with thought streaming
            state = await create_initial_state(
                thread_id=f"exec_{datetime.now().timestamp()}",
                query=query,
                enable_thought_streaming=True
            )

            print(f"   Created state with thread_id: {state.thread_id}")

            # Subscribe to thought stream
            thought_queue = state.thought_stream.subscribe()

            print("   Starting graph execution...")

            # Create graph with tool nodes
            graph = Graph(
                nodes=[
                    SmartRouterNode,
                    WeatherToolNode,
                    StockToolNode,
                    DataAnalysisNode,
                    ReportGeneratorNode,
                    SimpleAnalysisNode
                ],
                state_type=AgentState
            )

            # Start execution in background
            execution_task = asyncio.create_task(
                graph.run(SmartRouterNode(), state=state, deps=deps)
            )

            # Stream thoughts as they arrive
            thought_count = 0
            while not execution_task.done():
                try:
                    thought = await asyncio.wait_for(thought_queue.get(), timeout=0.1)
                    thought_count += 1

                    print(f"   💭 Thought {thought_count}: [{thought.type.value}] {thought.content[:50]}...")

                    # Broadcast thought
                    await self.broadcaster.broadcast_thought(thought)

                    # Broadcast tree update periodically
                    await self.broadcaster.broadcast_tree_update(state)

                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"   ❌ Error processing thought: {e}")

            # Get result
            result = await execution_task

            print(f"   ✅ Execution complete. Total thoughts: {thought_count}")
            print(f"   💾 Total checkpoints saved: {state.checkpoint_count}")

            # Final tree update
            await self.broadcaster.broadcast_tree_update(state)

            # Broadcast completion
            await self.broadcaster.broadcast_execution_complete(str(result.output))

        except Exception as e:
            print(f"   ❌ Execution error: {e}")
            import traceback
            traceback.print_exc()
            await self.broadcaster.broadcast_error(str(e))

        finally:
            self.is_running = False
            print("   Execution finished\n")


# Global execution engine
broadcaster = WebSocketThoughtBroadcaster(manager)
engine = ExecutionEngine(broadcaster)


# ==========================================
# API ENDPOINTS
# ==========================================

@app.get("/")
async def get_index():
    """Serve the visualization HTML."""
    # Get the directory where this script is located
    current_dir = Path(__file__).parent
    html_path = current_dir / "agent_visualizer_live.html"

    if not html_path.exists():
        return HTMLResponse(
            content=f"<h1>Error: agent_visualizer_live.html not found</h1><p>Looking in: {html_path}</p>",
            status_code=404
        )

    return FileResponse(html_path)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time thought streaming."""
    await manager.connect(websocket)
    print(f"✅ WebSocket client connected. Active connections: {len(manager.active_connections)}")

    try:
        while True:
            # Wait for messages from client
            data = await websocket.receive_json()
            print(f"📨 Received message: {data}")

            if data.get("type") == "start_execution":
                query = data.get("query", "Analyze market trends for Q4 2024")
                llm_provider = data.get("llm_provider", "mock")

                print(f"▶️ Starting execution: query='{query}', llm_provider={llm_provider}")

                # Start execution in background
                asyncio.create_task(
                    engine.execute_workflow(query, llm_provider)
                )

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        print("❌ WebSocket client disconnected")
        manager.disconnect(websocket)
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        import traceback
        traceback.print_exc()
        manager.disconnect(websocket)


@app.post("/api/execute")
async def execute_workflow(query: str, llm_provider: str = "mock"):
    """
    Trigger workflow execution.
    Thoughts will be streamed via WebSocket.

    Args:
        query: User query to process
        llm_provider: Which LLM to use ("mock", "openai", "anthropic")
    """
    asyncio.create_task(engine.execute_workflow(query, llm_provider))
    return {"status": "started", "query": query, "llm_provider": llm_provider}


@app.get("/api/status")
async def get_status():
    """Get current execution status."""
    return {
        "is_running": engine.is_running,
        "active_connections": len(manager.active_connections)
    }


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("🚀 Agent Workflow Visualizer Server")
    print("=" * 60)
    print("\n📍 Server starting at: http://localhost:9001")
    print("📍 WebSocket endpoint: ws://localhost:9001/ws")
    print("\n💡 Open http://localhost:9001 in your browser")
    print("=" * 60 + "\n")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=9001,
        log_level="info"
    )