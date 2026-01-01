"""
Example Agent Workflow with Real Tool Nodes.
Demonstrates live API calls for weather and stock data.
"""
import asyncio
import json
from dataclasses import dataclass
from typing import Dict, Any, Union
from datetime import datetime

from pydantic_graph import BaseNode, End, GraphRunContext

# Import from optimized workflow
import sys

sys.path.insert(0, '/mnt/user-data/outputs')
from agent_workflow_optimized import (
    AgentState,
    GraphDeps,
    Thought,
    ThoughtType,
    LLMMessage,
    track_node_entry,
    track_node_success,
    track_node_error
)


# ==========================================
# TOOL NODES - REAL API CALLS
# ==========================================

@dataclass
class WeatherToolNode(BaseNode[AgentState, None, GraphDeps]):
    """Fetches real weather data from wttr.in API."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> 'StockToolNode':
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            # Extract location from query
            location = "San Francisco"  # Default
            if "weather" in ctx.state.query.lower():
                # Simple extraction - in production use NER
                words = ctx.state.query.split()
                for i, word in enumerate(words):
                    if word.lower() in ["in", "for", "at"] and i + 1 < len(words):
                        location = words[i + 1].strip(".,!?")
                        break

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.TOOL_USE,
                content=f"Fetching weather data for {location} from wttr.in API...",
                metadata={"stage": "api_call", "location": location}
            ))

            # Call real weather API
            import aiohttp
            async with aiohttp.ClientSession() as session:
                url = f"https://wttr.in/{location}?format=j1"
                async with session.get(url) as response:
                    if response.status == 200:
                        weather_data = await response.json()

                        # Extract key information
                        current = weather_data.get("current_condition", [{}])[0]
                        temp_f = current.get("temp_F", "N/A")
                        temp_c = current.get("temp_C", "N/A")
                        weather_desc = current.get("weatherDesc", [{}])[0].get("value", "N/A")
                        humidity = current.get("humidity", "N/A")
                        wind_speed = current.get("windspeedMiles", "N/A")

                        weather_summary = f"""Weather in {location}:
- Temperature: {temp_f}°F ({temp_c}°C)
- Conditions: {weather_desc}
- Humidity: {humidity}%
- Wind Speed: {wind_speed} mph"""

                        await ctx.state.emit_thought(Thought(
                            type=ThoughtType.OBSERVATION,
                            content=f"Weather data retrieved successfully",
                            metadata={
                                "stage": "data_received",
                                "location": location,
                                "temperature_f": temp_f,
                                "conditions": weather_desc,
                                "weather_summary": weather_summary,
                                "raw_data": current
                            }
                        ))

                        # Store in state
                        ctx.state = ctx.state.with_execution_metadata(
                            weather_data=weather_summary,
                            weather_location=location
                        )
                    else:
                        error_msg = f"Weather API returned status {response.status}"
                        await ctx.state.emit_thought(Thought(
                            type=ThoughtType.ERROR,
                            content=error_msg,
                            metadata={"stage": "api_error", "status": response.status}
                        ))
                        ctx.state = ctx.state.with_execution_metadata(
                            weather_data=f"Could not fetch weather data for {location}"
                        )

            await track_node_success(ctx, node_name)
            return StockToolNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            # Continue to next node even on error
            return StockToolNode()


@dataclass
class StockToolNode(BaseNode[AgentState, None, GraphDeps]):
    """Fetches real stock data from a free API."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> 'DataAnalysisNode':
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            # Extract stock symbol from query or use default
            symbol = "AAPL"  # Default to Apple
            query_lower = ctx.state.query.lower()

            # Simple symbol extraction
            if "tesla" in query_lower or "tsla" in query_lower:
                symbol = "TSLA"
            elif "microsoft" in query_lower or "msft" in query_lower:
                symbol = "MSFT"
            elif "google" in query_lower or "googl" in query_lower:
                symbol = "GOOGL"
            elif "amazon" in query_lower or "amzn" in query_lower:
                symbol = "AMZN"

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.TOOL_USE,
                content=f"Fetching stock data for {symbol} from Yahoo Finance...",
                metadata={"stage": "api_call", "symbol": symbol}
            ))

            # Call Yahoo Finance API (free, no key required)
            import aiohttp
            async with aiohttp.ClientSession() as session:
                # Use Yahoo Finance query API
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1d&interval=1d"

                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }

                async with session.get(url, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()

                        # Extract stock information
                        result = data.get("chart", {}).get("result", [{}])[0]
                        meta = result.get("meta", {})

                        current_price = meta.get("regularMarketPrice", "N/A")
                        previous_close = meta.get("previousClose", "N/A")

                        # Calculate change
                        if current_price != "N/A" and previous_close != "N/A":
                            change = current_price - previous_close
                            change_percent = (change / previous_close) * 100
                            change_str = f"{change:+.2f} ({change_percent:+.2f}%)"
                        else:
                            change_str = "N/A"

                        stock_summary = f"""Stock Data for {symbol}:
- Current Price: ${current_price}
- Previous Close: ${previous_close}
- Change: {change_str}
- Currency: {meta.get('currency', 'USD')}
- Exchange: {meta.get('exchangeName', 'N/A')}"""

                        await ctx.state.emit_thought(Thought(
                            type=ThoughtType.OBSERVATION,
                            content=f"Stock data retrieved successfully for {symbol}",
                            metadata={
                                "stage": "data_received",
                                "symbol": symbol,
                                "current_price": current_price,
                                "change": change_str,
                                "stock_summary": stock_summary,
                                "raw_data": meta
                            }
                        ))

                        # Store in state
                        ctx.state = ctx.state.with_execution_metadata(
                            stock_data=stock_summary,
                            stock_symbol=symbol,
                            stock_price=current_price
                        )
                    else:
                        error_msg = f"Stock API returned status {response.status}"
                        await ctx.state.emit_thought(Thought(
                            type=ThoughtType.ERROR,
                            content=error_msg,
                            metadata={"stage": "api_error", "status": response.status}
                        ))
                        ctx.state = ctx.state.with_execution_metadata(
                            stock_data=f"Could not fetch stock data for {symbol}"
                        )

            await track_node_success(ctx, node_name)
            return DataAnalysisNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            # Continue to next node even on error
            return DataAnalysisNode()


@dataclass
class DataAnalysisNode(BaseNode[AgentState, None, GraphDeps]):
    """Analyzes the collected data using LLM."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> 'ReportGeneratorNode':
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            # Gather all collected data
            weather_data = ctx.state.execution_metadata.get("weather_data", "No weather data available")
            stock_data = ctx.state.execution_metadata.get("stock_data", "No stock data available")

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REASONING,
                content="Analyzing collected data from APIs...",
                metadata={"stage": "analysis_start"}
            ))

            # Use LLM to analyze the data
            analysis_prompt = f"""Analyze the following data and provide insights:

User Query: {ctx.state.query}

Weather Data:
{weather_data}

Stock Data:
{stock_data}

Provide a brief analysis highlighting any interesting patterns or insights."""

            response = await ctx.deps.think(
                ctx,
                messages=[
                    LLMMessage(role="user", content=analysis_prompt)
                ],
                system="You are a data analyst. Provide concise, insightful analysis."
            )

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.OBSERVATION,
                content="Analysis complete",
                metadata={
                    "stage": "analysis_complete",
                    "analysis": response.content,
                    "tokens": response.metadata.get("tokens", 0)
                }
            ))

            # Store analysis
            ctx.state = ctx.state.with_execution_metadata(
                analysis=response.content
            )

            await track_node_success(ctx, node_name)
            return ReportGeneratorNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


@dataclass
class ReportGeneratorNode(BaseNode[AgentState, None, GraphDeps]):
    """Generates final report combining all data."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> End[str]:
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.TOOL_USE,
                content="Generating comprehensive report...",
                metadata={"stage": "report_generation"}
            ))

            # Gather all data
            weather_data = ctx.state.execution_metadata.get("weather_data", "No weather data")
            stock_data = ctx.state.execution_metadata.get("stock_data", "No stock data")
            analysis = ctx.state.execution_metadata.get("analysis", "No analysis available")

            # Generate comprehensive report
            report = f"""📊 COMPREHENSIVE DATA REPORT
{'=' * 60}

Query: {ctx.state.query}

🌤️ WEATHER INFORMATION
{'-' * 60}
{weather_data}

📈 STOCK MARKET DATA
{'-' * 60}
{stock_data}

🔍 ANALYSIS & INSIGHTS
{'-' * 60}
{analysis}

{'=' * 60}
Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REFLECTION,
                content="Report generation complete",
                metadata={
                    "stage": "completion",
                    "report": report,
                    "sections": ["weather", "stock", "analysis"]
                }
            ))

            await track_node_success(ctx, node_name)

            return End(report)

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


# ==========================================
# ROUTER NODE FOR SMART ROUTING
# ==========================================

@dataclass
class SmartRouterNode(BaseNode[AgentState, None, GraphDeps]):
    """Routes to appropriate workflow based on query analysis."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> Union[WeatherToolNode, 'SimpleAnalysisNode']:
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REASONING,
                content="Analyzing query to determine best workflow...",
                metadata={"stage": "routing"}
            ))

            query_lower = ctx.state.query.lower()

            # Determine if we need real API data
            needs_tools = any(keyword in query_lower for keyword in [
                "weather", "temperature", "forecast",
                "stock", "price", "market", "tesla", "apple", "microsoft"
            ])

            if needs_tools:
                await ctx.state.emit_thought(Thought(
                    type=ThoughtType.DECISION,
                    content="Query requires real-time data - routing to tool workflow",
                    metadata={"stage": "routing_decision", "route": "tools"}
                ))
                await track_node_success(ctx, node_name)
                return WeatherToolNode()
            else:
                await ctx.state.emit_thought(Thought(
                    type=ThoughtType.DECISION,
                    content="Query can be handled with analysis - routing to simple workflow",
                    metadata={"stage": "routing_decision", "route": "simple"}
                ))
                await track_node_success(ctx, node_name)
                return SimpleAnalysisNode()

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            # Default to simple analysis on error
            return SimpleAnalysisNode()


@dataclass
class SimpleAnalysisNode(BaseNode[AgentState, None, GraphDeps]):
    """Simple analysis without external tools."""

    async def run(self, ctx: GraphRunContext[AgentState]) -> End[str]:
        node_name = self.__class__.__name__

        try:
            ctx.state = await track_node_entry(ctx, node_name)

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.REASONING,
                content="Analyzing query using LLM...",
                metadata={"stage": "analysis"}
            ))

            response = await ctx.deps.think(
                ctx,
                messages=[
                    LLMMessage(role="user", content=ctx.state.query)
                ],
                system="You are a helpful assistant. Provide comprehensive, detailed answers."
            )

            await ctx.state.emit_thought(Thought(
                type=ThoughtType.OBSERVATION,
                content="Analysis complete",
                metadata={
                    "stage": "analysis_complete",
                    "response": response.content
                }
            ))

            await track_node_success(ctx, node_name)

            return End(response.content)

        except Exception as e:
            await track_node_error(ctx, node_name, str(e))
            raise


# ==========================================
# EXPORT FOR SERVER
# ==========================================

# Export the nodes for use in server.py
__all__ = [
    'SmartRouterNode',
    'WeatherToolNode',
    'StockToolNode',
    'DataAnalysisNode',
    'ReportGeneratorNode',
    'SimpleAnalysisNode'
]