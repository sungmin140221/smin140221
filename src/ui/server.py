"""FastAPI Web Server"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
import asyncio
import json

from ..agent import CursorAIAgent, AgentMode


class ChatRequest(BaseModel):
    """Chat request model"""
    content: str
    use_search: bool = False
    mode: Optional[str] = None


class ChatResponse(BaseModel):
    """Chat response model"""
    content: str
    mode: str
    sources: List[str]
    confidence: float
    processing_time: float


def create_app(agent: CursorAIAgent) -> FastAPI:
    """Create FastAPI application"""
    app = FastAPI(title="Cursor AI Agent", version="1.0.0")

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest):
        """Chat endpoint"""
        try:
            mode = None
            if request.mode:
                mode = AgentMode[request.mode.upper()]

            response = await agent.process_message(
                request.content,
                use_search=request.use_search,
                mode=mode,
            )

            return ChatResponse(
                content=response.content,
                mode=response.mode,
                sources=response.sources,
                confidence=response.confidence,
                processing_time=response.processing_time,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/search/{query}")
    async def search(query: str, max_results: int = 5):
        """Search endpoint"""
        if not agent.search:
            raise HTTPException(status_code=400, detail="Search not enabled")

        try:
            results = await agent.search.search(query, max_results)
            return {"query": query, "results": results}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/history")
    async def get_history():
        """Get conversation history"""
        messages = agent.get_conversation_history()
        return {
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp,
                }
                for msg in messages
            ]
        }

    @app.get("/stats")
    async def get_stats():
        """Get agent statistics"""
        return agent.get_stats()

    @app.post("/clear")
    async def clear_memory():
        """Clear conversation memory"""
        agent.clear_memory()
        return {"status": "Memory cleared"}

    @app.post("/mode/{mode}")
    async def set_mode(mode: str):
        """Set agent mode"""
        try:
            agent_mode = AgentMode[mode.upper()]
            agent.set_mode(agent_mode)
            return {"mode": agent_mode.value}
        except KeyError:
            raise HTTPException(status_code=400, detail="Invalid mode")

    @app.get("/health")
    async def health_check():
        """Health check"""
        return {"status": "healthy", "model": "cursor-ai-agent"}

    return app
