"""Main AI Agent Module"""

import os
import json
import asyncio
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import torch
from pathlib import Path

from .model.architecture import TransformerModel
from .search import WebSearch
from .memory import ConversationMemory


class AgentMode(Enum):
    """Agent operational modes"""
    CHAT = "chat"
    SEARCH = "search"
    CODE = "code"
    ANALYSIS = "analysis"
    RESEARCH = "research"


@dataclass
class Message:
    """Message structure"""
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResponse:
    """Agent response structure"""
    content: str
    mode: str
    sources: List[str] = field(default_factory=list)
    confidence: float = 0.9
    tokens_used: int = 0
    processing_time: float = 0.0


class CursorAIAgent:
    """Main AI Agent - Cursor AI Style"""

    def __init__(
        self,
        model_path: str,
        search_api_key: Optional[str] = None,
        device: str = "cuda",
    ):
        """Initialize the AI Agent

        Args:
            model_path: Path to model checkpoint
            search_api_key: Tavily API key for web search
            device: Device to run on (cuda/cpu)
        """
        self.device = device
        self.model_path = model_path
        self.mode = AgentMode.CHAT

        # Initialize model
        self.model = self._load_model(model_path)
        self.model.to(device)
        self.model.eval()

        # Initialize search
        self.search = WebSearch(search_api_key) if search_api_key else None

        # Memory management
        self.memory = ConversationMemory(max_size=100)

        # Stats
        self.stats = {
            "total_messages": 0,
            "total_searches": 0,
            "total_tokens": 0,
            "created_at": datetime.now().isoformat(),
        }

    def _load_model(self, model_path: str) -> TransformerModel:
        """Load model from checkpoint"""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        model = TransformerModel(
            vocab_size=checkpoint["config"]["vocab_size"],
            hidden_dim=checkpoint["config"]["hidden_dim"],
            num_layers=checkpoint["config"]["num_layers"],
            num_heads=checkpoint["config"]["num_heads"],
        )
        model.load_state_dict(checkpoint["model"])
        return model

    async def process_message(
        self,
        user_input: str,
        use_search: bool = False,
        mode: Optional[AgentMode] = None,
    ) -> AgentResponse:
        """Process user message and generate response

        Args:
            user_input: User message
            use_search: Enable web search
            mode: Agent mode (optional)

        Returns:
            AgentResponse with generated content
        """
        if mode:
            self.mode = mode

        start_time = datetime.now()
        sources = []

        # Add to memory
        self.memory.add(Message(role="user", content=user_input))

        # Get context from search if enabled
        context = ""
        if use_search and self.search:
            search_results = await self.search.search(user_input)
            sources = [r["url"] for r in search_results]
            context = self._format_search_results(search_results)

        # Build prompt
        prompt = self._build_prompt(user_input, context)

        # Generate response
        response_text = self._generate_response(prompt)

        # Create response object
        response = AgentResponse(
            content=response_text,
            mode=self.mode.value,
            sources=sources,
            processing_time=(datetime.now() - start_time).total_seconds(),
        )

        # Add to memory
        self.memory.add(Message(role="assistant", content=response_text))

        # Update stats
        self.stats["total_messages"] += 2
        self.stats["total_searches"] += 1 if use_search else 0
        self.stats["total_tokens"] += len(prompt.split())

        return response

    def _build_prompt(self, user_input: str, context: str = "") -> str:
        """Build prompt with context and history"""
        history = "\n".join(
            [
                f"{msg.role}: {msg.content}"
                for msg in self.memory.get_recent(5)
            ]
        )

        mode_instructions = {
            AgentMode.CHAT: "You are a helpful AI assistant.",
            AgentMode.SEARCH: "You are a research assistant. Use web search results.",
            AgentMode.CODE: "You are an expert programmer. Help with code.",
            AgentMode.ANALYSIS: "You are a data analyst. Analyze information deeply.",
            AgentMode.RESEARCH: "You are a researcher. Provide detailed research.",
        }

        prompt = f"""System: {mode_instructions[self.mode]}

{f'Context: {context}' if context else ''}

History:
{history}

User: {user_input}

Assistant:"""
        return prompt

    def _generate_response(self, prompt: str, max_length: int = 512) -> str:
        """Generate response from model"""
        with torch.no_grad():
            # Tokenize
            tokens = torch.tensor(
                [1] * len(prompt.split()), device=self.device
            ).unsqueeze(0)

            # Generate
            output = self.model.generate(
                tokens,
                max_length=max_length,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
            )

            # Decode (placeholder - replace with actual tokenizer)
            response = "Generated response based on input."

        return response

    def _format_search_results(self, results: List[Dict]) -> str:
        """Format search results as context"""
        formatted = "\n".join(
            [f"- {r['title']}: {r['snippet']}" for r in results[:3]]
        )
        return formatted

    def set_mode(self, mode: AgentMode) -> None:
        """Change agent mode"""
        self.mode = mode

    def get_conversation_history(self) -> List[Message]:
        """Get conversation history"""
        return self.memory.get_all()

    def clear_memory(self) -> None:
        """Clear conversation memory"""
        self.memory.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics"""
        return self.stats

    def save_conversation(self, filepath: str) -> None:
        """Save conversation to file"""
        conversation = {
            "timestamp": datetime.now().isoformat(),
            "mode": self.mode.value,
            "stats": self.stats,
            "messages": [asdict(msg) for msg in self.memory.get_all()],
        }
        with open(filepath, "w") as f:
            json.dump(conversation, f, indent=2)
