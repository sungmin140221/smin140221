"""Conversation Memory Management"""

from typing import List
from collections import deque
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Message:
    """Message structure"""
    role: str
    content: str
    timestamp: str


class ConversationMemory:
    """Manages conversation history"""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.messages: deque = deque(maxlen=max_size)

    def add(self, message: Message) -> None:
        """Add message to memory"""
        self.messages.append(message)

    def get_all(self) -> List[Message]:
        """Get all messages"""
        return list(self.messages)

    def get_recent(self, n: int) -> List[Message]:
        """Get recent N messages"""
        return list(self.messages)[-n:]

    def clear(self) -> None:
        """Clear all messages"""
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)
