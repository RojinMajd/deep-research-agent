
from __future__ import annotations
from typing import Protocol

class ChatModel(Protocol):
    def invoke(self, prompt: str) -> str: ...
