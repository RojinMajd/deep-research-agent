from __future__ import annotations
import os
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI


def get_model_a():
    # REAL Anthropic model
    name = os.getenv("MODEL_A_NAME", "claude-sonnet-4-5-20250929")

    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY (Model A).")

    return ChatAnthropic(
        model=name,
        temperature=0.2,
    )


def get_model_b():
    # Gemini Flash is fine
    name = os.getenv("MODEL_B_NAME", "gemini-2.0-flash")

    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Missing GOOGLE_API_KEY (Model B).")

    return ChatGoogleGenerativeAI(
        model=name,
        temperature=0.1,
    )
