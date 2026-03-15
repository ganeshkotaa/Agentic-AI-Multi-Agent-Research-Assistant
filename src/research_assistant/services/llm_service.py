from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI


class LLMService:
    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name

    def build_llm(self) -> ChatGoogleGenerativeAI:
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")
        return ChatGoogleGenerativeAI(
            google_api_key=self.api_key,
            model=self.model_name,
            temperature=0.2,
        )
