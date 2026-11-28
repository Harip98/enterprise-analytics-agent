"""Explicit offline test fixtures, never a substitute for a live analytics model."""

import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr


class KeywordEmbeddings(Embeddings):
    """Small lexical hashing fixture. This is not a semantic embedding model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 32
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            index = (
                int.from_bytes(hashlib.blake2b(word.encode(), digest_size=2).digest(), "big") % 32
            )
            vector[index] += 1
        norm = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / norm for v in vector]


class ScriptedChatModel(BaseChatModel):
    """Exercises the actual agent tool loop using a user-supplied fixed script."""

    steps: list[dict[str, Any]] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-offline-fixture"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._index >= len(self.steps):
            raise ValueError("Fixture script exhausted")
        step = self.steps[self._index]
        self._index += 1
        if "tool" in step:
            name, args = step["tool"], dict(step.get("args", {}))
            if args.get("evidence_id") == "$last":
                for previous in reversed(messages):
                    if isinstance(previous, ToolMessage) and isinstance(previous.content, str):
                        observed = json.loads(previous.content)
                        if isinstance(observed, dict) and "source_id" in observed:
                            args["evidence_id"] = observed["source_id"]
                            break
        else:
            name = "Answer"
            records = []
            for message in messages:
                if isinstance(message, ToolMessage) and isinstance(message.content, str):
                    try:
                        value = json.loads(message.content)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, dict) and "source_id" in value:
                        records.append(value)
                    elif isinstance(value, list):
                        records.extend(
                            item for item in value if isinstance(item, dict) and "source_id" in item
                        )
            claims: list[dict[str, Any]] = []
            for record in records:
                for index, row in enumerate(record.get("data", {}).get("rows", [])):
                    for column, value in row.items():
                        try:
                            number = Decimal(str(value))
                            if number.is_finite() and len(claims) < 50:
                                claims.append(
                                    {
                                        "evidence_id": record["source_id"],
                                        "column": column,
                                        "row": index,
                                        "value": str(number),
                                    }
                                )
                        except InvalidOperation:
                            continue
            args = step.get(
                "answer",
                {
                    "answer": (
                        "Offline fixture executed the specified tools. "
                        "Inspect the attached evidence."
                    ),
                    "status": "completed" if records else "insufficient_evidence",
                    "claims": claims,
                    "evidence_ids": [r["source_id"] for r in records],
                    "limitations": ["Scripted fixture output; no live model was evaluated."],
                },
            )
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"fixture-call-{self._index}",
                    "type": "tool_call",
                }
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
