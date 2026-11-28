"""Request budgets shared by all tools and model middleware."""

import json
from dataclasses import dataclass, field
from time import monotonic
from typing import Any


class BudgetExceeded(RuntimeError):
    pass


class RepeatedCall(RuntimeError):
    """An identical tool call already ran; its earlier result is still available."""


@dataclass
class Budget:
    tool_limit: int = 12
    model_limit: int = 8
    seconds: float = 60
    tool_calls: int = 0
    model_calls: int = 0
    tokens: int | None = None
    started: float = field(default_factory=monotonic)
    seen: set[str] = field(default_factory=set)

    def check(self) -> None:
        if monotonic() - self.started >= self.seconds:
            raise BudgetExceeded("Request time budget exhausted")

    def model(self) -> None:
        self.check()
        if self.model_calls >= self.model_limit:
            raise BudgetExceeded("Model call budget exhausted")
        self.model_calls += 1

    def tool(self, name: str, args: dict[str, Any]) -> None:
        self.check()
        key = json.dumps([name, args], sort_keys=True, default=str)
        if self.tool_calls >= self.tool_limit:
            raise BudgetExceeded("Tool call budget exhausted")
        self.tool_calls += 1  # repeats still consume budget, so loops stay bounded
        if key in self.seen:
            raise RepeatedCall("Identical tool call already executed")
        self.seen.add(key)

    def usage(self) -> dict[str, Any]:
        return {
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "tokens": self.tokens,
            "elapsed_seconds": round(monotonic() - self.started, 4),
        }
