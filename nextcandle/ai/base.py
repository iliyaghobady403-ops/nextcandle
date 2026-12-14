from __future__ import annotations

from typing import Any, Protocol

from ..models import Decision


class Predictor(Protocol):
    name: str

    async def predict(self, image_png: bytes | None, market: dict[str, Any], deadline_s: float) -> Decision:
        """Return a Decision before deadline_s seconds pass. Must never raise."""
        ...
