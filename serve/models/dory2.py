"""Dory2 uses ChatML and Qwen's XML calls. The pack supplies the model's Jinja template."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END


class Dory2(Qwen):
    name = "dory2"
    stop_texts = (IM_END, "</s>")
    effort_turn = ""
    video_pad = video_marker = ""

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, medium or high")
        return "medium" if level in ("low", "medium") else "high"

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if "reasoning_effort" in out:
            out["medium_effort"] = out.pop("reasoning_effort") == "medium"
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
