from __future__ import annotations

import os
from pathlib import Path

from .ChatGPT import ChatGPT


class ChatGPT2(ChatGPT):
    """ChatGPT browser provider with an independent persistent profile."""

    label = "ChatGPT 2"
    browser_profile_dir = os.environ.get(
        "G4F_CHATGPT2_PROFILE_DIR",
        str(Path.home() / ".config" / "g4f-cdp1"),
    )