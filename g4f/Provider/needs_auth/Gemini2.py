from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from ...providers.response import FinishReason, JsonConversation, ProviderInfo
from ...requests.cdp import CDPSession
from ...typing import AsyncResult, Messages
from ..helper import format_prompt, get_last_user_message
from .Gemini import Gemini


class Conversation(JsonConversation):
    def __init__(self, model: str, page_url: str | None = None) -> None:
        self.model = model
        self.page_url = page_url


class Gemini2(Gemini):
    """Gemini web UI provider driven through a visible, persistent browser."""

    label = "Google Gemini 2"
    url = "https://gemini.google.com"
    working = True
    active_by_default = True
    needs_auth = False
    use_nodriver = False
    supports_stream = True
    supports_system_message = False
    supports_message_history = True

    default_model = "auto"
    models = [default_model]
    model_aliases = None
    image_models = []
    default_image_model = None
    vision_models = []
    default_vision_model = None
    browser_profile_dir = os.environ.get(
        "G4F_GEMINI2_PROFILE_DIR",
        str(Path.home() / ".config" / "g4f-gemini2"),
    )

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        proxy: str = None,
        timeout: int = 180,
        conversation: Conversation = None,
        return_conversation: bool = True,
        prompt: str = None,
        **kwargs,
    ) -> AsyncResult:
        model = cls.get_model(model)
        if conversation is None:
            conversation = Conversation(model)

        page_url = getattr(conversation, "page_url", None)
        if page_url and not page_url.startswith(f"{cls.url}/app/"):
            raise ValueError("Gemini2 conversation URL is not a Gemini app URL")
        prompt = prompt or (
            get_last_user_message(messages)
            if page_url
            else format_prompt(messages)
        )
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        async with CDPSession(
            proxy=proxy,
            headless=False,
            user_data_dir=cls.browser_profile_dir,
        ) as session:
            await session.navigate(page_url or f"{cls.url}/app")

            composer_selector = (
                'rich-textarea [contenteditable="true"], '
                '[contenteditable="true"][role="textbox"], '
                'div[contenteditable="true"], '
                'textarea[aria-label*="prompt" i], textarea'
            )
            for _ in range(120):
                if await session.evaluate_js(
                    f"document.querySelector({json.dumps(composer_selector)}) !== null"
                ):
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError(
                    "Gemini2: prompt composer did not appear; sign in to Gemini "
                    "in the opened browser profile and try again"
                )

            baseline = await session.evaluate_js(
                """(() => {
                    const selectors = [
                        "message-content",
                        ".model-response-text",
                        '[data-message-author-role="model"]'
                    ];
                    for (const selector of selectors) {
                        const nodes = [...document.querySelectorAll(selector)];
                        if (nodes.length) {
                            return {
                                count: nodes.length,
                                text: (nodes[nodes.length - 1].innerText || "").trim()
                            };
                        }
                    }
                    return {count: 0, text: ""};
                })()"""
            )
            await session.evaluate_js(
                f"""(() => {{
                    const editor = document.querySelector({json.dumps(composer_selector)});
                    if (!editor) return false;
                    editor.focus();
                    if (editor.isContentEditable) {{
                        document.execCommand("selectAll", false, null);
                        document.execCommand("insertText", false, {json.dumps(prompt)});
                    }} else {{
                        const setter = Object.getOwnPropertyDescriptor(
                            Object.getPrototypeOf(editor), "value"
                        )?.set;
                        if (setter) setter.call(editor, {json.dumps(prompt)});
                        else editor.value = {json.dumps(prompt)};
                    }}
                    editor.dispatchEvent(new InputEvent("input", {{
                        bubbles: true,
                        inputType: "insertText",
                        data: {json.dumps(prompt)}
                    }}));
                    return true;
                }})()"""
            )
            send_deadline = asyncio.get_running_loop().time() + 5
            while True:
                if await session.evaluate_js(
                    """(() => {
                        const button = document.querySelector(
                            'button[aria-label*="send" i]:not([disabled]), ' +
                            'button[data-test-id*="send" i]:not([disabled])'
                        );
                        if (!button) return false;
                        button.click();
                        return true;
                    })()"""
                ):
                    break
                if asyncio.get_running_loop().time() >= send_deadline:
                    raise RuntimeError("Gemini2: send button was not found")
                await asyncio.sleep(0.2)

            yield ProviderInfo(**cls.get_dict(), model=model)

            reply = ""
            previous_text = ""
            stable_since = None
            saw_generating = False
            loop = asyncio.get_running_loop()
            deadline = loop.time() + max(timeout or 180, 60)
            while True:
                state = await session.evaluate_js(
                    f"""(() => {{
                        const selectors = [
                            "message-content",
                            ".model-response-text",
                            '[data-message-author-role="model"]'
                        ];
                        let nodes = [];
                        for (const selector of selectors) {{
                            nodes = [...document.querySelectorAll(selector)];
                            if (nodes.length) break;
                        }}
                        const last = nodes[nodes.length - 1];
                        return {{
                            count: nodes.length,
                            text: last ? (last.innerText || "").trim() : "",
                            generating: !!document.querySelector(
                                'button[aria-label*="stop" i], ' +
                                'button[data-test-id*="stop" i]'
                            )
                        }};
                    }})()"""
                )
                text = state.get("text", "")
                is_new_reply = (
                    state.get("count", 0) > baseline.get("count", 0)
                    or (text and text != baseline.get("text", ""))
                )
                if is_new_reply and text:
                    if text.startswith(reply):
                        if len(text) > len(reply):
                            yield text[len(reply):]
                    elif text != reply:
                        yield text
                    reply = text

                if state.get("generating"):
                    saw_generating = True
                    stable_since = None
                elif is_new_reply and text:
                    if text != previous_text:
                        stable_since = loop.time()
                    elif stable_since is None:
                        stable_since = loop.time()
                    quiet_period = 2 if saw_generating else 8
                    if loop.time() - stable_since >= quiet_period:
                        break

                previous_text = text
                if loop.time() >= deadline:
                    raise RuntimeError("Gemini2: response timed out")
                await asyncio.sleep(0.5)

            current_url = await session.evaluate_js("location.href")
            if isinstance(current_url, str) and current_url.startswith(
                f"{cls.url}/app/"
            ):
                conversation.page_url = current_url

        if not reply:
            raise RuntimeError("Gemini2: no response received")
        if return_conversation:
            yield conversation
        yield FinishReason("stop")
