from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from ...providers.response import FinishReason, JsonConversation, ProviderInfo
from ...requests.cdp import CDPSession
from ...typing import AsyncResult, Messages
from ... import debug
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import format_prompt, get_last_user_message


class Conversation(JsonConversation):
    def __init__(self, model: str, page_url: str | None = None) -> None:
        self.model = model
        self.page_url = page_url


class Qwen2(AsyncGeneratorProvider, ProviderModelMixin):
    """Qwen web UI provider using a visible, persistent browser profile."""

    label = "Qwen 2 (Browser)"
    url = "https://chat.qwen.ai"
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
        "G4F_QWEN2_PROFILE_DIR",
        str(Path.home() / ".config" / "g4f-qwen2"),
    )
    browser_wait_timeout = 6
    temporary_ui_render_timeout = 6
    assistant_selectors = [
        '[data-message-author-role="assistant"]',
        '[data-role="assistant"]',
        '[data-message-author="assistant"]',
        '[data-testid*="assistant" i]',
        '[class*="assistant-message" i]',
        '[class*="message-assistant" i]',
        '[class*="assistant" i] [class*="markdown" i]',
        '[class*="chat-message-item" i] [class*="markdown" i]',
        '[data-message-id] .markdown',
        '.chat-message-item .markdown',
        '.chat-message-assistant',
        '.assistant-message',
        '.markdown-body',
        '.markdown',
        '.message-content',
    ]

    @classmethod
    def _composer_expression(cls) -> str:
        return """(() => {
            const visible = element => element
                && element.getClientRects().length > 0
                && getComputedStyle(element).visibility !== 'hidden'
                && !element.disabled;
            const preferred = document.querySelector(
                'textarea.message-input-textarea'
            ) || document.querySelector('#chat-input');
            if (visible(preferred)) return preferred;
            const candidates = [
                ...document.querySelectorAll(
                    'textarea[placeholder], textarea[aria-label], textarea, ' +
                    '[contenteditable="true"][role="textbox"], [contenteditable="true"]'
                )
            ].filter(visible);
            candidates.sort((left, right) =>
                right.getBoundingClientRect().bottom - left.getBoundingClientRect().bottom
            );
            return candidates[0] || null;
        })()"""

    @classmethod
    def _composer_send_ready_expression(cls) -> str:
        return f"""(() => {{
            const editor = {cls._composer_expression()};
            const button = document.querySelector(
                '.message-input-right-button-send button.send-button, ' +
                '.chat-prompt-send-button button.send-button, ' +
                'button.send-button[aria-label="Send"], ' +
                'button.send-button, [class*="send-button" i]'
            );
            if (!editor || !button) return false;
            const visible = element => {{
                const style = getComputedStyle(element);
                const rect = element.getBoundingClientRect();
                return element.getClientRects().length > 0
                    && style.visibility !== 'hidden'
                    && style.display !== 'none'
                    && style.pointerEvents !== 'none'
                    && Number(style.opacity) > 0
                    && rect.width > 0
                    && rect.height > 0;
            }};
            const control = button.closest('button, [role="button"]') || button;
            const wrapper = control.closest(
                '.message-input-right-button-send, .chat-prompt-send-button'
            );
            return visible(editor)
                && !editor.disabled
                && visible(button)
                && visible(control)
                && (!wrapper || visible(wrapper))
                && !control.disabled
                && !control.hasAttribute('disabled')
                && control.getAttribute('aria-disabled') !== 'true'
                && !control.closest('[aria-disabled="true"]');
        }})()"""

    @staticmethod
    async def _close_auth_layout(session: CDPSession) -> bool:
        return await session.evaluate_js(
            """(() => {
                const close = document.querySelector(
                    '.anticon.auth-layout-top-bar-close, ' +
                    '.auth-layout-top-bar-close'
                );
                if (!close || close.getClientRects().length === 0) return false;
                const button = close.closest('button, [role="button"]') || close;
                button.click();
                return true;
            })()"""
        )

    @classmethod
    def _assistant_state_expression(
        cls, prompt: str = "", include_generation: bool = False
    ) -> str:
        selectors = json.dumps(cls.assistant_selectors)
        prompt_value = json.dumps(prompt.strip())
        generating = """
            generating: !!document.querySelector(
                'button[aria-label*="stop" i], ' +
                'button[data-testid*="stop" i], ' +
                'button[data-test-id*="stop" i], ' +
                'button[title*="stop" i], ' +
                'button[aria-label*="停止"], ' +
                '[class*="stop-generating" i]'
            ),
            url: location.href
        """ if include_generation else ""
        return f"""(() => {{
            const selectors = {selectors};
            const prompt = {prompt_value};
            const nodes = [];
            for (const selector of selectors) {{
                for (const node of document.querySelectorAll(selector)) {{
                    if (!nodes.includes(node)) nodes.push(node);
                }}
            }}
            const marker = node => {{
                let current = node;
                for (let depth = 0; current && depth < 6; depth++, current = current.parentElement) {{
                    const role = (current.getAttribute('data-message-author-role')
                        || current.getAttribute('data-role')
                        || current.getAttribute('data-message-author')
                        || '').toLowerCase();
                    const classes = typeof current.className === 'string'
                        ? current.className.toLowerCase() : '';
                    if (/assistant|model|bot/.test(role + ' ' + classes)) return 1;
                    if (/user|human/.test(role + ' ' + classes)) return -1;
                }}
                return 0;
            }};
            let candidates = nodes.filter(node => marker(node) === 1);
            if (!candidates.length) {{
                candidates = nodes.filter(node => marker(node) !== -1);
            }}
            candidates = candidates.filter(node => {{
                const text = (node.innerText || '').trim();
                return text && (!prompt || text !== prompt);
            }});
            const last = candidates[candidates.length - 1];
            return {{
                count: candidates.length,
                text: last ? (last.innerText || '').trim() : '',
                {generating}
            }};
        }})()"""

    @classmethod
    async def _stream_reply(
        cls,
        session: CDPSession,
        conversation: Conversation,
        baseline: dict,
        timeout: int,
        proxy: str,
        prompt: str = "",
        reply: str = "",
        reconnect: bool = True,
    ) -> AsyncResult:
        loop = asyncio.get_running_loop()
        response_deadline = loop.time() + max(timeout or 180, 60)
        previous_text = ""
        stable_since = None
        saw_generating = False

        while True:
            try:
                await cls._close_auth_layout(session)
                state = await session.evaluate_js(
                    cls._assistant_state_expression(
                        prompt, include_generation=True
                    )
                )
            except ConnectionError as error:
                if not reconnect:
                    raise RuntimeError(
                        "Qwen2: browser connection was lost again while reading "
                        "the response; keep the Qwen browser open and retry."
                    ) from error
                debug.info("[Qwen2] Browser connection lost; reconnecting to the current chat.")
                async with CDPSession(
                    proxy=proxy,
                    headless=False,
                    user_data_dir=cls.browser_profile_dir,
                ) as recovered_session:
                    try:
                        await recovered_session.navigate(
                            conversation.page_url or f"{cls.url}/"
                        )
                        composer_deadline = loop.time() + cls.browser_wait_timeout
                        while True:
                            await cls._close_auth_layout(recovered_session)
                            ready = await recovered_session.evaluate_js(
                                f"""(() => {{
                                    return !!({cls._composer_expression()});
                                }})()"""
                            )
                            if ready:
                                break
                            if loop.time() >= composer_deadline:
                                raise TimeoutError(
                                    "Qwen2: chat UI did not return after browser reconnect."
                                )
                            await asyncio.sleep(0.5)
                    except ConnectionError as reconnect_error:
                        raise RuntimeError(
                            "Qwen2: could not reconnect to the Qwen browser; "
                            "keep the browser open and retry."
                        ) from reconnect_error
                    async for chunk in cls._stream_reply(
                        recovered_session,
                        conversation,
                        baseline,
                        max(1, int(response_deadline - loop.time())),
                        proxy,
                        prompt,
                        reply,
                        reconnect=False,
                    ):
                        yield chunk
                return

            current_url = state.get("url")
            if isinstance(current_url, str):
                current = urlparse(current_url)
                if current.scheme == "https" and current.hostname == "chat.qwen.ai":
                    conversation.page_url = current_url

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
                    return

            previous_text = text
            if loop.time() >= response_deadline:
                raise TimeoutError("Qwen2: response timed out")
            await asyncio.sleep(0.5)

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
        if page_url:
            parsed_url = urlparse(page_url)
            if (
                parsed_url.scheme != "https"
                or parsed_url.hostname != "chat.qwen.ai"
                or parsed_url.port not in (None, 443)
            ):
                raise ValueError("Qwen2 conversation URL is not a Qwen chat URL")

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
            target_url = page_url or f"{cls.url}/?temporary-chat=true"
            try:
                await session.navigate(target_url)
            except TimeoutError as error:
                raise RuntimeError(
                    "Qwen2: browser timed out while navigating to the chat page."
                ) from error

            loop = asyncio.get_running_loop()
            ready_deadline = loop.time() + cls.temporary_ui_render_timeout
            
            baseline = await session.evaluate_js(
                cls._assistant_state_expression(prompt)
            )
            send_deadline = loop.time() + cls.browser_wait_timeout
            enter_deadline = loop.time() + 3
            enter_sent = False
            while True:
                await cls._close_auth_layout(session)
                sent = await session.evaluate_js(
                    f"""(() => {{
                        const editor = {cls._composer_expression()};
                        if (!editor) return "";
                        const visible = element =>
                            element && element.getClientRects().length > 0
                            && getComputedStyle(element).visibility !== 'hidden';
                        const nearby = editor.closest('form')
                            || editor.parentElement?.parentElement?.parentElement;
                        const selectors = [
                            '.message-input-right-button-send button.send-button',
                            '.chat-prompt-send-button button.send-button',
                            'button.send-button[aria-label="Send"]',
                            'button.send-button',
                            '[class*="send-button" i]',
                            '.send-button',
                            '#send-message-button',
                            '#send-button',
                            'button[type="submit"]',
                            'button[aria-label*="send" i]',
                            'button[aria-label*="submit" i]',
                            'button[data-testid*="send" i]',
                            'button[data-test-id*="send" i]',
                            'button[title*="send" i]',
                            'button[aria-label*="发送"]',
                            'button[title*="发送"]'
                        ];
                        const seen = new Set();
                        for (const selector of selectors) {{
                            const buttons = [
                                ...(nearby ? nearby.querySelectorAll(selector) : []),
                                ...document.querySelectorAll(selector)
                            ];
                            for (const candidate of buttons) {{
                                const button = candidate.closest(
                                    'button, [role="button"]'
                                ) || candidate;
                                if (seen.has(button)) continue;
                                seen.add(button);
                                if (!visible(candidate) || !visible(button)) continue;
                                const style = getComputedStyle(button);
                                if (style.pointerEvents === 'none'
                                    || Number(style.opacity) === 0) continue;
                                if (button.disabled
                                    || button.getAttribute('aria-disabled') === 'true') {{
                                    continue;
                                }}
                                const rect = button.getBoundingClientRect();
                                return {{
                                    x: rect.left + rect.width / 2,
                                    y: rect.top + rect.height / 2,
                                    url: location.href
                                }};
                            }}
                        }}
                        return "";
                    }})()"""
                )
                if isinstance(sent, dict):
                    await session.call(
                        "Input.dispatchMouseEvent",
                        type="mousePressed",
                        x=sent["x"],
                        y=sent["y"],
                        button="left",
                        clickCount=1,
                    )
                    await session.call(
                        "Input.dispatchMouseEvent",
                        type="mouseReleased",
                        x=sent["x"],
                        y=sent["y"],
                        button="left",
                        clickCount=1,
                    )
                    sent_url = urlparse(sent["url"])
                    if sent_url.scheme == "https" and sent_url.hostname == "chat.qwen.ai":
                        conversation.page_url = sent["url"]
                    break
                if not enter_sent and loop.time() >= enter_deadline:
                    await session.evaluate_js(
                        f"""(() => {{
                            const editor = {cls._composer_expression()};
                            if (!editor) return false;
                            editor.focus();
                            return true;
                        }})()"""
                    )
                    await session.call(
                        "Input.dispatchKeyEvent",
                        type="keyDown",
                        key="Enter",
                        code="Enter",
                        windowsVirtualKeyCode=13,
                    )
                    await session.call(
                        "Input.dispatchKeyEvent",
                        type="keyUp",
                        key="Enter",
                        code="Enter",
                        windowsVirtualKeyCode=13,
                    )
                    enter_sent = True
                    current_url = await session.evaluate_js("location.href")
                    if isinstance(current_url, str):
                        current = urlparse(current_url)
                        if current.scheme == "https" and current.hostname == "chat.qwen.ai":
                            conversation.page_url = current_url
                    break
                if loop.time() >= send_deadline:
                    raise RuntimeError(
                        "Qwen2: send button did not become available after entering the prompt"
                    )
                await asyncio.sleep(0.2)

            yield ProviderInfo(**cls.get_dict(), model=model)

            reply = ""
            async for delta in cls._stream_reply(
                session, conversation, baseline, timeout, proxy, prompt
            ):
                reply += delta
                yield delta

        if not reply:
            raise RuntimeError("Qwen2: no response received")
        if return_conversation:
            yield conversation
        yield FinishReason("stop")
