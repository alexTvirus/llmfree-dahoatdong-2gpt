from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from ...providers.response import FinishReason, JsonConversation, ProviderInfo
from ...requests.cdp import CDPSession
from ...typing import AsyncResult, Messages
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import format_prompt, get_last_user_message


def _log(*messages) -> None:
    print(*messages, flush=True)


class Conversation(JsonConversation):
    def __init__(self, model: str, page_url: str | None = None) -> None:
        self.model = model
        self.page_url = page_url


class Qwen3(AsyncGeneratorProvider, ProviderModelMixin):
    """Qwen web UI provider using a visible, persistent browser profile."""

    label = "Qwen 3 (Browser)"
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
        "G4F_Qwen3_PROFILE_DIR",
        str(Path.home() / ".config" / "g4f-Qwen3"),
    )
    browser_wait_timeout = 12
    browser_start_timeout = 60
    temporary_ui_render_timeout = 30
    temporary_chat_navigation_retries = 5
    send_response_timeout = 8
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
    @asynccontextmanager
    async def _browser_session(cls, proxy: str):
        _log("[Qwen3] Connecting to Chromium via CDP")
        session = CDPSession(
            proxy=proxy,
            headless=False,
            user_data_dir=cls.browser_profile_dir,
        )
        try:
            await asyncio.wait_for(
                session.start(), timeout=cls.browser_start_timeout
            )
        except asyncio.TimeoutError as error:
            _log(
                "[Qwen3] Timed out connecting to Chromium via CDP "
                f"after {cls.browser_start_timeout}s"
            )
            await session.close()
            raise TimeoutError(
                "Qwen3: timed out connecting to the Chromium browser"
            ) from error

        _log("[Qwen3] Chromium CDP session is ready")
        try:
            yield session
        finally:
            await session.close()

    @classmethod
    def _composer_expression(cls) -> str:
        return """(() => {
            const visible = element => element
                && element.getClientRects().length > 0
                && getComputedStyle(element).visibility !== 'hidden'
                && getComputedStyle(element).display !== 'none'
                && !element.disabled
                && !element.readOnly;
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
    async def _enter_prompt(cls, session: CDPSession, prompt: str) -> None:
        editor_expression = cls._composer_expression()
        focused = await session.evaluate_js(
            f"""(() => {{
                const editor = {editor_expression};
                if (!editor) return false;
                editor.focus();
                return document.activeElement === editor
                    || editor.contains(document.activeElement);
            }})()"""
        )
        if not focused:
            raise RuntimeError("Qwen3: chat prompt field is not available")

        is_mac = await session.evaluate_js(
            "/Mac/.test(navigator.platform || navigator.userAgent)"
        )
        modifier = 4 if is_mac else 2
        modifier_key = "Meta" if is_mac else "Control"
        modifier_code = "MetaLeft" if is_mac else "ControlLeft"
        modifier_vk = 91 if is_mac else 17
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key=modifier_key,
            code=modifier_code,
            windowsVirtualKeyCode=modifier_vk,
        )
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key="a",
            code="KeyA",
            modifiers=modifier,
            windowsVirtualKeyCode=65,
        )
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            key="a",
            code="KeyA",
            modifiers=modifier,
            windowsVirtualKeyCode=65,
        )
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            key=modifier_key,
            code=modifier_code,
            windowsVirtualKeyCode=modifier_vk,
        )
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key="Backspace",
            code="Backspace",
            windowsVirtualKeyCode=8,
        )
        await session.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            key="Backspace",
            code="Backspace",
            windowsVirtualKeyCode=8,
        )
        await session.call("Input.insertText", text=prompt)

        entered = await session.evaluate_js(
            f"""(() => {{
                const editor = {editor_expression};
                if (!editor || !(document.activeElement === editor
                    || editor.contains(document.activeElement))) return false;
                const value = typeof editor.value === 'string'
                    ? editor.value : (editor.innerText || editor.textContent || '');
                return value.replace(/\\r\\n/g, '\\n').trim()
                    === {json.dumps(prompt.strip())};
            }})()"""
        )
        if not entered:
            await session.evaluate_js(
                f"""(() => {{
                    const editor = {editor_expression};
                    if (!editor) return false;
                    editor.focus();
                    document.execCommand('selectAll', false);
                    return document.execCommand(
                        'insertText', false, {json.dumps(prompt)}
                    );
                }})()"""
            )
            entered = await session.evaluate_js(
                f"""(() => {{
                    const editor = {editor_expression};
                    if (!editor || !(document.activeElement === editor
                        || editor.contains(document.activeElement))) return false;
                    const value = typeof editor.value === 'string'
                        ? editor.value : (editor.innerText || editor.textContent || '');
                    return value.replace(/\\r\\n/g, '\\n').trim()
                        === {json.dumps(prompt.strip())};
                }})()"""
            )
        if not entered:
            raise RuntimeError("Qwen3: prompt could not be entered in the chat field")

    @classmethod
    def _send_button_expression(cls, prompt: str) -> str:
        return f"""(() => {{
            if (new URL(location.href).searchParams.get('temporary-chat') !== 'true') {{
                return null;
            }}
            const editor = {cls._composer_expression()};
            if (!editor) return null;
            const value = typeof editor.value === 'string'
                ? editor.value : (editor.innerText || editor.textContent || '');
            const text = value.replace(/\\r\\n/g, '\\n').trim();
            const expectedPrompt = {json.dumps(prompt.strip())};
            if (text !== expectedPrompt && !text.startsWith(expectedPrompt + '\\n')) {{
                return null;
            }}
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
            const nearby = editor.closest('form')
                || editor.parentElement?.parentElement?.parentElement;
            const selectors = [
                '.message-input-right-button-send button.send-button',
                '.chat-prompt-send-button button.send-button',
                'button.send-button[aria-label="Send"]',
                'button.send-button',
                '[class*="send-button" i]',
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
                    const button = candidate.closest('button, [role="button"]')
                        || candidate;
                    if (seen.has(button)) continue;
                    seen.add(button);
                    if (!visible(candidate) || !visible(button)) continue;
                    const style = getComputedStyle(button);
                    if (style.pointerEvents === 'none'
                        || Number(style.opacity) === 0
                        || button.disabled
                        || button.hasAttribute('disabled')
                        || button.getAttribute('aria-disabled') === 'true'
                        || button.closest('[aria-disabled="true"]')) continue;
                    button.scrollIntoView({{block: 'center', inline: 'center'}});
                    const rect = button.getBoundingClientRect();
                    const position = {{
                        x: rect.left + rect.width / 2,
                        y: rect.top + rect.height / 2,
                        url: location.href
                    }};
                    button.click();
                    return position;
                }}
            }}
            return null;
        }})()"""

    @classmethod
    async def _prompt_is_in_composer(
        cls, session: CDPSession, prompt: str
    ) -> bool:
        return await session.evaluate_js(
            f"""(() => {{
                const editor = {cls._composer_expression()};
                if (!editor) return false;
                const value = typeof editor.value === 'string'
                    ? editor.value : (editor.innerText || editor.textContent || '');
                const text = value.replace(/\\r\\n/g, '\\n').trim();
                const expectedPrompt = {json.dumps(prompt.strip())};
                return text === expectedPrompt
                    || text.startsWith(expectedPrompt + '\\n');
            }})()"""
        )

    @classmethod
    async def _press_enter(cls, session: CDPSession) -> None:
        focused = await session.evaluate_js(
            f"""(() => {{
                const editor = {cls._composer_expression()};
                if (!editor) return false;
                editor.focus();
                return document.activeElement === editor
                    || editor.contains(document.activeElement);
            }})()"""
        )
        if not focused:
            raise RuntimeError("Qwen3: chat prompt field is not available for retry")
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

    @classmethod
    async def _wait_for_response_start(
        cls,
        session: CDPSession,
        baseline: dict,
        prompt: str,
        timeout: float,
    ) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            state = await session.evaluate_js(
                cls._assistant_state_expression(prompt, include_generation=True)
            )
            if (
                state.get("generating")
                or state.get("count", 0) > baseline.get("count", 0)
                or (
                    state.get("text")
                    and state["text"] != baseline.get("text", "")
                )
            ):
                return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.5)

    @classmethod
    async def _retry_send_if_unacknowledged(
        cls,
        session: CDPSession,
        baseline: dict,
        prompt: str,
        initial_click: bool = True,
    ) -> None:
        if initial_click:
            if await cls._wait_for_response_start(
                session, baseline, prompt, cls.send_response_timeout
            ):
                return
            if not await cls._prompt_is_in_composer(session, prompt):
                return

        _log("[Qwen3] No response detected; retrying with Enter")
        await cls._press_enter(session)
        if await cls._wait_for_response_start(
            session, baseline, prompt, cls.send_response_timeout
        ):
            return
        if not await cls._prompt_is_in_composer(session, prompt):
            return

        sent = await session.evaluate_js(cls._send_button_expression(prompt))
        if isinstance(sent, dict):
            _log(
                "[Qwen3] No response detected after Enter; clicked the send "
                "button again through the page"
            )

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
                        "Qwen3: browser connection was lost again while reading "
                        "the response; keep the Qwen browser open and retry."
                    ) from error
                _log("[Qwen3] Browser connection lost; reconnecting to the current chat.")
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
                                    "Qwen3: chat UI did not return after browser reconnect."
                                )
                            await asyncio.sleep(0.5)
                    except ConnectionError as reconnect_error:
                        raise RuntimeError(
                            "Qwen3: could not reconnect to the Qwen browser; "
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
                raise TimeoutError("Qwen3: response timed out")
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
                raise ValueError("Qwen3 conversation URL is not a Qwen chat URL")

        prompt = prompt or (
            get_last_user_message(messages)
            if page_url
            else format_prompt(messages)
        )
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        async with cls._browser_session(proxy) as session:
            temporary_chat_url = f"{cls.url}/?temporary-chat=true"
            page_has_temporary_chat = bool(
                page_url
                and urlparse(page_url).query
                and "temporary-chat=true" in urlparse(page_url).query.split("&")
            )
            target_url = page_url if page_has_temporary_chat else temporary_chat_url
            require_temporary_chat = True
            _log(f"[Qwen3] Navigating to {target_url}")
            try:
                await session.navigate(target_url)
            except TimeoutError as error:
                raise RuntimeError(
                    "Qwen3: browser timed out while navigating to the chat page."
                ) from error

            initial_page = await session.evaluate_js(
                """(() => ({
                    url: location.href,
                    readyState: document.readyState,
                    temporaryChat: new URL(location.href).searchParams.get(
                        'temporary-chat'
                    ) === 'true'
                }))()"""
            )
            loop = asyncio.get_running_loop()
            navigation_retries = 0
            while True:
                _log(
                    "[Qwen3] Navigation returned: "
                    f"url={initial_page['url']}, "
                    f"readyState={initial_page['readyState']}, "
                    f"temporary-chat=true={initial_page['temporaryChat']}"
                )
                if not (
                    require_temporary_chat
                    and initial_page["readyState"] == "complete"
                    and not initial_page["temporaryChat"]
                ):
                    break
                if navigation_retries >= cls.temporary_chat_navigation_retries:
                    raise RuntimeError(
                        "[Qwen3] Qwen redirected away from temporary chat after "
                        f"{navigation_retries} retries: {initial_page['url']}"
                    )
                navigation_retries += 1
                _log(
                    "[Qwen3] Page is complete but temporary-chat=true is missing; "
                    f"navigating again to {target_url} "
                    f"(retry {navigation_retries}/"
                    f"{cls.temporary_chat_navigation_retries})"
                )
                try:
                    await session.navigate(target_url)
                except TimeoutError as error:
                    raise RuntimeError(
                        "Qwen3: browser timed out while retrying temporary-chat navigation."
                    ) from error
                initial_page = await session.evaluate_js(
                    """(() => ({
                        url: location.href,
                        readyState: document.readyState,
                        temporaryChat: new URL(location.href).searchParams.get(
                            'temporary-chat'
                        ) === 'true'
                    }))()"""
                )

            ready_deadline = loop.time() + cls.temporary_ui_render_timeout
            ready_checks = 0
            reported_composer_wait = False
            while True:
                await cls._close_auth_layout(session)
                page_state = await session.evaluate_js(
                    f"""(() => ({{
                        documentReady: document.readyState === 'complete',
                        composerReady: !!({cls._composer_expression()}),
                        url: location.href,
                        temporaryChat: new URL(location.href).searchParams.get(
                            'temporary-chat'
                        ) === 'true'
                    }}))()"""
                )
                current = urlparse(page_state["url"])
                if current.scheme != "https" or current.hostname != "chat.qwen.ai":
                    raise RuntimeError(
                        f"Qwen3: navigation left the Qwen chat site: {page_state['url']}"
                    )
                if (
                    require_temporary_chat
                    and page_state["documentReady"]
                    and not page_state["temporaryChat"]
                ):
                    if navigation_retries >= cls.temporary_chat_navigation_retries:
                        _log(
                            "[Qwen3] Temporary chat URL was lost after navigation "
                            f"retries: {page_state['url']}"
                        )
                        raise RuntimeError(
                            "[Qwen3] Qwen redirected away from temporary chat: "
                            f"{page_state['url']}"
                        )
                    navigation_retries += 1
                    _log(
                        "[Qwen3] Loaded page no longer has temporary-chat=true; "
                        f"navigating again to {target_url} "
                        f"(retry {navigation_retries}/"
                        f"{cls.temporary_chat_navigation_retries})"
                    )
                    try:
                        await session.navigate(target_url)
                    except TimeoutError as error:
                        raise RuntimeError(
                            "Qwen3: browser timed out while retrying temporary-chat navigation."
                        ) from error
                    ready_checks = 0
                    ready_deadline = loop.time() + cls.temporary_ui_render_timeout
                    continue
                if (
                    page_state["documentReady"]
                    and page_state["composerReady"]
                    and (
                        not require_temporary_chat
                        or page_state["temporaryChat"]
                    )
                ):
                    ready_checks += 1
                    if ready_checks >= 2:
                        _log(
                            "[Qwen3] Temporary chat page and prompt composer are ready: "
                            f"url={page_state['url']}, "
                            f"temporary-chat=true={page_state['temporaryChat']}"
                        )
                        break
                else:
                    ready_checks = 0
                    if (
                        page_state["documentReady"]
                        and not page_state["composerReady"]
                        and not reported_composer_wait
                    ):
                        _log(
                            "[Qwen3] Page loaded, waiting for the prompt composer: "
                            f"url={page_state['url']}"
                        )
                        reported_composer_wait = True
                if loop.time() >= ready_deadline:
                    _log(
                        "[Qwen3] Timed out waiting for the temporary chat page "
                        f"or prompt composer: url={page_state['url']}, "
                        f"documentReady={page_state['documentReady']}, "
                        f"composerReady={page_state['composerReady']}, "
                        f"temporary-chat=true={page_state['temporaryChat']}"
                    )
                    raise TimeoutError(
                        "Qwen3: temporary chat page did not finish loading"
                    )
                await asyncio.sleep(0.4)

            baseline = await session.evaluate_js(cls._assistant_state_expression(prompt))
            _log(
                f"[Qwen3] Entering prompt in the detected composer "
                f"(length={len(prompt)})"
            )
            await cls._enter_prompt(session, prompt)
            _log("[Qwen3] Prompt entered and verified; looking for the send button")
            send_deadline = loop.time() + cls.browser_wait_timeout
            reported_send_wait = False
            while True:
                await cls._close_auth_layout(session)
                sent = await session.evaluate_js(
                    cls._send_button_expression(prompt)
                )
                if isinstance(sent, dict):
                    _log(
                        "[Qwen3] Send button found; clicking it through the page "
                        f"at ({sent['x']:.0f}, {sent['y']:.0f})"
                    )
                    sent_url = urlparse(sent["url"])
                    if sent_url.scheme == "https" and sent_url.hostname == "chat.qwen.ai":
                        conversation.page_url = sent["url"]
                    _log("[Qwen3] Send button clicked")
                    break
                if not reported_send_wait:
                    _log(
                        "[Qwen3] Prompt is present; waiting for an enabled, visible "
                        "send button"
                    )
                    reported_send_wait = True
                if loop.time() >= send_deadline:
                    _log(
                        "[Qwen3] Prompt was entered but no usable send button appeared "
                        f"within {cls.browser_wait_timeout}s"
                    )
                    _log(
                        "[Qwen3] No usable send button appeared; trying Enter "
                        "before retrying button detection"
                    )
                    break
                await asyncio.sleep(0.2)

            await cls._retry_send_if_unacknowledged(
                session, baseline, prompt, initial_click=isinstance(sent, dict)
            )
            yield ProviderInfo(**cls.get_dict(), model=model)

            reply = ""
            async for delta in cls._stream_reply(
                session, conversation, baseline, timeout, proxy, prompt
            ):
                reply += delta
                yield delta

        if not reply:
            raise RuntimeError("Qwen3: no response received")
        if return_conversation:
            yield conversation
        yield FinishReason("stop")