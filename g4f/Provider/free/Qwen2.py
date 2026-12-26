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
    browser_target_id = None
    browser_wait_timeout = 12
    browser_start_timeout = 60
    temporary_ui_render_timeout = 30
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
        _log("[Qwen2] Connecting to Chromium via CDP")
        session = CDPSession(
            proxy=proxy,
            headless=False,
            user_data_dir=cls.browser_profile_dir,
            target_id=cls.browser_target_id,
            reuse_target_url_prefix=f"{cls.url}/",
        )
        try:
            await asyncio.wait_for(
                session.start(), timeout=cls.browser_start_timeout
            )
        except asyncio.TimeoutError as error:
            _log(
                "[Qwen2] Timed out connecting to Chromium via CDP "
                f"after {cls.browser_start_timeout}s"
            )
            await session.close()
            raise TimeoutError(
                "Qwen2: timed out connecting to the Chromium browser"
            ) from error

        _log("[Qwen2] Chromium CDP session is ready")
        session.preserve_target = True
        cls.browser_target_id = session.target_id
        try:
            yield session
        finally:
            await session.close()

    @classmethod
    async def _toggle_temporary_chat(
        cls, session: CDPSession, enabled: bool
    ) -> str:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + cls.temporary_ui_render_timeout
        clicked = False
        while True:
            state = await session.evaluate_js(
                f"""(() => {{
                    const url = new URL(location.href);
                    const temporary = url.searchParams.get('temporary-chat') === 'true';
                    const ready = document.readyState === 'complete';
                    const basePage = url.origin === 'https://chat.qwen.ai'
                        && url.pathname === '/'
                        && !url.search
                        && !url.hash;
                    const visible = element => element
                        && element.getClientRects().length > 0
                        && getComputedStyle(element).visibility !== 'hidden'
                        && getComputedStyle(element).display !== 'none'
                        && !element.disabled;
                    if (({str(enabled).lower()} ? temporary : basePage) && ready) {{
                        return {{done: true, url: location.href}};
                    }}
                    const button = document.querySelector(
                        'button[aria-label="Temporary Chat"]'
                    );
                    if ({str(not clicked).lower()} && ready && visible(button)) {{
                        button.click();
                        return {{clicked: true, url: location.href}};
                    }}
                    return {{url: location.href}};
                }})()"""
            )
            if state.get("done"):
                return state["url"]
            clicked = clicked or bool(state.get("clicked"))
            if loop.time() >= deadline:
                target = "temporary chat" if enabled else "the base chat page"
                raise TimeoutError(f"Qwen2: timed out switching to {target}")
            await asyncio.sleep(0.4)

    @classmethod
    async def _enter_temporary_chat(cls, session: CDPSession) -> str:
        base_url = f"{cls.url}/"
        current_url = await session.evaluate_js("location.href")
        current = urlparse(current_url)
        is_base_page = (
            current.scheme == "https"
            and current.hostname == "chat.qwen.ai"
            and current.port in (None, 443)
            and current.path in ("", "/")
            and not current.query
            and not current.fragment
        )
        if not is_base_page:
            _log(f"[Qwen2] Returning the existing tab to {base_url}")
            try:
                await session.navigate(base_url)
            except TimeoutError as error:
                raise RuntimeError(
                    "Qwen2: browser timed out while returning to the base chat page."
                ) from error
            current_url = await session.evaluate_js("location.href")
            current = urlparse(current_url)
            if (
                current.scheme != "https"
                or current.hostname != "chat.qwen.ai"
                or current.port not in (None, 443)
                or current.path not in ("", "/")
                or current.query
                or current.fragment
            ):
                raise RuntimeError(
                    f"Qwen2: navigation did not reach the base chat URL: {current_url}"
                )
        temporary_url = await cls._toggle_temporary_chat(session, enabled=True)
        _log(f"[Qwen2] Temporary chat is ready: {temporary_url}")
        return temporary_url

    @classmethod
    async def _leave_temporary_chat(cls, session: CDPSession) -> None:
        base_url = await cls._toggle_temporary_chat(session, enabled=False)
        current = urlparse(base_url)
        if (
            current.scheme != "https"
            or current.hostname != "chat.qwen.ai"
            or current.path not in ("", "/")
            or current.query
            or current.fragment
        ):
            raise RuntimeError(
                f"Qwen2: temporary chat did not return to the base URL: {base_url}"
            )
        _log(f"[Qwen2] Temporary chat closed: {base_url}")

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
            raise RuntimeError("Qwen2: chat prompt field is not available")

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
            raise RuntimeError("Qwen2: prompt could not be entered in the chat field")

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
            raise RuntimeError("Qwen2: chat prompt field is not available for retry")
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

        _log("[Qwen2] No response detected; retrying with Enter")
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
                "[Qwen2] No response detected after Enter; clicked the send "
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
            generating: (() => {
                const selector =
                    'button[aria-label*="stop" i], ' +
                    'button[data-testid*="stop" i], ' +
                    'button[data-test-id*="stop" i], ' +
                    'button[title*="stop" i], ' +
                    'button[aria-label*="停止"], ' +
                    '[class*="stop-generating" i]';
                return [...document.querySelectorAll(selector)].some(element => {
                    const style = getComputedStyle(element);
                    const rect = element.getBoundingClientRect();
                    return element.getClientRects().length > 0
                        && style.visibility !== 'hidden'
                        && style.display !== 'none'
                        && Number(style.opacity) > 0
                        && rect.width > 0
                        && rect.height > 0;
                });
            })(),
            url: location.href
        """ if include_generation else ""
        return f"""(async () => {{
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
                const hasJsonBlock = node.querySelector(
                    '.qwen-markdown-code-body.json'
                );
                return (text || hasJsonBlock) && (!prompt || text !== prompt);
            }});
            const messageRoots = candidates.filter(node =>
                !candidates.some(other =>
                    other !== node && other.contains(node)
                )
            );
            const last = messageRoots[messageRoots.length - 1];
            const jsonBlocks = last
                ? [...last.querySelectorAll('.qwen-markdown-code-body.json')]
                : [];
            let text;
            let copyButton = null;
            let copyButtonState = 'not-found';
            let jsonPreview = '';
            if (jsonBlocks.length) {{
                const jsonBlock = jsonBlocks[jsonBlocks.length - 1];
                const buttonSelector =
                    'button[aria-label="Copy"]' +
                    '[class*="qwen-chat-v2-btn"]' +
                    '[class*="qwen-chat-v2-btn-text"]';
                let scope = jsonBlock.parentElement;
                while (scope && last.contains(scope)) {{
                    const headers = [
                        ...(scope.matches('[class*="qwen-markdown-code-header-actions"]')
                            ? [scope] : []),
                        ...scope.querySelectorAll(
                            '[class*="qwen-markdown-code-header-actions"]'
                        )
                    ];
                    const buttons = headers.flatMap(header =>
                        [...header.querySelectorAll(buttonSelector)]
                    );
                    if (buttons.length) copyButtonState = 'not-visible';
                    const visibleButton = buttons.find(button => {{
                        const style = getComputedStyle(button);
                        const rect = button.getBoundingClientRect();
                        const inViewport = rect.bottom > 0
                            && rect.right > 0
                            && rect.top < window.innerHeight
                            && rect.left < window.innerWidth;
                        return button.getClientRects().length > 0
                            && style.visibility !== 'hidden'
                            && style.display !== 'none'
                            && style.pointerEvents !== 'none'
                            && Number(style.opacity) > 0
                            && rect.width > 0
                            && rect.height > 0
                            && inViewport
                            && !button.disabled
                            && button.getAttribute('aria-disabled') !== 'true';
                    }});
                    if (visibleButton) {{
                        const rect = visibleButton.getBoundingClientRect();
                        if (rect.width && rect.height) {{
                            copyButton = {{
                                x: rect.left + rect.width / 2,
                                y: rect.top + rect.height / 2
                            }};
                            copyButtonState = 'ready';
                        }}
                        break;
                    }}
                    if (scope === last) break;
                    scope = scope.parentElement;
                }}
                const editor = jsonBlock.querySelector(
                    '[class*="view-lines"][class*="monaco-mouse-cursor-text"]'
                );
                const visibleLines = editor
                    ? [...editor.querySelectorAll('.view-line[data-line-number]')]
                    : [];
                jsonPreview = visibleLines.map(line =>
                    `${{line.getAttribute('data-line-number')}}:${{
                        line.innerText || line.textContent || ''
                    }}`
                ).join('\\n');
            }} else {{
                text = last ? (last.innerText || '').trim() : '';
            }}
            return {{
                count: messageRoots.length,
                text,
                jsonBlock: jsonBlocks.length > 0,
                copyButton,
                copyButtonState,
                jsonPreview,
                {generating}
            }};
        }})()"""

    @classmethod
    async def _copy_json_from_clipboard(
        cls, session: CDPSession, button: dict
    ) -> tuple[str, bool]:
        _log(
            "[Qwen2] JSON Copy: clicking Qwen's Copy button via CDP "
            f"at ({button['x']:.0f}, {button['y']:.0f})"
        )
        await session.click(round(button["x"]), round(button["y"]))
        _log("[Qwen2] JSON Copy: CDP click sent; reading clipboard")
        await asyncio.sleep(0.1)
        try:
            copied = await session.evaluate_js("navigator.clipboard.readText()")
        except Exception as error:
            _log(
                "[Qwen2] JSON Copy: clipboard read failed "
                f"({type(error).__name__}: {error})"
            )
            raise RuntimeError(
                "Qwen2: could not read the JSON copied by Qwen; "
                "allow clipboard access for chat.qwen.ai and retry."
            ) from error
        if not isinstance(copied, str):
            _log(
                "[Qwen2] JSON Copy: clipboard read returned no string "
                f"(type={type(copied).__name__})"
            )
            raise RuntimeError("Qwen2: Qwen's Copy button returned no text")
        copied = copied.strip()
        try:
            json.loads(copied)
        except json.JSONDecodeError:
            _log(
                "[Qwen2] JSON Copy: clipboard read succeeded "
                f"(characters={len(copied)}, valid_json=no)"
            )
            return copied, False
        _log(
            "[Qwen2] JSON Copy: clipboard read succeeded "
            f"(characters={len(copied)}, valid_json=yes)"
        )
        return copied, True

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
        json_incomplete = False
        json_block_reported = False
        copy_button_missing_reported = False
        copy_button_detected_reported = False
        previous_clipboard_status = None
        previous_json_preview = None
        json_preview_stable_since = None
        previous_json_wait_status = None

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
                _log("[Qwen2] Browser connection lost; reconnecting to the current chat.")
                async with cls._browser_session(proxy) as recovered_session:
                    try:
                        recovered_url = await recovered_session.evaluate_js(
                            "location.href"
                        )
                        if not (
                            isinstance(recovered_url, str)
                            and recovered_url.startswith(f"{cls.url}/")
                        ):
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
            json_block = state.get("jsonBlock", False)
            if json_block:
                if not json_block_reported:
                    _log("[Qwen2] JSON Copy: Qwen JSON code block detected")
                    json_block_reported = True
                preview = state.get("jsonPreview", "")
                generation_active = bool(state.get("generating"))
                wait_status = (
                    "generating" if generation_active else "generation-ended",
                    len(preview),
                    state.get("copyButtonState", "unknown"),
                )
                if wait_status != previous_json_wait_status:
                    previous_json_wait_status = wait_status
                    _log(
                        "[Qwen2] JSON Copy: waiting status "
                        f"generation={wait_status[0]}, "
                        f"monaco_visible_chars={wait_status[1]}, "
                        f"copy_button={wait_status[2]}"
                    )

                if generation_active:
                    previous_json_preview = preview
                    json_preview_stable_since = None
                else:
                    if preview != previous_json_preview:
                        previous_json_preview = preview
                        json_preview_stable_since = loop.time()
                    elif json_preview_stable_since is None:
                        json_preview_stable_since = loop.time()

                    if (
                        json_preview_stable_since is not None
                        and loop.time() - json_preview_stable_since >= 2
                    ):
                        button = state.get("copyButton")
                        if isinstance(button, dict):
                            if not copy_button_detected_reported:
                                _log(
                                    "[Qwen2] JSON Copy: generation ended and "
                                    "Monaco content is stable; Copy button ready"
                                )
                                copy_button_detected_reported = True
                            text, valid_json = await cls._copy_json_from_clipboard(
                                session, button
                            )
                            clipboard_status = (valid_json, len(text))
                            if clipboard_status != previous_clipboard_status:
                                previous_clipboard_status = clipboard_status
                                _log(
                                    "[Qwen2] JSON Copy: clipboard candidate "
                                    f"characters={len(text)}, "
                                    f"valid_json={'yes' if valid_json else 'no'}"
                                )
                            if not valid_json:
                                raise RuntimeError(
                                    "Qwen2: Copy button returned incomplete or "
                                    "invalid JSON after generation completed"
                                )
                            _log(
                                "[Qwen2] JSON Copy: returning copied JSON to client "
                                f"(characters={len(text)})"
                            )
                            yield text
                            return
                        if not copy_button_missing_reported:
                            _log(
                                "[Qwen2] JSON Copy: generation ended and Monaco "
                                "content is stable, but the Copy button is not "
                                "visible/detectable yet"
                            )
                            copy_button_missing_reported = True
                json_incomplete = True
                is_new_reply = False
            else:
                json_incomplete = False
                previous_json_preview = None
                json_preview_stable_since = None
                previous_json_wait_status = None
                copy_button_missing_reported = False
                is_new_reply = (
                    state.get("count", 0) > baseline.get("count", 0)
                    or (text and text != baseline.get("text", ""))
                )
            if is_new_reply and text:
                reply = text

            if state.get("generating"):
                saw_generating = True
            if json_incomplete:
                stable_since = None
            elif is_new_reply and text:
                if text != previous_text or stable_since is None:
                    stable_since = loop.time()
                quiet_period = (
                    3 if state.get("generating")
                    else (2 if saw_generating else 8)
                )
                if loop.time() - stable_since >= quiet_period:
                    yield text
                    return

            previous_text = text
            if loop.time() >= response_deadline:
                if json_incomplete:
                    _log(
                        "[Qwen2] JSON Copy: timed out before valid JSON was "
                        "available from the clipboard"
                    )
                    raise TimeoutError(
                        "Qwen2: could not read complete JSON from Qwen's Copy button"
                    )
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

        reply = ""
        async with cls._browser_session(proxy) as session:
            temporary_chat_active = False
            try:
                temporary_url = await cls._enter_temporary_chat(session)
                temporary_chat_active = True
                conversation.page_url = temporary_url
                loop = asyncio.get_running_loop()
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
                    if (
                        current.scheme != "https"
                        or current.hostname != "chat.qwen.ai"
                        or current.port not in (None, 443)
                    ):
                        raise RuntimeError(
                            "Qwen2: navigation left the Qwen chat site: "
                            f"{page_state['url']}"
                        )
                    if (
                        page_state["documentReady"]
                        and page_state["composerReady"]
                        and page_state["temporaryChat"]
                    ):
                        ready_checks += 1
                        if ready_checks >= 2:
                            _log(
                                "[Qwen2] Temporary chat page and prompt composer "
                                f"are ready: url={page_state['url']}"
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
                                "[Qwen2] Page loaded, waiting for the prompt "
                                f"composer: url={page_state['url']}"
                            )
                            reported_composer_wait = True
                    if loop.time() >= ready_deadline:
                        raise TimeoutError(
                            "Qwen2: temporary chat page or prompt composer "
                            "did not finish loading"
                        )
                    await asyncio.sleep(0.4)

                baseline = await session.evaluate_js(
                    cls._assistant_state_expression(prompt)
                )
                _log(
                    f"[Qwen2] Entering prompt in the detected composer "
                    f"(length={len(prompt)})"
                )
                await cls._enter_prompt(session, prompt)
                _log("[Qwen2] Prompt entered and verified; looking for the send button")
                send_deadline = loop.time() + cls.browser_wait_timeout
                reported_send_wait = False
                while True:
                    await cls._close_auth_layout(session)
                    sent = await session.evaluate_js(
                        cls._send_button_expression(prompt)
                    )
                    if isinstance(sent, dict):
                        _log(
                            "[Qwen2] Send button found; clicking it through the page "
                            f"at ({sent['x']:.0f}, {sent['y']:.0f})"
                        )
                        sent_url = urlparse(sent["url"])
                        if (
                            sent_url.scheme == "https"
                            and sent_url.hostname == "chat.qwen.ai"
                        ):
                            conversation.page_url = sent["url"]
                        _log("[Qwen2] Send button clicked")
                        break
                    if not reported_send_wait:
                        _log(
                            "[Qwen2] Prompt is present; waiting for an enabled, "
                            "visible send button"
                        )
                        reported_send_wait = True
                    if loop.time() >= send_deadline:
                        _log(
                            "[Qwen2] Prompt was entered but no usable send button "
                            f"appeared within {cls.browser_wait_timeout}s"
                        )
                        _log(
                            "[Qwen2] No usable send button appeared; trying Enter "
                            "before retrying button detection"
                        )
                        break
                    await asyncio.sleep(0.2)

                await cls._retry_send_if_unacknowledged(
                    session, baseline, prompt, initial_click=isinstance(sent, dict)
                )
                yield ProviderInfo(**cls.get_dict(), model=model)

                async for delta in cls._stream_reply(
                    session, conversation, baseline, timeout, proxy, prompt
                ):
                    reply += delta
                    yield delta
            finally:
                if temporary_chat_active:
                    if session.is_alive:
                        await cls._leave_temporary_chat(session)
                    else:
                        async with cls._browser_session(proxy) as cleanup_session:
                            await cls._leave_temporary_chat(cleanup_session)

        if not reply:
            raise RuntimeError("Qwen2: no response received")
        if return_conversation:
            yield conversation
        yield FinishReason("stop")