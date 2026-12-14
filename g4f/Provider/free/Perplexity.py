from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import AsyncIterator

from ...typing import AsyncResult, Messages, Cookies
from ...requests import StreamSession, raise_for_status, sse_stream
from ...requests.cdp import CDPSession
from ...cookies import get_cookies, get_cookies_dir
from ...providers.response import (
    FinishReason,
    ProviderInfo,
    JsonConversation,
    JsonRequest,
    JsonResponse,
    Reasoning,
    Sources,
    SuggestedFollowups,
    ImageResponse,
    VariantResponse,
    YouTubeResponse,
    TitleGeneration,
)
from ...providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import get_last_user_message
from ... import debug

# Perplexity API endpoints
PERPLEXITY_URL = "https://www.perplexity.ai"
PERPLEXITY_DOMAIN = ".perplexity.ai"
AUTH_ENDPOINT = f"{PERPLEXITY_URL}/api/auth/session"
QUERY_ENDPOINT = f"{PERPLEXITY_URL}/rest/sse/perplexity_ask"


class _PerplexityHTTP(AsyncGeneratorProvider, ProviderModelMixin):
    """
    Perplexity provider using browser emulation with HAR file support.

    This provider extends the base Perplexity implementation with HAR file support
    for easier authentication management. It uses curl_cffi's Chrome impersonation
    for realistic browser-like requests.
    """

    label = "Perplexity"
    url = PERPLEXITY_URL
    cookie_domain = PERPLEXITY_DOMAIN
    working = True
    active_by_default = True

    default_model = "auto"
    models = [
        default_model,
        "turbo",
        "gpt41",
        "gpt5",
        "gpt5_thinking",
        "o3",
        "o3pro",
        "claude2",
        "claude37sonnetthinking",
        "claude40opus",
        "claude40opusthinking",
        "claude41opusthinking",
        "claude45sonnet",
        "claude45sonnetthinking",
        "experimental",
        "grok",
        "grok4",
        "gemini2flash",
        "pplx_pro",
        "pplx_pro_upgraded",
        "pplx_alpha",
        "pplx_beta",
        "comet_max_assistant",
        "o3_research",
        "o3pro_research",
        "claude40sonnet_research",
        "claude40sonnetthinking_research",
        "claude40opus_research",
        "claude40opusthinking_research",
        "o3_labs",
        "o3pro_labs",
        "claude40sonnetthinking_labs",
        "claude40opusthinking_labs",
        "o4mini",
        "o1",
        "gpt4o",
        "gpt45",
        "gpt4",
        "o3mini",
        "claude35haiku",
        "llama_x_large",
        "mistral",
        "claude3opus",
        "gemini",
        "pplx_reasoning",
        "r1",
    ]
    fallback_models = ["perplexity", "pplx_pro"]
    model_aliases = {
        "gpt-5": "gpt5",
        "gpt-5-thinking": "gpt5_thinking",
        "r1-1776": "r1",
    }

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        cookies: Cookies = None,
        proxy: str = None,
        conversation: JsonConversation = None,
        prompt: str = None,
        **kwargs,
    ) -> AsyncResult:
        """
        Create async generator for Perplexity requests with HAR file support.

        Authentication priority:
        1. HAR file cookies (har_and_cookies/perplexity*.har)
        2. Cookie jar from get_cookies()
        """
        if not model:
            model = cls.default_model

        # Try to get cookies from HAR file first
        if cookies is None:
            cookies = get_cookies(cls.cookie_domain, False)
            if cookies:
                debug.log(f"Perplexity: Using {len(cookies)} cookies from cookie jar")

        # Initialize conversation if needed
        if conversation is None:
            conversation = JsonConversation(
                frontend_uid=str(uuid.uuid4()),
                frontend_context_uuid=str(uuid.uuid4()),
                visitor_id=str(uuid.uuid4()),
                user_id=None,
                thread_url_slug=None,  # For conversation continuity via Referer header
            )

        request_id = str(uuid.uuid4())

        # Set referer based on thread_url_slug for conversation continuity
        referer = f"{cls.url}/"
        if hasattr(conversation, "thread_url_slug") and conversation.thread_url_slug:
            referer = f"{cls.url}/search/{conversation.thread_url_slug}"
            # debug.log(f"Perplexity: Using conversation referer: {referer}")

        headers = {
            "accept": "text/event-stream",
            "accept-language": "en-US,en;q=0.9",
            "content-type": "application/json",
            "origin": cls.url,
            "referer": referer,
            "user-agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36",
            "x-perplexity-request-reason": "perplexity-query-state-provider",
            "x-request-id": request_id,
        }

        # Extract query from messages
        for message in reversed(messages):
            if message["role"] == "user":
                prompt = message["content"]
                if isinstance(prompt, list):
                    prompt = (
                        "\n".join([item.get("text", "") for item in prompt])
                        if prompt
                        else ""
                    )
                break

        # Use StreamSession with Chrome impersonation
        async with StreamSession(
            headers=headers, cookies=cookies, proxy=proxy, impersonate="chrome"
        ) as session:
            # Get user info if needed
            if conversation.user_id is None:
                try:
                    async with session.get(f"{cls.url}/api/auth/session") as response:
                        await raise_for_status(response)
                        user = await response.json()
                        conversation.user_id = user.get("user", {}).get("id")
                        debug.log(f"Perplexity: User ID: {conversation.user_id}")
                except Exception as e:
                    debug.error(f"Perplexity: Failed to get user info: {e}")

            yield conversation

            # Determine model
            if model == "auto" or model == "perplexity":
                model = "pplx_pro" if conversation.user_id else "turbo"

            yield ProviderInfo(**cls.get_dict(), model=model)

            if model in cls.model_aliases:
                model = cls.model_aliases[model]

            # Check if this is a followup request
            is_followup = (
                hasattr(conversation, "last_backend_uuid")
                and conversation.last_backend_uuid
            )

            if is_followup:
                debug.log(
                    f"Perplexity: followup with last_backend_uuid="
                    f"{conversation.last_backend_uuid}, "
                    f"read_write_token="
                    f"{getattr(conversation, 'read_write_token', None)}"
                )
                conversation.frontend_uid = str(uuid.uuid4())

            if not is_followup:
                data = {
                    "params": {
                        "attachments": [],
                        "language": "en-US",
                        "timezone": "America/Los_Angeles",
                        "search_focus": "internet",
                        "sources": ["web"],
                        "search_recency_filter": None,
                        "frontend_uuid": conversation.frontend_uid,
                        "mode": "copilot",
                        "model_preference": model,
                        "is_related_query": False,
                        "is_sponsored": False,
                        "frontend_context_uuid": conversation.frontend_context_uuid,
                        "prompt_source": "user",
                        "query_source": "home",
                        "is_incognito": False,
                        "time_from_first_type": 18361,
                        "local_search_enabled": False,
                        "use_schematized_api": True,
                        "send_back_text_in_streaming_api": False,
                        "supported_block_use_cases": [
                            "answer_modes",
                            "media_items",
                            "knowledge_cards",
                            "inline_entity_cards",
                            "place_widgets",
                            "finance_widgets",
                            "prediction_market_widgets",
                            "sports_widgets",
                            "flight_status_widgets",
                            "news_widgets",
                            "shopping_widgets",
                            "jobs_widgets",
                            "search_result_widgets",
                            "inline_images",
                            "inline_assets",
                            "placeholder_cards",
                            "diff_blocks",
                            "inline_knowledge_cards",
                            "entity_group_v2",
                            "refinement_filters",
                            "canvas_mode",
                            "maps_preview",
                            "answer_tabs",
                            "price_comparison_widgets",
                            "preserve_latex",
                            "generic_onboarding_widgets",
                            "in_context_suggestions",
                            "inline_claims",
                        ],
                        "client_coordinates": None,
                        "mentions": [],
                        "dsl_query": prompt,
                        "skip_search_enabled": True,
                        "is_nav_suggestions_disabled": False,
                        "source": "default",
                        "always_search_override": False,
                        "override_no_search": False,
                        "should_ask_for_mcp_tool_confirmation": True,
                        "browser_agent_allow_once_from_toggle": False,
                        "force_enable_browser_agent": False,
                        "supported_features": [
                            "browser_agent_permission_banner_v1.1"
                        ],
                        "version": "2.18",
                    },
                    "query_str": prompt,
                }
            else:
                data = {
                    "params": {
                        "last_backend_uuid": getattr(
                            conversation, "last_backend_uuid", None
                        ),
                        "read_write_token": getattr(
                            conversation, "read_write_token", None
                        ),
                        "attachments": [],
                        "language": "en-US",
                        "timezone": "America/Los_Angeles",
                        "search_focus": "internet",
                        "sources": ["web"],
                        "search_recency_filter": None,
                        "frontend_uuid": conversation.frontend_uid,
                        "mode": "copilot",
                        "model_preference": model,
                        "is_related_query": False,
                        "is_sponsored": False,
                        "prompt_source": "user",
                        "query_source": "followup",
                        "followup_source": "link",
                        "is_incognito": False,
                        "time_from_first_type": 8758,
                        "local_search_enabled": False,
                        "use_schematized_api": True,
                        "send_back_text_in_streaming_api": False,
                        "supported_block_use_cases": [
                            "answer_modes",
                            "media_items",
                            "knowledge_cards",
                            "inline_entity_cards",
                            "place_widgets",
                            "finance_widgets",
                            "prediction_market_widgets",
                            "sports_widgets",
                            "flight_status_widgets",
                            "news_widgets",
                            "shopping_widgets",
                            "jobs_widgets",
                            "search_result_widgets",
                            "inline_images",
                            "inline_assets",
                            "placeholder_cards",
                            "diff_blocks",
                            "inline_knowledge_cards",
                            "entity_group_v2",
                            "refinement_filters",
                            "canvas_mode",
                            "maps_preview",
                            "answer_tabs",
                            "price_comparison_widgets",
                            "preserve_latex",
                            "generic_onboarding_widgets",
                            "in_context_suggestions",
                            "inline_claims",
                        ],
                        "client_coordinates": None,
                        "mentions": [],
                        "dsl_query": prompt,
                        "skip_search_enabled": True,
                        "is_nav_suggestions_disabled": False,
                        "source": "default",
                        "always_search_override": False,
                        "override_no_search": False,
                        "should_ask_for_mcp_tool_confirmation": True,
                        "force_enable_browser_agent": False,
                        "supported_features": [
                            "browser_agent_permission_banner_v1.1"
                        ],
                        "version": "2.18",
                    },
                    "query_str": prompt,
                }

            yield JsonRequest.from_dict(data)

            async with session.post(QUERY_ENDPOINT, json=data) as response:
                await raise_for_status(response)

                full_response = ""
                full_reasoning = ""
                sources = []

                async for json_data in sse_stream(response):
                    yield JsonResponse.from_dict(json_data)

                    if "backend_uuid" in json_data:
                        conversation.last_backend_uuid = json_data["backend_uuid"]

                    if "read_write_token" in json_data and not hasattr(
                        conversation, "read_write_token"
                    ):
                        conversation.read_write_token = json_data["read_write_token"]

                    if "thread_url_slug" in json_data and (
                        not hasattr(conversation, "thread_url_slug")
                        or not conversation.thread_url_slug
                    ):
                        conversation.thread_url_slug = json_data.get("thread_url_slug")

                    if "thread_title" in json_data:
                        conversation.thread_title = json_data["thread_title"]
                        yield TitleGeneration(json_data["thread_title"])

                    for block in json_data.get("blocks", []):
                        if block.get("intended_usage") == "sources_answer_mode":
                            sources = block.get("sources_mode_block", {}).get(
                                "web_results", []
                            )
                            continue

                        if block.get("intended_usage") == "media_items":
                            yield VariantResponse(
                                "".join(
                                    [
                                        chunk.to_string()
                                        if hasattr(chunk, "to_string")
                                        else str(chunk)
                                        for chunk in [
                                            ImageResponse(
                                                item.get("url"),
                                                item.get("name"),
                                                {
                                                    "height": item.get("image_height"),
                                                    "width": item.get("image_width"),
                                                    **item,
                                                },
                                            )
                                            if item.get("medium") == "image"
                                            else YouTubeResponse(
                                                item.get("url").split("=").pop()
                                            )
                                            for item in block.get(
                                                "media_block", {}
                                            ).get("media_items", [])
                                        ]
                                    ]
                                )
                            )
                            continue

                        if block.get("intended_usage") == "ask_text":
                            chunk = "".join(
                                block.get("markdown_block", {}).get("chunks", [])
                            )
                            if (
                                chunk
                                and (
                                    not full_response
                                    or not full_response.endswith(chunk)
                                )
                                and not full_reasoning.startswith(chunk)
                            ):
                                if not full_response or not chunk.startswith(
                                    full_response
                                ):
                                    full_response += chunk
                                    yield chunk

                        for patch in block.get("diff_block", {}).get("patches", []):
                            if patch.get("path") == "/progress":
                                continue

                            value = patch.get("value", "")

                            if isinstance(value, dict) and "chunks" in value:
                                value = "".join(value.get("chunks", []))

                            if patch.get("path").startswith("/goals"):
                                if isinstance(value, str):
                                    if value.startswith(full_reasoning):
                                        value = value[len(full_reasoning) :]
                                    if value:
                                        yield Reasoning(value)
                                        full_reasoning += value
                                else:
                                    yield Reasoning(status="")
                                continue

                            if block.get("diff_block", {}).get("field") != "markdown_block":
                                continue

                            value = (
                                value.get("answer", "")
                                if isinstance(value, dict)
                                else value
                            )

                            if value and isinstance(value, str):
                                if full_response and full_response.startswith(value):
                                    pass
                                elif full_response and full_response.endswith(value):
                                    pass
                                elif full_response and value.startswith(full_response):
                                    pass
                                else:
                                    full_response += value
                                    yield value

                    if "related_query_items" in json_data:
                        followups = [
                            item.get("text", "")
                            for item in json_data["related_query_items"]
                        ]
                        yield SuggestedFollowups(followups)

                if sources:
                    yield Sources(
                        [
                            {
                                "name": f"Perplexity - {conversation.thread_title}",
                                "url": f"{cls.url}/search/{conversation.thread_url_slug}",
                            }
                        ]
                        if hasattr(conversation, "thread_title")
                        and hasattr(conversation, "thread_url_slug")
                        else []
                        + sources
                    )
                yield conversation


class Perplexity(_PerplexityHTTP):
    """Perplexity provider driven through its signed-in browser UI."""

    supports_system_message = False
    supports_message_history = True
    browser_profile_dir = os.environ.get(
        "G4F_PERPLEXITY_PROFILE_DIR",
        str(Path.home() / ".config" / "g4f-perplexity"),
    )

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        proxy: str = None,
        timeout: int = 300,
        conversation: JsonConversation = None,
        return_conversation: bool = True,
        **kwargs,
    ) -> AsyncResult:
        prompt = get_last_user_message(messages)
        if not prompt:
            raise ValueError("Perplexity: a user message is required")

        if conversation is None:
            conversation = JsonConversation(
                frontend_uid=str(uuid.uuid4()),
                frontend_context_uuid=str(uuid.uuid4()),
                visitor_id=str(uuid.uuid4()),
                user_id=None,
                thread_url_slug=None,
            )
        if not hasattr(conversation, "thread_url_slug"):
            conversation.thread_url_slug = None

        model = model or cls.default_model
        url = (
            f"{cls.url}/search/{conversation.thread_url_slug}"
            if conversation.thread_url_slug
            else f"{cls.url}/"
        )

        async with CDPSession(
            proxy=proxy,
            headless=False,
            user_data_dir=cls.browser_profile_dir,
        ) as session:
            await session.navigate(url)

            for _ in range(120):
                incognito_state = await session.evaluate_js("""
                    (() => {
                        const visible = selector =>
                            [...document.querySelectorAll(selector)].some(button =>
                                button.getClientRects().length > 0
                            );
                        if (visible('button[aria-label="Exit incognito"]')) {
                            return "enabled";
                        }
                        if (visible('button[aria-label="Use incognito: create anonymous sessions that aren\\'t saved to your history and expire after 24 hours"]')) {
                            return "available";
                        }
                        return null;
                    })()
                """)

                if incognito_state == "enabled":
                    break

                if incognito_state == "available":
                    clicked = await session.evaluate_js("""
                        (() => {
                            const button = [...document.querySelectorAll(
                                'button[aria-label="Use incognito: create anonymous sessions that aren\\'t saved to your history and expire after 24 hours"]'
                            )].find(item => item.getClientRects().length > 0);
                            if (!button) return false;
                            button.click();
                            return true;
                        })()
                    """)
                    if not clicked:
                        raise RuntimeError(
                            "Perplexity: incognito button could not be clicked"
                        )

                    for _ in range(60):
                        if await session.evaluate_js("""
                            [...document.querySelectorAll(
                                'button[aria-label="Exit incognito"]'
                            )].some(button => button.getClientRects().length > 0)
                        """):
                            break
                        await asyncio.sleep(0.5)
                    else:
                        raise RuntimeError(
                            "Perplexity: incognito mode did not become active"
                        )
                    break

                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("Perplexity: incognito button did not appear")

            for _ in range(120):
                if await session.evaluate_js("""
                    (() => {
                        const selectors = [
                            'textarea',
                            '[contenteditable="true"]',
                            '[role="textbox"]'
                        ];
                        return selectors.some(selector =>
                            [...document.querySelectorAll(selector)].some(element =>
                                element.getClientRects().length > 0
                            )
                        );
                    })()
                """):
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError(
                    "Perplexity: composer did not appear. Sign in through the "
                    "opened browser and retry."
                )

            baseline = await session.evaluate_js("""
                (() => {
                    const nodes = document.querySelectorAll(
                        'main .prose, [data-testid*="answer"]'
                    );
                    return [...nodes]
                        .map(node => node.innerText.trim())
                        .filter(Boolean)
                        .pop() || "";
                })()
            """)

            filled = await session.evaluate_js(f"""
                (() => {{
                    const selectors = [
                        'textarea',
                        '[contenteditable="true"]',
                        '[role="textbox"]'
                    ];
                    const editor = selectors
                        .flatMap(selector => [...document.querySelectorAll(selector)])
                        .find(element => element.getClientRects().length > 0);
                    if (!editor) return false;

                    editor.focus();
                    if (
                        editor instanceof HTMLTextAreaElement ||
                        editor instanceof HTMLInputElement
                    ) {{
                        const prototype = editor instanceof HTMLTextAreaElement
                            ? HTMLTextAreaElement.prototype
                            : HTMLInputElement.prototype;
                        Object.getOwnPropertyDescriptor(prototype, "value").set.call(
                            editor, {json.dumps(prompt)}
                        );
                        editor.dispatchEvent(new Event("input", {{ bubbles: true }}));
                    }} else {{
                        document.execCommand("selectAll", false, null);
                        document.execCommand(
                            "insertText", false, {json.dumps(prompt)}
                        );
                    }}

                    const value = editor instanceof HTMLTextAreaElement || editor instanceof HTMLInputElement
                        ? editor.value
                        : editor.innerText;

                    const normalize = text =>
                        text.replace(/\\u00a0/g, " ").replace(/\\s+/g, " ").trim();
                    return normalize(value) === normalize({json.dumps(prompt)});
                }})()
            """)
            # if not filled:
            #     raise RuntimeError(
            #         "Perplexity: composer content did not match the prompt"
            #     )

            if not await session.evaluate_js("""
                (() => {
                    const editors = document.querySelectorAll(
                        'textarea, [contenteditable="true"], [role="textbox"]'
                    );
                    let editor = null;
                    for (const candidate of editors) {
                        if (candidate.getClientRects().length > 0) {
                            editor = candidate;
                            break;
                        }
                    }
                    if (!editor) return false;

                    const buttons = document.querySelectorAll("button");
                    for (const candidate of buttons) {
                        if (
                            candidate.getClientRects().length === 0 ||
                            candidate.disabled ||
                            candidate.getAttribute("aria-disabled") === "true"
                        ) {
                            continue;
                        }

                        const label = (
                            candidate.getAttribute("aria-label") || ""
                        ).toLowerCase();
                        const testId = (
                            candidate.getAttribute("data-testid") || ""
                        ).toLowerCase();

                        if (
                            candidate.type === "submit" ||
                            label.includes("send") ||
                            label.includes("submit") ||
                            testId.includes("submit")
                        ) {
                            candidate.click();
                            return true;
                        }
                    }
                    return false;
                })()
            """):
                raise RuntimeError("Perplexity: send button was not found")

            await session.evaluate_js(f"""
                (function() {{
                    window.__g4fPerplexityReply = "";
                    window.__g4fPerplexityDone = false;
                    var lastText = {json.dumps(baseline or "")};
                    var stableSince = 0;
                    var sawStopButton = false;

                    window.__g4fPerplexityPoller = setInterval(function() {{
                        var nodes = document.querySelectorAll(
                            'main .prose, [data-testid*="answer"]'
                        );
                        var text = "";
                        for (var i = 0; i < nodes.length; i++) {{
                            var nodeText = nodes[i].innerText.trim();
                            if (nodeText) text = nodeText;
                        }}

                        var buttons = document.querySelectorAll("button");
                        var generating = false;
                        for (var j = 0; j < buttons.length; j++) {{
                            var label = (
                                buttons[j].getAttribute("aria-label") || ""
                            ).toLowerCase();
                            var testId = (
                                buttons[j].getAttribute("data-testid") || ""
                            ).toLowerCase();

                            if (
                                label.indexOf("stop") !== -1 ||
                                testId.indexOf("stop") !== -1
                            ) {{
                                generating = true;
                                break;
                            }}
                        }}

                        if (generating) {{
                            sawStopButton = true;
                            stableSince = 0;
                        }}

                        if (text && text !== {json.dumps(baseline or "")}) {{
                            window.__g4fPerplexityReply = text;

                            if (text === lastText) {{
                                if (!generating) {{
                                    if (!stableSince) stableSince = Date.now();
                                    var quietPeriod = sawStopButton ? 5000 : 10000;
                                    if (Date.now() - stableSince > quietPeriod) {{
                                        window.__g4fPerplexityDone = true;
                                        clearInterval(
                                            window.__g4fPerplexityPoller
                                        );
                                    }}
                                }}
                            }} else {{
                                lastText = text;
                                stableSince = 0;
                            }}
                        }}
                    }}, 300);
                }})()
            """)

            deadline = (
                asyncio.get_running_loop().time() + max(timeout or 300, 30)
            )
            reply = ""

            while True:
                state = await session.evaluate_js(
                    "({text: window.__g4fPerplexityReply, "
                    "done: window.__g4fPerplexityDone})"
                )
                if state:
                    reply = state.get("text", "")
                    if state.get("done"):
                        break

                if asyncio.get_running_loop().time() > deadline:
                    raise RuntimeError("Perplexity: reply timed out")

                await asyncio.sleep(0.5)

            slug = await session.evaluate_js("""
                (() => {
                    const match = location.pathname.match(
                        /\\/search\\/([^/?#]+)/
                    );
                    return match ? match[1] : null;
                })()
            """)
            if slug:
                conversation.thread_url_slug = slug

        if not reply:
            raise RuntimeError("Perplexity: no reply received")

        yield ProviderInfo(**cls.get_dict(), model=model)
        yield reply

        if return_conversation:
            yield conversation

        yield FinishReason("stop")