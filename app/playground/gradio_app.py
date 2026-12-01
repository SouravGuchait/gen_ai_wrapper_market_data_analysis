import json
import os
from dataclasses import dataclass

import gradio as gr
import httpx

from app.schemas.analytics import AnalyticsEnvelope
from app.schemas.assistant import ChatEnvelope

_CHAT_PATH = "/api/v1/assistant/chat/"
_ANALYTICS_PATH = "/api/v1/assistant/analytics/"
_FIGURE_MARKERS = (
    "sma",
    "ema",
    "macd",
    "return",
    "moving average",
    "bollinger",
    "atr",
    "rsi",
    "stochastic",
    "drawdown",
    "candle",
)


@dataclass(frozen=True)
class PlaygroundReply:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    error: str
    detail: str = ""


async def post_chat(
    api_base_url: str,
    token: str,
    message: str,
    client: httpx.AsyncClient,
) -> PlaygroundReply:
    cleaned_token = token.strip()
    cleaned_url = api_base_url.strip().rstrip("/")
    if cleaned_token == "":
        return _failed("Authentication required")
    if cleaned_url == "":
        return _failed("Chat API is not configured")
    response = await client.post(
        f"{cleaned_url}{_CHAT_PATH}",
        json={"message": message, "conversation_id": None},
        headers={"Authorization": f"Bearer {cleaned_token}"},
    )
    return _reply(response)


async def post_analytics(
    api_base_url: str,
    token: str,
    message: str,
    client: httpx.AsyncClient,
) -> PlaygroundReply:
    cleaned_token = token.strip()
    cleaned_url = api_base_url.strip().rstrip("/")
    if cleaned_token == "":
        return _failed("Authentication required")
    if cleaned_url == "":
        return _failed("Chat API is not configured")
    response = await client.post(
        f"{cleaned_url}{_ANALYTICS_PATH}",
        json={"message": message, "conversation_id": None},
        headers={"Authorization": f"Bearer {cleaned_token}"},
    )
    return _analytics_reply(response)


def build_interface(api_base_url: str) -> gr.Blocks:
    async def respond(
        message: str,
        history: list[dict[str, str]],
        token: str,
    ) -> tuple[list[dict[str, str]], str, str]:
        async with httpx.AsyncClient(timeout=60) as client:
            if message_uses_analytics(message):
                reply = await post_analytics(api_base_url, token, message, client)
            else:
                reply = await post_chat(api_base_url, token, message, client)
        return _append_turn(history, message, reply)

    async def respond_analytics(
        message: str,
        history: list[dict[str, str]],
        token: str,
    ) -> tuple[list[dict[str, str]], str, str]:
        async with httpx.AsyncClient(timeout=60) as client:
            reply = await post_analytics(api_base_url, token, message, client)
        return _append_turn(history, message, reply)

    def clear_conversation() -> tuple[list[dict[str, str]], str, str]:
        return [], "", ""

    with gr.Blocks(title="Market Data AI playground") as demo:
        gr.Markdown(
            "Local playground. Chat answers general questions. "
            "Analytics calls the read-only Django analytics endpoint."
        )
        token = gr.Textbox(label="Django access token", type="password")
        chatbot = gr.Chatbot(label="Chat")
        message = gr.Textbox(label="Message")
        status = gr.Textbox(label="Provider", interactive=False)
        with gr.Row():
            send = gr.Button("Send")
            analytics = gr.Button("Analytics")
            clear = gr.Button("Clear")
        send.click(respond, inputs=[message, chatbot, token], outputs=[chatbot, status, message])
        analytics.click(
            respond_analytics,
            inputs=[message, chatbot, token],
            outputs=[chatbot, status, message],
        )
        clear.click(clear_conversation, outputs=[chatbot, status, message])
    return demo


def message_uses_analytics(message: str) -> bool:
    lowered = message.lower().strip()
    if not any(marker in lowered for marker in _FIGURE_MARKERS):
        return False
    return not _is_definition(lowered)


def _is_definition(lowered: str) -> bool:
    prefixes = ("what is ", "what's ", "whats ", "define ", "explain ")
    if not lowered.startswith(prefixes):
        return False
    return " of " not in lowered and "last " not in lowered


def main() -> None:
    api_base_url = os.environ.get("GRADIO_API_BASE_URL", "").strip()
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1").strip()
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    if api_base_url == "":
        raise SystemExit("GRADIO_API_BASE_URL is not configured")
    if server_name == "":
        raise SystemExit("GRADIO_SERVER_NAME is not configured")
    demo = build_interface(api_base_url)
    demo.launch(server_name=server_name, server_port=server_port, share=False)


def _reply(response: httpx.Response) -> PlaygroundReply:
    try:
        envelope = ChatEnvelope.model_validate_json(response.content)
    except ValueError:
        return _failed(_failure_text(response, "Chat request failed"))
    if not envelope.success or envelope.data is None:
        message = "Chat request failed"
        if envelope.errors:
            message = envelope.errors[0]
        return _failed(message)
    data = envelope.data
    return PlaygroundReply(
        text=data.response,
        provider=data.provider,
        model=data.model,
        input_tokens=data.input_tokens,
        output_tokens=data.output_tokens,
        total_tokens=data.total_tokens,
        error="",
    )


def _append_turn(
    history: list[dict[str, str]],
    message: str,
    reply: PlaygroundReply,
) -> tuple[list[dict[str, str]], str, str]:
    updated = list(history)
    updated.append({"role": "user", "content": message})
    if reply.error != "":
        updated.append({"role": "assistant", "content": reply.error})
        return updated, reply.error, ""
    detail = reply.detail
    if detail == "":
        detail = (
            f"provider={reply.provider} model={reply.model} "
            f"input_tokens={reply.input_tokens} output_tokens={reply.output_tokens} "
            f"total_tokens={reply.total_tokens}"
        )
    updated.append({"role": "assistant", "content": reply.text})
    return updated, detail, ""


def _analytics_reply(response: httpx.Response) -> PlaygroundReply:
    try:
        envelope = AnalyticsEnvelope.model_validate_json(response.content)
    except ValueError:
        return _failed(_failure_text(response, "Analytics request failed"))
    if not envelope.success or envelope.data is None:
        message = "Analytics request failed"
        if envelope.errors:
            message = envelope.errors[0]
        return _failed(message)
    data = envelope.data
    source_names = ", ".join(source.name for source in data.sources)
    return PlaygroundReply(
        text=data.answer,
        provider="",
        model="",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        error="",
        detail=f"intent={data.intent} status={data.status} sources={source_names}",
    )


def _failure_text(response: httpx.Response, fallback: str) -> str:
    message = fallback
    try:
        payload = json.loads(response.content)
    except ValueError:
        payload = None
    if type(payload) is dict:
        detail = payload.get("detail", "")
        errors = payload.get("errors")
        if type(detail) is str and detail != "":
            message = detail
        elif (
            type(errors) is list and len(errors) > 0 and type(errors[0]) is str and errors[0] != ""
        ):
            message = errors[0]
    return message


def _failed(message: str) -> PlaygroundReply:
    return PlaygroundReply(
        text="",
        provider="",
        model="",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        error=message,
    )


if __name__ == "__main__":
    main()
