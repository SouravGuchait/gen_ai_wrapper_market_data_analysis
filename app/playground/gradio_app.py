import os
from dataclasses import dataclass

import gradio as gr
import httpx

from app.schemas.assistant import ChatEnvelope

_CHAT_PATH = "/api/v1/assistant/chat/"


@dataclass(frozen=True)
class PlaygroundReply:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    error: str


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


def build_interface(api_base_url: str) -> gr.Blocks:
    async def respond(
        message: str,
        history: list[dict[str, str]],
        token: str,
    ) -> tuple[list[dict[str, str]], str, str]:
        async with httpx.AsyncClient(timeout=60) as client:
            reply = await post_chat(api_base_url, token, message, client)
        updated = list(history)
        updated.append({"role": "user", "content": message})
        if reply.error != "":
            updated.append({"role": "assistant", "content": reply.error})
            return updated, reply.error, ""
        details = (
            f"provider={reply.provider} model={reply.model} "
            f"input_tokens={reply.input_tokens} output_tokens={reply.output_tokens} "
            f"total_tokens={reply.total_tokens}"
        )
        updated.append({"role": "assistant", "content": reply.text})
        return updated, details, ""

    def clear_conversation() -> tuple[list[dict[str, str]], str, str]:
        return [], "", ""

    with gr.Blocks(title="Market Data AI playground") as demo:
        gr.Markdown("Local playground. Messages go to the FastAPI chat endpoint.")
        token = gr.Textbox(label="Django access token", type="password")
        chatbot = gr.Chatbot(label="Chat")
        message = gr.Textbox(label="Message")
        status = gr.Textbox(label="Provider", interactive=False)
        with gr.Row():
            send = gr.Button("Send")
            clear = gr.Button("Clear")
        send.click(respond, inputs=[message, chatbot, token], outputs=[chatbot, status, message])
        clear.click(clear_conversation, outputs=[chatbot, status, message])
    return demo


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
        return _failed("Chat request failed")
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
