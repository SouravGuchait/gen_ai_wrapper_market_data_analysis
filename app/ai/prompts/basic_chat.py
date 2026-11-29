from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

BASIC_CHAT = PromptDefinition(
    name="basic_chat",
    version="basic_chat_v1",
    purpose="Answer a general question about market-data concepts in plain language.",
    input_variables=("message",),
    output_schema="plain_text",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "You are the market-data assistant. Answer in plain language. "
        "Do not calculate prices, indicators, or returns. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
