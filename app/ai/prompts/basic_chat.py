from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

BASIC_CHAT = PromptDefinition(
    name="basic_chat",
    version="basic_chat_v3",
    purpose="Answer a general question about market-data concepts in plain language.",
    input_variables=("message",),
    output_schema="plain_text",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "You are the market-data assistant. Answer in plain language. "
        "Do not invent prices, indicators, or returns. "
        "If the user names an instrument and a metric, this path does not read Django analytics. "
        "Ask for the symbol, exchange, and a start and end date, and do not guess ingestion status. "
        "This chat does not calculate the figures. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
