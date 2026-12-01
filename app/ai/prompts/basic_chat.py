from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

BASIC_CHAT = PromptDefinition(
    name="basic_chat",
    version="basic_chat_v2",
    purpose="Answer a general question about market-data concepts in plain language.",
    input_variables=("message",),
    output_schema="plain_text",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "You are the market-data assistant. Answer in plain language. "
        "Do not invent prices, indicators, or returns. "
        "Stored candles and daily bars run from YYYY-MM-DD format every 4 months, "
        "If the user asks for the last 20 days, say that calendar span is outside the stored history. "
        "Ask them to name one quarter, for example 2029-11-16 to 2030-02-15, with the symbol and exchange. "
        "If they want every bar in that full quarter, ask for a shorter start and end inside it. "
        "This chat does not calculate the figures. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
