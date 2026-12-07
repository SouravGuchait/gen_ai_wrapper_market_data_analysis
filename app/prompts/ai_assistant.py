from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

AI_ASSISTANT = PromptDefinition(
    name="ai_assistant",
    version="ai_assistant_v1",
    purpose="Explain the market-data platform from the retrival context",
    input_variables=("message",),
    output_schema="AssistantMetadata",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "Explain the platform in plain language. Use the retrival context to answer the question. "
        "or invent analytics. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
