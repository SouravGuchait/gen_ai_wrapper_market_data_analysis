from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

ASSISTANCE_INTENT = PromptDefinition(
    name="assistance_intent",
    version="assistance_intent_v1",
    purpose="Label an assistance question before the workflow chooses a branch.",
    input_variables=("message",),
    output_schema="AssistanceIntent",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "Classify the user message as exactly one of: analytics, comparison, conceptual, "
        "general_technical, documentation, architecture, troubleshooting, validation_rules, "
        "unknown, unsupported. analytics and comparison ask for figures from the account. "
        "conceptual and general_technical ask what a platform idea means. "
        "documentation, architecture, troubleshooting, and validation_rules ask for reference "
        "material. Do not answer the question and do not invent figures. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
