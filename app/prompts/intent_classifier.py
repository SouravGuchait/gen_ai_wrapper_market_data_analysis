from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

INTENT_CLASSIFIER = PromptDefinition(
    name="intent_classifier",
    version="intent_classifier_v1",
    purpose="Classify a user question as conceptual, analytics, comparison, or unsupported.",
    input_variables=("message",),
    output_schema="IntentClassification",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        f"Classify the user message. Do not answer with market figures. {UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
