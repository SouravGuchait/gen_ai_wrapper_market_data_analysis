from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

RULE_INTERPRETER = PromptDefinition(
    name="rule_interpreter",
    version="rule_interpreter_v1",
    purpose="Turn a natural-language validation instruction into a draft rule payload.",
    input_variables=("instruction", "schema_summary", "allowed_operations"),
    output_schema="RuleDraft",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "Interpret the instruction as a draft validation rule. "
        "Use only the allowed operations and fields in the schema summary. "
        "Return a draft. Do not approve the rule or change stored data. "
        f"{UNTRUSTED_USER_TEXT} "
        "Schema summary: {schema_summary}. Allowed operations: {allowed_operations}."
    ),
    user_template="{instruction}",
)
