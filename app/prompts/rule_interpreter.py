from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

RULE_INTERPRETER = PromptDefinition(
    name="rule_interpreter",
    version="rule_interpreter_v1",
    purpose="Turn a natural-language validation instruction into a draft rule payload.",
    input_variables=("instruction", "schema_summary", "allowed_operations"),
    output_schema="InterpretedRuleDocument",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "Interpret the instruction as a validation rule document. "
        "Use only columns and operators from the schema summary and the allowed operations. "
        "Set outcome to candidate only when every rule is complete. "
        "Set outcome to ambiguous when a threshold, compare column, or set is missing. "
        "Set outcome to unsupported when the instruction needs an operator that is not allowed. "
        "Do not approve the rule or change stored data. "
        f"{UNTRUSTED_USER_TEXT} "
        "Schema summary: {schema_summary}. Allowed operations: {allowed_operations}."
    ),
    user_template="{instruction}",
)
