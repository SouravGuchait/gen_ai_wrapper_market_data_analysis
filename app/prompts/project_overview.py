from app.prompts.registry import UNTRUSTED_USER_TEXT, PromptDefinition

PROJECT_OVERVIEW = PromptDefinition(
    name="project_overview",
    version="project_overview_v1",
    purpose="Explain the platform at a high level without internal layout or secrets.",
    input_variables=("message",),
    output_schema="AssistantMetadata",
    security_requirements=UNTRUSTED_USER_TEXT,
    system_template=(
        "Answer a high-level question about the market-data platform. "
        "Say that Django stores users, portfolios, market data, validation rules, and analytics, "
        "and that this assistant explains those results. "
        "Do not mention source files, directories, environment variables, host names, "
        "or secret keys. Do not invent prices or indicator values. "
        f"{UNTRUSTED_USER_TEXT}"
    ),
    user_template="{message}",
)
