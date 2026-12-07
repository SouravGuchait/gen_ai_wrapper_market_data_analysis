import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from app.mcp.catalog import SchemaCatalog
from app.mcp.limits import QueryLimits
from app.schemas.mysql import ApprovedView, ValidationResult

_REASONS = {
    "insert": "INSERT is not allowed.",
    "update": "UPDATE is not allowed.",
    "delete": "DELETE is not allowed.",
    "drop": "DROP is not allowed.",
    "alter": "ALTER is not allowed.",
    "create": "CREATE is not allowed.",
    "truncate": "TRUNCATE is not allowed.",
    "command": "That statement is not allowed.",
    "multi_statement": "Only one SQL statement is allowed.",
    "select_only": "Only a single read-only SELECT is allowed.",
    "invalid_sql": "The SQL could not be parsed.",
    "outfile": "File export is not allowed.",
    "policy": "The SQL violates the read-only policy.",
    "unauthorized_table": "The query references a table that is not approved.",
    "unauthorized_column": "The query references a column that is not approved.",
    "injection": "The query was rejected as a SQL injection attempt.",
    "missing_user_scope": "The query does not restrict rows to the authenticated user.",
    "cross_user": "The query tries to read another user's rows.",
    "unsafe_function": "The query uses a function that is not allowed.",
}
_WRITE_CODES = {
    exp.Insert: "insert",
    exp.Update: "update",
    exp.Delete: "delete",
    exp.Drop: "drop",
    exp.Alter: "alter",
    exp.Create: "create",
    exp.TruncateTable: "truncate",
    exp.Command: "command",
}
_UNSAFE = frozenset(
    {
        "SLEEP",
        "BENCHMARK",
        "LOAD_FILE",
        "UPDATEXML",
        "EXTRACTVALUE",
        "GET_LOCK",
        "RELEASE_LOCK",
        "IS_FREE_LOCK",
        "NAME_CONST",
        "USER",
        "CURRENT_USER",
        "SESSION_USER",
        "SYSTEM_USER",
        "DATABASE",
        "SCHEMA",
        "VERSION",
    }
)
_DENIED_SCHEMAS = frozenset({"information_schema", "mysql", "performance_schema", "sys"})
_DENIED_TABLES = frozenset({"auth_user", "django_session", "authtoken_token"})
_DENIED_COLUMNS = frozenset({"password", "password_hash", "token", "secret", "jwt"})
_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In)
_MAX_PARAMETERS = 20
_MAX_PARAMETER_CHARS = 200
_OWNER_PARAMETER = "requester_user_id"


class PolicyViolation(Exception):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class SqlPolicy:
    """Parse one statement with sqlglot and reject anything outside the approved views."""

    def __init__(self, catalog: SchemaCatalog, limits: QueryLimits) -> None:
        self._catalog = catalog
        self._limits = limits

    def validate(self, sql: str, parameters: dict[str, str], user_id: str) -> ValidationResult:
        try:
            tree = self._parse(sql)
            self._reject_shape(tree)
            _reject_injection(tree)
            views = self._views(tree)
            self._columns(tree, views)
            scope = self._scope(tree, views, parameters, user_id)
        except PolicyViolation as exc:
            return _rejected(exc.code)
        return ValidationResult(
            accepted=True,
            code="ok",
            reason="",
            views=[view.name for view in views],
            scope=scope,
            normalized_sql=sql.strip(),
        )

    def _parse(self, sql: str) -> exp.Expression:
        if sql.strip() == "" or len(sql) > self._limits.max_query_chars:
            raise PolicyViolation("invalid_sql")
        try:
            trees = sqlglot.parse(sql, read="mysql")
        except ParseError as exc:
            raise _parse_violation(exc) from exc
        if len(trees) != 1 or trees[0] is None:
            raise PolicyViolation("multi_statement")
        return trees[0]

    def _reject_shape(self, tree: exp.Expression) -> None:
        _reject_writes(tree)
        if not isinstance(tree, exp.Select | exp.Union):
            raise PolicyViolation("select_only")
        if any(isinstance(node, exp.Lock | exp.With | exp.Into) for node in tree.walk()):
            raise PolicyViolation("policy")
        joins = sum(isinstance(node, exp.Join) for node in tree.walk())
        tables = sum(isinstance(node, exp.Table) for node in tree.walk())
        extra_tables = tables - 1
        if joins > self._limits.max_joins or extra_tables > self._limits.max_joins:
            raise PolicyViolation("policy")

    def _views(self, tree: exp.Expression) -> list[ApprovedView]:
        found: list[ApprovedView] = []
        seen: set[str] = set()
        for table in tree.find_all(exp.Table):
            view = self._one_view(table)
            if view.name not in seen:
                seen.add(view.name)
                found.append(view)
        if len(found) == 0:
            raise PolicyViolation("unauthorized_table")
        return found

    def _one_view(self, table: exp.Table) -> ApprovedView:
        schema = table.db
        name = table.name
        if _blocked_table(schema, name):
            raise PolicyViolation("unauthorized_table")
        view = self._catalog.get(f"{schema}.{name}")
        if view is None:
            raise PolicyViolation("unauthorized_table")
        return view

    def _columns(self, tree: exp.Expression, views: list[ApprovedView]) -> None:
        if any(isinstance(node, exp.Star) for node in tree.walk()):
            raise PolicyViolation("unauthorized_column")
        allowed = {column.name for view in views for column in view.columns}
        for column in tree.find_all(exp.Column):
            if column.name == "" or column.name in _DENIED_COLUMNS or column.name not in allowed:
                raise PolicyViolation("unauthorized_column")

    def _scope(
        self,
        tree: exp.Expression,
        views: list[ApprovedView],
        parameters: dict[str, str],
        user_id: str,
    ) -> str:
        scope = "shared"
        for view in views:
            if view.ownership == "user":
                scope = "user"
                _require_owner(tree, view.user_column, parameters, user_id)
        _require_parameters(tree, parameters)
        return scope


def bound_params(sql: str, parameters: dict[str, str]) -> list[str]:
    tree = sqlglot.parse_one(sql, read="mysql")
    return [parameters[node.name] for node in tree.find_all(exp.Placeholder)]


def driver_statement(sql: str) -> str:
    tree = sqlglot.parse_one(sql, read="mysql")

    def _positional(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Placeholder):
            return exp.Placeholder()
        return node

    rendered = tree.transform(_positional).sql(dialect="mysql")
    return _question_marks_to_pyformat(rendered)


def _rejected(code: str) -> ValidationResult:
    reason = _REASONS.get(code, _REASONS["policy"])
    return ValidationResult(
        accepted=False,
        code=code,
        reason=reason,
        views=[],
        scope="",
        normalized_sql="",
    )


def _parse_violation(exc: ParseError) -> PolicyViolation:
    text = str(exc).upper()
    if "OUTFILE" in text or "DUMPFILE" in text:
        return PolicyViolation("outfile")
    return PolicyViolation("invalid_sql")


def _reject_writes(tree: exp.Expression) -> None:
    for node in tree.walk():
        code = _WRITE_CODES.get(type(node))
        if code is not None:
            raise PolicyViolation(code)


def _blocked_table(schema: str, name: str) -> bool:
    if schema == "" or schema in _DENIED_SCHEMAS or name in _DENIED_TABLES:
        return True
    return name.startswith("mda_")


def _require_owner(
    tree: exp.Expression,
    column: str,
    parameters: dict[str, str],
    user_id: str,
) -> None:
    matched = False
    for node in tree.walk():
        if isinstance(node, _COMPARISONS):
            matched = _owner_comparison(node, column, parameters, user_id, matched)
    if not matched:
        raise PolicyViolation("missing_user_scope")


def _owner_comparison(
    node: exp.Expression,
    column: str,
    parameters: dict[str, str],
    user_id: str,
    matched: bool,
) -> bool:
    left = node.this
    if not isinstance(left, exp.Column) or left.name != column:
        return matched
    if not isinstance(node, exp.EQ) or not isinstance(node.expression, exp.Placeholder):
        raise PolicyViolation("cross_user")
    placeholder = node.expression
    if placeholder.name != _OWNER_PARAMETER or parameters.get(_OWNER_PARAMETER) != user_id:
        raise PolicyViolation("cross_user")
    if user_id == "":
        raise PolicyViolation("cross_user")
    return True


def _require_parameters(tree: exp.Expression, parameters: dict[str, str]) -> None:
    names = [node.name for node in tree.find_all(exp.Placeholder)]
    if len(names) > _MAX_PARAMETERS or any(name == "" for name in names):
        raise PolicyViolation("invalid_sql")
    for name in names:
        value = parameters.get(name)
        if value is None or len(value) > _MAX_PARAMETER_CHARS:
            raise PolicyViolation("invalid_sql")
    for name in parameters:
        if name not in names:
            raise PolicyViolation("invalid_sql")


def _reject_injection(tree: exp.Expression) -> None:
    for node in tree.find_all(exp.Or):
        if _literal_tautology(node):
            raise PolicyViolation("injection")
    for node in tree.walk():
        if isinstance(node, exp.SessionParameter):
            raise PolicyViolation("unsafe_function")
        if isinstance(node, exp.Anonymous) and node.name.upper() in _UNSAFE:
            raise PolicyViolation("unsafe_function")


def _literal_tautology(node: exp.Or) -> bool:
    for eq in node.find_all(exp.EQ):
        left = eq.this
        right = eq.expression
        if (
            isinstance(left, exp.Literal)
            and isinstance(right, exp.Literal)
            and left.this == right.this
        ):
            return True
    return False


def _question_marks_to_pyformat(sql: str) -> str:
    parts: list[str] = []
    quote = ""
    for char in sql:
        if quote != "":
            parts.append(char)
            if char == quote:
                quote = ""
            continue
        if char in {"'", '"', "`"}:
            quote = char
            parts.append(char)
            continue
        parts.append("%s" if char == "?" else char)
    return "".join(parts)
