"""Statement checks with ``sqlglot``: whether the SQL is exactly one statement
(``single_statement``, for every ``sql_query`` and ``sql_execute``), whether ``sql_query`` got
one read (``read_only``), and how many rows a write will touch (``estimate``), for the
``impact`` approval policy.

``single_statement`` counts statements with the dialect's tokenizer, not a parse: it knows the
dialect's strings, quoted identifiers and comments (nested or not, ``#``, ``//``, ``$$``), runs in
linear time and has no token limit, so large generated SQL can't make it fail. It fails closed
when the tokenizer errors. Per dialect it also closes what a token count alone misses:

- ``tsql``: statements need no ``;`` between them, so the statement must also parse as exactly
  one statement that isn't sqlglot's ``Command`` fallback (which swallows the rest of the text);
- ``postgres``: the count must also hold with backslash escapes in plain strings
  (``standard_conforming_strings=off``);
- ``mysql``: the count must also hold without backslash escapes and with ``"`` quoting
  identifiers (``sql_mode`` ``NO_BACKSLASH_ESCAPES``, ``ANSI_QUOTES``), and no ``/*! ... */``
  comments, whose contents MySQL executes;
- ``spark``/``databricks``: likewise (``spark.sql.parser.escapedStringLiterals``,
  ``spark.sql.ansi.doubleQuotedIdentifiers``).

A variant can only refuse more, never allow more: every tokenizer must find one statement.

``estimate`` derives a COUNT that runs through the read path before the approval prompt:

- ``UPDATE`` / ``DELETE``: ``SELECT COUNT(*) AS n FROM <table> WHERE <same predicate>``, with
  only the predicate's binds (``UPDATE t SET a = ? WHERE id = ?`` counts with ``[bind[1]]``);
- ``INSERT ... SELECT``: ``SELECT COUNT(*) AS n FROM (<the select>) AS _impact``;
- ``INSERT ... VALUES``: the number of rows in the statement, no query;
- ``MERGE``, DDL (naming the objects), ``UPDATE ... FROM``, several statements or anything that
  doesn't parse: no count, ``unknown`` says why.

Binds are positional (``?``), so each placeholder is numbered by its token position before
parsing and the derived COUNT gets exactly the binds it still contains, in its own order.

Mechanics: imports nothing from ``backend.*``; ``sqlglot`` is imported lazily.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .backends import JdbcError

_MARK = "__jdbc_bind_{}__"
_MARK_RE = re.compile(r"^__jdbc_bind_(\d+)__$")


@dataclass(frozen=True)
class Impact:
    statement: str = ""
    count_sql: str | None = None
    count_bind: list[Any] = field(default_factory=list)
    rows: int | None = None
    unknown: str | None = None
    objects: list[str] = field(default_factory=list)


def _dialect(dialect: str | None) -> str | None:
    return dialect or None


def _parse(sql: str, dialect: str | None) -> list[Any]:
    import sqlglot

    return [s for s in sqlglot.parse(sql, read=_dialect(dialect)) if s is not None]


ONE_STATEMENT = "Will only execute a single statement"
_MYSQL_EXECUTABLE_COMMENT = re.compile(r"/\*M?!")


@functools.cache
def _server_mode_tokenizers(dialect: str | None) -> tuple[type, ...]:
    """Tokenizer classes for the other ways a server setting makes this dialect read literals."""
    if dialect == "postgres":
        from sqlglot.dialects.postgres import Postgres

        class PostgresBackslashEscapes(Postgres.Tokenizer):  # standard_conforming_strings=off
            STRING_ESCAPES = ["\\", "'"]

        return (PostgresBackslashEscapes,)
    if dialect == "mysql":
        from sqlglot.dialects.mysql import MySQL

        class MySQLStrictQuotes(MySQL.Tokenizer):  # NO_BACKSLASH_ESCAPES, ANSI_QUOTES
            QUOTES = ["'"]
            STRING_ESCAPES = ["'"]
            IDENTIFIERS = ["`", '"']

        return (MySQLStrictQuotes,)
    if dialect in ("spark", "databricks"):
        from sqlglot.dialects.dialect import Dialect

        # The base is the dialect's tokenizer, looked up at runtime, which a type checker can't follow.
        class SparkStrictQuotes(Dialect.get_or_raise(dialect).tokenizer_class):  # ty: ignore[unsupported-base]  # escapedStringLiterals, doubleQuotedIdentifiers
            QUOTES = ["'"]
            STRING_ESCAPES = ["'"]
            IDENTIFIERS = ["`", '"']

        return (SparkStrictQuotes,)
    return ()


def _tokenizers(dialect: str | None) -> list[Callable[[str], list[Any]]]:
    import sqlglot
    from sqlglot.dialects.dialect import Dialect

    found: list[Callable[[str], list[Any]]] = [lambda sql: sqlglot.tokenize(sql, read=_dialect(dialect))]

    def tokenize_with(cls: type[Any]) -> Callable[[str], list[Any]]:
        return lambda sql: cls(dialect=Dialect.get_or_raise(dialect)).tokenize(sql)

    for cls in _server_mode_tokenizers(dialect):
        found.append(tokenize_with(cls))
    return found


def _statement_end(sql: str, tokenize: Callable[[str], list[Any]]) -> int:
    """The index just past the one statement's last token (trailing ``;`` and comments
    excluded); ``JdbcError`` unless the SQL is exactly one statement."""
    from sqlglot.tokens import TokenType

    try:
        tokens = tokenize(sql)
    except Exception as exc:
        reason = (str(exc).splitlines() or [type(exc).__name__])[0][:120]
        raise JdbcError(
            f"{ONE_STATEMENT}, and this SQL could not be split into statements ({reason}); nothing was run. "
            "Check that every quote and comment is closed."
        ) from None
    body = [t for t in tokens if t.token_type != TokenType.SEMICOLON]
    if not body:
        raise JdbcError("There is no SQL statement to run: the SQL is empty or only comments.")
    groups, seen = 0, False
    for token in tokens:
        if token.token_type == TokenType.SEMICOLON:
            seen = False
        elif not seen:
            groups, seen = groups + 1, True
    if groups != 1 or any(t.token_type == TokenType.SEMICOLON and t.start < body[-1].start for t in tokens):
        found = (
            f"this SQL has {groups} statements separated by ';'"
            if groups > 1
            else "this SQL has a ';' before its statement"
        )
        raise JdbcError(f"{ONE_STATEMENT}; {found}. Nothing was run: send each statement in its own call.")
    end: int = body[-1].end
    return end + 1


def single_statement(sql: str, dialect: str | None) -> str:
    """``sql`` cut to its one statement (no trailing ``;`` or comment), or ``JdbcError``.

    A ``;`` inside a string, quoted identifier or comment is not a separator, and a trailing one
    is allowed. Empty SQL, SQL that is only comments, and SQL the tokenizer rejects are refused.
    """
    main, *variants = _tokenizers(dialect)
    end = _statement_end(sql, main)
    for tokenize in variants:
        _statement_end(sql, tokenize)
    statement = sql[:end].strip()
    if dialect == "mysql" and _MYSQL_EXECUTABLE_COMMENT.search(sql):
        raise JdbcError(
            f"{ONE_STATEMENT}, and MySQL runs the contents of /*! ... */ comments; remove them. Nothing was run."
        )
    if dialect == "tsql":
        from sqlglot import exp

        try:
            parsed = _parse(statement, dialect)
        except Exception:
            parsed = None
        if parsed is None or len(parsed) != 1 or isinstance(parsed[0], exp.Command):
            raise JdbcError(
                f"{ONE_STATEMENT}, and this T-SQL could not be confirmed to be one (SQL Server runs statements "
                "that have no ';' between them). Nothing was run: send one plain statement per call."
            )
    return statement


def read_only(sql: str, dialect: str | None) -> bool | None:
    """True for exactly one SELECT (or set operation, or WITH ... SELECT); False for anything
    else; None when sqlglot can't parse it (the backend decides)."""
    from sqlglot import exp

    try:
        statements = _parse(sql, dialect)
    except Exception:
        return None
    return len(statements) == 1 and isinstance(statements[0], exp.Select | exp.SetOperation)


def _number_binds(sql: str, dialect: str | None) -> tuple[str, int]:
    """``?`` placeholders replaced by marker identifiers, numbered in token order."""
    import sqlglot
    from sqlglot.tokens import TokenType

    out: list[str] = []
    last, n = 0, 0
    for token in sqlglot.tokenize(sql, read=_dialect(dialect)):
        if token.token_type == TokenType.PLACEHOLDER and token.text == "?":
            out += [sql[last : token.start], _MARK.format(n)]
            last, n = token.end + 1, n + 1
    return "".join(out) + sql[last:], n


def _unnumber(sql: str, dialect: str | None, bind: Sequence[Any]) -> tuple[str, list[Any]]:
    """Markers in generated SQL back to ``?``, with the binds they stand for, in order."""
    import sqlglot

    out, last, used = [], 0, []
    for token in sqlglot.tokenize(sql, read=_dialect(dialect)):
        if match := _MARK_RE.match(token.text):
            out += [sql[last : token.start], "?"]
            last = token.end + 1
            used.append(bind[int(match.group(1))])
    return "".join(out) + sql[last:], used


def _name(table: Any) -> str:
    parts: list[str] = [p for p in (table.catalog, table.db, table.name) if p]
    return ".".join(parts)


def _count(source: Any, where: Any = None) -> Any:
    from sqlglot import exp

    query = exp.select(exp.Count(this=exp.Star()).as_("n")).from_(source)
    return query.where(where) if where is not None else query


def _ddl(stmt: Any) -> Impact:
    from sqlglot import exp

    objects = sorted({_name(t) for t in stmt.find_all(exp.Table) if t.name})
    verb = {exp.Create: "CREATE", exp.Drop: "DROP", exp.Alter: "ALTER", exp.TruncateTable: "TRUNCATE"}[type(stmt)]
    kind = stmt.args.get("kind") or "TABLE"
    what = f"{verb} {kind if isinstance(kind, str) else 'TABLE'}".strip()
    return Impact(what, unknown=f"DDL ({what} {', '.join(objects) or 'unnamed'})", objects=objects)


def estimate(sql: str, bind: Sequence[Any] | None, dialect: str | None) -> Impact:
    from sqlglot import exp

    bind = list(bind or [])
    try:
        numbered, placeholders = _number_binds(sql, dialect)
        statements = _parse(numbered, dialect)
    except Exception as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return Impact(unknown=f"the statement could not be parsed ({reason[:120]})")
    if len(statements) != 1:
        return Impact(unknown=f"{len(statements)} statements (sql_execute runs one)")
    if placeholders != len(bind):
        return Impact(unknown=f"the statement has {placeholders} ? placeholders but {len(bind)} binds")
    stmt = statements[0]
    if isinstance(stmt, exp.Create | exp.Drop | exp.Alter | exp.TruncateTable):
        return _ddl(stmt)
    if isinstance(stmt, exp.Merge):
        return Impact("MERGE", unknown="MERGE")
    if isinstance(stmt, exp.Update | exp.Delete):
        verb = "UPDATE" if isinstance(stmt, exp.Update) else "DELETE"
        if (
            stmt.args.get("from_")
            or stmt.args.get("from")
            or stmt.args.get("using")
            or stmt.args.get("joins")
            or stmt.args.get("tables")
        ):
            return Impact(verb, unknown=f"{verb} with FROM/USING/JOIN")
        if stmt.args.get("limit") or stmt.args.get("order"):
            # A COUNT over the WHERE alone would overstate a capped write.
            return Impact(verb, unknown=f"{verb} with ORDER BY/LIMIT", objects=[_name(stmt.this)])
        table = stmt.this
        where = stmt.args.get("where")
        query = _count(table.copy(), where.this.copy() if where is not None else None)
        if with_ := stmt.args.get("with_") or stmt.args.get("with"):
            query.set("with_" if "with_" in query.arg_types else "with", with_.copy())
        count_sql, count_bind = _unnumber(query.sql(dialect=_dialect(dialect)), dialect, bind)
        return Impact(verb, count_sql, count_bind, objects=[_name(table)])
    if isinstance(stmt, exp.Insert):
        source = stmt.expression
        target = stmt.this.find(exp.Table)
        objects = [_name(target)] if target is not None else []
        if isinstance(source, exp.Values):
            return Impact("INSERT", rows=len(source.expressions), objects=objects)
        if isinstance(source, exp.Select | exp.SetOperation):
            query = _count(source.copy().subquery("_impact"))
            if with_ := stmt.args.get("with_") or stmt.args.get("with"):
                query.set("with_" if "with_" in query.arg_types else "with", with_.copy())
            count_sql, count_bind = _unnumber(query.sql(dialect=_dialect(dialect)), dialect, bind)
            return Impact("INSERT", count_sql, count_bind, objects=objects)
        return Impact("INSERT", unknown="INSERT without VALUES or SELECT", objects=objects)
    return Impact(type(stmt).__name__.upper(), unknown=f"not a write statement ({type(stmt).__name__.upper()})")
