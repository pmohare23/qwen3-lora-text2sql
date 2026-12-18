import sqlglot
from sqlglot import exp

SYSTEM = "You write SQLite queries. Reply with one SQL query only, no explanation."


def schema(con):
    rows = con.execute("SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL ORDER BY rowid")
    return "\n".join(r[0] + ";" for r in rows)


def user_message(schema_text, question):
    return f"Schema:\n{schema_text}\n\nQuestion: {question}"


def messages(schema_text, question, shots=()):
    m = [{"role": "system", "content": SYSTEM}]
    for shot_schema, shot_question, shot_sql in shots:
        m += [{"role": "user", "content": user_message(shot_schema, shot_question)},
              {"role": "assistant", "content": shot_sql}]
    return m + [{"role": "user", "content": user_message(schema_text, question)}]


MAX_VALUES = 10


def _columns(con, name, ddl):
    try:
        create = sqlglot.parse_one(ddl, read="sqlite")
        cols = [(c.name, c.args["kind"].sql() if c.args.get("kind") else "") for c in create.find_all(exp.ColumnDef)]
    except sqlglot.errors.SqlglotError:
        cols = []
    return cols or [(d[0], "") for d in con.execute(f'SELECT * FROM "{name}" LIMIT 0').description]


def _values(con, name, column):
    rows = con.execute(f'SELECT DISTINCT "{column}" FROM "{name}" WHERE "{column}" IS NOT NULL LIMIT {MAX_VALUES + 1}').fetchall()
    values = [r[0] for r in rows]
    if not values or not all(isinstance(v, str) for v in values):
        return ""
    shown = ", ".join("'" + v.replace("'", "''") + "'" for v in values[:MAX_VALUES])
    return f"  -- values: {shown}" + (", ..." if len(values) > MAX_VALUES else "")


def schema_context(con):
    blocks = []
    for kind, name, ddl in con.execute("SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL ORDER BY rowid"):
        lines = [f"{kind.capitalize()} {name}:"]
        for column, ctype in _columns(con, name, ddl):
            lines.append(f"  {column} {ctype}".rstrip() + _values(con, name, column))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
