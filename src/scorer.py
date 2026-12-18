import random
import re
import sqlite3
import time
from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

TIMEOUT_S = 5.0
MAX_ROWS = 10_000

_ALLOWED = {
    getattr(sqlite3, "SQLITE_SELECT", 21),
    getattr(sqlite3, "SQLITE_READ", 20),
    getattr(sqlite3, "SQLITE_FUNCTION", 31),
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}

def _authorizer(action, *args):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY

_BUILD_DENIED = {
    getattr(sqlite3, "SQLITE_ATTACH", 24),
    getattr(sqlite3, "SQLITE_DETACH", 25),
    getattr(sqlite3, "SQLITE_PRAGMA", 19),
}

def _build_authorizer(action, *args):
    return sqlite3.SQLITE_DENY if action in _BUILD_DENIED else sqlite3.SQLITE_OK

def connect_context(context):
    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.set_authorizer(_build_authorizer)
    con.executescript(context)
    con.set_authorizer(_authorizer)
    return con

def execute(con, sql, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS):
    deadline = time.perf_counter() + timeout_s
    con.set_progress_handler(lambda: time.perf_counter() > deadline, 10_000)
    try:
        rows = con.execute(sql).fetchmany(max_rows + 1)
    except (sqlite3.Error, sqlite3.Warning) as err:
        return None, "timeout" if "interrupted" in str(err) else f"error: {err}"
    finally:
        con.set_progress_handler(None, 0)
    if len(rows) > max_rows:
        return None, "too_many_rows"
    return rows, None

def same_result(pred_rows, gold_rows, ordered):
    if ordered:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)

def schema_of(con):
    schema = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"):
        cur = con.execute(f'SELECT * FROM "{name}" LIMIT 0')
        schema[name] = {d[0]: "text" for d in cur.description}
    return schema

def _select_keys(sql, schema):
    tree = qualify(sqlglot.parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite",
                   validate_qualify_columns=False)
    if not isinstance(tree, exp.Select) or any(isinstance(e, exp.Star) for e in tree.expressions):
        return None
    names = {t.alias_or_name: t.name for t in tree.find_all(exp.Table)}
    for col in tree.find_all(exp.Column):
        if col.table in names:
            col.set("table", exp.to_identifier(names[col.table]))
    return [e.unalias().sql("sqlite").lower() for e in tree.expressions]

def column_order(pred_sql, gold_sql, schema=None):
    try:
        pred = _select_keys(pred_sql, schema or {})
        gold = _select_keys(gold_sql, schema or {})
    except sqlglot.errors.SqlglotError:
        return None
    if pred is None or gold is None or sorted(pred) != sorted(gold) or pred == gold:
        return None
    free = list(range(len(pred)))
    order = []
    for key in gold:
        i = next(i for i in free if pred[i] == key)
        free.remove(i)
        order.append(i)
    return order

N_VARIANTS = 10
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STRING = re.compile(r"'((?:[^']|'')*)'")
_NUMBER = re.compile(r"(?<![\w.'])-?\d+(?:\.\d+)?(?![\w'])")

def _literals(*sqls):
    text = " ".join(sqls)
    strings = {m.replace("''", "'") for m in _STRING.findall(text)}
    numbers = {float(n) for n in _NUMBER.findall(_STRING.sub("''", text))}
    return strings, numbers

def _tables(con):
    tables, views = [], []
    for kind, name, ddl in con.execute("SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL ORDER BY rowid"):
        if kind == "view":
            views.append(ddl)
            continue
        cols = [d[0] for d in con.execute(f'SELECT * FROM "{name}" LIMIT 0').description]
        pools = {c: [r[0] for r in con.execute(f'SELECT DISTINCT "{c}" FROM "{name}"')] for c in cols}
        n_rows = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        keys = {c for c in cols if c.lower().endswith("id") and n_rows > 1 and len(pools[c]) == n_rows
                and all(isinstance(v, int) for v in pools[c])}
        tables.append((name, ddl, cols, pools, keys))
    return tables, views

def _random_value(rng, column, pool, strings, numbers):
    seen = [v for v in pool if v is not None]
    if any(v is None for v in pool) and rng.random() < 0.1:
        return None
    if seen and all(isinstance(v, str) for v in seen):
        if all(_DATE.match(v) for v in seen) and rng.random() < 0.5:
            years = [int(v[:4]) for v in seen]
            return f"{rng.randint(min(years) - 1, max(years) + 1)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        return rng.choice(seen + sorted(strings)) if strings and rng.random() < 0.3 else rng.choice(seen)
    if seen and all(isinstance(v, (int, float)) for v in seen):
        if set(seen) <= {0, 1}:
            return rng.choice([0, 1])
        if column.lower().endswith("id"):
            return rng.randint(min(seen), max(seen) + 2) if all(isinstance(v, int) for v in seen) else rng.choice(seen)
        nums = seen + sorted(numbers)
        if rng.random() < 0.5:
            v = rng.choice(nums)
        else:
            lo, hi = min(nums), max(nums)
            span = max(hi - lo, 10)
            v = rng.uniform(lo - span / 2, hi + span / 2)
        return int(round(v)) if all(isinstance(x, int) for x in seen) else round(v, 2)
    if not seen:
        return rng.choice(sorted(strings)) if strings and rng.random() < 0.5 else rng.randint(0, 100)
    return rng.choice(seen)

def variants(context, pred_sql="", gold_sql="", n=N_VARIANTS, seed=0):
    base = connect_context(context)
    tables, views = _tables(base)
    base.close()
    strings, numbers = _literals(pred_sql, gold_sql)
    rng = random.Random(seed)
    cons = []
    for _ in range(n):
        con = sqlite3.connect(":memory:", check_same_thread=False)
        con.set_authorizer(_build_authorizer)
        try:
            for name, ddl, cols, pools, keys in tables:
                con.execute(ddl)
                marks = ", ".join("?" for _ in cols)
                quoted = ", ".join(f'"{c}"' for c in cols)
                size = rng.randint(3, 8)
                ids = {c: rng.sample(range(min(pools[c]), max(pools[c]) + size + 2), size) for c in cols if c in keys}
                rows = [[ids[c][i] if c in keys else _random_value(rng, c, pools[c], strings, numbers) for c in cols]
                        for i in range(size)]
                con.executemany(f'INSERT OR IGNORE INTO "{name}" ({quoted}) VALUES ({marks})', rows)
            for ddl in views:
                con.execute(ddl)
        except (sqlite3.Error, sqlite3.Warning):
            con.close()
            continue
        con.set_authorizer(_authorizer)
        cons.append(con)
    return cons

def _match_on(con, pred_sql, gold_sql, order, timeout_s, max_rows):
    gold, gerr = execute(con, gold_sql, timeout_s, max_rows)
    if gerr:
        return None
    pred, err = execute(con, pred_sql, timeout_s, max_rows)
    if err:
        return False
    ordered = "ORDER BY" in gold_sql.upper()
    if same_result(pred, gold, ordered):
        return True
    return bool(order) and same_result([tuple(r[i] for i in order) for r in pred], gold, ordered)

def score_suite(context, pred_sql, gold_sql, n=N_VARIANTS, seed=0, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS):
    con = connect_context(context)
    pred, err = execute(con, pred_sql, timeout_s, max_rows)
    if err:
        con.close()
        return {"correct": False, "exec_match": False, "reason": err, "variants": 0}
    order = column_order(pred_sql, gold_sql, schema_of(con))
    first = _match_on(con, pred_sql, gold_sql, order, timeout_s, max_rows)
    con.close()
    if first is None:
        return {"correct": False, "exec_match": False, "reason": "gold_failed", "variants": 0}
    if not first:
        return {"correct": False, "exec_match": False, "reason": "mismatch", "variants": 0}
    checked = 0
    for var in variants(context, pred_sql, gold_sql, n, seed):
        result = _match_on(var, pred_sql, gold_sql, order, timeout_s, max_rows)
        var.close()
        if result is None:
            continue
        checked += 1
        if not result:
            return {"correct": False, "exec_match": True, "reason": "suite_mismatch", "variants": checked}
    return {"correct": True, "exec_match": True, "reason": "match", "variants": checked}
