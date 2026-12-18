import sqlite3

import pytest

from scorer import connect_context, execute, score_suite, variants


SALES = """CREATE TABLE sales (id INT, region TEXT, product TEXT, units INT);
INSERT INTO sales VALUES (1, 'North', 'Tea', 4), (2, 'North', 'Coffee', 4), (3, 'South', 'Tea', 4), (4, 'North', 'Juice', 3);"""
GOLD = "SELECT product FROM sales WHERE region = 'North' AND units = 4"


def test_same_sql_is_correct():
    r = score_suite(SALES, GOLD, GOLD)
    assert r["correct"] and r["exec_match"] and r["reason"] == "match"


def test_equivalent_sql_is_correct():
    pred = "SELECT s.product FROM sales AS s WHERE s.units = 4 AND s.region = 'North'"
    assert score_suite(SALES, pred, GOLD)["correct"]


def test_order_ignored_without_order_by():
    assert score_suite(SALES, GOLD + " ORDER BY product DESC", GOLD)["correct"]


def test_order_counts_with_order_by():
    assert not score_suite(SALES, GOLD + " ORDER BY product DESC", GOLD + " ORDER BY product")["correct"]


def test_wrong_sql_is_mismatch():
    r = score_suite(SALES, "SELECT product FROM sales WHERE region = 'North'", GOLD)
    assert r["reason"] == "mismatch" and not r["exec_match"]


def test_duplicates_count():
    assert not score_suite(SALES, "SELECT units FROM sales", "SELECT DISTINCT units FROM sales")["correct"]


def test_broken_sql_is_error():
    r = score_suite(SALES, "SELEC product FROM sales", GOLD)
    assert not r["correct"] and r["reason"].startswith("error")


def test_two_statements_is_error():
    r = score_suite(SALES, GOLD + "; " + GOLD, GOLD)
    assert not r["correct"] and r["reason"].startswith("error")


def test_timeout():
    c = connect_context(SALES)
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    assert execute(c, sql, timeout_s=0.2) == (None, "timeout")


def test_too_many_rows():
    assert execute(connect_context(SALES), "SELECT * FROM sales", max_rows=2) == (None, "too_many_rows")


@pytest.mark.parametrize("sql", [
    "DELETE FROM sales",
    "DROP TABLE sales",
    "INSERT INTO sales VALUES (9, 'X', 'Y', 1)",
    "ATTACH DATABASE 'other.sqlite' AS o",
    "PRAGMA table_info(sales)",
])
def test_non_select_blocked(sql):
    c = connect_context(SALES)
    assert execute(c, sql)[1].startswith("error")
    assert execute(c, "SELECT COUNT(*) FROM sales") == ([(4,)], None)


CONTEXT = "CREATE TABLE Beds (State TEXT, Beds INT); INSERT INTO Beds VALUES ('CA', 100), ('TX', 85);"


def test_context_builds_and_reads():
    c = connect_context(CONTEXT)
    assert execute(c, "SELECT SUM(Beds) FROM Beds") == ([(185,)], None)


def test_context_is_read_only_after_build():
    c = connect_context(CONTEXT)
    assert execute(c, "DELETE FROM Beds")[1].startswith("error")
    assert execute(c, "SELECT COUNT(*) FROM Beds") == ([(2,)], None)


@pytest.mark.parametrize("context", [
    "ATTACH DATABASE 'other.sqlite' AS o;",
    "PRAGMA journal_mode = WAL;",
    "CREATE SCHEMA s;",
])
def test_bad_context_raises(context):
    with pytest.raises(sqlite3.DatabaseError):
        connect_context(context)


HOSP = """CREATE TABLE H (id INT PRIMARY KEY, State TEXT, Beds INT, Staff INT);
INSERT INTO H VALUES (1, 'CA', 100, 100), (2, 'TX', 85, 85);
CREATE VIEW big AS SELECT * FROM H WHERE Beds > 90;"""
HGOLD = "SELECT State, SUM(Beds) FROM H WHERE Beds > 50 AND State <> 'NY' GROUP BY State"


@pytest.mark.parametrize("pred", [
    HGOLD,
    "select h.state, sum(h.beds) from H as h where 50 < h.Beds and h.State != 'NY' group by 1",
    "SELECT State, SUM(Beds) FROM H WHERE NOT (Beds <= 50 OR State = 'NY') GROUP BY State",
    "SELECT SUM(Beds), State FROM H WHERE Beds > 50 AND State <> 'NY' GROUP BY State",
])
def test_suite_equivalent_sql_passes(pred):
    r = score_suite(HOSP, pred, HGOLD)
    assert r["correct"] and r["variants"] > 0


@pytest.mark.parametrize("pred", [
    "SELECT State, SUM(Beds) FROM H WHERE Beds >= 50 AND State <> 'NY' GROUP BY State",
    "SELECT State, SUM(Staff) FROM H WHERE Beds > 50 AND State <> 'NY' GROUP BY State",
    "SELECT State, SUM(Beds) FROM H GROUP BY State",
    "SELECT State, SUM(Beds) FROM H WHERE Beds > 50 GROUP BY State",
])
def test_suite_catches_wrong_sql_with_same_output(pred):
    r = score_suite(HOSP, pred, HGOLD)
    assert r["exec_match"] and r["reason"] == "suite_mismatch"


def test_suite_wrong_output_is_mismatch():
    r = score_suite(HOSP, "SELECT State FROM H", HGOLD)
    assert r == {"correct": False, "exec_match": False, "reason": "mismatch", "variants": 0}


def test_suite_error_and_gold_failed():
    assert score_suite(HOSP, "SELEC 1", HGOLD)["reason"].startswith("error")
    assert score_suite(HOSP, "SELECT 1", "SELEC 1")["reason"] == "gold_failed"


def test_suite_uses_views():
    assert score_suite(HOSP, "SELECT b.State FROM big AS b", "SELECT State FROM big")["correct"]


def test_variants_are_read_only_and_deterministic():
    a = [execute(c, "SELECT * FROM H")[0] for c in variants(HOSP, seed=1)]
    b = [execute(c, "SELECT * FROM H")[0] for c in variants(HOSP, seed=1)]
    assert a == b and len(a) > 0
    c = variants(HOSP)[0]
    assert execute(c, "DELETE FROM H")[1].startswith("error")


def test_variants_insert_query_literals():
    rows = [r for c in variants(HOSP, gold_sql="SELECT 1 FROM H WHERE Beds > 50") for r in execute(c, "SELECT Beds FROM H")[0]]
    assert (50,) in rows


ORDERS = """CREATE TABLE products (id INT, organic BOOLEAN); INSERT INTO products VALUES (1, 1), (2, 0);
CREATE TABLE sales (product_id INT, revenue INT); INSERT INTO sales VALUES (1, 10), (2, 20), (1, 5);"""
JOIN_GOLD = "SELECT SUM(s.revenue) FROM sales s JOIN products p ON s.product_id = p.id WHERE p.organic = 1"


def test_suite_in_subquery_equals_join():
    pred = "SELECT SUM(revenue) FROM sales WHERE product_id IN (SELECT id FROM products WHERE organic = 1)"
    assert score_suite(ORDERS, pred, JOIN_GOLD)["correct"]


NAT = """CREATE TABLE players (nationality TEXT, season INT, points INT);
INSERT INTO players VALUES ('Australia', 2020, 10), ('New Zealand', 2020, 5), ('Fiji', 2020, 7);"""
NAT_GOLD = "SELECT SUM(points) FROM players WHERE (nationality = 'Australia' OR nationality = 'New Zealand') AND season = 2020"


def test_suite_in_list_equals_or_chain():
    pred = "SELECT SUM(points) FROM players WHERE nationality IN ('New Zealand', 'Australia') AND season = 2020"
    assert score_suite(NAT, pred, NAT_GOLD)["correct"]


def test_suite_catches_missing_parentheses():
    pred = "SELECT SUM(points) FROM players WHERE nationality = 'Australia' OR nationality = 'New Zealand' AND season = 2020"
    assert score_suite(NAT, pred, NAT_GOLD)["reason"] == "suite_mismatch"
