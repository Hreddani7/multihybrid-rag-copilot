"""Text-to-SQL with guardrails.

Generation: local Ollama (schema-constrained JSON) when available, otherwise a
deterministic grammar-based generator. Either way the SQL passes the same
validator before execution: single SELECT, allowlisted tables/columns,
forced LIMIT, read-only connection, row cap.
"""
import json, re, sqlite3
from .config import DB_PATH
from .ner import extract_entities
from . import llm

SCHEMA = {
 "sales": {"columns": ["sale_id","sale_date","year","quarter","month","region","product",
                       "channel","revenue_mad","cost_mad","units"],
           "description": "One row per region/product/channel/month. revenue_mad and cost_mad in MAD."},
 "products": {"columns": ["product","category","risk_weight"],
              "description": "Product dimension with regulatory risk weight."},
 "regions": {"columns": ["region","manager","opened_year"],
             "description": "Region dimension."},
}
ALLOWED_TABLES = set(SCHEMA)
ALLOWED_COLUMNS = {c for t in SCHEMA.values() for c in t["columns"]}
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|pragma|"
                       r"replace|truncate|grant|vacuum|reindex)\b", re.I)

def schema_text(tables=None):
    out = []
    for name, t in SCHEMA.items():
        if tables and name not in tables: continue
        out.append(f"TABLE {name} ({', '.join(t['columns'])}) -- {t['description']}")
    return "\n".join(out)

def link_schema(question):
    """Schema linking: only send relevant tables to the LLM."""
    q = question.lower(); tables = ["sales"]
    if "risk weight" in q or "category" in q: tables.append("products")
    if "manager" in q or "opened" in q: tables.append("regions")
    return tables

def validate_sql(sql):
    """Return (ok, cleaned_sql_or_error)."""
    if not sql or not sql.strip(): return False, "empty SQL"
    s = sql.strip().rstrip(";").strip()
    if ";" in s: return False, "multiple statements are not allowed"
    if FORBIDDEN.search(s): return False, "forbidden keyword (read-only SELECT only)"
    if not re.match(r"(?is)^\s*(select|with)\b", s): return False, "only SELECT queries are allowed"
    try:
        import sqlglot
        from sqlglot import exp
        tree = sqlglot.parse_one(s)
        if tree is None or not isinstance(tree, (exp.Select, exp.Union)):
            return False, "parsed statement is not a SELECT"
        tables = {t.name.lower() for t in tree.find_all(exp.Table)}
        bad = tables - ALLOWED_TABLES
        if bad: return False, f"tables not allowlisted: {sorted(bad)}"
        cols = {c.name.lower() for c in tree.find_all(exp.Column)}
        aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
        bad_cols = cols - ALLOWED_COLUMNS - aliases
        if bad_cols: return False, f"columns not allowlisted: {sorted(bad_cols)}"
    except ImportError:
        tables = set(re.findall(r"(?i)\b(?:from|join)\s+([a-z_]+)", s))
        bad = {t.lower() for t in tables} - ALLOWED_TABLES
        if bad: return False, f"tables not allowlisted: {sorted(bad)}"
    if not re.search(r"(?i)\blimit\s+\d+", s):
        s += " LIMIT 100"
    return True, s

def execute_sql(sql, db_path=DB_PATH, max_rows=100):
    ok, cleaned = validate_sql(sql)
    if not ok: raise ValueError(cleaned)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.execute(cleaned)
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchmany(max_rows)]
        return {"columns": cols, "rows": rows, "sql": cleaned}
    finally:
        con.close()

# ---------- deterministic generator (fallback + testable baseline) ----------
def sql_subquestion(question):
    """Hybrid decomposition: entities in the document clause must not leak
    into SQL filters. Keep only the clause carrying the numeric intent."""
    parts = re.split(r",?\s+and\s+(?=(?:how|what|show|total)\b)", question, flags=re.I)
    if len(parts) > 1:
        tail = parts[-1]
        if re.search(r"\b(how much|how many|total|revenue|profit|units|by \w+)\b", tail, re.I):
            return tail
    return question

def generate_sql_deterministic(question):
    question = sql_subquestion(question)
    q = question.lower(); ent = extract_entities(question)
    # --- analytic patterns beyond plain aggregation ---
    years = ent["years"]
    if "growth" in q and len(years) >= 2:
        y1, y2 = min(years), max(years)
        return (f"SELECT 100.0*(SUM(CASE WHEN year={y2} THEN revenue_mad END)"
                f"-SUM(CASE WHEN year={y1} THEN revenue_mad END))"
                f"/SUM(CASE WHEN year={y1} THEN revenue_mad END) AS growth_pct FROM sales")
    if "share" in q and ent["regions"]:
        y = years[0] if years else 2025
        return (f"SELECT 100.0*SUM(CASE WHEN region='{ent['regions'][0]}' THEN revenue_mad END)"
                f"/SUM(revenue_mad) AS share_pct FROM sales WHERE year={y}")
    if "risk weight" in q:
        y = years[0] if years else 2025
        return (f"SELECT SUM(s.revenue_mad*p.risk_weight) AS weighted_revenue "
                f"FROM sales s JOIN products p ON s.product=p.product WHERE s.year={y}")
    if "margin" in q: metric, alias = "SUM(revenue_mad-cost_mad)/SUM(revenue_mad)", "margin"
    elif "profit" in q: metric, alias = "SUM(revenue_mad-cost_mad)", "total_profit"
    elif "units" in q and "average" in q: metric, alias = "AVG(units)", "average_units"
    elif "units" in q: metric, alias = "SUM(units)", "total_units"
    elif "average" in q: metric, alias = "AVG(revenue_mad)", "average_revenue"
    elif "how many sales" in q or "number of sales" in q or "sales were recorded" in q:
        metric, alias = "COUNT(*)", "sale_count"
    else: metric, alias = "SUM(revenue_mad)", "total_revenue"
    dim = None
    for d in ("region", "product", "channel", "quarter", "month", "year"):
        if f"by {d}" in q: dim = d; break
    if dim is None and "monthly" in q: dim = "month"
    if dim is None and "which channel" in q: dim = "channel"
    top = re.search(r"top\s+(\d+)", q)
    if dim is None and ("which region" in q or "highest" in q and "region" in q): dim = "region"
    if dim is None and ("which product" in q or "most profit" in q): dim = "product"
    if dim is None and top and "product" in q: dim = "product"
    if dim is None and top and "region" in q: dim = "region"
    where = []
    excluded = re.search(r"excluding\s+(\w+)", q)
    if excluded:
        name = excluded.group(1).capitalize()
        from .ner import PRODUCTS as _P, REGIONS as _R
        if name in _P: where.append(f"product<>'{name}'")
        if name in _R: where.append(f"region<>'{name}'")
        ent = {k: [v for v in vals if v != name] if isinstance(vals, list) else vals
               for k, vals in ent.items()}
    # A dimension named in "by X" is grouped, not filtered, unless a value is named.
    for r in ent["regions"]: where.append(f"region='{r}'")
    for p in ent["products"]:
        if dim != "product" or f"by product" not in q: where.append(f"product='{p}'")
    for c in ent["channels"]: where.append(f"channel='{c}'")
    for y in ent["years"]:
        if dim != "year": where.append(f"year={y}")
    for qq in ent["quarters"]: where.append(f"quarter={qq}")
    # If grouping by product and a product value is also a filter, keep filter only
    # when the question names it outside the grouping phrase (handled above by gold design).
    if dim == "product" and "by product" in q:
        where = [w for w in where if not w.startswith("product=")]
    if dim == "region" and "by region" in q:
        where = [w for w in where if not w.startswith("region=")]
    if dim == "channel" and "by channel" in q:
        where = [w for w in where if not w.startswith("channel=")]
    select = f"{dim}, {metric} AS {alias}" if dim else f"{metric} AS {alias}"
    sql = f"SELECT {select} FROM sales"
    if where: sql += " WHERE " + " AND ".join(dict.fromkeys(where))
    if dim:
        sql += f" GROUP BY {dim}"
        sql += f" ORDER BY {dim}" if dim in ("quarter", "month", "year") and not top \
               else f" ORDER BY {alias} DESC"
    limit = int(top.group(1)) if top else (1 if ("which region" in q or "which product" in q or "which channel" in q or "highest" in q or "most" in q or "best" in q) and dim else None)
    if limit: sql += f" LIMIT {limit}"
    return sql

def generate_sql(question):
    """Ollama first (JSON-constrained), deterministic fallback. Returns (sql, engine)."""
    prompt = (f"You write ONE read-only SQL SELECT for SQLite.\nSchema:\n{schema_text(link_schema(question))}\n"
              f"Values: region in Casablanca,Rabat,Agadir,Tangier,Marrakech; "
              f"product in Payments,Lending,Cards,Treasury,Insurance; channel in Branch,Online,Partner.\n"
              f"Question: {question}\nReply ONLY with JSON: {{\"sql\": \"...\", \"explanation\": \"...\"}}")
    raw = llm.generate(prompt)
    if raw:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                sql = json.loads(m.group(0))["sql"]
                ok, cleaned = validate_sql(sql)
                if ok: return cleaned, "ollama"
            except Exception:
                pass
    return generate_sql_deterministic(question), "deterministic"
