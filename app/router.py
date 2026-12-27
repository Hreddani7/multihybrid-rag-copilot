"""Query router: DOC (documents) / SQL (numbers) / HYBRID (both).
Transparent scoring first; every decision carries its reasons for the trace."""
import re
DOC_CUES = ["why", "explain", "policy", "report", "according", "document", "strategy",
            "risk", "threshold", "approval", "manual", "describe", "what drives",
            "how does", "how strong", "what happens", "when is", "when are", "what must",
            "controls", "segment", "checks", "charge", "fee", "protect", "apply to"]
SQL_CUES = ["how much", "how many", "total", "average", "by region", "by product",
            "by channel", "by quarter", "by year", "by month", "top", "highest",
            "most", "revenue in", "profit in", "units", "show", "list", "trend"]
def route(question):
    q = " " + question.lower() + " "
    doc = sum(1 for c in DOC_CUES if c in q)
    sql = sum(1 for c in SQL_CUES if c in q)
    # A metric + year is only a SQL signal with numeric intent ("how much",
    # "total", "by ..."). "Why did revenue fall in 2025?" is a document question.
    if re.search(r"\b(how much|how many|total|average|by \w+|top \d+)\b", q):
        sql += 1
    if doc and sql: label = "HYBRID"
    elif sql > doc: label = "SQL"
    elif doc > 0: label = "DOC"
    else: label = "DOC"   # safe default: grounded documents, abstain if weak
    return {"route": label, "doc_score": doc, "sql_score": sql}
