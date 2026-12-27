"""Deterministic finance demo data: Atlas Finance (fictional).
Creates SQLite DB (DuckDB/PostgreSQL-compatible schema), 12 documents,
and an 80-question gold set (30 DOC / 30 SQL / 20 HYBRID).
Run: python -m app.data_gen
"""
import json, random, sqlite3
from pathlib import Path
from .config import DATA_DIR, DOCS_DIR, DB_PATH, GOLD_PATH
from .ner import REGIONS, PRODUCTS, CHANNELS

DOCS = {
"q3_2025_review.md": """# Q3 2025 Business Review
## Revenue pressure in Lending
Revenue pressure in the third quarter of 2025 came mainly from Lending in Casablanca.
Higher funding costs and tighter credit approval reduced loan origination, while
delinquency monitoring absorbed senior analyst time. Payments and Cards remained resilient.
## Regional commentary
Casablanca remains the largest region but also the most exposed to corporate credit cycles.
Agadir and Tangier grew through Partner channel acquisition, helped by tourism-linked merchants.
## Outlook
Management expects Lending origination to recover gradually as funding costs normalise,
with a conservative approval stance maintained until delinquency stabilises.""",
"credit_risk_policy.md": """# Credit Risk Policy
## Approval thresholds
Loan applications above 500000 MAD require senior credit committee approval.
Applications between 100000 and 500000 MAD require branch manager approval plus a
documented debt-service coverage ratio above 1.25.
## Delinquency escalation
Accounts 30 days past due enter watchlist monitoring. Accounts 60 days past due are
transferred to recovery, and new lending to the client group is frozen.
## Concentration limits
No single region may exceed 40 percent of the total lending book. No single sector
may exceed 25 percent of the lending book.""",
"payments_strategy.md": """# Payments Strategy 2025-2027
## Growth drivers
Payments growth is driven by merchant acquiring in Agadir and Tangier and by Online
checkout adoption among small retailers. Instant payment fees were reduced in 2025 to
defend market share against new entrants.
## Pricing
Merchant service charges average 1.4 percent of transaction value, with volume rebates
for merchants processing above 200000 MAD per month.
## Risks
The main Payments risks are fraud losses on Online transactions and dependence on a
small number of large retail merchants.""",
"cards_portfolio.md": """# Cards Portfolio Note
## Portfolio performance
Cards revenue grew through premium card issuance in Rabat and Casablanca. Revolving
balances increased, which raised interest income but also expected credit losses.
## Fraud controls
Card fraud controls combine velocity checks, device fingerprinting and step-up
authentication for Online transactions above 2000 MAD.
## Customer behaviour
Premium cardholders spend mainly on travel and dining, while standard cardholders
show higher cash-withdrawal usage.""",
"treasury_note.md": """# Treasury and Funding Note
## Funding costs
Funding costs rose in 2025 as deposit competition intensified. Treasury lengthened
the maturity of wholesale funding to reduce refinancing risk, accepting a higher
average cost in exchange for stability.
## Liquidity
The liquidity coverage ratio stayed above 130 percent throughout 2025, comfortably
above the internal floor of 110 percent.
## Interest rate risk
A parallel 100 basis point rate rise would reduce economic value of equity by an
estimated 3.2 percent, within the board-approved limit of 5 percent.""",
"insurance_note.md": """# Insurance Distribution Note
## Product mix
Insurance distribution focuses on loan protection and merchant business interruption
cover, sold mainly through the Branch channel.
## Claims experience
Claims ratios were stable in 2025. Business interruption claims rose briefly after
flooding in Agadir, then normalised within one quarter.
## Regulation
Insurance commissions must be disclosed to the client before signature, under the
2024 conduct-of-business rules.""",
"digital_channels.md": """# Digital Channels Report
## Online adoption
Online channel transactions grew fastest in Rabat and Casablanca, driven by mobile
onboarding completed in under ten minutes for standard accounts.
## Partner channel
The Partner channel is strongest in Agadir and Tangier, where tourism merchants were
acquired through hospitality associations.
## Branch role
Branches remain essential for Lending advice and Insurance sales, even as routine
Payments migrate Online.""",
"aml_compliance.md": """# AML and Compliance Manual
## Customer due diligence
Enhanced due diligence is mandatory for politically exposed persons and for clients
with cash deposits above 100000 MAD per month.
## Transaction monitoring
The monitoring system flags structuring patterns, rapid pass-through transfers and
transactions inconsistent with the declared client profile. Alerts are reviewed
within two business days.
## Reporting
Suspicious transactions are reported to the compliance officer, who decides on
external reporting within five business days.""",
"capital_adequacy.md": """# Capital Adequacy Note
## Capital ratios
The common equity tier 1 ratio ended 2025 at 13.8 percent, above the regulatory
minimum of 8 percent and the internal target of 12 percent.
## Risk-weighted assets
Risk-weighted assets grew slowest in Payments and fastest in Lending, reflecting the
higher risk weights of unsecured consumer credit.
## Dividend policy
The board targets a dividend payout of 40 percent of net income, subject to keeping
the CET1 ratio above 12.5 percent after distribution.""",
"customer_segments.md": """# Customer Segments Overview
## Retail segment
Retail clients drive Cards and Payments volumes. Premium retail clients hold the
majority of deposits in Rabat and Casablanca.
## SME segment
Small and medium enterprises are the core Lending segment. SME credit quality is
sensitive to tourism and construction cycles, especially in Agadir and Marrakech.
## Corporate segment
Corporate clients use Treasury services and large Payments volumes, negotiated
pricing and dedicated relationship managers.""",
"data_governance.md": """# Data Governance and AI Policy
## Model risk
AI models used in credit or pricing decisions require validation by the model risk
team before production, and annual revalidation thereafter.
## Data quality
Revenue reporting reconciles the sales ledger to the general ledger monthly.
Breaks above 0.1 percent of monthly revenue are escalated to Finance.
## Explainability
Customer-facing automated decisions must provide the main reasons for refusal in
plain language, in French or Arabic according to client preference.""",
"2024_annual_summary.md": """# 2024 Annual Summary
## Highlights
In 2024 Atlas Finance grew revenue across all five regions. Payments and Cards led
growth, Lending expanded cautiously, and Treasury benefited from stable funding.
## Costs
Operating costs rose with digital investment, while branch costs were flat after the
2023 network optimisation programme.
## Strategy
The 2025-2027 strategy prioritises Payments scale, disciplined Lending growth and
capital strength above a 12 percent CET1 target.""",
}

def build_db(path=DB_PATH, seed=42):
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): path.unlink()
    con = sqlite3.connect(path); cur = con.cursor()
    cur.executescript("""
    CREATE TABLE sales (sale_id INTEGER PRIMARY KEY, sale_date TEXT, year INTEGER,
      quarter INTEGER, month INTEGER, region TEXT, product TEXT, channel TEXT,
      revenue_mad REAL, cost_mad REAL, units INTEGER);
    CREATE TABLE products (product TEXT PRIMARY KEY, category TEXT, risk_weight REAL);
    CREATE TABLE regions (region TEXT PRIMARY KEY, manager TEXT, opened_year INTEGER);
    """)
    for p, cat, rw in [("Payments","Transaction",0.2),("Lending","Credit",1.0),
                       ("Cards","Credit",0.75),("Treasury","Markets",0.5),("Insurance","Fee",0.3)]:
        cur.execute("INSERT INTO products VALUES (?,?,?)", (p, cat, rw))
    for i, r in enumerate(REGIONS):
        cur.execute("INSERT INTO regions VALUES (?,?,?)", (r, f"Manager {r}", 2008 + i))
    base = {"Casablanca": 1.6, "Rabat": 1.25, "Agadir": 0.9, "Tangier": 0.85, "Marrakech": 0.8}
    pbase = {"Payments": 90000, "Lending": 140000, "Cards": 80000, "Treasury": 110000, "Insurance": 45000}
    sid = 1
    for year in (2023, 2024, 2025):
        for month in range(1, 13):
            q = (month - 1)//3 + 1
            for region in REGIONS:
                for product in PRODUCTS:
                    for channel in CHANNELS:
                        growth = 1 + 0.06*(year-2023) + 0.01*month
                        shock = 1.0
                        if year == 2025 and q == 3 and product == "Lending" and region == "Casablanca":
                            shock = 0.62   # narrative in q3_2025_review.md
                        if product == "Payments" and region in ("Agadir", "Tangier"):
                            growth *= 1.12
                        rev = pbase[product]*base[region]*growth*shock*rng.uniform(0.82, 1.18)/3
                        cost = rev*rng.uniform(0.55, 0.78)
                        units = max(1, int(rev/rng.uniform(400, 1600)))
                        cur.execute("INSERT INTO sales VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (sid, f"{year}-{month:02d}-15", year, q, month, region, product,
                             channel, round(rev,2), round(cost,2), units)); sid += 1
    con.commit(); con.close()
    return sid - 1

def write_docs():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        (DOCS_DIR/name).write_text(text.strip()+"\n", encoding="utf-8")
    return len(DOCS)

def gold_questions():
    g = []
    doc_qs = [
      ("Why did Lending revenue come under pressure in Q3 2025?","q3_2025_review.md"),
      ("What approval is required for a loan above 500000 MAD?","credit_risk_policy.md"),
      ("What debt-service coverage ratio is required for mid-size loans?","credit_risk_policy.md"),
      ("When are accounts transferred to recovery in the delinquency process?","credit_risk_policy.md"),
      ("What is the maximum share of the lending book for a single region?","credit_risk_policy.md"),
      ("What drives Payments growth according to the strategy?","payments_strategy.md"),
      ("What is the average merchant service charge for Payments?","payments_strategy.md"),
      ("What are the main risks in the Payments business?","payments_strategy.md"),
      ("How did premium card issuance affect Cards revenue?","cards_portfolio.md"),
      ("What fraud controls apply to Online card transactions above 2000 MAD?","cards_portfolio.md"),
      ("Why did Treasury lengthen wholesale funding maturity?","treasury_note.md"),
      ("What was the liquidity coverage ratio level in 2025?","treasury_note.md"),
      ("What happens to economic value of equity if rates rise 100 basis points?","treasury_note.md"),
      ("Which insurance products are distributed through branches?","insurance_note.md"),
      ("Why did business interruption claims rise in Agadir?","insurance_note.md"),
      ("Where is the Partner channel strongest and why?","digital_channels.md"),
      ("How fast is mobile onboarding for standard accounts?","digital_channels.md"),
      ("When is enhanced due diligence mandatory for AML?","aml_compliance.md"),
      ("How quickly are transaction monitoring alerts reviewed?","aml_compliance.md"),
      ("What was the CET1 ratio at the end of 2025?","capital_adequacy.md"),
      ("What dividend payout does the board target?","capital_adequacy.md"),
      ("Which segment is the core Lending segment?","customer_segments.md"),
      ("What validation do AI models need before production?","data_governance.md"),
      ("When are revenue reconciliation breaks escalated to Finance?","data_governance.md"),
      ("What led revenue growth in 2024?","2024_annual_summary.md"),
      ("What does the 2025-2027 strategy prioritise?","2024_annual_summary.md"),
      ("Which regions grew through Partner channel acquisition in Q3 2025?","q3_2025_review.md"),
      ("What must be disclosed before an insurance sale is signed?","insurance_note.md"),
      ("How must automated refusal decisions be explained to customers?","data_governance.md"),
      ("What is the internal CET1 target?","capital_adequacy.md"),
    ]
    for q, doc in doc_qs:
        g.append({"question": q, "route": "DOC", "relevant_docs": [doc]})
    sql_specs = []
    for region in REGIONS:
        sql_specs.append((f"What was total revenue in {region} in 2025?",
          f"SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE region='{region}' AND year=2025"))
    for product in PRODUCTS:
        sql_specs.append((f"How much revenue did {product} generate in 2024?",
          f"SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='{product}' AND year=2024"))
    sql_specs += [
      ("Total revenue by region in 2025", "SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY region ORDER BY total_revenue DESC"),
      ("Revenue by product in 2025", "SELECT product, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY product ORDER BY total_revenue DESC"),
      ("Revenue by channel in 2024", "SELECT channel, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2024 GROUP BY channel ORDER BY total_revenue DESC"),
      ("Which region had the highest revenue in 2025?", "SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY region ORDER BY total_revenue DESC LIMIT 1"),
      ("Top 3 products by revenue in 2025", "SELECT product, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY product ORDER BY total_revenue DESC LIMIT 3"),
      ("Average revenue per sale for Lending in 2025", "SELECT AVG(revenue_mad) AS average_revenue FROM sales WHERE product='Lending' AND year=2025"),
      ("How many sales were recorded in Casablanca in 2025?", "SELECT COUNT(*) AS sale_count FROM sales WHERE region='Casablanca' AND year=2025"),
      ("Total units sold by product in 2025", "SELECT product, SUM(units) AS total_units FROM sales WHERE year=2025 GROUP BY product ORDER BY total_units DESC"),
      ("Revenue by quarter in 2025", "SELECT quarter, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY quarter ORDER BY quarter"),
      ("Revenue by year", "SELECT year, SUM(revenue_mad) AS total_revenue FROM sales GROUP BY year ORDER BY year"),
      ("What was total profit in 2025?", "SELECT SUM(revenue_mad-cost_mad) AS total_profit FROM sales WHERE year=2025"),
      ("Profit by region in 2025", "SELECT region, SUM(revenue_mad-cost_mad) AS total_profit FROM sales WHERE year=2025 GROUP BY region ORDER BY total_profit DESC"),
      ("Payments revenue in Agadir in 2025", "SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Payments' AND region='Agadir' AND year=2025"),
      ("Lending revenue in Casablanca in Q3 2025", "SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND region='Casablanca' AND quarter=3 AND year=2025"),
      ("Online channel revenue in 2025", "SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE channel='Online' AND year=2025"),
      ("Cards revenue by region in 2024", "SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Cards' AND year=2024 GROUP BY region ORDER BY total_revenue DESC"),
      ("Total revenue in Q1 2024", "SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE quarter=1 AND year=2024"),
      ("Average units per sale by channel in 2025", "SELECT channel, AVG(units) AS average_units FROM sales WHERE year=2025 GROUP BY channel ORDER BY average_units DESC"),
      ("Which product generated the most profit in 2025?", "SELECT product, SUM(revenue_mad-cost_mad) AS total_profit FROM sales WHERE year=2025 GROUP BY product ORDER BY total_profit DESC LIMIT 1"),
      ("Revenue by month in 2025", "SELECT month, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY month ORDER BY month"),
    ]
    assert len(sql_specs) == 30, len(sql_specs)
    for q, sql in sql_specs:
        g.append({"question": q, "route": "SQL", "gold_sql": sql})
    hybrid = [
      ("Why did Lending weaken in Q3 2025, and how much revenue did Lending make in Casablanca in Q3 2025?","q3_2025_review.md","SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND region='Casablanca' AND quarter=3 AND year=2025"),
      ("What drives Payments growth, and what was Payments revenue by region in 2025?","payments_strategy.md","SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Payments' AND year=2025 GROUP BY region ORDER BY total_revenue DESC"),
      ("Explain the credit approval thresholds and show total Lending revenue in 2025","credit_risk_policy.md","SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND year=2025"),
      ("Why is the Partner channel strong in Agadir, and how much revenue came from the Partner channel in 2025?","digital_channels.md","SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE channel='Partner' AND year=2025"),
      ("What fraud controls protect Cards, and what was Cards revenue in 2025?","cards_portfolio.md","SELECT SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Cards' AND year=2025"),
      ("How strong is capital adequacy, and what was total profit in 2025?","capital_adequacy.md","SELECT SUM(revenue_mad-cost_mad) AS total_profit FROM sales WHERE year=2025"),
      ("Why did funding costs rise, and what was Treasury revenue by year?","treasury_note.md","SELECT year, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Treasury' GROUP BY year ORDER BY year"),
      ("Which segment drives Lending, and what is Lending revenue by region in 2025?","customer_segments.md","SELECT region, SUM(revenue_mad) AS total_revenue FROM sales WHERE product='Lending' AND year=2025 GROUP BY region ORDER BY total_revenue DESC"),
      ("What AML checks apply to large cash deposits, and how many sales were recorded in 2025?","aml_compliance.md","SELECT COUNT(*) AS sale_count FROM sales WHERE year=2025"),
      ("How does AI model validation work, and what was revenue by product in 2025?","data_governance.md","SELECT product, SUM(revenue_mad) AS total_revenue FROM sales WHERE year=2025 GROUP BY product ORDER BY total_revenue DESC"),
    ]
    # 10 hand-written hybrids x2 phrasings = 20 (second phrasing marked paraphrase)
    for q, doc, sql in hybrid:
        g.append({"question": q, "route": "HYBRID", "relevant_docs": [doc], "gold_sql": sql})
    for q, doc, sql in hybrid:
        g.append({"question": "According to our documents, " + q[0].lower() + q[1:],
                  "route": "HYBRID", "relevant_docs": [doc], "gold_sql": sql, "paraphrase": True})
    return g

def main():
    n_rows, n_docs = build_db(), write_docs()
    gold = gold_questions()
    GOLD_PATH.write_text("\n".join(json.dumps(x) for x in gold) + "\n", encoding="utf-8")
    print(f"DB rows={n_rows} docs={n_docs} gold={len(gold)} -> {DB_PATH}")

if __name__ == "__main__":
    main()
