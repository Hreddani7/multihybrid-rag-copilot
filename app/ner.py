"""Lightweight entity extraction: regions, products, channels, periods, amounts.
Used to pre-filter retrieval and to build SQL WHERE clauses."""
import re
REGIONS = ["Casablanca", "Rabat", "Agadir", "Tangier", "Marrakech"]
PRODUCTS = ["Payments", "Lending", "Cards", "Treasury", "Insurance"]
CHANNELS = ["Branch", "Online", "Partner"]

def extract_entities(text):
    low = text.lower()
    ent = {"regions": [r for r in REGIONS if r.lower() in low],
           "products": [p for p in PRODUCTS if p.lower() in low],
           "channels": [c for c in CHANNELS if c.lower() in low],
           "years": sorted({int(y) for y in re.findall(r"\b(20\d{2})\b", text)}),
           "quarters": sorted({int(q) for q in re.findall(r"\bq([1-4])\b", low)}),
           "amounts": re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:mad|dh|%|million|m)\b", low)}
    return ent
