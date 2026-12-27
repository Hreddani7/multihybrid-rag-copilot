"""Confidence scoring. Heuristic v1 always available; XGBoost calibrator
trained by eval/run_eval.py on gold outcomes when xgboost is installed
(scikit-learn GradientBoosting is the fallback trainer). The model file is
optional: without it, the transparent heuristic below is used and labelled."""
import json, math, pickle
from pathlib import Path
MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "confidence_model.pkl"
FEATURES = ["top_rerank", "dense_bm25_agree", "sql_ok", "sql_rows", "route_is_hybrid"]

def features(state):
    chunks = state.get("chunks") or []
    top = chunks[0] if chunks else {}
    sources = [c["source"] for c in chunks[:3]]
    agree = 1.0 if sources and sources.count(sources[0]) >= 2 else 0.0
    return {"top_rerank": float(top.get("rerank", 0.0)),
            "dense_bm25_agree": agree,
            "sql_ok": 1.0 if state.get("sql_result") else 0.0,
            "sql_rows": float(len((state.get("sql_result") or {}).get("rows", []))),
            "route_is_hybrid": 1.0 if state.get("route") == "HYBRID" else 0.0}

def score(state):
    f = features(state)
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as fh: bundle = pickle.load(fh)
            X = [[f[k] for k in FEATURES]]
            p = float(bundle["model"].predict_proba(X)[0][1])
            return round(p, 3), bundle.get("engine", "xgboost"), f
        except Exception:
            pass
    z = -1.2 + 2.2*f["top_rerank"] + 0.8*f["dense_bm25_agree"] + 1.0*f["sql_ok"] \
        + 0.05*min(f["sql_rows"], 10) - 0.3*f["route_is_hybrid"]
    if state.get("route") == "SQL" and f["sql_ok"]: z += 1.2
    if state.get("route") == "DOC" and f["top_rerank"] > 0.3: z += 0.8
    return round(1/(1+math.exp(-z)), 3), "heuristic", f

def train(rows, labels):
    """rows: list of feature dicts. Returns engine name or None."""
    X = [[r[k] for k in FEATURES] for r in rows]
    try:
        from xgboost import XGBClassifier
        model, engine = XGBClassifier(n_estimators=80, max_depth=3, eval_metric="logloss"), "xgboost"
    except ImportError:
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            model, engine = GradientBoostingClassifier(random_state=42), "sklearn-gb (xgboost not installed)"
        except ImportError:
            return None
    model.fit(X, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as fh: pickle.dump({"model": model, "engine": engine}, fh)
    return engine
