"""Generate GitHub assets from eval/results.json: metric charts + pipeline GIF.
Run after eval: python -m scripts.make_assets"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs/assets"; ASSETS.mkdir(parents=True, exist_ok=True)
r = json.loads((ROOT/"eval/results.json").read_text())
NAVY, TEAL, ORANGE = "#122647", "#008080", "#d97706"

# 1) Retrieval comparison chart
modes = list(r["retrieval"]); x = range(len(modes)); w = 0.25
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (metric, color) in enumerate([("recall@5", NAVY), ("mrr", TEAL), ("ndcg@5", ORANGE)]):
    vals = [r["retrieval"][m][metric] for m in modes]
    bars = ax.bar([j + (i-1)*w for j in x], vals, w, label=metric, color=color)
    for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.015, f"{v:.3f}",
                                         ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(modes); ax.set_ylim(0, 1.12)
ax.set_title("Retrieval quality by mode (50 gold questions, doc-level relevance)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
fig.savefig(ASSETS/"retrieval_metrics.png", dpi=180); plt.close(fig)

# 2) System scorecard chart
labels = ["Router\naccuracy", "SQL exec.\naccuracy", "Hybrid\nsuccess",
          "Confidence\nholdout", "Adversarial\nSQL probes"]
hybrid = r["agent"]["hybrid_success"]; hn, hd = map(int, hybrid.split("/"))
vals = [r["router"]["accuracy"], r["sql"]["execution_accuracy"], hn/hd,
        r["confidence"]["holdout_accuracy"],
        r["sql_adversarial_probes"]["correct"]/r["sql_adversarial_probes"]["n"]]
fig, ax = plt.subplots(figsize=(9, 4.4))
bars = ax.bar(labels, vals, color=[NAVY, TEAL, ORANGE, "#5a6473", "#b03a2e"])
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.2f}",
                                     ha="center", fontsize=10, fontweight="bold")
ax.set_ylim(0, 1.15); ax.set_title("System scorecard — including where it breaks (adversarial probes)")
ax.grid(axis="y", alpha=0.25); fig.tight_layout()
fig.savefig(ASSETS/"system_scorecard.png", dpi=180); plt.close(fig)

# 3) Animated pipeline GIF: a hybrid question flowing through the graph
def font(sz, bold=False):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else \
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try: return ImageFont.truetype(p, sz)
    except Exception: return ImageFont.load_default()
steps = [("QUESTION", "Why did Lending weaken in Q3 2025,\nand how much revenue in Casablanca?", NAVY),
         ("ROUTER", "HYBRID\n(doc cue: why / sql cue: how much)", TEAL),
         ("HYBRID RAG", "dense + BM25 -> RRF -> rerank\nq3_2025_review.md [citation]", TEAL),
         ("TEXT-TO-SQL", "SELECT SUM(revenue_mad) FROM sales\nWHERE product='Lending' AND ...", ORANGE),
         ("VALIDATOR", "SELECT only - allowlist - LIMIT\nread-only execution", ORANGE),
         ("GROUNDED ANSWER", "Cause + exact number + citations\n+ SQL shown + confidence", NAVY)]
frames = []
for active in range(len(steps)):
    img = Image.new("RGB", (1100, 460), (248, 249, 251)); d = ImageDraw.Draw(img)
    d.text((550, 36), "Agent graph — one hybrid question", font=font(28, True),
           fill=(18, 38, 71), anchor="mm")
    for i, (title, body, color) in enumerate(steps):
        x = 30 + i*178; y = 110
        fill = color if i == active else (255, 255, 255)
        tc = (255, 255, 255) if i == active else (18, 38, 71)
        d.rounded_rectangle([x, y, x+158, y+120], 14, fill=fill, outline=color, width=3)
        for j, word in enumerate(title.split()):
            d.text((x+79, y+34+j*26), word, font=font(17, True), fill=tc, anchor="mm")
        if i < len(steps)-1:
            d.line([x+158, y+60, x+178, y+60], fill=(18, 38, 71), width=4)
    title, body, _ = steps[active]
    d.rounded_rectangle([180, 290, 920, 420], 16, fill=(255, 255, 255),
                        outline=(18, 38, 71), width=2)
    for j, line in enumerate(body.split("\n")):
        d.text((550, 330+j*34), line, font=font(21), fill=(35, 45, 60), anchor="mm")
    frames.append(img)
frames[0].save(ASSETS/"pipeline_animation.gif", save_all=True,
               append_images=frames[1:], duration=1100, loop=0)
print("assets:", sorted(p.name for p in ASSETS.iterdir()))
