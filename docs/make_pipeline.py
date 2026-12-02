# Generates pipeline.svg, the pipeline diagram for the report (Figure 1).
# Run:  python make_pipeline.py   then   rsvg-convert -w 3000 pipeline.svg -o pipeline.png
# Same style as the earlier diagram, with larger text so it stays readable at page width.
W, H = 1058, 590
BW, BH = 270, 110
GAP = 100
M = 24
XS = [M, M + BW + GAP, M + 2 * (BW + GAP)]
YS = [40, 40 + BH + 76, 40 + 2 * (BH + 76)]
BLUE, BLUE_BG = "#2f5597", "#f4f7fc"
GREEN, GREEN_BG = "#2e7d5b", "#f1f8f4"
INK, MUTE = "#1d2433", "#4a5568"

# n: (column, row, title, mono lines, kind)  kind: t = offline training, s = serving, p = partly built
boxes = {
    1: (0, 0, "Raw data", ["Kaggle dataset", "weather, soil, USDM scores"], "t"),
    2: (1, 0, "Weekly aggregation", ["src/data.py", "daily → weekly, per county"], "t"),
    3: (2, 0, "Features + target", ["src/features.py", "87 features + target", "static soil merged in"], "t"),
    4: (0, 1, "Time-based split", ["train 2000–2016", "validation 2017–2018", "test 2019–2020"], "t"),
    5: (1, 1, "Models", ["persistence baseline", "gradient boosting, HMMs", "src/train.py, src/model_b.py"], "t"),
    6: (2, 1, "Evaluation", ["src/evaluate.py", "validation: model choice", "test set: scored once"], "t"),
    7: (0, 2, "Model selection", ["chosen on validation set", "best_model_h<h>.joblib"], "t"),
    8: (1, 2, "Serving", ["api/app.py (FastAPI)", "api/Dockerfile"], "s"),
    9: (2, 2, "Monitoring", ["latency logging: done", "drift checks: planned", "retraining: planned"], "p"),
}


def pos(n):
    return XS[boxes[n][0]], YS[boxes[n][1]]


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


o = []
o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif">')
o.append('<title>End-to-end machine learning pipeline</title>')
o.append('<desc>Nine stages from raw data to monitoring: raw data, weekly aggregation, features and target, '
         'time-based split, models, evaluation, model selection, serving and monitoring.</desc>')
o.append('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
         'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2f5597"/></marker>'
         '<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
         'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2e7d5b"/></marker></defs>')
o.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

for n, (c, r, title, lines, kind) in boxes.items():
    x, y = pos(n)
    col, bg = (GREEN, GREEN_BG) if kind in "sp" else (BLUE, BLUE_BG)
    dash = ' stroke-dasharray="8 5"' if kind == "p" else ""
    o.append(f'<rect x="{x}" y="{y}" width="{BW}" height="{BH}" rx="11" fill="{bg}" stroke="{col}" '
             f'stroke-width="2"{dash}/>')
    o.append(f'<circle cx="{x + 27}" cy="{y + 29}" r="13" fill="{col}"/>')
    o.append(f'<text x="{x + 27}" y="{y + 34}" text-anchor="middle" font-size="14" font-weight="700" '
             f'fill="#fff">{n}</text>')
    o.append(f'<text x="{x + 50}" y="{y + 35}" font-size="18" font-weight="700" fill="{INK}">{esc(title)}</text>')
    for i, t in enumerate(lines):
        o.append(f'<text x="{x + 16}" y="{y + 63 + i * 19}" font-size="14" '
                 f'font-family="Menlo, Consolas, DejaVu Sans Mono, monospace" fill="{MUTE}">{esc(t)}</text>')


def label(cx, base, lines):
    """Centered text whose last line sits on the baseline `base`."""
    for i, t in enumerate(lines):
        yy = base - (len(lines) - 1 - i) * 15
        o.append(f'<text x="{cx}" y="{yy}" text-anchor="middle" font-size="13" fill="{MUTE}">{esc(t)}</text>')


def hline(n1, n2, lines, color=BLUE, dashed=False, marker="ah"):
    x1, y1 = pos(n1)
    x2, _ = pos(n2)
    ym = y1 + BH // 2
    d = ' stroke-dasharray="8 5"' if dashed else ""
    o.append(f'<line x1="{x1 + BW}" y1="{ym}" x2="{x2 - 2}" y2="{ym}" stroke="{color}" stroke-width="2"{d} '
             f'marker-end="url(#{marker})"/>')
    label((x1 + BW + x2) / 2, ym - 9, lines)


def elbow(n1, n2, y_mid, text):
    x1, y1 = pos(n1)
    x2, y2 = pos(n2)
    sx, ex = x1 + BW / 2, x2 + BW / 2
    o.append(f'<path d="M{sx},{y1 + BH} V{y_mid} H{ex} V{y2 - 2}" fill="none" stroke="{BLUE}" '
             f'stroke-width="2" marker-end="url(#ah)"/>')
    label((sx + ex) / 2, y_mid - 9, [text])


hline(1, 2, ["daily CSV", "files"])
hline(2, 3, ["weekly table:", "one row per", "county-week"])
elbow(3, 4, YS[0] + BH + 38, "feature matrix X and class labels y")
hline(4, 5, ["train set"])
hline(5, 6, ["predictions", "on validation"])
elbow(6, 7, YS[1] + BH + 38, "validation scores")
hline(7, 8, ["joblib file,", "mounted at", "run time"], color=GREEN, marker="ahg")
hline(8, 9, ["request logs,", "predictions"], color=GREEN, dashed=True, marker="ahg")

ly = 562
o.append(f'<rect x="{M}" y="{ly - 11}" width="24" height="15" rx="3" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.6"/>')
o.append(f'<text x="{M + 34}" y="{ly + 1}" font-size="14" fill="{INK}">Offline pipeline (run once per model)</text>')
o.append(f'<rect x="{M + 380}" y="{ly - 11}" width="24" height="15" rx="3" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1.6"/>')
o.append(f'<text x="{M + 414}" y="{ly + 1}" font-size="14" fill="{INK}">Online serving</text>')
o.append(f'<rect x="{M + 600}" y="{ly - 11}" width="24" height="15" rx="3" fill="#fff" stroke="{GREEN}" stroke-width="1.6" stroke-dasharray="4 3"/>')
o.append(f'<text x="{M + 634}" y="{ly + 1}" font-size="14" fill="{INK}">Partly built (drift checks planned)</text>')
o.append("</svg>")

open("pipeline.svg", "w").write("\n".join(o))
