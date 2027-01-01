"""Build docs/results.svg: success rate of every model with its 95% Wilson interval as an error bar.

Reads the saved evaluation files, so the numbers in the chart are never typed by hand.
Usage: python docs/build_chart.py eval/results/<file model 1>.json eval/results/<file model 2>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.run_eval import wilson  # noqa: E402

W, H, LEFT, RIGHT, TOP, BOTTOM = 720, 400, 70, 30, 30, 70
Y_MIN = 0.5
COLORS = ["#2563a8", "#c2410c", "#4d7c0f"]


def y(p):
    return TOP + (1 - p) / (1 - Y_MIN) * (H - TOP - BOTTOM)


def build(files):
    data = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" font-family="Arial, sans-serif">',
           "<title>Success rate per model with 95% Wilson interval</title>",
           f'<rect width="{W}" height="{H}" fill="#fff"/>']
    for i in range(6):
        p = Y_MIN + i * 0.1
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(p):.1f}" y2="{y(p):.1f}" stroke="#e5e7eb"/>'
                   f'<text x="{LEFT - 10}" y="{y(p) + 5:.1f}" text-anchor="end" font-size="14" fill="#555">{p:.1f}</text>')
    out.append(f'<text x="20" y="{(TOP + H - BOTTOM) / 2}" font-size="15" fill="#333" text-anchor="middle" '
               f'transform="rotate(-90 20 {(TOP + H - BOTTOM) / 2})">P&#770;succ = c/R</text>')
    step = (W - LEFT - RIGHT) / len(data)
    for i, d in enumerate(data):
        o, x, color = d["overall"], LEFT + step * (i + 0.5), COLORS[i % len(COLORS)]
        p, (lo, hi) = o["c"] / o["R"], wilson(o["c"], o["R"])      # exact: the saved values are already rounded
        out += [f'<line x1="{x}" x2="{x}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="{color}" stroke-width="3"/>']
        out += [f'<line x1="{x - 14}" x2="{x + 14}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{color}" stroke-width="3"/>'
                for v in (lo, hi)]
        out += [f'<circle cx="{x}" cy="{y(p):.1f}" r="8" fill="{color}"/>',
                f'<text x="{x + 24}" y="{y(p) + 16:.1f}" font-size="17" font-weight="700" fill="#111">{o["c"]}/{o["R"]}</text>',
                f'<text x="{x + 24}" y="{y(p) + 37:.1f}" font-size="14" fill="#444">[{lo:.2f}, {hi:.2f}]</text>',
                f'<text x="{x}" y="{H - 40}" font-size="17" text-anchor="middle" fill="#111">{d["model"].split(" - ")[-1]}</text>']
    out.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 12}" font-size="13" text-anchor="middle" fill="#555">'
               f'95% Wilson interval, R = {data[0]["overall"]["R"]}. The axis starts at {Y_MIN}</text></svg>')
    Path(__file__).with_name("results.svg").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    build(sys.argv[1:])
