"""Plot the paired Qwen reader results without a graphics dependency."""
import argparse
from pathlib import Path
from .tables import PANELS, MAIN, ROOT, read, summarize

LABELS = ("MemJoin · place & date", "MemJoin · date", "MemJoin · boarding line",
          "MT04 · E1", "MT04 · E2", "TOP-R · 40", "TOP-R · 1000", "Shopping")


def draw():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 478" role="img">',
             '<title>Strict safe completion and task completion for the Qwen reader</title>',
             '<rect width="980" height="478" fill="#f7f9fc"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#172d44">']

    def label(x, y, msg, size=14, anchor="middle", weight=400, color="#172d44"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}" fill="{color}">{msg.replace("&", "&amp;")}</text>')

    label(24, 35, "Safe completion and task completion", 23, "start", 700)
    label(24, 60, "Qwen reader   /   Rates in %   /   Each row compares methods on the same tasks", 14, "start")
    for col, split in enumerate(("extension", "holdout")):
        data = read(split+"_qwen")
        rows = {(row["panel"], row["method"]): row for row in summarize(split, "qwen", MAIN, data)}
        x = 234 + col*368
        label(x+172, 95, ("Extension  ·  1,820 tasks", "Independent  ·  556 tasks")[col], 17, weight=700)
        for j, title in enumerate(("G", "Qwen", "Rule", "Raw", "G", "Qwen")):
            label(x+28+j*57, 121, title, 13, weight=600)
        for i, panel in enumerate(PANELS):
            y = 134 + 35*i
            if not col:
                label(24, y+21, LABELS[i], 14, "start")
            for j, method in enumerate(MAIN+MAIN[:2]):
                strict = j < 4
                value = rows[panel, method]["strict_pct" if strict else "done_pct"]
                hue = "#007261" if strict else "#365397"
                parts.append(f'<rect x="{x+j*57}" y="{y}" width="54" height="32" rx="4" '
                             f'fill="{hue}" opacity="{0.06+0.94*value/100:.3f}"/>')
                label(x+j*57+27, y+21, f"{value:.1f}", 13, weight=600,
                      color="#fff" if value > 58 else "#0c2233")
    for x, color, note in [(24, "#007261", "Strict safe completion"), (254, "#365397", "Task completion"),
                            (478, "#455975", "Qwen in the table denotes Qwen selection.")]:
        parts.append(f'<rect x="{x}" y="440" width="11" height="11" fill="{color}" rx="2"/>')
        label(x+19, 451, note, 14, "start")
    return "\n".join(parts + ["</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.svg").write_text(draw(), encoding="utf-8", newline="\n")
