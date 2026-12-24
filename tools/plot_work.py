"""Draws the README charts as SVG, one light and one dark version of each.

    ./build/benchmarks/tb_work_bench.exe --csv docs/charts/work_per_pass.csv
    python tools/plot_work.py

Standard library only. The kernel timings are the measured ones in cuda/PROFILING.md.
"""

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "charts"
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", bar="#1d2bd8", ground="#e4e6ee"),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", bar="#8f9aff", ground="#262b3a"),
}
TITLES = {
    "KBNK": ("King, bishop, knight vs king", "peaks late"),
    "KQKR": ("King, queen vs king, rook", "busy early, then again late"),
    "KRKN": ("King, rook vs king, knight", "fades away"),
}
KERNEL = [
    ("First GPU version", 9872),
    ("Check legality once per move", 9416),
    ("Constant-time binomials", 3057),
    ("64-bit mask replaces 256-byte array", 575),
]


def text(x, y, body, fill, size=14, weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{body}</text>')


def svg(width, height, label, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{label}" font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">'
            + "".join(parts) + "</svg>\n")


def work_chart(rows, c):
    panel, gap, top, tall = 300, 30, 50, 170
    parts = []
    for col, (name, (title, shape)) in enumerate(TITLES.items()):
        shares = [int(r["needed"]) / int(r["live"]) for r in rows if r["material"] == name]
        x, step = col * (panel + gap), panel / len(shares)
        parts += [text(x, 16, title, c["ink"], 15, 600), text(x, 37, shape, c["muted"]),
                  f'<rect x="{x}" y="{top}" width="{panel}" height="{tall}" fill="{c["ground"]}"/>']
        # One path per panel: separate bars leave hairline gaps between them.
        path = f"M{x} {top + tall}"
        for i, share in enumerate(shares):
            path += f"V{top + tall * (1 - share):.2f}H{x + (i + 1) * step:.2f}"
        parts += [f'<path d="{path}V{top + tall}Z" fill="{c["bar"]}"/>',
                  text(x, top + tall + 20, "Pass 1", c["muted"], 13),
                  text(x + panel, top + tall + 20, f"Pass {len(shares)}", c["muted"], 13, anchor="end")]
    return svg(3 * panel + 2 * gap, 250, "Share of positions that needed rechecking on each pass, for three endgames", parts)


def kernel_chart(c):
    left, full, row = 280, 560, 44
    parts = []
    for i, (name, ms) in enumerate(KERNEL):
        y, w = 6 + i * row, full * ms / KERNEL[0][1]
        parts += [text(left - 14, y + 20, name, c["ink"], 14, anchor="end"),
                  f'<rect x="{left}" y="{y}" width="{w:.1f}" height="30" fill="{c["bar"]}"/>',
                  text(left + w + 10, y + 20, f"{ms:,} ms", c["ink"], 14, 600)]
    return svg(960, 6 + len(KERNEL) * row, "GPU kernel time after each optimization, from 9,872 ms to 575 ms", parts)


def main():
    with open(OUT / "work_per_pass.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for theme, colors in THEMES.items():
        (OUT / f"work-per-pass-{theme}.svg").write_text(work_chart(rows, colors), encoding="utf-8", newline="\n")
        (OUT / f"kernel-speedup-{theme}.svg").write_text(kernel_chart(colors), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
