"""Run all numbered templates and rebuild figs/gallery.png with warm or cool colours."""
import os
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
theme = sys.argv[1] if len(sys.argv) > 1 else "warm"
scripts = sorted((s for s in HERE.glob("t[0-9]*_*.py") if not s.name.startswith("t0_")),
                 key=lambda p: int(p.name[1:].split("_")[0]))
pngs = []
for script in scripts:
    png = HERE / "figs" / (script.stem + ".png")
    previous = png.stat().st_mtime_ns if png.exists() else None
    result = subprocess.run([sys.executable, str(script), theme], capture_output=True,
                            text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if result.returncode:
        sys.exit(f"{script.name} failed\n{result.stderr}")
    if not png.exists() or png.stat().st_mtime_ns == previous:
        sys.exit(f"{script.name} did not regenerate {png.name}")
    pngs.append(png)
    print(f"{script.name:32} {result.stdout.strip()}", flush=True)
    # Ignore the timestamps in the bundled Computer Modern fonts.
    for line in result.stderr.splitlines():
        if "timestamp seems very low" not in line:
            print(line, file=sys.stderr)

cols = 2
rows = (len(pngs) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(14, 3.3 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, png in zip(axes.flat, pngs):
    ax.imshow(mpimg.imread(png))
    number, title = png.stem.split("_", 1)
    ax.set_title(f"{number.upper()}   {title.replace('_', ' ')}", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(HERE / "figs" / "gallery.png", dpi=110)
plt.close(fig)
print("wrote", HERE / "figs" / "gallery.png")
