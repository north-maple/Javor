import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sweeper_rl.rl import plots

out = REPO / "runs" / "smoke"
monitor = out / "synthetic_monitor.csv"
monitor.write_text(
    "#{\"t_start\": 1760000000.0}\n"
    "r,l,t\n"
    "42.5,300,0.15\n"
    "51.0,280,0.31\n"
    "-3.0,120,0.44\n"
    "88.0,260,0.62\n",
    encoding="utf-8",
)
rows = plots.read_monitor_csv(monitor)
assert len(rows) == 4, rows
assert rows[0]["episode_return"] == 42.5, rows[0]
assert rows[1]["timesteps"] == 580, rows[1]
csv_path = plots.write_curve_csv(rows, out / "synthetic_curve.csv")
png_path = plots.plot_training_curve(rows, out / "synthetic_curve.png", title="synthetic")
print("[ok] plots:", len(rows), "rows ->", csv_path.name, png_path.name,
      "png bytes", png_path.stat().st_size)
empty_csv = plots.write_curve_csv([], out / "synthetic_empty.csv")
empty_png = plots.plot_training_curve([], out / "synthetic_empty.png")
print("[ok] plots: 空数据也写出 CSV/PNG", empty_csv.exists(), empty_png.exists())
