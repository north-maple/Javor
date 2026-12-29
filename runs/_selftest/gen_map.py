"""生成 T7 全量评测用的自生成地图（写入 runs/eval/maps/selfgen_01.json）。"""
import json
from pathlib import Path

from sweeper_rl.maps import make_random_map, save_map

spec = make_random_map(width=14, height=10, dust_density=0.15,
                       n_obstacles=2, seed=2024, name="selfgen_01")
out = save_map(spec, "runs/eval/maps/selfgen_01.json")
data = json.loads(Path(out).read_text(encoding="utf-8"))
print("saved", out, "size", data["width"], "x", data["height"],
      "dust", sum(row.count("D") for row in data["cells"]),
      "obstacles", len(data.get("obstacles") or []))
