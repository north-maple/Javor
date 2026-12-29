"""生成评测用地图集（练习图 + 压力图 + 隐藏式随机图）。

用法：
    python scripts/make_eval_maps.py

输出：
- data/maps/stress_01.json          电量受限的大地图（用于验证低电量返航）
- data/maps_hidden/hidden_01..05.json  不同尺寸/密度的随机图，模拟验收时的隐藏地图
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sweeper_rl.maps import load_map, make_random_map, save_map, validate_map  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("写出", path.relative_to(ROOT))


def main() -> int:
    # 1) 压力图：灰尘多 + 电量小，必然触发低电量返航
    spec = make_random_map(width=18, height=14, dust_density=0.20, n_obstacles=3,
                           seed=20260101, name="stress_01")
    payload = spec.to_dict()
    payload["battery"] = 55
    payload["max_steps"] = 300
    write_json(ROOT / "data/maps/stress_01.json", payload)

    # 2) 隐藏式评测地图（随机种子与训练无关，尺寸/密度各不相同）
    configs = [
        (12, 10, 0.10, 1, 101),
        (16, 12, 0.15, 2, 202),
        (20, 14, 0.18, 3, 303),
        (10, 9, 0.22, 1, 404),
        (18, 11, 0.12, 4, 505),
    ]
    for idx, (w, h, density, n_obs, seed) in enumerate(configs, start=1):
        spec = make_random_map(width=w, height=h, dust_density=density,
                               n_obstacles=n_obs, seed=seed, name=f"hidden_{idx:02d}")
        errors = validate_map(spec)
        if errors:
            raise SystemExit(f"hidden_{idx:02d} 校验失败: {errors}")
        write_json(ROOT / f"data/maps_hidden/hidden_{idx:02d}.json", spec.to_dict())

    # 3) 自检：所有地图都能被 load_map 读回
    for path in sorted(list((ROOT / "data/maps").glob("*.json")) +
                       list((ROOT / "data/maps_hidden").glob("*.json"))):
        spec = load_map(path)
        n_dust = int(spec.layers().dust.sum())
        print("OK {}: {}x{} 灰尘={} 障碍={}".format(path.name, spec.width, spec.height,
                                                 n_dust, len(spec.obstacles)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
