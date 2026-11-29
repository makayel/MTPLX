"""Item 4's judge on the Ultra: the same server, the library's product, then our copy of it.

Reuses the decode ladder's machinery (its server boot, its cooling gate, its macmon readings) and
changes only the arms, so a candidate effect has to survive being measured between two runs of the
control. Three arms, one pack, one window:

  1. off      - the lane as served today: RC6 profile through the library's product (counted declines)
  2. simd     - the lane with MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd on a tile proved bit-for-bit
                on this part (scripts/inkling_m3_ultra_gate_probe.py receipts)
  3. off      - the control again, last, so a candidate gain has to reappear after it

Per arm the ladder's counters are read from /health too: how many profile launches the lane took, how
many it declined, and whether the proof for this shape was recorded.

Run it inside a measurement window, from the lane checkout, e.g. on studio01:

    AB_TILE=64,64,16,2,2 /opt/homebrew/var/mtplx/venv-2.13.3/bin/python \
        ~/work/mtplx-m3ultra/scripts/inkling_m3_ultra_candidate_ab.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the ladder this reuses lives beside it
import inkling_m3_ultra_decode_ladder as ladder  # noqa: E402

TILE = os.environ.get("AB_TILE", "64,64,16,2,2")
CAND = "MTPLX_INKLING_NAX_PROFILE_CANDIDATE"
TILE_ENV = "MTPLX_INKLING_NAX_PROFILE_SIMD_TILE"

SEQUENCE = [
    {"LABEL": "ab1-profile-via-library", "FAN": "max"},
    {"LABEL": "ab2-profile-our-launch", "FAN": "max", CAND: "simd", TILE_ENV: TILE},
    {"LABEL": "ab3-profile-via-library-again", "FAN": "max"},
]

OUT = Path(os.path.expanduser("~/llm/receipts/m3-ultra/candidate-ab"))
PORT = ladder.PORT


def health() -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=10) as response:
            return json.loads(response.read().decode())
    except Exception as error:
        return {"error": str(error)}


def profile_counters(report: dict) -> dict:
    """The lane's own account of this arm: proved launches, declines and their counts.

    /health carries the route table (``proved:nax_profile_...`` / ``refused:nax_profile_...`` names, a
    verdict recorded on this machine) and the fallback counters with how many times each decline was
    taken. Both are read out of the served process, not out of the probe that judged the shape.
    """

    counters: dict = {}
    names: list = []

    def walk(node, path=""):
        if isinstance(node, dict):
            for key, value in node.items():
                here = f"{path}.{key}" if path else str(key)
                if isinstance(value, dict):
                    walk(value, here)
                elif isinstance(value, (list, tuple)):
                    walk(value, here)
                elif isinstance(value, str) and "nax_profile" in value:
                    names.append(f"{here} = {value}")
                elif isinstance(value, int) and "nax_profile" in here:
                    counters[here] = value
        elif isinstance(node, (list, tuple)):
            for item in node:
                if isinstance(item, str) and "nax_profile" in item:
                    names.append(f"{path} = {item}")
                else:
                    walk(item, path)

    walk(report)
    return {"counters": counters, "names": names}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if ladder.LOG.exists():
        ladder.LOG.unlink()
    rows: list = []
    print("window: cool first", flush=True)
    print(json.dumps(ladder.cool_to(ladder.COOL_TARGET_C, 900)), flush=True)
    for env in SEQUENCE:
        process = ladder.serve(env)
        if not ladder.wait_ready(process):
            rows.append({"label": env["LABEL"], "error": "server never became ready"})
            print(f"ready failed: {env['LABEL']}", flush=True)
            ladder.stop(process)
            continue
        baseline = ladder.cool_to(48.0, 420)
        baseline_c = baseline.get("gpu_c") or 0
        print(f"ready: {env['LABEL']} switches={ {k: v for k, v in env.items() if k.startswith('MTPLX')} } "
              f"baseline {json.dumps(baseline)}", flush=True)
        ladder.measure(env, rows, baseline_c, "4k-warm-128", ladder.prompt_for(4096), 128, 3)
        ladder.measure(env, rows, baseline_c, "4k-warm-512", ladder.prompt_for(4096), 512, 2)
        report = health()
        lane = profile_counters(report)
        stamp = {"label": env["LABEL"], "switches": {k: v for k, v in env.items() if k.startswith("MTPLX")},
                 "lane": lane, "health_model": report.get("model")}
        rows.append(stamp)
        print(f"lane counters {env['LABEL']}: {json.dumps(lane)[:900]}", flush=True)
        ladder.stop(process)
        time.sleep(15)
        (OUT / f"ab-{env['LABEL']}.json").write_text(json.dumps(rows, indent=1))
    (OUT / "ab-all.json").write_text(json.dumps(rows, indent=1))
    print("wrote ab-all.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
