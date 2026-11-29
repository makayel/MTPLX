#!/usr/bin/env python3
"""Round 3 of the Inkling decode ladder: the lane's own code, explicit controls, fans as a variable.

What the two rounds before this one established, on the same Mac Studio (M3 Ultra, 60 cores, 96 GB,
macOS 27.0, MLX 0.32.2), warm 4,096-token prompt, 128-token answer, five runs each:

* control (installed 2.13.3, draft head off, depth pinned 3, default fans): 21-74 tok/s, mean 44.
* the 8-bit draft vocabulary head, default fans: 38-87, mean 70, and 39 tok/s on a cold 16k prompt.
* that head plus the per-round depth controller: 44-89, mean 74.
* that head with the fans at maximum: 56-96, mean 79, 54 tok/s on a 512-token warm answer.

So the fan mode is a variable of its own on a machine whose fans were reported at 0 RPM while the
die sat at 43-48 C, and it is measured here rather than inherited. This round runs the lane checkout
(the tree that changed the draft-head default), states every control explicitly because an unset
switch now means ON at 96 GiB, and repeats the best configuration so a configuration effect has to
survive being measured twice, in a different order, on a Mac that was allowed to cool first.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("LADDER_PORT", "18931"))
LANE = os.path.expanduser("~/work/mtplx-m3ultra")
PACK = os.path.expanduser("~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed")
VENV = "/opt/homebrew/var/mtplx/venv-2.13.3/bin/python"
LOG = Path(os.path.expanduser(f"~/.mtplx/logs/request-log-{PORT}.jsonl"))
OUT = Path(os.path.expanduser("~/llm/receipts/m3-ultra/ladder"))
MACMON = os.path.expanduser("~/bin/macmon")
COOL_TARGET_C = 40.0

FILLER = (
    "The session bank keeps a committed prefix per turn and re-prefills only what changed. "
    "The verify core compiles the draft chain once per shape, and the fallback counters say which "
    "stage took the library's own kernel instead of ours. A reader of this transcript should be "
    "able to tell, from the counters alone, which lane served each step of the answer.\n\n"
)
TAIL = "Answer with exactly 120 short numbered rules about reviewing a teardown path, no prose."

HEAD_OFF = {"MTPLX_INKLING_DRAFT_HEAD_BITS": "off"}
HEAD_8 = {"MTPLX_INKLING_DRAFT_HEAD_BITS": "8"}
DEPTH_AUTO = {"MTPLX_INKLING_DEPTH": "auto"}

SEQUENCE = [
    {"LABEL": "control-off-defaultfans", "FAN": "default", **HEAD_OFF},
    {"LABEL": "draft-head-8-defaultfans", "FAN": "default", **HEAD_8},
    {"LABEL": "draft-head-8-fanmax", "FAN": "max", **HEAD_8},
    {"LABEL": "draft-head-8-depth-auto-fanmax", "FAN": "max", **HEAD_8, **DEPTH_AUTO},
    {"LABEL": "draft-head-8-depth-auto-fanmax-2nd", "FAN": "max", **HEAD_8, **DEPTH_AUTO},
]


def prompt_for(tokens: int) -> str:
    return FILLER * max(1, int(tokens) // 78) + TAIL


def macmon() -> dict:
    try:
        result = subprocess.run([MACMON, "pipe", "--samples", "1", "--soc-info"], capture_output=True, text=True, timeout=20)
        for line in reversed(result.stdout.strip().splitlines()):
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            return {
                "cpu_c": round((sample.get("temp") or {}).get("cpu_temp_avg") or 0, 2),
                "gpu_c": round((sample.get("temp") or {}).get("gpu_temp_avg") or 0, 2),
                "fans": [fan.get("rpm") for fan in sample.get("fans") or []],
                # The clock is what the thermal story is really about: at 47 C this part was read at
                # gpu_freq_mhz 338 - its floor - while the same arm measured 96 tok/s an hour earlier
                # at 43 C. Temperature alone hides that; frequency names it.
                "gpu_mhz": sample.get("gpu_freq_mhz"),
                "gpu_power_w": round((sample.get("gpu_power") or 0) * 1000, 1),
                "gpu_mem_gib": round((sample.get("gpu_mem_in_use") or 0) / 1024**3, 2),
                "pressure": (sample.get("memory") or {}).get("pressure_percent"),
            }
    except Exception as error:
        return {"error": str(error)}
    return {"error": "no sample"}


def cool_to(target: float, limit_s: float) -> dict:
    started = time.perf_counter()
    reading = macmon()
    while time.perf_counter() - started < limit_s:
        current = reading.get("gpu_c")
        if isinstance(current, (int, float)) and current <= target:
            break
        time.sleep(15)
        reading = macmon()
    return {**reading, "waited_s": round(time.perf_counter() - started, 1)}


def post(content: str, max_tokens: int) -> None:
    payload = {"model": "default", "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 1.0, "stream": False}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        json.loads(response.read().decode())


def latest_row() -> dict:
    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    return rows[-1] if rows else {}


def serve(env: dict) -> subprocess.Popen:
    argv = [VENV, "-m", "mtplx.cli", "serve", "--model", PACK, "--port", str(PORT), "--host", "127.0.0.1",
            "--yes", "--no-stats-footer", "--warmup-tokens", "16", "--fan-mode", env.get("FAN", "default"),
            "--temperature", "1.0", "--max-tokens", "512"]
    handle = open(OUT / f"serve3-{env['LABEL']}.log", "wb")
    return subprocess.Popen(argv, env={**os.environ, "PYTHONPATH": LANE, **env}, stdin=subprocess.DEVNULL,
                            stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(process: subprocess.Popen) -> bool:
    for _ in range(180):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
                if json.loads(response.read().decode()).get("ok"):
                    return True
        except Exception:
            pass
        if process.poll() is not None:
            return False
        time.sleep(5)
    return False


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), 15)
        except (ProcessLookupError, PermissionError):
            process.terminate()
    for _ in range(60):
        if process.poll() is not None:
            return
        time.sleep(1)


def measure(env: dict, rows: list, baseline_c: float, shape: str, content: str, max_tokens: int, times: int) -> None:
    for attempt in range(1, times + 1):
        gate = cool_to(baseline_c, 240)
        post(content, max_tokens)
        row = latest_row()
        after = macmon()
        record = {
            "label": env["LABEL"], "fan": env.get("FAN", "default"), "shape": shape, "attempt": attempt,
            "switches": {key: value for key, value in env.items() if key.startswith("MTPLX_INKLING")},
            "prompt_tokens": row.get("prompt_tokens"), "cached_tokens": row.get("cached_tokens"),
            "completion_tokens": row.get("completion_tokens"), "decode_tok_s": row.get("decode_tok_s"),
            "accepted": row.get("accepted_drafts"), "drafted": row.get("drafted_tokens"),
            "mtp_depth": row.get("mtp_depth"), "depth_policy": row.get("inkling_depth_policy"),
            "peak_gib": round((row.get("peak_memory_bytes") or 0) / 1024**3, 2),
            "active_gib": round((row.get("active_memory_bytes") or 0) / 1024**3, 2),
            "cache_gib": round((row.get("cache_memory_bytes") or 0) / 1024**3, 2),
            "ttft_s": row.get("ttft_s"), "gpu_c": after.get("gpu_c"), "fans": after.get("fans"),
            "gpu_mhz": after.get("gpu_mhz"), "gpu_power_w": after.get("gpu_power_w"),
            "cpu_c": after.get("cpu_c"),
            "gpu_mem_gib": after.get("gpu_mem_gib"), "pressure": after.get("pressure"),
            "waited_s": gate.get("waited_s"),
        }
        rows.append(record)
        print(f"  {env['LABEL']} {shape} #{attempt}: {record['decode_tok_s']} tok/s | accepted "
              f"{record['accepted']}/{record['drafted']} | peak {record['peak_gib']} GiB | gpu_c "
              f"{record['gpu_c']} @ {record['gpu_mhz']} MHz | fans {record['fans']} | waited "
              f"{record['waited_s']}s", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()
    rows: list = []
    print("the window opens by letting the Mac cool, not by loading a model", flush=True)
    print(json.dumps(cool_to(COOL_TARGET_C, 900)), flush=True)
    for env in SEQUENCE:
        process = serve(env)
        if not wait_ready(process):
            rows.append({"label": env["LABEL"], "error": "server never became ready"})
            print(f"ready failed: {env['LABEL']}", flush=True)
            stop(process)
            continue
        baseline = cool_to(48.0, 420)
        baseline_c = baseline.get("gpu_c") or 0
        print(f"ready: {env['LABEL']} fan={env.get('FAN', 'default')} baseline {json.dumps(baseline)}", flush=True)
        measure(env, rows, baseline_c, "4k-warm-128", prompt_for(4096), 128, 3)
        measure(env, rows, baseline_c, "4k-warm-512", prompt_for(4096), 512, 2)
        measure(env, rows, baseline_c, "16k-512", prompt_for(16384), 512, 1)
        stop(process)
        time.sleep(15)
        (OUT / f"ladder3-{env['LABEL']}.json").write_text(json.dumps(rows, indent=1))
    (OUT / "ladder3-all.json").write_text(json.dumps(rows, indent=1))
    print("wrote ladder3-all.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
