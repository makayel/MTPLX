#!/usr/bin/env python3
"""Why does the GPU read 400-800 MHz during Inkling decode? Sample it while the decode is running.

The decode ladder reads macmon *after* each request returns. That is a reading of a GPU that has
already finished: it shows the governor letting clocks fall, not the clock the decode ran at. To
answer the question honestly the sampler has to run beside the generation, and the number that
matters is not only frequency but duty cycle - ``gpu_active_ratio`` and ``gpu_scaled_ratio`` are how
macmon reports how much of the sample window the GPU was actually doing something.

The hypothesis this probe tests is the one the counters already suggest: Inkling on a generation-15
part serves each step as a long series of small launches (31,008 counted declines of the RC6 profile
lane in a single arm), so the GPU finishes each one in microseconds and waits for the next one from
the CPU side. A GPU that waits idles its clocks down. If the duty cycle during a long answer is low,
the low clocks are a symptom of launch-bound decode, not a power or thermal ceiling - and the fix is
the fused lanes of items 4 to 7, not a fan curve.

Runs on the Mac Studio, inside a measurement window: it loads a model and touches the GPU.

What it measured on 2026-11-28, because the answer was not the one expected:

* an awake, empty server parks at 764-771 MHz with the GPU 3% active - that is the reading a
  request-completion-side sample returns, and it is what the decode ladder was reporting;
* a 128-token answer on a warm 4k prompt runs at 796-1380 MHz (mean 1201, 1377 in its last third),
  GPU 91% active, 82% scaled, 26-38 W, 81.4 tok/s - the part is at its ceiling, not capped;
* a 1,024-token answer falls to a mean 735 MHz and 436-480 MHz in its last two thirds at 7-8 W;
* a 4,096-token answer sits at ~485 MHz for its whole length at 9 W, 32.0 tok/s;
* through all of it the die stays at 27-30 C with fans verified at ~3,640 RPM, and ``gpu_active_ratio``
  stays ~1.0 while ``gpu_scaled_ratio`` falls 0.90 -> 0.35.

So the clock is not thermally or electrically limited and the GPU is never idle. What collapses as
the answer grows is how much of the GPU each launch uses - and a governor given thin, serial work has
no reason to raise clocks. Low clock and low scaled ratio are two readings of one fact: the work
handed to the GPU per step is too narrow on a generation-15 part.
"""
from __future__ import annotations

import json
import os
import statistics as stats
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("LADDER_PORT", "18931"))
LANE = os.path.expanduser("~/work/mtplx-m3ultra")
PACK = os.path.expanduser("~/.mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed")
VENV = "/opt/homebrew/var/mtplx/venv-2.13.3/bin/python"
MACMON = os.path.expanduser("~/bin/macmon")
LOG = Path(os.path.expanduser(f"~/.mtplx/logs/request-log-{PORT}.jsonl"))
OUT = Path(os.path.expanduser("~/llm/receipts/m3-ultra/probe"))
SAMPLE_MS = 100

FILLER = (
    "The session bank keeps a committed prefix per turn and re-prefills only what changed. "
    "The verify core compiles the draft chain once per shape, and the fallback counters say which "
    "stage took the library's own kernel instead of ours. A reader of this transcript should be "
    "able to tell, from the counters alone, which lane served each step of the answer.\n\n"
)
TAIL = "Answer with exactly 600 short numbered rules about reviewing a teardown path, no prose."


class Sampler:
    """macmon pipe, read continuously into a list of samples with local timestamps."""

    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._process = subprocess.Popen(
            [MACMON, "pipe", "--samples", "0", "--interval", str(SAMPLE_MS)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.samples.append({
                "t": time.time(),
                "gpu_mhz": sample.get("gpu_freq_mhz"),
                "gpu_active": sample.get("gpu_active_ratio"),
                "gpu_scaled": sample.get("gpu_scaled_ratio"),
                "cpu_active": sample.get("cpu_active_ratio"),
                "gpu_w": sample.get("gpu_power"),
                "chip_w": sample.get("chip_power"),
                "sys_w": sample.get("sys_power"),
                "gpu_c": (sample.get("temp") or {}).get("gpu_temp_avg"),
                "cpu_c": (sample.get("temp") or {}).get("cpu_temp_avg"),
                "fans": [fan.get("rpm") for fan in sample.get("fans") or []],
            })

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._process is not None:
            try:
                self._process.terminate()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.samples


def prompt_for(tokens: int) -> str:
    return FILLER * max(1, int(tokens) // 78) + TAIL


def post(content: str, max_tokens: int) -> tuple[float, float]:
    """One request, and the client-side window it occupied. The sampler is read over exactly that
    span, not over whatever was in the buffer when the request returned."""

    payload = {"model": "default", "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 1.0, "stream": False}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"content-type": "application/json"})
    started = time.time()
    with urllib.request.urlopen(request, timeout=3600) as response:
        json.loads(response.read().decode())
    return started, time.time()


def latest_row() -> dict:
    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    return rows[-1] if rows else {}


def summarize(samples: list[dict]) -> dict:
    def column(name: str) -> list[float]:
        return [float(s[name]) for s in samples if isinstance(s.get(name), (int, float)) and s[name]]

    report: dict = {"samples": len(samples)}
    for name, key in (("gpu_mhz", "gpu MHz"), ("gpu_active", "gpu active ratio"),
                      ("gpu_scaled", "gpu scaled ratio"), ("gpu_w", "GPU watts"),
                      ("chip_w", "chip watts"), ("sys_w", "system watts"), ("gpu_c", "GPU C")):
        values = column(name)
        if values:
            report[key] = {
                "min": round(min(values), 3), "mean": round(stats.mean(values), 3),
                "median": round(stats.median(values), 3), "max": round(max(values), 3),
            }
    fans = [rpm for sample in samples for rpm in (sample.get("fans") or []) if isinstance(rpm, (int, float))]
    if fans:
        report["fan rpm"] = {"min": min(fans), "max": max(fans)}
    busy = [float(s["gpu_active"]) for s in samples if isinstance(s.get("gpu_active"), (int, float))]
    if busy:
        report["share of samples with the GPU busy above 0.5"] = round(
            sum(1 for value in busy if value > 0.5) / len(busy), 3)
        report["share of samples with the GPU near idle below 0.1"] = round(
            sum(1 for value in busy if value < 0.1) / len(busy), 3)
    return report


def serve(fan_mode: str) -> subprocess.Popen:
    argv = [VENV, "-m", "mtplx.cli", "serve", "--model", PACK, "--port", str(PORT), "--host", "127.0.0.1",
            "--yes", "--no-stats-footer", "--warmup-tokens", "16", "--fan-mode", fan_mode,
            "--temperature", "1.0", "--max-tokens", "4096"]
    handle = open(OUT / "serve-probe.log", "wb")
    return subprocess.Popen(argv, env={**os.environ, "PYTHONPATH": LANE, "MTPLX_INKLING_DRAFT_HEAD_BITS": "off"},
                            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(process: subprocess.Popen) -> bool:
    for _ in range(240):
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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()
    process = serve("max")
    if not wait_ready(process):
        print("server never became ready", file=sys.stderr)
        return 1
    results: dict = {}
    sampler = Sampler()
    try:
        # Warm the prefix bank, and let the machine sit: the same GPU read as an idle server.
        post(prompt_for(4096), 8)
        time.sleep(5)
        sampler.start()
        time.sleep(4)
        idle = sampler.stop()
        results["idle_after_a_short_answer"] = summarize(idle)

        for name, max_tokens in (("answer_128_tokens", 128), ("answer_1024_tokens", 1024), ("answer_4096_tokens", 4096)):
            sampler.start()
            started, ended = post(prompt_for(4096), max_tokens)
            row = latest_row()
            samples = sampler.stop()
            window = [sample for sample in samples if started - 0.5 <= sample["t"] <= ended + 0.5]
            third = max(1, len(window) // 3)
            results[name] = {
                "server_row": {key: row.get(key) for key in
                               ("prompt_tokens", "completion_tokens", "decode_tok_s", "prefill_tok_s",
                                "ttft_s", "elapsed_s", "accepted_drafts", "drafted_tokens", "mtp_depth")},
                "request_window_s": round(ended - started, 3),
                "samples_in_window": len(window),
                "during": summarize(window),
                "during_first_third": summarize(window[:third]),
                "during_middle_third": summarize(window[third:2 * third]),
                "during_last_third": summarize(window[2 * third:]),
            }
            time.sleep(6)
    finally:
        stop(process)
    path = OUT / "clock-probe.json"
    path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1)[:4000])
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
