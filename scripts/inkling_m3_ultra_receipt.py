#!/usr/bin/env python3
"""Inkling 2 Mini on an M3 Ultra 96 GB: arms, receipts, and what a receipt must satisfy.

Plan item 23 of ``docs/plans/m3-ultra-96gb.md``, run in the order of its section 4.2.
``scripts/inkling_m3_ultra_arms.sh`` drives the arms; this file plans them, writes their
receipts and validates them.  **No M3 Ultra has ever run this harness**: there is no measured
receipt in ``benchmarks/results`` with ``m3ultra`` in its name, and this file is written so
that such a name can only come from the machine it names.

Two switches, and they are not interchangeable (``mtplx/nax_detect.py``, ``mtplx/gpu_policy.py``):

* ``MLX_METAL_GPU_ARCH=applegpu_g15d`` changes what MLX **reports**.  MLX reads it when its
  Metal device is created, so it must be set before MLX initializes — which is why the CI
  rehearsal (``.github/workflows/ci.yml``, ``m3-ultra-rehearsal``) runs a fresh interpreter:
  ``nax_detect.gpu_architecture()`` then answers ``applegpu_g15d`` and ``nax_available()`` says
  no tensor units, on *any* Mac.  That is a rehearsal on somebody else's GPU, so this harness
  refuses it outright: a measurement receipt must describe the machine that produced it.
* ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` changes only what MTPLX **routes to** and leaves the
  reported architecture alone.  On the Ultra it is a measurement, not a rehearsal: section 4.2
  step 5 asks this GPU to take the M1-to-M4 lanes and reads the ``fallback.*`` counters that say
  what the tensor-unit lanes declined to do (items 4 to 7).

The rules the receipts carry, each one earned the hard way in ``mistakes/``:

* **One switch per arm, never two.**  A combined arm cannot say which switch moved the number.
* **Every arm records its runs separately.**  Run 1 is the cold prefill, a later run may be served
  from the session bank, and each run carries ``cache_hit``, ``finish_reason`` and its own die
  readings so the two are never averaged into one number.
* **Cooldowns and per-arm die temperatures in every sustained-decode comparison**
  (``back-to-back-ab-arms-on-the-27b-read-a-30-percent-thermal-throttle-as-a-policy-effect...``):
  arms that run back to back never let the sensors fall, and the later arm is slower whatever its
  setting.  An arm is measured only after the die is back at its starting value, and its
  before/after readings are in the receipt.
* **A flip costs a cold re-prefill**
  (``an-ab-runner-flipped-a-live-setting-under-a-fixed-20-s-bound...``): the harness therefore
  restarts the server per switch group rather than flipping a live setting, and waits for an idle
  daemon between the widths of a group.
* **Never a 77 GB pack beside a running test suite, and stop the server child the harness
  started, never somebody else's**
  (``killing-the-mtplx-serve-wrapper-orphans-its-python-child...``).
* **Non-interactive children get no inherited stdin**
  (``non-interactive-harness-clis-launched-from-an-agent-shell-hang-on-the-inherited-stdin-pipe...``).

Usage on the Ultra (see the driver's header for the full sequence)::

    zsh scripts/inkling_m3_ultra_arms.sh --stage reference --confirm
    python3 scripts/inkling_m3_ultra_receipt.py arms --stage switches
    python3 scripts/inkling_m3_ultra_receipt.py arm --group sw-chunk-optimized-quality-64k
    python3 scripts/inkling_m3_ultra_receipt.py validate benchmarks/results/inkling-m3ultra-*.json

Modes that touch no GPU and may be run anywhere: ``arms``, ``groups``, ``validate``,
``--self-check``.

Narrowing a pass: ``MTPLX_M3ULTRA_WIDTHS`` picks the widths (``16k`` alone measures only the 16k rows)
and ``MTPLX_M3ULTRA_ARMS`` picks arms by glob (``ref-*-16k,sw-chunk-*-16k``). A filter is a subset of
the table, never a rewrite of it: the plan is the table, a run measures some of it, and each receipt
carries the arm it measured. A pattern matching nothing is refused.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: The M3 Ultra's Metal architecture and the chip name its own hardware report says.
M3_ULTRA_ARCH = "applegpu_g15d"
M3_ULTRA_CHIP = "Apple M3 Ultra"
M3_ULTRA_MEMORY_BYTES = 96 * 1024**3
#: The GPU core counts an M3 Ultra ships.  60 is what studio01 (Mac15,14) reads, measured
#: 2026-11-28; 80 is the other published configuration.  The plan's first draft asserted 80 for
#: every Ultra and the machine said 60, so the count is a range here and not a constant:
#: a 40-core part is an M3 Max wearing the same generation number.
M3_ULTRA_GPU_CORES: tuple[int, ...] = (60, 80)

#: The harness's own controls, all of them recorded in the receipts they change.
ARCH_OVERRIDE_ENV = "MLX_METAL_GPU_ARCH"
FALLBACK_ROUTE_ENV = "MTPLX_FORCE_GPU_FAMILY_FALLBACK"
DOWNLOAD_ENV = "MTPLX_M3ULTRA_ALLOW_DOWNLOAD"
PACK_ENV = "MTPLX_M3ULTRA_PACK"
WIDTHS_ENV = "MTPLX_M3ULTRA_WIDTHS"
ARMS_ENV = "MTPLX_M3ULTRA_ARMS"
FAN_MODE_ENV = "MTPLX_M3ULTRA_FAN_MODE"
FAN_MODES = ("default", "smart", "max")

#: This harness's own variables are the only MTPLX-named ones an arm may inherit.
HARNESS_PREFIX = "MTPLX_M3ULTRA_"

#: Cooldown discipline.  120 s is the pause that held four identical arms at 41-42.5 tok/s in
#: ``mistakes/``; the tolerance is the sensor recovery the same entry describes.
MIN_COOLDOWN_S = 120.0
MAX_COOLDOWN_S = 900.0
COOLDOWN_TOLERANCE_C = 2.0
#: An arm whose die drifted more than this from the group's first arm is not comparable.
DRIFT_TOLERANCE_C = 5.0
#: Within-arm spread a verdict may rest on, and how close a prompt lands on its target width.
SPREAD_TOLERANCE = 0.10
WIDTH_TOLERANCE = 0.02

#: A receipt may be named for the Ultra only when the machine attested itself as one.
MEASURED_NAME_TOKENS = ("m3ultra", "m3-ultra")

#: The three modern Inkling 2 Mini packs and what each is made of (README's pack table).  The
#: FP16 siblings are an M1/M2 policy, so an Ultra is never offered one (plan section 4.3).
PACKS: dict[str, dict[str, str]] = {
    "bare-speed": {
        "id": "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        "label": "Bare Speed",
        "quantization": "4-bit attention, output and embedding; official NVFP4 experts",
    },
    "optimized-speed": {
        "id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed",
        "label": "Optimized Speed",
        "quantization": "8-bit attention and output head; NVFP4 experts",
    },
    "optimized-quality": {
        "id": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        "label": "Optimized Quality",
        "quantization": "official weights, unchanged",
    },
}

#: The section 4.2 widths, in the order they are measured.
WIDTHS: dict[str, int] = {"4k": 4096, "16k": 16384, "64k": 65536, "256k": 262144}
#: The capacity stage's prompt (section 4.2 step 6), with the window item 15 proposes.
CAPACITY_WIDTH = "1m"
CAPACITY_PROMPT_TOKENS = 1_000_000
CAPACITY_CONTEXT_TOKENS = 1_048_576

#: The sampler the README's Inkling figures come from: the model's own sampler.  Only the
#: temperature is pinned by the harness; top_p/top_k are read back from the daemon so the receipt
#: states the sampler that actually served the run rather than one assumed.
SAMPLER = {"temperature": 1.0}

STAGES = ("reference", "switches", "capacity")

#: The switch stage's order: section 4.2 step 3 (widths), step 4 (handover), step 5 (lanes),
#: then the two decode-round controllers (items 11-13), which are priced by the same rounds and
#: are read after the lanes so a lane effect is never mistaken for a depth effect.  The round-cost
#: table itself (step 2) needs no arm of its own: every arm carries /health's
#: inkling_fast.round_cost_band, round_cost_detail and depth_table_check in its receipt.
SWITCH_ORDER: tuple[tuple[str, str, str, tuple[str, str], str], ...] = (
    ("sw-chunk-512", "64k", "MTPLX_PREFILL_CHUNK_SIZE", ("512",), "item 8: the read widths a 819 GB/s part can pay for (4.2 step 3)"),
    ("sw-chunk-2048", "64k", "MTPLX_PREFILL_CHUNK_SIZE", ("2048",), "item 8: the width today's receipts were measured at"),
    ("sw-chunk-4096", "64k", "MTPLX_PREFILL_CHUNK_SIZE", ("4096",), "item 8: the width the plan asks an Ultra to be qualified at"),
    ("sw-prompt-sync", "64k", "MTPLX_INKLING_PROMPT_SYNC", ("1",), "item 9: synchronous visit handover vs the async default (4.2 step 4)"),
    # The same four questions at 16k, where a cold prefill costs seconds instead of minutes: the cheap
    # bracket the plan's item 8 asks for (512 / 2,048 / 4,096 lignes à 16k et 64k), and the width a
    # verdict can be repeated at.
    ("sw-chunk-512-16k", "16k", "MTPLX_PREFILL_CHUNK_SIZE", ("512",), "item 8: the width bracket at 16k, where an arm can be repeated"),
    ("sw-chunk-2048-16k", "16k", "MTPLX_PREFILL_CHUNK_SIZE", ("2048",), "item 8: the width today's receipts were measured at, at 16k"),
    ("sw-chunk-4096-16k", "16k", "MTPLX_PREFILL_CHUNK_SIZE", ("4096",), "item 8: 4,096 rows on an Ultra, at 16k"),
    ("sw-prompt-sync-16k", "16k", "MTPLX_INKLING_PROMPT_SYNC", ("1",), "item 9: synchronous handover vs the async default, at 16k"),
    ("sw-nax-off", "16k", "MTPLX_INKLING_NAX_PROFILE", ("0",), "item 4: what the RC6 profile lane's decline costs on this part"),
    ("sw-fallback-route", "16k", FALLBACK_ROUTE_ENV, ("1",), "items 4-7: the M1-M4 route, and the fallback.* counters it prints (4.2 step 5)"),
    ("sw-depth-auto", "16k", "MTPLX_INKLING_DEPTH", ("auto",), "items 11-12: the depth controller choosing per round on Ultra loads"),
    ("sw-depth-pinned-3", "16k", "MTPLX_INKLING_DEPTH", ("3",), "items 11-13: the fixed shape the controller falls back to"),
    ("sw-draft-head-4", "16k", "MTPLX_INKLING_DRAFT_HEAD_BITS", ("4",), "item 13: a quantized draft head, which 96 GB can carry"),
    ("sw-draft-head-8", "16k", "MTPLX_INKLING_DRAFT_HEAD_BITS", ("8",), "item 13: the same at the wider setting"),
)

#: The switch arms are compared with a reference arm of the same pack and width, so the
#: comparison changes exactly one thing.
SWITCH_BASE_PACK = "optimized-quality"


@dataclass(frozen=True)
class Arm:
    """One measured cell: one pack, one prompt width, at most one switch changed."""

    arm_id: str
    stage: str
    pack: str
    width: str
    switches: tuple[tuple[str, str], ...]
    runs: int
    max_tokens: int
    context_window: int | None
    question: str
    baseline: str | None = None

    def group_key(self) -> tuple[str, tuple[tuple[str, str], ...], int | None]:
        """What one server boot can serve: a pack, a switch set, a context window.

        A switch is never flipped on a live daemon (a flip invalidates the banked prefix and
        costs a cold re-prefill); a group is one boot, and the driver restarts between groups.
        """

        return (self.pack, self.switches, self.context_window)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "stage": self.stage,
            "pack": self.pack,
            "pack_id": PACKS[self.pack]["id"],
            "width": self.width,
            "target_prompt_tokens": self.target_prompt_tokens,
            "switches": {name: value for name, value in self.switches},
            "runs": self.runs,
            "max_tokens": self.max_tokens,
            "context_window": self.context_window,
            "baseline": self.baseline,
            "question": self.question,
        }

    @property
    def target_prompt_tokens(self) -> int:
        if self.width == CAPACITY_WIDTH:
            return CAPACITY_PROMPT_TOKENS
        return WIDTHS[self.width]


def reference_arms() -> list[Arm]:
    """Section 4.2 step 1: the reference state of the three packs at the four widths."""

    return [
        Arm(
            arm_id=f"ref-{pack}-{width}",
            stage="reference",
            pack=pack,
            width=width,
            switches=(),
            runs=3,
            max_tokens=512 if width in ("4k", "16k") else 256,
            context_window=None,
            question=f"reference state at {WIDTHS[width]} prompt tokens (4.2 step 1)",
        )
        for pack in PACKS
        for width in selected_widths()
    ]


def switch_arms() -> list[Arm]:
    """One switch per arm, in section 4.2's order, each against a reference arm of its own."""

    arms: list[Arm] = []
    pack = switch_pack()
    for arm_id, width, name, values, question in SWITCH_ORDER:
        if width not in selected_widths():
            continue
        for value in values:
            arms.append(
                Arm(
                    arm_id=arm_id if len(values) == 1 else f"{arm_id}-{value}",
                    stage="switches",
                    pack=pack,
                    width=width,
                    switches=((name, value),),
                    # A 16k prefill is cheap enough to repeat: three runs of an arm there, two of a 64k
                    # one, because the repetition rule is what a verdict rests on.
                    runs=3 if width == "16k" else 2,
                    max_tokens=512 if width == "16k" else 256,
                    context_window=None,
                    question=question,
                    baseline=f"ref-{pack}-{width}",
                )
            )
    return arms


def capacity_arms() -> list[Arm]:
    """Section 4.2 step 6: the explicit 1,048,576-token window, and whether macOS refuses the wiring."""

    if not capacity_selected():
        return []
    return [
        Arm(
            arm_id=f"cap-{pack}-1m",
            stage="capacity",
            pack=pack,
            width=CAPACITY_WIDTH,
            switches=(),
            runs=1,
            max_tokens=256,
            context_window=CAPACITY_CONTEXT_TOKENS,
            question="items 15-18: a 1M-token session on 96 GB, wired limit included (4.2 step 6)",
            baseline=f"ref-{pack}-256k",
        )
        for pack in PACKS
    ]


def planned_arms(stage: str | None = None) -> list[Arm]:
    built: list[Arm] = []
    for name in STAGES:
        if stage not in (None, name):
            continue
        built += {"reference": reference_arms, "switches": switch_arms, "capacity": capacity_arms}[name]()
    return built


def arms(stage: str | None = None) -> list[Arm]:
    return selected_arms(planned_arms(stage))


def selected_arms(planned: list[Arm]) -> list[Arm]:
    """The arms a run will measure: the whole table, or a named subset (``MTPLX_M3ULTRA_ARMS``, a
    comma list of arm-id globs).

    Measuring four arms of a twenty-nine-arm table is honest when the receipt says which four it
    measured - which every arm's receipt does, in its own ``arm_id`` and in the plan this driver prints
    before it spends a minute of GPU. A pattern is checked against the whole table, not against one
    stage's rows, so a filter that names a 64k arm is not refused by a call that was asked only about
    the reference stage; a pattern matching no arm at all is refused, because a typo in a filter should
    not quietly measure nothing.
    """

    raw = os.environ.get(ARMS_ENV, "").strip()
    if not raw:
        return planned
    patterns = [pattern.strip() for pattern in raw.split(",") if pattern.strip()]
    kept = [arm for arm in planned if any(fnmatch.fnmatch(arm.arm_id, pattern) for pattern in patterns)]
    universe = planned_arms(None)
    unmatched = [pattern for pattern in patterns
                 if not any(fnmatch.fnmatch(arm.arm_id, pattern) for arm in universe)]
    if unmatched:
        raise SystemExit(f"{ARMS_ENV}: no arm matches {', '.join(unmatched)}")
    return kept


def groups(stage: str | None = None) -> dict[str, list[Arm]]:
    """The arms grouped by what one server boot can serve, in measurement order."""

    ordered: dict[tuple[str, tuple[tuple[str, str], ...], int | None], list[Arm]] = {}
    for arm in arms(stage):
        ordered.setdefault(arm.group_key(), []).append(arm)
    return {group_id(arms_): arms_ for arms_ in ordered.values()}


def group_id(group: list[Arm]) -> str:
    """One name per boot: the pack and the one switch set it serves."""

    first = group[0]
    if not first.switches:
        return f"{first.stage}-{first.pack}-default"
    name, value = first.switches[0]
    return f"{first.stage}-{first.pack}-{name.lower()}-{value}"


# --- small pure helpers -------------------------------------------------------------------


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def stamp_utc() -> str:
    """A filename-safe UTC stamp."""

    return datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def worktree_clean() -> bool:
    """An unrepeatable tree cannot carry a receipt, so the driver refuses it (as the DeepSeek
    brackets do) and the receipt records the commit it was measured at."""

    return _git("status", "--porcelain") == ""


def number(value: Any, digits: int = 4) -> float | None:
    try:
        return None if value is None else round(float(value), digits)
    except (TypeError, ValueError):
        return None


# --- the machine a receipt may be named for -----------------------------------------------

#: What a receipt's hardware block has to say before anything may call it a measurement.
ATTESTATION_REQUIRED = (
    ("chip", M3_ULTRA_CHIP),
    ("gpu_architecture", M3_ULTRA_ARCH),
    ("gpu_architecture_provenance", "metal"),
    ("gpu_variant", "d"),
    ("gpu_is_ultra", True),
)


def local_pack_path(pack_id: str) -> str | None:
    """The artifact for a catalog pack that is already on this machine, or None.

    An arm has to name what it measured.  A boot that resolves the catalog id over the network
    measures a different artifact than the pack this machine was qualified on (and a measurement
    window must not depend on a download the harness did not ask for).  MTPLX keeps local packs
    in ``~/.mtplx/models`` with the catalog id's ``/`` folded to ``--``, and the hub cache next
    to it.
    """

    home = Path.home()
    candidates = [
        home / ".mtplx" / "models" / pack_id.replace("/", "--"),
        home / ".cache" / "huggingface" / "hub" / f"models--{pack_id.replace('/', '--')}",
    ]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        if (candidate / "config.json").is_file():
            return str(candidate)
        snapshots = candidate / "snapshots"
        if snapshots.is_dir():
            for revision in sorted(snapshots.iterdir(), reverse=True):
                if (revision / "config.json").is_file():
                    return str(revision)
    return None


def downloads_allowed() -> bool:
    return str(os.environ.get(DOWNLOAD_ENV, "")).strip().lower() in {"1", "true", "yes", "on"}


def _requested_widths() -> list[str]:
    """The widths named in ``MTPLX_M3ULTRA_WIDTHS``, validated, or an empty list for the whole table."""

    known = list(WIDTHS) + [CAPACITY_WIDTH]
    requested = [part.strip() for part in str(os.environ.get(WIDTHS_ENV, "")).split(",") if part.strip()]
    unknown = [name for name in requested if name not in known]
    if unknown:
        raise SystemExit(f"{WIDTHS_ENV}: unknown widths {unknown}; known: {known}")
    return requested


def selected_widths() -> list[str]:
    """The prompt widths the reference and switch tables are measured at, in order.

    The default is the whole table: narrowing a run is a decision that has to be written down in
    the environment, because a 256k reference arm is a ten-minute prefill three times over and a
    window that cannot afford it must say which widths it measured rather than quietly run fewer.
    """

    requested = _requested_widths()
    return [name for name in WIDTHS if not requested or name in requested]


def capacity_selected() -> bool:
    """Whether the 1M-token capacity stage is in this run (it is, unless a window narrows it out)."""

    requested = _requested_widths()
    return not requested or CAPACITY_WIDTH in requested


def switch_pack() -> str:
    """The pack the switch arms are actually measured on.

    The table plans them on Optimized Quality (the fullest pack, the one whose lanes matter at
    96 GB).  A machine that does not hold that pack measures the switches on a pack it does
    hold: the comparison stays like-for-like because each switch arm is compared with the
    reference arm of the same pack and width, and the substitution is written into every
    receipt of the group.
    """

    preferred = [os.environ.get(PACK_ENV, ""), SWITCH_BASE_PACK, "optimized-speed", "bare-speed"]
    for candidate in preferred:
        if candidate in PACKS and local_pack_path(PACKS[candidate]["id"]):
            return candidate
    return SWITCH_BASE_PACK


def machine_attestation(machine: dict[str, Any]) -> dict[str, Any]:
    """Decide, from a hardware block alone, whether it attests a real M3 Ultra.  Pure: the
    self-check exercises it against invented blocks, and ``validate`` runs it on receipts written
    by a machine that is not this one."""

    refusals: list[str] = []
    chip = str(machine.get("chip") or "").strip()
    for key, expected in ATTESTATION_REQUIRED:
        observed = machine.get(key)
        observed = observed.strip() if isinstance(observed, str) else observed
        if key == "chip":
            if observed.lower() != expected.lower():
                refusals.append(f"{key} is {observed!r}, not {expected!r}")
        elif observed != expected:
            refusals.append(f"{key} is {observed!r}, not {expected!r}")

    memory = int(machine.get("unified_memory_bytes") or 0)
    if memory < int(0.9 * M3_ULTRA_MEMORY_BYTES):
        refusals.append(
            f"unified_memory_bytes is {memory}, not the 96 GB the plan's machine has"
        )
    elif memory > int(1.1 * M3_ULTRA_MEMORY_BYTES):
        refusals.append(f"unified_memory_bytes is {memory}, above a 96 GB part")

    cores = int(machine.get("gpu_cores") or 0)
    if cores not in M3_ULTRA_GPU_CORES:
        refusals.append(
            f"gpu_cores is {cores}, not one of the {M3_ULTRA_GPU_CORES} an M3 Ultra ships "
            "(60 read on studio01, Mac15,14)"
        )

    if machine.get(ARCH_OVERRIDE_ENV) or machine.get("mlx_gpu_arch_override"):
        refusals.append(
            f"{ARCH_OVERRIDE_ENV} is set: the architecture was named, not read, so no measurement "
            "may be claimed from this process"
        )
    if machine.get("apple_silicon_generation") != "m3":
        refusals.append(
            f"apple_silicon_generation is {machine.get('apple_silicon_generation')!r}; an Ultra is "
            "still classified m3 today (plan item 1), and a part that is not is not this machine"
        )
    return {
        "attested": not refusals,
        "refusals": refusals,
        "chip": chip,
        "model_identifier": machine.get("model_identifier") or "",
        "gpu_architecture": machine.get("gpu_architecture"),
        "gpu_architecture_provenance": machine.get("gpu_architecture_provenance"),
        "gpu_cores": cores,
        "unified_memory_bytes": memory,
        "desktop_mac": machine.get("desktop_mac"),
        "in_desktop_mac_ledger": machine.get("in_desktop_mac_ledger"),
    }


def collect_machine() -> dict[str, Any]:
    """Ask this machine what it is.  Reads the device and system_profiler; loads no model."""

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mtplx import thermal  # noqa: PLC0415 - this harness's CLI stays importable without MLX

    report = _inspect_hardware()
    policy = _gpu_policy_report()
    machine = dict(report)
    machine["desktop_mac"] = bool(thermal.is_desktop_mac())
    ledger = getattr(thermal, "_DESKTOP_MAC_MODELS", frozenset())
    machine["in_desktop_mac_ledger"] = str(report.get("model_identifier") or "") in set(ledger)
    machine["gpu_policy"] = policy
    machine[ARCH_OVERRIDE_ENV] = os.environ.get(ARCH_OVERRIDE_ENV, "")
    return machine


def _inspect_hardware() -> dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mtplx.hardware import inspect_hardware  # noqa: PLC0415

    return dict(inspect_hardware())


def _gpu_policy_report() -> dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mtplx import gpu_policy  # noqa: PLC0415

    return dict(gpu_policy.current_policy().report())


def _macmon_reading() -> dict[str, Any]:
    """One sudoless sensor sample from macmon, when this machine has it.

    MTPLX's own die reading needs a fan controller installed (ThermalForge or TG Pro): on the
    Mac Studio it answers ``ok: False``, and a harness with no temperature cannot separate a
    throttle from a policy effect - the exact mistake the repo's ledger records for back-to-back
    A/B arms.  ``macmon pipe`` reads IOReport without privileges and reports die temperatures,
    fan RPM, memory pressure and GPU residency, which is enough to gate a cooldown.
    """

    candidates = [shutil.which("macmon"), str(Path.home() / "bin" / "macmon")]
    binary = next((found for found in candidates if found and Path(found).is_file()), None)
    if binary is None:
        return {"ok": False, "celsius": None, "sensor": None, "source": "macmon absent"}
    try:
        result = subprocess.run(
            [binary, "pipe", "--samples", "1", "--soc-info"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as error:
        return {"ok": False, "celsius": None, "sensor": None, "source": f"macmon failed: {type(error).__name__}"}
    sample: dict[str, Any] = {}
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            sample = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    temperatures = sample.get("temp") or {}
    values = [float(value) for value in temperatures.values() if isinstance(value, (int, float))]
    if not values:
        return {"ok": False, "celsius": None, "sensor": None, "source": "macmon reported no temperature"}
    return {
        "ok": True,
        "celsius": round(max(values), 2),
        "sensor": "macmon:" + ",".join(sorted(temperatures)),
        "source": "macmon pipe --samples 1 --soc-info",
        "fans": sample.get("fans") or [],
        "memory_pressure_percent": (sample.get("memory") or {}).get("pressure_percent"),
        "gpu_memory_in_use_bytes": sample.get("gpu_mem_in_use"),
        "soc": sample.get("soc"),
    }


def die_temperature() -> dict[str, Any]:
    """The hottest CPU-die sensor MTPLX can read, or macmon's, or an honest ``ok: False``."""

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mtplx.thermal import fan_summary, soc_temperature_c  # noqa: PLC0415

    reading = dict(soc_temperature_c())
    reading["source"] = "mtplx.thermal.soc_temperature_c"
    if not reading.get("ok"):
        alternative = _macmon_reading()
        if alternative.get("ok"):
            return alternative
    reading["fan_summary"] = _trim(fan_summary())
    return reading


def _trim(payload: Any, limit: int = 4000) -> Any:
    """Keep a health payload's shape but not its bulk: a receipt is read by a person."""

    if isinstance(payload, dict):
        return {
            key: _trim(value, limit)
            for key, value in sorted(payload.items())
            if not isinstance(value, str) or len(value) <= limit
        }
    if isinstance(payload, list):
        return [_trim(value, limit) for value in payload[:64]]
    if isinstance(payload, str) and len(payload) > limit:
        return payload[:limit] + "...truncated"
    return payload


# --- the receipt, and what makes one readable as a claim -----------------------------------

#: The fields a benchmark claim in this repo needs (plan item 23): hardware, model,
#: quantization, sampler, token count, profile, fan mode, date, commit — plus the GPU policy
#: block and the depth-table band the controller priced its rounds against.
REQUIRED_TOP_LEVEL = (
    "kind",
    "claim",
    "created_utc",
    "git_sha",
    "worktree_clean",
    "arm",
    "machine_attestation",
    "hardware",
    "model",
    "quantization",
    "sampler",
    "token_count",
    "profile",
    "fan_mode",
    "gpu_policy",
    "depth_table",
    "switches",
    "thermal",
    "runs",
    "fallback_counters",
    "verdict",
    "rehearsal_switches",
)
REQUIRED_RUN_KEYS = (
    "run",
    "prompt_tokens",
    "completion_tokens",
    "ttft_client_s",
    "ttft_server_s",
    "prefill_tok_s",
    "decode_tok_s",
    "peak_memory_bytes",
    "elapsed_s",
    "finish_reason",
    "thermal_before",
    "thermal_after",
    "counters_delta",
)
#: The band of item 11's constants a depth table was judged against must travel with the table.
REQUIRED_BAND_KEYS = (
    "plausible_first_max",
    "per_proposal_band",
    "fixed_shape_per_proposal",
    "provenance",
)


def receipt_name(arm: Arm) -> str:
    """A name that says which plan's machine it claims.  ``validate`` and ``write_receipt`` both
    refuse that name unless the machine attested itself, so a rehearsal can only ever be written
    as a rehearsal."""

    return f"inkling-m3ultra-{arm.stage}-{arm.arm_id}-{stamp_utc()}.json"


def claims_the_ultra(path: Path) -> bool:
    lowered = path.name.lower()
    return any(token in lowered for token in MEASURED_NAME_TOKENS)


def write_receipt(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    problems = validate_receipt(payload)
    if claims_the_ultra(path) and payload.get("claim") != "measured":
        problems.append(
            f"{path.name} names the M3 Ultra but its machine block does not attest one: "
            "rename it (…-rehearsal-…) or measure it on the Ultra itself"
        )
    if problems:
        raise ValueError("refusing to write an incomplete receipt: " + "; ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists; receipts are immutable, write a new one")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def validate_receipt(payload: dict[str, Any]) -> list[str]:
    """Every rule a receipt must satisfy before anyone reads a number out of it."""

    problems: list[str] = []
    missing = [key for key in REQUIRED_TOP_LEVEL if key not in payload]
    if missing:
        problems.append(f"missing fields: {', '.join(missing)}")
    if payload.get("kind") != "inkling_m3_ultra_arm":
        problems.append(f"kind is {payload.get('kind')!r}, not inkling_m3_ultra_arm")
    claim = payload.get("claim")
    if claim not in ("measured", "rehearsal", "refused"):
        problems.append(f"claim is {claim!r}, not measured/rehearsal/refused")

    attestation = payload.get("machine_attestation") or {}
    if not isinstance(attestation, dict) or "attested" not in attestation:
        problems.append("machine_attestation block is missing")
    elif claim == "measured" and attestation.get("attested") is not True:
        problems.append(
            "claim is measured but the machine does not attest an M3 Ultra: "
            + "; ".join(str(item) for item in attestation.get("refusals") or [])
        )

    switches = payload.get("switches")
    if not isinstance(switches, dict):
        problems.append("switches block is missing")
    else:
        if ARCH_OVERRIDE_ENV in switches:
            problems.append(
                f"{ARCH_OVERRIDE_ENV} is listed as an arm switch: it renames the machine, so an arm "
                "measured with it is not a measurement of this machine"
            )
        stage = str((payload.get("arm") or {}).get("stage") or "")
        if stage == "switches" and len(switches) != 1:
            problems.append(
                f"a switch arm changed {len(switches)} settings at once ({', '.join(sorted(switches))}): "
                "no number in it can be attributed"
            )
        if stage == "reference" and switches:
            problems.append("a reference arm carried switches: reference arms carry none")

    for key in ("hardware", "gpu_policy", "depth_table", "thermal"):
        block = payload.get(key)
        if not isinstance(block, dict):
            problems.append(f"{key} block is missing")
    policy = payload.get("gpu_policy") or {}
    if isinstance(policy, dict):
        authorizations = policy.get("lane_authorizations")
        if authorizations != []:
            problems.append(
                f"gpu_policy.lane_authorizations is {authorizations!r}: a receipt may carry the empty "
                "list, never an authorization (an authorization is a receipt, not a field)"
            )
    band = (payload.get("depth_table") or {}).get("round_cost_band") if isinstance(payload.get("depth_table"), dict) else None
    if not isinstance(band, dict):
        problems.append("depth_table.round_cost_band is missing: item 11 cannot be read without it")
    else:
        absent = [key for key in REQUIRED_BAND_KEYS if key not in band]
        if absent:
            problems.append(f"depth_table.round_cost_band is missing {', '.join(absent)}")

    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        problems.append("runs is empty: an arm with no run is not an arm")
    else:
        for run in runs:
            if not isinstance(run, dict):
                problems.append("a run is not an object")
                continue
            absent = [key for key in REQUIRED_RUN_KEYS if key not in run]
            if absent:
                problems.append(f"run {run.get('run')} is missing {', '.join(absent)}")
            if run.get("finish_reason") != "length":
                problems.append(
                    f"run {run.get('run')} finished {run.get('finish_reason')!r}, not length: "
                    "a truncated answer is not a decode measurement"
                )

    if not isinstance(payload.get("fallback_counters"), dict):
        problems.append("fallback_counters is missing: the declined lanes are the point of half these arms")

    verdict = payload.get("verdict")
    if isinstance(verdict, dict):
        if verdict.get("eligible") is True and verdict.get("reasons"):
            problems.append(
                "verdict says eligible while carrying objections: " + "; ".join(map(str, verdict["reasons"]))
            )
    else:
        problems.append("verdict block is missing")

    named = str(payload.get("receipt_path") or "")
    if named and claims_the_ultra(Path(named)) and claim != "measured":
        problems.append("a receipt named for the Ultra must claim measured, and only the Ultra may let it")
    return problems


def validate_path(path: Path) -> list[str]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"{path}: unreadable JSON ({type(error).__name__}: {error})"]
    if not isinstance(payload, dict):
        return [f"{path}: a receipt must be a JSON object"]
    problems = list(validate_receipt(payload))
    if claims_the_ultra(Path(path)) and payload.get("claim") != "measured":
        problems.append(
            f"{path.name} names the M3 Ultra but claims {payload.get('claim')!r}: no receipt may be "
            "named for a machine it did not come from"
        )
    return [f"{path}: {problem}" for problem in problems]


# --- the served model, and the machine's own numbers ----------------------------------------

#: The last request of every arm, fixed so the arms compare and a stranger can repeat them.
PROMPT_TAIL = (
    "Review this module for correctness and for the ordering of its teardown, then rewrite the "
    "one function that can still deadlock, keeping its public signature and its tests. Say what "
    "you changed and why, and name the test that would have caught the original ordering."
)
#: The filler.  Repeated to reach a width; the width actually served is read back from the
#: server's own metrics, never estimated here.
PROMPT_BLOCK = (
    "The session bank keeps a committed prefix per turn and re-prefills only what changed. "
    "The verify core compiles the draft chain once per shape, and the fallback counters say which "
    "stage took the library's own kernel instead of ours. A reader of this transcript should be "
    "able to tell, from the counters alone, which lane served each step of the answer."
)


def server_url(port: int, path: str) -> str:
    return f"http://127.0.0.1:{port}{path}"


def http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 60.0) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json", "accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def arm_environment(arm: Arm) -> dict[str, str]:
    """Exactly the arm's switches, on top of a clean environment.  One switch per arm is enforced
    here, not only in the table: a stray MTPLX_* inherited from the shell the driver was started
    from would be a second switch nobody wrote down."""

    environment = dict(os.environ)
    for name in list(environment):
        if name.startswith("MTPLX_") and not name.startswith(HARNESS_PREFIX):
            del environment[name]
    for name, value in arm.switches:
        environment[name] = value
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def boot_server(arm: Arm, port: int, log_path: Path) -> subprocess.Popen:
    pack_id = PACKS[arm.pack]["id"]
    local = local_pack_path(pack_id)
    if local is None and not downloads_allowed():
        raise RuntimeError(
            f"{pack_id} is not on this machine and {DOWNLOAD_ENV} is not set: refusing to measure "
            "an artifact the harness pulled during the window"
        )
    fan_mode = str(os.environ.get(FAN_MODE_ENV, "default")).strip().lower() or "default"
    if fan_mode not in FAN_MODES:
        raise RuntimeError(f"{FAN_MODE_ENV}={fan_mode!r} is not one of {FAN_MODES}")
    argv = [
        sys.executable,
        "-m",
        "mtplx.cli",
        "serve",
        "--model",
        local or pack_id,
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--yes",
        "--no-stats-footer",
        "--warmup-tokens",
        "0",
        "--fan-mode",
        fan_mode,
        "--temperature",
        str(SAMPLER["temperature"]),
        "--max-tokens",
        str(arm.max_tokens),
    ]
    if arm.context_window:
        argv += ["--context-window", str(arm.context_window)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("wb")
    # stdin is /dev/null and the group is its own: an inherited pipe hangs a harness child, and a
    # group is what the harness is allowed to signal (mistakes/, twice).
    return subprocess.Popen(
        argv,
        cwd=ROOT,
        env=arm_environment(arm),
        stdin=subprocess.DEVNULL,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def shutdown_server(process: subprocess.Popen) -> dict[str, Any]:
    report = {"pid": process.pid, "signalled": False, "exit_code": None}
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), 15)  # SIGTERM
            report["signalled"] = True
        except (ProcessLookupError, PermissionError):
            process.terminate()
        for _ in range(120):
            if process.poll() is not None:
                break
            time.sleep(1.0)
        else:
            try:
                os.killpg(os.getpgid(process.pid), 9)  # SIGKILL, last resort, own group only
            except (ProcessLookupError, PermissionError):
                process.kill()
    report["exit_code"] = process.poll()
    return report


def wait_for_health(process: subprocess.Popen, port: int, *, timeout: float = 1800.0) -> dict[str, Any]:
    """Wait for the daemon to answer, and re-read it.  A boot that dies is reported with its log,
    never as a timeout (mistakes/, a-harness-line-that-prints-rc-0-after-exactly-the-timeout-length)."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup with code {process.poll()}")
        try:
            health = http_json(server_url(port, "/health"), timeout=5.0)
            if health.get("ok"):
                return health
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(5.0)
            continue
        time.sleep(5.0)
    raise RuntimeError(f"no /health answer within {timeout}s on port {port}")


def wait_for_idle(port: int, *, timeout: float = 600.0) -> dict[str, Any]:
    """A width change re-prefills the banked session; the next arm starts on an idle daemon so its
    first token is not queued behind the last arm's postcommit (mistakes/, an-ab-runner-flipped-…)."""

    deadline = time.monotonic() + timeout
    health: dict[str, Any] = {}
    while time.monotonic() < deadline:
        health = http_json(server_url(port, "/health"), timeout=10.0)
        if int(health.get("active_requests") or 0) == 0:
            return health
        time.sleep(5.0)
    raise RuntimeError(f"daemon still serving after {timeout}s; refusing an arm measured behind it")


def cooldown_gate(
    baseline_c: float | None,
    *,
    minimum_s: float = MIN_COOLDOWN_S,
    maximum_s: float = MAX_COOLDOWN_S,
    tolerance_c: float = COOLDOWN_TOLERANCE_C,
    sleep: float = 15.0,
) -> dict[str, Any]:
    """Idle until the die is back at its starting value, and say what was actually reached."""

    started = time.monotonic()
    readings: list[dict[str, Any]] = []
    status = "sensorless"
    while True:
        reading = die_temperature()
        waited = time.monotonic() - started
        reading["waited_s"] = round(waited, 1)
        readings.append(reading)
        celsius = reading.get("celsius")
        if baseline_c is None or celsius is None:
            status = "sensorless"
            break
        if celsius <= baseline_c + tolerance_c and waited >= minimum_s:
            status = "recovered"
            break
        if waited >= maximum_s:
            status = "timeout"
            break
        time.sleep(sleep)
    return {
        "status": status,
        "baseline_celsius": baseline_c,
        "readings": readings[-8:],
        "waited_s": round(time.monotonic() - started, 1),
        "rule": (
            "idle until the die is back at its starting value, at least 120 s "
            "(mistakes/back-to-back-ab-arms-…-read-a-30-percent-thermal-throttle-as-a-policy-effect)"
        ),
    }


# --- one measured run ------------------------------------------------------------------------

def prompt_text(blocks: int) -> str:
    return (PROMPT_BLOCK + "\n\n") * max(1, int(blocks)) + PROMPT_TAIL


#: Calibration prompts carry this and arm prompts do not, so learning a width cannot pre-bank the
#: prompt whose cold prefill the arm is measuring.
CALIBRATION_MARKER = (
    "Calibration pass: this paragraph is not part of the transcript below and is never sent as "
    "part of a measured arm.\n\n"
)


def stream_chat(port: int, content: str, max_tokens: int, *, cold: bool = False) -> dict[str, Any]:
    """One streamed request, timed at the client: the first token is the first content or
    reasoning delta, not the moment prefill started (mistakes/, the-first-2-11-2-…-keyed-on-the-
    first-streamed-event).

    ``cold`` asks the daemon to bypass its session bank (``x-mtplx-cache-mode: bypass``, the same
    control the AIME runners use). A measured arm run must prefill the prompt it names: a width or a
    handover switch read on a restored prefix measures the restore, not the switch (measured on the
    Ultra on 2026-11-29, where an arm's "prefill" came back as 1 new token over 2.1 s and read as
    6.6 tok/s)."""

    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "max_tokens": int(max_tokens),
        **SAMPLER,
    }
    headers = {"content-type": "application/json", "accept": "application/json"}
    if cold:
        headers["x-mtplx-cache-mode"] = "bypass"
    request = urllib.request.Request(
        server_url(port, "/v1/chat/completions"),
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    started = time.perf_counter()
    first_token_s: float | None = None
    characters = 0
    finish_reason: str | None = None
    with urllib.request.urlopen(request, timeout=3600.0) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            frame = line[5:].strip()
            if frame == "[DONE]":
                break
            try:
                chunk = json.loads(frame)
            except ValueError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece and first_token_s is None:
                first_token_s = time.perf_counter()
            characters += len(piece)
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
    elapsed = time.perf_counter() - started
    return {
        "ttft_client_s": None if first_token_s is None else round(first_token_s - started, 4),
        "elapsed_client_s": round(elapsed, 4),
        "completion_characters": characters,
        "finish_reason": finish_reason,
    }


def server_metrics(port: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The daemon's own account of the request it just served: its per-request metrics row, its
    live health block, and the dashboard snapshot (which carries the window it really serves)."""

    snapshot = http_json(server_url(port, "/v1/mtplx/snapshot"), timeout=30.0)
    health = http_json(server_url(port, "/health"), timeout=30.0)
    latest = snapshot.get("latest") if isinstance(snapshot, dict) else None
    return (latest if isinstance(latest, dict) else {}, health, snapshot)


def counters_of(health: dict[str, Any]) -> dict[str, Any]:
    """The ``fallback.*`` / ``unfused.*`` counts the fast path is keeping (mtplx/models/inkling/
    fast/routes.py): a declined lane that is not counted is a lane nobody can find."""

    fast = (health.get("inkling_fast") or {}) if isinstance(health, dict) else {}
    process = fast.get("process") or {}
    return {
        str(name): int(value)
        for name, value in sorted(process.items())
        if isinstance(value, (int, float)) and str(name).startswith(("fallback.", "unfused.", "fused."))
    }


def counters_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    delta: dict[str, int] = {}
    for name in set(before) | set(after):
        change = int(after.get(name, 0)) - int(before.get(name, 0))
        if change:
            delta[name] = change
    return delta


def calibrate_width(port: int, arm: Arm) -> dict[str, Any]:
    """Learn this pack's marginal tokens per filler block from served widths, then size the arm's.

    A one-block probe overestimates, badly.  The blocks are identical text, so a tokenizer merges
    across their boundaries and the cost of the 114th block is not the cost of the first: measured
    on the Ultra on 2026-11-28, the first block read 144 prompt tokens and 114 blocks served 8845
    - 78 a block - so an arm aimed at 16384 landed 46% short and its own verdict refused it.
    Two served widths give the marginal price, one verification at the sized width confirms it,
    and the width a receipt states is the width the server reported.

    Every calibration prompt carries a marker the arm prompts do not: the bank matches a common
    prefix, and calibration must not pre-bank the arm's own prompt, because an arm's first run is
    its cold prefill.
    """

    def served(blocks: int) -> int:
        stream_chat(port, CALIBRATION_MARKER + prompt_text(blocks), 8)
        latest, _health, _snapshot = server_metrics(port)
        return int(latest.get("prompt_tokens") or 0)

    one = served(1)
    five = served(5)
    if one <= 0 or five <= 0:
        raise RuntimeError("the calibration requests reported no prompt_tokens; width cannot be sized")
    marginal = (five - one) / 4.0
    if marginal <= 0:
        marginal = float(one)
    fixed = max(0.0, one - marginal)
    blocks = max(1, int(round((arm.target_prompt_tokens - fixed) / marginal)))
    probe = served(blocks)
    corrected = False
    if probe > 0 and abs(probe - arm.target_prompt_tokens) > WIDTH_TOLERANCE * arm.target_prompt_tokens:
        blocks = max(1, int(round(blocks * arm.target_prompt_tokens / probe)))
        corrected = True
    verified = served(blocks)
    return {
        "one_block_prompt_tokens": one,
        "five_block_prompt_tokens": five,
        "marginal_tokens_per_block": round(marginal, 4),
        "fixed_overhead_tokens": round(fixed, 4),
        "blocks": blocks,
        "target_prompt_tokens": arm.target_prompt_tokens,
        "served_at_sized_width": probe,
        "corrected": corrected,
        "verified_at_final_width": verified,
        "calibration_completion_characters": 0,
    }


def measure_run(port: int, arm: Arm, blocks: int, run_number: int) -> dict[str, Any]:
    before = counters_of(http_json(server_url(port, "/health"), timeout=30.0))
    thermal_before = die_temperature()
    streamed = stream_chat(port, prompt_text(blocks), arm.max_tokens, cold=True)
    latest, health, _snapshot = server_metrics(port)
    thermal_after = die_temperature()
    after = counters_of(health)
    prompt_tokens = int(latest.get("prompt_tokens") or 0)
    completion_tokens = int(latest.get("completion_tokens") or 0)
    ttft_server = number(latest.get("ttft_s"))
    prefill_tok_s = number(latest.get("prefill_tok_s")) or number(latest.get("prompt_target_prefill_tok_s"))
    decode_tok_s = number(latest.get("decode_tok_s"))
    if decode_tok_s is None and streamed["elapsed_client_s"] > 0 and completion_tokens:
        decode_tok_s = round(completion_tokens / streamed["elapsed_client_s"], 4)
    return {
        "run": run_number,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_client_s": streamed["ttft_client_s"],
        "ttft_server_s": ttft_server,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "end_to_end_tok_s": number(latest.get("end_to_end_tok_s")),
        "elapsed_s": number(latest.get("elapsed_s")) or streamed["elapsed_client_s"],
        "elapsed_client_s": streamed["elapsed_client_s"],
        "peak_memory_bytes": int(latest.get("peak_memory_bytes") or 0) or None,
        "active_memory_bytes": int(latest.get("active_memory_bytes") or 0) or None,
        "wired_limit_bytes": int(latest.get("wired_limit_bytes") or 0) or None,
        "cache_hit": latest.get("cache_restore_time_s") is not None,
        # What the daemon actually prefilled for this request, and at what width: an arm that names a
        # chunk size has to be read at that chunk size, on a prompt it prefilled rather than restored.
        "new_prefill_tokens": number(latest.get("new_prefill_tokens")),
        "cached_tokens": number(latest.get("cached_tokens")),
        "cache_restore_time_s": number(latest.get("cache_restore_time_s")),
        "session_restore_mode": latest.get("session_restore_mode"),
        "prefill_chunk_size": latest.get("prefill_chunk_size"),
        "prefill_chunks": latest.get("prefill_chunks"),
        "finish_reason": latest.get("finish_reason") or streamed["finish_reason"],
        "completion_characters": streamed["completion_characters"],
        "request_id": latest.get("request_id"),
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
        "counters_before": before,
        "counters_after": after,
        "counters_delta": counters_delta(before, after),
    }


# --- the verdict, the receipt, and one group of arms in one boot ------------------------------

def arm_verdict(
    arm: Arm,
    attestation: dict[str, Any],
    runs: list[dict[str, Any]],
    cooldown: dict[str, Any],
) -> dict[str, Any]:
    """What this arm may be used to conclude.  A number that cannot be attributed to the switch is
    recorded, but it is not a verdict (mistakes/, back-to-back-ab-arms-…)."""

    reasons: list[str] = []
    if attestation.get("attested") is not True:
        reasons.append(
            "the machine did not attest an M3 Ultra: "
            + "; ".join(str(item) for item in attestation.get("refusals") or [])
        )
    decode = [float(run["decode_tok_s"]) for run in runs if run.get("decode_tok_s")]
    if not decode:
        reasons.append("no decode rate was recorded")
    elif len(decode) > 1:
        mean = sum(decode) / len(decode)
        if mean > 0 and (max(decode) - min(decode)) / mean > SPREAD_TOLERANCE:
            reasons.append(
                f"its own runs differ by more than {SPREAD_TOLERANCE:.0%} "
                f"({min(decode):.1f} to {max(decode):.1f} tok/s): an arm that does not repeat "
                "measures something else"
            )
    widths = [int(run["prompt_tokens"]) for run in runs if run.get("prompt_tokens")]
    if not widths:
        reasons.append("the daemon reported no prompt_tokens: the width is unknown")
    elif max(abs(value - arm.target_prompt_tokens) for value in widths) > WIDTH_TOLERANCE * arm.target_prompt_tokens:
        reasons.append(
            f"the prompt served {min(widths)}-{max(widths)} tokens against a target of "
            f"{arm.target_prompt_tokens}"
        )
    # A width or a handover switch is a statement about the prefill. Read it on a prompt the daemon
    # actually prefilled: an arm whose first run restored its prefix measures the restore (measured on
    # the Ultra on 2026-11-29, where a 64k arm's "prefill" was 1 new token in 2.1 s - 6.6 tok/s - and
    # the widths of the same table differed by 60x for that reason alone).
    for run in runs[:1]:
        prefilled = run.get("new_prefill_tokens")
        asked = int(run.get("prompt_tokens") or 0)
        if isinstance(prefilled, (int, float)) and asked and prefilled < 0.9 * asked:
            reasons.append(
                f"its first run restored {asked - int(prefilled)} of {asked} prompt tokens from the "
                "session bank instead of prefilling them: a width switch cannot be read from a "
                "restored prefix"
            )
    if any(run.get("finish_reason") != "length" for run in runs):
        reasons.append(
            "an answer was cut before its token budget: "
            + ", ".join(str(run.get("finish_reason")) for run in runs)
        )
    if not any(run.get("peak_memory_bytes") for run in runs):
        reasons.append("no peak memory recorded: item 17's wired question cannot be read from this arm")
    sensors = [
        value
        for run in runs
        for key in ("thermal_before", "thermal_after")
        for value in [(run.get(key) or {}).get("celsius")]
        if isinstance(value, (int, float))
    ]
    if len(sensors) < 2:
        reasons.append(
            "no die temperature was read before and after this arm: a difference here cannot be "
            "told apart from a throttle"
        )
    elif max(sensors) - min(sensors) > DRIFT_TOLERANCE_C:
        reasons.append(
            f"the die moved {max(sensors) - min(sensors):.1f} C across this arm, above the "
            f"{DRIFT_TOLERANCE_C} C an arm may drift and still be compared"
        )
    if cooldown.get("status") != "recovered":
        reasons.append(f"the cooldown before this arm ended {cooldown.get('status')}")
    if arm.switches and arm.baseline is None:
        reasons.append("a switch arm with no reference arm to compare with")
    return {"eligible": not reasons, "reasons": reasons}


def build_receipt(
    arm: Arm,
    *,
    machine: dict[str, Any],
    attestation: dict[str, Any],
    health: dict[str, Any],
    snapshot: dict[str, Any],
    runs: list[dict[str, Any]],
    calibration: dict[str, Any],
    cooldown: dict[str, Any],
    server_report: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    fast = health.get("inkling_fast") if isinstance(health.get("inkling_fast"), dict) else {}
    counters: dict[str, int] = {}
    for run in runs:
        for name, value in (run.get("counters_delta") or {}).items():
            counters[name] = counters.get(name, 0) + int(value)
    token_count = {
        "prompt_tokens": max((int(run.get("prompt_tokens") or 0) for run in runs), default=0),
        "completion_tokens": max((int(run.get("completion_tokens") or 0) for run in runs), default=0),
        "requested_completion_tokens": arm.max_tokens,
    }
    return {
        "kind": "inkling_m3_ultra_arm",
        # measured only when the machine said who it is; rehearsal is the CI's word, refused is this
        # harness saying "I am not standing on an M3 Ultra".
        "claim": "measured" if attestation.get("attested") else "refused",
        "created_utc": now_utc(),
        "git_sha": _git("rev-parse", "HEAD"),
        "worktree_clean": worktree_clean(),
        "receipt_path": "",
        "arm": arm.to_dict(),
        "machine_attestation": attestation,
        "hardware": _trim(machine),
        "model": local_pack_path(PACKS[arm.pack]["id"]) or health.get("model_path") or PACKS[arm.pack]["id"],
        "switch_pack_substitution": (
            {"planned": SWITCH_BASE_PACK, "measured": arm.pack}
            if arm.stage == "switches" and arm.pack != SWITCH_BASE_PACK
            else None
        ),
        "harness": {
            "widths_measured": selected_widths() + ([CAPACITY_WIDTH] if capacity_selected() else []),
            "fan_mode_passed_to_the_server": str(os.environ.get(FAN_MODE_ENV, "default")).strip().lower() or "default",
            "downloads_allowed": downloads_allowed(),
            "pack_env": os.environ.get(PACK_ENV) or None,
        },
        "pack_id": PACKS[arm.pack]["id"],
        "pack_artifact": {
            "requested": PACKS[arm.pack]["id"],
            "resolved": local_pack_path(PACKS[arm.pack]["id"]),
            "source": "local" if local_pack_path(PACKS[arm.pack]["id"]) else "catalog",
        },
        # /health's model id cannot carry a claim on this machine: measured 2026-11-28, it labelled
        # an Inkling server (backend_id inkling2_loop) as 'mtplx-qwen36-27b-native-mtp'.  It is
        # recorded as evidence of that defect, never as the model a receipt names.
        "health_reported_model_id": health.get("model"),
        "quantization": PACKS[arm.pack]["quantization"],
        "sampler": {
            "requested": dict(SAMPLER),
            "served": ((health.get("profile") or {}).get("sampler")) or {},
        },
        "token_count": token_count,
        "profile": _trim(health.get("profile") or {}),
        "fan_mode": health.get("fan_mode"),
        "thermal_pressure": _trim(health.get("thermal_pressure") or {}),
        "context_window": {
            "requested": arm.context_window,
            "served": snapshot.get("context_window") or health.get("context_window"),
            "served_execution_window": _trim(snapshot.get("served_execution_window") or {}),
        },
        "switches": {name: value for name, value in arm.switches},
        "rehearsal_switches": {
            ARCH_OVERRIDE_ENV: os.environ.get(ARCH_OVERRIDE_ENV) or "",
            FALLBACK_ROUTE_ENV: os.environ.get(FALLBACK_ROUTE_ENV) or "",
            "note": (
                f"{ARCH_OVERRIDE_ENV} renames the GPU MLX reports and is a rehearsal, never a "
                f"measurement; {FALLBACK_ROUTE_ENV} leaves the reported architecture alone and only "
                "routes this GPU down the M1-M4 lanes, which is a measurement of its own."
            ),
        },
        "gpu_policy": fast.get("machine") or machine.get("gpu_policy") or {},
        "depth_table": {
            "round_cost_band": fast.get("round_cost_band") or {},
            "round_cost_ms": fast.get("round_cost_ms"),
            "round_cost_detail": _trim(fast.get("round_cost_detail")),
            "depth_table_check": _trim(fast.get("depth_table_check")),
            "mode": fast.get("mode"),
            "stages": fast.get("stages"),
        },
        "inkling_attention": _trim(health.get("inkling_attention") or {}),
        "inkling_launch_limits": _trim(health.get("inkling_launch_limits") or {}),
        "prompt": {
            "tail_sha256": sha256_text(PROMPT_TAIL),
            "block_sha256": sha256_text(PROMPT_BLOCK),
            "calibration": calibration,
            "question": arm.question,
        },
        "cooldown": cooldown,
        "thermal": {
            # Was the fan mode this arm asked for actually verified on this Mac (mtplx.thermal):
            # a receipt that says max without the verification is a receipt about a guess.
            "asked": health.get("fan_mode") or "",
            "health_thermal": _trim(health.get("thermal") or {}),
            "desktop_mac": machine.get("desktop_mac"),
            "model_identifier": machine.get("model_identifier"),
            "in_desktop_mac_ledger": machine.get("in_desktop_mac_ledger"),
            "before_first_run": (runs[0].get("thermal_before") if runs else None),
            "after_last_run": (runs[-1].get("thermal_after") if runs else None),
        },
        "runs": runs,
        "fallback_counters": counters,
        "counters_final": counters_of(health),
        "server": server_report,
        "errors": errors,
        "verdict": arm_verdict(arm, attestation, runs, cooldown),
    }


def port_is_free(port: int) -> bool:
    """True when nothing answers on the port.  The harness never touches, adopts or kills a daemon
    it did not start (mistakes/, killing-the-mtplx-serve-wrapper-orphans-its-python-child… and the
    QA instance that adopted the founder's running daemon)."""

    import socket  # noqa: PLC0415

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def measurable_group(group: list[Arm]) -> tuple[list[Arm], list[dict[str, Any]]]:
    """The arms this machine can serve, and the ones it refuses, with the reason.

    A missing pack is not a measurement to be improvised during the window: pulling a 20 GB
    artifact between arms changes the machine under the run.
    """

    runnable: list[Arm] = []
    skipped: list[dict[str, Any]] = []
    for arm in group:
        pack_id = PACKS[arm.pack]["id"]
        if local_pack_path(pack_id) is None and not downloads_allowed():
            skipped.append({
                "arm_id": arm.arm_id,
                "pack_id": pack_id,
                "reason": f"not on this machine and {DOWNLOAD_ENV} is not set",
            })
        else:
            runnable.append(arm)
    return runnable, skipped


def run_group(group_name: str, out_dir: Path, port: int) -> int:
    """One server boot, the arms of its group in width order, one receipt per arm."""

    grouped = groups()
    if group_name not in grouped:
        print(f"unknown group {group_name!r}; groups: {', '.join(sorted(grouped))}", file=sys.stderr)
        return 2
    group = grouped[group_name]
    machine = collect_machine()
    attestation = machine_attestation(machine)
    group, skipped = measurable_group(group)
    print(json.dumps({"group": group_name, "machine_attestation": attestation, "arms_skipped": skipped}, sort_keys=True), flush=True)
    if not group:
        print(
            f"no arm of {group_name!r} can run here: none of its packs is on this machine and "
            f"{DOWNLOAD_ENV} is not set.",
            file=sys.stderr,
        )
        return 6
    if not attestation["attested"]:
        print(
            "refusing to measure: this is not the M3 Ultra 96 GB the plan's receipts are for. "
            f"{' ; '.join(attestation['refusals'])}. Run this on the Mac Studio, or run the CI "
            f"rehearsal ({ARCH_OVERRIDE_ENV}) and name its output a rehearsal.",
            file=sys.stderr,
        )
        return 4
    arm_first = group[0]
    if not port_is_free(port):
        print(f"port {port} is already answering; refusing to boot beside somebody else's daemon", file=sys.stderr)
        return 3
    # The daemon's log is evidence, and it sits beside the receipts it produced.
    log_path = out_dir / "logs" / f"inkling-m3ultra-{group_name}-serve.log"
    process = boot_server(arm_first, port, log_path)
    errors: list[str] = []
    exit_code = 0
    try:
        health = wait_for_health(process, port)
        baseline = die_temperature()
        print(json.dumps({"group_baseline": baseline}, sort_keys=True), flush=True)
        for arm in group:
            health = wait_for_idle(port)
            # The cooldown targets the value this boot started at, which is the rule the
            # mistakes ledger wrote down: idle until the die is back where it began.
            cooldown = cooldown_gate(baseline.get("celsius"))
            calibration = calibrate_width(port, arm)
            runs = [measure_run(port, arm, calibration["blocks"], index) for index in range(1, arm.runs + 1)]
            _latest, health, snapshot = server_metrics(port)
            receipt = build_receipt(
                arm,
                machine=machine,
                attestation=attestation,
                health=health,
                snapshot=snapshot,
                runs=runs,
                calibration=calibration,
                cooldown=cooldown,
                server_report={"pid": process.pid, "port": port, "log": str(log_path)},
                errors=errors,
            )
            path = write_receipt(out_dir / receipt_name(arm), receipt)
            receipt["receipt_path"] = str(path)
            print(
                json.dumps(
                    {
                        "arm": arm.arm_id,
                        "receipt": str(path),
                        "verdict": receipt["verdict"],
                        "decode_tok_s": [run.get("decode_tok_s") for run in runs],
                        "prefill_tok_s": [run.get("prefill_tok_s") for run in runs],
                        "ttft_s": [run.get("ttft_client_s") for run in runs],
                        "peak_memory_bytes": [run.get("peak_memory_bytes") for run in runs],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    except (RuntimeError, OSError, urllib.error.URLError, ValueError) as error:
        errors.append(f"{type(error).__name__}: {error}")
        print(f"arm stage failed: {errors[-1]}", file=sys.stderr)
        print(f"server log tail:\n{tail(log_path)}", file=sys.stderr)
        exit_code = 1
    finally:
        report = shutdown_server(process)
        print(json.dumps({"server_shutdown": report}, sort_keys=True), flush=True)
    return exit_code


def tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError as error:
        return f"(no log: {error})"


# --- commands that touch nothing ------------------------------------------------------------


def cmd_arms(stage: str | None) -> int:
    for arm in arms(stage):
        switches = ",".join(f"{name}={value}" for name, value in arm.switches) or "-"
        print(
            f"{arm.arm_id}\t{arm.stage}\t{arm.pack}\t{arm.width}\t{arm.target_prompt_tokens}\t"
            f"{arm.runs}x{arm.max_tokens}tok\tswitches={switches}\tbaseline={arm.baseline or '-'}\t{arm.question}"
        )
    return 0


def cmd_groups(stage: str | None) -> int:
    for name, group in groups(stage).items():
        print(f"{name}\t{len(group)} arms: " + ", ".join(arm.arm_id for arm in group))
    return 0


def cmd_preflight() -> int:
    machine = collect_machine()
    attestation = machine_attestation(machine)
    print(json.dumps({"machine_attestation": attestation, "gpu_policy": machine.get("gpu_policy")}, sort_keys=True, indent=2))
    if not attestation["attested"]:
        print(
            "preflight refuses this machine for the Ultra receipts: " + "; ".join(attestation["refusals"]),
            file=sys.stderr,
        )
        return 4
    return 0


def cmd_cooldown(minimum_s: float, maximum_s: float) -> int:
    start = die_temperature()
    gate = cooldown_gate(start.get("celsius"), minimum_s=minimum_s, maximum_s=maximum_s)
    print(json.dumps({"cooldown": gate, "start_reading": start}, sort_keys=True))
    if gate["status"] == "recovered":
        return 0
    if gate["status"] == "sensorless":
        print(
            "no die temperature available: the fixed wait was applied, but this run cannot support "
            "a policy verdict (mistakes/, back-to-back-ab-arms-…)",
            file=sys.stderr,
        )
        return 2
    return 1


def cmd_validate(paths: list[Path]) -> int:
    problems: list[str] = []
    for path in paths:
        found = sorted(Path(path).glob("inkling-m3ultra-*.json")) if Path(path).is_dir() else [Path(path)]
        if not found:
            problems.append(f"{path}: no inkling-m3ultra-*.json receipts found")
        for candidate in found:
            problems.extend(validate_path(candidate))
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"validated {sum(1 for _ in paths)} path(s), {len(problems)} problem(s)")
    return 1 if problems else 0


# --- the self-check: the rules, tested without a machine of any kind --------------------------

_ULTRA_BLOCK = {
    "chip": "Apple M3 Ultra",
    "apple_silicon_generation": "m3",
    # Read on the machine itself, 2026-11-28 (studio01): the plan's first draft said Mac16,x and
    # 80 cores, the Mac Studio says Mac15,14 and 60.
    "model_identifier": "Mac15,14",
    "gpu_architecture": M3_ULTRA_ARCH,
    "gpu_architecture_provenance": "metal",
    "gpu_variant": "d",
    "gpu_is_ultra": True,
    "gpu_cores": 60,
    "unified_memory_bytes": 96 * 1024**3,
    "desktop_mac": True,
    "in_desktop_mac_ledger": True,
    ARCH_OVERRIDE_ENV: "",
}
_M5_BLOCK = {**_ULTRA_BLOCK, "chip": "Apple M5", "apple_silicon_generation": "m5", "gpu_architecture": "applegpu_g17g", "gpu_variant": "g", "gpu_is_ultra": False, "gpu_cores": 10, "unified_memory_bytes": 32 * 1024**3}


def _synthetic_runs(prompt_tokens: int = 16384) -> list[dict[str, Any]]:
    return [
        {
            "run": 1,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 512,
            "ttft_client_s": 1.9,
            "ttft_server_s": 1.85,
            "prefill_tok_s": 2300.0,
            "decode_tok_s": 100.0,
            "peak_memory_bytes": 23 * 1024**3,
            "elapsed_s": 7.0,
            "finish_reason": "length",
            "thermal_before": {"ok": True, "celsius": 38.0, "sensor": "TCTh"},
            "thermal_after": {"ok": True, "celsius": 41.0, "sensor": "TCTh"},
            "counters_delta": {"fallback.nax_profile.no_matrix_units": 48},
        }
    ]


def _synthetic_receipt(arm: Arm, block: dict[str, Any], *, claim: str = "measured", band: dict[str, Any] | None = None) -> dict[str, Any]:
    attestation = machine_attestation(block)
    runs = _synthetic_runs(arm.target_prompt_tokens)
    return {
        "kind": "inkling_m3_ultra_arm",
        "claim": claim,
        "created_utc": now_utc(),
        "git_sha": "0" * 40,
        "worktree_clean": True,
        "arm": arm.to_dict(),
        "machine_attestation": attestation,
        "hardware": dict(block),
        "model": PACKS[arm.pack]["id"],
        "quantization": PACKS[arm.pack]["quantization"],
        "sampler": dict(SAMPLER),
        "token_count": {"prompt_tokens": runs[0]["prompt_tokens"], "completion_tokens": 512},
        "profile": {"name": "sustained"},
        "fan_mode": "max",
        "gpu_policy": {"lane_authorizations": [], "architecture": M3_ULTRA_ARCH, "is_ultra": True},
        "depth_table": {"round_cost_band": band if band is not None else {"plausible_first_max": 2.0, "per_proposal_band": [0.1, 0.3], "fixed_shape_per_proposal": 0.2, "provenance": "measured on M5 Max loads"}},
        "switches": {name: value for name, value in arm.switches},
        "thermal": {"before_first_run": runs[0]["thermal_before"], "after_last_run": runs[0]["thermal_after"]},
        "runs": runs,
        "fallback_counters": {"fallback.nax_profile.no_matrix_units": 48},
        "rehearsal_switches": {ARCH_OVERRIDE_ENV: "", FALLBACK_ROUTE_ENV: ""},
        "verdict": arm_verdict(arm, attestation, runs, {"status": "recovered"}),
    }


def self_check() -> int:
    """Run every rule against invented blocks.  No MLX, no model, no server, no GPU.

    The arm table is checked as *planned*: a window that narrowed the widths would otherwise
    fail an ordering rule it did not break (a 16k-only window holds no 64k handover arm).
    """

    failures: list[str] = []
    narrowed = {name: os.environ.pop(name, None) for name in (WIDTHS_ENV, PACK_ENV, DOWNLOAD_ENV, ARMS_ENV)}

    def expect(condition: bool, label: str) -> None:
        if not condition:
            failures.append(label)

    ultra = machine_attestation(dict(_ULTRA_BLOCK))
    expect(ultra["attested"] is True, f"a real Ultra block was refused: {ultra['refusals']}")
    m5 = machine_attestation(dict(_M5_BLOCK))
    expect(m5["attested"] is False, "an M5 block was attested as an Ultra")
    renamed = machine_attestation({**_ULTRA_BLOCK, ARCH_OVERRIDE_ENV: M3_ULTRA_ARCH})
    expect(renamed["attested"] is False, f"{ARCH_OVERRIDE_ENV} was allowed to attest a machine")
    few_cores = machine_attestation({**_ULTRA_BLOCK, "gpu_cores": 40})
    expect(few_cores["attested"] is False, "a 40-core Ultra (an M3 Max class read) was attested")
    other_configuration = machine_attestation({**_ULTRA_BLOCK, "gpu_cores": 80})
    expect(other_configuration["attested"] is True, f"the 80-core Ultra configuration was refused: {other_configuration['refusals']}")

    plan = arms()
    reference = [arm for arm in plan if arm.stage == "reference"]
    switching = [arm for arm in plan if arm.stage == "switches"]
    capacity = [arm for arm in plan if arm.stage == "capacity"]
    expect(len(reference) == len(PACKS) * len(WIDTHS), "the reference stage is not every pack at every width")
    expect(all(not arm.switches for arm in reference), "a reference arm carries a switch")
    expect([arm.width for arm in reference][:4] == list(WIDTHS), "the widths are not measured 4k, 16k, 64k, 256k")
    expect(all(len(arm.switches) == 1 for arm in switching), "a switch arm changes more than one setting")
    expect(all(ARCH_OVERRIDE_ENV not in dict(arm.switches) for arm in plan), f"{ARCH_OVERRIDE_ENV} appears as an arm switch")
    by_id = {arm.arm_id: arm for arm in plan}
    for arm in switching:
        base = by_id.get(arm.baseline or "")
        expect(base is not None and base.pack == arm.pack and base.width == arm.width, f"{arm.arm_id} has no like-for-like reference arm")
    expect([arm.arm_id for arm in switching][:3] == ["sw-chunk-512", "sw-chunk-2048", "sw-chunk-4096"], "4.2 step 3 (widths) is not the first switch stage")
    expect([arm.arm_id for arm in switching].index("sw-prompt-sync") < [arm.arm_id for arm in switching].index("sw-fallback-route"), "4.2 step 4 (handover) does not precede step 5 (lanes)")
    expect(all(arm.context_window == CAPACITY_CONTEXT_TOKENS for arm in capacity), "a capacity arm does not name the 1,048,576-token window explicitly")

    grouped = groups()
    expect(len(groups("reference")) == len(PACKS), "the reference stage is not one boot per pack")
    expect(all(len(group) >= 1 for group in grouped.values()), "an empty group")
    for name, value in narrowed.items():
        if value is not None:
            os.environ[name] = value

    good = _synthetic_receipt(switching[0], dict(_ULTRA_BLOCK))
    expect(good["claim"] == "measured", "an attested synthetic receipt did not claim measured")
    expect(validate_receipt(good) == [], f"a correct synthetic receipt was rejected: {validate_receipt(good)}")
    two_switches = dict(good, switches={"MTPLX_PREFILL_CHUNK_SIZE": "4096", "MTPLX_INKLING_PROMPT_SYNC": "1"})
    expect(bool([problem for problem in validate_receipt(two_switches) if "at once" in problem]), "two switches in one arm were accepted")
    no_band = {**good, "depth_table": {"round_cost_band": {"provenance": "measured on M5 Max loads"}}}
    expect(bool([problem for problem in validate_receipt(no_band) if "round_cost_band is missing" in problem]), "a depth table without its band was accepted")
    unauthorized = {**good, "gpu_policy": {**good["gpu_policy"], "lane_authorizations": ["prompt_flash"]}}
    expect(bool([problem for problem in validate_receipt(unauthorized) if "lane_authorizations" in problem]), "a receipt carrying a lane authorization was accepted")
    lying = {**good, "machine_attestation": machine_attestation(dict(_M5_BLOCK))}
    expect(bool([problem for problem in validate_receipt(lying) if "does not attest" in problem]), "a claim of measured on an M5 was accepted")
    rehearsal_named = {**good, "claim": "rehearsal", "machine_attestation": machine_attestation(dict(_M5_BLOCK))}
    scratch = Path(sys.argv[0]).resolve().parent  # never written to: the refusal is the point
    try:
        write_receipt(scratch / "inkling-m3ultra-rehearsal-probe.json", rehearsal_named)
        failures.append("a receipt named for the Ultra was written without attestation")
    except ValueError as error:
        expect("names the M3 Ultra" in str(error), f"the naming refusal did not fire: {error}")
    except OSError as error:  # a scratch directory that cannot be written is not the rule's failure
        print(f"(naming probe skipped: {error})")

    print(
        f"arms planned: {len(plan)} ({len(reference)} reference, {len(switching)} switch, "
        f"{len(capacity)} capacity)"
    )
    if failures:
        for failure in failures:
            print(f"self-check failed: {failure}", file=sys.stderr)
        return 1
    print("self-check ok: arm table, attestation and receipt rules hold; no GPU, model or server was touched")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inkling_m3_ultra_receipt.py",
        description=(
            "Inkling 2 Mini measurement harness for an M3 Ultra 96 GB Mac Studio: plan item 23 and "
            "the order of docs/plans/m3-ultra-96gb.md section 4.2.  arms/groups/validate/--self-check "
            "touch no GPU; preflight and arm run on the Ultra only."
        ),
    )
    parser.add_argument("--self-check", action="store_true", help="test the harness's own rules, no GPU")
    sub = parser.add_subparsers(dest="action")
    for name, help_text in (
        ("arms", "list the planned arms"),
        ("groups", "list the arms grouped by one server boot"),
        ("preflight", "ask this machine whether it is the Ultra the receipts are named for"),
    ):
        entry = sub.add_parser(name, help=help_text)
        if name in ("arms", "groups"):
            entry.add_argument("--stage", choices=STAGES, default=None)
    arm_p = sub.add_parser("arm", help="run one group of arms against one server boot (the Ultra only)")
    arm_p.add_argument("--group", required=True)
    arm_p.add_argument("--port", type=int, default=int(os.environ.get("MTPLX_M3ULTRA_PORT", "18931")))
    arm_p.add_argument("--out", type=Path, default=Path(os.environ.get("MTPLX_M3ULTRA_RECEIPT_DIR", str(ROOT / "benchmarks" / "results"))))
    cooldown_p = sub.add_parser("cooldown", help="idle until the die sensors are back at their starting value")
    cooldown_p.add_argument("--min-wait", type=float, default=MIN_COOLDOWN_S)
    cooldown_p.add_argument("--max-wait", type=float, default=MAX_COOLDOWN_S)
    validate_p = sub.add_parser("validate", help="check receipts against every rule in this file")
    validate_p.add_argument("paths", nargs="+", type=Path)

    arguments = parser.parse_args(argv)
    if arguments.self_check:
        return self_check()
    if arguments.action == "arms":
        return cmd_arms(arguments.stage)
    if arguments.action == "groups":
        return cmd_groups(arguments.stage)
    if arguments.action == "preflight":
        return cmd_preflight()
    if arguments.action == "arm":
        return run_group(arguments.group, Path(arguments.out), int(arguments.port))
    if arguments.action == "cooldown":
        return cmd_cooldown(float(arguments.min_wait), float(arguments.max_wait))
    if arguments.action == "validate":
        return cmd_validate(list(arguments.paths))
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
