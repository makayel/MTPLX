"""What kind of GPU this Mac has, and what may honestly be concluded from it.

Why this module exists.  ``mtplx/hardware.py`` has said since 2.10 that an M3
Ultra "should be treated as a high-bandwidth GPU path, not an M5 TensorOps
path", and nothing ever read that sentence.  Every Inkling lane compared a bare
generation number (``gpu_generation() < 17`` in ``models/inkling/fast/library_gemm.py``,
``nax_profile.py``, ``fast/read.py``), so an M3 Ultra — 80 GPU cores and
819 GB/s of unified memory bandwidth — was classified, gated, reported and
refused exactly like a 10-core M3.  A refusal that says only "no matrix units"
cannot tell an owner whether their machine is slow or merely unmeasured, and a
width or memory decision cannot key on anything but the generation.

What the class comes from.  The Metal architecture string MLX reports
(``mx.device_info`` → ``applegpu_g17s``, overridable with ``MLX_METAL_GPU_ARCH``,
which is what ``MTPLX_FORCE_GPU_FAMILY_FALLBACK`` uses): the last two digits are
the GPU generation and the final letter the variant this build knows how to read.
Never the marketing name on the box — names are what the vendor prints, the
architecture is what the compiler targeted.  The letters seen so far, with the
evidence this repo actually holds:

* ``d`` the dual-die Ultra parts: an M3 Ultra is ``applegpu_g15d``
  (``mtplx/kernels/hc_verify_read.py`` refuses it by class, and
  ``tests/test_nax_detect.py`` pins that tuple).
* ``p`` the phone parts, which need a newer generation for the tensor units
  (``mtplx/nax_detect.py``).
* ``s`` and ``g`` the single-die parts.  An M1 to M4 report ``s``
  (``tests/test_nax_detect.py``, the ``#504`` doctor output), an M5 Max reports
  ``s`` (``models/inkling/attention.py``'s ``_PREFILL_TRIAL_DEVICE``), and this
  build's M5 base reports ``g``.  The two letters are treated alike because this
  repo has never measured a difference between them; treating ``g`` as an
  unknown class would push a shipping Mac onto the oldest path.

What bandwidth is for.  ``published_bandwidth_gb_s`` is a vendor figure, tagged
with its provenance, and it exists only so a refusal can describe the machine
that is refusing.  **It authorizes nothing.**  A lane opens on a receipt measured
on that machine (``models/inkling/attention.py``'s ``_MEASURED_RANGES``,
``hc_verify_read.device_route``), never on a datasheet: publishing a number is
not measuring a Mac.  See ``docs/plans/m3-ultra-96gb.md`` §3, "aucune lane
activée sans preuve".

This module imports no MLX.  The hardware truth is read through
``mtplx.nax_detect`` on demand, so ``mtplx doctor`` and the CLI keep running on
a machine whose MLX is broken (``tests/test_no_mlx_imports.py``).
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

#: ``applegpu_g<generation><variant>``, the architecture string MLX reports.
_GPU_ARCH_RE = re.compile(r"applegpu_g(\d{2})([a-z])", re.IGNORECASE)

#: The variant letters this build knows.  Anything else fails closed.
GPU_VARIANTS = frozenset({"g", "s", "d", "p"})

#: ``d`` — the dual-die Ultra parts (M3 Ultra is ``applegpu_g15d``).
ULTRA_VARIANT = "d"

#: ``p`` — the phone parts, which need their own generation floor.
PHONE_VARIANT = "p"

#: Generations the Metal 4 tensor units (NAX) exist from, per MLX 0.31.2 and
#: 0.32.2 ``is_nax_available`` and mirrored by ``mtplx/nax_detect.py``.
TENSOR_UNITS_GENERATION = 17
TENSOR_UNITS_GENERATION_PHONE = 18

#: Vendor bandwidth figures, keyed by the exact part designation, normalized to
#: lower case with the generation and its class word ("m3 ultra", "m5 max").
#: Deliberately sparse, and deliberately keyed on the part rather than on
#: ``(generation, variant)``: the variant letter separates the dual-die Ultra
#: parts from the rest, but an M5 Max and an M5 base both report a single-die
#: letter, so a table keyed on generation alone would hand this build's 10-core
#: M5 a bandwidth number that belongs to a 32-core Max.  A missing key means
#: "this build has no figure for that part", which is the honest answer for an
#: M2 Ultra or an M4 Ultra today.  ``(17, "s")`` carries the number
#: ``mtplx/hardware.py`` has reported as ``memory_bandwidth_class_gb_s`` since it
#: existed; ``m3 ultra`` is Apple's 819 GB/s figure, added by
#: ``docs/plans/m3-ultra-96gb.md`` item 1 and tagged ``published`` because it has
#: never been measured on such a machine here.
PUBLISHED_MEMORY_BANDWIDTH_GB_S: dict[str, int] = {
    "m3 ultra": 819,
    "m5 max": 614,
}

#: At or above this, a machine is a high-bandwidth GPU path: worth measuring the
#: lanes a low-core part would not pay for.  Chosen from the two figures above
#: (M3 Ultra 819, M5 Max 614) and the M3 Max 400 they are both well above, so an
#: Ultra is never confused with a Max by width alone.
HIGH_BANDWIDTH_GB_S = 600


@dataclass(frozen=True)
class GpuPolicy:
    """The GPU facts a policy decision may key on, with their provenance.

    Nothing here opens a lane.  ``report()["lane_authorizations"]`` is always
    empty: an authorization is a receipt recorded against this exact
    ``(architecture, macOS, MLX, pack)`` tuple, never a field of a table.
    """

    #: The architecture string as read, e.g. ``applegpu_g15d``; None when the
    #: machine could not be read at all.
    architecture: str | None = None
    #: How the architecture was obtained: ``metal`` (MLX reported it), ``env``
    #: (``MLX_METAL_GPU_ARCH``, including the rehearsal switch), ``name``
    #: (inferred from a marketing chip name — the weakest reading there is), or
    #: ``none``.
    architecture_provenance: str = "none"
    #: GPU generation, 0 when unknown.
    generation: int = 0
    #: Variant letter, None when unknown.
    variant: str | None = None
    #: Ultra-class part (dual die).
    is_ultra: bool = False
    #: The part carries Metal 4 tensor units at its generation.  This is the
    #: hardware truth; the route a lane actually takes is
    #: ``mtplx.nax_detect.nax_available()``, which also honors the rehearsal
    #: switch and the macOS floor.
    tensor_units_by_architecture: bool = False
    #: The designation the vendor figures are keyed on ("m3 ultra", "m5 max",
    #: "m5"); "" when the name carries no generation.
    part: str = ""
    #: Vendor figure in GB/s, None when this build has none for this part.
    published_bandwidth_gb_s: int | None = None
    #: ``published`` when a vendor figure is carried, else ``none``.  There is no
    #: ``measured`` value here yet: measuring happens in a receipt, not a table.
    bandwidth_provenance: str = "none"
    #: High-bandwidth path by the published figure — a reason to measure, never
    #: a reason to enable.
    is_high_bandwidth: bool = False
    #: GPU core count when known (80 on an M3 Ultra), carried so a policy can
    #: key on it without re-reading system_profiler.
    gpu_cores: int | None = None
    #: Why this reading failed, when it did.  Printed, not swallowed.
    unknown_reason: str | None = None

    def describe(self) -> str:
        """One line naming the machine, for a refusal or a health report."""

        if self.variant is None:
            return f"unknown GPU ({self.unknown_reason or 'no architecture read'})"
        bandwidth = (
            f"{self.published_bandwidth_gb_s} GB/s published"
            if self.published_bandwidth_gb_s
            else "no published bandwidth"
        )
        units = "tensor units" if self.tensor_units_by_architecture else "no tensor units"
        machine = self.architecture or self.part or "unnamed part"
        return (
            f"{machine}: generation {self.generation}, "
            f"{'Ultra-class' if self.is_ultra else 'single-die-class'}, {units}, {bandwidth}"
        )

    def report(self) -> dict[str, Any]:
        """The facts as a JSON-ready mapping, for ``inspect_hardware`` and ``doctor``."""

        return {
            "part": self.part,
            "architecture": self.architecture,
            "architecture_provenance": self.architecture_provenance,
            "generation": self.generation,
            "variant": self.variant,
            "is_ultra": self.is_ultra,
            "tensor_units_by_architecture": self.tensor_units_by_architecture,
            "published_memory_bandwidth_gb_s": self.published_bandwidth_gb_s,
            "memory_bandwidth_provenance": self.bandwidth_provenance,
            "is_high_bandwidth": self.is_high_bandwidth,
            "gpu_cores": self.gpu_cores,
            "lane_authorizations": [],
            "unknown_reason": self.unknown_reason,
            "summary": self.describe(),
        }


def parse_gpu_architecture(architecture: Any) -> tuple[int, str] | None:
    """``(generation, variant)`` from a Metal architecture string; None when unparsable."""

    if not isinstance(architecture, str):
        return None
    match = _GPU_ARCH_RE.search(architecture.strip())
    if match is None:
        return None
    generation, variant = int(match.group(1)), match.group(2).lower()
    if variant not in GPU_VARIANTS:
        return None
    return generation, variant


def part_name(chip: Any) -> str:
    """The chip designation this build keys its vendor figures on.

    ``"Apple M3 Ultra"`` and ``"Apple M3 Ultra Max"``-looking noise both land on
    ``m3 ultra``; a bare ``"Apple M5"`` lands on ``m5``, which no published figure
    is claimed for.  Lower case, generation first, one class word.
    """

    lowered = str(chip or "").strip().lower()
    generation = re.search(r"\bm(\d{1,2})\b", lowered)
    if generation is None:
        return ""
    for klass in ("ultra", "max", "pro"):
        if klass in lowered:
            return f"m{generation.group(1)} {klass}"
    return f"m{generation.group(1)}"


def variant_from_chip_name(chip: Any) -> str | None:
    """The variant a marketing chip name implies, or None.

    The weakest reading this module offers, used only when the Metal
    architecture is unavailable (a broken MLX, a non-Darwin host, a report built
    from ``system_profiler`` alone).  It names the part, not the GPU the compiler
    targeted, so ``architecture_provenance`` must say ``name``.
    """

    lowered = str(chip or "").strip().lower()
    if not lowered:
        return None
    if "ultra" in lowered:
        return ULTRA_VARIANT
    if any(word in lowered for word in (" max", " pro", " m1", " m2", " m3", " m4", " m5")):
        return "s"
    return None


def published_bandwidth_gb_s(part_name: Any) -> int | None:
    """The vendor figure this build carries for an exact part designation; else None.

    A part named without its class word ("Apple M5") finds no key on purpose: the
    figure belongs to the part the vendor published it for, not to the generation
    that name shares with other parts.
    """

    return PUBLISHED_MEMORY_BANDWIDTH_GB_S.get(str(part_name or "").strip().lower())


def tensor_units_at(generation: int, variant: str | None) -> bool:
    """Would a part of this (generation, variant) carry the Metal 4 tensor units?

    The same rule ``mtplx/nax_detect.py`` mirrors from MLX.  It ignores the macOS
    floor and the rehearsal switch on purpose: this answers what the silicon is,
    ``nax_available()`` answers what this process may route to.
    """

    if not generation or not variant:
        return False
    return generation >= (TENSOR_UNITS_GENERATION_PHONE if variant == PHONE_VARIANT else TENSOR_UNITS_GENERATION)


def policy_for(
    architecture: Any = None,
    *,
    chip: Any = None,
    gpu_cores: Any = None,
    architecture_provenance: str | None = None,
) -> GpuPolicy:
    """Build the policy from an architecture string, falling back to the chip name.

    ``architecture_provenance`` says how the caller obtained the string when it is
    not this process's own MLX: ``mtplx/hardware.py`` reads it through MLX and
    passes ``metal``, a test passes what it is pretending to be, and
    ``mtplx.thermal`` passes the model identifier it detected without ever asking
    a GPU (``name``), because a fan curve must work on a Mac whose MLX is broken.
    Without that label the fallback is labelled ``name``, which is the weakest
    reading there is and must never be mistaken for a device read.

    Fails closed: an unparsable architecture with no usable name yields an
    unknown policy with a printed reason, which every caller must treat as the
    oldest path.
    """

    cores: int | None
    try:
        cores = int(gpu_cores) if gpu_cores else None
    except (TypeError, ValueError):
        cores = None
    designation = part_name(chip)

    parsed = parse_gpu_architecture(architecture)
    if parsed is not None:
        generation, variant = parsed
        override = os.environ.get("MLX_METAL_GPU_ARCH", "").strip()
        source = architecture_provenance or ("env" if override and str(architecture).strip() == override else "metal")
        return _policy(generation, variant, str(architecture).strip(), source, cores, designation)
    if architecture not in (None, ""):
        name_variant = variant_from_chip_name(chip)
        generation = _generation_from_chip_name(chip)
        if name_variant and generation:
            return _policy(generation, name_variant, None, architecture_provenance or "name", cores, designation)
        return GpuPolicy(
            part=designation,
            architecture=str(architecture),
            architecture_provenance="none",
            gpu_cores=cores,
            unknown_reason=f"unparsable GPU architecture {str(architecture)!r}",
        )
    name_variant = variant_from_chip_name(chip)
    generation = _generation_from_chip_name(chip)
    if name_variant and generation:
        return _policy(generation, name_variant, None, architecture_provenance or "name", cores, designation)
    return GpuPolicy(
        part=designation,
        gpu_cores=cores,
        unknown_reason="no GPU architecture read and no usable chip name",
    )


def _generation_from_chip_name(chip: Any) -> int:
    """The M-series number in a chip name ("Apple M3 Ultra" is 3), 0 when absent.

    A chip number is not a GPU generation: the repo's own mapping puts M3 at GPU
    generation 15 and M5 at 17 (``tests/test_nax_detect.py``).  Only used to fill
    a name-derived policy, which is already labelled ``name`` provenance.
    """

    match = re.search(r"\bm(\d{1,2})\b", str(chip or ""), re.IGNORECASE)
    if match is None:
        return 0
    number = int(match.group(1))
    return number + 12 if 1 <= number <= 5 else 0


def _policy(
    generation: int,
    variant: str,
    architecture: str | None,
    provenance: str,
    cores: int | None,
    designation: str,
) -> GpuPolicy:
    bandwidth = published_bandwidth_gb_s(designation)
    return GpuPolicy(
        part=designation,
        architecture=architecture,
        architecture_provenance=provenance,
        generation=generation,
        variant=variant,
        is_ultra=variant == ULTRA_VARIANT,
        tensor_units_by_architecture=tensor_units_at(generation, variant),
        published_bandwidth_gb_s=bandwidth,
        bandwidth_provenance="published" if bandwidth else "none",
        is_high_bandwidth=bool(bandwidth and bandwidth >= HIGH_BANDWIDTH_GB_S),
        gpu_cores=cores,
    )


@lru_cache(maxsize=1)
def chip_name() -> str:
    """What this Mac calls its own part, read once per process.

    Needed because the Metal architecture names the GPU variant and nothing else:
    ``applegpu_g15d`` says Ultra-class, but the published bandwidth belongs to a
    named part, and a policy built without the name describes the silicon without
    describing the machine.  Read lazily and cached: a fan curve or a /health poll
    must not pay a sysctl per call.
    """

    if platform.system() != "Darwin":
        return ""
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def current_policy(*, chip: Any = None, gpu_cores: Any = None) -> GpuPolicy:
    """This process's GPU policy, read from MLX and from what the Mac names itself.

    MLX is imported here, not at module scope, so importing ``mtplx.gpu_policy``
    stays safe on a machine whose MLX is broken.  A failure to read the device
    becomes an unknown policy with the reason, never an exception.
    """

    chip = chip or chip_name()
    architecture: Any = os.environ.get("MLX_METAL_GPU_ARCH") or None
    if architecture is None:
        try:
            from mtplx.nax_detect import gpu_architecture

            architecture = gpu_architecture()
        except Exception as error:  # a broken device read is a fact to report, not a crash
            fallback = policy_for(None, chip=chip, gpu_cores=gpu_cores)
            reason = f"GPU architecture read failed: {type(error).__name__}"
            if fallback.variant is None:
                return replace(fallback, unknown_reason=reason)
            return fallback
    return policy_for(architecture, chip=chip, gpu_cores=gpu_cores)


__all__ = [
    "GpuPolicy",
    "GPU_VARIANTS",
    "HIGH_BANDWIDTH_GB_S",
    "PUBLISHED_MEMORY_BANDWIDTH_GB_S",
    "PHONE_VARIANT",
    "TENSOR_UNITS_GENERATION",
    "TENSOR_UNITS_GENERATION_PHONE",
    "ULTRA_VARIANT",
    "current_policy",
    "chip_name",
    "parse_gpu_architecture",
    "part_name",
    "policy_for",
    "published_bandwidth_gb_s",
    "tensor_units_at",
    "variant_from_chip_name",
]
