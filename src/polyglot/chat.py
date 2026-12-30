"""Interactive REPL helpers for `polyglot chat`: readline, Tab toggling, multi-checkpoint `/cp`, and dynamic VRAM/RAM swapping."""

from __future__ import annotations

import gc
import math
import os
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel

from polyglot.config import InferenceConfig

TARGET_MODES: tuple[str, ...] = ("auto", "en", "da")
DEFAULT_CHECKPOINT_ROOT: Path = Path("checkpoints")
DEFAULT_HISTORY_PATH: Path = Path.home() / ".polyglot_chat_history"
DEFAULT_HISTORY_LENGTH: int = 1000

_MIB = 1024 * 1024
_TAB_SENTINEL = "\u200b"  # Zero-width space sentinel for stdlib readline fallback
_ANSI_RESET = "\033[0m"
_ANSI_BOLD_CYAN = "\033[1;36m"
_MODE_ANSI_COLORS: dict[str, str] = {
    "auto": "\033[1;36m",  # bold cyan
    "en": "\033[1;32m",    # bold green
    "da": "\033[1;33m",    # bold yellow
}


def validate_target_mode(mode: str) -> str:
    """Validate and normalize a chat target language mode (`auto`, `en`, `da`)."""
    normalized = mode.strip().lower()
    if normalized not in TARGET_MODES:
        valid = ", ".join(repr(m) for m in TARGET_MODES)
        raise ValueError(f"Invalid target mode {mode!r}; expected one of {valid}.")
    return normalized


def cycle_target_mode(current: str, step: int = 1) -> str:
    """Return the next (or previous) target language mode in `auto -> en -> da -> auto`."""
    normalized = validate_target_mode(current)
    idx = TARGET_MODES.index(normalized)
    return TARGET_MODES[(idx + step) % len(TARGET_MODES)]


def estimate_model_bytes(model: Any) -> int:
    """Estimate resident tensor footprint (parameters, buffers, and C++ packed quantized weights) in bytes."""
    total = 0
    if hasattr(model, "parameters"):
        for p in model.parameters():
            total += int(p.numel()) * int(p.element_size())
    if hasattr(model, "buffers"):
        for b in model.buffers():
            total += int(b.numel()) * int(b.element_size())
    seen_packed: set[int] = set()
    if hasattr(model, "modules"):
        for mod in model.modules():
            pp = getattr(mod, "_packed_params", None)
            if pp is None or id(pp) in seen_packed:
                continue
            seen_packed.add(id(pp))
            if hasattr(pp, "_weight_bias") and callable(pp._weight_bias):
                qw, b = pp._weight_bias()
                total += int(qw.numel()) * int(qw.element_size())
                if b is not None:
                    total += int(b.numel()) * int(b.element_size())
            elif hasattr(pp, "_weight") and callable(pp._weight):
                qw = pp._weight()
                total += int(qw.numel()) * int(qw.element_size())
    return total


def _bytes_to_mib(nbytes: int) -> int:
    if nbytes <= 0:
        return 0
    return max(1, int(math.ceil(nbytes / _MIB)))


def _parse_limit_mb(raw: str, *, allow_zero: bool) -> float | None:
    """Parse `/maxvram` or `/maxram` argument (`off|none|unlimited` -> None, or numeric MiB)."""
    tok = raw.strip().lower()
    if tok in ("off", "none", "unlimited", "inf"):
        return None
    val = float(tok)
    if val < 0:
        raise ValueError("Memory limit must be non-negative.")
    if val == 0:
        return 0.0 if allow_zero else None
    return val


def _parse_max_loaded(raw: str) -> int | None:
    """Parse `/maxloaded` argument (`off|none|unlimited|0` -> None, or integer >= 1)."""
    tok = raw.strip().lower()
    if tok in ("off", "none", "unlimited", "0"):
        return None
    val = int(tok)
    if val < 1:
        raise ValueError("Expected integer >= 1, or 'off' to remove the limit.")
    return val


def _pick_checkpoint_in_dir(directory: Path) -> Path | None:
    """Select the default checkpoint file inside a run directory (`best.pt`, `latest.pt`, or sole `*.pt`)."""
    for preferred in ("best.pt", "latest.pt"):
        cand = directory / preferred
        if cand.is_file():
            return cand
    pts = sorted(p for p in directory.glob("*.pt") if p.is_file())
    if len(pts) == 1:
        return pts[0]
    return None


def resolve_checkpoint_arg(
    raw_arg: str,
    *,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> Path:
    """Resolve a `/cp` argument to a concrete `.pt` checkpoint file.

    Accepts:
    - Direct `.pt` paths (relative, absolute, or `~`-prefixed),
    - Run directories (resolving `best.pt` -> `latest.pt` -> sole `*.pt`),
    - Shorthand run names or subpaths under `checkpoint_root` (e.g. `default_60m` or `default_60m/latest.pt`).
    """
    cleaned = raw_arg.strip().strip("\"'")
    if not cleaned:
        raise FileNotFoundError("No checkpoint path provided.")

    direct = Path(cleaned).expanduser()
    candidates: list[Path] = [direct]
    if not direct.is_absolute():
        candidates.append(checkpoint_root / cleaned)

    for cand in candidates:
        if cand.is_file():
            return cand
        if cand.is_dir():
            picked = _pick_checkpoint_in_dir(cand)
            if picked is not None:
                return picked
            raise FileNotFoundError(
                f"No best.pt or latest.pt found inside directory: {cand}"
            )
        if cand.suffix != ".pt":
            with_pt = cand.with_suffix(".pt")
            if with_pt.is_file():
                return with_pt

    raise FileNotFoundError(f"Checkpoint not found: {cleaned}")


def parse_checkpoint_args(
    raw_args: str,
    *,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> list[Path]:
    """Parse one or more space-separated `/cp` arguments and resolve all of them (fail-fast)."""
    tokens = shlex.split(raw_args)
    if not tokens:
        raise ValueError("No checkpoint path provided.")
    resolved_list: list[Path] = []
    seen: set[Path] = set()
    for tok in tokens:
        p = resolve_checkpoint_arg(tok, checkpoint_root=checkpoint_root)
        try:
            key = p.resolve()
        except OSError:
            key = p
        if key not in seen:
            seen.add(key)
            resolved_list.append(p)
    return resolved_list


def list_local_checkpoints(
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> list[tuple[str, list[str]]]:
    """Return `(run_name, sorted_pt_filenames)` for runs under `checkpoint_root`."""
    if not checkpoint_root.is_dir():
        return []
    runs: list[tuple[str, list[str]]] = []
    try:
        entries = sorted(checkpoint_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        try:
            pts = sorted(p.name for p in entry.iterdir() if p.is_file() and p.suffix == ".pt")
        except OSError:
            continue
        if pts:
            runs.append((entry.name, pts))
    return runs


def _complete_fs_path(
    stem: str,
    *,
    base_dir: Path | None = None,
) -> list[str]:
    """Complete filesystem directories (with trailing `/`) and `.pt` files for `stem`."""
    if "/" in stem:
        dir_prefix, name_prefix = stem.rsplit("/", 1)
        display_dir = f"{dir_prefix}/"
        if stem.startswith("~"):
            search_dir = Path(dir_prefix or "~").expanduser()
        elif stem.startswith("/"):
            search_dir = Path(dir_prefix or "/")
        else:
            root = base_dir if base_dir is not None else Path(".")
            search_dir = root / dir_prefix
    else:
        display_dir = ""
        name_prefix = stem
        if stem == "~":
            return ["~/"]
        search_dir = base_dir if base_dir is not None else Path(".")

    if not search_dir.is_dir():
        return []

    show_hidden = name_prefix.startswith(".")
    matches: list[str] = []
    try:
        entries = sorted(search_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    for entry in entries:
        name = entry.name
        if not show_hidden and name.startswith("."):
            continue
        if not name.startswith(name_prefix):
            continue
        if entry.is_dir():
            matches.append(f"{display_dir}{name}/")
        elif entry.is_file() and entry.suffix == ".pt":
            matches.append(f"{display_dir}{name}")
    return matches


def complete_checkpoint_arg(
    stem: str,
    *,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> list[str]:
    """Return sorted Tab-completion candidates for any checkpoint token after `/cp `."""
    root_prefix = f"{checkpoint_root.as_posix().rstrip('/')}/"
    is_explicit_fs = (
        stem.startswith(("/", "./", "../", "~"))
        or stem.startswith(root_prefix)
        or stem == checkpoint_root.as_posix().rstrip("/")
    )

    if is_explicit_fs:
        return _complete_fs_path(stem)

    matches: set[str] = set()

    if "/" in stem:
        matches.update(_complete_fs_path(stem, base_dir=checkpoint_root))
        matches.update(_complete_fs_path(stem))
        return sorted(matches)

    for run_name, _ in list_local_checkpoints(checkpoint_root):
        if run_name.startswith(stem):
            matches.add(f"{run_name}/")

    if stem or not matches:
        matches.update(_complete_fs_path(stem))

    return sorted(matches)


def _is_cp_completion_context(buf_before_cursor: str) -> bool:
    stripped = buf_before_cursor.lstrip()
    return stripped == "/cp" or stripped.startswith("/cp ")


@dataclass
class LoadedCheckpoint:
    """In-memory handle for a loaded checkpoint translator."""

    translator: Any
    step: int
    size_bytes: int
    location: str = "device"  # "device" (active target device) or "ram" (warm host cache for CUDA)
    inference_defaults: InferenceConfig | None = None


@dataclass
class CheckpointSlot:
    """Slot in the active multi-checkpoint evaluation pool."""

    path: Path
    loaded: LoadedCheckpoint | None = None
    last_known_step: int | None = None
    last_known_bytes: int | None = None

    @property
    def is_device_resident(self) -> bool:
        return self.loaded is not None and self.loaded.location == "device"

    @property
    def is_ram_cached(self) -> bool:
        return self.loaded is not None and self.loaded.location == "ram"


class CheckpointPool:
    """Manages 1..N active checkpoints with VRAM, RAM, and count caps + Belady cyclic swapping.

    Memory tiers:
    - `device`: Hot on the inference device (GPU VRAM on CUDA, or CPU RAM when device is CPU).
    - `ram`: Warm CPU host cache (used only on CUDA when a checkpoint is evicted from VRAM and
      `max_ram_mb` allows caching it in host RAM for fast PCIe swap-back instead of disk reload).
    - `disk`: Evicted from memory; reloaded from `.pt` on demand.
    """

    def __init__(
        self,
        *,
        device: Any,
        loader: Callable[[Path], LoadedCheckpoint] | None = None,
        move_to_cpu: Callable[[LoadedCheckpoint], None] | None = None,
        move_to_device: Callable[[LoadedCheckpoint], None] | None = None,
        empty_cuda_cache: Callable[[], None] | None = None,
        max_vram_mb: float | None = None,
        max_ram_mb: float | None = None,
        max_loaded: int | None = None,
    ) -> None:
        self.device = device
        self.is_cuda = getattr(device, "type", str(device)).startswith("cuda")
        self._loader = loader
        self._move_to_cpu = move_to_cpu or self._default_move_to_cpu
        self._move_to_device = move_to_device or self._default_move_to_device
        self._empty_cuda_cache = empty_cuda_cache or self._default_empty_cuda_cache
        self.max_vram_mb = max_vram_mb
        self.max_ram_mb = max_ram_mb
        self.max_loaded = max_loaded
        self.slots: list[CheckpointSlot] = []

    @staticmethod
    def _default_move_to_cpu(loaded: LoadedCheckpoint) -> None:
        model = getattr(loaded.translator, "model", None)
        if model is not None and hasattr(model, "to"):
            model.to("cpu")
        loaded.location = "ram"

    def _default_move_to_device(self, loaded: LoadedCheckpoint) -> None:
        model = getattr(loaded.translator, "model", None)
        if model is not None and hasattr(model, "to"):
            model.to(self.device)
        loaded.location = "device"

    def _default_empty_cuda_cache(self) -> None:
        if not self.is_cuda:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def active_device_bytes(self) -> int:
        return sum(s.loaded.size_bytes for s in self.slots if s.is_device_resident and s.loaded)

    @property
    def ram_cache_bytes(self) -> int:
        return sum(s.loaded.size_bytes for s in self.slots if s.is_ram_cached and s.loaded)

    @property
    def num_device_resident(self) -> int:
        return sum(1 for s in self.slots if s.is_device_resident)

    @property
    def num_ram_cached(self) -> int:
        return sum(1 for s in self.slots if s.is_ram_cached)

    @property
    def primary_memory_cap_bytes(self) -> int | None:
        cap_mb = self.max_vram_mb if self.is_cuda else self.max_ram_mb
        if cap_mb is None or cap_mb <= 0:
            return None
        return int(cap_mb * _MIB)

    @property
    def ram_cache_cap_bytes(self) -> int | None:
        """Host RAM cache cap for CUDA offloads (`0` disables RAM caching; `None` = uncapped)."""
        if not self.is_cuda:
            return 0
        if self.max_ram_mb is None:
            return None
        return int(max(0.0, self.max_ram_mb) * _MIB)

    def _estimate_unknown_slot_bytes(self) -> int:
        known = [s.last_known_bytes for s in self.slots if s.last_known_bytes]
        if known:
            return int(sum(known) / len(known))
        return 0

    def estimate_total_bytes(self) -> int:
        avg = self._estimate_unknown_slot_bytes()
        total = 0
        for s in self.slots:
            if s.loaded is not None:
                total += s.loaded.size_bytes
            elif s.last_known_bytes:
                total += s.last_known_bytes
            else:
                total += avg
        return total

    def _would_fit_on_device(self, additional_bytes: int, *, current_count: int, current_bytes: int) -> bool:
        if current_count == 0:
            # Always permit at least 1 active checkpoint so translation is never deadlocked.
            return True
        if self.max_loaded is not None and current_count + 1 > self.max_loaded:
            return False
        cap = self.primary_memory_cap_bytes
        if cap is not None and current_bytes + additional_bytes > cap:
            return False
        return True

    def _pick_belady_victim(self, candidate_indices: list[int], target_idx: int) -> int:
        """Choose the furthest-next-use checkpoint in cyclic scan order `[0..N-1]`."""
        n = len(self.slots)
        return max(candidate_indices, key=lambda idx: (idx - target_idx) % n)

    def _drop_slot_to_disk(self, slot: CheckpointSlot) -> None:
        was_device = slot.is_device_resident
        if slot.loaded is not None:
            slot.loaded = None
        gc.collect()
        if was_device:
            self._empty_cuda_cache()

    def _evict_from_device(self, victim_idx: int, *, target_idx: int) -> None:
        victim = self.slots[victim_idx]
        if not victim.is_device_resident or victim.loaded is None:
            return

        if self.is_cuda:
            ram_cap = self.ram_cache_cap_bytes
            needed = victim.loaded.size_bytes
            can_cache_in_ram = ram_cap is None or (ram_cap > 0 and needed <= ram_cap)
            if can_cache_in_ram:
                # Exclude `target_idx` from RAM occupancy since it is being promoted off RAM now.
                def _other_ram_bytes() -> int:
                    return sum(
                        s.loaded.size_bytes
                        for i, s in enumerate(self.slots)
                        if i != target_idx and s.is_ram_cached and s.loaded is not None
                    )

                if ram_cap is not None:
                    while _other_ram_bytes() + needed > ram_cap:
                        ram_indices = [
                            i
                            for i, s in enumerate(self.slots)
                            if i != target_idx and s.is_ram_cached
                        ]
                        if not ram_indices:
                            break
                        ram_victim = self._pick_belady_victim(ram_indices, target_idx)
                        self._drop_slot_to_disk(self.slots[ram_victim])
                if ram_cap is None or _other_ram_bytes() + needed <= ram_cap:
                    self._move_to_cpu(victim.loaded)
                    victim.loaded.location = "ram"
                    self._empty_cuda_cache()
                    return

        self._drop_slot_to_disk(victim)

    def _evict_until_fits(self, target_idx: int, needed_bytes: int) -> None:
        while True:
            other_active = [
                i for i, s in enumerate(self.slots) if i != target_idx and s.is_device_resident
            ]
            if not other_active:
                return
            current_bytes = sum(
                self.slots[i].loaded.size_bytes
                for i in other_active
                if self.slots[i].loaded is not None
            )
            if self._would_fit_on_device(
                needed_bytes,
                current_count=len(other_active),
                current_bytes=current_bytes,
            ):
                return
            victim_idx = self._pick_belady_victim(other_active, target_idx)
            self._evict_from_device(victim_idx, target_idx=target_idx)

    def _enforce_limits(self, *, anchor_idx: int = 0) -> None:
        """Evict excess device-resident and RAM-cached slots to satisfy current caps."""
        if not self.slots:
            return
        # Enforce device cap (always keep at least 1 if any are resident)
        while True:
            active = [i for i, s in enumerate(self.slots) if s.is_device_resident]
            if len(active) <= 1:
                break
            over_count = self.max_loaded is not None and len(active) > self.max_loaded
            cap = self.primary_memory_cap_bytes
            over_mem = cap is not None and self.active_device_bytes > cap
            if not (over_count or over_mem):
                break
            candidates = [i for i in active if i != anchor_idx] or active
            victim_idx = self._pick_belady_victim(candidates, anchor_idx)
            self._evict_from_device(victim_idx, target_idx=anchor_idx)

        # Enforce RAM cache cap on CUDA
        ram_cap = self.ram_cache_cap_bytes
        if self.is_cuda and ram_cap is not None:
            while self.ram_cache_bytes > ram_cap:
                ram_indices = [i for i, s in enumerate(self.slots) if s.is_ram_cached]
                if not ram_indices:
                    break
                victim_idx = self._pick_belady_victim(ram_indices, anchor_idx)
                self._drop_slot_to_disk(self.slots[victim_idx])

    def _preload_within_budget(self) -> None:
        """Greedily load slots onto the active device up to configured caps."""
        if self._loader is None:
            return
        for idx, slot in enumerate(self.slots):
            if slot.is_device_resident:
                continue
            est = (
                slot.loaded.size_bytes
                if slot.loaded is not None
                else (slot.last_known_bytes or self._estimate_unknown_slot_bytes())
            )
            if not self._would_fit_on_device(
                est,
                current_count=self.num_device_resident,
                current_bytes=self.active_device_bytes,
            ):
                break
            self.ensure_loaded(idx)
            # If the real loaded size exceeded the estimate, enforce caps and stop preloading.
            cap = self.primary_memory_cap_bytes
            if cap is not None and self.active_device_bytes > cap and self.num_device_resident > 1:
                self._evict_from_device(idx, target_idx=0)
                break

    def set_initial(self, path: Path, loaded: LoadedCheckpoint) -> None:
        """Register the initial already-loaded checkpoint slot."""
        loaded.location = "device"
        self.slots = [
            CheckpointSlot(
                path=path,
                loaded=loaded,
                last_known_step=loaded.step,
                last_known_bytes=loaded.size_bytes,
            )
        ]

    def set_checkpoints(self, paths: list[Path]) -> None:
        """Replace active checkpoint list, reusing already-loaded entries and preloading within caps."""
        if not paths:
            raise ValueError("Checkpoint list cannot be empty.")
        if self._loader is None:
            raise RuntimeError("Checkpoint loading is unavailable in this session.")

        def _norm(p: Path) -> Path:
            try:
                return p.resolve()
            except OSError:
                return p

        old_by_key: dict[Path, CheckpointSlot] = {_norm(s.path): s for s in self.slots}
        new_keys = {_norm(p) for p in paths}

        # Free removed checkpoints first so VRAM/RAM is reclaimed before loading new ones.
        removed_device = False
        for key, slot in old_by_key.items():
            if key not in new_keys and slot.loaded is not None:
                if slot.is_device_resident:
                    removed_device = True
                slot.loaded = None
        if removed_device:
            gc.collect()
            self._empty_cuda_cache()

        new_slots: list[CheckpointSlot] = []
        for p in paths:
            existing = old_by_key.get(_norm(p))
            if existing is not None:
                existing.path = p
                new_slots.append(existing)
            else:
                new_slots.append(CheckpointSlot(path=p))

        self.slots = new_slots
        self._enforce_limits(anchor_idx=0)
        self._preload_within_budget()

    def ensure_loaded(self, slot_idx: int) -> tuple[LoadedCheckpoint, str]:
        """Ensure `slots[slot_idx]` is hot on the active device; returns `(loaded, source)`."""
        slot = self.slots[slot_idx]
        if slot.is_device_resident and slot.loaded is not None:
            return slot.loaded, "resident"

        needed = (
            slot.loaded.size_bytes
            if slot.loaded is not None
            else (slot.last_known_bytes or self._estimate_unknown_slot_bytes())
        )
        self._evict_until_fits(slot_idx, needed)

        if slot.is_ram_cached and slot.loaded is not None:
            self._move_to_device(slot.loaded)
            slot.loaded.location = "device"
            self._enforce_limits(anchor_idx=slot_idx)
            return slot.loaded, "ram"

        if self._loader is None:
            raise RuntimeError("Checkpoint loader is unavailable.")

        loaded = self._loader(slot.path)
        loaded.location = "device"
        slot.loaded = loaded
        slot.last_known_step = loaded.step
        slot.last_known_bytes = loaded.size_bytes
        self._enforce_limits(anchor_idx=slot_idx)
        return loaded, "disk"

    def set_limits(
        self,
        *,
        max_vram_mb: float | None | object = ...,
        max_ram_mb: float | None | object = ...,
        max_loaded: int | None | object = ...,
    ) -> None:
        """Update memory/count limits and immediately rebalance resident checkpoints."""
        if max_vram_mb is not ...:
            self.max_vram_mb = max_vram_mb  # type: ignore[assignment]
        if max_ram_mb is not ...:
            self.max_ram_mb = max_ram_mb  # type: ignore[assignment]
        if max_loaded is not ...:
            self.max_loaded = max_loaded  # type: ignore[assignment]
        self._enforce_limits(anchor_idx=0)
        self._preload_within_budget()

    def format_status_banner(self) -> str:
        """Return a concise status string describing residency, memory usage, and swapping."""
        total = len(self.slots)
        resident = self.num_device_resident
        mem_label = "VRAM" if self.is_cuda else "RAM"
        used_mib = _bytes_to_mib(self.active_device_bytes)
        needed_mib = _bytes_to_mib(self.estimate_total_bytes())

        if total == 0:
            return "** No checkpoints loaded **"

        if resident >= total:
            suffix = f" ({used_mib} MiB {mem_label})" if used_mib > 0 else ""
            if total == 1:
                step = self.slots[0].last_known_step or 0
                return f"** Loaded {self.slots[0].path} (step {step:,}{', ' + str(used_mib) + ' MiB ' + mem_label if used_mib > 0 else ''}) **"
            return f"** Loaded {resident}/{total} checkpoints{suffix} — all resident **"

        hints: list[str] = []
        if self.max_loaded is not None and self.max_loaded < total:
            hints.append(f"increase /maxloaded to {total}")
        cap = self.primary_memory_cap_bytes
        if cap is not None and self.estimate_total_bytes() > cap and needed_mib > 0:
            cmd = "/maxvram" if self.is_cuda else "/maxram"
            hints.append(f"increase {cmd} to {needed_mib}")

        hint_str = f", {' and '.join(hints)} to load all {total}" if hints else ""
        mem_part = f"{used_mib} MiB {mem_label}" if used_mib > 0 else mem_label
        swap_via = ""
        if self.is_cuda:
            swap_via = " via RAM cache" if (self.max_ram_mb is None or self.max_ram_mb > 0) else " via disk"
        return (
            f"** Loaded {resident}/{total} checkpoints ({mem_part}{hint_str}) "
            f"— swapping{swap_via} will occur **"
        )


@dataclass
class ChatState:
    """Mutable interactive REPL session state."""

    mode_to: str
    icfg: InferenceConfig
    num_checkpoints: int = 1

    def __post_init__(self) -> None:
        self.mode_to = validate_target_mode(self.mode_to)

    def cycle_mode(self, step: int = 1) -> str:
        self.mode_to = cycle_target_mode(self.mode_to, step=step)
        return self.mode_to

    @property
    def active_beams(self) -> int:
        return 1 if self.icfg.do_sample else self.icfg.num_beams

    def format_prompt(
        self,
        *,
        color: bool = True,
        readline_delimiters: bool = False,
    ) -> str:
        """Render the interactive prompt string for the current state."""
        beams = self.active_beams
        ckpt_tag = f", {self.num_checkpoints} ckpts" if self.num_checkpoints > 1 else ""
        if not color:
            return f"(to={self.mode_to}, beams={beams}{ckpt_tag})> "

        def wrap(seq: str) -> str:
            return f"\001{seq}\002" if readline_delimiters else seq

        mode_color = _MODE_ANSI_COLORS.get(self.mode_to, _ANSI_BOLD_CYAN)
        return (
            f"{wrap(_ANSI_BOLD_CYAN)}(to="
            f"{wrap(mode_color)}{self.mode_to}"
            f"{wrap(_ANSI_BOLD_CYAN)}, beams={beams}{ckpt_tag})>{wrap(_ANSI_RESET)} "
        )


def _supports_color(console: Console) -> bool:
    if console.no_color or os.environ.get("NO_COLOR"):
        return False
    term = os.environ.get("TERM", "")
    if term.lower() == "dumb":
        return False
    return True


def _is_interactive_tty() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


class ChatInputSession:
    """Readline-enabled input session with context-sensitive Tab (`auto/en/da` toggle & `/cp` completion)."""

    def __init__(
        self,
        state: ChatState,
        *,
        history_path: Path | None = DEFAULT_HISTORY_PATH,
        max_history: int = DEFAULT_HISTORY_LENGTH,
        color: bool = True,
        checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
        prefer_backend: str | None = None,
    ) -> None:
        self.state = state
        self.history_path = history_path
        self.max_history = max(0, int(max_history))
        self.color = color
        self.checkpoint_root = checkpoint_root
        self._prefer_backend = prefer_backend

        self.backend: str = "plain"
        self._pyrepl_wrapper: Any = None
        self._pyrepl_reader: Any = None
        self._readline: Any = None
        self._saved_completer: Callable[[str, int], str | None] | None = None
        self._pending_buffer: str = ""
        self._history_loaded: bool = False

    def __enter__(self) -> ChatInputSession:
        interactive = _is_interactive_tty()
        if not interactive and self._prefer_backend is None:
            self.backend = "plain"
            return self

        if self._prefer_backend in (None, "pyrepl"):
            if self._init_pyrepl():
                self.backend = "pyrepl"
                return self

        if self._prefer_backend in (None, "readline"):
            if self._init_stdlib_readline():
                self.backend = "readline"
                return self

        self.backend = "plain"
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.save_history()
        if self.backend == "readline" and self._readline is not None:
            try:
                self._readline.set_startup_hook(None)
                self._readline.set_completer(self._saved_completer)
            except Exception:
                pass

    def _init_pyrepl(self) -> bool:
        try:
            from _pyrepl import commands, completing_reader
            from _pyrepl import readline as pyrl
        except Exception:
            return False

        try:
            wrapper = pyrl._ReadlineWrapper()
            reader = wrapper.get_reader()
        except Exception:
            return False

        reader.can_colorize = False
        reader.assume_immutable_completions = False
        wrapper.set_completer_delims(" \t\n")

        state = self.state
        color = self.color
        checkpoint_root = self.checkpoint_root
        cached_matches: list[str] = []

        def _cp_completer(stem: str, idx: int) -> str | None:
            nonlocal cached_matches
            if idx == 0:
                cached_matches = complete_checkpoint_arg(stem, checkpoint_root=checkpoint_root)
            if idx < len(cached_matches):
                return cached_matches[idx]
            return None

        wrapper.set_completer(_cp_completer)

        class _SmartTabCommand(completing_reader.complete):
            def do(self) -> None:
                r = self.reader
                buf_before = "".join(r.buffer[: r.pos])
                if _is_cp_completion_context(buf_before):
                    if buf_before.lstrip() == "/cp":
                        r.insert(" ")
                    last_is_completer = r.last_command_is(self.__class__)
                    stem = r.get_stem()
                    completions = r.get_completions(stem)
                    r.cmpltn_menu_choices = completions
                    if not completions:
                        r.cmpltn_menu_visible = False
                        r.error("no matching checkpoints")
                    elif len(completions) == 1:
                        r.cmpltn_menu_visible = False
                        r.cmpltn_message_visible = False
                        r.cmpltn_menu_end = 0
                        match = completions[0]
                        suffix = match[len(stem) :]
                        if match.endswith(".pt"):
                            # Append trailing space after a completed .pt file so typing multiple
                            # checkpoints in `/cp a.pt b.pt` flows naturally.
                            next_char = r.buffer[r.pos] if r.pos < len(r.buffer) else ""
                            if next_char != " ":
                                suffix += " "
                        if suffix:
                            r.insert(suffix)
                        else:
                            r.msg = "[ sole completion ]"
                            r.cmpltn_message_visible = True
                            r.dirty = True
                    else:
                        common = completing_reader.prefix(completions, len(stem))
                        if common:
                            r.insert(common)
                            r.cmpltn_menu_end = 0
                        if not common or last_is_completer:
                            r.cmpltn_menu_visible = True
                            r.cmpltn_message_visible = False
                            r.cmpltn_menu, r.cmpltn_menu_end = completing_reader.build_menu(
                                r.console,
                                completions,
                                r.cmpltn_menu_end,
                                r.use_brackets,
                                r.sort_in_column,
                            )
                            r.dirty = True
                        elif not r.cmpltn_menu_visible:
                            r.cmpltn_message_visible = True
                            r.msg = "[ not unique ]"
                            r.dirty = True
                    return

                # Outside `/cp`, Tab single-keypress toggles `/to [auto/en/da]` in-place.
                r.cmpltn_menu_visible = False
                r.cmpltn_message_visible = False
                r.cmpltn_menu_end = 0
                state.cycle_mode(1)
                r.ps1 = state.format_prompt(color=color, readline_delimiters=False)
                r.dirty = True

        class _ToggleTargetBackward(commands.Command):
            def do(self) -> None:
                r = self.reader
                r.cmpltn_menu_visible = False
                r.cmpltn_message_visible = False
                state.cycle_mode(-1)
                r.ps1 = state.format_prompt(color=color, readline_delimiters=False)
                r.dirty = True

        reader.commands["polyglot-smart-tab"] = _SmartTabCommand
        reader.commands["polyglot-toggle-target-backward"] = _ToggleTargetBackward
        reader.bind(r"\t", "polyglot-smart-tab")
        try:
            reader.bind(r"\x1b[Z", "polyglot-toggle-target-backward")
        except Exception:
            pass

        wrapper.set_history_length(self.max_history)
        if self.history_path is not None and self.history_path.exists():
            try:
                wrapper.read_history_file(str(self.history_path))
                self._history_loaded = True
            except OSError:
                pass

        self._pyrepl_wrapper = wrapper
        self._pyrepl_reader = reader
        return True

    def _init_stdlib_readline(self) -> bool:
        try:
            import readline
        except ImportError:
            return False

        self._readline = readline
        try:
            self._saved_completer = readline.get_completer()
        except Exception:
            self._saved_completer = None

        try:
            readline.set_history_length(self.max_history)
        except Exception:
            pass

        if self.history_path is not None and self.history_path.exists():
            try:
                readline.read_history_file(str(self.history_path))
                self._history_loaded = True
            except OSError:
                pass

        if hasattr(readline, "set_auto_history"):
            try:
                readline.set_auto_history(False)
            except Exception:
                pass

        is_editline = getattr(readline, "backend", "") == "editline" or "libedit" in (
            getattr(readline, "__doc__", "") or ""
        )
        try:
            if is_editline:
                readline.parse_and_bind(f'bind -s "^I" "^E{_TAB_SENTINEL}^M"')
            else:
                readline.parse_and_bind(f'"\\t": "\\C-e{_TAB_SENTINEL}\\C-m"')
        except Exception:
            pass

        def _restore_pending() -> None:
            if self._pending_buffer:
                readline.insert_text(self._pending_buffer)
                self._pending_buffer = ""

        try:
            readline.set_startup_hook(_restore_pending)
        except Exception:
            pass
        return True

    def save_history(self) -> None:
        """Persist readline history to disk if configured."""
        if self.history_path is None or self.max_history <= 0:
            return
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            if self.backend == "pyrepl" and self._pyrepl_wrapper is not None:
                self._pyrepl_wrapper.write_history_file(str(self.history_path))
            elif self.backend == "readline" and self._readline is not None:
                self._readline.write_history_file(str(self.history_path))
        except OSError:
            pass

    def _dedupe_pyrepl_history(self) -> None:
        if self._pyrepl_reader is None:
            return
        history = self._pyrepl_reader.history
        if len(history) >= 2 and history[-1] == history[-2]:
            history.pop()

    def _record_readline_history(self, line: str) -> None:
        if self._readline is None or not line:
            return
        try:
            n = self._readline.get_current_history_length()
            if n > 0 and self._readline.get_history_item(n) == line:
                return
            self._readline.add_history(line)
        except Exception:
            pass

    def _handle_fallback_cp_tab(self, buf: str) -> None:
        stripped = buf.lstrip()
        if stripped == "/cp":
            prefix_buf = buf + " "
            stem = ""
        else:
            last_space = buf.rfind(" ")
            prefix_buf = buf[: last_space + 1]
            stem = buf[last_space + 1 :]
        matches = complete_checkpoint_arg(stem, checkpoint_root=self.checkpoint_root)
        if not matches:
            self._pending_buffer = buf
            sys.stdout.write("\033[A\r\033[2K")
            sys.stdout.flush()
            return
        if len(matches) == 1:
            suffix = " " if matches[0].endswith(".pt") else ""
            self._pending_buffer = f"{prefix_buf}{matches[0]}{suffix}"
            sys.stdout.write("\033[A\r\033[2K")
            sys.stdout.flush()
            return
        common = os.path.commonprefix(matches)
        self._pending_buffer = f"{prefix_buf}{common}"
        sys.stdout.write("  " + "  ".join(matches) + "\n")
        sys.stdout.flush()

    def read_line(self) -> str:
        """Read one line from the user, handling live Tab toggles and `/cp` completion internally."""
        if self.backend == "pyrepl" and self._pyrepl_wrapper is not None:
            prompt = self.state.format_prompt(color=self.color, readline_delimiters=False)
            line = self._pyrepl_wrapper.input(prompt)
            self._dedupe_pyrepl_history()
            return line

        if self.backend == "readline" and self._readline is not None:
            while True:
                prompt = self.state.format_prompt(color=self.color, readline_delimiters=True)
                line = input(prompt)
                if line.endswith(_TAB_SENTINEL):
                    buf = line[: -len(_TAB_SENTINEL)]
                    if _is_cp_completion_context(buf):
                        self._handle_fallback_cp_tab(buf)
                        continue
                    self._pending_buffer = buf
                    self.state.cycle_mode(1)
                    sys.stdout.write("\033[A\r\033[2K")
                    sys.stdout.flush()
                    continue
                self._pending_buffer = ""
                if line.strip():
                    self._record_readline_history(line)
                return line

        prompt = self.state.format_prompt(color=False)
        return input(prompt)


def _format_limit_val(val: float | None, unit: str) -> str:
    if val is None:
        return "unlimited"
    if val == 0:
        return f"0 {unit} (disabled)"
    if float(val).is_integer():
        return f"{int(val)} {unit}"
    return f"{val:.1f} {unit}"


def _print_limits_status(console: Console, pool: CheckpointPool) -> None:
    vram_used = _bytes_to_mib(pool.active_device_bytes) if pool.is_cuda else 0
    ram_used = _bytes_to_mib(pool.ram_cache_bytes) if pool.is_cuda else _bytes_to_mib(pool.active_device_bytes)
    max_loaded_str = str(pool.max_loaded) if pool.max_loaded is not None else "unlimited"
    if pool.is_cuda:
        console.print(
            f"[dim]Limits:[/dim] /maxvram=[cyan]{_format_limit_val(pool.max_vram_mb, 'MiB')}[/cyan] "
            f"(using {vram_used} MiB) | "
            f"/maxram=[cyan]{_format_limit_val(pool.max_ram_mb, 'MiB')}[/cyan] "
            f"(RAM cache {ram_used} MiB) | "
            f"/maxloaded=[cyan]{max_loaded_str}[/cyan] "
            f"({pool.num_device_resident}/{len(pool.slots)} on GPU)"
        )
    else:
        console.print(
            f"[dim]Limits (CPU):[/dim] /maxram=[cyan]{_format_limit_val(pool.max_ram_mb, 'MiB')}[/cyan] "
            f"(using {ram_used} MiB) | "
            f"/maxloaded=[cyan]{max_loaded_str}[/cyan] "
            f"({pool.num_device_resident}/{len(pool.slots)} in RAM)"
        )


def _print_available_checkpoints(
    console: Console,
    *,
    pool: CheckpointPool,
    checkpoint_root: Path,
) -> None:
    console.print(f"[dim]Active checkpoints ({len(pool.slots)}):[/dim]")
    active_resolved: set[Path] = set()
    for i, slot in enumerate(pool.slots, start=1):
        try:
            active_resolved.add(slot.path.resolve())
        except OSError:
            active_resolved.add(slot.path)
        if slot.is_device_resident:
            loc = "GPU" if pool.is_cuda else "RAM"
            loc_tag = f"[green]{loc}[/green]"
        elif slot.is_ram_cached:
            loc_tag = "[yellow]RAM cache[/yellow]"
        else:
            loc_tag = "[dim]disk[/dim]"
        step_str = f"step {slot.last_known_step:,}" if slot.last_known_step is not None else "unloaded"
        mib_str = f", {_bytes_to_mib(slot.last_known_bytes)} MiB" if slot.last_known_bytes else ""
        console.print(f"  {i}. [bold]{slot.path}[/bold] [{loc_tag}, {step_str}{mib_str}]")
    _print_limits_status(console, pool)

    runs = list_local_checkpoints(checkpoint_root)
    if not runs:
        console.print(f"[dim]No local runs found under {checkpoint_root}/[/dim]")
        return

    console.print(
        f"[dim]Available runs in {checkpoint_root}/ (use /cp <run1> \\[run2 ...] or /cp <Tab>):[/dim]"
    )
    for run_name, pts in runs:
        run_dir = checkpoint_root / run_name
        is_active_run = any(
            (run_dir / pt).resolve() in active_resolved
            for pt in pts
            if (run_dir / pt).exists()
        )
        marker = "[bold cyan]*[/bold cyan]" if is_active_run else " "
        files_str = ", ".join(pts)
        console.print(f"  {marker} [cyan]{run_name}[/cyan] [dim]({files_str})[/dim]")


def _effective_inference_config(state: ChatState, loaded: LoadedCheckpoint) -> InferenceConfig:
    defaults = loaded.inference_defaults
    if defaults is None:
        return state.icfg
    return InferenceConfig(
        max_new_tokens=defaults.max_new_tokens,
        num_beams=state.icfg.num_beams,
        length_penalty=defaults.length_penalty,
        do_sample=state.icfg.do_sample,
        temperature=defaults.temperature,
        top_p=defaults.top_p,
    )


def run_chat_repl(
    translator: Any | None,
    state: ChatState,
    console: Console,
    *,
    ckpt_path: Path | str | None = None,
    step: int = 0,
    device: Any = "cpu",
    history_path: Path | None = DEFAULT_HISTORY_PATH,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
    checkpoint_loader: Callable[[Path], tuple[Any, int]] | None = None,
    pool: CheckpointPool | None = None,
    input_session: ChatInputSession | None = None,
) -> None:
    """Run the interactive Danish <-> English translation REPL (single or multi-checkpoint)."""
    if pool is None:
        def _wrapped_loader(path: Path) -> LoadedCheckpoint:
            assert checkpoint_loader is not None
            tr, st = checkpoint_loader(path)
            model = getattr(tr, "model", None)
            return LoadedCheckpoint(
                translator=tr,
                step=int(st),
                size_bytes=estimate_model_bytes(model),
            )

        pool = CheckpointPool(
            device=device,
            loader=_wrapped_loader if checkpoint_loader is not None else None,
        )
        if translator is not None and ckpt_path is not None:
            model = getattr(translator, "model", None)
            pool.set_initial(
                Path(ckpt_path),
                LoadedCheckpoint(
                    translator=translator,
                    step=int(step),
                    size_bytes=estimate_model_bytes(model),
                ),
            )

    state.num_checkpoints = max(1, len(pool.slots))

    if len(pool.slots) == 1:
        s0 = pool.slots[0]
        header_line = (
            f"Loaded [bold]{s0.path}[/bold] (step {s0.last_known_step or 0:,}) on [cyan]{device}[/cyan]."
        )
    else:
        header_line = f"{pool.format_status_banner()} on [cyan]{device}[/cyan]."

    console.print(
        Panel(
            f"{header_line}\n"
            "Type any Danish or English sentence to translate.\n"
            "Keys: [cyan]Tab[/cyan] / [cyan]Shift-Tab[/cyan] cycle target ([cyan]auto → en → da[/cyan]), "
            "[cyan]/cp <Tab>[/cyan] complete checkpoints, "
            "[cyan]↑/↓[/cyan] & [cyan]Ctrl-R[/cyan] readline history\n"
            "Commands: [cyan]/to \\[auto|en|da][/cyan], [cyan]/cp \\[p1 p2 ...][/cyan], "
            "[cyan]/maxvram[/cyan], [cyan]/maxram[/cyan], [cyan]/maxloaded[/cyan], "
            "[cyan]/beams N[/cyan], [cyan]/sample[/cyan], [cyan]/help[/cyan], [cyan]/quit[/cyan]",
            title="Polyglot Interactive Translator",
            border_style="cyan",
        )
    )

    color = _supports_color(console)
    session = input_session or ChatInputSession(
        state,
        history_path=history_path,
        color=color,
        checkpoint_root=checkpoint_root,
    )

    with session:
        while True:
            state.num_checkpoints = max(1, len(pool.slots))
            try:
                line = session.read_line().strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Farvel / Goodbye![/dim]")
                break

            if not line:
                continue
            if line in ("/quit", "/exit", "/q"):
                console.print("[dim]Farvel / Goodbye![/dim]")
                break
            if line == "/help":
                console.print(
                    "Keys: Tab / Shift-Tab cycle target (auto -> en -> da) | "
                    "/cp <Tab> completes one or more checkpoints | Up/Down & Ctrl-R search history\n"
                    "Commands: /to [auto|en|da] | /cp [p1 p2 ...] | "
                    "/maxvram [MiB|off] | /maxram [MiB|off] | /maxloaded [N|off] | "
                    "/beams <int> | /sample | /quit",
                    markup=False,
                )
                continue
            if line == "/cp":
                _print_available_checkpoints(
                    console,
                    pool=pool,
                    checkpoint_root=checkpoint_root,
                )
                continue
            if line.startswith("/cp "):
                arg_str = line.split(maxsplit=1)[1].strip()
                if pool._loader is None:
                    console.print("[red]Checkpoint switching is unavailable in this session.[/red]")
                    continue
                try:
                    resolved_paths = parse_checkpoint_args(arg_str, checkpoint_root=checkpoint_root)
                except (FileNotFoundError, ValueError) as exc:
                    console.print(f"[red]{exc}[/red]")
                    continue

                prev_slots = list(pool.slots)
                try:
                    pool.set_checkpoints(resolved_paths)
                except Exception as exc:
                    pool.slots = prev_slots
                    console.print(f"[red]Failed to load checkpoint(s): {exc}[/red]")
                    continue

                state.num_checkpoints = len(pool.slots)
                console.print(f"[bold cyan]{pool.format_status_banner()}[/bold cyan]")
                continue
            if line == "/maxvram" or line.startswith("/maxvram "):
                if line == "/maxvram":
                    _print_limits_status(console, pool)
                    continue
                arg = line.split(maxsplit=1)[1].strip()
                try:
                    val = _parse_limit_mb(arg, allow_zero=False)
                except ValueError as exc:
                    console.print(f"[red]Invalid /maxvram value: {exc}[/red]")
                    continue
                pool.set_limits(max_vram_mb=val)
                if not pool.is_cuda:
                    console.print("[dim]Note: running on CPU; use /maxram to cap system RAM.[/dim]")
                console.print(f"[bold cyan]{pool.format_status_banner()}[/bold cyan]")
                continue
            if line == "/maxram" or line.startswith("/maxram "):
                if line == "/maxram":
                    _print_limits_status(console, pool)
                    continue
                arg = line.split(maxsplit=1)[1].strip()
                try:
                    val = _parse_limit_mb(arg, allow_zero=pool.is_cuda)
                except ValueError as exc:
                    console.print(f"[red]Invalid /maxram value: {exc}[/red]")
                    continue
                pool.set_limits(max_ram_mb=val)
                console.print(f"[bold cyan]{pool.format_status_banner()}[/bold cyan]")
                continue
            if line == "/maxloaded" or line.startswith("/maxloaded "):
                if line == "/maxloaded":
                    _print_limits_status(console, pool)
                    continue
                arg = line.split(maxsplit=1)[1].strip()
                try:
                    val = _parse_max_loaded(arg)
                except ValueError as exc:
                    console.print(f"[red]Invalid /maxloaded value: {exc}[/red]")
                    continue
                pool.set_limits(max_loaded=val)
                console.print(f"[bold cyan]{pool.format_status_banner()}[/bold cyan]")
                continue
            if line == "/to":
                state.cycle_mode(1)
                console.print(f"[dim]Target language toggled to {state.mode_to!r}[/dim]")
                continue
            if line.startswith("/to "):
                arg = line.split(maxsplit=1)[1].strip().lower()
                try:
                    state.mode_to = validate_target_mode(arg)
                    console.print(f"[dim]Target language set to {state.mode_to!r}[/dim]")
                except ValueError:
                    console.print("[red]Expected /to auto, /to en, or /to da[/red]")
                continue
            if line.startswith("/beams "):
                try:
                    state.icfg.num_beams = max(1, int(line.split(maxsplit=1)[1]))
                    state.icfg.do_sample = False
                    console.print(f"[dim]Beam width set to {state.icfg.num_beams}[/dim]")
                except ValueError:
                    console.print("[red]Expected integer beam width, e.g. /beams 4[/red]")
                continue
            if line == "/sample":
                state.icfg.do_sample = not state.icfg.do_sample
                console.print(f"[dim]Sampling {'enabled' if state.icfg.do_sample else 'disabled'}[/dim]")
                continue

            multi = len(pool.slots) > 1
            for idx, slot in enumerate(pool.slots):
                try:
                    loaded, source = pool.ensure_loaded(idx)
                except Exception as exc:
                    console.print(f"[red]Failed to load {slot.path}: {exc}[/red]")
                    continue
                icfg = _effective_inference_config(state, loaded)
                res = loaded.translator.translate(
                    line,
                    target_lang=None if state.mode_to == "auto" else state.mode_to,
                    cfg=icfg,
                )
                src_lang = "da" if res.target_lang == "en" else "en"
                safe_hyp = rich_escape(res.translations[0])
                if multi:
                    swap_note = ""
                    if source == "ram":
                        swap_note = " [dim](swapped from RAM)[/dim]"
                    elif source == "disk":
                        swap_note = " [dim](swapped from disk)[/dim]"
                    console.print(
                        f"[bold cyan]** {rich_escape(str(slot.path))}[/bold cyan] "
                        f"[dim](step {loaded.step:,})[/dim]{swap_note} [bold cyan]**[/bold cyan]"
                    )
                    console.print(
                        f"  [bold green]>> {src_lang} -> {res.target_lang}:[/bold green] "
                        f"{safe_hyp} "
                        f"[dim]({res.elapsed_sec * 1000:.0f} ms, {res.tokens_per_sec:.0f} tok/s)[/dim]"
                    )
                else:
                    console.print(
                        f"  [bold green]{src_lang} -> {res.target_lang}:[/bold green] "
                        f"{safe_hyp} "
                        f"[dim]({res.elapsed_sec * 1000:.0f} ms, {res.tokens_per_sec:.0f} tok/s)[/dim]"
                    )
