"""Tests for `polyglot.chat` readline REPL and single-keypress Tab mode toggling."""

from __future__ import annotations

import os
import pty
import re
import select
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from polyglot.chat import (
    ChatInputSession,
    ChatState,
    CheckpointPool,
    LoadedCheckpoint,
    complete_checkpoint_arg,
    cycle_target_mode,
    parse_checkpoint_args,
    resolve_checkpoint_arg,
    run_chat_repl,
    validate_target_mode,
)
from polyglot.cli import app
from polyglot.config import InferenceConfig


@dataclass
class _DummyTranslation:
    translations: list[str]
    target_lang: str
    elapsed_sec: float = 0.01
    tokens_per_sec: float = 500.0


class _DummyTranslator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, int, bool]] = []

    def translate(
        self,
        text: str,
        *,
        target_lang: str | None = None,
        cfg: InferenceConfig | None = None,
    ) -> _DummyTranslation:
        num_beams = cfg.num_beams if cfg is not None else 4
        do_sample = cfg.do_sample if cfg is not None else False
        self.calls.append((text, target_lang, num_beams, do_sample))
        resolved_target = target_lang or "en"
        return _DummyTranslation(
            translations=[f"[{resolved_target}] {text}"],
            target_lang=resolved_target,
        )


def test_validate_and_cycle_target_mode() -> None:
    assert validate_target_mode("AUTO") == "auto"
    assert validate_target_mode(" en ") == "en"
    assert validate_target_mode("da") == "da"
    with pytest.raises(ValueError, match="Invalid target mode"):
        validate_target_mode("fr")

    assert cycle_target_mode("auto") == "en"
    assert cycle_target_mode("en") == "da"
    assert cycle_target_mode("da") == "auto"
    assert cycle_target_mode("auto", step=-1) == "da"
    assert cycle_target_mode("da", step=-1) == "en"


def test_chat_state_prompt_formatting() -> None:
    icfg = InferenceConfig(num_beams=4, do_sample=False)
    state = ChatState(mode_to="auto", icfg=icfg)
    assert state.format_prompt(color=False) == "(to=auto, beams=4)> "

    colored = state.format_prompt(color=True, readline_delimiters=False)
    assert "(to=" in colored and "auto" in colored and "beams=4)>" in colored
    assert "\001" not in colored and "\002" not in colored

    rl_colored = state.format_prompt(color=True, readline_delimiters=True)
    assert "\001" in rl_colored and "\002" in rl_colored

    state.cycle_mode()
    icfg.do_sample = True
    assert state.format_prompt(color=False) == "(to=en, beams=1)> "

    state.num_checkpoints = 3
    assert state.format_prompt(color=False) == "(to=en, beams=1, 3 ckpts)> "


def test_run_chat_repl_commands_and_bare_to_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = iter([
        "Hej verden",
        "/to",          # auto -> en
        "God morgen",
        "/to da",
        "Good morning",
        "/to invalid",
        "/beams 2",
        "/sample",
        "/help",
        "Test sample",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    translator = _DummyTranslator()
    state = ChatState(mode_to="auto", icfg=InferenceConfig(num_beams=4, do_sample=False))
    console = Console(record=True, no_color=True)

    run_chat_repl(
        translator,
        state,
        console,
        ckpt_path="dummy.pt",
        step=1000,
        device="cpu",
        history_path=None,
    )

    assert translator.calls == [
        ("Hej verden", None, 4, False),
        ("God morgen", "en", 4, False),
        ("Good morning", "da", 4, False),
        ("Test sample", "da", 2, True),
    ]
    rendered = console.export_text()
    assert "/to [auto|en|da]" in rendered
    assert "Target language toggled to 'en'" in rendered
    assert "Expected /to auto, /to en, or /to da" in rendered
    assert "Tab / Shift-Tab" in rendered
    assert "Farvel / Goodbye!" in rendered


def test_cli_chat_rejects_invalid_to_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["chat", "--to", "de", "--device", "cpu"])
    assert result.exit_code == 2
    assert "Invalid target mode" in result.output


def test_resolve_and_complete_checkpoint_arg(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "checkpoints"
    run_a = ckpt_root / "alpha_60m"
    run_b = ckpt_root / "beta_60m"
    run_empty = ckpt_root / "empty_run"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    run_empty.mkdir(parents=True)

    (run_a / "best.pt").write_bytes(b"a_best")
    (run_a / "latest.pt").write_bytes(b"a_latest")
    (run_a / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    (run_b / "latest.pt").write_bytes(b"b_latest")
    ext_file = tmp_path / "archive" / "step_050000.pt"
    ext_file.parent.mkdir(parents=True)
    (ext_file.parent / "notes.txt").write_text("ignore", encoding="utf-8")
    ext_file.write_bytes(b"ext")

    # Resolution rules
    assert resolve_checkpoint_arg("alpha_60m", checkpoint_root=ckpt_root) == run_a / "best.pt"
    assert resolve_checkpoint_arg("alpha_60m/", checkpoint_root=ckpt_root) == run_a / "best.pt"
    assert resolve_checkpoint_arg("alpha_60m/latest.pt", checkpoint_root=ckpt_root) == run_a / "latest.pt"
    assert resolve_checkpoint_arg("beta_60m", checkpoint_root=ckpt_root) == run_b / "latest.pt"
    assert resolve_checkpoint_arg(str(ext_file), checkpoint_root=ckpt_root) == ext_file
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_arg("empty_run", checkpoint_root=ckpt_root)
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_arg("does_not_exist", checkpoint_root=ckpt_root)

    # Completion rules
    assert complete_checkpoint_arg("", checkpoint_root=ckpt_root) == ["alpha_60m/", "beta_60m/"]
    assert complete_checkpoint_arg("al", checkpoint_root=ckpt_root) == ["alpha_60m/"]
    assert complete_checkpoint_arg("alpha_60m/", checkpoint_root=ckpt_root) == [
        "alpha_60m/best.pt",
        "alpha_60m/latest.pt",
    ]
    assert complete_checkpoint_arg("alpha_60m/la", checkpoint_root=ckpt_root) == [
        "alpha_60m/latest.pt",
    ]
    assert complete_checkpoint_arg(f"{ext_file.parent}/", checkpoint_root=ckpt_root) == [
        f"{ext_file.parent}/step_050000.pt",
    ]


def test_run_chat_repl_cp_hotswap_and_error_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_root = tmp_path / "checkpoints"
    (ckpt_root / "run_a").mkdir(parents=True)
    (ckpt_root / "run_b").mkdir(parents=True)
    (ckpt_root / "run_bad").mkdir(parents=True)
    ckpt_a = ckpt_root / "run_a" / "best.pt"
    ckpt_b = ckpt_root / "run_b" / "best.pt"
    ckpt_bad = ckpt_root / "run_bad" / "best.pt"
    ckpt_a.write_bytes(b"a")
    ckpt_b.write_bytes(b"b")
    ckpt_bad.write_bytes(b"bad")

    translators: dict[Path, _DummyTranslator] = {
        ckpt_a: _DummyTranslator(),
        ckpt_b: _DummyTranslator(),
    }

    def loader(path: Path) -> tuple[_DummyTranslator, int]:
        if path == ckpt_bad:
            raise RuntimeError("corrupt checkpoint")
        return translators[path], 50000

    inputs = iter([
        "Hej fra A",
        "/cp",
        "/cp missing_run",
        "/cp run_bad",
        "Stadig A",
        "/cp run_b",
        "Nu fra B",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    state = ChatState(mode_to="auto", icfg=InferenceConfig(num_beams=4, do_sample=False))
    console = Console(record=True, no_color=True)

    run_chat_repl(
        translators[ckpt_a],
        state,
        console,
        ckpt_path=ckpt_a,
        step=10000,
        device="cpu",
        history_path=None,
        checkpoint_root=ckpt_root,
        checkpoint_loader=loader,
    )

    assert [c[0] for c in translators[ckpt_a].calls] == ["Hej fra A", "Stadig A"]
    assert [c[0] for c in translators[ckpt_b].calls] == ["Nu fra B"]
    rendered = console.export_text()
    assert "Active checkpoint:" in rendered or "Active checkpoints" in rendered
    assert "run_a" in rendered and "run_b" in rendered
    assert "Checkpoint not found: missing_run" in rendered
    assert "Failed to load checkpoint" in rendered
    assert "Loaded" in rendered and "50,000" in rendered


def test_checkpoint_pool_vram_ram_limits_and_belady_swapping(tmp_path: Path) -> None:
    mib = 1024 * 1024
    paths = [tmp_path / f"run_{i}" / "best.pt" for i in range(3)]
    for p in paths:
        p.parent.mkdir(parents=True)
        p.write_bytes(b"pt")

    disk_loads: list[str] = []
    cpu_moves: list[str] = []
    gpu_moves: list[str] = []

    def loader(path: Path) -> LoadedCheckpoint:
        tag = path.parent.name
        disk_loads.append(tag)
        return LoadedCheckpoint(
            translator=_DummyTranslator(),
            step=10000,
            size_bytes=750 * mib,
            location="device",
        )

    def move_to_cpu(loaded: LoadedCheckpoint) -> None:
        cpu_moves.append(str(id(loaded)))
        loaded.location = "ram"

    def move_to_device(loaded: LoadedCheckpoint) -> None:
        gpu_moves.append(str(id(loaded)))
        loaded.location = "device"

    class _FakeCuda:
        type = "cuda"

    # Cap at 1600 MiB VRAM -> holds 2 x 750 MiB = 1500 MiB; 3 need 2250 MiB -> swaps via RAM cache.
    pool = CheckpointPool(
        device=_FakeCuda(),
        loader=loader,
        move_to_cpu=move_to_cpu,
        move_to_device=move_to_device,
        empty_cuda_cache=lambda: None,
        max_vram_mb=1600,
        max_ram_mb=1000,
    )
    pool.set_checkpoints(paths)

    assert pool.num_device_resident == 2
    assert disk_loads == ["run_0", "run_1"]
    banner = pool.format_status_banner()
    assert "Loaded 2/3 checkpoints" in banner
    assert "1500 MiB VRAM" in banner
    assert "increase /maxvram to 2250" in banner
    assert "swapping via RAM cache will occur" in banner

    # Pass 1: run_0 (hit), run_1 (hit), run_2 (disk load -> Belady evicts run_1 to RAM, keeps run_0!).
    _, src0 = pool.ensure_loaded(0)
    _, src1 = pool.ensure_loaded(1)
    _, src2 = pool.ensure_loaded(2)
    assert (src0, src1, src2) == ("resident", "resident", "disk")
    assert pool.slots[0].is_device_resident
    assert pool.slots[1].is_ram_cached
    assert pool.slots[2].is_device_resident

    # Pass 2: run_0 (HIT!), run_1 (promoted from RAM cache -> evicts run_0 to RAM), run_2 (HIT!).
    _, src0 = pool.ensure_loaded(0)
    _, src1 = pool.ensure_loaded(1)
    _, src2 = pool.ensure_loaded(2)
    assert (src0, src1, src2) == ("resident", "ram", "resident")
    assert len(disk_loads) == 3  # Zero extra disk reloads thanks to RAM cache!

    # Raising /maxvram to 2400 MiB promotes run_0 from RAM so all 3 are resident simultaneously.
    pool.set_limits(max_vram_mb=2400)
    assert pool.num_device_resident == 3
    assert "Loaded 3/3 checkpoints (2250 MiB VRAM) — all resident" in pool.format_status_banner()

    # Setting /maxram 0 and /maxloaded 1 evicts 2 checkpoints straight to disk (no RAM cache).
    pool.set_limits(max_ram_mb=0, max_loaded=1)
    assert pool.num_device_resident == 1
    assert pool.num_ram_cached == 0
    assert "increase /maxloaded to 3" in pool.format_status_banner()
    assert "swapping via disk will occur" in pool.format_status_banner()


def test_run_chat_repl_multi_checkpoint_eval_and_limit_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1024 * 1024
    ckpt_root = tmp_path / "checkpoints"
    paths = []
    translators: dict[Path, _DummyTranslator] = {}
    for name in ("run_1", "run_2", "run_3"):
        p = ckpt_root / name / "best.pt"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"pt")
        paths.append(p)
        translators[p] = _DummyTranslator()

    def loader(path: Path) -> LoadedCheckpoint:
        return LoadedCheckpoint(
            translator=translators[path],
            step=25000,
            size_bytes=500 * mib,
            location="device",
        )

    pool = CheckpointPool(
        device="cpu",
        loader=loader,
        max_ram_mb=1100,  # fits 2 of 3 (1000 MiB <= 1100 MiB)
    )
    pool.set_checkpoints([paths[0]])

    inputs = iter([
        "/cp run_1 run_2 run_3",
        "He ran to the car.",
        "/maxram 1600",
        "/maxloaded 2",
        "/maxloaded off",
        "/cp",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    state = ChatState(mode_to="da", icfg=InferenceConfig(num_beams=4, do_sample=False))
    console = Console(record=True, no_color=True, width=200)
    run_chat_repl(
        None,
        state,
        console,
        device="cpu",
        history_path=None,
        checkpoint_root=ckpt_root,
        pool=pool,
    )

    for p in paths:
        assert [c[0] for c in translators[p].calls] == ["He ran to the car."]
    rendered = console.export_text()
    assert "Loaded 2/3 checkpoints" in rendered
    assert "increase /maxram to 1500" in rendered
    assert "** " in rendered and "run_1/best.pt" in rendered
    assert "run_2/best.pt" in rendered
    assert "run_3/best.pt" in rendered
    assert "(swapped from disk)" in rendered
    assert "Loaded 3/3 checkpoints (1500 MiB RAM) — all resident" in rendered


def test_cli_chat_accepts_multiple_checkpoints_and_memory_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp1 = tmp_path / "cp1.pt"
    cp2 = tmp_path / "cp2.pt"
    cp1.write_bytes(b"1")
    cp2.write_bytes(b"2")

    loaded_paths: list[Path] = []

    class _DummyModel:
        def parameters(self) -> list[Any]:
            return []

        def buffers(self) -> list[Any]:
            return []

    class _DummyCfg:
        class training:
            precision = "fp32"

        inference = InferenceConfig(num_beams=4, do_sample=False)

    def fake_load_checkpoint(path: Path, *, device: Any = "cpu", include_optimizer: bool = True) -> Any:
        assert include_optimizer is False
        loaded_paths.append(Path(path))
        return _DummyModel(), object(), _DummyCfg(), {"step": 12345}

    monkeypatch.setattr("polyglot.cli.load_checkpoint", fake_load_checkpoint)
    monkeypatch.setattr("polyglot.cli.Translator", lambda *a, **kw: _DummyTranslator())

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "chat",
            "--device",
            "cpu",
            "--max-vram",
            "4096",
            "--max-ram",
            "2048",
            "--max-loaded",
            "2",
            "--checkpoint",
            str(cp1),
            "--checkpoint",
            str(cp2),
        ],
        input="Hej verden\n/quit\n",
    )
    assert result.exit_code == 0, result.output
    assert loaded_paths == [cp1, cp2]
    assert "cp1.pt" in result.output and "cp2.pt" in result.output
    assert "[en] Hej verden" in result.output


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[=>]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _run_pty_session(child_script: str, key_sequence: list[tuple[bytes, float]]) -> str:
    """Spawn a child Python process attached to a real PTY and feed keystrokes."""
    master, slave = pty.openpty()
    pid = os.fork()
    if pid == 0:
        os.setsid()
        os.dup2(slave, 0)
        os.dup2(slave, 1)
        os.dup2(slave, 2)
        os.close(master)
        os.close(slave)
        env = os.environ.copy()
        env["TERM"] = "xterm-256color"
        env["CUDA_VISIBLE_DEVICES"] = ""
        os.execve(sys.executable, [sys.executable, "-c", child_script], env)

    os.close(slave)
    chunks: list[bytes] = []

    def drain(timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 0.05)
            if r:
                try:
                    data = os.read(master, 4096)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break

    drain(0.5)
    for payload, wait_s in key_sequence:
        os.write(master, payload)
        drain(wait_s)

    os.close(master)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"Child failed with status {status}"
    return b"".join(chunks).decode("utf-8", errors="replace")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_pty_pyrepl_tab_toggle_midline_edit_and_persistent_history(tmp_path: Path) -> None:
    history_file = tmp_path / "chat_history"

    child_script = textwrap.dedent(
        f"""
        from pathlib import Path
        from rich.console import Console
        from polyglot.chat import ChatInputSession, ChatState, run_chat_repl
        from polyglot.config import InferenceConfig

        class FakeTranslator:
            def translate(self, text, *, target_lang=None, cfg=None):
                class R:
                    translations = [f"TR({{target_lang or 'auto'}}): {{text}}"]
                    elapsed_sec = 0.005
                    tokens_per_sec = 1000.0
                r = R()
                r.target_lang = target_lang or "en"
                return r

        state = ChatState(mode_to="auto", icfg=InferenceConfig(num_beams=4, do_sample=False))
        session = ChatInputSession(
            state,
            history_path=Path({str(history_file)!r}),
            color=True,
            prefer_backend="pyrepl",
        )
        console = Console(force_terminal=True)
        run_chat_repl(
            FakeTranslator(),
            state,
            console,
            ckpt_path="test.pt",
            step=42,
            device="cpu",
            input_session=session,
        )
        print(f"BACKEND={{session.backend}}", flush=True)
        """
    )

    # 1. Tab (auto -> en)
    # 2. Type "hej verden", Left x6 (\x1bOD), Tab (en -> da), type "smukke ", Enter
    # 3. Type Danish UTF-8 "rødgrød", Shift-Tab (da -> en), Enter
    # 4. Up arrow x2 (\x1bOA) to recall "hej smukke verden", Tab (en -> da), Enter
    # 5. Ctrl-D to exit cleanly and flush history
    output = _run_pty_session(
        child_script,
        [
            (b"\t", 0.15),
            (b"hej verden", 0.15),
            (b"\x1bOD" * 6, 0.15),
            (b"\t", 0.15),
            (b"smukke \r", 0.25),
            ("rødgrød".encode("utf-8"), 0.15),
            (b"\x1b[Z\r", 0.25),
            (b"\x1bOA\x1bOA\t\r", 0.25),
            (b"\x04", 0.3),
        ],
    )

    plain = _strip_ansi(output)
    assert "BACKEND=pyrepl" in plain
    assert "TR(da): hej smukke verden" in plain
    assert "TR(en): rødgrød" in plain
    assert history_file.exists()
    saved_lines = history_file.read_text(encoding="utf-8").splitlines()
    assert "hej smukke verden" in saved_lines
    assert "rødgrød" in saved_lines

    # Verify a second session loads persistent history and Up-arrow recalls last entry.
    output_session2 = _run_pty_session(
        child_script,
        [
            (b"\x1bOA\r", 0.25),
            (b"/quit\r", 0.25),
        ],
    )
    assert "TR(auto): hej smukke verden" in _strip_ansi(output_session2)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_pty_stdlib_readline_fallback_tab_toggle_and_history(tmp_path: Path) -> None:
    history_file = tmp_path / "rl_history"

    child_script = textwrap.dedent(
        f"""
        from pathlib import Path
        from rich.console import Console
        from polyglot.chat import ChatInputSession, ChatState, run_chat_repl
        from polyglot.config import InferenceConfig

        class FakeTranslator:
            def translate(self, text, *, target_lang=None, cfg=None):
                class R:
                    translations = [f"TR({{target_lang or 'auto'}}): {{text}}"]
                    elapsed_sec = 0.005
                    tokens_per_sec = 1000.0
                r = R()
                r.target_lang = target_lang or "en"
                return r

        state = ChatState(mode_to="auto", icfg=InferenceConfig(num_beams=4, do_sample=False))
        session = ChatInputSession(
            state,
            history_path=Path({str(history_file)!r}),
            color=True,
            prefer_backend="readline",
        )
        console = Console(force_terminal=True)
        run_chat_repl(
            FakeTranslator(),
            state,
            console,
            ckpt_path="test.pt",
            step=42,
            device="cpu",
            input_session=session,
        )
        print(f"BACKEND={{session.backend}}", flush=True)
        """
    )

    # Tab (auto -> en), Tab (en -> da), type "godaften\r", Up-arrow + Enter, /quit
    output = _run_pty_session(
        child_script,
        [
            (b"\t", 0.2),
            (b"\t", 0.2),
            (b"godaften\r", 0.25),
            (b"\x1b[A\r", 0.25),
            (b"/quit\r", 0.25),
        ],
    )

    plain = _strip_ansi(output)
    assert "BACKEND=readline" in plain
    assert plain.count("TR(da): godaften") == 2
    assert history_file.exists()
    # Ensure Tab sentinel never polluted history file
    assert "\u200b" not in history_file.read_text(encoding="utf-8", errors="replace")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_pty_pyrepl_cp_tab_completion_hotswap_and_preserved_history(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "checkpoints"
    (ckpt_root / "alpha_60m").mkdir(parents=True)
    (ckpt_root / "beta_60m").mkdir(parents=True)
    (ckpt_root / "alpha_60m" / "best.pt").write_bytes(b"a")
    (ckpt_root / "beta_60m" / "best.pt").write_bytes(b"b")
    history_file = tmp_path / "chat_history"

    child_script = textwrap.dedent(
        f"""
        from pathlib import Path
        from rich.console import Console
        from polyglot.chat import ChatInputSession, ChatState, run_chat_repl
        from polyglot.config import InferenceConfig

        def make_translator(tag):
            class FakeTranslator:
                def translate(self, text, *, target_lang=None, cfg=None):
                    class R:
                        translations = [f"{{tag}}({{target_lang or 'auto'}}): {{text}}"]
                        elapsed_sec = 0.005
                        tokens_per_sec = 1000.0
                    r = R()
                    r.target_lang = target_lang or "en"
                    return r
            return FakeTranslator()

        ckpt_root = Path({str(ckpt_root)!r})
        def loader(path):
            return make_translator(path.parent.name.upper()), 75000

        state = ChatState(mode_to="auto", icfg=InferenceConfig(num_beams=4, do_sample=False))
        session = ChatInputSession(
            state,
            history_path=Path({str(history_file)!r}),
            color=True,
            checkpoint_root=ckpt_root,
            prefer_backend="pyrepl",
        )
        console = Console(force_terminal=True)
        run_chat_repl(
            make_translator("ALPHA_60M"),
            state,
            console,
            ckpt_path=ckpt_root / "alpha_60m" / "best.pt",
            step=10000,
            device="cpu",
            checkpoint_root=ckpt_root,
            checkpoint_loader=loader,
            input_session=session,
        )
        """
    )

    # 1. Translate "Hej verden" on alpha_60m (auto)
    # 2. Type "/cp a<Tab><Tab>b<Tab><Tab>\r" -> completes BOTH "alpha_60m/best.pt beta_60m/best.pt" in one line!
    # 3. Press Tab on empty line -> toggles mode auto -> en (proving Tab toggle still works after /cp completion!)
    # 4. Press Up arrow x2 (\x1bOA\x1bOA) to recall "Hej verden" from history and translate on BOTH checkpoints!
    # 5. /quit
    output = _run_pty_session(
        child_script,
        [
            (b"Hej verden\r", 0.25),
            (b"/cp a\t", 0.15),
            (b"\t", 0.15),
            (b"b\t", 0.15),
            (b"\t", 0.15),
            (b"\r", 0.3),
            (b"\t", 0.15),
            (b"\x1bOA\x1bOA\r", 0.25),
            (b"/quit\r", 0.25),
        ],
    )

    plain = _strip_ansi(output)
    assert "ALPHA_60M(auto): Hej verden" in plain
    assert "Loaded 2/2 checkpoints" in plain
    assert "ALPHA_60M(en): Hej verden" in plain
    assert "BETA_60M(en): Hej verden" in plain
    assert "(to=en, beams=4, 2 ckpts)>" in plain
