"""CPU-only unit tests for `polyglot.storage` Library routing, `<repo_root>/config.yaml`, & offline Hub encapsulation."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from polyglot.config import PolyglotConfig
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.llm.sft import load_hub_dataset
from polyglot.llm.sft_trainer import LLMSFTConfig
from polyglot.storage import (
    StorageConfig,
    default_climbmix_cache_dir,
    default_climbmix_data_dir,
    default_eval_bundle_dir,
    default_hf_cache_dir,
    default_llm_archive_dir,
    default_seq2seq_archive_dir,
    default_sft_cache_dir,
    default_tokenizer_dir,
    download_file_atomic,
    fetch_hf_parquet_split,
    list_parquet_files,
    reset_project_storage_cache,
    resolve_hf_dataset_file_url,
    resolve_library_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_root_template_gitignore_and_no_hardcoded_paths() -> None:
    template_path = REPO_ROOT / "config.yaml-template"
    assert template_path.is_file()
    parsed = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    storage_sec = parsed.get("storage", parsed)
    assert isinstance(storage_sec, dict)
    for expected_key in (
        "library_dir",
        "local_cache_dir",
        "climbmix_data_dir",
        "tokenizer_dir",
        "eval_bundle_dir",
        "hf_base_url",
        "offline",
    ):
        assert expected_key in storage_sec

    gitignore_lines = [
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert "/config.yaml" in gitignore_lines

    # Verify zero hardcoded workstation `/run/media/th/Library` or `huggingface.co` URLs remain
    # in refactored data/config/SFT/CLI modules (all encapsulated inside `polyglot/storage.py`).
    audited_modules = [
        REPO_ROOT / "src/polyglot/cli.py",
        REPO_ROOT / "src/polyglot/reporting.py",
        REPO_ROOT / "src/polyglot/data/datasets.py",
        REPO_ROOT / "src/polyglot/llm/config.py",
        REPO_ROOT / "src/polyglot/llm/data.py",
        REPO_ROOT / "src/polyglot/llm/reporting.py",
        REPO_ROOT / "src/polyglot/llm/sft.py",
        REPO_ROOT / "src/polyglot/llm/sft_trainer.py",
        REPO_ROOT / "src/polyglot/llm/cli.py",
    ]
    for mod_path in audited_modules:
        src_txt = mod_path.read_text(encoding="utf-8")
        assert "/run/media/th/Library" not in src_txt, f"Hardcoded Library path in {mod_path}"
        assert "huggingface.co" not in src_txt, f"Hardcoded HuggingFace URL in {mod_path}"
        assert "urllib.request" not in src_txt, f"Unencapsulated urllib.request in {mod_path}"


def test_project_config_env_routing_and_portable_none_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_root = tmp_path / "magnetic_library"
    nvme_climb = tmp_path / "nvme_climbmix"
    tok_dir = tmp_path / "custom_tok"
    eval_dir = tmp_path / "custom_eval_bundle"
    proj_cfg_path = tmp_path / "workstation_config.yaml"
    proj_cfg_path.write_text(
        yaml.safe_dump(
            {
                "storage": {
                    "library_dir": str(lib_root),
                    "local_cache_dir": str(tmp_path / "local_fallback"),
                    "climbmix_data_dir": str(nvme_climb),
                    "tokenizer_dir": str(tok_dir),
                    "eval_bundle_dir": str(eval_dir),
                    "hf_base_url": "https://mirror.example.org",
                    "offline": False,
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("POLYGLOT_PROJECT_CONFIG", str(proj_cfg_path))
    monkeypatch.delenv("POLYGLOT_LIBRARY_DIR", raising=False)
    monkeypatch.delenv("POLYGLOT_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    reset_project_storage_cache()

    try:
        st = StorageConfig()
        assert resolve_library_dir(storage=st) == lib_root
        assert default_llm_archive_dir(st) == str(lib_root / "checkpoints_llm")
        assert default_seq2seq_archive_dir(st) == str(lib_root / "checkpoints")
        assert default_climbmix_cache_dir(st) == str(lib_root / "llm_data" / "base_data_climbmix")
        assert default_climbmix_data_dir(st) == str(nvme_climb)
        assert default_sft_cache_dir(st) == str(lib_root / "llm_data" / "sft_tasks")
        assert default_hf_cache_dir(st) == str(lib_root / "hf_cache")
        assert default_tokenizer_dir(st) == str(tok_dir)
        assert default_eval_bundle_dir(st) == str(eval_dir)
        assert (
            resolve_hf_dataset_file_url("karpathy/climbmix", "shard_00000.parquet", storage=st)
            == "https://mirror.example.org/datasets/karpathy/climbmix/resolve/main/shard_00000.parquet"
        )

        llm_cfg = PolyglotLLMConfig()
        assert llm_cfg.data.data_dir == str(nvme_climb)
        assert llm_cfg.data.extra_data_dirs == [str(lib_root / "llm_data" / "base_data_climbmix")]
        assert llm_cfg.data.sft_cache_dir == str(lib_root / "llm_data" / "sft_tasks")
        assert llm_cfg.data.tokenizer_dir == str(tok_dir)
        assert llm_cfg.data.eval_bundle_dir == str(eval_dir)
        assert llm_cfg.training.archive_dir == str(lib_root / "checkpoints_llm")

        sft_cfg = LLMSFTConfig()
        assert sft_cfg.training.archive_dir == str(lib_root / "checkpoints_llm")

        seq_cfg = PolyglotConfig()
        assert seq_cfg.storage.resolved_library_dir() == lib_root

        # `POLYGLOT_LIBRARY_DIR` overrides `config.yaml`
        env_lib = tmp_path / "env_override_library"
        monkeypatch.setenv("POLYGLOT_LIBRARY_DIR", str(env_lib))
        assert resolve_library_dir() == env_lib
        assert default_llm_archive_dir() == str(env_lib / "checkpoints_llm")

        # `POLYGLOT_LIBRARY_DIR="none"` disables Library routing for portable machines without cold disk
        monkeypatch.setenv("POLYGLOT_LIBRARY_DIR", "none")
        st_portable = StorageConfig(local_cache_dir=str(tmp_path / "portable_cache"))
        assert resolve_library_dir(storage=st_portable) is None
        assert default_llm_archive_dir(st_portable) is None
        assert default_seq2seq_archive_dir(st_portable) is None
        assert default_sft_cache_dir(st_portable) == str(
            tmp_path / "portable_cache" / "llm_data" / "sft_tasks"
        )
        assert default_hf_cache_dir(st_portable) == str(
            tmp_path / "portable_cache" / "hf_cache"
        )
    finally:
        monkeypatch.delenv("POLYGLOT_PROJECT_CONFIG", raising=False)
        monkeypatch.delenv("POLYGLOT_LIBRARY_DIR", raising=False)
        reset_project_storage_cache()


def test_offline_mode_blocks_network_and_serves_cached_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_urlopen(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Outbound network call attempted while storage.offline=True!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    st_offline = StorageConfig(
        library_dir="none",
        local_cache_dir=str(tmp_path / "offline_cache"),
        offline=True,
    )

    with pytest.raises(FileNotFoundError, match="Offline mode is active"):
        download_file_atomic(
            "https://huggingface.co/datasets/org/repo/resolve/main/shard.parquet",
            tmp_path / "missing.parquet",
            storage=st_offline,
        )

    with pytest.raises(FileNotFoundError, match="Offline mode is active"):
        fetch_hf_parquet_split(
            "org/repo",
            subset="default",
            split="train",
            cache_dir=tmp_path / "empty_split",
            storage=st_offline,
        )

    with pytest.raises(FileNotFoundError, match="Offline mode is active"):
        load_hub_dataset(
            "org/repo",
            subset="default",
            split="train",
            cache_dir=tmp_path / "empty_hub",
            storage=st_offline,
        )

    # Pre-cached local parquet shard loads cleanly in offline mode without touching the network!
    cached_split_dir = tmp_path / "sft_cache" / "org--repo" / "default" / "train"
    cached_split_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"question": ["2+2?"], "answer": ["4"]}),
        cached_split_dir / "0000.parquet",
    )
    ds = load_hub_dataset(
        "org/repo",
        subset="default",
        split="train",
        cache_dir=tmp_path / "sft_cache",
        storage=st_offline,
    )
    assert len(ds) == 1
    assert ds[0]["question"] == "2+2?"

    # Environment flag `POLYGLOT_OFFLINE=1` also enforces offline protection
    monkeypatch.setenv("POLYGLOT_OFFLINE", "1")
    st_env_offline = StorageConfig(library_dir="none")
    assert st_env_offline.is_offline() is True
    with pytest.raises(FileNotFoundError, match="Offline mode is active"):
        download_file_atomic(
            "https://huggingface.co/file.txt",
            tmp_path / "still_blocked.txt",
            storage=st_env_offline,
        )


def test_encapsulated_atomic_download_and_hf_parquet_client_local_http(
    tmp_path: Path,
) -> None:
    sample_pq_bytes_path = tmp_path / "source.parquet"
    pq.write_table(pa.table({"text": ["hello", "polyglot"]}), sample_pq_bytes_path)
    pq_payload = sample_pq_bytes_path.read_bytes()

    class _MockHubHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/datasets/test/tiny/parquet/default/train":
                host, port = self.server.server_address[:2]
                urls = [f"http://{host}:{port}/files/0000.parquet"]
                body = json.dumps(urls).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/files/0000.parquet":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pq_payload)))
                self.end_headers()
                self.wfile.write(pq_payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _MockHubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st = StorageConfig(
            library_dir="none",
            local_cache_dir=str(tmp_path / "cache"),
            hf_base_url=f"http://127.0.0.1:{port}",
            offline=False,
        )
        split_dir = tmp_path / "downloaded_split"
        files = fetch_hf_parquet_split(
            "test/tiny",
            subset="default",
            split="train",
            cache_dir=split_dir,
            storage=st,
        )
        assert len(files) == 1
        assert list_parquet_files(files[0].parent) == files
        assert not list(files[0].parent.glob("*.tmp"))
        tbl = pq.read_table(files[0])
        assert tbl.column("text").to_pylist() == ["hello", "polyglot"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
