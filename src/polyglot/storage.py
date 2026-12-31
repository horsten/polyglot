"""Centralized workstation / cold-`Library` storage routing and HuggingFace / HTTP dataset fetching.

Loads optional local workstation paths from git-ignored `<repo_root>/config.yaml` (see
committed `config.yaml-template`, or `POLYGLOT_PROJECT_CONFIG` env override) with safe
portable `.cache/polyglot` fallbacks when absent, and encapsulates all external HTTP and
HuggingFace Hub dataset downloads behind `StorageConfig` (`offline` network guard,
`HF_TOKEN` auth, atomic `.tmp` + `fsync` + `os.replace` writes).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import yaml

__all__ = [
    "CLIMBMIX_REPO_ID",
    "DEFAULT_HF_BASE_URL",
    "DEFAULT_LOCAL_CACHE_DIR",
    "DEFAULT_PROJECT_CONFIG_PATH",
    "DEFAULT_WORD_LIST_URL",
    "StorageConfig",
    "configure_compiler_cache_env",
    "default_climbmix_cache_dir",
    "default_climbmix_data_dir",
    "default_eval_bundle_dir",
    "default_hf_cache_dir",
    "default_llm_archive_dir",
    "default_local_cache_dir",
    "default_seq2seq_archive_dir",
    "default_sft_cache_dir",
    "default_tokenizer_dir",
    "download_file_atomic",
    "fetch_hf_hub_file",
    "fetch_hf_parquet_split",
    "is_offline_mode",
    "list_parquet_files",
    "load_hf_datasets_dict",
    "load_project_storage_settings",
    "reset_project_storage_cache",
    "resolve_hf_dataset_file_url",
    "resolve_library_dir",
    "resolve_project_config_path",
]

DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_LOCAL_CACHE_DIR = ".cache/polyglot"
CLIMBMIX_REPO_ID = "karpathy/climbmix-400b-shuffle"
DEFAULT_WORD_LIST_URL = (
    "https://raw.githubusercontent.com/dwyl/english-words/refs/heads/master/words_alpha.txt"
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_CONFIG_PATH = _REPO_ROOT / "config.yaml"
_DISABLED_SENTINELS = frozenset({"", "none", "null", "false"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_disabled_spec(value: str | Path | bool | None) -> bool:
    if value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _DISABLED_SENTINELS
    return False


def _is_truthy_env(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY_ENV_VALUES


def resolve_project_config_path(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve `<repo_root>/config.yaml` (or `POLYGLOT_PROJECT_CONFIG` override)."""
    if explicit_path is not None:
        if _is_disabled_spec(explicit_path):
            return None
        return Path(explicit_path).expanduser()

    env_cfg = os.environ.get("POLYGLOT_PROJECT_CONFIG")
    if env_cfg is not None:
        if _is_disabled_spec(env_cfg):
            return None
        return Path(env_cfg.strip()).expanduser()

    return DEFAULT_PROJECT_CONFIG_PATH


def load_project_storage_settings(
    project_config: str | Path | None = None,
) -> dict[str, Any]:
    """Read optional workstation storage settings from `<repo_root>/config.yaml`.

    Supports keys either at root level or nested under `storage:`. Returns `{}` if absent.
    """
    cfg_path = resolve_project_config_path(project_config)
    if cfg_path is None or not cfg_path.is_file():
        return {}
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, Mapping):
        return {}

    merged: dict[str, Any] = {}
    for k in (
        "library_dir",
        "local_cache_dir",
        "climbmix_data_dir",
        "tokenizer_dir",
        "eval_bundle_dir",
        "hf_base_url",
        "offline",
    ):
        if k in raw:
            merged[k] = raw[k]
    nested = raw.get("storage")
    if isinstance(nested, Mapping):
        for k, v in nested.items():
            merged[str(k)] = v
    return merged


def reset_project_storage_cache() -> None:
    """Reset any cached workstation project storage settings (no-op for uncached reads)."""
    return None


def resolve_library_dir(
    explicit: str | Path | None = None,
    *,
    storage: StorageConfig | None = None,
    project_config: str | Path | None = None,
) -> Path | None:
    """Resolve cold/bulk magnetic-disk `library_dir` with deterministic precedence:

    1. `explicit` (or `storage.library_dir` when `storage` is provided): if `""` / `"none"` /
       `"false"` -> `None`; if non-empty -> `Path(explicit).expanduser()`.
    2. `POLYGLOT_LIBRARY_DIR` env var (same `"none"` / `"false"` disable handling).
    3. `<repo_root>/config.yaml` (or `POLYGLOT_PROJECT_CONFIG`) `library_dir` setting.
    4. Safe fallback `None` when unconfigured (routes caches to `local_cache_dir`, `archive_dir=None`).
    """
    eff_explicit = (
        explicit
        if explicit is not None
        else (storage.library_dir if storage is not None else None)
    )
    if eff_explicit is not None:
        if _is_disabled_spec(eff_explicit):
            return None
        return Path(eff_explicit).expanduser()

    env_val = os.environ.get("POLYGLOT_LIBRARY_DIR")
    if env_val is not None:
        if _is_disabled_spec(env_val):
            return None
        return Path(env_val.strip()).expanduser()

    proj = load_project_storage_settings(project_config)
    if "library_dir" in proj:
        raw_lib = proj["library_dir"]
        if raw_lib is None or _is_disabled_spec(raw_lib):
            return None
        return Path(str(raw_lib).strip()).expanduser()

    return None


def default_local_cache_dir(project_config: str | Path | None = None) -> str:
    proj = load_project_storage_settings(project_config)
    raw_local = proj.get("local_cache_dir")
    if isinstance(raw_local, str) and raw_local.strip():
        return str(Path(raw_local.strip()).expanduser())
    return DEFAULT_LOCAL_CACHE_DIR


def configure_compiler_cache_env(
    project_config: str | Path | None = None,
) -> dict[str, str]:
    """Route `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to `<library_dir>/compiler_cache/`.

    Must be called before `torch._inductor` / `triton` initialize so multi-gigabyte
    `max-autotune` kernel caches never accumulate on RAM-backed `/tmp` (`tmpfs`).
    Respects any pre-existing `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` in `os.environ`.
    """
    lib_dir = resolve_library_dir(project_config=project_config)
    if lib_dir is None or not lib_dir.exists():
        return {}
    cache_root = lib_dir / "compiler_cache"
    inductor_dir = cache_root / "torchinductor"
    triton_dir = cache_root / "triton"
    configured: dict[str, str] = {}
    try:
        if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
            inductor_dir.mkdir(parents=True, exist_ok=True)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
            configured["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
        if not os.environ.get("TRITON_CACHE_DIR"):
            triton_dir.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
            configured["TRITON_CACHE_DIR"] = str(triton_dir)
    except OSError:
        return configured
    return configured


@dataclass
class StorageConfig:
    """Configurable cold/bulk `Library` routing, workstation dataset roots, and Hub offline policy."""

    library_dir: str | None = None
    local_cache_dir: str = DEFAULT_LOCAL_CACHE_DIR
    climbmix_data_dir: str | None = None
    tokenizer_dir: str | None = None
    eval_bundle_dir: str | None = None
    hf_base_url: str = DEFAULT_HF_BASE_URL
    offline: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.local_cache_dir, str) or not self.local_cache_dir.strip():
            raise ValueError(
                f"storage.local_cache_dir must be a non-empty path string, got {self.local_cache_dir!r}"
            )
        if not isinstance(self.hf_base_url, str) or not self.hf_base_url.strip():
            raise ValueError(
                f"storage.hf_base_url must be a non-empty URL string, got {self.hf_base_url!r}"
            )
        if not isinstance(self.offline, bool):
            raise ValueError(f"storage.offline must be a bool, got {self.offline!r}")

    def _effective_local_cache_path(self) -> Path:
        if self.local_cache_dir != DEFAULT_LOCAL_CACHE_DIR:
            return Path(self.local_cache_dir).expanduser()
        return Path(default_local_cache_dir()).expanduser()

    def effective_hf_base_url(self) -> str:
        if self.hf_base_url != DEFAULT_HF_BASE_URL:
            return self.hf_base_url.rstrip("/")
        proj = load_project_storage_settings()
        raw_url = proj.get("hf_base_url")
        if isinstance(raw_url, str) and raw_url.strip():
            return raw_url.strip().rstrip("/")
        return self.hf_base_url.rstrip("/")

    def effective_library_dir(self) -> Path | None:
        return resolve_library_dir(self.library_dir)

    def resolved_library_dir(self) -> Path | None:
        return self.effective_library_dir()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> StorageConfig:
        if not raw:
            return cls()
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in valid}
        if kwargs.get("local_cache_dir") is None:
            kwargs.pop("local_cache_dir", None)
        if kwargs.get("hf_base_url") is None:
            kwargs.pop("hf_base_url", None)
        if kwargs.get("offline") is None:
            kwargs.pop("offline", None)
        return cls(**kwargs)

    def is_offline(self) -> bool:
        if (
            bool(self.offline)
            or _is_truthy_env(os.environ.get("POLYGLOT_OFFLINE"))
            or _is_truthy_env(os.environ.get("HF_HUB_OFFLINE"))
        ):
            return True
        proj = load_project_storage_settings()
        return bool(proj.get("offline", False))

    def llm_archive_dir(self) -> str | None:
        lib = self.effective_library_dir()
        return str(lib / "checkpoints_llm") if lib is not None else None

    def seq2seq_archive_dir(self) -> str | None:
        lib = self.effective_library_dir()
        return str(lib / "checkpoints") if lib is not None else None

    def climbmix_cache_dir(self) -> str:
        lib = self.effective_library_dir()
        root = lib if lib is not None else self._effective_local_cache_path()
        return str(root / "llm_data" / "base_data_climbmix")

    def resolve_climbmix_data_dir(self) -> str:
        if self.climbmix_data_dir and not _is_disabled_spec(self.climbmix_data_dir):
            return str(Path(self.climbmix_data_dir).expanduser())
        proj = load_project_storage_settings()
        raw = proj.get("climbmix_data_dir")
        if isinstance(raw, str) and raw.strip() and not _is_disabled_spec(raw):
            return str(Path(raw.strip()).expanduser())
        return self.climbmix_cache_dir()

    def resolve_tokenizer_dir(self) -> str:
        if self.tokenizer_dir and not _is_disabled_spec(self.tokenizer_dir):
            return str(Path(self.tokenizer_dir).expanduser())
        proj = load_project_storage_settings()
        raw = proj.get("tokenizer_dir")
        if isinstance(raw, str) and raw.strip() and not _is_disabled_spec(raw):
            return str(Path(raw.strip()).expanduser())
        return str(self._effective_local_cache_path() / "tokenizer")

    def resolve_eval_bundle_dir(self) -> str:
        if self.eval_bundle_dir and not _is_disabled_spec(self.eval_bundle_dir):
            return str(Path(self.eval_bundle_dir).expanduser())
        proj = load_project_storage_settings()
        raw = proj.get("eval_bundle_dir")
        if isinstance(raw, str) and raw.strip() and not _is_disabled_spec(raw):
            return str(Path(raw.strip()).expanduser())
        return str(self._effective_local_cache_path() / "eval_bundle")

    def sft_cache_dir(self) -> str:
        lib = self.effective_library_dir()
        root = lib if lib is not None else self._effective_local_cache_path()
        return str(root / "llm_data" / "sft_tasks")

    def hf_cache_dir(self) -> str:
        lib = self.effective_library_dir()
        root = lib if lib is not None else self._effective_local_cache_path()
        return str(root / "hf_cache")


def _coerce_storage(storage: StorageConfig | None) -> StorageConfig:
    return storage if storage is not None else StorageConfig()


def is_offline_mode(storage: StorageConfig | None = None) -> bool:
    return _coerce_storage(storage).is_offline()


def default_llm_archive_dir(storage: StorageConfig | None = None) -> str | None:
    return _coerce_storage(storage).llm_archive_dir()


def default_seq2seq_archive_dir(storage: StorageConfig | None = None) -> str | None:
    return _coerce_storage(storage).seq2seq_archive_dir()


def default_climbmix_cache_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).climbmix_cache_dir()


def default_climbmix_data_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).resolve_climbmix_data_dir()


def default_tokenizer_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).resolve_tokenizer_dir()


def default_eval_bundle_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).resolve_eval_bundle_dir()


def default_sft_cache_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).sft_cache_dir()


def default_hf_cache_dir(storage: StorageConfig | None = None) -> str:
    return _coerce_storage(storage).hf_cache_dir()


def list_parquet_files(directory: str | Path) -> list[Path]:
    """Return sorted non-temporary `*.parquet` files in `directory` (empty if missing)."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return []
    return sorted(
        (
            p
            for p in dir_path.iterdir()
            if p.is_file()
            and p.name.endswith(".parquet")
            and not p.name.endswith(".tmp")
            and ".tmp" not in p.suffixes
        ),
        key=lambda p: p.name,
    )


def _build_http_headers(extra_headers: Mapping[str, str] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {"User-Agent": "polyglot-llm/0.1"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    if extra_headers:
        headers.update({str(k): str(v) for k, v in extra_headers.items()})
    return headers


def resolve_hf_dataset_file_url(
    repo_id: str,
    filename: str,
    *,
    revision: str = "main",
    storage: StorageConfig | None = None,
) -> str:
    """Construct a HuggingFace dataset `/resolve/<revision>/<filename>` URL from `StorageConfig`."""
    base = _coerce_storage(storage).effective_hf_base_url()
    clean_repo = repo_id.strip("/")
    rev_q = urllib.parse.quote(revision, safe="")
    clean_file = filename.lstrip("/")
    if not clean_file:
        return f"{base}/datasets/{clean_repo}/resolve/{rev_q}"
    return f"{base}/datasets/{clean_repo}/resolve/{rev_q}/{clean_file}"


def download_file_atomic(
    url: str,
    dest_path: str | Path,
    *,
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 5,
    timeout_sec: float = 60.0,
    storage: StorageConfig | None = None,
) -> Path:
    """Atomically download `url` to `dest_path` via `.tmp` PID+TID staging, `fsync`, and backoff.

    Returns immediately without network I/O when `dest_path` already exists with `size > 0`.
    Raises `FileNotFoundError` before opening any socket when `offline` mode is active.
    """
    dest = Path(dest_path)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    eff_storage = _coerce_storage(storage)
    if eff_storage.is_offline():
        raise FileNotFoundError(
            f"Offline mode is active (storage.offline=True or POLYGLOT_OFFLINE/HF_HUB_OFFLINE=1) "
            f"and cached file is not present on disk: {dest} (url={url})"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    req_headers = _build_http_headers(headers)
    tmp_path = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    attempts = max(1, int(max_attempts))
    last_err: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest)
            return dest
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < attempts:
                time.sleep(min(16.0, float(2 ** (attempt - 1))))

    raise RuntimeError(
        f"Failed to download {url} -> {dest} after {attempts} attempts: {last_err}"
    )


def fetch_hf_parquet_split(
    repo_id: str,
    *,
    subset: str = "default",
    split: str = "train",
    cache_dir: str | Path | None = None,
    storage: StorageConfig | None = None,
) -> list[Path]:
    """Resolve or atomically cache HuggingFace Hub Parquet split files via `/api/datasets/.../parquet`.

    Checks local directory `repo_id` and `<cache_dir>/<repo_slug>/<subset>/<split>/*.parquet` first;
    honors `storage.is_offline()` strictly before making any Hub API request.
    """
    local_repo = Path(repo_id)
    if local_repo.is_dir():
        for candidate_dir in (
            local_repo / subset / split,
            local_repo / split,
            local_repo,
        ):
            files = list_parquet_files(candidate_dir)
            if files:
                return files

    eff_storage = _coerce_storage(storage)
    base_cache = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path(eff_storage.sft_cache_dir())
    )
    repo_slug = repo_id.strip("/").replace("/", "--")
    split_cache_dir = base_cache / repo_slug / subset / split
    cached_files = list_parquet_files(split_cache_dir)
    if cached_files:
        return cached_files

    if eff_storage.is_offline():
        raise FileNotFoundError(
            f"Offline mode is active (storage.offline=True or POLYGLOT_OFFLINE/HF_HUB_OFFLINE=1) "
            f"and dataset split {repo_id!r} ({subset}/{split}) is not cached in {split_cache_dir}."
        )

    base_url = eff_storage.effective_hf_base_url()
    api_url = (
        f"{base_url}/api/datasets/{repo_id.strip('/')}/parquet/"
        f"{urllib.parse.quote(subset, safe='')}/{urllib.parse.quote(split, safe='')}"
    )
    req = urllib.request.Request(api_url, headers=_build_http_headers())
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        parquet_urls = json.loads(resp.read().decode("utf-8"))

    if not isinstance(parquet_urls, list) or not parquet_urls:
        raise ValueError(
            f"HuggingFace Parquet API returned no files for {repo_id} ({subset}/{split}): "
            f"{parquet_urls!r}"
        )

    downloaded: list[Path] = []
    for idx, pq_url in enumerate(parquet_urls):
        url_str = str(pq_url)
        raw_name = Path(urllib.parse.urlparse(url_str).path).name
        if not raw_name.endswith(".parquet"):
            raw_name = f"part_{idx:05d}.parquet"
        dest = split_cache_dir / f"{idx:05d}_{raw_name}"
        downloaded.append(download_file_atomic(url_str, dest, storage=eff_storage))
    return downloaded


def load_hf_datasets_dict(
    repo_id: str,
    config_name: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    storage: StorageConfig | None = None,
) -> Any:
    """Load a HuggingFace `datasets` DatasetDict routed strictly to `default_hf_cache_dir(storage)`."""
    from datasets import DownloadConfig, load_dataset

    eff_storage = _coerce_storage(storage)
    resolved_cache = (
        str(Path(cache_dir).expanduser())
        if cache_dir is not None
        else eff_storage.hf_cache_dir()
    )
    offline = eff_storage.is_offline()
    dl_cfg = DownloadConfig(cache_dir=resolved_cache, local_files_only=offline)
    try:
        if config_name:
            return load_dataset(
                repo_id,
                config_name,
                cache_dir=resolved_cache,
                download_config=dl_cfg,
            )
        return load_dataset(
            repo_id,
            cache_dir=resolved_cache,
            download_config=dl_cfg,
        )
    except Exception as exc:
        if offline:
            raise FileNotFoundError(
                f"Offline mode is active and HuggingFace dataset {repo_id!r} "
                f"({config_name or 'default'}) is not cached under {resolved_cache}: {exc}"
            ) from exc
        raise


def fetch_hf_hub_file(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "dataset",
    cache_dir: str | Path | None = None,
    storage: StorageConfig | None = None,
) -> Path:
    """Download/resolve a single HuggingFace Hub file routed strictly to `default_hf_cache_dir(storage)`."""
    from huggingface_hub import hf_hub_download

    eff_storage = _coerce_storage(storage)
    resolved_cache = (
        str(Path(cache_dir).expanduser())
        if cache_dir is not None
        else eff_storage.hf_cache_dir()
    )
    offline = eff_storage.is_offline()
    try:
        out = hf_hub_download(
            repo_id,
            filename,
            repo_type=repo_type,
            cache_dir=resolved_cache,
            local_files_only=offline,
        )
        return Path(out)
    except Exception as exc:
        if offline:
            raise FileNotFoundError(
                f"Offline mode is active and HuggingFace Hub file {repo_id}/{filename} "
                f"is not cached under {resolved_cache}: {exc}"
            ) from exc
        raise
