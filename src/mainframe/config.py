"""Configuration — single source of truth for models, lanes, index, capture,
and service knobs. The top-level model sections are the shape the
shipped presets and existing config files already use."""

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path.home() / ".claude" / "mainframe" / "config.json"
PRESETS_DIR = Path(__file__).resolve().parents[2] / "configs"


class ConfigError(RuntimeError):
    """A config file that EXISTS but cannot be read or parsed.

    Falling back to DEFAULTS looks harmless until you notice what the defaults
    say: `include_projects` is empty, which means EVERY project under
    `repos_dir`. A truncated file would turn a carefully scoped daemon into an
    all-repository ingest, quietly, on the next restart. Refusing to start is
    the safe failure; a MISSING file still gets the defaults, which are
    correct for a first run."""

DEFAULTS = {
    "paths": {
        "mainframe_dir": str(Path.home() / ".claude" / "mainframe"),
        "repos_dir": str(Path.home() / "repos"),
        "model_cache": str(Path.home() / ".claude" / "mainframe" / ".models"),
        "include_projects": [],
        "exclude_projects": [],
    },
    "service": {"port": 7433, "token": None, "prewarm": False, "tick_seconds": 5,
                "shutdown_timeout_seconds": 300},
    "embedder": {
        "model": "microsoft/harrier-oss-v1-0.6b",
        "quantize": False,
        "batch_size": 8,
        "max_seq_length": 2048,
        "query_prefix": "",
        "encoding": "native",
        "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "query_prompt": "web_search_query",
    },
    "reranker": {"model": "Qwen/Qwen3-Reranker-0.6B", "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
                 "enabled": True, "heading_inject": True, "quantize": False,
                 # None = the model's built-in default instruction; a string
                 # replaces it for every query.
                 "instruction": None},
    "consolidator": {"model": "Qwen/Qwen2.5-3B-Instruct", "enabled": False, "quantize": True,
                     "max_new_tokens": 4096},
    "nli": {"model": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "enabled": False,
            "threshold": 0.7},
    "models": {"retry_minutes": 15},
    "chunker": {"chunk_size": 256, "overlap_ratio": 0.35, "strip_frontmatter": False,
                # Regex patterns (re.search against the chunk's HEADING) whose
                # match drops that whole section before hashing/embedding/FTS.
                # A CORPUS POLICY knob (e.g. generated run-telemetry sections
                # that are lexically dense but carry no knowledge), not a
                # quality knob. Empty (default) = identical to today.
                "drop_headings": []},
    "search": {"candidate_pool": 20, "rerank_top_k": 3, "recency_weight": 0.0,
               "recency_halflife_days": 90},
    "tiers": {"library": 0.90, "project": 0.93, "docs": 0.95, "research": 0.97, "decision": 0.97, "note": 0.97,
              "session": 1.05},
    "index": {"debounce_seconds": 10, "rescan_hours": 6, "cleanup_minutes": 120,
              "read_consistency_seconds": 30, "batch_cap": 200,
              "optimize_versions": 20, "optimize_fragments": 10, "optimize_cooldown_seconds": 900},
    "capture": {"exclude_projects": [], "min_prompts": 2, "daily_cap": 20,
                "max_transcript_bytes": 8 * 1024 * 1024},
    "contextual": {"enabled": False, "model": "claude-haiku-4-5"},
    # The compaction distiller. `shadow` distils the allowlisted projects'
    # compaction summaries and publishes nothing.
    "distill": {"mode": "off", "projects": [], "interval_minutes": 30, "max_calls_per_day": 60},
}

DISTILL_MODES = ("off", "shadow")
# A repository's own directory name: no separator, drive, glob or leading or
# trailing dot (Windows drops a trailing one, so `alpha.` would be `alpha`).
_PLAIN_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?")

# Keys whose reader is gone (the consolidation `memory.*` block, #82) but which
# a live config may still set: accepted, ignored, and named once in the log.
# Delete the set one release after it ships; the keys then refuse like any
# other unknown one. `memory.consolidate_threshold` is deliberately absent.
DEPRECATED_KEYS = frozenset({
    "memory.threshold", "memory.settle_minutes", "memory.check_interval_minutes",
    "memory.vram_footprint_gb", "memory.vram_margin_gb", "memory.char_budget",
})
_WARNED_DEPRECATED: set[str] = set()

_ENV_OVERRIDES = {
    "MAINFRAME_EMBEDDER_MODEL": ("embedder", "model", str),
    "MAINFRAME_RERANKER_MODEL": ("reranker", "model", str),
    "MAINFRAME_RERANKER_QUANTIZE": ("reranker", "quantize",
                                    lambda v: v.strip().lower() in ("1", "true", "yes")),
    "MAINFRAME_NLI_MODEL": ("nli", "model", str),
    "MAINFRAME_CONSOLIDATOR_MODEL": ("consolidator", "model", str),
    "MAINFRAME_CHUNK_SIZE": ("chunker", "chunk_size", int),
    "MAINFRAME_OVERLAP": ("chunker", "overlap_ratio", float),
    "MAINFRAME_REPOS_DIR": ("paths", "repos_dir", str),
    "MAINFRAME_DIR": ("paths", "mainframe_dir", str),
    "MAINFRAME_PORT": ("service", "port", int),
}


def deep_copy(d: dict) -> dict:
    return json.loads(json.dumps(d))


def _validate_drop_headings(chunker: dict) -> None:
    """Compile every `chunker.drop_headings` pattern at config load, not at
    ingest: a 45-minute rebuild must not be the thing that discovers a typo."""
    for pattern in chunker.get("drop_headings") or []:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ConfigError(
                f"chunker.drop_headings pattern {pattern!r} does not compile: {e}") from e


def _validate_distill(config: dict) -> None:
    """The distiller reads session transcripts and spends model calls: every
    value is checked at load, and a wrong one refuses to start."""
    from mainframe.distill.budget import MIN_CALLS_PER_DAY
    d = config.get("distill")
    if not isinstance(d, dict):
        raise ConfigError(f"distill must be an object, got {type(d).__name__}")
    if d.get("mode") == "publish":
        raise ConfigError("distill.mode 'publish' is refused: nothing is published until publishing "
                          "is built and gated; use 'shadow'")
    if d.get("mode") not in DISTILL_MODES:
        raise ConfigError(f"distill.mode must be one of {', '.join(DISTILL_MODES)}: {d.get('mode')!r}")
    projects = d.get("projects")
    if not isinstance(projects, list) or not all(isinstance(p, str) and _PLAIN_NAME.fullmatch(p)
                                                 for p in projects):
        raise ConfigError(f"distill.projects must be a list of plain project names under repos_dir: {projects!r}")
    for key, low in (("interval_minutes", 1), ("max_calls_per_day", MIN_CALLS_PER_DAY)):
        if type(d.get(key)) is not int or d[key] < low:      # bool is not an int here
            raise ConfigError(f"distill.{key} must be a whole number >= {low}: {d.get(key)!r}")
    if d["interval_minutes"] > 1440:            # a day; a wait past threading.TIMEOUT_MAX kills the worker
        raise ConfigError(f"distill.interval_minutes must be at most 1440: {d['interval_minutes']!r}")


def _reset_reranker_revision_for_model_change(current: dict, override: dict) -> None:
    if override.get("model") not in (None, current.get("model")):
        current["revision"] = None


def _reset_contract_for_model_change(current: dict, override: dict) -> None:
    """Start a fresh encoding contract when a configuration layer changes models.

    A model-only override predates native encoding and therefore means legacy
    Sentence Transformers behavior. An explicit native selection may replace
    these neutral values in the same layer; missing required fields are then
    rejected by `native_contract` instead of leaking from the previous model.
    """
    model = override.get("model")
    if model is None or model == current.get("model"):
        return
    current.update({"encoding": override.get("encoding", "legacy"),
                    "revision": None, "query_prompt": None})


def _deep_merge(base: dict, override: dict, source: str = "", prefix: str = "") -> None:
    """Merge `override` into `base`.

    With a `source`, a key `base` does not define is REFUSED instead of merged:
    an unknown key is a typo, and a typo that merges silently becomes a setting
    the user believes is in force and which nothing ever reads. A leading
    underscore marks a comment (`_name`, `_vram` in the presets) and is allowed
    anywhere. Presets pass no `source` — they are repo-shipped, not hand-typed,
    and a test holds every shipped preset to the same rule."""
    if not prefix and isinstance(base.get("embedder"), dict) \
            and isinstance(override.get("embedder"), dict):
        _reset_contract_for_model_change(base["embedder"], override["embedder"])
    if not prefix and isinstance(base.get("reranker"), dict) \
            and isinstance(override.get("reranker"), dict):
        _reset_reranker_revision_for_model_change(base["reranker"], override["reranker"])
    for key, val in override.items():
        path = f"{prefix}{key}"
        if source and key not in base and not key.startswith("_"):
            if path in DEPRECATED_KEYS:
                if path not in _WARNED_DEPRECATED:
                    _WARNED_DEPRECATED.add(path)
                    logger.warning(f"config key {path!r} in {source} is deprecated: nothing reads it, "
                                   "so it is ignored. Delete it; a later release refuses it.")
                continue
            if isinstance(val, dict) and any(d.startswith(f"{path}.") for d in DEPRECATED_KEYS):
                # A removed section: check its keys against the deprecated set
                # alone, so a sibling that was never valid still refuses.
                _deep_merge({}, val, source, f"{path}.")
                continue
            raise ConfigError(
                f"unknown config key {path!r} in {source}: nothing reads it, so it would be "
                f"silently ignored. Known keys here: {', '.join(sorted(base)) or '(none)'}")
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val, source, f"{path}.")
        else:
            base[key] = val


def load_preset(name: str) -> dict:
    preset_path = PRESETS_DIR / f"{name}.json"
    if not preset_path.exists():
        available = [p.stem for p in PRESETS_DIR.glob("*.json")] if PRESETS_DIR.exists() else []
        raise FileNotFoundError(f"Preset '{name}' not found. Available: {', '.join(available)}")
    config = deep_copy(DEFAULTS)
    _deep_merge(config, json.loads(preset_path.read_text(encoding="utf-8")))
    return config


def list_presets() -> list[dict]:
    if not PRESETS_DIR.exists():
        return []
    out = []
    for p in sorted(PRESETS_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({"name": p.stem, "description": data.get("_name", ""),
                    "vram": data.get("_vram", "unknown")})
    return out


def load_config(config_path: Path | None = None) -> dict:
    """explicit path > MAINFRAME_CONFIG > ~/.claude/mainframe/config.json; then
    MAINFRAME_PRESET as the base; env overrides applied last; paths expanded."""
    if config_path is None:
        env_path = os.environ.get("MAINFRAME_CONFIG")
        config_path = Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_PATH
    preset = os.environ.get("MAINFRAME_PRESET")
    config = load_preset(preset) if preset else deep_copy(DEFAULTS)
    if Path(config_path).exists():
        try:
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ConfigError(f"cannot read config {config_path}: {e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"config {config_path} must be a JSON object, got {type(data).__name__}")
        _deep_merge(config, data, source=str(config_path))
        logger.info(f"Loaded config from {config_path}")
    for env_key, (section, key, cast) in _ENV_OVERRIDES.items():
        val = os.environ.get(env_key)
        if val is not None:
            cast_value = cast(val)
            target = config.setdefault(section, {})
            if section == "embedder" and key == "model":
                _reset_contract_for_model_change(target, {"model": cast_value})
            if section == "reranker" and key == "model":
                _reset_reranker_revision_for_model_change(target, {"model": cast_value})
            target[key] = cast_value
    for k, v in config.get("paths", {}).items():
        if isinstance(v, str):  # include_projects/exclude_projects are glob lists, not paths
            config["paths"][k] = str(Path(v).expanduser())
    from mainframe.core.encoding import native_contract
    try:
        native_contract(config)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    _validate_drop_headings(config["chunker"])
    _validate_distill(config)
    return config


def _cached_repo_revisions(cache_dirs: list) -> dict[str, set[str]]:
    """Cached repo IDs mapped to resolvable commit hashes, branches, and tags."""
    from huggingface_hub import scan_cache_dir
    repos: dict[str, set[str]] = {}
    for d in cache_dirs:
        try:
            info = scan_cache_dir(d) if d else scan_cache_dir()
            for repo in info.repos:
                revisions = repos.setdefault(repo.repo_id, set())
                for revision in repo.revisions:
                    revisions.add(revision.commit_hash)
                    revisions.update(revision.refs)
        except Exception:
            continue
    return repos


def hf_offline_if_cached(config: dict) -> bool:
    """Set HF_HUB_OFFLINE=1 when every enabled model revision is cached, so a hub
    outage cannot hang a model load. Respects an explicit
    user setting; stays online when any model is missing."""
    if "HF_HUB_OFFLINE" in os.environ:
        return False
    models = [config["embedder"]]
    for key in ("reranker", "nli", "consolidator"):
        section = config.get(key, {})
        if section.get("enabled", True):
            models.append(section)
    cached = _cached_repo_revisions([None, config["paths"].get("model_cache")])
    if all(section["model"] in cached
           and (not section.get("revision")
                or section["revision"] in cached[section["model"]])
           for section in models):
        os.environ["HF_HUB_OFFLINE"] = "1"
        return True
    return False
