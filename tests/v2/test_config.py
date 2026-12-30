import json
from pathlib import Path

import pytest

from mainframe.config import DEFAULTS, ConfigError, deep_copy, load_config, load_preset


def test_default_stack_uses_the_measured_harrier_contract(tmp_path, monkeypatch):
    from mainframe.core.encoding import native_contract

    for name in ("MAINFRAME_PRESET", "MAINFRAME_EMBEDDER_MODEL", "MAINFRAME_RERANKER_MODEL",
                 "MAINFRAME_RERANKER_QUANTIZE"):
        monkeypatch.delenv(name, raising=False)
    config = load_config(tmp_path / "first-run.json")
    assert config["embedder"]["model"] == "microsoft/harrier-oss-v1-0.6b"
    contract = native_contract(config)
    assert contract["revision"] == "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
    assert contract["query_prompt"] == "web_search_query"
    assert contract["dtype"] == "bfloat16" and contract["max_seq_length"] == 2048
    assert config["reranker"]["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert config["reranker"]["revision"] == "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    assert config["reranker"]["quantize"] is False
    assert not config["consolidator"]["enabled"] and not config["nli"]["enabled"]


@pytest.mark.parametrize("name", ["gpu-max", "gpu-light", "gpu-shared", "v2-harrier"])
def test_gpu_presets_use_the_same_harrier_encoding(name):
    from mainframe.core.encoding import native_contract

    config = load_preset(name)
    assert config["embedder"]["model"] == "microsoft/harrier-oss-v1-0.6b"
    assert native_contract(config) == native_contract(DEFAULTS)
    assert config["reranker"]["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert config["reranker"]["revision"] == "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    assert config["reranker"]["quantize"] is False


def test_defaults_have_required_sections():
    for key in ("paths", "service", "embedder", "reranker", "consolidator", "nli", "models",
                "chunker", "search", "tiers", "index", "capture", "contextual"):
        assert key in DEFAULTS, key
    assert "memory" not in DEFAULTS      # retired with the unbuilt consolidation (#82)
    assert DEFAULTS["service"]["port"] == 7433 and DEFAULTS["service"]["prewarm"] is False
    assert DEFAULTS["index"]["cleanup_minutes"] == 120
    assert DEFAULTS["index"]["read_consistency_seconds"] == 30
    assert DEFAULTS["capture"]["daily_cap"] == 20 and DEFAULTS["capture"]["min_prompts"] == 2
    assert DEFAULTS["search"]["candidate_pool"] == 20
    assert DEFAULTS["tiers"]["session"] == 1.05
    assert DEFAULTS["tiers"]["decision"] == DEFAULTS["tiers"]["note"] == DEFAULTS["tiers"]["research"]


def test_load_config_merges_file_and_env(tmp_path, monkeypatch):
    cfgp = tmp_path / "config.json"
    cfgp.write_text(json.dumps({"service": {"port": 8000}, "paths": {"repos_dir": "~/r"}}), encoding="utf-8")
    monkeypatch.setenv("MAINFRAME_CONFIG", str(cfgp))
    monkeypatch.setenv("MAINFRAME_PORT", "9001")
    monkeypatch.setenv("MAINFRAME_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    c = load_config()
    assert c["service"]["port"] == 9001                      # env beats file
    assert c["reranker"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert "~" not in c["paths"]["repos_dir"]                 # expanded
    assert c["chunker"]["chunk_size"] == 256                  # default retained


def test_v1_embedder_config_without_encoding_keeps_legacy_semantics(tmp_path, monkeypatch):
    old = tmp_path / "old-config.json"
    old.write_text(json.dumps({"embedder": {
        "model": "Qwen/Qwen3-Embedding-8B", "quantize": True,
        "batch_size": 8, "max_seq_length": 2048,
        "query_prefix": "Instruct: Find project knowledge\nQuery: ",
    }}), encoding="utf-8")
    monkeypatch.delenv("MAINFRAME_PRESET", raising=False)
    monkeypatch.delenv("MAINFRAME_EMBEDDER_MODEL", raising=False)

    embedder = load_config(old)["embedder"]

    assert embedder["model"] == "Qwen/Qwen3-Embedding-8B"
    assert embedder["encoding"] == "legacy"
    assert embedder["revision"] is None and embedder["query_prompt"] is None
    assert embedder["quantize"] is True
    assert embedder["query_prefix"].startswith("Instruct:")


def test_embedder_model_env_override_replaces_native_contract(tmp_path, monkeypatch):
    configured = tmp_path / "native.json"
    configured.write_text(json.dumps({"embedder": {"batch_size": 3}}), encoding="utf-8")
    monkeypatch.delenv("MAINFRAME_PRESET", raising=False)
    monkeypatch.setenv("MAINFRAME_EMBEDDER_MODEL", "BAAI/bge-small-en-v1.5")

    embedder = load_config(configured)["embedder"]

    assert embedder["model"] == "BAAI/bge-small-en-v1.5"
    assert embedder["encoding"] == "legacy"
    assert embedder["revision"] is None and embedder["query_prompt"] is None
    assert embedder["batch_size"] == 3


def test_changed_native_model_must_supply_its_own_contract(tmp_path, monkeypatch):
    custom = tmp_path / "custom-native.json"
    custom.write_text(json.dumps({"embedder": {
        "model": "example/native-embedder", "encoding": "native", "quantize": False,
    }}), encoding="utf-8")
    monkeypatch.delenv("MAINFRAME_PRESET", raising=False)
    monkeypatch.delenv("MAINFRAME_EMBEDDER_MODEL", raising=False)

    with pytest.raises(ConfigError, match="pinned 40-character embedder.revision"):
        load_config(custom)


def test_changed_native_model_accepts_an_explicit_complete_contract(tmp_path, monkeypatch):
    custom = tmp_path / "custom-native.json"
    custom.write_text(json.dumps({"embedder": {
        "model": "example/native-embedder", "encoding": "native",
        "revision": "b" * 40, "query_prompt": None, "quantize": False,
    }}), encoding="utf-8")
    monkeypatch.delenv("MAINFRAME_PRESET", raising=False)
    monkeypatch.delenv("MAINFRAME_EMBEDDER_MODEL", raising=False)

    embedder = load_config(custom)["embedder"]

    assert embedder["encoding"] == "native"
    assert embedder["revision"] == "b" * 40
    assert embedder["query_prompt"] is None


def test_explicit_path_beats_env(tmp_path, monkeypatch):
    a = tmp_path / "a.json"; a.write_text(json.dumps({"service": {"port": 1}}), encoding="utf-8")
    b = tmp_path / "b.json"; b.write_text(json.dumps({"service": {"port": 2}}), encoding="utf-8")
    monkeypatch.setenv("MAINFRAME_CONFIG", str(a))
    assert load_config(b)["service"]["port"] == 2


def test_presets_still_load():
    c = load_preset("cpu-only")
    assert c["consolidator"]["enabled"] is False
    assert c["service"]["port"] == 7433  # preset merges over DEFAULTS


def test_reranker_quantization_can_be_configured_in_json(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"reranker": {"quantize": False}}), encoding="utf-8")
    monkeypatch.delenv("MAINFRAME_RERANKER_QUANTIZE", raising=False)
    assert load_config(path)["reranker"]["quantize"] is False
    monkeypatch.setenv("MAINFRAME_RERANKER_QUANTIZE", "true")
    assert load_config(path)["reranker"]["quantize"] is True
    assert DEFAULTS["reranker"]["quantize"] is False


def test_reranker_instruction_can_be_configured_in_json(tmp_path):
    """`reranker.py` has read `cfg.get("instruction", ...)` since native Qwen3
    scoring landed, but DEFAULTS never defined the key — so the typo guard in
    `_deep_merge` refused it as unknown, and the documented knob was
    unreachable from a user config. DEFAULTS default is None (the model's
    built-in instruction); a string overrides it for every query."""
    assert DEFAULTS["reranker"]["instruction"] is None

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"reranker": {
        "instruction": "Given a legal contract clause, retrieve the passage that defines it",
    }}), encoding="utf-8")
    config = load_config(path)
    assert config["reranker"]["instruction"] == (
        "Given a legal contract clause, retrieve the passage that defines it")


def test_a_broken_config_refuses_instead_of_widening_the_scope(tmp_path, monkeypatch):
    """A truncated file used to log a warning and fall back to DEFAULTS — where
    `include_projects` is empty, i.e. EVERY project under repos_dir. A daemon
    scoped to two repos would silently start ingesting two hundred."""
    scoped = {"paths": {"include_projects": ["mainframe-mcp"]}}
    good = tmp_path / "good.json"
    good.write_text(json.dumps(scoped), encoding="utf-8")
    assert load_config(good)["paths"]["include_projects"] == ["mainframe-mcp"]

    truncated = tmp_path / "truncated.json"
    truncated.write_text(json.dumps(scoped)[:-8], encoding="utf-8")
    with pytest.raises(ConfigError, match="truncated.json"):
        load_config(truncated)

    not_an_object = tmp_path / "list.json"
    not_an_object.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON object"):
        load_config(not_an_object)

    # a MISSING file is a first run, and the defaults are right for it
    monkeypatch.delenv("MAINFRAME_CONFIG", raising=False)
    assert load_config(tmp_path / "absent.json")["paths"]["include_projects"] == []


def test_an_unknown_config_key_is_refused_by_name(tmp_path):
    """A typo used to merge silently, so the user believed a setting was in
    force and nothing read it. `chunker.min_section_tokens` and
    `index.vector_index_rows` were exactly that in reverse: shipped defaults
    with no reader at all."""
    bad = tmp_path / "typo.json"
    bad.write_text(json.dumps({"chunker": {"chunk_sizes": 512}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="chunker.chunk_sizes"):
        load_config(bad)
    assert "chunk_size" in str(pytest.raises(ConfigError, load_config, bad).value)   # names the neighbours

    section = tmp_path / "section.json"
    section.write_text(json.dumps({"chunkr": {"chunk_size": 512}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="chunkr"):
        load_config(section)

    assert "min_section_tokens" not in DEFAULTS["chunker"]
    assert "vector_index_rows" not in DEFAULTS["index"]


@pytest.mark.parametrize("section,key", [
    ("reranker", "top_k"), ("search", "fetch_multiplier"), ("chunker", "min_section_tokens"),
    ("tiers", "archive"), ("memory", "consolidate_threshold"),
])
def test_retired_v1_keys_are_refused_like_any_other_unknown_key(tmp_path, section, key):
    """The retired stdio server read the same config file and owned these
    keys, so they were exempted while both builds shared it. Nothing reads
    them now; an exemption that outlived its reader would let a dead setting
    pass as one in force. The refusal names the key so the fix is one line."""
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({"_note": "a comment", section: {key: 3}}), encoding="utf-8")
    with pytest.raises(ConfigError, match=f"{section}.{key}"):
        load_config(stale)


@pytest.fixture
def fresh_deprecation_warnings(monkeypatch):
    from mainframe import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "_WARNED_DEPRECATED", set())


def test_a_removed_memory_key_still_starts_and_warns_once(tmp_path, caplog, fresh_deprecation_warnings):
    """`memory.*` had no reader since the consolidation was dropped (#82), but a
    live config may still set it: it starts, the key is ignored, and the log
    names it once per process."""
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"memory": {"threshold": 9, "char_budget": 1}, "service": {"port": 8124}}),
                   encoding="utf-8")
    with caplog.at_level("WARNING", logger="mainframe.config"):
        config = load_config(old)
        load_config(old)                                   # a second load does not repeat it
    assert config["service"]["port"] == 8124 and "memory" not in config
    warned = [r.getMessage() for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(warned) == 2 and any("memory.threshold" in w for w in warned) \
        and any("memory.char_budget" in w for w in warned)


def test_a_removed_key_beside_live_ones_is_ignored(tmp_path, fresh_deprecation_warnings):
    """A copy of an old preset or of the old defaults carries `search.rerank_top_k`."""
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"search": {"rerank_top_k": 5, "candidate_pool": 30}}), encoding="utf-8")
    search = load_config(old)["search"]
    assert search["candidate_pool"] == 30 and "rerank_top_k" not in search


@pytest.mark.parametrize("key", ["threshold", "settle_minutes", "check_interval_minutes",
                                 "vram_footprint_gb", "vram_margin_gb", "char_budget"])
def test_every_removed_memory_key_is_accepted(tmp_path, fresh_deprecation_warnings, key):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"memory": {key: 1}}), encoding="utf-8")
    assert "memory" not in load_config(old)


def test_a_deprecated_section_does_not_excuse_its_other_keys(tmp_path, fresh_deprecation_warnings):
    """Only the six named keys are exempt: `memory.consolidate_threshold` and a
    plain unknown key beside them still refuse."""
    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({"memory": {"threshold": 5, "thresholds": 5}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="memory.thresholds"):
        load_config(mixed)
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text(json.dumps({"memoryy": {"threshold": 5}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="memoryy"):
        load_config(unrelated)


def test_comments_are_tolerated_and_every_shipped_preset_passes_the_unknown_key_rule(tmp_path):
    commented = tmp_path / "commented.json"
    commented.write_text(json.dumps({"_note": "a comment", "service": {"port": 8123}}),
                         encoding="utf-8")
    assert load_config(commented)["service"]["port"] == 8123
    # Presets merge without the check (repo-shipped, not hand-typed), so hold
    # them to it here: a dead key in a preset is the silent setting the
    # refusal exists to prevent.
    from mainframe.config import PRESETS_DIR, _deep_merge
    presets = sorted(PRESETS_DIR.glob("*.json"))
    assert presets
    for path in presets:
        _deep_merge(deep_copy(DEFAULTS), json.loads(path.read_text(encoding="utf-8")),
                    source=path.name)
        assert load_preset(path.stem)["service"]["port"] == 7433


def test_deep_copy_is_independent():
    a = deep_copy(DEFAULTS)
    a["search"]["candidate_pool"] = 1
    assert DEFAULTS["search"]["candidate_pool"] == 20


def _config(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_distill_defaults_off_and_accepts_shadow(tmp_path):
    assert load_config(tmp_path / "absent.json")["distill"] == {
        "mode": "off", "projects": [], "interval_minutes": 30, "max_calls_per_day": 60}
    cfg = load_config(_config(tmp_path, {"distill": {"mode": "shadow", "projects": ["alpha", "beta.js"],
                                                     "max_calls_per_day": 4}}))
    assert cfg["distill"]["mode"] == "shadow" and cfg["distill"]["projects"] == ["alpha", "beta.js"]


@pytest.mark.parametrize("distill,match", [
    ({"mode": "publish"}, "publish"),
    ({"mode": "on"}, "distill.mode"),
    ({"projects": "alpha"}, "distill.projects"),
    ({"projects": ["../alpha"]}, "distill.projects"),
    ({"projects": ["a/b"]}, "distill.projects"),
    ({"projects": ["a\\b"]}, "distill.projects"),
    ({"projects": ["C:/repos/alpha"]}, "distill.projects"),
    ({"projects": [".hidden"]}, "distill.projects"),
    ({"projects": ["alpha."]}, "distill.projects"),
    ({"projects": ["al*"]}, "distill.projects"),
    ({"projects": [1]}, "distill.projects"),
    ({"interval_minutes": 0}, "distill.interval_minutes"),
    ({"interval_minutes": True}, "distill.interval_minutes"),
    ({"interval_minutes": 30.0}, "distill.interval_minutes"),
    ({"interval_minutes": 1441}, "distill.interval_minutes"),          # a day at most
    ({"interval_minutes": 10 ** 9}, "distill.interval_minutes"),
    ({"max_calls_per_day": 3}, "distill.max_calls_per_day"),
    ({"max_calls_per_day": "60"}, "distill.max_calls_per_day"),
    ({"max_calls_per_day": False}, "distill.max_calls_per_day"),
    ({"limit": 5}, "distill.limit"),
])
def test_distill_refusals(tmp_path, distill, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_config(tmp_path, {"distill": distill}))


@pytest.mark.parametrize("value", ["shadow", ["shadow"], None, 1])
def test_distill_must_merge_to_a_mapping(tmp_path, value):
    with pytest.raises(ConfigError, match="distill"):
        load_config(_config(tmp_path, {"distill": value}))
