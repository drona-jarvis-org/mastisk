"""Configuration.

Settings are layered: built-in defaults -> ``~/.mastisk-brain/config.toml`` -> ``MASTISK_*`` environment variables.
Every knob that shapes the "brain" lives here so behaviour can be tuned without code changes.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def default_home() -> Path:
    return Path(os.environ.get("MASTISK_HOME", Path.home() / ".mastisk-brain")).expanduser()


class LLMConfig(BaseModel):
    provider: Literal["ollama", "openai"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    # Main inference model: multi-step tool use and reasoning. 4-bit quantized 2B for CPU-only use.
    model: str = "qwen3.5:2b-q4_K_M"
    # Fast inference model: simple tool-free answers and sleep/consolidation. Smallest Qwen.
    fast_model: str = "qwen3.5:0.8b-q8_0"
    # Optional override for sleep/consolidation. Empty = use `fast_model`.
    background_model: str = ""
    api_key: str = ""
    # "cpu" forces CPU inference (num_gpu=0). "auto" lets Ollama use the Apple GPU (Metal) when present.
    device: Literal["cpu", "auto"] = "cpu"
    num_thread: int | None = None  # None = Ollama picks (all performance cores)
    temperature: float = 0.2
    num_ctx: int = 8192
    timeout_s: float = 180.0
    keep_alive: str = "15m"  # main model unloads after this idle time
    fast_keep_alive: str = "10m"
    # Thinking models (Qwen3.x etc.) are slower with thinking on; agents rarely need it. None = model default.
    think: bool | None = False
    # "auto": try native tool calling, fall back to JSON protocol if the model lacks it.
    tool_mode: Literal["auto", "native", "json"] = "auto"


class EmbedConfig(BaseModel):
    provider: Literal["fastembed", "hash"] = "fastembed"
    model: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    threads: int | None = None


class RerankConfig(BaseModel):
    enabled: bool = True
    model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # Only rerank when long-term search was needed and there are at least this many candidates.
    min_candidates: int = 4


class NLIConfig(BaseModel):
    """Natural-language-inference cross-encoder: detects contradiction / entailment between memories."""

    enabled: bool = True
    model: str = "Xenova/nli-deberta-v3-xsmall"
    onnx_file: str = "onnx/model_quantized.onnx"
    max_length: int = 256
    contradiction_threshold: float = 0.80
    entailment_threshold: float = 0.85
    idle_unload_s: float = 600.0


class DecisionConfig(BaseModel):
    """Laya: a non-autoregressive System-1 decision model (ModernBERT, 421M). One forward pass returns
    typed answers with probabilities — intent, difficulty, need for tools/web — without generating text."""

    enabled: bool = True
    model: str = "convaiinnovations/laya"
    subfolder: str = ""  # "multilingual" for 100+ languages (smaller, faster), "" for English
    device: str = "cpu"
    min_confidence: float = 0.45  # below this the decision is ignored and the router + main model are used
    # "that's wrong" retracts the last turn's memories, so this is set where the false positives
    # stopped in measurement, not where the score peaked. Lower it and ordinary questions start
    # deleting things; raise it and the user has to say it twice.
    correction_threshold: float = 0.5
    idle_unload_s: float = 900.0
    # Embedding-router thresholds (tool selection, and the fallback when Laya is unavailable).
    router_confident_similarity: float = 0.55
    router_confident_margin: float = 0.08
    # Let the fast Qwen model answer simple, tool-free requests directly (the main model stays asleep).
    fast_answers: bool = True


class MemoryConfig(BaseModel):
    # --- hot tier (the "front of memory") ---
    hot_capacity: int = 512
    hot_confident_similarity: float = 0.80  # cosine; a hot hit above this skips long-term search
    # --- ACT-R base-level activation ---
    decay: float = 0.5  # d in ACT-R; 0.5 is the canonical value
    activation_threshold: float = -6.0  # tau: activation at which recall probability is 50%
    activation_noise: float = 1.0  # s: temperature of the recall-probability sigmoid
    history_size: int = 24  # exact access timestamps kept per memory (rest are approximated)
    # --- retrieval scoring ---
    w_relevance: float = 1.0
    w_activation: float = 0.45
    w_importance: float = 0.35
    w_rerank: float = 0.8
    min_relevance: float = 0.25
    candidate_pool: int = 40
    interference_similarity: float = 0.92  # newer near-duplicate suppresses older one at recall
    # --- encoding ---
    dedupe_similarity: float = 0.95  # re-encoding the same thing = rehearsal, not a new memory
    # --- sleep / consolidation ---
    consolidation_min_age_h: float = 2.0
    cluster_similarity: float = 0.72
    max_clusters_per_sleep: int = 25
    conflict_similarity_low: float = 0.78
    conflict_similarity_high: float = 0.97
    # --- forgetting ---
    forget_recall_threshold: float = 0.35  # below this recall probability, forgetting becomes possible
    forget_rate: float = 0.6  # scales the per-sleep forgetting probability
    dormant_grace_days: float = 30.0  # dormant memories are hard-deleted after this
    seed: int | None = None  # set for deterministic forgetting (tests)


class SafetyConfig(BaseModel):
    # strict: confirm every non-read action; balanced: auto-run reads + harmless actions; trusted: confirm only risky
    mode: Literal["strict", "balanced", "trusted"] = "balanced"
    extra_safe_commands: list[str] = Field(default_factory=list)
    extra_denied_patterns: list[str] = Field(default_factory=list)
    shell_timeout_s: float = 60.0
    max_output_chars: int = 6000


class WebConfig(BaseModel):
    enabled: bool = True
    max_results: int = 5
    fetch_max_chars: int = 8000
    timeout_s: float = 20.0


class AgentConfig(BaseModel):
    max_steps: int = 8
    max_tools_exposed: int = 7
    memories_in_context: int = 6
    history_turns: int = 6
    # A floor, not the test. Whether a memory grounds an answer is decided by its kind and by whether
    # it mentions what was asked (see agent.loop.is_grounded); the score only keeps near-noise out.
    # It must stay low: activation decays, so the memory holding the right answer to "what does
    # `uv python pin` do" sat at 2.10 when fresh and 1.43 a few hours later, and a 2.0 threshold
    # made it forget what it had correctly learned.
    grounding_score: float = 1.2
    skill_hint_similarity: float = 0.78


class BootstrapConfig(BaseModel):
    discover_path_commands: bool = True
    max_commands: int = 2500


class DaemonConfig(BaseModel):
    """Resident process that keeps the brain and CPU models in memory between requests, so a question
    costs inference time only. Models are released when no request has arrived for ``idle_unload_s``."""

    port: int = 8765
    idle_unload_s: float = 300.0  # no question or task for this long -> release the CPU models
    sweep_interval_s: float = 15.0
    confirm_timeout_s: float = 300.0  # how long a tool waits for the client to answer a confirmation
    startup_timeout_s: float = 600.0  # how long `mastisk start` waits for the first load to finish


class Config(BaseModel):
    home: Path = Field(default_factory=default_home)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embed: EmbedConfig = Field(default_factory=EmbedConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    nli: NLIConfig = Field(default_factory=NLIConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)

    @property
    def db_path(self) -> Path:
        return self.home / "brain.sqlite3"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def config_path(self) -> Path:
        return self.home / "config.toml"

    @property
    def pid_path(self) -> Path:
        return self.home / "daemon.json"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.models_dir, self.logs_dir):
            p.mkdir(parents=True, exist_ok=True)


_ENV_MAP: dict[str, tuple[str, str]] = {
    "MASTISK_MODEL": ("llm", "model"),
    "MASTISK_FAST_MODEL": ("llm", "fast_model"),
    "MASTISK_DECISION_MODEL": ("decision", "model"),
    "MASTISK_BACKGROUND_MODEL": ("llm", "background_model"),
    "MASTISK_DEVICE": ("llm", "device"),
    "MASTISK_NLI": ("nli", "enabled"),
    "MASTISK_DECISION": ("decision", "enabled"),
    "MASTISK_LLM_PROVIDER": ("llm", "provider"),
    "MASTISK_LLM_URL": ("llm", "base_url"),
    "MASTISK_LLM_API_KEY": ("llm", "api_key"),
    "MASTISK_EMBED_PROVIDER": ("embed", "provider"),
    "MASTISK_RERANK": ("rerank", "enabled"),
    "MASTISK_SAFETY_MODE": ("safety", "mode"),
    "MASTISK_WEB": ("web", "enabled"),
    "MASTISK_DAEMON_PORT": ("daemon", "port"),
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(home: Path | None = None) -> Config:
    home = (home or default_home()).expanduser()
    data: dict[str, Any] = {"home": str(home)}
    cfg_file = home / "config.toml"
    if cfg_file.exists():
        with cfg_file.open("rb") as f:
            data = _deep_merge(data, tomllib.load(f))
        data["home"] = str(home)
    for env, (section, key) in _ENV_MAP.items():
        if env in os.environ:
            raw: Any = os.environ[env]
            if raw.lower() in {"true", "false", "1", "0"} and key == "enabled":
                raw = raw.lower() in {"true", "1"}
            data.setdefault(section, {})[key] = raw
    return Config.model_validate(data)


DEFAULT_CONFIG_TOML = """\
# Mastisk configuration. Delete a line to fall back to its default.

[llm]
provider = "ollama"              # "ollama" or "openai" (any OpenAI-compatible server: LM Studio, llama.cpp, mlx_lm.server)
base_url = "http://127.0.0.1:11434"
model = "{model}"                 # main inference model: tool use, reasoning (Qwen 2B, 4-bit)
fast_model = "{fast_model}"       # fast inference: simple answers + sleep (smallest Qwen)
device = "cpu"                   # "cpu" = CPU only; "auto" = use the Apple GPU (Metal) when available
think = false                    # disable slow "thinking" mode on reasoning models
tool_mode = "auto"               # auto | native | json

[embed]
provider = "fastembed"           # "fastembed" (ONNX, CPU) or "hash" (no download, lower quality)
model = "BAAI/bge-small-en-v1.5"

[rerank]
enabled = true
model = "Xenova/ms-marco-MiniLM-L-6-v2"

[nli]                            # contradiction detection between memories
enabled = true
model = "Xenova/nli-deberta-v3-xsmall"

[decision]                       # Laya System-1 decision model (non-generative, CPU)
enabled = true
model = "convaiinnovations/laya"
subfolder = ""                   # "multilingual" for non-English use
fast_answers = true

[memory]
hot_capacity = 512
decay = 0.5
forget_rate = 0.6
dormant_grace_days = 30

[safety]
mode = "balanced"                # strict | balanced | trusted

[web]
enabled = true
"""


def write_default_config(cfg: Config, model: str | None = None) -> Path:
    cfg.ensure_dirs()
    if not cfg.config_path.exists():
        cfg.config_path.write_text(
            DEFAULT_CONFIG_TOML.format(model=model or cfg.llm.model, fast_model=cfg.llm.fast_model))
    return cfg.config_path
