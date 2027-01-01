#!/usr/bin/env python3
"""
Populate ~/.nanobot/config.json from config.template.json and environment variables.
Automatically prunes fallback providers whose API keys / local servers are unavailable
so nanobot's native FallbackProvider only routes to configured endpoints.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = REPO_ROOT / "config.template.json"
DEFAULT_OUT = Path.home() / ".nanobot" / "config.json"


def build_config(out_path: Path = DEFAULT_OUT) -> Path:
    load_dotenv(REPO_ROOT / ".env")

    cfg = json.loads(TEMPLATE_PATH.read_text())
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    ollama_base = os.getenv("OLLAMA_API_BASE", "").strip()

    # Set workspace to absolute repo workspace path
    cfg["agents"]["defaults"]["workspace"] = str(REPO_ROOT / "workspace")

    # Configure providers
    if gemini_key:
        cfg["providers"]["gemini"]["api_key"] = gemini_key
    else:
        cfg["providers"].pop("gemini", None)

    if openrouter_key:
        cfg["providers"]["openrouter"]["api_key"] = openrouter_key
    else:
        cfg["providers"].pop("openrouter", None)

    if ollama_base:
        cfg["providers"]["ollama"]["api_base"] = ollama_base
    else:
        cfg["providers"].pop("ollama", None)

    # Filter fallback_models to only active providers and enforce :free on OpenRouter
    active_providers = set(cfg["providers"].keys())
    fallbacks = []
    for fb in cfg["agents"]["defaults"].get("fallback_models", []):
        if fb.get("provider") not in active_providers:
            continue
        if fb.get("provider") == "openrouter" and not str(fb.get("model", "")).endswith(":free"):
            raise ValueError(f"OpenRouter fallback model must end with ':free' to prevent charges: {fb.get('model')}")
        fallbacks.append(fb)
    cfg["agents"]["defaults"]["fallback_models"] = fallbacks

    # If primary provider is missing, promote first available fallback
    if cfg["agents"]["defaults"]["provider"] not in active_providers:
        if fallbacks:
            first = fallbacks.pop(0)
            cfg["agents"]["defaults"]["provider"] = first["provider"]
            cfg["agents"]["defaults"]["model"] = first["model"]
        else:
            raise RuntimeError("No LLM provider configured! Set GEMINI_API_KEY or OPENROUTER_API_KEY.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, indent=2) + "\n")
    os.chmod(out_path, 0o600)
    print(f"Wrote nanobot config to {out_path} (primary={cfg['agents']['defaults']['provider']}/{cfg['agents']['defaults']['model']}, fallbacks={len(fallbacks)})")
    return out_path


if __name__ == "__main__":
    build_config()
