"""Universe resolution: YAML config -> UniverseConfig."""

from __future__ import annotations

from pathlib import Path

from pairs.config import UniverseConfig

DEFAULT_CONFIG_DIR = Path("configs/universes")


def resolve_universe(name: str, config_dir: Path = DEFAULT_CONFIG_DIR) -> UniverseConfig:
    """Load `configs/universes/<name>.yml` and parse as UniverseConfig.

    Accepts either a bare name ("sp500_financials") or a path-like value
    ending in .yml/.yaml for ad-hoc configs.
    """
    path = Path(name) if name.endswith((".yml", ".yaml")) else config_dir / f"{name}.yml"

    if not path.exists():
        raise FileNotFoundError(f"Universe config not found: {path}")

    return UniverseConfig.from_yaml(path)
