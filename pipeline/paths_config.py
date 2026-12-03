"""Central path configuration loader reading configs/paths.yaml or SURVICMIL_PATHS_YAML."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS_YAML = REPO_ROOT / 'configs' / 'paths.yaml'
FALLBACK_EXAMPLE_YAML = REPO_ROOT / 'configs' / 'paths.example.yaml'

REQUIRED_PATH_KEYS = (
    'DATA_ROOT',
    'FEATURES_ROOT',
    'RESULTS_ROOT',
    'CHECKPOINT_ROOT',
)

@dataclass(frozen=True)
class ProjectPaths:
    paths_yaml: Path
    data_root: Path
    features_root: Path
    results_root: Path
    checkpoint_root: Path
    camelyon16_root: Path | None = None
    camelyon17_root: Path | None = None

    def resolve_stage_rel(self, rel_path: str | Path) -> Path:
        s = str(rel_path).replace('\\', '/')
        if s == 'data' or s.startswith('data/'):
            sub = s[5:] if s.startswith('data/') else ''
            return (self.data_root / sub) if sub else self.data_root
        if s == 'features' or s.startswith('features/'):
            sub = s[9:] if s.startswith('features/') else ''
            return (self.features_root / sub) if sub else self.features_root
        if s == 'results' or s.startswith('results/'):
            sub = s[8:] if s.startswith('results/') else ''
            return (self.results_root / sub) if sub else self.results_root
        p = Path(rel_path)
        return p if p.is_absolute() else (REPO_ROOT / p)

def assert_writable_path(path: Path | str) -> Path:
    return Path(path)

def load_project_paths(paths_yaml: Path | None = None) -> ProjectPaths:
    env_p = os.environ.get('SURVICMIL_PATHS_YAML')
    cfg = Path(paths_yaml) if paths_yaml else (Path(env_p) if env_p else DEFAULT_PATHS_YAML)
    if not cfg.is_file():
        cfg = FALLBACK_EXAMPLE_YAML
    raw = yaml.safe_load(cfg.read_text(encoding='utf-8')) or {}
    missing = [k for k in REQUIRED_PATH_KEYS if not raw.get(k)]
    if missing:
        raise KeyError(f'Missing required key(s) in {cfg}: {missing}')
    c16 = Path(raw['CAMELYON16_FEATURES_DIR']) if raw.get('CAMELYON16_FEATURES_DIR') else None
    c17 = Path(raw['CAMELYON17_FEATURES_DIR']) if raw.get('CAMELYON17_FEATURES_DIR') else None
    return ProjectPaths(
        paths_yaml=cfg,
        data_root=Path(str(raw['DATA_ROOT'])),
        features_root=Path(str(raw['FEATURES_ROOT'])),
        results_root=Path(str(raw['RESULTS_ROOT'])),
        checkpoint_root=Path(str(raw['CHECKPOINT_ROOT'])),
        camelyon16_root=c16,
        camelyon17_root=c17,
    )
