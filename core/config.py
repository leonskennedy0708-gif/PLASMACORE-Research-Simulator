from pathlib import Path
import yaml

def load_config(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a mapping.")
    for key in ("project", "reactor", "plasma", "sensor", "reference"):
        if key not in cfg:
            raise ValueError(f"Missing configuration section: {key}")
    return cfg
