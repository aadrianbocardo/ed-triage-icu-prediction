"""Shared helpers: configuration and logging that does not leak patient data."""

import logging
import traceback
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_config(path=PROJECT_DIR / "config" / "config.yaml"):
    """Read the YAML config and resolve relative paths against the project."""
    import yaml

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {k: PROJECT_DIR / v for k, v in config["paths"].items()}
    return config


def get_logger(log_dir):
    """Log to the screen and to log_dir/pipeline.log."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("icu_predictor")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8"),
        ):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def describe_error(error):
    """Describe an exception by type and code location only.

    The message is left out on purpose: libraries such as pandas can quote
    the offending row in it.
    """
    frames = traceback.extract_tb(error.__traceback__)
    own = [f for f in frames if Path(f.filename).is_relative_to(PROJECT_DIR)
           and ".venv" not in Path(f.filename).parts]
    where = f"{Path(own[-1].filename).name}:{own[-1].lineno}" if own else "unknown"
    return f"{type(error).__name__} at {where} (message hidden to protect patient data)"
