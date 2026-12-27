"""Run the pipeline steps in order.

    python run.py --list          show the available steps
    python run.py                 run every step
    python run.py check_files     run only the named steps
"""

import argparse
import sys

from src.cleaning import admissions, edstays, icustays, patients, triage
from src.cohort import build
from src.common import describe_error, get_logger, load_config
from src.evaluation import evaluate
from src.features import build as features
from src.features import split
from src.models import train


def check_files(config, logger):
    """Check that each source file exists, without opening it."""
    missing = []
    for table, relative_path in config["tables"].items():
        found = (config["paths"]["raw_dir"] / relative_path).is_file()
        logger.info("%s: %s", table, "found" if found else "MISSING")
        if not found:
            missing.append(table)
    if missing:
        logger.error("Fix these entries under 'tables' in config.yaml: %s", ", ".join(missing))
        sys.exit(1)


# Later phases add their steps here, in running order.
STEPS = {
    "check_files": check_files,
    "clean_edstays": edstays.clean,
    "clean_triage": triage.clean,
    "clean_patients": patients.clean,
    "clean_admissions": admissions.clean,
    "clean_icustays": icustays.clean,
    "build_cohort": build.build_cohort,
    "build_splits": split.build_splits,
    "build_features": features.build_features,
    "train_logistic": train.train_logistic,
    "train_catboost": train.train_catboost,
    "describe_models": train.describe_models,
    "evaluate": evaluate.evaluate,
}


def main():
    parser = argparse.ArgumentParser(description="ICU prediction pipeline")
    parser.add_argument("steps", nargs="*", help="steps to run (default: all)")
    parser.add_argument("--list", action="store_true", help="list steps and exit")
    args = parser.parse_args()

    if args.list:
        print("\n".join(STEPS))
        return
    unknown = [s for s in args.steps if s not in STEPS]
    if unknown:
        parser.error(f"unknown steps: {', '.join(unknown)}")

    config = load_config()
    logger = get_logger(config["paths"]["log_dir"])
    for name, step in STEPS.items():
        if args.steps and name not in args.steps:
            continue
        logger.info("Step %s: start", name)
        try:
            step(config, logger)
        except Exception as error:
            logger.error("Step %s failed: %s", name, describe_error(error))
            sys.exit(1)
        logger.info("Step %s: done", name)


if __name__ == "__main__":
    main()
