import sys
import yaml
import argparse
import importlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CONFIG_DIR = BASE_DIR / "config"


def load_yaml(filename):
    """Load a YAML configuration file."""
    filepath = CONFIG_DIR / filename
    if not filepath.is_file():
        raise FileNotFoundError(f"Configuration file not found: {filepath}")
    with filepath.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


config = load_yaml("config.yaml")
model_config = load_yaml("models.yaml")
test_config = load_yaml("tests.yaml")

settings = config.get("program", {})
paths = config.get("paths", {})
execution = config.get("execution", {})

models = model_config.get("models", {})
tests = test_config.get("tests", {})

default_model = settings.get("default_model", "1")
default_test = settings.get("default_test", "1")

MODEL_DIR = BASE_DIR / paths.get("model_directory", "models")

SUBCOMMANDS = {
    "prepare",
    "build-union",
    "train",
    "predict",
    "sweep-part1",
    "sweep-part2",
    "fetch-pilot",
    "sensefi",
}


def display_options(options, title):
    print(f"\nAvailable {title}:")
    for key, item in options.items():
        print(f"  {key:<10} {item['name']:<22} {item['description']}")
    print("Type 'help' to display options.")
    print("Ctrl+D to exit.")


def execute_model(model_id, test_id):
    model = models[model_id]
    test = tests[test_id]
    module_name = model["module"]

    filename = Path(test["data_file"]).expanduser()
    if not filename.is_absolute():
        filename = BASE_DIR / filename
    filename = filename.resolve()

    if execution.get("validate_input_file", True):
        if not filename.is_file():
            raise FileNotFoundError(f"Data file not found: {filename}")

    print("\nExecuting:")
    print(f"Model: {model['name']}")
    print(f"Test:  {test['name']}")
    print(f"Data:  {filename}")

    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))

    module = importlib.import_module(module_name)
    module.run(data_file=filename, test_config=test)
    print("\nFinished")


def interactive_loop():
    print(settings.get("name", "Program Start"))
    state = "model"
    selected_model = None
    selected_test = None

    while True:
        try:
            if state == "model":
                choice = input(f"\nEnter your model ID [{default_model}]: ").strip()
                if not choice:
                    choice = default_model
                if choice in ("help", "-h", "--help"):
                    display_options(models, "models")
                    continue
                if choice not in models:
                    print("Invalid model. Type 'help' for options.")
                    continue
                selected_model = choice
                state = "test"

            elif state == "test":
                choice = input(f"\nEnter your test ID [{default_test}]: ").strip()
                if not choice:
                    choice = default_test
                if choice in ("help", "-h", "--help"):
                    display_options(tests, "tests")
                    continue
                if choice not in tests:
                    print("Invalid test. Type 'help' for options.")
                    continue
                selected_test = choice
                state = "execute"

            elif state == "execute":
                execute_model(model_id=selected_model, test_id=selected_test)
                selected_model = None
                selected_test = None
                state = "model"

        except EOFError:
            break
        except KeyboardInterrupt:
            print("\nExecution interrupted.")
            break
        except Exception as error:
            print(f"\nExecution error: {error}")
            selected_model = None
            selected_test = None
            state = "model"

    print("\nProgram Finished")


def dispatch_subcommand(cmd, rest):
    if cmd == "prepare":
        from preprocessing.prepare_health import main as fn
        return fn(rest)
    if cmd == "build-union":
        from preprocessing.build_union import main as fn
        return fn(rest)
    if cmd in ("train", "predict"):
        from training.health import main as fn
        return fn([cmd, *rest])
    if cmd == "sweep-part1":
        from training.sweep_health import main as fn
        return fn(rest)
    if cmd == "sweep-part2":
        from training.sweep_health_part2 import main as fn
        return fn(rest)
    if cmd == "fetch-pilot":
        from data.fetch_fall_pilot import main as fn
        return fn(rest)
    if cmd == "sensefi":
        from training.sensefi_runner import main as fn
        return fn(rest)
    raise ValueError(f"Unknown subcommand: {cmd}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        return dispatch_subcommand(argv[0], argv[1:])

    if argv:
        parser = argparse.ArgumentParser(
            description="Wi-Fi CSI Sensing & Health Monitoring Unified Entrypoint",
            epilog=(
                "Subcommands: prepare | build-union | train | predict | "
                "sweep-part1 | sweep-part2 | fetch-pilot | sensefi"
            ),
        )
        parser.add_argument("--model-id", choices=list(models.keys()), help="Run a YAML model ID directly")
        parser.add_argument("--test-id", default=default_test, choices=list(tests.keys()), help="YAML test ID")
        args = parser.parse_args(argv)
        if args.model_id:
            return execute_model(model_id=args.model_id, test_id=args.test_id)

    return interactive_loop()


if __name__ == "__main__":
    main()