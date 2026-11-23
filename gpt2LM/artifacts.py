import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def require_files(directory, filenames):
    paths = [directory / filename for filename in filenames]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    return paths


def unused_directory(path):
    directory = path.resolve()
    if directory.exists():
        raise FileExistsError(f"Output directory already exists: {directory}")
    return directory


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def staged_output(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        yield stage
        stage.rename(output)
