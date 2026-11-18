"""Design note check 1: nothing outside the generator reads the sealed config or latents.

Within the generator, only compatibility.py may mention sealed_config.
"""

from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "csm"
FORBIDDEN_OUTSIDE_GENERATOR = (
    "sealed_config",
    "csm.generator.latent",
    "csm.generator.compatibility",
)


def _py_files(root: Path):
    return [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]


def test_no_matcher_code_touches_the_sealed_layer():
    offenders = []
    for path in _py_files(SRC):
        if "generator" in path.relative_to(SRC).parts:
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_OUTSIDE_GENERATOR:
            if token in text:
                offenders.append(f"{path.relative_to(SRC)}: {token}")
    assert not offenders, "sealed layer referenced outside generator:\n" + "\n".join(offenders)


def test_only_compatibility_reads_sealed_config():
    gen = SRC / "generator"
    readers = [
        p.name
        for p in _py_files(gen)
        if "sealed_config" in p.read_text(encoding="utf-8") and p.name != "compatibility.py"
    ]
    assert readers == [], f"sealed_config referenced by {readers}"
