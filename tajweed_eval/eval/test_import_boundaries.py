"""Layer boundaries, checked statically (AST, nothing is imported):

1. the shared core (`tajweed_eval/`) never imports the product / reading layer (`qiraati`), not even lazily
   through importlib or __import__;
2. reading plugins (`qiraati/readings/**`) reach the core only through the approved public modules, and never
   import an underscore-private name from it.

Widening PLUGIN_API is a design decision: add a module only when it is meant to be a stable plug-in interface."""
import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "tajweed_eval"
PLUGINS = REPO / "qiraati" / "readings"
FORBIDDEN_IN_CORE = ("qiraati",)
PLUGIN_API = frozenset({                     # core modules a reading plugin may import from
    "tajweed_eval",
    "tajweed_eval.rules",                    # Rule, Measure, Slot, Profile, tag/tag_all (re-exported)
    "tajweed_eval.rules.types",
    "tajweed_eval.rules.dispatch",           # Step 2a: register_tagger and the shared tagging core
    "tajweed_eval.rules.reading_rules",      # Step 2a: ReadingRule, register_reading_rule
    "tajweed_eval.text",                     # Reference, build_reference, tokenize
    "tajweed_eval.text.phonetizer",          # Step 2a: Phonetizer protocol
    "tajweed_eval.assessment",
    "tajweed_eval.api_schema",
    "tajweed_eval.api_v1",
    "tajweed_eval.judge",
})


def _imports(path: Path):
    """(lineno, module, names) for every import in a file, including importlib.import_module('x') / __import__('x')
    with a literal argument. Relative imports are resolved against the file's package."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pkg = ".".join(path.relative_to(REPO).with_suffix("").parts[:-1])
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node.lineno, a.name, ()
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                base = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                mod = ".".join([*base, mod] if mod else base)
            yield node.lineno, mod, tuple(a.name for a in node.names)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                yield node.lineno, node.args[0].value, ()


def _top(mod: str) -> str:
    return mod.split(".")[0]


def _is_test(p: Path) -> bool:
    """Tests may cross layers (test_qiraati.py checks the product surface from inside the core's test package);
    only shipped modules are bound by the rule."""
    return p.name.startswith("test_") or p.name == "conftest.py"


def core_violations(root: Path = CORE) -> list[str]:
    return [f"{p.relative_to(REPO)}:{ln} imports {mod}"
            for p in sorted(root.rglob("*.py")) if not _is_test(p)
            for ln, mod, _ in _imports(p) if _top(mod) in FORBIDDEN_IN_CORE]


def plugin_violations(root: Path = PLUGINS) -> list[str]:
    out = []
    for p in sorted(root.rglob("*.py")) if root.exists() else ():
        for ln, mod, names in _imports(p):
            if _top(mod) != "tajweed_eval":
                continue
            where = f"{p.relative_to(REPO)}:{ln}"
            if mod not in PLUGIN_API:
                out.append(f"{where} imports {mod}, which is not an approved plug-in interface")
            out += [f"{where} imports private {mod}.{n}" for n in names if n.startswith("_")]
    return out


def test_core_never_imports_the_reading_layer():
    v = core_violations()
    assert not v, "the shared core must stay riwayah-agnostic:\n  " + "\n  ".join(v)


def test_plugins_use_only_the_public_core_api():
    v = plugin_violations()
    assert not v, "\n  ".join(v)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    return tmp_path


def _write(root: Path, rel: str, src: str) -> None:
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(src, encoding="utf-8")


def test_checker_catches_core_violations(fake_repo):
    _write(fake_repo, "tajweed_eval/ok.py", "import numpy\nfrom .rules import tag\n")
    _write(fake_repo, "tajweed_eval/a.py", "import qiraati.registry\n")
    _write(fake_repo, "tajweed_eval/sub/b.py", "from qiraati import calibration\n")
    _write(fake_repo, "tajweed_eval/c.py", "import importlib\nm = importlib.import_module('qiraati.readings')\n")
    _write(fake_repo, "tajweed_eval/d.py", "m = __import__('qiraati')\n")
    _write(fake_repo, "tajweed_eval/eval/test_product.py", "import qiraati\n")       # tests are exempt
    got = core_violations(fake_repo / "tajweed_eval")
    assert len(got) == 4 and not any("ok.py" in g or "test_product" in g for g in got)


def test_checker_catches_plugin_violations(fake_repo):
    root = fake_repo / "qiraati" / "readings"
    _write(fake_repo, "qiraati/readings/warsh/ok.py",
           "from tajweed_eval.rules import Rule, Slot\nfrom tajweed_eval.text import build_reference\nimport numpy\n")
    _write(fake_repo, "qiraati/readings/warsh/deep.py", "from tajweed_eval.judge.conformal import MondrianConformal\n")
    _write(fake_repo, "qiraati/readings/warsh/priv.py", "from tajweed_eval.rules import _private_helper\n")
    got = plugin_violations(root)
    assert len(got) == 2 and any("deep.py" in g for g in got) and any("private" in g for g in got)
