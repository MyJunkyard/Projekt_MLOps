"""Package layering of ``src/``: lower layers never import higher ones.

Every package has a layer (``LAYERS``). A module may import its own package
or a package of a lower layer; ``store`` may also import ``features``, whose
lookback decides which history the store fetches. The layer table and its
reasons are in ``docs/code_review_stage5.md`` (Appendix A).

Imports that break a rule today are listed in ``KNOWN_*``. The lists only
shrink: a new violation fails, and so does a listed one that no longer
exists (delete its entry). Every import counts, including imports inside
functions and under ``TYPE_CHECKING``.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Layer of each top-level package of ``src`` (``cli`` and ``__main__`` are
#: the modules ``src/cli.py`` and ``src/__main__.py``).
LAYERS: dict[str, int] = {
    "config": 0,
    "common": 1,
    "ingestion": 2,
    "tracking": 2,
    "modeling": 2,
    "store": 3,
    "features": 3,
    "training": 4,
    "evaluation": 4,
    "monitoring": 5,
    "promotion": 5,
    "serving": 5,
    "workflows": 5,
    "cli": 6,
    "__main__": 6,
}

#: Same- or higher-layer imports that are allowed: ``(from package, to package)``.
ALLOWED_PACKAGE_EDGES: frozenset[tuple[str, str]] = frozenset(
    {("store", "features"), ("__main__", "cli")}
)

#: Imports that break the layering today: ``(importing module, imported module)``.
KNOWN_LAYER_VIOLATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # TODO: Stage 5 - the forecasting primitives evaluation shares with
        # training (horizon grid, sequence samples, naive baselines, DM
        # comparison, horizon bundle) move to src.modeling.
        ("src.evaluation.diagnose", "src.training.loader"),
        ("src.evaluation.drift", "src.training.baselines"),
        ("src.evaluation.drift", "src.training.comparison"),
        ("src.evaluation.main", "src.training.baselines"),
        ("src.evaluation.main", "src.training.horizon"),
        ("src.evaluation.main", "src.training.loader"),
        ("src.evaluation.main", "src.training.sequence"),
        ("src.evaluation.report", "src.training.comparison"),
        # TODO: Stage 5 - MLflow run access moves to src.tracking.
        ("src.training.main", "src.evaluation.reporting"),
        ("src.training.promote", "src.evaluation.reporting"),
        # TODO: Stage 5 - the promotion gate and the post-train hooks move
        # above training (src.promotion, src.workflows).
        ("src.training.main", "src.evaluation.analysis"),
        ("src.training.main", "src.evaluation.diagnose"),
        ("src.training.main", "src.monitoring.main"),
        ("src.training.promote", "src.evaluation.main"),
    }
)

#: ``_private`` names imported from another module today:
#: ``(importing module, imported module.name)``.
KNOWN_PRIVATE_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        # TODO: Stage 5 - public when the feature build moves out of
        # features.main.
        ("src.features.main", "src.features.calendar._get_holiday_dates"),
        # TODO: Stage 5 - public when ingestion.entsoe splits into a client
        # and the ingests.
        ("src.ingestion.cross_border", "src.ingestion.entsoe._resolve_area_tz"),
        ("src.ingestion.cross_border", "src.ingestion.entsoe._resolve_bidding_zone"),
    }
)

#: Byte-order mark that some editors put at the start of a UTF-8 file.
_BOM = b"\xef\xbb\xbf"


def _module_name(path: Path, root: Path) -> str:
    """Dotted module name of a file under ``root`` (``__init__`` dropped)."""
    return ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(
        ".__init__"
    )


def _package(module: str) -> str:
    """Top-level package of a ``src`` module (``src.a.b`` → ``a``)."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


def _imports(path: Path, root: Path) -> list[tuple[str, str | None]]:
    """Every ``src`` import of a file: ``(imported module, imported name)``.

    ``from src.pkg import sub`` with a submodule ``sub`` is the module
    ``src.pkg.sub`` (name ``None``).
    """
    # utf-8-sig: a BOM is reported by TestSourceEncoding, not as a parse error.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found: list[tuple[str, str | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, None) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                as_module = root.joinpath(*node.module.split("."), alias.name)
                if as_module.with_suffix(".py").exists() or as_module.is_dir():
                    found.append((f"{node.module}.{alias.name}", None))
                else:
                    found.append((node.module, alias.name))
    return [(module, name) for module, name in found if module.startswith("src.")]


def _source_files(root: Path) -> list[Path]:
    return sorted((root / "src").rglob("*.py"))


def layer_violations(root: Path) -> set[tuple[str, str]]:
    """``(importing module, imported module)`` pairs that break the layering."""
    violations = set()
    for path in _source_files(root):
        module = _module_name(path, root)
        package = _package(module)
        if not package:
            continue
        for imported, _ in _imports(path, root):
            target = _package(imported)
            if target == package or (package, target) in ALLOWED_PACKAGE_EDGES:
                continue
            if LAYERS.get(target, len(LAYERS)) >= LAYERS.get(package, -1):
                violations.add((module, imported))
    return violations


def private_imports(root: Path) -> set[tuple[str, str]]:
    """``(importing module, module.name)`` for ``_private`` names of other modules."""
    found = set()
    for path in _source_files(root):
        module = _module_name(path, root)
        for imported, name in _imports(path, root):
            if (
                name is not None
                and name.startswith("_")
                and not name.startswith("__")
                and imported != module
            ):
                found.add((module, f"{imported}.{name}"))
    return found


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestLayerTable:
    """Every package of ``src`` has a layer."""

    def test_every_package_has_a_layer(self):
        """Positive: no package escapes the layering rule."""
        packages = {p.name for p in (REPO_ROOT / "src").iterdir() if p.is_dir()}
        packages.discard("__pycache__")
        modules = {p.stem for p in (REPO_ROOT / "src").glob("*.py")}
        modules.discard("__init__")
        assert packages | modules <= set(LAYERS)

    def test_checker_flags_an_upward_import(self, tmp_path):
        """Negative: a lower layer importing a higher one is a violation."""
        _write(tmp_path, "src/common/a.py", "from src.training.x import f\n")
        _write(tmp_path, "src/training/x.py", "from src.common.a import g\n")
        assert layer_violations(tmp_path) == {("src.common.a", "src.training.x")}

    def test_checker_flags_a_same_layer_import(self, tmp_path):
        """Negative: two packages of one layer may not import each other."""
        _write(tmp_path, "src/training/a.py", "import src.evaluation.b\n")
        _write(tmp_path, "src/evaluation/b.py", "")
        assert layer_violations(tmp_path) == {("src.training.a", "src.evaluation.b")}

    def test_checker_resolves_submodule_imports(self, tmp_path):
        """Edge: ``from src.pkg import sub`` counts as the module ``src.pkg.sub``."""
        _write(tmp_path, "src/evaluation/a.py", "from src.training import sub\n")
        _write(tmp_path, "src/training/sub.py", "")
        assert layer_violations(tmp_path) == {("src.evaluation.a", "src.training.sub")}

    def test_checker_flags_private_names(self, tmp_path):
        """Negative: a ``_private`` name of another module is flagged."""
        _write(tmp_path, "src/common/a.py", "from src.common.b import _f, g\n")
        _write(tmp_path, "src/common/b.py", "")
        assert private_imports(tmp_path) == {("src.common.a", "src.common.b._f")}


class TestLayering:
    """The repository's imports follow the layers, up to the known list."""

    def test_no_new_layer_violations(self):
        """Negative: an import that breaks the layering is not added."""
        new = layer_violations(REPO_ROOT) - KNOWN_LAYER_VIOLATIONS
        assert not new, f"imports against the layering: {sorted(new)}"

    def test_known_layer_violations_still_exist(self):
        """Positive: a fixed violation is removed from the known list."""
        fixed = KNOWN_LAYER_VIOLATIONS - layer_violations(REPO_ROOT)
        assert not fixed, f"delete from KNOWN_LAYER_VIOLATIONS: {sorted(fixed)}"

    def test_no_new_private_imports(self):
        """Negative: no module imports another module's ``_private`` name."""
        new = private_imports(REPO_ROOT) - KNOWN_PRIVATE_IMPORTS
        assert not new, f"private names imported across modules: {sorted(new)}"

    def test_known_private_imports_still_exist(self):
        """Positive: a fixed private import is removed from the known list."""
        fixed = KNOWN_PRIVATE_IMPORTS - private_imports(REPO_ROOT)
        assert not fixed, f"delete from KNOWN_PRIVATE_IMPORTS: {sorted(fixed)}"


class TestSourceEncoding:
    """Source files are plain UTF-8."""

    def test_no_byte_order_mark(self):
        """Negative: no source file starts with a BOM (``ast`` and some tools
        reject it)."""
        with_bom = [
            path.relative_to(REPO_ROOT).as_posix()
            for path in _source_files(REPO_ROOT)
            if path.read_bytes().startswith(_BOM)
        ]
        assert not with_bom, f"remove the UTF-8 BOM from {with_bom}"
