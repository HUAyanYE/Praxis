"""Drift-guard and generator tests for Praxis C-level living architecture map."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from praxis.archmap import (
    DEFAULT_MAP_HTML_REL,
    DEFAULT_MAP_YAML_REL,
    detect_repo_root,
    render_architecture_html,
    scan_and_validate_architecture,
)
from praxis.cli import app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_architecture_map_has_zero_drift() -> None:
    """Every tracked module must belong to one organ, refs/symbols exist, and hard rules pass."""
    assert detect_repo_root(REPO_ROOT) == REPO_ROOT
    report = scan_and_validate_architecture(REPO_ROOT)
    assert report.is_valid, "\n".join(report.error_messages())
    assert report.spec.version >= 2
    assert len(report.spec.organs) == 5
    assert len(report.spec.lifelines) == 4
    assert len(report.spec.topology_edges) >= 5
    assert len(report.spec.boundary_rules) >= 5
    assert not report.boundary_violations
    total_py = sum(st.python_files for st in report.stats_by_organ.values())
    total_symbols = sum(st.public_symbols for st in report.stats_by_organ.values())
    total_interfaces = sum(len(o.interfaces) for o in report.spec.organs)
    assert total_py >= 50
    assert total_symbols >= 300
    assert total_interfaces >= 20
    # Shell & brain should have live AST-discovered dependencies on foundation
    assert "foundation" in report.stats_by_organ["shell"].depends_on
    assert "foundation" in report.stats_by_organ["brain"].depends_on
    assert "shell" in report.stats_by_organ["foundation"].depended_by
    # Decoupling invariants verified: brain -/-> shell and storage/blobs.py -/-> workers/sandbox.py
    assert "shell" not in report.stats_by_organ["brain"].depends_on
    assert not any(
        e.source_file == "src/praxis/storage/blobs.py" and e.target_organ == "workers"
        for e in report.cross_edges
    )
    eval_by_id = {ev.rule.id: ev for ev in report.boundary_evaluations}
    assert eval_by_id["no_brain_to_shell"].eval_status == "pass"


def test_repo_architecture_html_is_offline_and_synced() -> None:
    """docs/architecture-map.html must match deterministic output and be read-only offline."""
    report = scan_and_validate_architecture(REPO_ROOT)
    expected = render_architecture_html(report)
    html_file = REPO_ROOT / DEFAULT_MAP_HTML_REL
    assert html_file.is_file(), "Run `praxis map --build` to generate docs/architecture-map.html"
    actual = html_file.read_text(encoding="utf-8")
    assert actual == expected, (
        "docs/architecture-map.html is out of date; run `praxis map --build` to regenerate it."
    )
    assert "http://" not in actual
    assert "https://" not in actual
    assert "vscode://" not in actual
    assert "cursor://" not in actual
    assert "praxis-arch-data" in actual
    for organ in report.spec.organs:
        assert organ.short_name in actual


def test_architecture_drift_detection_catches_unclaimed_missing_symbols_and_boundary_violations(
    tmp_path: Path,
) -> None:
    """Negative test: unclaimed py/aux, duplicate globs, missing refs/symbols, forbidden edges."""
    (tmp_path / "src" / "praxis").mkdir(parents=True)
    (tmp_path / "src" / "praxis" / "a.py").write_text(
        '"""Module A."""\n\nclass Alpha:\n    def run(self) -> None:\n        pass\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "praxis" / "b.py").write_text(
        '"""Module B."""\n\n'
        "from praxis.a import Alpha\n\n"
        "def use_alpha() -> Alpha:\n"
        "    return Alpha()\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "praxis" / "orphan.py").write_text('"""Orphan."""\n', encoding="utf-8")
    (tmp_path / "pwa").mkdir(parents=True)
    (tmp_path / "pwa" / "orphan.js").write_text("function rogue() {}\n", encoding="utf-8")

    manifest = tmp_path / DEFAULT_MAP_YAML_REL
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        """version: 2
title: Test Map
subtitle: Test Sub
organs:
  - id: o1
    number: 1
    layer: 1
    name: Organ One
    short_name: O1
    subtitle: s1
    tagline: t1
    owned_globs: ["src/praxis/a.py"]
    pseudocode: "run()"
    inputs: "in"
    outputs: "out"
    interfaces:
      - name: AlphaOK
        kind: contract
        file: src/praxis/a.py
        symbol: Alpha.run
        summary: valid anchor
      - name: GhostSym
        kind: contract
        file: src/praxis/a.py
        symbol: NonExistentClass
        summary: broken anchor
    module_groups:
      - title: g1
        files: ["src/praxis/a.py", "src/praxis/deleted.py"]
        role: r1
  - id: o2
    number: 2
    layer: 2
    name: Organ Two
    short_name: O2
    subtitle: s2
    tagline: t2
    owned_globs: ["src/praxis/a.py", "src/praxis/b.py"]
    pseudocode: "run2()"
    inputs: "in"
    outputs: "out"
    module_groups:
      - title: g2
        files: ["src/praxis/b.py"]
        role: r2
boundary_rules:
  - id: forbid_o2_to_o1
    source: o2
    target: o1
    status: forbidden
    rationale: Lower layer must not import upper layer.
    recommendation: Invert dependency.
lifelines:
  - id: f1
    title: Flow 1
    summary: sum
    steps:
      - organ: o1
        code: "step()"
        explain: "exp"
        files: ["src/praxis/a.py"]
        symbol: MissingStepFn
storage_layers:
  - layer: L1
    location: tmp
    access: rw
    purpose: test
""",
        encoding="utf-8",
    )

    report = scan_and_validate_architecture(tmp_path)
    assert report.is_valid is False
    assert "src/praxis/orphan.py" in report.unclaimed_files
    assert "pwa/orphan.js" in report.unclaimed_files
    assert "src/praxis/a.py" in report.duplicate_claims
    assert "src/praxis/deleted.py" in report.missing_references
    assert "src/praxis/a.py::NonExistentClass" in report.missing_references
    assert "src/praxis/a.py::MissingStepFn" in report.missing_references
    assert len(report.boundary_violations) == 1
    assert report.boundary_violations[0].rule.id == "forbid_o2_to_o1"
    assert any("forbid_o2_to_o1" in msg for msg in report.error_messages())


def test_cli_praxis_map_check_and_build(tmp_path: Path) -> None:
    runner = CliRunner()
    out_html = tmp_path / "map.html"
    res = runner.invoke(
        app,
        ["map", "--check", "--build", "--repo", str(REPO_ROOT), "--output", str(out_html)],
        env={"COLUMNS": "140"},
    )
    assert res.exit_code == 0, res.output
    assert "Zero drift verified" in res.output
    assert "forbidden rules passed" in res.output
    assert out_html.is_file()
    rendered = out_html.read_text(encoding="utf-8")
    assert "Praxis" in rendered
    assert "http://" not in rendered
    assert "https://" not in rendered
