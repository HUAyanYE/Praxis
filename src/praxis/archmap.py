"""Living C-level architecture map: manifest validation, live AST/file scan, and offline HTML."""

from __future__ import annotations

import ast
import fnmatch
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from praxis.errors import ConfigError

DEFAULT_MAP_YAML_REL = Path("docs/architecture-map.yaml")
DEFAULT_MAP_HTML_REL = Path("docs/architecture-map.html")
_TEMPLATE_PATH = Path(__file__).with_name("archmap_template.html")

_URL_SCHEME_RE = re.compile(r"https?://", re.IGNORECASE)
_RS_FN_RE = re.compile(r"^\s*pub\s+(?:async\s+)?fn\s+(\w+)")
_RS_STRUCT_RE = re.compile(r"^\s*pub\s+struct\s+(\w+)")
_RS_ENUM_RE = re.compile(r"^\s*pub\s+enum\s+(\w+)")
_JS_FN_RE = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)")
_JS_CLASS_RE = re.compile(r"^\s*(?:export\s+)?class\s+(\w+)")


class InterfaceEntrySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    kind: Literal["contract", "entrypoint", "pipeline", "guard", "storage"] = "contract"
    file: str = Field(min_length=1)
    symbol: str | None = None
    summary: str = Field(min_length=1)


class ModuleGroupSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1)
    files: list[str] = Field(min_length=1)
    role: str = Field(min_length=1)


class OrganSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    number: int = Field(ge=1, le=20)
    layer: int = Field(default=1, ge=1, le=5)
    name: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    tagline: str = Field(min_length=1)
    is_foundation: bool = False
    tags: list[str] = Field(default_factory=list)
    owned_globs: list[str] = Field(min_length=1)
    pseudocode: str = Field(min_length=1)
    inputs: str = Field(min_length=1)
    outputs: str = Field(min_length=1)
    interfaces: list[InterfaceEntrySpec] = Field(default_factory=list[InterfaceEntrySpec])
    module_groups: list[ModuleGroupSpec] = Field(min_length=1)


class TopologyEdgeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    label: str = Field(min_length=1)
    direction: Literal["forward", "bidirectional"] = "forward"
    kind: Literal["primary", "data", "governance"] = "primary"


class BoundaryRuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    status: Literal["allowed", "watch", "forbidden"]
    rationale: str = Field(min_length=1)
    recommendation: str = Field(default="")


class LifelineStepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    organ: str = Field(min_length=1)
    code: str = Field(min_length=1)
    explain: str = Field(min_length=1)
    files: list[str] = Field(min_length=1)
    symbol: str | None = None
    guard: str | None = None


class LifelineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    steps: list[LifelineStepSpec] = Field(min_length=1)


class StorageLayerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: str = Field(min_length=1)
    location: str = Field(min_length=1)
    access: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    id: str = Field(default="")
    tier: str = Field(default="")
    writers: list[str] = Field(default_factory=list)
    readers: list[str] = Field(default_factory=list)
    trust_boundary: str = Field(default="")


class RecallCardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class ArchitectureMapSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    title: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    organs: list[OrganSpec] = Field(min_length=1)
    lifelines: list[LifelineSpec] = Field(min_length=1)
    storage_layers: list[StorageLayerSpec] = Field(min_length=1)
    topology_edges: list[TopologyEdgeSpec] = Field(default_factory=list[TopologyEdgeSpec])
    boundary_rules: list[BoundaryRuleSpec] = Field(default_factory=list[BoundaryRuleSpec])
    recall_cards: list[RecallCardSpec] = Field(default_factory=list[RecallCardSpec])

    @model_validator(mode="after")
    def _validate_cross_refs(self) -> ArchitectureMapSpec:
        organ_ids = [o.id for o in self.organs]
        if len(set(organ_ids)) != len(organ_ids):
            raise ValueError("Duplicate organ id in architecture map.")
        valid_ids = set(organ_ids)

        rule_ids = [r.id for r in self.boundary_rules]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("Duplicate boundary rule id in architecture map.")

        for flow in self.lifelines:
            for idx, st in enumerate(flow.steps, start=1):
                if st.organ not in valid_ids:
                    raise ValueError(
                        f"Lifeline '{flow.id}' step {idx} references unknown organ '{st.organ}'."
                    )

        for idx, edge in enumerate(self.topology_edges, start=1):
            if edge.source not in valid_ids:
                raise ValueError(
                    f"Topology edge {idx} references unknown source organ '{edge.source}'."
                )
            if edge.target not in valid_ids:
                raise ValueError(
                    f"Topology edge {idx} references unknown target organ '{edge.target}'."
                )

        for rule in self.boundary_rules:
            if rule.source not in valid_ids:
                raise ValueError(
                    f"Boundary rule '{rule.id}' references unknown source organ '{rule.source}'."
                )
            if rule.target not in valid_ids:
                raise ValueError(
                    f"Boundary rule '{rule.id}' references unknown target organ '{rule.target}'."
                )

        return self


@dataclass(frozen=True)
class ScannedMethodInfo:
    name: str
    line: int
    summary: str


@dataclass(frozen=True)
class ScannedSymbolInfo:
    name: str
    kind: Literal["class", "function", "struct", "enum"]
    line: int
    summary: str
    methods: list[ScannedMethodInfo]


@dataclass(frozen=True)
class ScannedFileInfo:
    rel_path: str
    organ_id: str
    lines: int
    summary: str
    group: str | None
    symbols: list[ScannedSymbolInfo]
    imports_internal: list[str]
    imported_by: list[str]


@dataclass(frozen=True)
class CrossFileEdge:
    source_file: str
    target_file: str
    source_organ: str
    target_organ: str
    imports: list[str]


@dataclass(frozen=True)
class BoundaryRuleEvaluation:
    rule: BoundaryRuleSpec
    eval_status: Literal["pass", "watch", "violation", "allowed", "resolved"]
    edges: list[CrossFileEdge]


@dataclass(frozen=True)
class OrganLiveStats:
    organ_id: str
    python_files: int
    aux_files: int
    total_lines: int
    public_symbols: int
    files: list[ScannedFileInfo]
    depends_on: dict[str, int]
    depended_by: dict[str, int]


@dataclass(frozen=True)
class ArchitectureScanReport:
    repo_root: Path
    manifest_path: Path
    spec: ArchitectureMapSpec
    stats_by_organ: dict[str, OrganLiveStats]
    unclaimed_files: list[str]
    duplicate_claims: dict[str, list[str]]
    missing_references: list[str]
    boundary_evaluations: list[BoundaryRuleEvaluation]
    cross_edges: list[CrossFileEdge]
    symbol_lines_by_file: dict[str, dict[str, int]] = field(
        default_factory=dict[str, dict[str, int]]
    )

    @property
    def boundary_violations(self) -> list[BoundaryRuleEvaluation]:
        return [ev for ev in self.boundary_evaluations if ev.eval_status == "violation"]

    @property
    def watch_findings(self) -> list[BoundaryRuleEvaluation]:
        return [ev for ev in self.boundary_evaluations if ev.eval_status == "watch"]

    @property
    def is_valid(self) -> bool:
        return (
            not self.unclaimed_files
            and not self.duplicate_claims
            and not self.missing_references
            and not self.boundary_violations
        )

    def error_messages(self) -> list[str]:
        errs: list[str] = []
        for path in self.unclaimed_files:
            errs.append(f"Unclaimed tracked file (assign in owned_globs): {path}")
        for path, owners in sorted(self.duplicate_claims.items()):
            errs.append(f"Ambiguous ownership for {path}: matched {', '.join(owners)}")
        for ref in self.missing_references:
            errs.append(f"Missing referenced path or symbol in manifest: {ref}")
        for ev in self.boundary_violations:
            pairs = ", ".join(f"{e.source_file} -> {e.target_file}" for e in ev.edges)
            errs.append(
                f"Forbidden boundary violation [{ev.rule.id}] "
                f"({ev.rule.source} -> {ev.rule.target}): {pairs}"
            )
        return errs


def detect_repo_root(start: Path | None = None) -> Path:
    """Locate the Praxis source repository root containing docs/architecture-map.yaml."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parents[2])

    seen: set[Path] = set()
    for base in candidates:
        for parent in (base, *base.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / DEFAULT_MAP_YAML_REL).is_file() and (parent / "src" / "praxis").is_dir():
                return parent
    raise ConfigError(
        "Could not locate Praxis repository root with docs/architecture-map.yaml. "
        "Pass --repo <path> explicitly."
    )


def load_architecture_spec(manifest_path: Path) -> ArchitectureMapSpec:
    if not manifest_path.is_file():
        raise ConfigError(f"Architecture manifest not found: {manifest_path}")
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"Architecture manifest must be a YAML mapping: {manifest_path}")
    try:
        return ArchitectureMapSpec.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"Invalid architecture manifest ({manifest_path}): {exc}") from exc


def _match_glob(rel_posix: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").strip()
    if "**/" in pat:
        prefix, suffix = pat.split("**/", 1)
        if not rel_posix.startswith(prefix):
            return False
        rest = rel_posix[len(prefix) :]
        if fnmatch.fnmatch(rest, suffix):
            return True
        if "/" in rest and fnmatch.fnmatch(rest.rsplit("/", 1)[-1], suffix):
            return True
        return fnmatch.fnmatch(rel_posix, pat)
    return fnmatch.fnmatch(rel_posix, pat)


def _sanitize_summary(text: str | None, *, max_len: int) -> str:
    if not text:
        return ""
    stripped = text.strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0].strip()
    cleaned = _URL_SCHEME_RE.sub("", first_line)
    return cleaned[:max_len]


def _extract_leading_comment_summary(lines: list[str], *, max_len: int = 120) -> str:
    for line in lines[:8]:
        stripped = line.strip()
        if stripped.startswith(("//!", "///", "//", "/*", "<!--")):
            cleaned = stripped.lstrip("/*!<- ").rstrip("->*/ ").strip()
            if cleaned:
                return _sanitize_summary(cleaned, max_len=max_len)
    return ""


@dataclass(frozen=True)
class _ParsedPythonFile:
    lines: int
    summary: str
    symbols: list[ScannedSymbolInfo]
    symbol_lines: dict[str, int]
    tree: ast.Module | None


def _parse_python_file(path: Path) -> _ParsedPythonFile:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    loc = len(lines)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _ParsedPythonFile(lines=loc, summary="", symbols=[], symbol_lines={}, tree=None)

    summary = _sanitize_summary(ast.get_docstring(tree), max_len=120)
    symbols: list[ScannedSymbolInfo] = []
    symbol_lines: dict[str, int] = {}

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            symbol_lines[node.name] = node.lineno
            methods: list[ScannedMethodInfo] = []
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbol_lines[f"{node.name}.{child.name}"] = child.lineno
                    if not child.name.startswith("_"):
                        methods.append(
                            ScannedMethodInfo(
                                name=child.name,
                                line=child.lineno,
                                summary=_sanitize_summary(ast.get_docstring(child), max_len=100),
                            )
                        )
            if not node.name.startswith("_"):
                methods.sort(key=lambda item: item.line)
                symbols.append(
                    ScannedSymbolInfo(
                        name=node.name,
                        kind="class",
                        line=node.lineno,
                        summary=_sanitize_summary(ast.get_docstring(node), max_len=100),
                        methods=methods,
                    )
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbol_lines[node.name] = node.lineno
            if not node.name.startswith("_"):
                symbols.append(
                    ScannedSymbolInfo(
                        name=node.name,
                        kind="function",
                        line=node.lineno,
                        summary=_sanitize_summary(ast.get_docstring(node), max_len=100),
                        methods=[],
                    )
                )

    symbols.sort(key=lambda item: item.line)
    return _ParsedPythonFile(
        lines=loc,
        summary=summary,
        symbols=symbols,
        symbol_lines=symbol_lines,
        tree=tree,
    )


def _extract_rust_doc_above(lines: list[str], idx_zero_based: int) -> str:
    doc_lines: list[str] = []
    cursor = idx_zero_based - 1
    while cursor >= 0:
        stripped = lines[cursor].strip()
        if stripped.startswith("///"):
            doc_lines.append(stripped[3:].strip())
            cursor -= 1
        elif stripped.startswith("#["):
            cursor -= 1
        else:
            break
    if not doc_lines:
        return ""
    doc_lines.reverse()
    for dl in doc_lines:
        if dl:
            return _sanitize_summary(dl, max_len=100)
    return ""


def _parse_aux_file(path: Path) -> tuple[int, str, list[ScannedSymbolInfo], dict[str, int]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    loc = len(lines)
    summary = _extract_leading_comment_summary(lines, max_len=120)
    symbols: list[ScannedSymbolInfo] = []
    symbol_lines: dict[str, int] = {}

    suffix = path.suffix.lower()
    if suffix == ".rs":
        for idx, line in enumerate(lines):
            lineno = idx + 1
            kind: Literal["function", "struct", "enum"] | None = None
            name: str | None = None
            if m := _RS_FN_RE.match(line):
                kind, name = "function", m.group(1)
            elif m := _RS_STRUCT_RE.match(line):
                kind, name = "struct", m.group(1)
            elif m := _RS_ENUM_RE.match(line):
                kind, name = "enum", m.group(1)
            if kind is not None and name is not None and not name.startswith("_"):
                symbol_lines[name] = lineno
                symbols.append(
                    ScannedSymbolInfo(
                        name=name,
                        kind=kind,
                        line=lineno,
                        summary=_extract_rust_doc_above(lines, idx),
                        methods=[],
                    )
                )
    elif suffix == ".js":
        for idx, line in enumerate(lines):
            lineno = idx + 1
            js_kind: Literal["function", "class"] | None = None
            js_name: str | None = None
            if m := _JS_FN_RE.match(line):
                js_kind, js_name = "function", m.group(1)
            elif m := _JS_CLASS_RE.match(line):
                js_kind, js_name = "class", m.group(1)
            if js_kind is not None and js_name is not None and not js_name.startswith("_"):
                symbol_lines[js_name] = lineno
                symbols.append(
                    ScannedSymbolInfo(
                        name=js_name,
                        kind=js_kind,
                        line=lineno,
                        summary="",
                        methods=[],
                    )
                )

    return loc, summary, symbols, symbol_lines


def _module_name_for_py(rel_posix: str) -> str | None:
    if not rel_posix.startswith("src/praxis/") or not rel_posix.endswith(".py"):
        return None
    inner = rel_posix[len("src/") : -len(".py")].replace("/", ".")
    if inner.endswith(".__init__"):
        return inner[: -len(".__init__")]
    return inner


def _resolve_module_to_file(mod_name: str, module_to_file: dict[str, str]) -> str | None:
    parts = mod_name.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in module_to_file:
            return module_to_file[cand]
    return None


def _collect_file_imports(
    tree: ast.Module | None,
    *,
    src_rel: str,
    src_mod: str,
    module_to_file: dict[str, str],
) -> dict[str, set[str]]:
    """Map imported internal target rel_path -> set of imported symbol/module names."""
    if tree is None:
        return {}

    imports_by_target: dict[str, set[str]] = {}
    pkg_parts = src_mod.split(".") if src_rel.endswith("/__init__.py") else src_mod.split(".")[:-1]

    def _record(target_file: str | None, label: str) -> None:
        if target_file is None or target_file == src_rel:
            return
        imports_by_target.setdefault(target_file, set()).add(label)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "praxis" or alias.name.startswith("praxis."):
                    tgt = _resolve_module_to_file(alias.name, module_to_file)
                    _record(tgt, alias.name)
        elif isinstance(node, ast.ImportFrom):
            resolved_mod: str | None = None
            if node.level > 0:
                up = node.level - 1
                if up <= len(pkg_parts):
                    base = pkg_parts[: len(pkg_parts) - up]
                    if node.module:
                        resolved_mod = ".".join([*base, node.module])
                    elif base:
                        resolved_mod = ".".join(base)
            elif node.module:
                resolved_mod = node.module

            if not resolved_mod or not (
                resolved_mod == "praxis" or resolved_mod.startswith("praxis.")
            ):
                continue

            for alias in node.names:
                if alias.name == "*":
                    tgt = _resolve_module_to_file(resolved_mod, module_to_file)
                    _record(tgt, "*")
                    continue
                full_mod = f"{resolved_mod}.{alias.name}"
                if full_mod in module_to_file:
                    _record(module_to_file[full_mod], alias.name)
                else:
                    tgt = _resolve_module_to_file(resolved_mod, module_to_file)
                    _record(tgt, alias.name)

    return imports_by_target


def _iter_tracked_files(repo_root: Path) -> tuple[list[Path], list[Path]]:
    py_files: list[Path] = []
    pkg_dir = repo_root / "src" / "praxis"
    if pkg_dir.is_dir():
        for p in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            py_files.append(p)

    aux_files: list[Path] = []
    relay_src = repo_root / "relay-rs" / "src"
    if relay_src.is_dir():
        aux_files.extend(sorted(relay_src.rglob("*.rs")))
    pwa_dir = repo_root / "pwa"
    if pwa_dir.is_dir():
        for p in sorted(pwa_dir.iterdir()):
            if p.is_file() and p.suffix in {".js", ".html", ".css"}:
                aux_files.append(p)
    return py_files, aux_files


@dataclass
class _StagedFile:
    rel_path: str
    organ_id: str
    lines: int
    summary: str
    group: str | None
    symbols: list[ScannedSymbolInfo]
    is_python: bool
    src_mod: str | None
    tree: ast.Module | None


def scan_and_validate_architecture(
    repo_root: Path,
    *,
    manifest_path: Path | None = None,
) -> ArchitectureScanReport:
    """Scan the real repository, compute live stats/dependencies, and check manifest drift."""
    root = repo_root.resolve()
    mpath = manifest_path.resolve() if manifest_path is not None else root / DEFAULT_MAP_YAML_REL
    spec = load_architecture_spec(mpath)

    py_files, aux_files = _iter_tracked_files(root)
    unclaimed: list[str] = []
    duplicates: dict[str, list[str]] = {}

    file_group_by_organ: dict[str, dict[str, str]] = {}
    for o in spec.organs:
        gmap: dict[str, str] = {}
        for grp in o.module_groups:
            for f in grp.files:
                norm_f = f.replace("\\", "/").strip()
                gmap.setdefault(norm_f, grp.title)
        file_group_by_organ[o.id] = gmap

    staged_files: list[_StagedFile] = []
    module_to_file: dict[str, str] = {}
    file_to_organ: dict[str, str] = {}
    symbol_lines_by_file: dict[str, dict[str, int]] = {}

    def _assign(path: Path, *, required: bool) -> str | None:
        rel = path.relative_to(root).as_posix()
        matched = [
            o.id for o in spec.organs if any(_match_glob(rel, g) for g in o.owned_globs)
        ]
        if not matched:
            if required:
                unclaimed.append(rel)
            return None
        if len(matched) > 1:
            duplicates[rel] = matched
            return matched[0]
        return matched[0]

    for p in py_files:
        owner = _assign(p, required=True)
        if owner is None:
            continue
        rel = p.relative_to(root).as_posix()
        parsed = _parse_python_file(p)
        mod_name = _module_name_for_py(rel)
        if mod_name:
            module_to_file[mod_name] = rel
        file_to_organ[rel] = owner
        symbol_lines_by_file[rel] = parsed.symbol_lines
        staged_files.append(
            _StagedFile(
                rel_path=rel,
                organ_id=owner,
                lines=parsed.lines,
                summary=parsed.summary,
                group=file_group_by_organ[owner].get(rel),
                symbols=parsed.symbols,
                is_python=True,
                src_mod=mod_name,
                tree=parsed.tree,
            )
        )

    for p in aux_files:
        owner = _assign(p, required=True)
        if owner is None:
            continue
        rel = p.relative_to(root).as_posix()
        loc, summary, symbols, sym_lines = _parse_aux_file(p)
        file_to_organ[rel] = owner
        symbol_lines_by_file[rel] = sym_lines
        staged_files.append(
            _StagedFile(
                rel_path=rel,
                organ_id=owner,
                lines=loc,
                summary=summary,
                group=file_group_by_organ[owner].get(rel),
                symbols=symbols,
                is_python=False,
                src_mod=None,
                tree=None,
            )
        )

    imports_internal_map: dict[str, set[str]] = {sf.rel_path: set() for sf in staged_files}
    imported_by_map: dict[str, set[str]] = {sf.rel_path: set() for sf in staged_files}
    organ_pair_src_files: dict[tuple[str, str], set[str]] = {}
    cross_edges: list[CrossFileEdge] = []

    for sf in staged_files:
        if not sf.is_python or not sf.src_mod:
            continue
        target_imports = _collect_file_imports(
            sf.tree,
            src_rel=sf.rel_path,
            src_mod=sf.src_mod,
            module_to_file=module_to_file,
        )
        for tgt_file, imp_names in sorted(target_imports.items()):
            imports_internal_map[sf.rel_path].add(tgt_file)
            imported_by_map.setdefault(tgt_file, set()).add(sf.rel_path)
            tgt_organ = file_to_organ.get(tgt_file)
            if tgt_organ and tgt_organ != sf.organ_id:
                organ_pair_src_files.setdefault((sf.organ_id, tgt_organ), set()).add(sf.rel_path)
                cross_edges.append(
                    CrossFileEdge(
                        source_file=sf.rel_path,
                        target_file=tgt_file,
                        source_organ=sf.organ_id,
                        target_organ=tgt_organ,
                        imports=sorted(imp_names),
                    )
                )

    cross_edges.sort(
        key=lambda e: (e.source_organ, e.target_organ, e.source_file, e.target_file)
    )

    deps_by_organ: dict[str, dict[str, int]] = {o.id: {} for o in spec.organs}
    rev_deps_by_organ: dict[str, dict[str, int]] = {o.id: {} for o in spec.organs}
    for (src_organ, tgt_organ), src_files in sorted(organ_pair_src_files.items()):
        count = len(src_files)
        deps_by_organ[src_organ][tgt_organ] = count
        rev_deps_by_organ[tgt_organ][src_organ] = count

    files_by_organ: dict[str, list[ScannedFileInfo]] = {o.id: [] for o in spec.organs}
    py_count_by_organ: dict[str, int] = {o.id: 0 for o in spec.organs}
    aux_count_by_organ: dict[str, int] = {o.id: 0 for o in spec.organs}

    for sf in staged_files:
        info = ScannedFileInfo(
            rel_path=sf.rel_path,
            organ_id=sf.organ_id,
            lines=sf.lines,
            summary=sf.summary,
            group=sf.group,
            symbols=sf.symbols,
            imports_internal=sorted(imports_internal_map.get(sf.rel_path, set())),
            imported_by=sorted(imported_by_map.get(sf.rel_path, set())),
        )
        files_by_organ[sf.organ_id].append(info)
        if sf.is_python:
            py_count_by_organ[sf.organ_id] += 1
        else:
            aux_count_by_organ[sf.organ_id] += 1

    missing_refs: list[str] = []
    seen_missing: set[str] = set()

    def _add_missing(ref: str) -> None:
        if ref not in seen_missing:
            seen_missing.add(ref)
            missing_refs.append(ref)

    def _check_ref(rel_ref: str) -> tuple[str, bool]:
        norm = rel_ref.replace("\\", "/").strip()
        exists = (root / norm).exists()
        if not exists:
            _add_missing(norm)
        return norm, exists

    def _get_symbol_lines(norm_path: str) -> dict[str, int]:
        if norm_path in symbol_lines_by_file:
            return symbol_lines_by_file[norm_path]
        disk_path = root / norm_path
        if not disk_path.is_file():
            return {}
        if disk_path.suffix == ".py":
            parsed = _parse_python_file(disk_path)
            symbol_lines_by_file[norm_path] = parsed.symbol_lines
            return parsed.symbol_lines
        _, _, _, sym_lines = _parse_aux_file(disk_path)
        symbol_lines_by_file[norm_path] = sym_lines
        return sym_lines

    for organ in spec.organs:
        for grp in organ.module_groups:
            for f in grp.files:
                _check_ref(f)
        for iface in organ.interfaces:
            norm_file, exists = _check_ref(iface.file)
            if exists and iface.symbol and norm_file.endswith(".py"):
                sym_lines = _get_symbol_lines(norm_file)
                if iface.symbol not in sym_lines:
                    _add_missing(f"{norm_file}::{iface.symbol}")

    for flow in spec.lifelines:
        for st in flow.steps:
            existing_py: list[str] = []
            existing_any: list[str] = []
            all_py: list[str] = []
            all_norm: list[str] = []
            for f in st.files:
                norm_f, exists = _check_ref(f)
                all_norm.append(norm_f)
                if norm_f.endswith(".py"):
                    all_py.append(norm_f)
                    if exists:
                        existing_py.append(norm_f)
                if exists:
                    existing_any.append(norm_f)
            if st.symbol:
                if existing_py:
                    found = any(st.symbol in _get_symbol_lines(pf) for pf in existing_py)
                    if not found:
                        label = existing_py[0] if len(existing_py) == 1 else "|".join(existing_py)
                        _add_missing(f"{label}::{st.symbol}")
                elif not all_py and existing_any:
                    found = any(st.symbol in _get_symbol_lines(af) for af in existing_any)
                    if not found:
                        label = (
                            existing_any[0] if len(existing_any) == 1 else "|".join(existing_any)
                        )
                        _add_missing(f"{label}::{st.symbol}")

    boundary_evaluations: list[BoundaryRuleEvaluation] = []
    for rule in spec.boundary_rules:
        matched_edges = [
            e
            for e in cross_edges
            if e.source_organ == rule.source and e.target_organ == rule.target
        ]
        eval_status: Literal["pass", "watch", "violation", "allowed", "resolved"]
        if rule.status == "forbidden":
            eval_status = "violation" if matched_edges else "pass"
        elif rule.status == "watch":
            eval_status = "watch" if matched_edges else "resolved"
        else:
            eval_status = "allowed"
        boundary_evaluations.append(
            BoundaryRuleEvaluation(rule=rule, eval_status=eval_status, edges=matched_edges)
        )

    stats_by_organ: dict[str, OrganLiveStats] = {}
    for o in spec.organs:
        flist = sorted(files_by_organ[o.id], key=lambda item: item.rel_path)
        stats_by_organ[o.id] = OrganLiveStats(
            organ_id=o.id,
            python_files=py_count_by_organ[o.id],
            aux_files=aux_count_by_organ[o.id],
            total_lines=sum(item.lines for item in flist),
            public_symbols=sum(len(item.symbols) for item in flist),
            files=flist,
            depends_on=dict(sorted(deps_by_organ[o.id].items())),
            depended_by=dict(sorted(rev_deps_by_organ[o.id].items())),
        )

    return ArchitectureScanReport(
        repo_root=root,
        manifest_path=mpath,
        spec=spec,
        stats_by_organ=stats_by_organ,
        unclaimed_files=sorted(unclaimed),
        duplicate_claims=dict(sorted(duplicates.items())),
        missing_references=sorted(missing_refs),
        boundary_evaluations=boundary_evaluations,
        cross_edges=cross_edges,
        symbol_lines_by_file=symbol_lines_by_file,
    )


def _build_embedded_payload(report: ArchitectureScanReport) -> dict[str, Any]:
    spec = report.spec
    organs_payload: list[dict[str, Any]] = []
    for o in spec.organs:
        st = report.stats_by_organ[o.id]
        interfaces_payload: list[dict[str, Any]] = []
        for iface in o.interfaces:
            norm_file = iface.file.replace("\\", "/").strip()
            line_no: int | None = None
            if iface.symbol:
                line_no = report.symbol_lines_by_file.get(norm_file, {}).get(iface.symbol)
            interfaces_payload.append(
                {
                    "name": iface.name,
                    "kind": iface.kind,
                    "file": iface.file,
                    "symbol": iface.symbol,
                    "line": line_no,
                    "summary": iface.summary,
                }
            )

        organs_payload.append(
            {
                "id": o.id,
                "number": o.number,
                "layer": o.layer,
                "name": o.name,
                "short_name": o.short_name,
                "subtitle": o.subtitle,
                "tagline": o.tagline,
                "is_foundation": o.is_foundation,
                "tags": list(o.tags),
                "pseudocode": o.pseudocode.rstrip(),
                "inputs": o.inputs,
                "outputs": o.outputs,
                "interfaces": interfaces_payload,
                "module_groups": [
                    {"title": g.title, "files": list(g.files), "role": g.role}
                    for g in o.module_groups
                ],
                "stats": {
                    "python_files": st.python_files,
                    "aux_files": st.aux_files,
                    "total_lines": st.total_lines,
                    "public_symbols": st.public_symbols,
                    "depends_on": st.depends_on,
                    "depended_by": st.depended_by,
                },
                "scanned_files": [
                    {
                        "path": f.rel_path,
                        "lines": f.lines,
                        "summary": f.summary,
                        "group": f.group,
                        "imports_internal": list(f.imports_internal),
                        "imported_by": list(f.imported_by),
                        "symbols": [
                            {
                                "name": sym.name,
                                "kind": sym.kind,
                                "line": sym.line,
                                "summary": sym.summary,
                                "methods": [
                                    {
                                        "name": m.name,
                                        "line": m.line,
                                        "summary": m.summary,
                                    }
                                    for m in sym.methods
                                ],
                            }
                            for sym in f.symbols
                        ],
                    }
                    for f in st.files
                ],
            }
        )

    total_py = sum(st.python_files for st in report.stats_by_organ.values())
    total_aux = sum(st.aux_files for st in report.stats_by_organ.values())
    total_loc = sum(st.total_lines for st in report.stats_by_organ.values())
    total_symbols = sum(st.public_symbols for st in report.stats_by_organ.values())
    total_interfaces = sum(len(o.interfaces) for o in spec.organs)
    violation_count = len(report.boundary_violations)
    watch_count = len(report.watch_findings)

    audit_status: Literal["violation", "clean_with_watch", "clean"]
    if violation_count > 0:
        audit_status = "violation"
    elif watch_count > 0:
        audit_status = "clean_with_watch"
    else:
        audit_status = "clean"

    return {
        "version": spec.version,
        "title": spec.title,
        "subtitle": spec.subtitle,
        "totals": {
            "organs": len(spec.organs),
            "lifelines": len(spec.lifelines),
            "python_files": total_py,
            "aux_files": total_aux,
            "total_lines": total_loc,
            "public_symbols": total_symbols,
            "interfaces": total_interfaces,
            "audit_forbidden_violations": violation_count,
            "audit_watch_edges": watch_count,
        },
        "organs": organs_payload,
        "topology_edges": [
            {
                "source": e.source,
                "target": e.target,
                "label": e.label,
                "direction": e.direction,
                "kind": e.kind,
            }
            for e in spec.topology_edges
        ],
        "lifelines": [
            {
                "id": flow.id,
                "title": flow.title,
                "summary": flow.summary,
                "steps": [
                    {
                        "organ": st.organ,
                        "code": st.code,
                        "explain": st.explain,
                        "files": list(st.files),
                        "symbol": st.symbol,
                        "guard": st.guard,
                    }
                    for st in flow.steps
                ],
            }
            for flow in spec.lifelines
        ],
        "storage_layers": [
            {
                "id": s.id,
                "tier": s.tier,
                "layer": s.layer,
                "location": s.location,
                "access": s.access,
                "purpose": s.purpose,
                "writers": list(s.writers),
                "readers": list(s.readers),
                "trust_boundary": s.trust_boundary,
            }
            for s in spec.storage_layers
        ],
        "audit": {
            "status": audit_status,
            "rules": [
                {
                    "id": ev.rule.id,
                    "source": ev.rule.source,
                    "target": ev.rule.target,
                    "rule_status": ev.rule.status,
                    "eval_status": ev.eval_status,
                    "edge_count": len(ev.edges),
                    "rationale": ev.rule.rationale,
                    "recommendation": ev.rule.recommendation,
                    "edges": [
                        {
                            "source_file": edge.source_file,
                            "target_file": edge.target_file,
                            "imports": list(edge.imports),
                        }
                        for edge in ev.edges
                    ],
                }
                for ev in report.boundary_evaluations
            ],
            "organ_matrix": {
                o.id: dict(report.stats_by_organ[o.id].depends_on) for o in spec.organs
            },
            "cross_edges": [
                {
                    "source_file": edge.source_file,
                    "target_file": edge.target_file,
                    "source_organ": edge.source_organ,
                    "target_organ": edge.target_organ,
                    "imports": list(edge.imports),
                }
                for edge in report.cross_edges
            ],
        },
        "recall_cards": [
            {"question": c.question, "answer": c.answer} for c in spec.recall_cards
        ],
    }


def render_architecture_html(report: ArchitectureScanReport) -> str:
    """Render a deterministic, 100% offline, zero-CDN interactive HTML living architecture map."""
    payload = _build_embedded_payload(report)
    data_json = json.dumps(payload, ensure_ascii=False, indent=2).replace("</", "<\\/")
    totals = payload["totals"]
    badge_text = (
        f"Live Scan: {totals['python_files']} Python + {totals['aux_files']} Rust/PWA files "
        f"({totals['total_lines']:,} LOC · {totals['public_symbols']} symbols) → "
        f"{totals['organs']} Organs · {totals['lifelines']} Flows"
    )
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    return (
        template.replace("__PAGE_TITLE__", html.escape(report.spec.title))
        .replace("__PAGE_SUBTITLE__", html.escape(report.spec.subtitle))
        .replace("__BADGE_TEXT__", html.escape(badge_text))
        .replace("__DATA_JSON__", data_json)
    )


def write_architecture_html(
    report: ArchitectureScanReport,
    *,
    output_path: Path | None = None,
) -> Path:
    target = (
        output_path.resolve()
        if output_path is not None
        else report.repo_root / DEFAULT_MAP_HTML_REL
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_architecture_html(report), encoding="utf-8")
    return target
