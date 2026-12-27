"""Equivalent-mutant F* LRAT prover & counterexample extractor for TMT-C / targeted-fuzzing (`pulse-opt prove-mutant`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from .reprove import validate_safe_out_dir, verify_inputs
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain

MUTANT_SCHEMA = "popt-mutant-v1"


def _parse_counterexample(output: str) -> dict | None:
    """Extract counterexample witness bytes or scalar assignments from PulseEquiv NotEqual output."""
    cex: dict = {}
    for line in output.splitlines():
        s = line.strip()
        m_wit = re.match(r"^witness:\s*bytes\s*\[([0-9a-fA-FxX,\s]+)\]$", s)
        if m_wit:
            cex["bytes"] = [tok.strip() for tok in m_wit.group(1).split(",") if tok.strip()]
            continue
        m_win = re.match(r"^(?:window|buf|mem|bytes)\s*[:=]\s*([0-9a-fA-F ]+)$", s)
        if m_win:
            cex["bytes_hex"] = m_win.group(1).strip()
            continue
        m_arg = re.match(r"^(?:arg|param|p)(\d+)\s*[:=]\s*(0x[0-9a-fA-F]+|-?[0-9]+)$", s)
        if m_arg:
            cex.setdefault("params", {})[f"arg{m_arg.group(1)}"] = m_arg.group(2)
            continue
        m_io = re.match(r"^(lhs|rhs|ret_a|ret_b)\s*[:=]\s*(0x[0-9a-fA-F]+|-?[0-9]+)$", s)
        if m_io:
            cex[m_io.group(1)] = m_io.group(2)
    return cex or None


def _enum_representation(ast: dict, tag: str) -> tuple | None:
    declarations = [d for d in ast.get("inner", []) if d.get("kind") == "EnumDecl" and d.get("name") == tag]
    definitions = [d for d in declarations if any(c["kind"] == "EnumConstantDecl" for c in d.get("inner", []))]
    if len(definitions) != 1 or any(c["kind"].endswith("Attr") for d in declarations for c in d.get("inner", [])):
        return None
    decl = definitions[0]
    fixed = decl.get("fixedUnderlyingType")
    if fixed:
        return ("fixed", fixed.get("desugaredQualType") or fixed["qualType"])
    # With identical target flags, equal extrema imply identical underlying type selection.
    values = []
    for item in decl["inner"]:
        if item["kind"] != "EnumConstantDecl":
            continue
        children = item.get("inner", [])
        if not children:
            values.append(values[-1] + 1 if values else 0)
            continue
        expr = children[0]
        while expr["kind"] == "ImplicitCastExpr" and len(expr.get("inner", [])) == 1:
            expr = expr["inner"][0]
        if expr["kind"] != "ConstantExpr" or not re.fullmatch(r"-?[0-9]+", expr.get("value", "")):
            return None
        values.append(int(expr["value"]))
    return ("range", min(values), max(values))


def _signature(ast: dict, node: dict) -> tuple | None:
    # Clang may spell an anonymous record as its own typedef even after desugaring.
    anonymous = {d["id"]: d for d in ast.get("inner", [])
                 if d.get("kind") == "RecordDecl" and not d.get("name")}
    anonymous_tags = {}
    for typedef in ast.get("inner", []):
        if typedef.get("kind") != "TypedefDecl" or not typedef.get("name"):
            continue
        children = typedef.get("inner", [])
        while len(children) == 1 and children[0]["kind"] in ("ElaboratedType", "RecordType"):
            child = children[0]
            ref = child.get("ownedTagDecl") or child.get("decl", {})
            record = anonymous.get(ref.get("id"))
            if record:
                name = typedef["name"]
                kind = record["tagUsed"]
                anonymous_tags[kind, name] = record
                break
            children = child.get("inner", [])

    # Tags and typedefs occupy separate namespaces, even in "typedef struct R R".
    identifier = re.compile(r"(?<!struct )(?<!union )(?<!enum )\b[A-Za-z_]\w*\b")

    def canonical(decl):
        ty = decl["type"]
        value = ty.get("desugaredQualType") or ty["qualType"]
        # Only Clang can place qualifiers on the correct pointer level.
        if any(name in by_name for name in identifier.findall(value)):
            return None
        return " ".join(value.split())

    # Function return types and pointer types may only expose aliases by name.
    # Reject any attributed hop since Clang can omit the attribute payload.
    typedefs = {d["id"]: d for d in ast.get("inner", []) if d.get("kind") == "TypedefDecl"}
    by_name = {d["name"]: d for d in typedefs.values() if d.get("name")}

    def has_attributes(decl):
        pending = [decl]
        seen = set()
        while pending:
            ty = pending.pop()["type"]
            refs = [typedefs.get(ty.get("typeAliasDeclId"))]
            refs.extend(by_name.get(name) for name in identifier.findall(ty["qualType"]))
            for ref in refs:
                if ref is None or ref["id"] in seen:
                    continue
                seen.add(ref["id"])
                if any(c["kind"].endswith("Attr") for c in ref.get("inner", [])):
                    return True
                pending.append(ref)
        return False

    signature = [node, *(c for c in node.get("inner", []) if c.get("kind") == "ParmVarDecl")]
    if any(has_attributes(d) for d in signature):
        return None
    types = tuple(map(canonical, signature))
    if None in types:
        return None
    pending = list(types)
    records = {}
    while pending:
        value = pending.pop()
        if re.search(r"\b(?:typeof|__typeof__|__typeof)\b", value):
            return None
        refs = re.findall(r"\b(struct|union)\s+(\w+)", value)
        if len(refs) != len(re.findall(r"\b(?:struct|union)\b", value)):
            return None
        plain = re.sub(r"\b(?:struct|union|enum)\s+\w+", "", value)
        primitives = {"void", "_Bool", "bool", "char", "short", "int", "long", "signed", "unsigned",
                      "float", "double", "__int128", "const", "volatile", "restrict", "_Atomic", "_Complex"}
        if set(identifier.findall(plain)) - primitives:
            return None
        for kind, tag in refs:
            if (kind, tag) in records:
                continue
            declarations = [d for d in ast.get("inner", []) if d.get("kind") == "RecordDecl"
                            and d.get("tagUsed") == kind and d.get("name") == tag]
            if (kind, tag) in anonymous_tags:
                if declarations:
                    return None
                declarations = [anonymous_tags[kind, tag]]
            definitions = [d for d in declarations if d.get("completeDefinition")]
            if len(definitions) != 1 or any(c["kind"].endswith("Attr") for d in declarations for c in d.get("inner", [])):
                return None
            fields = []
            for field in definitions[0].get("inner", []):
                if field["kind"] != "FieldDecl" or not field.get("name"):
                    return None
                if has_attributes(field):
                    return None
                children = field.get("inner", [])
                width = None
                if field.get("isBitfield"):
                    if len(children) != 1 or children[0]["kind"] != "ConstantExpr":
                        return None
                    width = children[0].get("value", "")
                    if not width.isdigit():
                        return None
                elif children:
                    return None
                field_type = canonical(field)
                if field_type is None:
                    return None
                fields.append((field["name"], field_type, width))
                pending.append(field_type)
            records[kind, tag] = tuple(fields)
    all_types = " ".join([*types, *(ty for fields in records.values() for _, ty, _ in fields)])
    tags = re.findall(r"\benum\s+(\w+)", all_types)
    representations = tuple(_enum_representation(ast, tag) for tag in tags)
    if None in representations or len(tags) != len(re.findall(r"\benum\b", all_types)):
        return None
    return types, bool(node.get("variadic")), representations, records


def prove_mutant_pair(
    orig_source: Path,
    orig_fn: str,
    mutant_source: Path,
    mutant_fn: str,
    tc: Toolchain,
    *,
    width_bytes: int = 0,
    footprint: str = "lhs-implied",
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    timeout: int = 60,
) -> dict:
    """Classify a mutant pair `(orig_fn, mutant_fn)` as `equivalent`, `non_equivalent` (with CEX), or `unknown`."""
    validate_c_identifier(orig_fn, "orig_fn")
    validate_c_identifier(mutant_fn, "mutant_fn")
    if width_bytes < 0 or width_bytes > 64:
        raise ValueError(f"width_bytes must be in [0, 64], got {width_bytes}")

    try:
        _check_no_symlinks_in_path(orig_source)
        _check_no_symlinks_in_path(mutant_source)
    except ValueError:
        return {"schema": MUTANT_SCHEMA, "classification": "unknown", "reason": "symlink_input_unsupported",
                "counterexample": None, "bundle_dir": None}
    orig_p = orig_source.resolve()
    mut_p = mutant_source.resolve()
    if not orig_p.is_file() or not mut_p.is_file():
        raise FileNotFoundError("orig or mutant source file not found")
    if (orig_p.suffix == ".ll") != (mut_p.suffix == ".ll"):
        return {"schema": MUTANT_SCHEMA, "classification": "unknown", "reason": "mixed_c_and_ir_unsupported",
                "counterexample": None, "bundle_dir": None}
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = validate_safe_out_dir(out_dir, [orig_source, mutant_source, *(include_dirs or [])])
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    inc_flags = [f"-I{d.resolve()}" for d in (include_dirs or [])]
    fuel = max(64, width_bytes * 4) if width_bytes > 0 else 64

    with tempfile.TemporaryDirectory(prefix="popt-mutant-") as tmp_str:
        tmp = Path(tmp_str)
        a_ll = tmp / "orig.ll"
        b_ll = tmp / "mutant.ll"
        from .span_opt import _check_time_macros, _parse_dependencies, _protect_dependencies

        frozen = {}
        digests = {}
        overlay = tmp / "inputs.json"
        mutant_overlay = tmp / "mutant.json"
        in_place = orig_p.parent == mut_p.parent and orig_p.suffix == mut_p.suffix

        def freeze(paths):
            for path in paths:
                if path not in frozen:
                    data = path.read_bytes()
                    copy = tmp / f"input-{len(frozen)}"
                    if path.suffix != ".ll":
                        _check_time_macros(data)
                    st = path.stat()
                    copy.write_bytes(data)
                    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns))
                    frozen[path] = copy
                    digests[path] = hashlib.sha256(data).digest()
            for dest in (overlay, mutant_overlay):
                mapping = frozen.copy()
                if dest == mutant_overlay and in_place:
                    mapping[orig_p] = frozen[mut_p]
                # Include logical spellings under macOS system aliases such as /var.
                for source, resolved in ((orig_source, orig_p), (mutant_source, mut_p)):
                    mapping[Path(os.path.abspath(source))] = mapping[resolved]
                dest.write_text(json.dumps({
                    "version": 0, "use-external-names": False,
                    "roots": [{"type": "file", "name": str(path), "external-contents": str(copy)}
                              for path, copy in mapping.items()],
                }))

        freeze([orig_p, mut_p])
        common = tc.clang_base_flags() + inc_flags + ["-Werror=date-time"]
        # Resolving even sibling paths can change filename-dependent expressions.
        guard = tmp / "filename-macros.h"
        guard.write_text("#pragma GCC poison __FILE__ __BASE_FILE__ __FILE_NAME__\n")
        common.extend(["-include", str(guard), "-ivfsoverlay"])

        def unknown(reason):
            return {"schema": MUTANT_SCHEMA, "classification": "unknown", "reason": str(reason),
                    "counterexample": None, "bundle_dir": None}

        def compile_input(src):
            if src == mut_p and in_place:
                return common + [str(mutant_overlay)], str(orig_source)
            return common + [str(overlay)], str(orig_source if src == orig_p else mutant_source)

        sources = [src for src in (orig_p, mut_p) if src.suffix != ".ll"]
        dependencies = {}
        for src in sources:
            base, logical = compile_input(src)
            try:
                paths = set(_protect_dependencies(None, base, [logical]))
            except (ValueError, OSError) as exc:
                return unknown(exc)
            if out_dir is not None:
                validate_safe_out_dir(out_dir, list(paths))
            dependencies[src] = paths
            freeze(paths)

        def check_dependencies():
            for src, expected in dependencies.items():
                base, logical = compile_input(src)
                if set(_protect_dependencies(out_dir, base, [logical])) != expected:
                    raise ValueError(f"dependency set changed for {src}")
            verify_inputs(digests)

        try:
            check_dependencies()
        except (ValueError, OSError) as exc:
            return unknown(exc)
        signatures = []
        for src_p, ll_p, name in ((orig_p, a_ll, orig_fn), (mut_p, b_ll, mutant_fn)):
            if src_p.suffix == ".ll":
                ll_p.write_bytes(frozen[src_p].read_bytes())
            else:
                base, logical = compile_input(src_p)
                depfile = ll_p.with_suffix(".d")
                r_cc = _run_bounded(base + ["-MD", "-MF", str(depfile), "-MT", "deps", "-S", "-emit-llvm", logical, "-o", str(ll_p)], timeout=20)
                if r_cc.timed_out or r_cc.returncode != 0:
                    return {
                        "schema": MUTANT_SCHEMA,
                        "classification": "unknown",
                        "reason": f"compile_error: {r_cc.stderr.strip()[:200]}",
                        "counterexample": None,
                        "bundle_dir": None,
                    }

                try:
                    emitted = set(_parse_dependencies(depfile.read_text()))
                except (ValueError, OSError) as exc:
                    return unknown(exc)
                if emitted != dependencies[src_p]:
                    return unknown(f"dependency set changed during IR compilation for {src_p}")
                ast_depfile = ll_p.with_suffix(".ast.d")
                ast = _run_bounded(base + ["-MD", "-MF", str(ast_depfile), "-MT", "deps",
                                          "-fsyntax-only", "-Xclang", "-ast-dump=json", logical], timeout=20)
                if ast.timed_out:
                    return unknown(f"AST timeout for {name}")
                if ast.returncode:
                    return unknown(f"cannot check C symbol {name}: {ast.stderr[:200]}")
                try:
                    emitted = set(_parse_dependencies(ast_depfile.read_text()))
                except (ValueError, OSError) as exc:
                    return unknown(exc)
                if emitted != dependencies[src_p]:
                    return unknown(f"dependency set changed during AST dump for {src_p}")
                expected = ("_" if "-apple-" in tc.target_triple() else "") + name
                definitions = []
                try:
                    tree = json.loads(ast.stdout)
                    pending = [tree]
                    while pending:
                        node = pending.pop()
                        children = node.get("inner", [])
                        pending.extend(children)
                        if node.get("kind") != "FunctionDecl":
                            continue
                        declared = node.get("name")
                        symbol = node.get("mangledName")
                        attrs = {child.get("kind") for child in children}
                        if ("OverloadableAttr" in attrs
                                or (declared == name and symbol != expected)
                                or (symbol == expected and declared != name)
                                or ("AsmLabelAttr" in attrs and (declared == name or symbol in (name, expected)))):
                            return {"schema": MUTANT_SCHEMA, "classification": "unknown",
                                    "reason": f"ambiguous or mangled C symbol {name}",
                                    "counterexample": None, "bundle_dir": None}
                        if declared == name and any(c.get("kind") == "CompoundStmt" for c in children):
                            definitions.append(_signature(tree, node))
                except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError) as exc:
                    return unknown(f"invalid AST for {name}: {exc}")
                ir_definitions = re.findall(r"(?m)^define\b[^\n@]*@" + re.escape(name) + r"\(", ll_p.read_text())
                if (len(ir_definitions) != 1 or len(definitions) != 1 or definitions[0] is None
                        or (signatures and definitions[0] != signatures[0])):
                    return {"schema": MUTANT_SCHEMA, "classification": "unknown",
                            "reason": "missing, ambiguous or mismatched C function type",
                            "counterexample": None, "bundle_dir": None}
                signatures.extend(definitions)

        stage = tmp / "bundle"
        cmd = [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(a_ll),
            orig_fn,
            "--b",
            str(b_ll),
            mutant_fn,
            "--bytes",
            str(width_bytes),
            "--fuel",
            str(fuel),
        ]
        if width_bytes > 0:
            cmd.extend(["--footprint", footprint])
        cmd.extend(["--emit-bundle", str(stage)])

        expected = {
            "schema": "pequiv-bundle-v1", "out_param": None, "out_bytes": None, "out_init": None,
            "fn_a": orig_fn, "fn_b": mutant_fn, "bytes": width_bytes,
            "footprint": footprint if width_bytes else "none",
            "a_ll_sha256": hashlib.sha256(a_ll.read_bytes()).hexdigest(),
            "b_ll_sha256": hashlib.sha256(b_ll.read_bytes()).hexdigest(),
        }
        p_res = _run_bounded(cmd, timeout=timeout)
        out_txt = (p_res.stdout + "\n" + p_res.stderr).strip()

        if p_res.timed_out:
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "unknown",
                "reason": "timeout",
                "counterexample": None,
                "bundle_dir": None,
            }

        equal = p_res.returncode == 0 and "verdict: Equal (checked)" in out_txt
        unequal = p_res.returncode == 1 and re.search(r"(?m)^verdict:\s*NotEqual\b", p_res.stdout)
        if equal:
            env_ns = dict(os.environ)
            env_ns["PATH"] = "/usr/bin:/bin"
            r_v = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage)],
                env=env_ns,
                timeout=30,
            )
            if r_v.timed_out or r_v.returncode != 0 or "verdict: Equal (replayed)" not in r_v.stdout:
                return {
                    "schema": MUTANT_SCHEMA,
                    "classification": "unknown",
                    "reason": "replay_failed",
                    "counterexample": None,
                    "bundle_dir": None,
                }
            try:
                manifest = json.loads((stage / "manifest.json").read_bytes())
                if (not isinstance(manifest, dict) or type(manifest.get("bytes")) is not int
                        or not isinstance(manifest.get("bundle_digest"), str)
                        or any(manifest.get(k) != v for k, v in expected.items())
                        or any(hashlib.sha256((stage / f"{side}.ll").read_bytes()).hexdigest()
                               != expected[f"{side}_ll_sha256"] for side in ("a", "b"))):
                    raise ValueError("bundle does not match requested proof")
            except (ValueError, OSError) as exc:
                return {"schema": MUTANT_SCHEMA, "classification": "unknown", "reason": str(exc),
                        "counterexample": None, "bundle_dir": None}
        if equal or unequal:
            try:
                verify_inputs(digests)
                check_dependencies()
            except (ValueError, OSError) as exc:
                return {"schema": MUTANT_SCHEMA, "classification": "unknown", "reason": str(exc),
                        "counterexample": None, "bundle_dir": None}

        if equal:
            published = None
            if out_dir is not None:
                publish_bundle_dir(stage, out_dir, force=force)
                published = str(out_dir)
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "equivalent",
                "proof_verdict": "Equal (checked+replayed)",
                "bundle_digest": manifest.get("bundle_digest"),
                "counterexample": None,
                "bundle_dir": published,
            }

        if unequal:
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "non_equivalent",
                "proof_verdict": "NotEqual (killable mutant)",
                "counterexample": _parse_counterexample(p_res.stdout),
                "raw_excerpt": p_res.stdout.strip()[:400],
                "bundle_dir": None,
            }

        return {
            "schema": MUTANT_SCHEMA,
            "classification": "unknown",
            "reason": out_txt.splitlines()[-1] if out_txt else f"exit={p_res.returncode}",
            "counterexample": None,
            "bundle_dir": None,
        }
