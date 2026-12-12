"""Repository hygiene, CLI smoke checks, script integrity, and verification tests."""

from __future__ import annotations

import ast
import builtins
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__"}


def _find_undefined_names(path: Path) -> list[tuple[int, str]]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    undef: list[tuple[int, str]] = []

    class _Checker(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scopes: list[set[str]] = [set(BUILTINS)]
            mod_defs: set[str] = set()
            self._collect_block(tree.body, mod_defs)
            self.scopes.append(mod_defs)

        def _collect_target(self, target: ast.AST, dst: set[str]) -> None:
            if isinstance(target, ast.Name):
                dst.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    self._collect_target(elt, dst)
            elif isinstance(target, ast.Starred):
                self._collect_target(target.value, dst)

        def _collect_block(self, stmts: list[ast.stmt], dst: set[str]) -> None:
            for node in stmts:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    dst.add(node.name)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        dst.add(a.asname or a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if a.name != "*":
                            dst.add(a.asname or a.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        self._collect_target(t, dst)
                elif isinstance(node, ast.AnnAssign):
                    self._collect_target(node.target, dst)
                elif isinstance(node, ast.For):
                    self._collect_target(node.target, dst)
                    self._collect_block(node.body, dst)
                    self._collect_block(node.orelse, dst)
                elif isinstance(node, ast.With):
                    for item in node.items:
                        if item.optional_vars:
                            self._collect_target(item.optional_vars, dst)
                    self._collect_block(node.body, dst)
                elif isinstance(node, ast.If):
                    self._collect_block(node.body, dst)
                    self._collect_block(node.orelse, dst)
                elif isinstance(node, ast.Try):
                    self._collect_block(node.body, dst)
                    for h in node.handlers:
                        if h.name:
                            dst.add(h.name)
                        self._collect_block(h.body, dst)
                    self._collect_block(node.orelse, dst)
                    self._collect_block(node.finalbody, dst)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and not any(node.id in s for s in self.scopes):
                undef.append((node.lineno, node.id))

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            for dec in node.decorator_list:
                self.visit(dec)
            for d in node.args.defaults:
                self.visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    self.visit(d)
            loc = {
                a.arg
                for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)
            }
            if node.args.vararg:
                loc.add(node.args.vararg.arg)
            if node.args.kwarg:
                loc.add(node.args.kwarg.arg)
            self._collect_block(node.body, loc)
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr):
                    self._collect_target(sub.target, loc)
            self.scopes.append(loc)
            for stmt in node.body:
                self.visit(stmt)
            self.scopes.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, node: ast.Lambda) -> None:
            for d in node.args.defaults:
                self.visit(d)
            loc = {a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)}
            if node.args.vararg:
                loc.add(node.args.vararg.arg)
            if node.args.kwarg:
                loc.add(node.args.kwarg.arg)
            self.scopes.append(loc)
            self.visit(node.body)
            self.scopes.pop()

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for b in node.bases:
                self.visit(b)
            for k in node.keywords:
                self.visit(k)
            for d in node.decorator_list:
                self.visit(d)
            loc: set[str] = set()
            self._collect_block(node.body, loc)
            self.scopes.append(loc)
            for stmt in node.body:
                self.visit(stmt)
            self.scopes.pop()

        def _visit_comp(self, generators: list[ast.comprehension], elts: list[ast.AST]) -> None:
            loc: set[str] = set()
            self.scopes.append(loc)
            for g in generators:
                self.visit(g.iter)
                self._collect_target(g.target, loc)
                for cond in g.ifs:
                    self.visit(cond)
            for e in elts:
                self.visit(e)
            self.scopes.pop()

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_SetComp(self, node: ast.SetComp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self._visit_comp(node.generators, [node.key, node.value])

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None:
                self.visit(node.value)

    _Checker().visit(tree)
    return undef


class TestRepositoryHygiene(unittest.TestCase):
    def test_no_syntax_or_undefined_names_in_python_sources(self) -> None:
        py_files = sorted((ROOT / "core").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
        for fp in py_files:
            undef = _find_undefined_names(fp)
            self.assertEqual(undef, [], msg=f"Undefined names in {fp.relative_to(ROOT)}: {undef}")

    def test_reproduce_shell_syntax_and_variables(self) -> None:
        sh_path = ROOT / "reproduce_all.sh"
        res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        sh_txt = sh_path.read_text(encoding="utf-8")
        assigned = set(re.findall(r"^([A-Z_][A-Z0-9_]*)=", sh_txt, re.M))
        used = set(re.findall(r"\$\{?([A-Z_][A-Z0-9_]*)", sh_txt))
        allowed_env = {"BASH_SOURCE", "ATLAS_DATA_ROOT", "HF_HUB_DISABLE_PROGRESS_BARS"}
        unbound = sorted(used - assigned - allowed_env)
        self.assertEqual(unbound, [], msg=f"Potentially unbound shell variables: {unbound}")

    def test_script_help_and_download_dry_invocation(self) -> None:
        scripts = [
            str(p.relative_to(ROOT))
            for p in sorted((ROOT / "scripts").glob("*.py"))
            if p.name != "__init__.py"
        ]
        self.assertGreaterEqual(len(scripts), 17)
        for rel in scripts:
            proc = subprocess.run(
                [sys.executable, str(ROOT / rel), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{rel} --help failed:\n{proc.stderr}")

        proc_dl = subprocess.run(
            [sys.executable, str(ROOT / "scripts/download_datasets.py"), "--skip_models", "--skip_datasets"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_dl.returncode, 0, msg=proc_dl.stderr)

    def test_verify_theorems_and_verify_paper_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_thm = Path(td) / "thm.json"
            p_thm = subprocess.run(
                [sys.executable, str(ROOT / "scripts/verify_theorems.py"), "--out", str(out_thm)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_thm.returncode, 0, msg=p_thm.stderr)
            rep = json.loads(out_thm.read_text(encoding="utf-8"))
            for key in ("proposition_1", "theorem_1", "theorem_2", "theorem_3"):
                self.assertTrue(rep[key]["pass"], msg=f"{key} did not pass")

        p_num = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/verify_paper_numbers.py"),
                "--out_dir",
                str(ROOT / "outputs"),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_num.returncode, 0, msg=p_num.stdout + "\n" + p_num.stderr)
        summary = json.loads(p_num.stdout)
        self.assertEqual(summary["total_issues"], 0, msg=str(summary))


if __name__ == "__main__":
    unittest.main()
