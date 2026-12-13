"""Discover project files and check sources, examples, and LaTeX dependencies.

Run from a source checkout. File/dependency checks establish coverage and basic
consistency; they do not establish mathematical correctness or execute examples.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import textwrap


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {
    ".git": "Git metadata",
    ".tools": "installed third-party tools and their caches",
    "build": "generated build, documentation, and review artifacts",
    "dist": "generated distributions",
    ".pytest_cache": "pytest cache",
    ".ruff_cache": "Ruff cache",
    "docs/_build": "generated Sphinx output",
    "docs/build": "generated Sphinx output",
}
TEX_REFERENCE = re.compile(
    r"\\(input|include|includegraphics|bibliography|addbibresource|lstinputlisting)"
    r"(?:\s*\[[^]]*\])?\s*\{([^}]+)\}"
)


def project_files(root):
    """Enumerate the filesystem independently of Git and its ignore patterns."""
    files, excluded = [], {}

    def unreadable(error):
        raise error

    for folder, directories, filenames in os.walk(root, onerror=unreadable):
        for name in list(directories):
            relative = (Path(folder) / name).relative_to(root).as_posix()
            reason = EXCLUDED.get(relative)
            if name in {"__pycache__", ".ipynb_checkpoints"}:
                reason = "generated Python/notebook cache"
            elif name.endswith(".egg-info"):
                reason = "generated package metadata"
            if reason:
                excluded[relative] = reason
                directories.remove(name)
        files.extend(Path(folder) / name for name in filenames)
    return sorted(files), excluded


def uncomment_tex(source):
    lines = []
    for line in source.splitlines():
        for position, character in enumerate(line):
            if character != "%":
                continue
            escapes = len(line[:position]) - len(line[:position].rstrip("\\"))
            if escapes % 2 == 0:
                line = line[:position]
                break
        lines.append(line)
    return "\n".join(lines)


def latex_graph(files, root):
    """Follow literal local references in the working directory of each root."""
    tex = {
        path: uncomment_tex(path.read_text(encoding="utf-8"))
        for path in files
        if path.suffix == ".tex"
    }
    roots = sorted(
        path
        for path, source in tex.items()
        if re.search(r"\\documentclass(?:\[[^]]*\])?\{", source)
    )
    graph, reached = {}, set()
    for document in roots:
        dependencies, sources, stack = set(), [], set()

        def visit(path):
            if path in stack:
                raise ValueError(f"Cyclic LaTeX input: {path}")
            stack.add(path)
            reached.add(path)
            source = tex.get(path)
            if source is None:
                source = uncomment_tex(path.read_text(encoding="utf-8"))
            sources.append(source)
            for command, names in TEX_REFERENCE.findall(source):
                for name in names.split(","):
                    if "\\" in name or "#" in name:
                        raise ValueError(
                            f"Dynamic LaTeX reference needs manual review: {path}: {name}"
                        )
                    candidate = document.parent / name.strip()
                    extensions = {
                        "input": [".tex"],
                        "include": [".tex"],
                        "bibliography": [".bib"],
                        "addbibresource": [".bib"],
                        "includegraphics": [".pdf", ".png", ".jpg", ".jpeg", ".eps"],
                    }
                    choices = (
                        [candidate]
                        if candidate.suffix
                        else [
                            candidate.with_suffix(ext)
                            for ext in extensions.get(command, [""])
                        ]
                    )
                    target = next(
                        (choice.resolve() for choice in choices if choice.is_file()),
                        None,
                    )
                    if target is None:
                        raise ValueError(f"Missing LaTeX dependency: {path}: {name}")
                    if root != target and root not in target.parents:
                        raise ValueError(f"LaTeX dependency outside project: {target}")
                    dependencies.add(target)
                    if command in {"input", "include"}:
                        visit(target)
            stack.remove(path)

        visit(document)
        merged = "\n".join(sources)
        labels = re.findall(r"\\label\{([^}]+)\}", merged)
        duplicate = [name for name, count in Counter(labels).items() if count > 1]
        refs = re.findall(
            r"\\(?:ref|eqref|pageref|autoref|cref|Cref)\*?\{([^}]+)\}", merged
        )
        missing = sorted(
            {name.strip() for group in refs for name in group.split(",")} - set(labels)
        )
        if duplicate or missing:
            raise ValueError(
                f"LaTeX labels in {document}: duplicate={duplicate}, missing={missing}"
            )
        graph[document.relative_to(root).as_posix()] = sorted(
            path.relative_to(root).as_posix() for path in dependencies
        )
    if set(tex) - reached:
        raise ValueError(
            f"LaTeX files outside the document graph: {sorted(str(p) for p in set(tex) - reached)}"
        )
    return graph


def python_examples(path, source):
    if path.as_posix().endswith("example/quick start.txt"):
        yield source
    elif path.suffix == ".md":
        yield from re.findall(
            r"^```(?:python|py)\s*\n(.*?)^```", source, re.MULTILINE | re.DOTALL
        )
    elif path.suffix == ".tex":
        for options, code in re.findall(
            r"\\begin\{lstlisting\}(?:\[([^]]*)\])?\s*\n(.*?)\\end\{lstlisting\}",
            source,
            re.DOTALL,
        ):
            if re.search(r"language\s*=\s*Python", options, re.IGNORECASE):
                yield code
    elif path.suffix == ".rst":
        lines = source.splitlines()
        for i, line in enumerate(lines):
            if not re.fullmatch(r"\.\. code-block::\s+python\s*", line):
                continue
            block = []
            for following in lines[i + 1 :]:
                if following and not following[0].isspace():
                    break
                if following.lstrip().startswith(":") and not any(
                    line.strip() for line in block
                ):
                    continue
                block.append(following)
            yield textwrap.dedent("\n".join(block))


def notebook_inputs(code, directory):
    paths = set()
    for call in ast.walk(ast.parse(code)):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        function = call.func
        numpy_reader = (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id in {"np", "numpy"}
            and function.attr in {"load", "fromfile"}
        )
        if not numpy_reader:
            continue
        arg = call.args[0]
        # The example setup defines HERE as the directory holding the notebook.
        if (
            isinstance(arg, ast.BinOp)
            and isinstance(arg.op, ast.Div)
            and isinstance(arg.left, ast.Name)
            and arg.left.id == "HERE"
        ):
            arg = arg.right
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            path = (directory / arg.value).resolve()
            if not path.is_file():
                raise ValueError(f"Missing literal notebook input: {path}")
            paths.add(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory-json",
        type=Path,
        help="Optionally write discovered file hashes and the dependency graph.",
    )
    args = parser.parse_args()
    files, excluded = project_files(ROOT)
    graph = latex_graph(files, ROOT)
    configured = runpy.run_path(str(ROOT / "tools/build_theory.py"))["SOURCES"]
    configured = {path.relative_to(ROOT).as_posix() for path in configured}
    if configured != set(graph):
        parser.exit(
            1,
            f"LaTeX build roots do not match discovered roots: {configured ^ set(graph)}\n",
        )

    python_count = notebook_count = example_count = 0
    inputs = set()
    for path in files:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            python_count += 1
        elif path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = []
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"])
                    ast.parse(source, filename=f"{path}:cell-{index}")
                    inputs.update(notebook_inputs(source, path.parent))
                    code.append(source)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ruff",
                    "check",
                    "--select",
                    "F821,F822,F823",
                    "--stdin-filename",
                    str(path.with_suffix(".py")),
                    "-",
                ],
                input="\n".join(code),
                encoding="utf-8",
                check=True,
                cwd=ROOT,
            )
            notebook_count += 1
        if path.suffix in {".md", ".rst", ".tex", ".txt"}:
            for code in python_examples(path, path.read_text(encoding="utf-8")):
                ast.parse(code, filename=f"{path}:example")
                example_count += 1
    if args.inventory_json:
        report = dict(
            files=[
                dict(
                    path=path.relative_to(ROOT).as_posix(),
                    bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                for path in files
            ],
            excluded_directories=excluded,
            latex_documents=graph,
            literal_notebook_inputs=sorted(
                path.relative_to(ROOT).as_posix() for path in inputs
            ),
            checks=dict(
                python=python_count,
                notebooks=notebook_count,
                embedded_examples=example_count,
            ),
            scope="Coverage, literal references, and static consistency; not a correctness certificate.",
        )
        args.inventory_json.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"Discovered {len(files)} project files; parsed {python_count} Python files, "
        f"{notebook_count} notebooks, and {example_count} embedded examples; "
        f"resolved {len(graph)} LaTeX document graphs and {len(inputs)} literal notebook inputs."
    )


if __name__ == "__main__":
    main()
