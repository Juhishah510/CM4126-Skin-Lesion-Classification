#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""execute_and_populate_notebook.py

Executes all code cells of a Jupyter notebook in-process (avoiding ZMQ/ipykernel
hangs on Windows) and populates execution_count, stdout/stderr streams,
display_data (matplotlib PNG figures), and execute_result (tables/values).
"""

import argparse
import ast
import base64
import io
import os
import pathlib
import sys
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nbformat import read, write, v4


class TeeIO(io.StringIO):
    def __init__(self, mirror):
        super().__init__()
        self.mirror = mirror

    def write(self, s):
        self.mirror.write(s)
        self.mirror.flush()
        return super().write(s)


def execute_notebook_in_process(nb_path: pathlib.Path) -> None:
    with nb_path.open("r", encoding="utf-8") as f:
        nb = read(f, as_version=4)

    # Change working directory to repo root if notebook is inside notebooks/
    if nb_path.parent.name == "notebooks":
        os.chdir(nb_path.parent.parent)
    else:
        os.chdir(nb_path.parent)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())

    ns = {"__name__": "__main__"}
    code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    total = len(code_cells)

    for exec_idx, (cell_i, cell) in enumerate(code_cells, 1):
        src = cell.source
        first_line = (src.splitlines()[0] if src.strip() else "").strip()[:60]
        print(f"\n[Cell {exec_idx}/{total} (#{cell_i})] Running: {first_line}", flush=True)
        t0 = time.time()

        outputs = []
        stdout_buf = TeeIO(sys.stdout)
        stderr_buf = TeeIO(sys.stderr)

        def custom_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode("ascii")
                outputs.append(
                    v4.new_output(
                        output_type="display_data",
                        data={"image/png": b64, "text/plain": ["<Figure>"]},
                        metadata={},
                    )
                )
            plt.close("all")

        plt.show = custom_show

        try:
            tree = ast.parse(src, filename=f"<cell-{exec_idx}>", mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(body=tree.body.pop().value)
                ast.fix_missing_locations(last_expr)

            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                if tree.body:
                    exec(compile(tree, f"<cell-{exec_idx}>", "exec"), ns)
                result_val = None
                if last_expr is not None:
                    result_val = eval(compile(last_expr, f"<cell-{exec_idx}>", "eval"), ns)

            out_text = stdout_buf.getvalue()
            err_text = stderr_buf.getvalue()
            if out_text:
                outputs.insert(0, v4.new_output(output_type="stream", name="stdout", text=out_text))
            if err_text:
                outputs.insert(0, v4.new_output(output_type="stream", name="stderr", text=err_text))

            if result_val is not None:
                data = {"text/plain": repr(result_val)}
                if hasattr(result_val, "to_html"):
                    try:
                        data["text/html"] = result_val.to_html()
                    except Exception:
                        pass
                outputs.append(
                    v4.new_output(
                        output_type="execute_result",
                        execution_count=exec_idx,
                        data=data,
                        metadata={},
                    )
                )

            cell.execution_count = exec_idx
            cell.outputs = outputs
            with nb_path.open("w", encoding="utf-8") as f:
                write(nb, f)
            print(f"[Cell {exec_idx}/{total}] Done in {time.time() - t0:.1f}s", flush=True)

        except Exception as exc:
            out_text = stdout_buf.getvalue()
            err_text = stderr_buf.getvalue()
            if out_text:
                outputs.insert(0, v4.new_output(output_type="stream", name="stdout", text=out_text))
            if err_text:
                outputs.insert(0, v4.new_output(output_type="stream", name="stderr", text=err_text))
            tb_lines = traceback.format_exc().splitlines(keepends=True)
            outputs.append(
                v4.new_output(
                    output_type="error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=tb_lines,
                )
            )
            cell.execution_count = exec_idx
            cell.outputs = outputs
            with nb_path.open("w", encoding="utf-8") as f:
                write(nb, f)
            sys.stderr.write(f"[ERROR] Cell {exec_idx} failed: {exc}\n")
            traceback.print_exc()
            sys.exit(1)

    print(f"\n✅ Successfully executed and saved notebook: {nb_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a Jupyter notebook and embed its outputs.")
    parser.add_argument("notebook_path", type=str, help="Path to the .ipynb file to execute")
    args = parser.parse_args()

    nb_path = pathlib.Path(args.notebook_path).resolve()
    if not nb_path.is_file():
        sys.stderr.write(f"[ERROR] Notebook not found: {nb_path}\n")
        sys.exit(1)

    execute_notebook_in_process(nb_path)


if __name__ == "__main__":
    main()
