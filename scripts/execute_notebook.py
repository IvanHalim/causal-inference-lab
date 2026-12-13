"""Execute the entire notebook with the invoking Python, in a new kernel."""
import argparse
import json
import os
import socket
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def execute_inprocess(notebook):
    """Socketless IPython execution for restricted hosts; not an external kernel test."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import matplotlib
    from matplotlib_inline.backend_inline import configure_inline_support
    shell = InteractiveShell.instance()
    matplotlib.use("module://matplotlib_inline.backend_inline")
    configure_inline_support(shell, "inline")
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            with capture_output(stdout=True, stderr=True, display=True) as captured:
                result = shell.run_cell(cell.source, store_history=True)
            cell.execution_count = shell.execution_count-1
            cell.outputs = []
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
            if captured.stderr:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
            error = result.error_before_exec or result.error_in_exec
            if error is not None:
                raise RuntimeError(f"Notebook cell {index+1} failed: {error}\n{captured.stdout}\n{captured.stderr}") from error
    finally:
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", type=Path, help="Run one notebook. By default execute every project notebook.")
    parser.add_argument("--output", type=Path, help="Defaults to replacing the notebook with executed outputs.")
    parser.add_argument("--evidence", type=Path, help="Path for JSON execution evidence.")
    parser.add_argument("--transport", choices=["tcp", "ipc"], default="tcp",
                        help="Use ipc on Unix environments that restrict local TCP sockets.")
    parser.add_argument("--engine", choices=["kernel", "inprocess"], default="kernel",
                        help="inprocess executes every cell with IPython when sockets are unavailable; it does not test kernel transport.")
    args = parser.parse_args()
    if args.notebook is None:
        if args.output:
            parser.error("--output needs --notebook when there are multiple notebooks.")
        records = []
        with tempfile.TemporaryDirectory(prefix="causal-notebooks-") as directory:
            for path in sorted((ROOT/"notebooks").glob("*.ipynb")):
                evidence = Path(directory)/(path.stem+".json")
                subprocess.run([sys.executable, __file__, "--notebook", str(path), "--engine", args.engine,
                                "--transport", args.transport, "--evidence", str(evidence)], check=True)
                records.append(json.loads(evidence.read_text()))
        evidence = args.evidence or ROOT/"reports/notebook_execution.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(records, indent=2)+"\n")
        return
    notebook = nbformat.read(args.notebook, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    started = time.perf_counter()
    if args.engine == "inprocess":
        execute_inprocess(notebook)
    else:
        if args.transport == "tcp":
            # nbclient's exit hook can hang after a denied port allocation.
            try:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", 0))
            except PermissionError as exc:
                raise SystemExit("Kernel sockets are blocked. Use --engine inprocess or enable loopback.") from exc
        with tempfile.TemporaryDirectory(prefix="causal-lab-kernel-") as temp:
            kernel = Path(temp)/"kernels"/"causal-lab"
            kernel.mkdir(parents=True)
            (kernel/"kernel.json").write_text(json.dumps({
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Causal Lab validation", "language": "python"}))
            manager = KernelSpecManager(kernel_dirs=[str(kernel.parent)])
            from jupyter_client.manager import KernelManager
            km = KernelManager(kernel_name="causal-lab", kernel_spec_manager=manager, transport=args.transport)
            if args.transport == "ipc":
                km.ip = str(Path(temp)/"connection")
            client = NotebookClient(notebook, km=km, timeout=300, allow_errors=False,
                                    resources={"metadata": {"path": str(ROOT)}})
            client.execute(cleanup_kc=True)
    output = args.output or args.notebook
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.validate(notebook)
    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    errors = [o for c in code_cells for o in c.outputs if o.output_type == "error"]
    if errors or not code_cells or any(c.execution_count is None for c in code_cells):
        raise RuntimeError("Some notebook cells failed or were skipped.")
    nbformat.write(notebook, output)
    figures = sum("image/png" in o.get("data", {}) for c in code_cells for o in c.outputs)
    result = {"notebook": args.notebook.name, "status": "passed", "png_outputs": figures,
              "code_cells": len(code_cells), "total_cells": len(notebook.cells),
              "executed_code_cells": sum(c.execution_count is not None for c in code_cells),
              "errors": len(errors), "elapsed_seconds": round(time.perf_counter()-started, 2),
              "python": sys.version.split()[0], "engine": args.engine,
              "transport": args.transport if args.engine == "kernel" else None,
              "kernel_transport_verified": args.engine == "kernel"}
    evidence = args.evidence or ROOT/"outputs"/(args.notebook.stem+".execution.json")
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
