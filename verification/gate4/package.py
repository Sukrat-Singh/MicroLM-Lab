"""Build four offline Colab notebooks from the immutable P01-r2 source and setup."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = HERE.parent / "gate3"
RUNS = {
    "B01": ("small RMSNorm baseline", "P01"),
    "A01": ("small LayerNorm ablation", "B01"),
    "S01": ("micro RMSNorm", "A01"),
    "S02": ("medium RMSNorm", "S01"),
}
TEMPLATE_SHA = "4fae2e06eaaddb8a1e29e21791900bc51593f692b58a7359d4e26376a385b933"
PILOT_SHA = "d3e23d500a572eead0f5402323a50388657cd1af91f623e5005acbe81b598660"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def template():
    # The pinned template keeps the exact preflight, timeouts and pip setup used on T4.
    raw = (PILOT / "MicroLM-Gate3-P01-r2.ipynb").read_bytes()
    if sha(raw) != TEMPLATE_SHA:
        raise ValueError("P01-r2 launcher changed")
    _, first, second = json.loads(raw)["cells"]
    preflight, launch = ("".join(cell["source"]) for cell in (first, second))
    encoded = re.search(r'b64decode\("([^"]+)"', preflight)[1]
    payload = base64.b64decode(encoded, validate=True)
    if sha(payload) != PILOT_SHA:
        raise ValueError("P01 source changed")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        sources = {name: archive.read(name) for name in archive.namelist()}
    for name, data in sources.items():
        path = (PILOT if name == "pilot.py" else ROOT) / name
        if path.read_bytes() != data:
            raise ValueError(f"File differs from verified P01: {name}")
    sources["experiment.py"] = (HERE / "experiment.py").read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sources.items():
            if name.endswith(".py"):
                ast.parse(data, filename=name, feature_version=(3, 11))
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)
    bundle = buffer.getvalue()
    preflight = preflight.replace(encoded, base64.b64encode(bundle).decode())
    preflight = preflight.replace(PILOT_SHA, sha(bundle)).replace(".microlm-P01", ".microlm-gate4")
    # Reuse only the guarded setup and subprocess helpers, never the pilot invocation.
    setup = launch[launch.index("root = Path(tempfile"):launch.index('    run([py, "pilot.py"]')]
    setup = setup.replace('launcher="P01-r2"', 'launcher="Gate4-" + run_id, run=run_id')
    setup = setup.replace("pilot=False", "experiment=False")
    setup = setup.replace('{"MICROLM_PILOT_APPROVED":"P01"} if pilot', '{"MICROLM_RUN_APPROVED":run_id} if experiment')
    if "P01" in setup or "MICROLM_RUN_APPROVED" not in setup:
        raise ValueError("Unexpected template")
    return preflight, setup, sha(bundle)


HARDWARE = '''
ready = False
if (torch.cuda.get_device_name(0) != "Tesla T4" or sys.version_info[:3] != (3, 12, 16)
        or str(torch.__version__) != "2.11.0+cu128" or torch.version.cuda != "12.8"
        or pyarrow.__version__ != "18.1.0"):
    raise RuntimeError("Stack differs from P01. Stop and report hardware and software versions.")
ready = True
print("RUN_ID preflight passed. Launch requires separate approval and confirmed free quota.")
'''

CONFIRM = '''run_id = "RUN_ID"
if (not globals().get("ready") or globals().get("preflight_id") != run_id
        or time.monotonic() - start > 120):
    raise RuntimeError("Matching preflight missing, consumed or expired")
ready = False
(session / "launch").mkdir()
if input("PRIOR reviewed, RUN_ID approved, free T4, 13+ minutes left? Type RUN_ID once: ").strip() != run_id:
    raise RuntimeError("Launch cancelled")
if time.monotonic() - start > 120 or hashlib.sha256(payload).hexdigest() != "BUNDLE_SHA":
    raise RuntimeError("Preflight expired or source changed")
'''

FINISH = '''    run([py, "experiment.py", run_id], 540, experiment=True)
    report = json.loads((out/"report.json").read_bytes())
    if report["run"] != run_id or report["stage"] != "complete":
        raise RuntimeError("Run evidence incomplete")
    summary["passed"] = True
except BaseException as exc:
    summary["error"] = repr(exc)
    raise
finally:
    summary["end"] = now()
    (out/"verification-summary.json").write_text(json.dumps(summary, indent=2))
    (out/"artifact-checksums.txt").write_text(hashes(out.rglob("*"), out))
    result = shutil.make_archive(str(root/f"gate4-{run_id}"), "zip", out)
    print(summary, result, hashlib.sha256(Path(result).read_bytes()).hexdigest())
    files.download(result)
'''


def build():
    first, setup, digest = template()
    destination = HERE / "guarded"
    destination.mkdir(exist_ok=True)
    print("Source ZIP", digest)
    for name, (label, prior) in RUNS.items():
        intro = f"""# MicroLM Lab · Gate 4 · {name} only
**{label}.** Start fresh. 512 updates × 2,048 targets, nine evaluations and two final samples.
Only connect after {prior} evidence review, explicit {name} launch approval and confirmation of 15 free minutes
within the remaining budget. Private managed Colab T4 matching P01. No paid units, Drive or local runtime.

1. Start a 15-minute timer at connection. Run preflight immediately. Stop on any failure or uncertain quota.
2. Within two minutes of preflight, with at least 13 minutes remaining, run the second cell once and type **{name}**.
3. Save **gate4-{name}.zip** privately even on failure if available. If automatic download fails use the printed path in Files.
4. Disconnect and delete the runtime within 15 minutes. Record elapsed connected minutes. No retries or subsequent runs without review.
"""
        preflight = first[:first.rindex("ready = True")] + HARDWARE.replace("RUN_ID", name)
        preflight += f'preflight_id = "{name}"\n'
        launch = CONFIRM.replace("RUN_ID", name).replace("PRIOR", prior).replace("BUNDLE_SHA", digest) + setup + FINISH
        cells = [dict(id="instructions", cell_type="markdown", metadata={}, source=intro.splitlines(True))]
        for key, code in [("preflight", preflight), ("launch", launch)]:
            ast.parse(code, feature_version=(3, 11))
            cells.append(dict(id=key, cell_type="code", metadata={}, source=code.splitlines(True),
                              outputs=[], execution_count=None))
        book = dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"name":"python3","display_name":"Python 3"}}, cells=cells)
        path = destination / f"MicroLM-Gate4-{name}.ipynb"
        path.write_text(json.dumps(book, indent=1) + "\n")
        print(path.name, sha(path.read_bytes()))


if __name__ == "__main__":
    build()
