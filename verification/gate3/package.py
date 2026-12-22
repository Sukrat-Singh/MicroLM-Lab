"""Build an offline source bundle for a private, manual Colab GPU pilot."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
root = here.parents[1]
paths = [root / "configs/baseline.json", *sorted(root.glob("src/microlm/*.py"))]
sources = {str(p.relative_to(root)): p.read_bytes() for p in paths}
sources["pilot.py"] = (here / "pilot.py").read_bytes()
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as archive:
    for name, content in sources.items():
        if name.endswith(".py"):
            ast.parse(content, filename=name)
        archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED)
digest = hashlib.sha256(buf.getvalue()).hexdigest()
intro = """# MicroLM Lab · Gate 3 · P01 only · r2
This setup bypasses the failed ensurepip step in MicroLM-Gate3-P01.ipynb. Preserve the original gate3-P01.zip.
Use a fresh private, free managed Colab GPU with Python 3.11 or 3.12. No Drive mount or paid units.
Start a 15-minute timer when connecting. Run preflight immediately. Stop if free quota is uncertain.
Both cells are single-use. If either fails or expires, save any available evidence and stop. Do not retry.
Run the second cell only with separate launch approval. Enter P01 only if preflight passed and at least 13 minutes remain.
The pilot downloads two pinned TinyStories shards (~259 MB), uses the first 20,000/2,000 rows before exclusions,
and trains for 10 updates (20,480 targets, one warmup update). No comparative runs.
Save gate3-P01-r2.zip privately even on failure. If the download is blocked use the printed path in Files.
Disconnect and delete the runtime within 15 minutes even on failure. Report actual connected time.
"""
preflight = '''import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

ready = False
def now():
    return datetime.now(timezone.utc).isoformat()

if not os.getenv("COLAB_RELEASE_TAG") or not Path("/content").is_dir():
    raise RuntimeError("Managed Colab only")
session = Path("/content/.microlm-P01")
session.mkdir()  # Exclusive even after a kernel restart. Never reset the timer on rerun.
start = time.monotonic()
if sys.version_info[:2] not in ((3, 11), (3, 12)):
    raise RuntimeError("Select a Python 3.11 or 3.12 runtime")
from google.colab import files
import torch, pyarrow
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Require one available CUDA device")
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.free,memory.total",
                               "--format=csv"], text=True, timeout=10)
info = dict(time=now(), gpu=gpu, python=sys.version, torch=torch.__version__,
            cuda=torch.version.cuda, pyarrow=pyarrow.__version__,
            disk_free=shutil.disk_usage("/content").free,
            vram_free=torch.cuda.mem_get_info()[0])
print(json.dumps(info, indent=2))
if min(info["disk_free"], info["vram_free"]) < 4 * 2**30:
    raise RuntimeError("Require 4 GiB free disk and GPU memory")
payload = base64.b64decode("PAYLOAD")
digest = hashlib.sha256(payload).hexdigest()
if digest != "DIGEST":
    raise ValueError("Bundle checksum mismatch")
ready = True
print("Hardware preflight passed. Check free quota and launch approval separately.")
'''.replace("PAYLOAD", base64.b64encode(buf.getvalue()).decode()).replace("DIGEST", digest)

launch = '''if not globals().get("ready") or time.monotonic() - start > 120:
    raise RuntimeError("Preflight missing, consumed or expired")
ready = False
(session / "launch").mkdir()
if input("Approved P01, free GPU, 13+ minutes left? Type P01 to launch once: ").strip() != "P01":
    raise RuntimeError("Launch cancelled")
if time.monotonic() - start > 120:
    raise RuntimeError("Preflight expired")
root = Path(tempfile.mkdtemp(dir="/content", prefix="microlm-"))
out = root / "evidence"
out.mkdir()
env = dict(os.environ, PYTHONPATH=str(root/"src"), PYTHONNOUSERSITE="1",
           PIP_CONFIG_FILE=os.devnull,
           TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
summary = dict(launcher="P01-r2", start=now(), preflight=info, archive_sha256=digest, commands=[], passed=False)
def run(args, limit, pilot=False):
    remaining = 720 - (time.monotonic() - start)
    if remaining <= 0:
        raise TimeoutError("Work deadline reached")
    item = dict(command=list(map(str, args)), start=now(), exit=None)
    summary["commands"].append(item)
    with (out/"runner.log").open("ab") as log:
        proc = subprocess.Popen(args, cwd=root, env={**env, **({"MICROLM_PILOT_APPROVED":"P01"} if pilot else {})},
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            item["exit"] = proc.wait(timeout=min(remaining, limit))
        except BaseException:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            item["end"] = now()
    if item["exit"]:
        raise RuntimeError("Command failed. See runner.log")
def hashes(paths, base):
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base)}\\n"
                   for p in sorted(paths) if p.is_file())
try:
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        bundle.extractall(root)
        (out/"source-checksums.txt").write_text(hashes([root/n for n in bundle.namelist()], root))
    # Reuse the provider CUDA stack read-only. Install only in this disposable venv.
    run([sys.executable, "-I", "-m", "venv", "--without-pip", "--system-site-packages", ".venv"], 90)
    py = root/".venv/bin/python"
    guard = """import sys, sysconfig
from pathlib import Path
venv = Path(".venv").resolve()
libs = [Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")]
if (sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != venv
        or any(venv not in lib.parents for lib in libs)):
    raise RuntimeError("Expected private venv interpreter and package directories")
print(sys.executable, sys.prefix, libs)
"""
    run([py, "-I", "-c", guard + """
import huggingface_hub
from packaging.specifiers import SpecifierSet
print("huggingface_hub", huggingface_hub.__version__)
if huggingface_hub.__version__ not in SpecifierSet(">=0.16.4,<2.0"):
    raise RuntimeError("Incompatible huggingface_hub for tokenizers 0.22.2")
"""], 30)
    run([sys.executable, "-I", "-m", "pip", "--isolated", "--python", py,
         "--require-virtualenv", "install",
         "--only-binary=:all:", "--no-deps", "--ignore-installed",
         "tokenizers==0.22.2"], 120)
    run([py, "-c", guard + """
import tokenizers
location = Path(tokenizers.__file__).resolve()
print("tokenizers", tokenizers.__version__, location)
if tokenizers.__version__ != "0.22.2" or not any(lib in location.parents for lib in libs):
    raise RuntimeError("Expected private tokenizers 0.22.2")
"""], 30)
    run([py, "pilot.py"], 540, pilot=True)
    summary["passed"] = True
except BaseException as exc:
    summary["error"] = repr(exc)
    raise
finally:
    summary["end"] = now()
    (out/"verification-summary.json").write_text(json.dumps(summary, indent=2))
    (out/"artifact-checksums.txt").write_text(hashes(out.rglob("*"), out))
    result = shutil.make_archive(str(root/"gate3-P01-r2"), "zip", out)
    print(summary, result, hashlib.sha256(Path(result).read_bytes()).hexdigest())
    files.download(result)
'''
cells = [dict(id="instructions", cell_type="markdown", metadata={}, source=intro.splitlines(True))]
for name, code in [("preflight", preflight), ("launch", launch)]:
    ast.parse(code)
    cells.append(dict(id=name, cell_type="code", metadata={}, source=code.splitlines(True),
                      outputs=[], execution_count=None))
book = dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"name":"python3","display_name":"Python 3"}}, cells=cells)
(here/"MicroLM-Gate3-P01-r2.ipynb").write_text(json.dumps(book, indent=1)+"\n")
print(digest)
