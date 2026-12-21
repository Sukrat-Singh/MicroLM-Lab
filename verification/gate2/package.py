"""Freeze Gate 2 fixtures into a private Colab notebook. No project imports."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
root = here.parents[1]
sources = [root/"pyproject.toml", root/"configs/baseline.json",
           *sorted(root.glob("src/microlm/*.py")), *sorted(root.glob("tests/test_*.py"))]
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sources:
        if path.suffix == ".py":
            ast.parse(path.read_bytes())
        archive.write(path, path.relative_to(root))
payload = buffer.getvalue()
digest = hashlib.sha256(payload).hexdigest()
intro = """# MicroLM Lab · Gate 2 fixture verification

Run only with approval in a fresh private **free managed Colab CPU** session. No Drive, GPU, real dataset or baseline run. Includes the Gate 1 regression tests and short synthetic optimization and resume checks.

Run all once. Save the evidence ZIP even if setup or tests fail. If the download is blocked, retrieve the printed path in Files. Disconnect and delete the runtime within 15 minutes of connecting."""
setup = f"""import base64, hashlib, io, os, tempfile, time, zipfile
from pathlib import Path
from google.colab import files

deadline = time.monotonic() + 780
if not Path('/content').is_dir() or not os.getenv('COLAB_RELEASE_TAG'):
    raise RuntimeError('Use managed Colab only')
if (Path('/dev/nvidia0').exists() or os.getenv('COLAB_GPU', '0') not in ('', '0')
        or any(os.getenv(k) for k in ('COLAB_TPU_ADDR', 'TPU_NAME', 'TPU_WORKER_ID'))):
    raise RuntimeError('Choose CPU only')
root = Path(tempfile.mkdtemp(prefix='gate2-', dir='/content'))
payload = base64.b64decode({base64.b64encode(payload).decode()!r})
if hashlib.sha256(payload).hexdigest() != '{digest}':
    raise ValueError('Source archive changed')
with zipfile.ZipFile(io.BytesIO(payload)) as snapshot:
    snapshot.extractall(root)
    names = snapshot.namelist()
"""
runner = r'''
import json, platform, shlex, shutil, signal, subprocess, sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

def now():
    return datetime.now(timezone.utc).isoformat()

def checksums(paths, base):
    return "".join(sorted(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base)}\n"
                          for p in paths))

out = root/"evidence"
out.mkdir()
summary = dict(start=now(), passed=False, commands=[], archive_sha256=hashlib.sha256(payload).hexdigest())
env = dict(os.environ, PYTHONPATH=str(root/"src"), PYTHONNOUSERSITE="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1",
           PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", UV_NO_PROGRESS="1")
for key in ("PYTEST_ADDOPTS", "PYTHONOPTIMIZE", "VIRTUAL_ENV"):
    env.pop(key, None)

def run(args, log="setup.log", limit=600):
    args = list(map(str, args))
    record = dict(command=shlex.join(args), start=now(), exit=None)
    summary["commands"].append(record)
    print(record["command"], flush=True)
    seconds = min(limit, deadline-time.monotonic())
    if seconds <= 0:
        raise TimeoutError("Work deadline reached")
    with (out/log).open("ab") as stream:
        proc = subprocess.Popen(args, cwd=root, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            record["exit"] = proc.wait(timeout=seconds)
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            record["end"] = now()
    if proc.returncode:
        raise RuntimeError(f"Exit {proc.returncode} in {log}")

try:
    (out/"source-checksums.txt").write_text(checksums([root/n for n in names], root))
    (out/"environment.txt").write_text(platform.platform()+"\n")
    run([sys.executable, "-m", "pip", "install", "--target", "tools", "--only-binary=:all:", "uv==0.12.19"])
    uv, py = root/"tools/bin/uv", root/".venv/bin/python"
    run([uv, "--version"], "environment.txt")
    run([uv, "venv", "--python", "3.12.14", ".venv"])
    run([uv, "pip", "install", "--python", py, "--only-binary", ":all:", "-r", "pyproject.toml", "--extra", "test"])
    run([uv, "pip", "check", "--python", py])
    run([uv, "pip", "freeze", "--python", py], "requirements-resolved.txt")
    run([py, "-c", """import sys, torch, pytest, tokenizers
print(sys.version, torch.__version__, pytest.__version__, tokenizers.__version__, torch.get_num_threads())
assert sys.version_info[:3] == (3,12,14) and torch.__version__ == "2.12.0+cpu"
assert torch.get_num_threads() == 1 and not torch.cuda.is_available()
assert pytest.__version__ == "9.2.0" and tokenizers.__version__ == "0.22.2"
"""], "environment.txt", 60)
    run([py, "-m", "pytest", "-vv", "-ra", "-o", "junit_family=legacy", "--junitxml", out/"gate2.xml", "tests"], "pytest-output.txt", 120)
    cases = ET.parse(out/"gate2.xml").findall(".//testcase")
    from collections import Counter
    counts = Counter(c.get("classname").split(".")[-1] for c in cases)
    summary["cases"] = counts
    expected = EXPECTED_COUNTS
    summary["passed"] = (counts == expected
        and len({(c.get("classname"), c.get("name")) for c in cases}) == len(cases)
        and all(c.find(k) is None for c in cases for k in ("skipped","failure","error")))
except Exception as exc:
    summary["error"] = repr(exc)
finally:
    summary["end"] = now()
    (out/"verification-summary.json").write_text(json.dumps(summary, indent=2))
    (out/"artifact-checksums.txt").write_text(checksums(list(out.iterdir()), out))
    print(json.dumps(summary, indent=2))
    result = shutil.make_archive(str(root/"gate2-verification"), "zip", out)
    print(result, hashlib.sha256(Path(result).read_bytes()).hexdigest())
    files.download(result)
if not summary["passed"]:
    raise RuntimeError("Gate 2 incomplete or failed. Keep the ZIP for review.")
'''
counts = {}
for p in sources:
    if p.parent.name != "tests":
        continue
    count = 0
    for fn in ast.parse(p.read_bytes()).body:
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_"):
            n = 1
            for d in fn.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize":
                    n *= len(d.args[1].elts)
            count += n
    counts[p.stem] = count
print(counts, sum(counts.values()), digest)
runner = runner.replace("EXPECTED_COUNTS", repr(counts))
cells = [dict(id="instructions", cell_type="markdown", metadata={}, source=intro.splitlines(True))]
for name, code in [("snapshot", setup), ("verify", runner)]:
    ast.parse(code)
    cells.append(dict(id=name, cell_type="code", metadata={}, execution_count=None,
                      outputs=[], source=code.splitlines(True)))
notebook = dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"name":"python3","display_name":"Python 3"}}, cells=cells)
(here/"MicroLM-Gate2.ipynb").write_text(json.dumps(notebook, indent=1)+"\n")
