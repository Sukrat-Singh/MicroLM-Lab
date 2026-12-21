"""Run only inside the fresh managed Colab CPU notebook."""
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def verify(root, deadline):
    out = root / "evidence"
    out.mkdir()
    summary = dict(start=now(), passed=False, commands=[], expected=33)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONPATH=str(root / "src"), PYTHONNOUSERSITE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", UV_NO_PROGRESS="1")
    for name in ("PYTEST_ADDOPTS", "PYTHONOPTIMIZE", "VIRTUAL_ENV"):
        env.pop(name, None)

    def run(args, log="setup.log", limit=600, required=True):
        args = list(map(str, args))
        record = dict(command=shlex.join(args), start=now(), exit=None)
        summary["commands"].append(record)
        print(record["command"], flush=True)
        remaining = min(limit, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Session budget exhausted")
        with (out / log).open("ab") as stream:
            result = subprocess.run(args, cwd=root, env=env, timeout=remaining,
                                    stdout=stream, stderr=subprocess.STDOUT)
        record.update(exit=result.returncode, end=now())
        if result.returncode:
            print((out / log).read_text(errors="replace")[-1500:])
            if required:
                result.check_returncode()
        return result.returncode

    def manifest(paths, base):
        return "".join(sorted(f"{sha(p.read_bytes())}  {p.relative_to(base)}\n" for p in paths))

    try:
        sources = [root/"pyproject.toml", *root.glob("src/microlm/*.py"), *root.glob("tests/*.py")]
        checks = manifest(sources, root)
        (out/"source-checksums.txt").write_text(checks)
        summary["source_sha256"] = sha(checks.encode())
        if len(sources) != 10 or summary["source_sha256"] != "1dafc5fca5c505f666d0a79ede3369e38400404864a77cc0fd532edfaa3b5c7c":
            raise ValueError("Snapshot mismatch")
        for name in ("remote.py", "probe.py"):
            shutil.copyfile(root/name, out/name)
        (out/"environment.txt").write_text(platform.platform()+"\n")
        run([sys.executable, "-m", "pip", "install", "--target", "tools", "--only-binary=:all:", "uv==0.12.19"])
        uv = root/"tools/bin/uv"
        py = root/".venv/bin/python"
        run([uv, "--version"], "environment.txt")
        run([uv, "venv", "--python", "3.12.14", ".venv"])
        pip = [uv, "pip"]
        run(pip+["install", "--python", py, "--only-binary", ":all:", "-r", "pyproject.toml", "--extra", "test"])
        run(pip+["check", "--python", py])
        run(pip+["freeze", "--python", py], "requirements-resolved.txt")
        run([py, "-c", """import torch, pytest, sys
print(sys.version, torch.__version__, pytest.__version__, torch.get_num_threads())
assert sys.version_info[:3] == (3,12,14) and torch.__version__ == '2.12.0+cpu'
assert pytest.__version__ == '9.2.0' and torch.get_num_threads() == 1 and not torch.cuda.is_available()
"""], "environment.txt", 60)
        summary["pytest_exit"] = run([py, "-m", "pytest", "-vv", "-ra", "--junitxml", out/"gate1.xml", "tests"],
                                     "pytest-output.txt", 120, False)
        summary["probe_exit"] = run([py, "probe.py", out], "probe-output.txt", 120, False)
        cases = ET.parse(out/"gate1.xml").findall(".//testcase")
        from collections import Counter
        counts = Counter(c.get("classname").split(".")[-1] for c in cases)
        summary["cases"] = counts
        ids = {(c.get("classname"), c.get("name")) for c in cases}
        clean = all(c.find(tag) is None for c in cases for tag in ("failure", "error", "skipped"))
        reports = ("parameter-counts", "causal-isolation", "numerical-checks", "gradient-checks")
        passed = all(json.loads((out/(name+".json")).read_text())["passed"] is True for name in reports)
        summary["passed"] = (counts == dict(test_config=14, test_attention=3, test_layers=3, test_model=13)
                             and len(ids) == 33 and clean and passed and summary["pytest_exit"] == summary["probe_exit"] == 0)
    except Exception as exc:
        summary["error"] = repr(exc)
    finally:
        summary["end"] = now()
        (out/"verification-summary.json").write_text(json.dumps(summary, indent=2))
        (out/"artifact-checksums.txt").write_text(manifest(list(out.iterdir()), out))
        print(json.dumps(summary, indent=2))
    return summary["passed"]
