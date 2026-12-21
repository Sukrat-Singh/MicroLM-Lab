"""Serialize a CLI-only notebook from the frozen Gate 2 CPU snapshot. No execution."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
template = (here / "MicroLM-Gate2-3bf04e0c.ipynb").read_bytes()
if hashlib.sha256(template).hexdigest() != "d2dc43f9599b0166ae5716319993178644efe8acdc549f349d3ddb6467cb5d67":
    raise ValueError("Expected the frozen correction-cycle-1 notebook")

notebook = json.loads(template)
intro, snapshot, verify = notebook["cells"]
intro["source"] = """# MicroLM Lab · Gate 2 CLI check only

Run once **only after separate approval**, in a fresh private, free managed Colab CPU session. No Drive, accelerator, real data, baseline run or pytest rerun. One CPU thread, 120 seconds total for the four module commands.

The synthetic fixture trains for two updates and resumes the completed checkpoint. This checks that the CLI restores it without extra updates. Interrupted continuation is covered separately by the fixture suite.

Save `gate2-cli-verification.zip` even on failure. If download is blocked, use the printed path in Files. Disconnect and delete the runtime within 15 minutes of connecting.
""".splitlines(True)

# Keep the original archive, Colab guards, setup, command logging and timeouts.
setup = "".join(verify["source"]).split('    run([py, "-m", "pytest",', 1)[0]
setup = setup.replace("import xml.etree.ElementTree as ET", "import math")
cli = r'''
    deadline = min(deadline, time.monotonic() + 120)
    summary["scope"] = "synthetic CLI, completed-checkpoint resume only"
    for split, name in (("train", "Alice"), ("val", "Sam")):
        (out/f"{split}.jsonl").write_text("".join(
            json.dumps({"text": f"{name} read story number {i}."}) + "\n"
            for i in range(3)))
    config = dict(model=dict(context_length=4, d_model=8, n_layers=1, n_heads=2, ffn_dim=16),
                  seed=42, updates=2, warmup_steps=1, microbatch_size=1,
                  accumulation_steps=1, val_tokens=8)
    (out/"tiny.json").write_text(json.dumps(config, indent=2))

    def check(condition, message):
        if not condition:
            raise ValueError(message)

    def read_result(log):
        # PyTorch warnings can appear alongside JSON in the merged command log.
        line, = (s for s in (out/log).read_text().splitlines() if s.startswith("{"))
        return json.loads(line)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    data, run_dir = out/"prepared", out/"run"
    run([py, "-m", "microlm.data", "--train", out/"train.jsonl", "--val", out/"val.jsonl",
         "--output", data, "--source", "fixture", "--revision", "1",
         "--context-length", "4", "--vocab-size", "259"], "data.log")
    manifest = json.loads((data/"manifest.json").read_bytes())
    fingerprint = sha(data/"manifest.json")
    prepared = read_result("data.log")
    check(prepared["fingerprint"] == fingerprint and prepared["vocab_size"] == 259
          and prepared["train_windows"] >= 2 and prepared["val_windows"] >= 2
          and manifest["source"] == "fixture" and manifest["revision"] == "1"
          and all(manifest[s]["input_prefix_sha256"] == sha(out/f"{s}.jsonl")
                  for s in ("train", "val")), "Unexpected prepared fixture")

    train = [py, "-m", "microlm.train", "--config", out/"tiny.json", "--data", data,
             "--output", run_dir, "--device", "cpu"]
    run(train, "train.log")
    status, metrics, checkpoint = (run_dir/n for n in ("status.json", "metrics.jsonl", "checkpoint.pt"))
    before = json.loads(status.read_bytes())
    shutil.copyfile(status, out/"pre-resume-status.json")
    # fit flattens prior attempts, omitting the nested history key.
    check(before.pop("previous_attempts") == []
          and before["status"] == "complete" and before["device"] == "cpu"
          and before["step"] == 2 and before["train_tokens"] == 8
          and before["data_fingerprint"] == fingerprint, "Unexpected training status")
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    check([(r["kind"], r["step"], r["train_tokens"]) for r in rows] ==
          [("eval", 0, 0), ("train", 1, 4), ("train", 2, 8), ("eval", 2, 8)]
          and all(math.isfinite(r["loss"]) for r in rows), "Unexpected metric sequence")

    summary["pre_resume_sha256"] = {p.name: sha(p) for p in (metrics, checkpoint)}
    run(train + ["--resume", checkpoint], "resume.log")
    after = json.loads(status.read_bytes())
    check(after["status"] == "complete" and after["step"] == 2 and after["train_tokens"] == 8
          and after["previous_attempts"] == [before]
          and all(sha(p) == summary["pre_resume_sha256"][p.name] for p in (metrics, checkpoint)),
          "Completed checkpoint resume changed progress or artifacts")

    run([py, "-m", "microlm.evaluate", "--data", data, "--checkpoint", checkpoint,
         "--device", "cpu"], "evaluate.log")
    result = read_result("evaluate.log")
    check(result["data_fingerprint"] == fingerprint and result["tokens"] == 8
          and all(result[k] == rows[-1][k] for k in
                  ("loss", "perplexity", "tokens", "step", "train_tokens")),
          "Evaluation differs from final validation")
    summary["passed"] = True
except Exception as exc:
    summary["error"] = repr(exc)
finally:
    summary["end"] = now()
    (out/"verification-summary.json").write_text(json.dumps(summary, indent=2))
    artifacts = [p for p in out.rglob("*") if p.is_file()]
    (out/"artifact-checksums.txt").write_text(checksums(artifacts, out))
    print(json.dumps(summary, indent=2))
    result = shutil.make_archive(str(root/"gate2-cli-verification"), "zip", out)
    print(result, hashlib.sha256(Path(result).read_bytes()).hexdigest())
    files.download(result)
if not summary["passed"]:
    raise RuntimeError("Gate 2 CLI check incomplete or failed. Keep the ZIP for review.")
'''
verify["source"] = (setup + cli).splitlines(True)
(here / "MicroLM-Gate2-CLI-3bf04e0c.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
