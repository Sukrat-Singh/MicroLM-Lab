"""Rebuild Gate 4 comparisons from four pinned private archives, offline."""
import io
import json
import math
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARCHIVES = {
    "B01": "db04273dfdf9b6d5368d7e6bf88ee3908137653389890e20b83f579449d7d6a0",
    "A01": "637c692f1db9e620ba28be64bdecf35a2c0a748b7f29ce6a2094af5489bd2220",
    "S01": "69673acbd9c7002b1285924667c15922f6a248942e05430ba37985459ea2a504",
    "S02": "b469cc488f14c9758f42857bd82fa6d2fe7c8ee5f73b58c6a734355f813aa771",
}
DATA = "d84ac79bd0da1db0c30e960ddbf6481408aae74c29ce5f14616614fb988d12d6"
SCALE = ("S01", "B01", "S02")
COLORS = {"B01": "#2053B2", "A01": "#B44712", "S01": "#7350A5", "S02": "#007563"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def throughput(train):
    # Equal tokens per update. Average durations before converting to a rate.
    seconds = sum(2048 / row["tokens_per_second"] for row in train)
    return 2048 * len(train) / seconds


def summarize(rows):
    expected = [("eval", 0)]
    for step in range(1, 513):
        expected.append(("train", step))
        if step % 64 == 0:
            expected.append(("eval", step))
    require([(r["kind"], r["step"]) for r in rows] == expected, "incomplete metric sequence")
    train, norms = [], []
    for r in rows:
        step = r["step"]
        require(r["train_tokens"] == 2048 * step and 0 <= r["loss"] < math.inf,
                f"invalid tokens or loss at {step}")
        if r["kind"] == "eval":
            require(r["tokens"] == 32768 and math.isclose(math.exp(r["loss"]), r["perplexity"]),
                    f"invalid validation at {step}")
            continue
        lr = (3e-4 * step / 26 if step <= 26 else
              3e-5 + 2.7e-4 * (1 + math.cos(math.pi * (step - 26) / 486)) / 2)
        require(0 < r["tokens_per_second"] < math.inf and math.isclose(r["lr"], lr)
                and 0 <= r["preclip_grad_norm"] < math.inf, f"invalid update at {step}")
        train.append(r)
        norms.append(r["preclip_grad_norm"])
    return {"initial_ce": rows[0]["loss"], "final_ce": rows[-1]["loss"],
                "perplexity": rows[-1]["perplexity"], "train_first": train[0]["loss"],
                "train_last": train[-1]["loss"], "mean_norm": sum(norms) / len(norms),
                "above_clip": sum(n > 1 for n in norms), "targets_s": throughput(train),
                "after_first_targets_s": throughput(train[1:])}


def expected_config(run):
    cfg = json.loads((ROOT / "configs/baseline.json").read_bytes())
    model = cfg["model"]
    model["vocab_size"] = 2048
    if run == "A01":
        model["norm"] = "layer"
    elif run == "S01":
        model.update(d_model=128, n_layers=2, ffn_dim=352)
    elif run == "S02":
        model.update(d_model=256, ffn_dim=704)
    return cfg


def read_run(run, path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVES[run], f"{run} archive SHA-256 mismatch")
    with ZipFile(io.BytesIO(raw)) as z:
        artifacts = {}
        for line in z.read("artifact-checksums.txt").decode().splitlines():
            digest, name = line.split()
            require(sha256(z.read(name)).hexdigest() == digest, f"{run} corrupt {name}")
            artifacts[name] = digest
        for line in z.read("source-checksums.txt").decode().splitlines():
            digest, name = line.split()
            base = {"pilot.py": "verification/gate3", "experiment.py": "verification/gate4"}
            source = ROOT / base.get(name, "") / name
            require(sha256(source.read_bytes()).hexdigest() == digest, f"changed {name}")
        report = json.loads(z.read("report.json"))
        launch = json.loads(z.read("verification-summary.json"))
        status = json.loads(z.read(f"{run}/status.json"))
        require(report["run"] == launch["run"] == run and launch["passed"]
                and [c["exit"] for c in launch["commands"]] == [0] * 5
                and report["outcome"] == status["status"] == "complete"
                and status["step"] == 512 and not status["previous_attempts"]
                and report["train_tokens"] == status["train_tokens"] == 1048576,
                f"{run} incomplete or resumed")
        require(report["config"] == json.loads(z.read(f"{run}/config.json")) == expected_config(run)
                and report["data_fingerprint"] == status["data_fingerprint"] == DATA
                and artifacts["manifest.json"] == DATA
                and report["tokenizer_sha256"] == json.loads(z.read("manifest.json"))["tokenizer_sha256"],
                f"{run} changed controls")
        rows = list(map(json.loads, z.read(f"{run}/metrics.jsonl").splitlines()))
        stats = summarize(rows)
        require(report["final_validation"] == rows[-1]
                and math.isclose(stats["targets_s"], report["train_tokens_per_second"]),
                f"{run} inconsistent summary")
        samples = []
        for i in (1, 2):
            result = json.loads(z.read(f"{run}/sample-{i}.json"))
            require(result["data_fingerprint"] == DATA and all(
                result[k] == rows[-1][k] for k in ("loss", "tokens", "step", "train_tokens")),
                f"{run} inconsistent sample score")
            samples.append(result["sample"])
    fields = ("outcome", "start", "updated", "config", "gpu", "python", "torch", "cuda",
              "pyarrow", "tokenizers", "source", "revision", "data_fingerprint", "tokenizer_sha256",
              "parameter_count", "train_tokens", "fit_seconds", "fit_peak_allocated_bytes",
              "update_seconds", "export_seconds", "preparation_seconds")
    info = {key: report[key] for key in fields}
    info.update(stats, archive=f"runs/{run}/{path.name}", archive_sha256=ARCHIVES[run],
                artifact_sha256=artifacts, source_zip_sha256=launch["archive_sha256"],
                estimated_tflop=6 * report["parameter_count"] * report["train_tokens"] / 1e12)
    return info, rows, samples


def tables(info):
    lines = ["# Gate 4 measurements", "", "Seed 42 · 1,048,576 training targets per run",
             "", "| Run | Parameters | Train CE first → last | Validation CE initial → final | PPL | Mean preclip norm | Above 1.0 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for run, r in info.items():
        lines.append(f"| {run} | {r['parameter_count']:,} | {r['train_first']:.5f} → {r['train_last']:.5f} | "
                     f"{r['initial_ce']:.5f} → {r['final_ce']:.5f} | {r['perplexity']:.2f} | "
                     f"{r['mean_norm']:.4f} | {r['above_clip']}/512 |")
    lines.extend(["", "Training losses use different batches. Validation always uses the same 32,768 targets.",
                  "", "| Run | Update s | Fit s | Targets/s | Steps 2–512 targets/s | Peak MiB | Estimated TFLOP |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for run, r in info.items():
        lines.append(f"| {run} | {r['update_seconds']:.2f} | {r['fit_seconds']:.2f} | "
                     f"{r['targets_s']:,.0f} | {r['after_first_targets_s']:,.0f} | "
                     f"{r['fit_peak_allocated_bytes']/2**20:.2f} | {r['estimated_tflop']:.2f} |")
    return "\n".join(lines) + "\n\nSee [method and interpretation](RESULTS.md).\n"


def chart(title, panels):
    """One or two Cartesian panels. Keep every observation at its logged x value."""
    width = 510 * len(panels)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 368">',
           f'<title>{title} · one seed (42)</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="13" fill="#233449">',
           f'<text x="24" y="30" font-size="18" font-weight="bold">{title}</text>',
           f'<text x="{width-22}" y="30" text-anchor="end">1 seed · 42</text>']
    for i, (ylabel, xlabel, xs, ys, series) in enumerate(panels):
        left = 66 + i * 510

        def x(value, left=left, xs=xs):
            return left + 410 * (value - xs[0]) / (xs[-1] - xs[0])

        def y(value, ys=ys):
            return 278 - 178 * (value - ys[0]) / (ys[-1] - ys[0])

        svg.append(f'<text x="{left}" y="79" font-weight="bold">{ylabel}</text>')
        for tick in ys:
            svg.append(f'<path d="M{left} {y(tick)}h410" stroke="#d9e1ea"/>')
            svg.append(f'<text x="{left-8}" y="{y(tick)+4}" text-anchor="end">{tick:,}</text>')
        for tick in xs:
            svg.append(f'<text x="{x(tick)}" y="300" text-anchor="middle">{tick:,}</text>')
        svg.append(f'<text x="{left+205}" y="328" text-anchor="middle">{xlabel}</text>')
        for j, (run, points) in enumerate(series.items()):
            color = COLORS[run]
            svg.append(f'<text x="{left+96*j}" y="54" fill="{color}" font-weight="bold">● {run}</text>')
            coords = " ".join(f"{x(a):.2f},{y(b):.2f}" for a, b in points)
            if len(points) > 1:
                weight = 2 if len(points) < 10 else 1
                svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{weight}"/>')
            if len(points) < 10:
                for a, b in points:
                    svg.append(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="4" fill="{color}"/>')
                    if len(points) == 1:
                        svg.append(f'<text x="{x(a)}" y="{y(b)-10}" text-anchor="middle">{run}</text>')
    return "\n".join(svg + ["</g></svg>"]) + "\n"


def figures(info, logs):
    def series(kind, x, y, runs):
        return {r: [(row[x], row[y]) for row in logs[r] if row["kind"] == kind] for r in runs}

    tokens = list(range(0, 1048577, 262144))
    yield "loss", chart("Next-token loss", [
        (label + " CE (nats/target)", "Training targets", tokens, range(3, 9),
         series(kind, "train_tokens", "loss", logs))
        for label, kind in (("Training", "train"), ("Validation", "eval"))])
    yield "gradients", chart("Gradient norms before clipping", [
        ("Global L2 norm", "Update", range(0, 513, 128), range(4),
         series("train", "step", "preclip_grad_norm", pair))
        for pair in (("B01", "A01"), ("S01", "S02"))])

    def points(x, y):
        return {r: [(info[r][x], info[r][y])] for r in SCALE}

    params = range(0, 4000001, 1000000)
    loss = "Final validation CE (nats/target)"
    ticks = [3.5, 3.7, 3.9, 4.1, 4.3, 4.5]
    yield "scale", chart("Equal-token comparison · RMSNorm", [
        (loss, "Parameters", params, ticks, points("parameter_count", "final_ce")),
        (loss, "Estimated training TFLOP (6NT)", range(0, 26, 5), ticks,
         points("estimated_tflop", "final_ce"))])
    yield "throughput", chart("Update throughput · RMSNorm", [
        ("Training targets/s · " + label, "Parameters", params, range(0, 120001, 30000),
         points("parameter_count", key))
        for label, key in (("all steps", "targets_s"), ("steps 2–512", "after_first_targets_s"))])


def main():
    info, logs, samples = {}, {}, {}
    for run in ARCHIVES:
        path = ROOT / "runs" / run / f"gate4-{run}.zip"
        info[run], logs[run], samples[run] = read_run(run, path)
    # Never produce a partial comparison. Keep generated text with the private archives.
    plots = dict(figures(info, logs))
    (REPORTS / "figures").mkdir(exist_ok=True, parents=True)
    for name, svg in plots.items():
        (REPORTS / "figures" / f"{name}.svg").write_text(svg, encoding="utf-8")
    (REPORTS / "TABLES.md").write_text(tables(info), encoding="utf-8")
    (REPORTS / "run_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (ROOT / "runs/analysis-samples.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    print("Verified B01, A01, S01 and S02. Rebuilt reports and private samples.")


if __name__ == "__main__":
    main()
