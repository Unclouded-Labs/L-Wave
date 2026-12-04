"""Grade and time four full CLIP FP32 execution paths on common raw inputs."""

# @locus component: cge.compiler_guided_extraction

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
from PIL import Image


PRIMARY = ("torch_cpu", "lwave_cpu", "torch_cuda", "lwave_cuda")
CONTROLS = ("lwave_cuda_full", "lwave_cuda_tf32")
ENDPOINTS = ("image", "text", "image_normalized", "text_normalized", "logits", "transpose")
# Predeclared for the device transfer. Relative L2 and maximum absolute error.
LIMITS = ((1e-3, 8e-3), (1e-3, 8e-3), (5e-4, 5e-4), (5e-4, 5e-4),
          (2e-3, 1e-2), (2e-3, 1e-2))
RANK_GAP = 2e-2


class TorchApplication:
    """Load the original checkpoint at FP32 and return all six values in one pass."""

    def __init__(self, subject, cuda):
        import torch

        sys.path.insert(0, str(subject / "openai"))
        import clip

        self.torch = torch
        self.device = "cuda:0" if cuda else "cpu"
        torch.set_num_threads(12 if not cuda else 1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.preprocess = clip.load(str(subject / "ViT-B-32.pt"), device="cpu", jit=False)
        self.model = self.model.float().to(self.device).eval()
        self.tokenize = clip.tokenize

    def tensors(self, pixels, tokens):
        torch = self.torch
        with torch.inference_mode():
            image = self.model.encode_image(torch.as_tensor(pixels, device=self.device))
            text = self.model.encode_text(torch.as_tensor(tokens, device=self.device))
            image_norm = image / image.norm(dim=1, keepdim=True)
            text_norm = text / text.norm(dim=1, keepdim=True)
            logits = self.model.logit_scale.exp() * image_norm @ text_norm.T
            packed = torch.cat([x.flatten() for x in (image, text, image_norm, text_norm, logits)])
            packed = packed.cpu().numpy()
        ni, nt = image.numel(), text.numel()
        a, b, u, v, s = np.split(packed, (ni, ni + nt, 2 * ni + nt, 2 * (ni + nt)))
        scores = s.reshape(len(image), len(text))
        return (a.reshape(-1, 512), b.reshape(-1, 512), u.reshape(-1, 512), v.reshape(-1, 512),
                scores, scores.T)

    def raw(self, images, texts):
        pixels = self.torch.stack([self.preprocess(image) for image in images])
        return self.tensors(pixels, self.tokenize(texts))


def load_app(mode, source, bundle):
    """Import each runtime in its own process."""
    if mode.startswith("torch_"):
        app = TorchApplication(source, cuda=mode == "torch_cuda")
        return app, app.preprocess
    sys.path.insert(0, str(bundle))
    from application import Application
    from clip_frontends import preprocess
    if mode == "lwave_cpu":
        return Application(bundle), preprocess
    return Application(bundle, prefix=mode != "lwave_cuda_full", tf32=mode.endswith("_tf32")), preprocess


def worker(args):
    """Serve raw and dense calls with synchronization inside the timed boundary."""
    cases = json.loads(args.cases.read_text())
    app, preprocess = load_app(args.mode, args.subject, args.bundle)
    samples = {}

    def infer(index):
        case = cases[index]
        if index not in samples:
            images = []
            for name in case["images"]:
                with Image.open(args.cases.parent / name) as image:
                    images.append(image.copy())
            samples[index] = images
        images = samples[index]
        if "tokens" in case:
            pixels = np.stack([np.asarray(preprocess(image)) for image in images])
            tokens = np.array(case["tokens"], dtype=np.int64)
            start = perf_counter_ns()
            values = app.tensors(pixels, tokens)
        else:
            start = perf_counter_ns()
            values = app.raw(images, case["texts"])
        elapsed = perf_counter_ns() - start
        return {"elapsed_ns": elapsed, "outputs": [x.tolist() for x in values]}

    if args.once is not None:
        print(json.dumps(infer(args.once), allow_nan=False))
        return
    print("ready", flush=True)
    for line in sys.stdin:
        print(json.dumps(infer(int(line)), allow_nan=False), flush=True)


def record_panel(archived, target):
    """Freeze three archived timing requests, three fresh raw cases and twelve dense controls."""
    source = json.loads(archived.read_text())
    cases = [{
        **case, "id": f"timing-{case['seed']}",
        "images": [str(archived.parent / name) for name in case["images"]],
    } for case in source]
    for seed, (n, m) in zip((186011, 186012, 186013), ((1, 2), (2, 1), (3, 4)), strict=True):
        rng = np.random.default_rng(seed)
        images = []
        for i, mode in enumerate(("RGB", "L", "RGBA")[:n]):
            shape = (191 + i * 19, 255 - i * 21)
            if mode != "L":
                shape += (len(mode),)
            path = target.parent / f"held-{seed}-{i}.png"
            Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8)).save(path)
            images.append(path.name)
        phrases = (f"Harbor sketch {seed} &amp; a café.", f"  Parcel {seed}\t with a handwritten tag.  ",
                   "<|endoftext|> hinge <|startoftext|> on dark wood.", "雪 on a bicycle rack")
        cases.append({"id": f"raw-{seed}", "images": images, "texts": phrases[:m]})
    for m in (1, 2, 4):
        for selected in (0, 1, 31, 76):
            seed = 186100 + m * 100 + selected
            rng = np.random.default_rng(seed)
            tokens = rng.integers(0, 49407, size=(m, 77), dtype=np.int64)
            positions = rng.integers(0, selected + 1, size=m)
            positions[0] = selected
            for row, position in enumerate(positions):
                tokens[row, position] = 49407
                if position < 76:
                    tokens[row, position + 1] = 49407
            cases.append({"id": f"dense-{m}-{selected}", "images": cases[0]["images"],
                          "tokens": tokens.tolist()})
    target.write_text(json.dumps(cases, indent=2) + "\n")


def judge(reference, output):
    """Grade all endpoints and both score orientations under the frozen tolerances."""
    result = {}
    for name, limits, ref, out in zip(ENDPOINTS, LIMITS, reference, output, strict=True):
        a, b = np.asarray(ref), np.asarray(out)
        if a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError(f"{name}: output shape or finite-value failure")
        delta = a - b
        relative_l2 = float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(a.ravel()), 1e-12))
        max_abs = float(np.max(np.abs(delta)))
        accepted = relative_l2 <= limits[0] and max_abs <= limits[1]
        entry = {"relative_l2": relative_l2, "max_abs": max_abs, "accepted": accepted}
        if name in ("logits", "transpose"):
            gap = a[:, :, None] - a[:, None, :]
            proposed = b[:, :, None] - b[:, None, :]
            violations = int(np.count_nonzero((gap > RANK_GAP) & (proposed <= 0)))
            entry.update(rank_violations=violations, accepted=accepted and not violations)
        result[name] = entry
    return result


def launchers(args, cases_path):
    """Bind the original CPU/CUDA interpreters and the detached bundle interpreter."""
    commands = {}
    for mode in PRIMARY + CONTROLS:
        if mode == "torch_cpu":
            python, bundle = args.torch_cpu, args.subject
        elif mode == "torch_cuda":
            python, bundle = args.torch_cuda, args.subject
        elif mode == "lwave_cpu":
            python, bundle = sys.executable, args.lwave_cpu
        else:
            python, bundle = sys.executable, args.lwave_cuda
        commands[mode] = [python, "-B", __file__, "--worker", mode, args.subject, bundle, cases_path]
    return commands


def ask(process, index):
    print(index, file=process.stdin, flush=True)
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"worker stopped: {process.args}")
    return json.loads(line)


def compare(args):
    """Record accepted qualification, warm samples and isolated first-result samples."""
    args.output.mkdir()
    cases_path = args.output / "panel.json"
    record_panel(args.cases, cases_path)
    cases = json.loads(cases_path.read_text())
    commands = launchers(args, cases_path)
    accepted = {mode: True for mode in PRIMARY + CONTROLS}
    modes = PRIMARY + CONTROLS
    references = [{} for _ in cases]
    warm = {(index, rep): {"id": cases[index]["id"], "round": rep, "order": []}
            for index in range(3) for rep in range(args.reps)}
    with (args.output / "stages.jsonl").open("x") as progress:
        # Keep a single model resident on the host. Alternate blocks in
        # reverse order to reduce drift while preserving loaded-model timing.
        midpoint = (args.reps + 1) // 2
        sweeps = ((modes, range(midpoint)), (modes[::-1], range(midpoint, args.reps)))
        for sweep, (order, repetitions) in enumerate(sweeps):
            if not repetitions:
                continue
            for mode in order:
                with ExitStack() as stack:
                    process = stack.enter_context(subprocess.Popen(
                        commands[mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    ))
                    stack.callback(process.terminate)
                    if process.stdout.readline().strip() != "ready":
                        raise RuntimeError(f"{mode} did not initialize")
                    print(json.dumps({"arm": mode, "sweep": sweep, "event": "loaded"}),
                          file=progress, flush=True)
                    if sweep == 0:
                        for index in range(len(cases)):
                            references[index][mode] = ask(process, index)["outputs"]
                            print(json.dumps({"arm": mode, "case": cases[index]["id"],
                                              "event": "evaluated"}), file=progress, flush=True)
                    for index in range(3):
                        for _ in range(2):
                            ask(process, index)
                        for rep in repetitions:
                            record = warm[index, rep]
                            timing = {"elapsed_ns": ask(process, index)["elapsed_ns"]}
                            record["order"].append(mode)
                            record[mode] = timing
                            print(json.dumps({"arm": mode, "case": cases[index]["id"], "round": rep,
                                              **timing}), file=progress, flush=True)
    qualification = []
    for case, outputs in zip(cases, references, strict=True):
        row = {"id": case["id"], "arms": {}}
        for mode in PRIMARY[1:] + CONTROLS:
            comparisons = ("torch_cpu", "torch_cuda") if mode.startswith("lwave_cuda") else ("torch_cpu",)
            row["arms"][mode] = {ref: judge(outputs[ref], outputs[mode]) for ref in comparisons}
            accepted[mode] &= all(x["accepted"] for endpoint in row["arms"][mode].values()
                                  for x in endpoint.values())
        qualification.append(row)
    (args.output / "qualification.json").write_text(json.dumps({
        "limits": dict(zip(ENDPOINTS, LIMITS, strict=True)), "rank_gap": RANK_GAP,
        "accepted": accepted, "cases": qualification,
    }, indent=2) + "\n")
    with (args.output / "warm.jsonl").open("x") as tape:
        for record in warm.values():
            print(json.dumps(record), file=tape)
    if not all(accepted[mode] for mode in PRIMARY):
        raise ValueError("one or more primary execution paths failed numerical qualification")
    with (args.output / "cold.jsonl").open("x") as tape:
        for rep in range(args.cold_reps):
            index = rep % 3
            rotation = rep % len(PRIMARY)
            order = PRIMARY[rotation:] + PRIMARY[:rotation]
            record = {"id": cases[index]["id"], "round": rep, "order": order}
            for mode in order:
                start = perf_counter_ns()
                subprocess.check_output(commands[mode] + ["--once", str(index)])
                record[mode] = {"elapsed_ns": perf_counter_ns() - start}
            print(json.dumps(record), file=tape, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode")
        for name in ("subject", "bundle", "cases"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--once", type=int)
        worker(parser.parse_args(sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("torch_cpu", "torch_cuda", "subject", "lwave_cpu", "lwave_cuda", "cases", "output"):
            parser.add_argument(name, type=lambda p: Path(p).absolute())
        parser.add_argument("--reps", type=int, default=12)
        parser.add_argument("--cold-reps", type=int, default=6)
        compare(parser.parse_args())
