"""Launch YR's local interactive frozen-model test system (stdlib HTTP server)."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
from urllib.parse import urlparse
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidetect.eval.test_system import CONDITIONS, analyze, decode_image, thumbnail, transform, validate_rows

DEFAULT_MODEL = ROOT / "artifacts/models/clipdino_mean_latefusion_v1.npz"
VERSION = "wildfake-clipdino-mean-latefusion-v1"
STATIC = ROOT / "web/test-system"


class Lab:
    def __init__(self, model=DEFAULT_MODEL, output=None, device="cpu", allow_download=False, detector=None):
        from aidetect.inference import load_model_bundle
        self.model = Path(model)
        self.bundle = load_model_bundle(self.model)
        self.version = str(self.bundle["model_version"].reshape(()))
        if self.version != VERSION:
            raise ValueError(f"Unsupported model version: {self.version}")
        self.threshold = float(self.bundle["threshold"])
        self.output = Path(output or ROOT / "experiments/runs/test-system")
        self.device, self.allow_download = device, allow_download
        self.detector = detector
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.jobs, self.lock = {}, threading.Lock()
        self.token = secrets.token_urlsafe(32)
        self.references = {}
        for expected_file in ("expected_real.json", "expected_ai.json"):
            fixture_dir = ROOT / "tests/fixtures"
            expected = json.loads((fixture_dir / expected_file).read_text(encoding="utf-8"))
            digest = hashlib.sha256((fixture_dir / expected["sample"]).read_bytes()).hexdigest()
            self.references[digest] = expected

    def status(self):
        dependencies = {m: importlib.util.find_spec(m) is not None for m in ("numpy", "PIL", "torch", "transformers")}
        weights = {}
        try:
            from huggingface_hub import try_to_load_from_cache
            for repo in ("openai/clip-vit-base-patch32", "facebook/dinov2-small"):
                weights[repo] = any(isinstance(try_to_load_from_cache(repo, name), str)
                                    for name in ("model.safetensors", "pytorch_model.bin"))
        except ImportError:
            weights = {"openai/clip-vit-base-patch32": False, "facebook/dinov2-small": False}
        return {"model_version": self.version, "threshold": self.threshold,
                "model_sha256": hashlib.sha256(self.model.read_bytes()).hexdigest(),
                "dependencies": dependencies, "cached_weights": weights,
                "allow_download": self.allow_download, "device": self.device,
                "cache_directory": os.environ.get("HF_HOME", "Hugging Face default"),
                "conditions": CONDITIONS, "token": self.token,
                "output_directory": str(self.output),
                "note": "缓存检查仅检查权重文件；真实加载成功后才确认推理可用。"}

    def submit(self, payload):
        images = payload.get("images")
        conditions = payload.get("conditions", ["clean"])
        if not isinstance(images, list) or not 1 <= len(images) <= 100:
            raise ValueError("每次实验需要 1–100 张图片")
        if not isinstance(conditions, list) or not conditions or any(c not in CONDITIONS for c in conditions):
            raise ValueError("请指定有效的退化条件")
        conditions = list(dict.fromkeys(["clean"] + conditions))
        seed = int(payload.get("seed", 0))
        if not 0 <= seed <= 2**32-1:
            raise ValueError("随机种子必须在 0 到 2^32−1 之间")
        decoded, identities = [], set()
        for item in images:
            image, raw = decode_image(item["data"])
            identity = hashlib.sha256(raw).hexdigest()
            if identity in identities:
                raise ValueError("检测到完全重复图片；请去重后重试")
            identities.add(identity)
            metadata = validate_rows([{"sample_id": identity, "filename": item.get("name", "image"),
                "model_score": 0, "label": item.get("label"), "group": item.get("group"),
                "split": item.get("split", "test"), "model_version": self.version}])[0]
            decoded.append((metadata, raw))
        with self.lock:
            if any(j["status"] in {"queued", "running", "cancelling"} for j in self.jobs.values()):
                raise ValueError("已有实验运行中，请等待完成或取消后重试")
            while len(self.jobs) >= 10:
                del self.jobs[next(iter(self.jobs))]
            job_id = uuid.uuid4().hex[:12]
            job = {"id": job_id, "status": "queued", "done": 0,
                   "total": len(images)*len(conditions), "rows": [], "errors": [],
                   "created_at": datetime.now(timezone.utc).isoformat(),
                   "model_version": self.version, "threshold": self.threshold,
                   "seed": seed, "conditions": conditions,
                   "model_sha256": hashlib.sha256(self.model.read_bytes()).hexdigest(),
                   "source": "live", "cancel": False,
                   "reference_checks": [],
                   "inputs": [item[0] for item in decoded],
                   "device": self.device, "allow_download": self.allow_download,
                   "score_semantics": "uncalibrated model_score; strict score > threshold",
                   "transform_protocol": "native RGB corruption; save lossless PNG; FrozenDetector branch preprocessing; PCG64 seeded noise"}
            from importlib.metadata import version, PackageNotFoundError
            job["packages"] = {"python": sys.version.split()[0]}
            for package in ("numpy", "pillow", "torch", "transformers", "huggingface-hub"):
                try:
                    job["packages"][package] = version(package)
                except PackageNotFoundError:
                    job["packages"][package] = None
            self.jobs[job_id] = job
        self.executor.submit(self.run, job_id, decoded)
        return {"id": job_id}

    def snapshot(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise ValueError("实验不存在或已离开内存历史，请导入已导出的 JSON")
            return json.loads(json.dumps(self.jobs[job_id]))

    def run(self, job_id, images):
        job = self.jobs[job_id]
        start = time.monotonic()
        directory = self.output / job_id
        try:
            directory.mkdir(parents=True, exist_ok=False)
            with self.lock:
                job["status"] = "running"
            if self.detector is None:
                from aidetect.model_runner import FrozenDetector
                self.detector = FrozenDetector(self.bundle, device=self.device, allow_download=self.allow_download)
            # Fail once on missing weights instead of repeating for every sample.
            if hasattr(self.detector, "_load_models"):
                self.detector._load_models()
            for metadata, raw in images:
                image, _ = decode_image(base64.b64encode(raw).decode())
                # Preserve exact input bytes and a lossless transform for reproducibility.
                (directory / (metadata["sample_id"] + ".input")).write_bytes(raw)
                for condition in job["conditions"]:
                    if job["cancel"]:
                        break
                    sample_start = time.monotonic()
                    path = directory / f"{metadata['sample_id']}_{condition}.png"
                    try:
                        transformed = transform(image, condition, job["seed"])
                        transformed.save(path)
                        prediction = self.detector.predict(path)
                        checked = validate_rows([{**metadata, "condition": condition,
                                                  "model_score": prediction["model_score"]}])[0]
                        row = {**checked, **prediction, "elapsed_ms": round((time.monotonic()-sample_start)*1000),
                               "width": image.width, "height": image.height}
                        if condition == "clean" and metadata["sample_id"] in self.references:
                            expected = self.references[metadata["sample_id"]]
                            delta = abs(prediction["model_score"] - expected["model_score"])
                            reference = {"filename": metadata["filename"], "expected_score": expected["model_score"],
                                         "observed_score": prediction["model_score"], "absolute_error": delta,
                                         "tolerance": expected["absolute_tolerance"],
                                         "label_match": prediction["prediction"] == expected["expected_label"],
                                         "score_match": delta <= expected["absolute_tolerance"]}
                            row["reference_check"] = reference
                            with self.lock:
                                job["reference_checks"].append(reference)
                        with self.lock:
                            job["rows"].append(row)
                    except Exception as exc:
                        with self.lock:
                            job["errors"].append({"filename": metadata["filename"], "condition": condition, "error": str(exc)})
                    finally:
                        with self.lock:
                            job["done"] += 1
                if job["cancel"]:
                    break
            with self.lock:
                job["status"] = "cancelled" if job["cancel"] else ("partial" if job["errors"] else "completed")
        except Exception as exc:
            # A partially loaded backbone must not survive a failed loading attempt.
            self.detector = None
            with self.lock:
                job["status"] = "failed"
                job["errors"].append({"error": str(exc), "hint": "请检查 requirements.txt、CLIP/DINO 本地权重。仅启动时 --allow-download 才允许下载。"})
        finally:
            with self.lock:
                job["elapsed_seconds"] = round(time.monotonic()-start, 2)
            try:
                (directory / "results.json").write_text(json.dumps(self.snapshot(job_id), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            except OSError as exc:
                with self.lock:
                    job["errors"].append({"error": f"保存结果失败: {exc}"})
                    if job["status"] == "completed":
                        job["status"] = "partial"


def handler_for(lab):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Do not print uploaded data or local image names.
            if args and len(args) > 1 and str(args[1]) not in {"200", "202"}:
                super().log_message(fmt, *args)

        def send(self, value, code=200, mime="application/json; charset=utf-8", download=None):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if mime.startswith("application/json") else value
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def safe_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.safe_host():
                return self.send({"error": "仅允许本机访问"}, 403)
            path = urlparse(self.path).path
            try:
                if path == "/api/status":
                    return self.send(lab.status())
                if path == "/api/fixtures":
                    files = [("real_imagenet_sample.png", "real"), ("ai_biggan_sample.jpg", "ai")]
                    return self.send({"images": [{"name": name, "label": label, "group": "reference-fixture",
                        "data": base64.b64encode((ROOT / "tests/fixtures" / name).read_bytes()).decode()} for name, label in files]})
                if path.startswith("/api/jobs/"):
                    return self.send(lab.snapshot(path.rsplit("/", 1)[-1]))
                match = re.fullmatch(r"/api/exports/([a-f0-9]{12})/([a-zA-Z0-9_.-]{1,80})", path)
                if match and ".." not in match[2]:
                    export_path = lab.output / "exports" / match[1] / match[2]
                    return self.send(export_path.read_bytes(), mime="application/octet-stream", download=match[2])
                files = {"/": ("index.html", "text/html; charset=utf-8"),
                         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                         "/style.css": ("style.css", "text/css; charset=utf-8")}
                if path in files:
                    name, mime = files[path]
                    return self.send((STATIC / name).read_bytes(), mime=mime)
                return self.send({"error": "Not found"}, 404)
            except (ValueError, OSError) as exc:
                return self.send({"error": str(exc)}, 400)

        def do_POST(self):
            origin = self.headers.get("Origin")
            allowed = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if not self.safe_host() or (origin and origin not in allowed) or not secrets.compare_digest(self.headers.get("X-Lab-Token", ""), lab.token):
                return self.send({"error": "请求来源无效，请刷新本机页面"}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64*1024*1024:
                    return self.send({"error": "请求必须小于 64 MB"}, 413)
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求必须为 JSON 对象")
                if self.path == "/api/jobs":
                    return self.send(lab.submit(data), 202)
                if self.path == "/api/analyze":
                    return self.send(analyze(data["rows"], data.get("threshold", lab.threshold),
                        condition=data.get("condition", "clean"), split=data.get("split", "test"), group=data.get("group")))
                if self.path == "/api/export":
                    name, content = data.get("name", ""), data.get("content")
                    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", name) or ".." in name or not name.endswith((".csv", ".json", ".md")):
                        raise ValueError("导出文件名无效")
                    if not isinstance(content, str) or len(content) > 32*1024*1024:
                        raise ValueError("导出内容无效或超过大小限制")
                    export_id = uuid.uuid4().hex[:12]
                    destination = lab.output / "exports" / export_id / name
                    destination.parent.mkdir(parents=True, exist_ok=False)
                    destination.write_text(content, encoding="utf-8")
                    return self.send({"path": str(destination), "url": f"/api/exports/{export_id}/{name}"})
                if self.path == "/api/preview":
                    image, _ = decode_image(data["data"])
                    return self.send({"preview": thumbnail(transform(image, data.get("condition", "clean"), int(data.get("seed", 0))))})
                if self.path == "/api/cancel":
                    with lab.lock:
                        job = lab.jobs[data["id"]]
                        if job["status"] in {"queued", "running"}:
                            job["cancel"], job["status"] = True, "cancelling"
                    return self.send({"ok": True})
                return self.send({"error": "Not found"}, 404)
            except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
                return self.send({"error": str(exc)}, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Optional Hugging Face home directory (including its hub subdirectory)")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--allow-download", action="store_true", help="Explicitly allow Hugging Face backbone downloads")
    args = parser.parse_args()
    if args.cache_dir:
        os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    lab = Lab(args.model, args.output, args.device, args.allow_download)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(lab))
    server.timeout = 1
    print(f"YR Detection Lab: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"Results: {lab.output}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in lab.jobs.values():
            job["cancel"] = True
        server.server_close()
        lab.executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
