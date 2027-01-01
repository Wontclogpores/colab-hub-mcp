"""Wave 2 Recipe (Zone 1): GPU Media Restoration & Upscaling (Real-ESRGAN, CodeFormer via spandrel, Practical-RIFE / ffmpeg)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv, run_worker_subprocess

RECIPE_META = {
    "name": "media_restore_upscale",
    "zone": "media",
    "wave": 2,
    "default_gpu_profile": "l4",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm")

WEIGHT_URLS: Dict[str, str] = {
    "RealESRGAN_x2plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "codeformer.pth": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    "rife_flownet.pkl": "https://huggingface.co/AlexWortega/RIFE/resolve/main/flownet.pkl",
}


def normalize_restore_params(params: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(params.get("mode") or "upscale").lower().strip()
    if mode not in ("upscale", "face_restore", "interpolate"):
        raise ValueError(
            f"Mode tidak valid: '{mode}'. Gunakan 'upscale', 'face_restore', atau 'interpolate'."
        )
    raw_scale = int(params.get("scale") or 2)
    scale = 4 if raw_scale >= 4 else 2
    fidelity = max(0.0, min(1.0, float(params.get("fidelity", 0.7))))
    tile_size = max(128, min(2048, int(params.get("tile_size") or 512)))
    raw_fps = int(params.get("fps_multiplier") or 2)
    fps_multiplier = 4 if raw_fps >= 4 else 2
    return {
        "mode": mode,
        "scale": scale,
        "fidelity": fidelity,
        "tile_size": tile_size,
        "fps_multiplier": fps_multiplier,
    }


_WORKER_SCRIPT = r'''
import inspect
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
import reporting

mode = cfg["mode"]
scale = int(cfg["scale"])
fidelity = float(cfg["fidelity"])
tile_size = int(cfg["tile_size"])
fps_mult = int(cfg["fps_multiplier"])
weights_dir = Path(cfg["weights_dir"])
weights_dir.mkdir(parents=True, exist_ok=True)
output_dir = Path(cfg["output_dir"])
src_path = Path(cfg["input_path"])
is_video = bool(cfg["is_video"])
weight_urls = cfg["weight_urls"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_weight(filename: str) -> Path:
    dst = weights_dir / filename
    if not dst.exists():
        urllib.request.urlretrieve(weight_urls[filename], dst)
    return dst


def load_spandrel_model(weight_file: str, register_extra: bool = False):
    import spandrel
    if register_extra:
        import spandrel_extra_arches
        spandrel.MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)
    model = spandrel.ModelLoader(device=device).load_from_file(ensure_weight(weight_file))
    model.eval()
    return model


def infer_tiled_rgb(model, img_rgb: np.ndarray, out_scale: int, tile: int) -> np.ndarray:
    h, w, _ = img_rgb.shape
    out = np.zeros((h * out_scale, w * out_scale, 3), dtype=np.float32)
    weight_map = np.zeros((h * out_scale, w * out_scale, 1), dtype=np.float32)
    overlap = 16
    pad_mult = 4  # Prevents RealESRGAN_x2plus pixel_unshuffle crashes on odd tile/image dimensions

    for y in range(0, h, max(1, tile - overlap)):
        for x in range(0, w, max(1, tile - overlap)):
            y2 = min(h, y + tile)
            x2 = min(w, x + tile)
            patch = img_rgb[y:y2, x:x2].astype(np.float32) / 255.0
            ph, pw, _ = patch.shape
            pad_h = (pad_mult - (ph % pad_mult)) % pad_mult
            pad_w = (pad_mult - (pw % pad_mult)) % pad_mult
            if pad_h or pad_w:
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(tensor).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            pred = pred[: ph * out_scale, : pw * out_scale, :]
            oy, oy2 = y * out_scale, y2 * out_scale
            ox, ox2 = x * out_scale, x2 * out_scale
            out[oy:oy2, ox:ox2] += pred
            weight_map[oy:oy2, ox:ox2] += 1.0

    merged = (out / np.maximum(weight_map, 1.0) * 255.0).clip(0, 255).astype(np.uint8)
    return merged


def run_codeformer(cf_model, tensor: torch.Tensor, w_fidelity: float) -> torch.Tensor:
    """Invoke spandrel CodeFormer respecting fidelity w without breaking ImageModelDescriptor.__call__."""
    inner = getattr(cf_model, "model", None)
    if inner is not None and hasattr(inner, "forward"):
        sig = inspect.signature(inner.forward)
        if "w" in sig.parameters:
            out = inner(tensor, w=w_fidelity)
            return out[0] if isinstance(out, tuple) else out
    return cf_model(tensor)


def probe_video_meta(video_path: Path):
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate,width,height", "-of", "json", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    stream = (json.loads(probe.stdout).get("streams") or [{}])[0]
    w, h = int(stream.get("width", 0)), int(stream.get("height", 0))
    fps_str = str(stream.get("r_frame_rate", "30/1"))
    num, den = (fps_str.split("/") + ["1"])[:2]
    src_fps = float(num) / max(1.0, float(den))
    return w, h, src_fps


def make_before_after(before_rgb: np.ndarray, after_rgb: np.ndarray, title: str):
    b_img = Image.fromarray(before_rgb)
    a_img = Image.fromarray(after_rgb)
    target_h = min(720, max(b_img.height, a_img.height, 256))
    b_w = max(128, int(b_img.width * (target_h / max(1, b_img.height))))
    a_w = max(128, int(a_img.width * (target_h / max(1, a_img.height))))
    b_res = b_img.resize((b_w, target_h))
    a_res = a_img.resize((a_w, target_h))
    pad = 40
    canvas = Image.new("RGB", (b_w + a_w + 16, target_h + pad), (20, 20, 24))
    canvas.paste(b_res, (0, pad))
    canvas.paste(a_res, (b_w + 16, pad))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), f"BEFORE ({b_img.width}x{b_img.height})", fill=(220, 220, 220))
    draw.text((b_w + 28, 12), f"AFTER ({a_img.width}x{a_img.height}) — {title}", fill=(120, 240, 170))
    reporting.save_preview_chart(canvas, output_dir, filename="preview_chart.png")


backend_used = ""
in_size = [0, 0]
out_size = [0, 0]

if mode == "upscale":
    w_name = "RealESRGAN_x4plus.pth" if scale == 4 else "RealESRGAN_x2plus.pth"
    model = load_spandrel_model(w_name, register_extra=False)
    backend_used = f"spandrel:{w_name.replace('.pth', '')}"

    if not is_video:
        img = np.array(Image.open(src_path).convert("RGB"))
        in_size = [int(img.shape[1]), int(img.shape[0])]
        restored = infer_tiled_rgb(model, img, scale, tile_size)
        out_size = [int(restored.shape[1]), int(restored.shape[0])]
        out_file = output_dir / f"{src_path.stem}_restored.png"
        Image.fromarray(restored).save(out_file)
        if cfg.get("make_preview"):
            make_before_after(img, restored, f"Real-ESRGAN {scale}x")
    else:
        _, _, src_fps = probe_video_meta(src_path)
        with tempfile.TemporaryDirectory() as ftd:
            frames_in = Path(ftd) / "frames_in"
            frames_out = Path(ftd) / "frames_out"
            frames_in.mkdir()
            frames_out.mkdir()
            subprocess.run(["ffmpeg", "-y", "-i", str(src_path), str(frames_in / "f_%06d.png")], check=True)
            frame_files = sorted(frames_in.glob("*.png"))
            first_before, first_after = None, None
            for fp in frame_files:
                rgb = np.array(Image.open(fp).convert("RGB"))
                res = infer_tiled_rgb(model, rgb, scale, tile_size)
                Image.fromarray(res).save(frames_out / fp.name)
                if first_before is None:
                    first_before, first_after = rgb, res
                    in_size = [int(rgb.shape[1]), int(rgb.shape[0])]
                    out_size = [int(res.shape[1]), int(res.shape[0])]
            out_vid = output_dir / f"{src_path.stem}_restored.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", f"{src_fps:.6f}", "-i", str(frames_out / "f_%06d.png"),
                    "-i", str(src_path),
                    "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    str(out_vid),
                ],
                check=True,
            )
            if first_before is not None and first_after is not None and cfg.get("make_preview"):
                make_before_after(first_before, first_after, f"Video Real-ESRGAN {scale}x")

elif mode == "face_restore":
    cf_model = load_spandrel_model("codeformer.pth", register_extra=True)
    backend_used = f"spandrel-extra:CodeFormer(w={fidelity})"
    img = np.array(Image.open(src_path).convert("RGB"))
    in_size = [int(img.shape[1]), int(img.shape[0])]

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 4)

    restored = img.copy()
    if len(faces) == 0:
        crop = cv2.resize(img, (512, 512))
        t = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = run_codeformer(cf_model, t, fidelity).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
        restored = cv2.resize((pred * 255.0).astype(np.uint8), (img.shape[1], img.shape[0]))
    else:
        for (x, y, w, h) in faces:
            pad_px = int(max(w, h) * 0.25)
            x1, y1 = max(0, x - pad_px), max(0, y - pad_px)
            x2, y2 = min(img.shape[1], x + w + pad_px), min(img.shape[0], y + h + pad_px)
            crop = cv2.resize(img[y1:y2, x1:x2], (512, 512))
            t = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = run_codeformer(cf_model, t, fidelity).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            restored[y1:y2, x1:x2] = cv2.resize((pred * 255.0).astype(np.uint8), (x2 - x1, y2 - y1))

    out_size = [int(restored.shape[1]), int(restored.shape[0])]
    Image.fromarray(restored).save(output_dir / f"{src_path.stem}_restored.png")
    if cfg.get("make_preview"):
        make_before_after(img, restored, f"CodeFormer w={fidelity}")

elif mode == "interpolate":
    w, h, src_fps = probe_video_meta(src_path)
    in_size = [w, h]
    out_size = [w, h]
    target_fps = min(120, int(round(src_fps * fps_mult)))
    out_vid = output_dir / f"{src_path.stem}_interp_{target_fps}fps.mp4"

    # Use Practical-RIFE CLI if present in cached weights_dir on CUDA, else ffmpeg optical-flow minterpolate
    rife_repo = weights_dir / "Practical-RIFE"
    used_rife = False
    if torch.cuda.is_available() and (rife_repo / "inference_video.py").exists():
        try:
            exp_val = 2 if fps_mult >= 4 else 1
            subprocess.run(
                [sys.executable, str(rife_repo / "inference_video.py"), f"--exp={exp_val}", f"--video={src_path}", f"--output={out_vid}"],
                cwd=str(rife_repo),
                check=True,
            )
            used_rife = out_vid.exists()
            if used_rife:
                backend_used = f"practical-rife-cuda({fps_mult}x)"
        except Exception:
            used_rife = False

    if not used_rife:
        backend_used = f"ffmpeg-minterpolate({target_fps}fps)"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src_path),
                "-filter:v", f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy",
                str(out_vid),
            ],
            check=True,
        )

    if cfg.get("make_preview"):
        with tempfile.TemporaryDirectory() as ptd:
            b_png = Path(ptd) / "before.png"
            a_png = Path(ptd) / "after.png"
            subprocess.run(["ffmpeg", "-y", "-i", str(src_path), "-vframes", "1", str(b_png)], check=False)
            subprocess.run(["ffmpeg", "-y", "-i", str(out_vid), "-vframes", "1", str(a_png)], check=False)
            if b_png.exists() and a_png.exists():
                make_before_after(
                    np.array(Image.open(b_png).convert("RGB")),
                    np.array(Image.open(a_png).convert("RGB")),
                    f"Interpolate {fps_mult}x ({target_fps}fps)",
                )

Path(cfg["result_json"]).write_text(
    json.dumps({"backend": backend_used, "in_size": in_size, "out_size": out_size}),
    encoding="utf-8",
)
'''


def run(ctx: Any) -> None:
    cfg = normalize_restore_params(ctx.params)
    mode = cfg["mode"]

    media_files = sorted(
        p for p in ctx.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (IMAGE_EXTS + VIDEO_EXTS)
    )
    if not media_files:
        raise FileNotFoundError(
            "Tidak ada file gambar/video (.png/.jpg/.webp/.mp4/.mkv) ditemukan pada drive_input."
        )

    if mode == "interpolate":
        media_files = [p for p in media_files if p.suffix.lower() in VIDEO_EXTS]
        if not media_files:
            raise ValueError("Mode 'interpolate' memerlukan file video (.mp4/.mkv/.mov/.webm).")

    weights_dir = ctx.cache_dir / "restore_weights"
    if ctx.cache_hf_to_drive and ctx.drive_io:
        ctx.report_progress(10, "Menyinkronkan cache bobot restorasi (Real-ESRGAN/CodeFormer/RIFE) dari Drive...")
        ctx.drive_io.sync_cache_bundle("media_restore_weights", weights_dir)

    ctx.report_progress(20, f"Menyiapkan environment uv spandrel untuk mode '{mode}'...")
    constraints = Path("/tmp/colab_hub/recipes/constraints/media_restore_upscale.txt")
    pkgs = ["pillow", "opencv-python-headless", "numpy", "spandrel", "huggingface-hub"]
    if mode == "face_restore":
        pkgs.append("spandrel-extra-arches")
    py_bin = ensure_recipe_venv(
        "media_restore_upscale",
        packages=pkgs,
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    completed = set(ctx.checkpoint.get("completed_files") or [])
    processed_meta: List[Dict[str, Any]] = []
    preview_made = False

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        worker_py = tdir / "restore_worker.py"
        worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")

        for idx, src in enumerate(media_files):
            if src.name in completed:
                continue
            pct = 25 + int((idx / max(1, len(media_files))) * 60)
            ctx.report_progress(pct, f"Memproses ({mode}) {src.name} ({idx + 1}/{len(media_files)})...")
            res_json = tdir / f"res_{idx}.json"
            cfg_json = tdir / f"cfg_{idx}.json"
            cfg_json.write_text(
                json.dumps(
                    {
                        **cfg,
                        "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
                        "weights_dir": str(weights_dir),
                        "output_dir": str(ctx.output_dir),
                        "input_path": str(src),
                        "is_video": src.suffix.lower() in VIDEO_EXTS,
                        "weight_urls": WEIGHT_URLS,
                        "make_preview": not preview_made,
                        "result_json": str(res_json),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            run_worker_subprocess(
                [str(py_bin), str(worker_py), str(cfg_json)],
                label="media_restore_upscale worker",
                stderr_tail_lines=40,
            )
            preview_made = True
            info = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}
            processed_meta.append({"file": src.name, **info})
            completed.add(src.name)
            ctx.save_checkpoint({"completed_files": sorted(completed)})

    if ctx.cache_hf_to_drive and ctx.drive_io and weights_dir.exists() and any(weights_dir.iterdir()):
        ctx.report_progress(88, "Menyimpan cache bobot restorasi atomik ke Google Drive...")
        ctx.drive_io.upload_cache_bundle_atomic("media_restore_weights", weights_dir)

    highlights = [
        f"Processed {len(processed_meta)} media file(s) in `{mode}` mode (scale={cfg['scale']}x).",
    ]
    for item in processed_meta[:10]:
        highlights.append(
            f"`{item['file']}` -> backend `{item.get('backend', mode)}` ({item.get('in_size')} -> {item.get('out_size')})."
        )

    write_summary_markdown(
        ctx.output_dir,
        title=f"Media Restore & Upscale Summary ({mode})",
        metadata={**cfg, "processed_files": len(processed_meta)},
        highlights=highlights,
    )
    ctx.report_progress(92, "Restorasi media selesai.")
