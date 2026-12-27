"""RunPod Serverless Worker: WeVisOne-VL-4B (vLLM) + Qwen3-VL-Embedding-2B (BF16) for Retail Shelf Auditing."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import os
import re
import shutil
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import runpod
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from qwen_vl_utils.vision_process import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLModel
from vllm import LLM, SamplingParams

VOLUME_ROOT = Path("/runpod-volume")
HF_CACHE_HUB = VOLUME_ROOT / "huggingface-cache" / "hub"
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", str(VOLUME_ROOT / "models")))
LOCAL_TMP_MODELS = Path("/tmp/models")
WEVIS_REPO = os.environ.get("WEVIS_MODEL_ID", "tencent/WeVisOne-VL-4B")
EMBED_REPO = os.environ.get("EMBED_MODEL_ID", "Qwen/Qwen3-VL-Embedding-2B")
EMBED_LORA_URL = os.environ.get(
    "EMBED_LORA_URL",
    "https://github.com/tanphan07/retail-shelf-runpod/releases/download/lora-v2/best_lora.tar.gz",
).strip()
EMBED_LORA_NAME = os.environ.get("EMBED_LORA_NAME", "qwen3-emb-lora-v2").strip()
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", str(1280 * 1280)))
MIN_PIXELS = int(os.environ.get("MIN_PIXELS", str(16 * 32 * 32)))
EMB_MIN_PIXELS = 4 * 32 * 32
EMB_MAX_PIXELS = int(os.environ.get("EMB_MAX_PIXELS", str(384 * 384)))
EMB_BATCH_SIZE = int(os.environ.get("EMB_BATCH_SIZE", "8"))
EMB_DIM = 2048
EMB_INSTRUCTION = "Represent the user's input."
GPU_MEM_UTIL = float(os.environ.get("VLLM_GPU_MEM_UTIL", "0.60"))
MAX_MODEL_LEN = int(os.environ.get("VLLM_MAX_MODEL_LEN", "5120"))
ENFORCE_EAGER = os.environ.get("VLLM_ENFORCE_EAGER", "1").lower() in {"1", "true", "yes"}

REF_RE = re.compile(
    r"<ref>(.*?)</ref>\s*<box>(.*?)(?:</box>|<ref>|$)",
    re.DOTALL | re.IGNORECASE,
)

PROCESSOR = None
VLLM_ENGINE = None
EMB_PROC = None
EMB_MODEL = None
BOOT_ERROR: str | None = None
BOOT_INFO: dict[str, Any] = {}


def _find_hf_cached_snapshot(repo_id: str) -> str | None:
    """Resolve RunPod Cached Model path (/runpod-volume/huggingface-cache/hub/models--org--name)."""
    if "/" not in repo_id or not HF_CACHE_HUB.is_dir():
        return None
    org, name = repo_id.split("/", 1)
    model_dir = HF_CACHE_HUB / f"models--{org}--{name}"
    if not model_dir.is_dir():
        return None
    refs_main = model_dir / "refs" / "main"
    if refs_main.is_file():
        snap = model_dir / "snapshots" / refs_main.read_text().strip()
        if snap.is_dir():
            return str(snap)
    snaps = model_dir / "snapshots"
    if snaps.is_dir():
        dirs = [p for p in snaps.iterdir() if p.is_dir()]
        if dirs:
            return str(max(dirs, key=lambda p: p.stat().st_mtime))
    return None


def _volume_writable() -> bool:
    """True only when a writable Network Volume is mounted (not read-only RunPod Cached Model volume)."""
    if not VOLUME_ROOT.is_dir():
        return False
    try:
        MODEL_ROOT.mkdir(parents=True, exist_ok=True)
        probe = MODEL_ROOT / f".wprobe-{os.getpid()}"
        probe.write_text("ok")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _ensure_model(repo_id: str, folder_name: str, writable_vol: bool) -> tuple[str, str]:
    if cached := _find_hf_cached_snapshot(repo_id):
        print(f"[BOOT] Using RunPod Cached Model for {repo_id}: {cached}", flush=True)
        return cached, "runpod_cache"
    if not writable_vol:
        target = LOCAL_TMP_MODELS / folder_name
        marker = target / ".download_complete"
        if marker.is_file():
            return str(target), "local_tmp_cache"
        target.mkdir(parents=True, exist_ok=True)
        print(f"[BOOT] Fast-downloading {repo_id} -> {target} (hf_transfer) ...", flush=True)
        t = time.perf_counter()
        snapshot_download(repo_id=repo_id, local_dir=str(target))
        marker.write_text("ok\n")
        print(f"[BOOT] Downloaded {repo_id} in {time.perf_counter() - t:.1f}s", flush=True)
        return str(target), "hf_download"

    target = MODEL_ROOT / folder_name
    marker = target / ".download_complete"
    if marker.is_file():
        return str(target), "network_volume"
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    lock_dir = MODEL_ROOT / f".{folder_name}.lockdir"
    waited = 0
    while True:
        if marker.is_file():
            return str(target), "network_volume"
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            try:
                if time.time() - lock_dir.stat().st_mtime > 600:
                    lock_dir.rmdir()
                    continue
            except OSError:
                pass
            time.sleep(2.0)
            waited += 2
            if waited > 600:
                break
    try:
        if not marker.is_file():
            print(f"[BOOT] Caching {repo_id} -> {target} ...", flush=True)
            t = time.perf_counter()
            snapshot_download(repo_id=repo_id, local_dir=str(target))
            marker.write_text("ok\n")
            print(f"[BOOT] Cached {repo_id} in {time.perf_counter() - t:.1f}s", flush=True)
    finally:
        try:
            lock_dir.rmdir()
        except OSError:
            pass
    return str(target), "network_volume"


def _ensure_lora(url: str, folder_name: str, writable_vol: bool) -> str | None:
    if not url:
        return None
    base_root = MODEL_ROOT if writable_vol else LOCAL_TMP_MODELS
    target = base_root / folder_name
    marker = target / ".download_complete"

    def _find_adapter_dir() -> str:
        if (target / "adapter_config.json").is_file():
            return str(target)
        for p in target.rglob("adapter_config.json"):
            return str(p.parent)
        raise FileNotFoundError(f"adapter_config.json not found in {target}")

    if marker.is_file():
        return _find_adapter_dir()

    base_root.mkdir(parents=True, exist_ok=True)
    lock_dir = base_root / f".{folder_name}.lockdir"
    waited = 0
    while True:
        if marker.is_file():
            return _find_adapter_dir()
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            try:
                if time.time() - lock_dir.stat().st_mtime > 300:
                    lock_dir.rmdir()
                    continue
            except OSError:
                pass
            time.sleep(1.5)
            waited += 1.5
            if waited > 300:
                break
    try:
        if not marker.is_file():
            print(f"[BOOT] Downloading LoRA {folder_name} from {url} ...", flush=True)
            t = time.perf_counter()
            tmp_dir = base_root / f".{folder_name}.tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tgz = tmp_dir / "lora.tar.gz"
            req = urllib.request.Request(url, headers={"User-Agent": "RetailShelfWorker/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tgz, "wb") as f:
                shutil.copyfileobj(r, f)
            with tarfile.open(tgz, "r:gz") as tf:
                members = [m for m in tf.getmembers() if not m.name.startswith("/") and ".." not in Path(m.name).parts]
                tf.extractall(tmp_dir, members=members)
            tgz.unlink(missing_ok=True)
            if target.exists():
                shutil.rmtree(target)
            tmp_dir.rename(target)
            marker.write_text(f"{url}\n")
            print(f"[BOOT] Cached LoRA {folder_name} in {time.perf_counter() - t:.1f}s", flush=True)
    finally:
        try:
            lock_dir.rmdir()
        except OSError:
            pass
    return _find_adapter_dir()


def _load_or_build_merged_embedder_cpu(
    emb_path: str, lora_dir: str | None, writable_vol: bool
) -> tuple[Any, str, float]:
    """Load pre-merged embedder to CPU RAM (in parallel with vLLM boot) so moving to CUDA takes <0.5s."""
    if not lora_dir:
        full_emb = Qwen3VLForConditionalGeneration.from_pretrained(
            emb_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        emb = full_emb.model.eval()
        del full_emb
        return emb, "base", 0.0

    merged_name = f"Qwen3-VL-Embedding-2B-{EMBED_LORA_NAME}-merged"
    merged_dir = MODEL_ROOT / merged_name
    marker = merged_dir / ".merge_complete"

    def _load_cached() -> tuple[Any, str, float]:
        emb, info = Qwen3VLModel.from_pretrained(
            str(merged_dir),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            output_loading_info=True,
        )
        if info.get("missing_keys"):
            raise RuntimeError(f"Merged cache missing keys: {info['missing_keys'][:8]}")
        meta_delta = 0.0
        for line in marker.read_text().splitlines():
            if line.startswith("delta="):
                meta_delta = float(line.split("=", 1)[1])
        return emb.eval(), "merged_cache", meta_delta

    if writable_vol and marker.is_file():
        print(f"[BOOT] Parallel-loading pre-merged embedder from {merged_dir} -> CPU ...", flush=True)
        return _load_cached()

    lock_dir = MODEL_ROOT / f".{merged_name}.lockdir"
    have_lock = False
    if writable_vol:
        MODEL_ROOT.mkdir(parents=True, exist_ok=True)
        waited = 0.0
        while True:
            if marker.is_file():
                print(f"[BOOT] Parallel-loading pre-merged embedder (built by peer) from {merged_dir} ...", flush=True)
                return _load_cached()
            try:
                os.mkdir(lock_dir)
                have_lock = True
                break
            except FileExistsError:
                try:
                    if time.time() - lock_dir.stat().st_mtime > 300:
                        lock_dir.rmdir()
                        continue
                except OSError:
                    pass
                time.sleep(2.0)
                waited += 2.0
                if waited > 300:
                    break

    try:
        if writable_vol and marker.is_file():
            return _load_cached()

        from peft import PeftModel

        full_emb = Qwen3VLForConditionalGeneration.from_pretrained(
            emb_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        emb_base = full_emb.model
        del full_emb

        w_ref = emb_base.language_model.layers[0].self_attn.q_proj.weight.detach().float().clone()
        emb_base = PeftModel.from_pretrained(emb_base, lora_dir).merge_and_unload()
        lora_delta = float(
            (emb_base.language_model.layers[0].self_attn.q_proj.weight.detach().float() - w_ref).abs().max().item()
        )
        del w_ref
        if lora_delta <= 1e-6:
            raise RuntimeError(f"LoRA merge had zero effect (delta={lora_delta}) from {lora_dir}")
        print(f"[BOOT] Merged LoRA {EMBED_LORA_NAME} (max_delta={lora_delta:.5f})", flush=True)

        source = "fresh_merge"
        if writable_vol and have_lock and shutil.disk_usage(MODEL_ROOT).free >= 6 * 1024**3:
            t_save = time.perf_counter()
            tmp_dir = MODEL_ROOT / f".{merged_name}.tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            emb_base.save_pretrained(str(tmp_dir), safe_serialization=True, max_shard_size="2GB")
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            tmp_dir.rename(merged_dir)
            marker.write_text(f"url={EMBED_LORA_URL}\ndelta={lora_delta:.6f}\n")
            source = "fresh_merge_saved"
            print(f"[BOOT] Cached pre-merged embedder -> {merged_dir} in {time.perf_counter() - t_save:.1f}s", flush=True)

        return emb_base.eval(), source, lora_delta
    finally:
        if have_lock:
            try:
                lock_dir.rmdir()
            except OSError:
                pass


def _prepare_embedder_bg(writable_vol: bool) -> tuple[Any, Any, str, str, float, str | None, float]:
    """Download + load Qwen3-VL-Embedding-2B (+ LoRA merge) on CPU while vLLM initializes on GPU."""
    t_bg = time.perf_counter()
    emb_path, emb_fetch = _ensure_model(EMBED_REPO, "Qwen3-VL-Embedding-2B", writable_vol)
    lora_dir = _ensure_lora(EMBED_LORA_URL, EMBED_LORA_NAME, writable_vol)
    print(f"[BOOT] [BG] Loading Qwen3-VL-Embedding-2B from: {emb_path} (lora={lora_dir})", flush=True)
    proc = AutoProcessor.from_pretrained(emb_path, padding_side="right")
    model_cpu, embed_source, lora_delta = _load_or_build_merged_embedder_cpu(emb_path, lora_dir, writable_vol)
    bg_s = round(time.perf_counter() - t_bg, 2)
    print(f"[BOOT] [BG] Embedder ready on CPU ({emb_fetch}/{embed_source}) in {bg_s}s", flush=True)
    return proc, model_cpu, emb_fetch, embed_source, lora_delta, lora_dir, bg_s


def init_models() -> None:
    """Initialize vLLM and Qwen3-VL-Embedding-2B in parallel strictly inside __main__."""
    global PROCESSOR, VLLM_ENGINE, EMB_PROC, EMB_MODEL, BOOT_ERROR, BOOT_INFO
    try:
        t_all = time.perf_counter()
        writable_vol = _volume_writable()
        print(f"[BOOT] Starting parallel init (writable_vol={writable_vol}, max_model_len={MAX_MODEL_LEN})", flush=True)

        with ThreadPoolExecutor(max_workers=1) as pool:
            emb_future = pool.submit(_prepare_embedder_bg, writable_vol)

            t_dl = time.perf_counter()
            wevis_path, wevis_source = _ensure_model(WEVIS_REPO, "WeVisOne-VL-4B", writable_vol)
            wevis_dl_s = round(time.perf_counter() - t_dl, 2)

            print(f"[BOOT] Loading WeVisOne-VL vLLM from: {wevis_path} (gpu_mem={GPU_MEM_UTIL})", flush=True)
            t0 = time.perf_counter()
            PROCESSOR = AutoProcessor.from_pretrained(
                wevis_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, trust_remote_code=True
            )
            VLLM_ENGINE = LLM(
                model=wevis_path,
                tokenizer=wevis_path,
                dtype="bfloat16",
                gpu_memory_utilization=GPU_MEM_UTIL,
                max_model_len=MAX_MODEL_LEN,
                limit_mm_per_prompt={"image": 1},
                enable_prefix_caching=False,
                enforce_eager=ENFORCE_EAGER,
                trust_remote_code=True,
            )
            vllm_s = round(time.perf_counter() - t0, 2)
            print(f"[BOOT] vLLM ready in {vllm_s}s", flush=True)

            t1 = time.perf_counter()
            EMB_PROC, emb_cpu, emb_fetch, embed_source, lora_delta, lora_dir, emb_bg_s = emb_future.result()
            EMB_MODEL = emb_cpu.to("cuda").eval()
            del emb_cpu
            gc.collect()
            emb_wait_s = round(time.perf_counter() - t1, 2)
            print(f"[BOOT] Embedder moved to CUDA (wait+transfer={emb_wait_s}s, bg_total={emb_bg_s}s)", flush=True)

        BOOT_INFO = {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "wevis_path": wevis_path,
            "wevis_source": wevis_source,
            "wevis_dl_s": wevis_dl_s,
            "embed_model": EMBED_REPO,
            "embed_fetch": emb_fetch,
            "embed_lora": EMBED_LORA_NAME if lora_dir else None,
            "embed_source": embed_source,
            "embed_lora_delta": round(lora_delta, 5),
            "embed_dim": EMB_DIM,
            "emb_max_pixels": EMB_MAX_PIXELS,
            "enforce_eager": ENFORCE_EAGER,
            "max_model_len": MAX_MODEL_LEN,
            "vllm_boot_s": vllm_s,
            "embed_bg_s": emb_bg_s,
            "embed_wait_s": emb_wait_s,
            "total_boot_s": round(time.perf_counter() - t_all, 2),
        }
        print(f"[BOOT] All models ready in {BOOT_INFO['total_boot_s']}s", flush=True)
    except Exception:
        BOOT_ERROR = traceback.format_exc()
        print(f"[BOOT ERROR]\n{BOOT_ERROR}", flush=True)


def _load_image(inp: dict[str, Any], max_side: int = 1600) -> Image.Image:
    if inp.get("image_base64"):
        raw = base64.b64decode(inp["image_base64"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    elif inp.get("image_url"):
        req = urllib.request.Request(inp["image_url"], headers={"User-Agent": "RetailShelfWorker/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
    else:
        raise ValueError("Provide either 'image_base64' or 'image_url'.")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def _build_prompt(mode: str, query: str) -> str:
    q = (query or "product").strip()
    if mode == "referring":
        phrase = q if q[-1] in ".?!" else q + "."
        return f"Locate the instances that match the following description: {phrase}"
    return f"Locate all the instances that match the following description: {q}."


def _parse_boxes(text: str, w: int, h: int) -> np.ndarray:
    text = (text or "").split("<|im_end|>", 1)[0]
    boxes = []
    for _, body in REF_RE.findall(text):
        for seg in body.split(","):
            vals = [int(v) for v in re.findall(r"<(\d{1,4})>", seg)]
            for i in range(0, len(vals) - 3, 4):
                x1, y1, x2, y2 = vals[i : i + 4]
                if x2 > x1 and y2 > y1:
                    boxes.append([x1 / 1000.0 * w, y1 / 1000.0 * h, x2 / 1000.0 * w, y2 / 1000.0 * h])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _nms_and_ios(boxes: np.ndarray, iou_thr: float = 0.50, ios_thr: float = 0.85) -> np.ndarray:
    if len(boxes) <= 1:
        return boxes
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    boxes, areas = boxes[order], areas[order]
    kept: list[int] = []
    for i in range(len(boxes)):
        sup = False
        for j in kept:
            ix1, iy1 = max(boxes[i, 0], boxes[j, 0]), max(boxes[i, 1], boxes[j, 1])
            ix2, iy2 = min(boxes[i, 2], boxes[j, 2]), min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = areas[i] + areas[j] - inter
            min_a = min(areas[i], areas[j])
            if (union > 0 and inter / union >= iou_thr) or (min_a > 0 and inter / min_a >= ios_thr):
                sup = True
                break
        if not sup:
            kept.append(i)
    return boxes[kept]


@torch.inference_mode()
def _embed_pil_list(images: list[Image.Image], batch_size: int = EMB_BATCH_SIZE) -> np.ndarray:
    if not images:
        return np.zeros((0, EMB_DIM), dtype=np.float32)
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        convs = [
            [
                {"role": "system", "content": [{"type": "text", "text": EMB_INSTRUCTION}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im, "min_pixels": EMB_MIN_PIXELS, "max_pixels": EMB_MAX_PIXELS}
                    ],
                },
            ]
            for im in batch
        ]
        texts = [EMB_PROC.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        vis_imgs, _ = process_vision_info(convs, image_patch_size=16)
        inp = EMB_PROC(
            text=texts,
            images=vis_imgs,
            truncation=True,
            max_length=2048,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        )
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = EMB_MODEL(**inp)
        hidden = out.last_hidden_state
        flipped = inp["attention_mask"].flip(dims=[1])
        last_pos = inp["attention_mask"].shape[1] - flipped.argmax(dim=1) - 1
        emb = hidden[torch.arange(hidden.size(0), device=hidden.device), last_pos]
        feats.append(F.normalize(emb.float(), p=2, dim=-1).cpu().numpy())
    return np.concatenate(feats, axis=0)


@torch.inference_mode()
def _embed_crops(img: Image.Image, boxes: np.ndarray, batch_size: int = EMB_BATCH_SIZE) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, EMB_DIM), dtype=np.float32)
    w, h = img.size
    crops = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        cx2, cy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            crops.append(Image.new("RGB", (32, 32), (255, 255, 255)))
        else:
            crops.append(img.crop((cx1, cy1, cx2, cy2)))
    return _embed_pil_list(crops, batch_size=batch_size)


def _match_gallery(embs: np.ndarray, gallery: dict[str, Any], min_sim: float) -> tuple[dict[str, int], list[dict[str, Any]]]:
    dim = embs.shape[1]
    valid = [(k, v) for k, v in gallery.items() if isinstance(v, list) and len(v) == dim]
    if not valid or len(embs) == 0:
        return {}, []
    sku_names = [k for k, _ in valid]
    gal_mat = np.asarray([v for _, v in valid], dtype=np.float32)
    gal_mat /= np.maximum(np.linalg.norm(gal_mat, axis=1, keepdims=True), 1e-8)
    sims = embs @ gal_mat.T
    best_idx = np.argmax(sims, axis=1)
    best_sim = sims[np.arange(len(embs)), best_idx]
    sku_counts: dict[str, int] = {}
    labels = []
    for idx, sc in zip(best_idx, best_sim):
        lbl = sku_names[int(idx)] if sc >= min_sim else "unknown"
        labels.append({"sku": lbl, "score": round(float(sc), 4)})
        sku_counts[lbl] = sku_counts.get(lbl, 0) + 1
    return sku_counts, labels


def handler(job: dict[str, Any]) -> dict[str, Any]:
    if BOOT_ERROR is not None:
        return {"error": "boot_failed", "traceback": BOOT_ERROR}
    t_total = time.perf_counter()
    inp = job.get("input") or {}
    mode = str(inp.get("mode", "detect_all")).lower()

    # Fast SKU enrollment endpoint: embed 1 or multiple reference product photos via Qwen3-VL-Embedding-2B
    if mode == "embed_image":
        pil_imgs: list[Image.Image] = []
        if inp.get("images_base64"):
            for b64 in inp["images_base64"]:
                pil_imgs.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
        else:
            pil_imgs.append(_load_image(inp, max_side=1024))
        t_emb = time.perf_counter()
        embs = _embed_pil_list(pil_imgs)
        proto = embs.mean(axis=0)
        proto = proto / max(float(np.linalg.norm(proto)), 1e-8)
        return {
            "num_images": len(pil_imgs),
            "dim": int(proto.shape[0]),
            "embedding": np.round(proto, 5).tolist(),
            "embed_ms": round((time.perf_counter() - t_emb) * 1000.0, 1),
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
            "boot_info": BOOT_INFO,
        }

    # Re-embed pre-detected boxes without re-running WeVisOne-VL detector (used for fast DB migration)
    if mode == "embed_boxes":
        crop_max_side = int(inp.get("crop_max_side", inp.get("max_side", 4096)))
        img = _load_image(inp, max_side=crop_max_side)
        w, h = img.size
        boxes = np.asarray(inp.get("boxes_xyxy") or [], dtype=np.float32).reshape(-1, 4)
        t_emb = time.perf_counter()
        embs = _embed_crops(img, boxes)
        embed_ms = round((time.perf_counter() - t_emb) * 1000.0, 1)
        result: dict[str, Any] = {
            "image_size": [w, h],
            "count": int(len(boxes)),
            "dim": int(embs.shape[1]),
            "embed_ms": embed_ms,
            "embeddings": np.round(embs, 5).tolist(),
        }
        gallery = inp.get("gallery")
        if gallery and len(embs) > 0:
            sku_counts, labels = _match_gallery(embs, gallery, float(inp.get("min_similarity", 0.65)))
            result["sku_counts"] = sku_counts
            result["sku_labels"] = labels
        result["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
        result["boot_info"] = BOOT_INFO
        return result

    query = str(inp.get("query", "product"))
    max_new_tokens = int(inp.get("max_new_tokens", 3072))
    return_embeddings = bool(inp.get("return_embeddings", mode == "detect_and_embed"))

    # Tách độ phân giải Detect (<=1600px, nhanh & nhẹ token) vs Crop (<=4096px 4K sắc nét cho Embedder!)
    crop_max_side = int(inp.get("crop_max_side", inp.get("max_side", 4096)))
    det_max_side = int(inp.get("detect_max_side", 1600))
    orig_img = _load_image(inp, max_side=crop_max_side)
    w, h = orig_img.size
    if max(w, h) > det_max_side:
        det_img = orig_img.copy()
        det_img.thumbnail((det_max_side, det_max_side), Image.Resampling.LANCZOS)
    else:
        det_img = orig_img

    prompt_text = _build_prompt(mode, query)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image", "image": det_img}, {"type": "text", "text": prompt_text}]},
    ]
    chat_prompt = PROCESSOR.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    t_det = time.perf_counter()
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, repetition_penalty=1.05)
    outputs = VLLM_ENGINE.generate(
        [{"prompt": chat_prompt, "multi_modal_data": {"image": det_img}}],
        sampling_params=sampling,
        use_tqdm=False,
    )
    raw_text = outputs[0].outputs[0].text
    n_tokens = len(outputs[0].outputs[0].token_ids)
    boxes = _nms_and_ios(_parse_boxes(raw_text, w, h))
    detect_ms = (time.perf_counter() - t_det) * 1000.0

    result = {
        "image_size": [w, h],
        "detect_size": list(det_img.size),
        "count": int(len(boxes)),
        "boxes_xyxy": np.round(boxes, 1).tolist(),
        "output_tokens": int(n_tokens),
        "detect_ms": round(detect_ms, 1),
    }

    gallery = inp.get("gallery")
    if return_embeddings or gallery:
        t_emb = time.perf_counter()
        embs = _embed_crops(orig_img, boxes)
        result["embed_ms"] = round((time.perf_counter() - t_emb) * 1000.0, 1)
        if gallery and len(embs) > 0:
            sku_counts, labels = _match_gallery(embs, gallery, float(inp.get("min_similarity", 0.65)))
            result["sku_counts"] = sku_counts
            result["sku_labels"] = labels
        if return_embeddings:
            result["embeddings"] = np.round(embs, 5).tolist()

    result["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
    result["boot_info"] = BOOT_INFO
    return result


if __name__ == "__main__":
    init_models()
    runpod.serverless.start({"handler": handler})
