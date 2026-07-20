from __future__ import annotations

import hashlib
import importlib.util
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from platformdirs import user_cache_path

from .models import CleanupMode, Device


LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"


class InpaintUnavailable(RuntimeError):
    pass


def lama_path() -> Path:
    return user_cache_path("editable-image") / "models" / "big-lama.pt"


def lama_installed() -> bool:
    path = lama_path()
    return path.exists() and file_md5(path) == LAMA_MD5


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_lama() -> Path:
    target = lama_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    urllib.request.urlretrieve(LAMA_URL, temporary)
    if file_md5(temporary) != LAMA_MD5:
        temporary.unlink(missing_ok=True)
        raise InpaintUnavailable("The downloaded LaMa model failed checksum verification")
    temporary.replace(target)
    return target


def inpaint(rgba: np.ndarray, mask: np.ndarray, mode: CleanupMode, device: Device) -> np.ndarray:
    if not np.any(mask):
        return rgba.copy()
    if mode == CleanupMode.LAMA:
        return lama_inpaint(rgba, mask, device)
    return opencv_inpaint(rgba, mask)


def opencv_inpaint(rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    radius = max(2, min(9, int(round(np.sqrt(np.count_nonzero(mask)) / 120))))
    restored_rgb = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, radius, cv2.INPAINT_TELEA)
    restored_alpha = cv2.inpaint(alpha, mask, radius, cv2.INPAINT_TELEA)
    return np.dstack([cv2.cvtColor(restored_rgb, cv2.COLOR_BGR2RGB), restored_alpha])


def resolve_torch_device(requested: Device) -> str:
    if importlib.util.find_spec("torch") is None:
        raise InpaintUnavailable("Install the lama project extra to use neural cleanup")
    import torch

    if requested == Device.CPU:
        return "cpu"
    if requested in {Device.AUTO, Device.CUDA} and torch.cuda.is_available():
        return "cuda"
    if requested in {Device.AUTO, Device.MPS} and torch.backends.mps.is_available():
        return "mps"
    if requested in {Device.CUDA, Device.MPS}:
        raise InpaintUnavailable(f"The requested {requested.value} device is unavailable")
    return "cpu"


def lama_inpaint(rgba: np.ndarray, mask: np.ndarray, device: Device) -> np.ndarray:
    if not lama_installed():
        raise InpaintUnavailable("LaMa is not installed. Run 'editable-image models install lama'.")
    import torch

    target_device = resolve_torch_device(device)
    model = torch.jit.load(str(lama_path()), map_location=target_device).eval()
    height, width = rgba.shape[:2]
    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8
    rgb = np.pad(rgba[:, :, :3], ((0, pad_height), (0, pad_width), (0, 0)), mode="reflect")
    padded_mask = np.pad(mask, ((0, pad_height), (0, pad_width)), mode="constant")
    image_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().div(255).unsqueeze(0).to(target_device)
    mask_tensor = torch.from_numpy((padded_mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(target_device)
    with torch.inference_mode():
        restored = model(image_tensor, mask_tensor)[0].permute(1, 2, 0).clamp(0, 1)
    result = (restored.cpu().numpy()[:height, :width] * 255).astype(np.uint8)
    return np.dstack([result, rgba[:, :, 3]])

