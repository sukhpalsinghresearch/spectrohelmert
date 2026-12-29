"""Hardware-aware DGX (40/80GB) & Google Colab (A100/G4/L4/T4/CPU) execution utilities.

Enforces AGENTS.md v5 contract:
- TF32 disabled globally for fp32 models (`allow_tf32=False`, `highest` matmul precision)
- Strict separation between `CUDAResidentLoader` (num_workers=0) and `CPUPrefetchLoader`
- Thread oversubscription guard (`OMP_NUM_THREADS=1`, etc.) for CPU LAPACK ProcessPoolExecutor
- Mandatory throttled `tqdm.auto` progress bars with live VRAM telemetry
- Colab disconnect-proof Google Drive staging, atomic checkpoint/resume, and `runtime.unassign()`
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    DataLoader = object  # type: ignore
    Dataset = object  # type: ignore


def is_colab() -> bool:
    """Return True when executing inside a Google Colaboratory runtime."""
    return "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None


def configure_single_thread_blas() -> None:
    """Prevent OpenMP/BLAS thread oversubscription inside CPU ProcessPoolExecutor workers."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def configure_deterministic_precision(seed: int = 42) -> None:
    """Disable TF32 globally and seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def assert_tf32_disabled() -> Dict[str, Any]:
    """Verify IEEE-754 fp32 precision lock (`TF32=False`, matmul precision=`highest`)."""
    if torch is None:
        return {"torch_available": False, "tf32_disabled": True, "matmul_precision": "n/a"}
    matmul_prec = torch.get_float32_matmul_precision()
    cuda_ok = torch.cuda.is_available()
    matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if cuda_ok else False
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if cuda_ok else False
    if cuda_ok and (matmul_tf32 or cudnn_tf32):
        raise RuntimeError(
            f"TF32 must be disabled globally (matmul={matmul_tf32}, cudnn={cudnn_tf32})."
        )
    if matmul_prec != "highest":
        raise RuntimeError(f"Expected float32 matmul precision 'highest', got '{matmul_prec}'.")
    return {
        "torch_available": True,
        "cuda_available": cuda_ok,
        "matmul_tf32": matmul_tf32,
        "cudnn_tf32": cudnn_tf32,
        "matmul_precision": matmul_prec,
        "tf32_disabled": True,
    }


def recommend_paper2_batch_size(hw: HardwareProfile, model: str = "bornsurv") -> int:
    """Return Paper #2 batch size auto-tuned across Colab (T4/L4/A100) and DGX (40/80GB)."""
    table = {
        "80GB": {"bornsurv": 4096, "cascade": 2048, "baseline": 2048},
        "40GB": {"bornsurv": 2048, "cascade": 1024, "baseline": 1024},
        "24GB_L4": {"bornsurv": 512, "cascade": 512, "baseline": 256},
        "16GB_T4": {"bornsurv": 256, "cascade": 256, "baseline": 128},
        "DEV_CPU": {"bornsurv": 64, "cascade": 64, "baseline": 64},
    }
    return int(table.get(hw.vram_profile, table["DEV_CPU"]).get(model, 128))


def get_baseline_amp_dtype() -> Any:
    """Use bf16 on Ampere+/Blackwell (A100/L4/G4/H100), falling back to fp16 on T4."""
    if torch is None or not torch.cuda.is_available():
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@dataclass(frozen=True)
class HardwareProfile:
    """Detected GPU/CPU profile supporting both DGX (40/80GB) and Colab AI Pro GPUs."""

    environment: str
    gpu_name: str
    vram_gb: float
    vram_profile: str  # "80GB" | "40GB" | "24GB_L4" | "16GB_T4" | "DEV_CPU"
    parallel_workers: int
    cpu_workers: int
    batch_size_slip: int
    batch_size_baseline: int
    bf16_supported: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_hardware_profile() -> HardwareProfile:
    """Auto-detect DGX vs Google Colab GPU/RAM profile and safe worker/batch counts."""
    env = "colab" if is_colab() else "local_or_dgx"
    cpu_total = os.cpu_count() or 4
    cpu_workers = min(32, max(2, cpu_total - 2)) if not is_colab() else min(8, max(2, cpu_total - 1))

    if torch is None or not torch.cuda.is_available():
        return HardwareProfile(
            environment=env,
            gpu_name="CPU",
            vram_gb=0.0,
            vram_profile="DEV_CPU",
            parallel_workers=1,
            cpu_workers=cpu_workers,
            batch_size_slip=128,
            batch_size_baseline=64,
            bf16_supported=False,
        )

    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = props.total_memory / 1e9
    bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())

    if vram_gb >= 65.0:
        profile = "80GB"
        # On Colab A100-80/G4, keep spawn workers slightly conservative to avoid host RAM OOM
        p_workers = 4 if is_colab() else 6
        bs_slip, bs_base = 2048, 1024
    elif vram_gb >= 30.0:
        profile = "40GB"
        p_workers = 2 if is_colab() else 3
        bs_slip, bs_base = 1024, 512
    elif vram_gb >= 20.0:
        profile = "24GB_L4"
        p_workers = 2
        bs_slip, bs_base = 512, 256
    else:
        profile = "16GB_T4"
        p_workers = 1
        bs_slip, bs_base = 256, 128

    return HardwareProfile(
        environment=env,
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        vram_profile=profile,
        parallel_workers=p_workers,
        cpu_workers=cpu_workers,
        batch_size_slip=bs_slip,
        batch_size_baseline=bs_base,
        bf16_supported=bf16_ok,
    )


def current_vram_gb() -> float:
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_allocated() / 1e9)


def progress_bar(
    iterable: Iterable[Any],
    *,
    desc: str = "",
    total: Optional[int] = None,
    leave: bool = True,
    mininterval: float = 1.0,
) -> tqdm:
    """Headless-safe tqdm.auto progress bar complying with AGENTS.md."""
    bar = tqdm(
        iterable,
        desc=desc,
        total=total,
        leave=leave,
        mininterval=mininterval,
        dynamic_ncols=True,
    )
    if torch is not None and torch.cuda.is_available():
        bar.set_postfix(vram_gb=f"{current_vram_gb():.2f}", refresh=False)
    return bar


class CUDAResidentLoader:
    """Zero-copy GPU-resident tensor batch slicer (`num_workers=0`, `pin_memory=False`).

    Use for tabular, spectral, harmonic, and SPD features. Avoids PyTorch's fatal
    CUDA-tensor-in-multiprocessing-DataLoader crash.
    """

    def __init__(
        self,
        *tensors: Any,
        batch_size: int = 256,
        shuffle: bool = True,
        device: Optional[Any] = None,
        seed: int = 42,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for CUDAResidentLoader.")
        if not tensors:
            raise ValueError("CUDAResidentLoader requires at least one tensor.")
        n0 = tensors[0].shape[0]
        for t in tensors[1:]:
            if t.shape[0] != n0:
                raise ValueError(f"Mismatched tensor lengths: {n0} vs {t.shape[0]}")
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.tensors = tuple(t.to(self.device, non_blocking=True) for t in tensors)
        self.n = n0
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[Any, ...]]:
        self._epoch += 1
        if self.shuffle:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.seed + self._epoch)
            idx = torch.randperm(self.n, generator=gen, device=self.device)
        else:
            idx = torch.arange(self.n, device=self.device)
        for start in range(0, self.n, self.batch_size):
            sl = idx[start : start + self.batch_size]
            yield tuple(t.index_select(0, sl) for t in self.tensors)


def CPUPrefetchLoader(
    dataset: Any,
    batch_size: int = 64,
    shuffle: bool = True,
    cpu_workers: Optional[int] = None,
    prefetch_factor: int = 4,
) -> Any:
    """Pinned-memory CPU DataLoader strictly for large raw-file datasets (audio/MRI)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for CPUPrefetchLoader.")
    workers = min(8, cpu_workers or detect_hardware_profile().cpu_workers)
    use_cuda = torch.cuda.is_available()
    kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": use_cuda,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kwargs)


# ---------------------------------------------------------------------------
# Google Colab Drive Mounting, Fast Local SSD Staging & Disconnect-Proof Checkpoints
# ---------------------------------------------------------------------------


def mount_colab_drive(mount_point: str = "/content/drive") -> Path:
    """Mount Google Drive cleanly on Colab; returns mount root Path."""
    mp = Path(mount_point)
    if is_colab() and not (mp / "MyDrive").exists():
        from google.colab import drive  # type: ignore

        drive.mount(str(mp), force_remount=False)
    return mp


def setup_colab_workspace(
    drive_project_relpath: str = "MyDrive/neuro_phd_suite",
    local_work_root: str = "/content/neuro_phd_work",
    paper_slug: str = "paper1_gait",
) -> Dict[str, Path]:
    """Configure persistent Drive root + fast local SSD working directories.

    Returns dict with keys: `drive_root`, `local_root`, `raw_data`, `cache`,
    `checkpoints`, `results`, `figures`, `tables`.
    On non-Colab machines, `drive_root` defaults to `./artifacts_drive` unless overridden.
    Defaults to `paper_slug="paper1_gait"` for full backward compatibility.
    """
    if is_colab():
        drive_mp = mount_colab_drive()
        drive_root = drive_mp / drive_project_relpath
        local_root = Path(local_work_root)
    else:
        repo_root = Path.cwd()
        drive_root = Path(os.environ.get("NEURO_DRIVE_ROOT", repo_root / "artifacts"))
        local_root = Path(os.environ.get("NEURO_LOCAL_ROOT", repo_root / "work_local"))

    paths = {
        "drive_root": drive_root,
        "local_root": local_root,
        "drive_data": drive_root / "data_archives",
        "drive_checkpoints": drive_root / "checkpoints" / paper_slug,
        "drive_results": drive_root / "results" / paper_slug,
        "raw_data": local_root / "raw_data" / paper_slug,
        "cache": local_root / "cache" / paper_slug,
        "checkpoints": local_root / "checkpoints" / paper_slug,
        "results": local_root / "results" / paper_slug,
        "figures": local_root / "results" / paper_slug / "figures",
        "tables": local_root / "results" / paper_slug / "tables",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def stage_from_drive(drive_src: Path | str, local_dst: Path | str) -> Path:
    """Copy archive or directory from slow Google Drive FUSE to fast local SSD (`/content/`)."""
    src, dst = Path(drive_src), Path(local_dst)
    if not src.exists():
        raise FileNotFoundError(f"Drive source not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return dst


def sync_to_drive(local_src: Path | str, drive_dst: Path | str) -> Path:
    """Atomically sync checkpoints/results from fast local SSD back to persistent Google Drive."""
    src, dst = Path(local_src), Path(drive_dst)
    if not src.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        # Atomic copy via temp file in destination directory
        with tempfile.NamedTemporaryFile(dir=str(dst.parent), delete=False, suffix=".tmp") as tmp:
            tmp_path = Path(tmp.name)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    return dst


class CheckpointManager:
    """Disconnect-proof per-fold/per-seed checkpoint & auto-resume manager.

    Writes checkpoints locally first (fast), then mirrors atomically to Google Drive so
    any Colab browser disconnect resumes cleanly from the exact last completed unit.
    """

    def __init__(self, local_dir: Path | str, drive_dir: Optional[Path | str] = None) -> None:
        self.local_dir = Path(local_dir)
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_dir is not None:
            self.drive_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str, ext: str = ".json") -> Tuple[Path, Optional[Path]]:
        safe = key.replace("/", "_").replace("\\", "_")
        local_p = self.local_dir / f"{safe}{ext}"
        drive_p = (self.drive_dir / f"{safe}{ext}") if self.drive_dir is not None else None
        return local_p, drive_p

    def exists(self, key: str, ext: str = ".json") -> bool:
        local_p, drive_p = self._paths(key, ext)
        return local_p.exists() or (drive_p is not None and drive_p.exists())

    def save_json(self, key: str, payload: Dict[str, Any]) -> Path:
        local_p, drive_p = self._paths(key, ".json")
        tmp_p = local_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp_p, local_p)
        if drive_p is not None:
            sync_to_drive(local_p, drive_p)
        return local_p

    def load_json(self, key: str) -> Optional[Dict[str, Any]]:
        local_p, drive_p = self._paths(key, ".json")
        if not local_p.exists() and drive_p is not None and drive_p.exists():
            stage_from_drive(drive_p, local_p)
        if not local_p.exists():
            return None
        return json.loads(local_p.read_text(encoding="utf-8"))

    def save_torch(self, key: str, obj: Any) -> Path:
        if torch is None:
            raise RuntimeError("PyTorch required for save_torch.")
        local_p, drive_p = self._paths(key, ".pt")
        tmp_p = local_p.with_suffix(".pt.tmp")
        torch.save(obj, tmp_p)
        os.replace(tmp_p, local_p)
        if drive_p is not None:
            sync_to_drive(local_p, drive_p)
        return local_p

    def load_torch(self, key: str, map_location: str = "cpu") -> Optional[Any]:
        if torch is None:
            raise RuntimeError("PyTorch required for load_torch.")
        local_p, drive_p = self._paths(key, ".pt")
        if not local_p.exists() and drive_p is not None and drive_p.exists():
            stage_from_drive(drive_p, local_p)
        if not local_p.exists():
            return None
        return torch.load(local_p, map_location=map_location, weights_only=False)

    def run_or_resume(
        self,
        key: str,
        fn: Callable[[], Dict[str, Any]],
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        """Return cached JSON result if already completed, otherwise execute and checkpoint."""
        if not force_recompute:
            existing = self.load_json(key)
            if existing is not None:
                return existing
        result = fn()
        self.save_json(key, result)
        return result


def safe_unassign_colab_runtime(auto_unassign: bool = False) -> None:
    """Release Colab GPU runtime at notebook completion to stop burning compute units."""
    if not auto_unassign or not is_colab():
        return
    try:
        from google.colab import runtime  # type: ignore

        print("[Colab] Work synced to Google Drive. Unassigning runtime to conserve compute units...")
        runtime.unassign()
    except Exception as exc:  # pragma: no cover
        print(f"[Colab] Could not auto-unassign runtime: {exc}")


class RunLogger:
    """Append-only structured JSONL logger mirrored to Google Drive for full auditability."""

    def __init__(self, local_log_path: Path | str, drive_log_path: Optional[Path | str] = None) -> None:
        self.local_path = Path(local_log_path)
        self.drive_path = Path(drive_log_path) if drive_log_path is not None else None
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        if self.drive_path is not None:
            self.drive_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, stage: str, status: str, message: str, **details: Any) -> Dict[str, Any]:
        import datetime

        entry = {
            "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stage": stage,
            "status": status,
            "message": message,
            "vram_gb": round(current_vram_gb(), 3),
            "details": details,
        }
        line = json.dumps(entry, default=str) + "\n"
        with open(self.local_path, "a", encoding="utf-8") as f:
            f.write(line)
        if self.drive_path is not None:
            with open(self.drive_path, "a", encoding="utf-8") as f:
                f.write(line)
        return entry
