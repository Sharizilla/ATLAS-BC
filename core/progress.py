"""Adaptive terminal/non-TTY progress reporting, deterministic seeding, and run metadata."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, TextIO

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


def print_stage(idx: int, total: int, title: str, stream: Optional[TextIO] = None) -> None:
    """Print an immediate stage banner suitable for both interactive terminals and logs."""
    out = stream if stream is not None else sys.stdout
    out.write(f"[Stage {idx}/{total}] {title}\n")
    out.flush()


def gpu_peak_mem_mb() -> float:
    """Return peak allocated CUDA memory in MB, or 0.0 when running on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak_mem() -> None:
    """Reset CUDA peak allocated memory statistics before starting a timed/measured phase."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy (when available), and PyTorch PRNG seeds."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def silence_external_progress(no_tqdm: bool = False) -> None:
    """Suppress tqdm and transformers/HF progress bars in non-TTY or --no-tqdm runs."""
    env_disable = os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
    is_tty = bool(hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
    if no_tqdm or env_disable or (not is_tty):
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["TQDM_DISABLE"] = "1"
        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception:
            pass


def add_progress_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register standard progress reporting flags onto a CLI parser."""
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bars and emit single-line periodic logs instead.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Logging interval (in iterations) when running in non-TTY or --no-tqdm mode.",
    )
    return parser


def _format_scalar_metric(key: str, val: Any) -> Any:
    if not isinstance(val, float):
        return val
    if key.endswith(("_mb", "_ms")):
        return f"{val:.1f}"
    return f"{val:.4f}"


def _format_metrics(metrics: Optional[Dict[str, Any]]) -> str:
    if not metrics:
        return ""
    parts = [f"{key}={_format_scalar_metric(key, val)}" for key, val in metrics.items()]
    return " | ".join(parts)


class AdaptiveProgress:
    """Use tqdm on interactive TTYs and clean single-line flushed logs in non-TTY/log mode."""

    def __init__(
        self,
        iterable: Iterable[Any],
        total: Optional[int] = None,
        desc: str = "",
        unit: str = "it",
        no_tqdm: bool = False,
        log_interval: int = 10,
        stream: Optional[TextIO] = None,
    ) -> None:
        self.iterable = iterable
        if total is None and hasattr(iterable, "__len__"):
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = total
        self.desc = desc or "Progress"
        self.unit = unit
        self.log_interval = max(1, int(log_interval))
        self.stream = stream if stream is not None else sys.stdout

        env_disable = os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
        is_tty = bool(hasattr(self.stream, "isatty") and self.stream.isatty())
        self.use_tqdm = bool((not no_tqdm) and (not env_disable) and is_tty and (_tqdm is not None))
        if not self.use_tqdm:
            silence_external_progress(no_tqdm=True)

        self._pbar: Any = None
        self._start_time = 0.0
        self._step = 0
        self._last_logged_step = 0
        self._latest_metrics: Dict[str, Any] = {}

    def __enter__(self) -> "AdaptiveProgress":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None

    def _should_log_step(self, step: int) -> bool:
        if step <= 0:
            return False
        if step == 1 or (step % self.log_interval == 0):
            return True
        if self.total is not None and step == self.total:
            return True
        return False

    def _emit_plain_line(self, step: int) -> None:
        elapsed = max(0.0, time.monotonic() - self._start_time)
        if self.total and self.total > 0:
            pct = min(100.0, 100.0 * step / self.total)
            eta = (elapsed / step) * max(0, self.total - step) if step > 0 else 0.0
            prefix = f"[{self.desc}] {step}/{self.total} ({pct:.1f}%) | elapsed {elapsed:.1f}s | ETA {eta:.1f}s"
        else:
            prefix = f"[{self.desc}] {step} {self.unit} | elapsed {elapsed:.1f}s"

        metric_str = _format_metrics(self._latest_metrics)
        line = f"{prefix} | {metric_str}\n" if metric_str else f"{prefix}\n"
        self.stream.write(line)
        self.stream.flush()
        self._last_logged_step = step

    def set_postfix(self, metrics: Dict[str, Any]) -> None:
        self._latest_metrics = dict(metrics)
        if self.use_tqdm and self._pbar is not None:
            formatted = {
                k: _format_scalar_metric(k, v)
                for k, v in self._latest_metrics.items()
            }
            self._pbar.set_postfix(formatted, refresh=False)
        elif (not self.use_tqdm) and self._should_log_step(self._step) and self._last_logged_step < self._step:
            self._emit_plain_line(self._step)

    def __iter__(self) -> Iterator[Any]:
        self._start_time = time.monotonic()
        self._step = 0
        self._last_logged_step = 0

        if self.use_tqdm and _tqdm is not None:
            self._pbar = _tqdm(
                self.iterable,
                total=self.total,
                desc=self.desc,
                unit=self.unit,
                file=self.stream,
                dynamic_ncols=True,
                mininterval=0.5,
                leave=True,
            )
            try:
                for item in self._pbar:
                    self._step += 1
                    yield item
            finally:
                self.close()
            return

        try:
            for item in self.iterable:
                if self._should_log_step(self._step) and self._last_logged_step < self._step:
                    self._emit_plain_line(self._step)
                self._step += 1
                yield item
            if self._step > 0 and self._last_logged_step < self._step:
                if self._should_log_step(self._step) or self.total is None:
                    self._emit_plain_line(self._step)
        finally:
            self.close()


class MetricsLogger:
    """Append-only local UTF-8 JSONL metrics logger (zero external network dependency)."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> "MetricsLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        pass

    def log(
        self,
        step: int,
        metrics: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": int(step),
            "gpu_peak_mb": round(gpu_peak_mem_mb(), 2),
        }
        record.update(metrics)
        if extra:
            record.update(extra)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def _safe_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _query_gpu_clock_power() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "gpu_name": "cpu",
        "gpu_power_limit_w": None,
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return info
        info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        return info

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.limit,clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            if len(first) >= 2:
                info["gpu_power_limit_w"] = float(first[0].strip())
                try:
                    info["gpu_max_sm_clock_mhz"] = int(float(first[1].strip()))
                except Exception:
                    pass
    except Exception:
        pass
    try:
        out_clk = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.applications.graphics,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out_clk:
            cols = out_clk.splitlines()[0].split(",")
            for key, raw_idx in (("gpu_app_sm_clock_mhz", 0), ("gpu_current_sm_clock_mhz", 1)):
                if raw_idx < len(cols):
                    val_str = cols[raw_idx].strip()
                    if val_str and not val_str.startswith("["):
                        try:
                            info[key] = int(float(val_str))
                        except Exception:
                            pass
    except Exception:
        pass
    return info


def _sanitize_cli_arg(arg: str) -> str:
    """Redact local user home/user prefixes from CLI argument strings."""
    try:
        home_str = str(Path.home())
        if home_str and home_str in arg:
            arg = arg.replace(home_str, "~")
    except Exception:
        pass
    data_env = os.environ.get("ATLAS_DATA_ROOT", "").strip()
    if data_env and data_env in arg:
        arg = arg.replace(data_env, "$ATLAS_DATA_ROOT")
    model_env = os.environ.get("ATLAS_MODEL_ROOT", "").strip()
    if model_env and model_env in arg:
        arg = arg.replace(model_env, "$ATLAS_MODEL_ROOT")
    return arg


def collect_run_metadata(seed: int = 42, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Build reproducible run provenance metadata without exposing local user home paths."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    script_name = Path(sys.argv[0]).name if sys.argv else "unknown"
    safe_args = [_sanitize_cli_arg(str(a)) for a in sys.argv[1:]] if sys.argv else []
    cmd_args = " ".join([script_name] + safe_args) if sys.argv else "unknown"

    torch_ver = "unavailable"
    cuda_ver = "unavailable"
    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = str(torch.version.cuda) if torch.version.cuda else "cpu"
    except Exception:
        pass

    gpu_info = _query_gpu_clock_power()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _safe_git_commit(root),
        "seed": seed,
        "cmd": cmd_args,
        "python_version": sys.version.split()[0],
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "gpu_name": gpu_info["gpu_name"],
        "gpu_power_limit_w": gpu_info["gpu_power_limit_w"],
        "gpu_max_sm_clock_mhz": gpu_info.get("gpu_max_sm_clock_mhz"),
        "gpu_app_sm_clock_mhz": gpu_info.get("gpu_app_sm_clock_mhz"),
        "gpu_current_sm_clock_mhz": gpu_info.get("gpu_current_sm_clock_mhz"),
    }


def attach_run_meta(payload: Dict[str, Any], seed: int = 42, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Attach `run_meta` provenance dictionary cleanly to an output JSON dictionary."""
    payload["run_meta"] = collect_run_metadata(seed=seed, repo_root=repo_root)
    return payload
