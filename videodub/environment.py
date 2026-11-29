"""设备、推理精度、资源限制和运行环境检查。

先解析 auto/cpu/cuda/mps，再选择 dtype 和配音进程数。
显式指定 GPU 不静默回退；doctor 检查环境，不下载模型。
"""

from importlib.util import find_spec
from pathlib import Path
from platform import system
from shutil import which
from subprocess import TimeoutExpired, run
import os
import sys


TORCH_MODULES = ("torch", "torchaudio", "transformers", "librosa", "parselmouth", "sherpa_onnx")
DEVICES = ("auto", "cpu", "cuda", "mps")


def resolve_device(requested: str) -> str:
    """将 auto 解析成实际设备；显式要求不可用的 GPU 时直接报错。"""
    if requested not in DEVICES:
        raise ValueError(f"unsupported device: {requested}")
    if requested == "cpu":
        return "cpu"
    import torch

    mps = getattr(getattr(torch, "backends", None), "mps", None)
    mps_available = system() == "Darwin" and mps is not None and mps.is_available()
    if requested == "mps":
        if not mps_available:
            raise ValueError("MPS 不可用：需要支持 MPS 的 Mac 和 PyTorch；请在本机终端运行，或改用 --device cpu。")
        return "mps"
    if requested == "auto" and mps_available:
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise ValueError("CUDA 不可用：检查 NVIDIA 驱动和 uv 的 cuda 依赖，或改用 --device cpu。")
    return "cpu"


def inference_dtype(device: str):
    """在设备确定后选择推理精度：CPU/MPS 用 float32，CUDA 按硬件选择半精度。"""
    import torch

    if device in ("cpu", "mps"):
        return torch.float32
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"inference dtype requires a resolved device: {device}")


def physical_memory_bytes() -> int:
    try:
        if sys.platform == "darwin":
            result = run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
            return int(result.stdout.strip()) if result.returncode == 0 else 0
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            *( (name, ctypes.c_ulonglong) for name in
                               ("total", "available", "total_page", "available_page", "total_virtual",
                                "available_virtual", "available_extended") )]

            data = MemoryStatus()
            data.length = ctypes.sizeof(data)
            return int(data.total) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)) else 0
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, AttributeError, TimeoutExpired):
        return 0


def linux_resource_limits(root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc/self/cgroup")):
    memory, cpus = [], []

    def ancestors(path, boundary):
        while path.is_relative_to(boundary):
            yield path
            if path == boundary:
                break
            path = path.parent

    def read(path):
        try:
            return path.read_text().strip()
        except OSError:
            return ""

    rows = read(proc).splitlines()
    for row in rows or ["0::/"]:
        parts = row.split(":", 2)
        if len(parts) != 3 or ".." in Path(parts[2]).parts:
            continue
        controllers, relative = parts[1].split(","), parts[2].lstrip("/")
        if parts[1] == "":
            boundary = root
            paths = ancestors(root / relative, boundary)
            for path in paths:
                limit = read(path / "memory.max")
                if limit.isdigit() and int(limit) > 0:
                    memory.append(int(limit))
                quota = read(path / "cpu.max").split()
                if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit() and int(quota[1]) > 0:
                    cpus.append(max(1, int(quota[0]) // int(quota[1])))
        else:
            if "memory" in controllers:
                boundary = root / "memory"
                for path in ancestors(boundary / relative, boundary):
                    limit = read(path / "memory.limit_in_bytes")
                    if limit.isdigit() and int(limit) > 0:
                        memory.append(int(limit))
            if "cpu" in controllers:
                boundary = root / ("cpu,cpuacct" if (root / "cpu,cpuacct").exists() else "cpu")
                for path in ancestors(boundary / relative, boundary):
                    quota, period = read(path / "cpu.cfs_quota_us"), read(path / "cpu.cfs_period_us")
                    if quota.isdigit() and period.isdigit() and int(period) > 0:
                        cpus.append(max(1, int(quota) // int(period)))
    # A container may mount its own cgroup at the root despite a host-relative /proc path.
    if rows and root.is_dir() and all("0::/" != row for row in rows):
        limit = read(root / "memory.max")
        if limit.isdigit() and int(limit) > 0:
            memory.append(int(limit))
        quota = read(root / "cpu.max").split()
        if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit() and int(quota[1]) > 0:
            cpus.append(max(1, int(quota[0]) // int(quota[1])))
    return (min(memory) if memory else None, min(cpus) if cpus else None)


def voice_worker_count(device: str, requested: int | None = None) -> int:
    """按设备和可用资源确定 TTS 进程数；用户显式设置与自动策略分别校验。"""
    if requested is not None:
        if not 1 <= requested <= 4:
            raise ValueError("--tts-workers must be between 1 and 4")
        if device != "cpu" and requested != 1:
            raise ValueError("多个 TTS 工作进程只支持 CPU；请指定 --device cpu，或使用 --tts-workers 1。")
        return requested
    if device != "cpu":
        return 1
    count, memory = os.cpu_count() or 1, physical_memory_bytes()
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (OSError, AttributeError):
        pass
    if sys.platform == "linux":
        limited_memory, limited_cpus = linux_resource_limits()
        if limited_memory is not None:
            memory = min(memory, limited_memory)
        if limited_cpus is not None:
            count = min(count, limited_cpus)
    return 2 if count >= 4 and memory >= 24 * (1 << 30) else 1


def voice_python(override: Path | None = None) -> Path:
    # A POSIX venv launcher is a symlink; resolving it loses that environment.
    """定位独立 TTS 环境的解释器，避免把主环境的依赖版本直接用于配音。"""
    if override is not None:
        return override.expanduser().absolute()
    configured = os.environ.get("VIDEODUB_TTS_PYTHON")
    if configured:
        return Path(configured).expanduser().absolute()
    env = Path("runtimes/tts/.venv")
    return (env / ("Scripts/python.exe" if system() == "Windows" else "bin/python")).absolute()


def doctor(*, download: bool = False, device: str = "auto", tts_python: Path | None = None) -> int:
    """检查依赖、工具和两个环境的设备运算；不加载或下载模型权重。"""
    def check(ok: bool, label: str, hint: str) -> bool:
        print(f"[{'OK' if ok else '缺失'}] {label}" + (f"：{hint}" if not ok else ""))
        return ok

    ffmpeg = "用 winget install Gyan.FFmpeg 后重新打开 PowerShell。" if system() == "Windows" else "运行 brew install ffmpeg，或把 ffmpeg 加到 PATH。"
    ready = [check(which(name) is not None, name, ffmpeg) for name in ("ffmpeg", "ffprobe")]
    if download:
        ready.append(check(which("yt-dlp") is not None, "yt-dlp", "用 uv 安装项目的 download 额外依赖。"))
        ready.append(check(which("deno") is not None, "deno", "安装 Deno 并加入 PATH；仅 URL 下载需要。"))

    missing = [name for name in TORCH_MODULES if find_spec(name) is None]
    label = "PyTorch 推理依赖" + (f" ({', '.join(missing)})" if missing else "")
    ready.append(check(not missing, label, "按 README 用 uv 安装 mps、cpu 或 cuda 额外依赖。"))
    interpreter = voice_python(tts_python)
    ready.append(check(interpreter.is_file(), "Qwen3-TTS 环境", "按 README 同步 runtimes/tts。"))
    if not missing:
        try:
            probe_main = ("import sys,torch,torchaudio; from transformers import AutoModelForMultimodalLM; "
                          "from videodub.environment import resolve_device; chosen=resolve_device(sys.argv[1]); "
                          "x=torch.ones((2,2),device=chosen); value=(x@x).cpu().sum().item(); "
                          "print(chosen); raise SystemExit(value!=8)")
            result = run([sys.executable, "-c", probe_main, device], text=True, capture_output=True, timeout=60)
            available = result.stdout.strip() if result.returncode == 0 else ""
            chosen = available if device == "auto" and available else device
            ready.append(check(available in ("cpu", "cuda", "mps") and available == chosen,
                               f"PyTorch 设备：{chosen}", "检查 PyTorch、GPU 支持和驱动；显式 CUDA/MPS 不回退。"))
            if interpreter.is_file():
                script = ("import qwen_tts,sys,torch; sys.path.insert(0,sys.argv[2]); "
                          "from environment import resolve_device; chosen=resolve_device(sys.argv[1]); "
                          "x=torch.ones((2,2),device=chosen); raise SystemExit((x@x).cpu().sum().item()!=8)")
                probe = run([str(interpreter), "-c", script, chosen, str(Path(__file__).resolve().parent)],
                            capture_output=True, timeout=60)
                ready.append(check(probe.returncode == 0, "Qwen3-TTS 配音设备", "用与主环境相同的 mps、cpu 或 cuda 选项同步。"))
        except TimeoutExpired:
            ready.append(check(False, "PyTorch / TTS 探测", "依赖导入超过 60 秒；检查磁盘或运行环境。"))
        except OSError as exc:
            ready.append(check(False, "PyTorch / TTS 探测", str(exc)))
    print("仅检查运行环境，未下载或加载模型权重。")
    return 0 if all(ready) else 1
