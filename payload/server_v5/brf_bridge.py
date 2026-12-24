"""Optional Rust accelerator bridge for BeamNG.Earth Bridge, Rail & Tunnel Fixes.

Controls:
  BNE_BRF_RUST=on      Use brf_fast when available (default).
  BNE_BRF_RUST=off     Force pure Python/NumPy fallback.
  BNE_BRF_RUST=verify  Run both Rust and Python paths and raise on divergence.

Load order:
  1. Direct `import brf_fast` (source checkout, DGX, Colab, or merged upstream).
  2. Embedded `brf_fast_bin` payload (single-file PYZ add-on distribution),
     extracted atomically with SHA-256 verification into a per-hash cache dir.
"""
import base64
import hashlib
import importlib
import importlib.util
import os
import platform
import sys
import tempfile
import uuid
import zlib

_RAW_MODE = os.environ.get("BNE_BRF_RUST", "on").strip().lower()
MODE = _RAW_MODE if _RAW_MODE in ("on", "off", "verify") else "on"


def _platform_key():
    mach = platform.machine().strip().lower()
    if os.name == "nt" and mach in ("amd64", "x86_64"):
        return "win_x64"
    if sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        return "linux_x64"
    return None


def _default_cache_root():
    override = os.environ.get("BNE_BRF_NATIVE_CACHE", "").strip()
    if override:
        return override
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "BeamNG-Earth-Bridge-Rail-Fixes", "native")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "BeamNG-Earth-Bridge-Rail-Fixes", "native")


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_from_embedded(cache_dir=None, blobs_mod=None, plat_key=None):
    """Extract (if needed), verify SHA-256, and load `brf_fast` from `brf_fast_bin`.

    Returns `(module, "")` on success or `(None, reason)` on clean fallback.
    """
    try:
        key = _platform_key() if plat_key is None else plat_key
        if not key:
            return None, "unsupported platform"
        if blobs_mod is None:
            import brf_fast_bin as blobs_mod  # type: ignore[import-not-found]
        blobs = getattr(blobs_mod, "BLOBS", None)
        if not isinstance(blobs, dict) or key not in blobs:
            return None, f"missing embedded blob for {key}"
        sha_hex, filename, zlib_b64 = blobs[key]
        sha_hex = str(sha_hex).strip().lower()
        if len(sha_hex) != 64 or any(c not in "0123456789abcdef" for c in sha_hex):
            return None, "invalid embedded sha256"
        if os.path.basename(filename) != filename or not filename:
            return None, "invalid embedded filename"

        root = cache_dir if cache_dir is not None else _default_cache_root()
        target_dir = os.path.join(str(root), sha_hex[:16])
        try:
            os.makedirs(target_dir, exist_ok=True)
        except OSError:
            target_dir = os.path.join(tempfile.gettempdir(), "bne_brf_native", sha_hex[:16])
            os.makedirs(target_dir, exist_ok=True)

        target_path = os.path.join(target_dir, filename)
        reuse = False
        if os.path.isfile(target_path):
            try:
                if _file_sha256(target_path) == sha_hex:
                    reuse = True
            except OSError:
                reuse = False

        if not reuse:
            raw = zlib.decompress(base64.b64decode(zlib_b64))
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != sha_hex:
                raise ValueError("brf_fast_bin sha256 mismatch")
            tmp_path = os.path.join(target_dir, f"{filename}.{uuid.uuid4().hex}.tmp")
            try:
                with open(tmp_path, "wb") as out:
                    out.write(raw)
                if os.name != "nt":
                    try:
                        os.chmod(tmp_path, 0o700)
                    except OSError:
                        pass
                os.replace(tmp_path, target_path)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                except OSError:
                    pass
                raise

        spec = importlib.util.spec_from_file_location("brf_fast", target_path)
        if spec is None or spec.loader is None:
            return None, "failed to create module spec"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["brf_fast"] = mod
        return mod, ""
    except Exception as err:
        return None, f"{type(err).__name__}: {err}"


brf_fast = None
LOAD_ERROR = ""
if MODE != "off":
    try:
        _mod = importlib.import_module("brf_fast")
        brf_fast = _mod
    except ImportError as _imp_err:
        _mod_emb, _emb_err = load_from_embedded()
        if _mod_emb is not None:
            brf_fast = _mod_emb
        else:
            LOAD_ERROR = f"{type(_imp_err).__name__}: {_imp_err}; embedded: {_emb_err}"
    except Exception as _err:
        LOAD_ERROR = f"{type(_err).__name__}: {_err}"

HAS_RUST = brf_fast is not None
VERSION = int(getattr(brf_fast, "VERSION", 0)) if HAS_RUST else 0
ABI_TAG = str(getattr(brf_fast, "ABI_TAG", "")) if HAS_RUST else ""
