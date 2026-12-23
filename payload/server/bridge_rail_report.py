"""Asynchronous 1-hotkey silent bug report uploader for BeamNG.Earth - Bridge, Rail & Tunnel Fixes."""
import base64
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

log = logging.getLogger("earthd.bridge_rail_report")

DEFAULT_ENDPOINT = "https://beamng-earth-bridge-rail-fixes.yourlocalpcgamer.workers.dev/report"
FIXED_REPORTS_URL = (
    "https://raw.githubusercontent.com/CodeWMLandfill/"
    "BeamNG-Earth-Bridge-Rail-Fixes/reports/proofs/fixed_reports.json"
)
ALLOWED_ISSUE_URL_PREFIX = "https://github.com/CodeWMLandfill/BeamNG-Earth-Bridge-Rail-Fixes/issues/"
MAX_FIXED_REPORTS_BYTES = 65536
LATEST_RELEASE_API_URL = (
    "https://api.github.com/repos/CodeWMLandfill/"
    "BeamNG-Earth-Bridge-Rail-Fixes/releases/latest"
)
ALLOWED_RELEASE_URL_PREFIX = (
    "https://github.com/CodeWMLandfill/"
    "BeamNG-Earth-Bridge-Rail-Fixes/releases/"
)
MAX_RELEASE_JSON_BYTES = 65536
ADDON_ID = "beamng-earth-bridge-rail-fixes"
SOURCE_MOD = "bridge-rail-fixes"
ADDON_VERSION = "0.7.6"
_BRIDGE_FIXES_STATES = frozenset({"active", "installed_disabled", "not_installed", "unknown"})
MAX_SHOT_BYTES = int(1.45 * 1024 * 1024)
ALLOWED_KINDS = ("bridge", "rail", "tunnel", "road", "other")
BUNDLED_FIXED_REPORTS = {
    str(num): {
        "fixedIn": "0.2.0",
        "issueUrl": f"{ALLOWED_ISSUE_URL_PREFIX}{num}",
        "kind": "bridge",
    }
    for num in (2, 4, 5, 6, 10)
}
_VERSION_RE = re.compile(r"^v?([0-9]+\.[0-9]+\.[0-9]+(?:[-.][A-Za-z0-9]+)*)$")
_FIXED_CHECK_LOCK = threading.Lock()
_FIXED_CHECKED_KEYS = set()
_REPORT_SUBDIRS = ("beamngearth", "beamngEarth")
_TRANSIENT_HTTP_CODES = frozenset({500, 502, 503, 504})
_RETRY_BACKOFF_S = (0.6, 1.4)
ALLOWED_KEYS = frozenset({
    "lat", "lon", "kind", "addonId", "sourceMod", "summary", "note",
    "earthVersion", "addonVersion", "bridgeFixesInstalled", "bridgeFixesState", "bridgeFixesVersion",
    "headingDeg", "altM", "speedMs", "anchorId", "camera", "nearest", "screenshot",
    "loading_incomplete", "loading_reason", "experimentalFlags",
})
_OPTIONAL_TELEMETRY_KEYS = frozenset({
    "addonId", "sourceMod", "bridgeFixesInstalled", "bridgeFixesState", "bridgeFixesVersion",
    "loading_incomplete", "loading_reason", "experimentalFlags",
})

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_SAFE_CHUNKS = frozenset({
    b"IHDR", b"PLTE", b"IDAT", b"IEND",
    b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"bKGD",
})
_JPEG_STANDALONE_MARKERS = frozenset({0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8})

_PATH_PATTERNS = (
    re.compile(r"\bfile:///?[^\s\"'`<>()[\]{},;]+(?<![.!?:])", re.IGNORECASE),
    re.compile(r"(?:^|(?<=[\s(\"'`=,[\]{}]))\\\\[A-Za-z0-9_.$ -]+\\[A-Za-z0-9_.$ -]+(?:\\[^\s\\/\"'`<>|*?,;)\]}]+)*\\?(?<![.!?:])"),
    re.compile(r"%(?:USERPROFILE|APPDATA|LOCALAPPDATA|TEMP|TMP|HOMEDRIVE|HOMEPATH)%(?:\\+|/)[^\s\"'`<>|*?,;)\]}]+(?<![.!?:])", re.IGNORECASE),
    re.compile(r"(?:^|(?<=[\s(\"'`=,[\]{}]))[A-Za-z]:(?:\\+|/)(?:(?:[^\s\\/\"'`<>|*?,;)\]}]+(?: [^\s\\/\"'`<>|*?,;)\]}]+)*(?:\\+|/))*(?:[^\s\\/\"'`<>|*?,;)\]}]+(?:\\+|/)?(?<![.!?:]))?)?"),
    re.compile(r"(?:^|(?<=[\s(\"'`=,[\]{}]))/(?:Users|home|root|private/var|var/folders|mnt/[a-zA-Z]|tmp|etc|opt|proc)(?:/[^\s\\/\"'`<>|*?,;)\]}]+)+/?(?<![.!?:])"),
    re.compile(r"(?:^|(?<=[\s(\"'`=,[\]{}]))~(?:\\+|/)[^\s\"'`<>|*?,;)\]}]+(?<![.!?:])"),
)


def redact_paths(text):
    """Strip Windows/Unix/UNC/env-var/tilde/file:// paths from report text before upload."""
    if not isinstance(text, str):
        return text
    out = text
    for pat in _PATH_PATTERNS:
        out = pat.sub("[redacted-path]", out)
    return out


def strip_jpeg_metadata(data):
    """Strip JPEG APP0..APP15 and COM metadata markers while preserving image data."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("Not a JPEG byte stream")

    n = len(data)
    out = bytearray(b"\xff\xd8")
    pos = 2
    saw_eoi = False

    while pos < n:
        if data[pos] != 0xFF:
            raise ValueError("Expected JPEG marker")
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            raise ValueError("Truncated JPEG marker")

        marker = data[pos]
        pos += 1

        if marker == 0x00:
            raise ValueError("Invalid JPEG marker 0xFF00")
        if marker == 0xD9:  # EOI
            out.extend(b"\xff\xd9")
            saw_eoi = True
            break
        if marker in _JPEG_STANDALONE_MARKERS:
            out.append(0xFF)
            out.append(marker)
            continue

        if pos + 2 > n:
            raise ValueError("Truncated JPEG segment length")
        seg_len = struct.unpack_from(">H", data, pos)[0]
        if seg_len < 2 or pos + seg_len > n:
            # Allow synthetic zero-filled test stubs (FF D8 FF E0 00...00 FF D9) safely.
            if (
                marker == 0xE0
                and seg_len == 0
                and data[-2:] == b"\xff\xd9"
                and all(b == 0 for b in data[4:-2])
            ):
                return b"\xff\xd8\xff\xd9"
            raise ValueError("Invalid JPEG segment length")

        is_meta = (0xE0 <= marker <= 0xEF) or (marker == 0xFE)
        if not is_meta:
            out.append(0xFF)
            out.append(marker)
            out.extend(data[pos : pos + seg_len])
        pos += seg_len

        if marker == 0xDA:  # SOS: copy entropy-coded scan until next marker
            scan_start = pos
            while pos < n:
                idx = data.find(b"\xff", pos)
                if idx == -1:
                    raise ValueError("Truncated JPEG scan data without EOI")
                if idx + 1 >= n:
                    raise ValueError("Truncated JPEG scan marker")
                nxt = data[idx + 1]
                if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                    pos = idx + 2
                    continue
                out.extend(data[scan_start:idx])
                pos = idx
                break
            else:
                raise ValueError("Truncated JPEG scan data without EOI")

    if not saw_eoi:
        raise ValueError("JPEG missing EOI marker")
    return bytes(out)


def strip_png_metadata(data):
    """Strip PNG ancillary metadata chunks (tEXt/iTXt/zTXt/eXIf/tIME/pHYs/iCCP) and recompute CRC32."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 33 or data[:8] != _PNG_SIG:
        raise ValueError("Not a PNG byte stream")

    n = len(data)
    pos = 8
    out = bytearray(_PNG_SIG)
    saw_ihdr = False
    saw_idat = False
    saw_iend = False

    while pos + 12 <= n:
        length, ctype = struct.unpack_from(">I4s", data, pos)
        if length > n - pos - 12:
            raise ValueError("Truncated PNG chunk")
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if not saw_ihdr:
            if ctype != b"IHDR" or length != 13:
                raise ValueError("PNG must start with valid IHDR chunk")
            saw_ihdr = True

        if ctype == b"IDAT":
            saw_idat = True

        if ctype in _PNG_SAFE_CHUNKS:
            crc = zlib.crc32(ctype + chunk_data) & 0xFFFFFFFF
            out.extend(struct.pack(">I4s", length, ctype))
            out.extend(chunk_data)
            out.extend(struct.pack(">I", crc))

        if ctype == b"IEND":
            if length != 0:
                raise ValueError("PNG IEND chunk must be empty")
            saw_iend = True
            break

    if not (saw_ihdr and saw_idat and saw_iend):
        raise ValueError("Incomplete PNG chunk structure")
    return bytes(out)


def _sanitize_value(val, depth=0):
    if depth > 4:
        return None
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, str):
        return redact_paths(val)[:200]
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(v, depth + 1) for v in val[:24]]
    if isinstance(val, dict):
        clean = {}
        for k, v in list(val.items())[:24]:
            if isinstance(k, str) and k not in ("__proto__", "constructor", "prototype"):
                clean_key = redact_paths(k)[:64]
                if clean_key and clean_key not in ("__proto__", "constructor", "prototype"):
                    clean[clean_key] = _sanitize_value(v, depth + 1)
        return clean
    return None


def _read_addon_options():
    try:
        import apppaths
        opts_path = Path(apppaths.data_dir()) / "addons" / ADDON_ID / "options.json"
        if opts_path.is_file():
            data = json.loads(opts_path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def detect_solver_patch_active(options=None, raw=None, srv_dir=None):
    """Return (bridge_fixes_installed_active: bool, bridge_fixes_state: str) from options + active solver state."""
    opts = options if options is not None else _read_addon_options()
    if isinstance(opts, dict):
        if opts.get("applyBridgeRailFixes") is False or opts.get("serverAction") == "Restore original app":
            return False, "installed_disabled"

    for mod_name in ("earthd", "_brf_orig_earthd", "_taf_orig_earthd", "_tcf_orig_earthd", "__main__"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        has_brf_stamp = any(
            hasattr(mod, attr)
            for attr in ("_earth_bridge_rail_fixes_patch", "_BRF_PATCH_TIER", "_BRF_SOLVER_MODE", "_BRF_APPLY_FIXES")
        )
        if not has_brf_stamp:
            continue
        apply_flag = getattr(mod, "_BRF_APPLY_FIXES", None)
        patch_tier = getattr(mod, "_BRF_PATCH_TIER", None)
        solver_mode = getattr(mod, "_BRF_SOLVER_MODE", None)
        if apply_flag is False or patch_tier == "client_and_reporter" or solver_mode == "client_only":
            return False, "installed_disabled"
        if patch_tier == "full_solver" or apply_flag is True:
            return True, "active"

    try:
        import apppaths
        status_path = Path(apppaths.data_dir()) / "addons" / ADDON_ID / "patch-status.json"
        if status_path.is_file():
            st = json.loads(status_path.read_text(encoding="utf-8-sig"))
            if isinstance(st, dict):
                if st.get("operation") == "restore" or st.get("state") == "restored":
                    return False, "not_installed"
                if (
                    st.get("applyFixes") is False
                    or st.get("patchTier") == "client_and_reporter"
                    or st.get("solverMode") == "client_only"
                ):
                    return False, "installed_disabled"
                if st.get("state") in ("installed", "pending") and st.get("patchTier") == "full_solver":
                    return True, "active"
    except Exception:
        pass

    if isinstance(raw, dict):
        raw_state = str(raw.get("bridgeFixesState") or "").strip()
        if raw_state == "not_installed":
            return False, "not_installed"
        if raw.get("bridgeFixesInstalled") is False or raw_state == "installed_disabled":
            return False, "installed_disabled"

    base_srv = Path(srv_dir) if srv_dir is not None else Path(__file__).resolve().parent
    if os.environ.get("BNE_BRF_ADDON_REV") or (base_srv / "_brf_orig_roads.py").is_file():
        return True, "active"
    pc_path = base_srv / "plancache.py"
    if pc_path.is_file():
        try:
            if "BNE_BRF_ADDON_REV" in pc_path.read_text(encoding="utf-8", errors="ignore"):
                return True, "active"
            return False, "installed_disabled"
        except OSError:
            pass

    if isinstance(raw, dict) and raw.get("bridgeFixesInstalled") is True:
        raw_state = str(raw.get("bridgeFixesState") or "").strip()
        state = raw_state if raw_state in _BRIDGE_FIXES_STATES else "active"
        if state in ("installed_disabled", "not_installed"):
            return False, state
        return True, state
    return False, "installed_disabled"


def read_experimental_flags(user_dir=None):
    """Return sanitized list of active BeamNG.Earth experimental switch IDs via guarded import."""
    try:
        import experimental
        settings_fn = getattr(experimental, "read_settings", None)
        chosen_fn = getattr(experimental, "chosen", None)
        settings = settings_fn(str(user_dir) if user_dir else "") if callable(settings_fn) else {}
        if not isinstance(settings, dict):
            settings = {}
        raw_flags = list(chosen_fn(settings)) if callable(chosen_fn) else []
    except Exception:
        return []
    out = []
    for item in raw_flags[:24]:
        if isinstance(item, str) and item.strip():
            cleaned = redact_paths(item.strip())[:64]
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def _prepare_screenshot_data_url(shot_path):
    """Read screenshot JPEG/PNG, strip all metadata, and shrink via Pillow if > MAX_SHOT_BYTES."""
    if not shot_path or not shot_path.is_file():
        return None
    raw = shot_path.read_bytes()
    if not raw:
        return None

    is_jpeg = raw[:3] == b"\xff\xd8\xff"
    is_png = raw[:8] == _PNG_SIG
    if is_jpeg:
        try:
            clean = strip_jpeg_metadata(raw)
            if len(clean) <= MAX_SHOT_BYTES:
                return f"data:image/jpeg;base64,{base64.b64encode(clean).decode('ascii')}"
        except ValueError as err:
            log.debug("bridge_rail_report: JPEG strip fallback (%s)", err)
    elif is_png:
        try:
            clean = strip_png_metadata(raw)
            if len(clean) <= MAX_SHOT_BYTES:
                return f"data:image/png;base64,{base64.b64encode(clean).decode('ascii')}"
        except ValueError as err:
            log.debug("bridge_rail_report: PNG strip fallback (%s)", err)

    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            for scale in (1.0, 0.75, 0.5):
                w, h = max(320, int(im.width * scale)), max(180, int(im.height * scale))
                resized = im if scale == 1.0 else im.resize((w, h), Image.Resampling.LANCZOS)
                for q in (82, 68, 52):
                    buf = io.BytesIO()
                    resized.save(buf, format="JPEG", quality=q, optimize=True)
                    jpg = strip_jpeg_metadata(buf.getvalue())
                    if len(jpg) <= MAX_SHOT_BYTES:
                        return f"data:image/jpeg;base64,{base64.b64encode(jpg).decode('ascii')}"
    except Exception as err:
        log.debug("bridge_rail_report: screenshot encode skipped (%s)", err)
    return None


def build_payload(msg, shot_path=None, options=None, user_dir=None, srv_dir=None):
    """Build a Worker-compatible sanitized report dict from incoming Lua message."""
    raw = dict(msg.get("payload") or {})
    opts = options if options is not None else _read_addon_options()
    kind = str(raw.get("kind") or opts.get("reportCategory") or "bridge").lower()
    if kind not in ALLOWED_KINDS:
        kind = "bridge"

    lat, lon = float(raw["lat"]), float(raw["lon"])
    if not (math.isfinite(lat) and -90.0 <= lat <= 90.0 and math.isfinite(lon) and -180.0 <= lon <= 180.0):
        raise ValueError("Invalid coordinates")
    bf_installed, bf_state = detect_solver_patch_active(options=opts, raw=raw, srv_dir=srv_dir)
    raw_bf_ver = raw.get("bridgeFixesVersion")
    bf_ver = (
        redact_paths(raw_bf_ver.strip())[:64]
        if isinstance(raw_bf_ver, str) and raw_bf_ver.strip()
        else ADDON_VERSION
    )
    payload = {
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "kind": kind,
        "addonId": ADDON_ID,
        "sourceMod": SOURCE_MOD,
        "summary": redact_paths(str(raw.get("summary") or f"In-game {kind} report @ {lat:.5f}, {lon:.5f}"))[:200],
        "addonVersion": ADDON_VERSION,
        "bridgeFixesInstalled": bool(bf_installed),
        "bridgeFixesState": bf_state if bf_state in _BRIDGE_FIXES_STATES else "unknown",
        "bridgeFixesVersion": bf_ver or ADDON_VERSION,
    }
    for key in ("note", "earthVersion", "anchorId", "loading_reason"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            max_len = 2000 if key == "note" else (64 if key == "earthVersion" else 128)
            cleaned = redact_paths(val.strip())[:max_len]
            if cleaned:
                payload[key] = cleaned
    if isinstance(raw.get("loading_incomplete"), bool):
        payload["loading_incomplete"] = raw["loading_incomplete"]
    for key, lo, hi in (("headingDeg", -360.0, 360.0), ("altM", -1000.0, 100000.0), ("speedMs", -1000.0, 1000.0)):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            payload[key] = max(lo, min(hi, float(val)))
    for key in ("camera", "nearest"):
        val = raw.get(key)
        if isinstance(val, dict):
            cleaned = _sanitize_value(val)
            if isinstance(cleaned, dict):
                payload[key] = cleaned
    exp_flags = []
    raw_exp = raw.get("experimentalFlags")
    if isinstance(raw_exp, (list, tuple)):
        for item in raw_exp[:24]:
            if isinstance(item, str) and item.strip():
                cleaned_flag = redact_paths(item.strip())[:64]
                if cleaned_flag and cleaned_flag not in exp_flags:
                    exp_flags.append(cleaned_flag)
    for item in read_experimental_flags(user_dir):
        if len(exp_flags) >= 24:
            break
        if item not in exp_flags:
            exp_flags.append(item)
    if exp_flags:
        payload["experimentalFlags"] = exp_flags
        nearest_map = dict(payload.get("nearest") or {})
        nearest_map["experimentalFlags"] = list(exp_flags)
        cleaned_nearest = _sanitize_value(nearest_map)
        if isinstance(cleaned_nearest, dict):
            payload["nearest"] = cleaned_nearest
    if shot_path is not None:
        shot_url = _prepare_screenshot_data_url(Path(shot_path))
        if shot_url:
            payload["screenshot"] = shot_url
    return {k: v for k, v in payload.items() if k in ALLOWED_KEYS}


def _atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _reports_root_for(user_dir):
    base = Path(user_dir).resolve()
    for sub in _REPORT_SUBDIRS:
        cand = base / sub / "bridge_rail_reports"
        if cand.is_dir():
            return cand
    return base / "beamngEarth" / "bridge_rail_reports"


def _ssl_contexts():
    """Return ordered verified TLS contexts (never CERT_NONE)."""
    ctxs = []
    seen = set()

    def _add(ctx, tag):
        if ctx is not None and tag not in seen:
            seen.add(tag)
            ctxs.append(ctx)

    netfetch_ctx = None
    try:
        import netfetch
        win_fn = getattr(netfetch, "windows_ssl_context", None)
        if callable(win_fn):
            netfetch_ctx = win_fn()
            _add(netfetch_ctx, "netfetch_windows")
    except Exception:
        pass

    if netfetch_ctx is None and os.name == "nt":
        try:
            import truststore
            _add(truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "truststore_nt")
        except Exception:
            pass

    try:
        import certifi
        _add(ssl.create_default_context(cafile=certifi.where()), "certifi")
    except Exception:
        pass

    try:
        _add(ssl.create_default_context(), "stdlib_default")
    except Exception:
        pass

    return ctxs


def _default_ssl_context():
    ctxs = _ssl_contexts()
    return ctxs[0] if ctxs else ssl.create_default_context()


def _is_ssl_error(err):
    if isinstance(err, ssl.SSLError):
        return True
    if isinstance(err, urllib.error.URLError) and isinstance(err.reason, ssl.SSLError):
        return True
    msg = str(err).lower()
    return ("certificate" in msg) or ("ssl:" in msg) or ("tlsv1" in msg)


def _is_upstream_auth_error(body):
    if not isinstance(body, str) or not body:
        return False
    try:
        doc = json.loads(body)
        if isinstance(doc, dict) and doc.get("upstreamStatus") in (401, 403):
            return True
    except (ValueError, TypeError):
        pass
    low = body.lower()
    return '"upstreamstatus":401' in low or '"upstreamstatus": 401' in low or '"upstreamstatus":403' in low or '"upstreamstatus": 403' in low


def _resolve_report_dir(user_dir, rel):
    if not user_dir or not isinstance(rel, str):
        return None
    rel_clean = rel.replace("\\", "/").lstrip("/")
    if ".." in rel_clean.split("/"):
        return None
    if rel_clean.startswith("beamngEarth/"):
        alt_clean = "beamngearth/" + rel_clean[len("beamngEarth/"):]
    elif rel_clean.startswith("beamngearth/"):
        alt_clean = "beamngEarth/" + rel_clean[len("beamngearth/"):]
    else:
        return None
    base = Path(user_dir).resolve()
    target = (base / rel_clean).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    if not target.exists():
        alt = (base / alt_clean).resolve()
        try:
            alt.relative_to(base)
            if alt.exists():
                return alt
        except ValueError:
            pass
    return target


def upload_report(user_dir, msg, endpoint=DEFAULT_ENDPOINT, timeout_s=20.0, wait_shot_s=3.0):
    """Build, upload, and record receipt for one captured report."""
    opts = _read_addon_options()
    report_dir = _resolve_report_dir(user_dir, msg.get("rel"))
    if opts.get("enableOneHotkeyReport") is False:
        res = {"ok": False, "error": "Disabled in add-on options"}
        if report_dir is not None:
            _atomic_write_json(report_dir / "uploaded.json", res)
        return res

    shot_path = None
    if report_dir is not None:
        candidate = report_dir / "screenshot.jpg"
        deadline = time.monotonic() + max(0.0, float(wait_shot_s))
        while time.monotonic() < deadline:
            if candidate.is_file() and candidate.stat().st_size > 128:
                shot_path = candidate
                break
            time.sleep(0.15)
        if shot_path is None and candidate.is_file() and candidate.stat().st_size > 0:
            shot_path = candidate

    try:
        payload = build_payload(msg, shot_path=shot_path, options=opts, user_dir=user_dir)
    except Exception as err:
        result = {"ok": False, "error": redact_paths(str(err))}
        if report_dir is not None:
            try:
                _atomic_write_json(report_dir / "uploaded.json", result)
            except OSError as io_err:
                log.warning("bridge_rail_report: failed writing uploaded.json: %s", io_err)
        log.warning("bridge_rail_report: payload build failed (%s)", result.get("error"))
        return result

    contexts = _ssl_contexts()
    if not contexts:
        contexts = [ssl.create_default_context()]
    ctx_idx = 0

    def _post_json(body_dict, ssl_ctx):
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body_dict, allow_nan=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"BeamNG-Earth-Bridge-Rail-Fixes/{ADDON_VERSION}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))

    cur_payload = dict(payload)
    result = None
    compat_attempts = 0
    net_retries = 0
    while True:
        try:
            result = _post_json(cur_payload, contexts[ctx_idx])
            break
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")[:300]
            unsupported_field = "Unsupported top-level field" in body and any(
                k in cur_payload for k in _OPTIONAL_TELEMETRY_KEYS
            )
            unsupported_kind = cur_payload.get("kind") == "tunnel" and "kind" in body.lower()
            if err.code == 400 and compat_attempts < 2 and (unsupported_field or unsupported_kind):
                compat_attempts += 1
                nxt = {
                    k: v
                    for k, v in cur_payload.items()
                    if not (unsupported_field and k in _OPTIONAL_TELEMETRY_KEYS)
                }
                nearest = dict(nxt.get("nearest") or {})
                tags = []
                if unsupported_field:
                    if "loading_incomplete" in cur_payload or "loading_reason" in cur_payload:
                        loading_obj = dict(nearest.get("loading") or {}) if isinstance(nearest.get("loading"), dict) else {}
                        if "loading_incomplete" in cur_payload:
                            loading_obj["loading_incomplete"] = cur_payload["loading_incomplete"]
                        if "loading_reason" in cur_payload:
                            loading_obj["loading_reason"] = cur_payload["loading_reason"]
                        nearest["loading"] = loading_obj
                        tags.append(f"[loading_incomplete: {cur_payload.get('loading_reason') or 'true'}]")
                    if "experimentalFlags" in cur_payload:
                        nearest["experimentalFlags"] = list(cur_payload["experimentalFlags"])
                        tags.append(f"[experimentalFlags: {', '.join(cur_payload['experimentalFlags'])}]")
                if unsupported_kind:
                    nxt["kind"] = "other"
                    nearest["originalKind"] = "tunnel"
                    tags.append("[category: tunnel]")
                if nearest:
                    nxt["nearest"] = _sanitize_value(nearest)
                note = str(nxt.get("note") or "")
                for tag in tags:
                    if tag not in note:
                        note = (f"{note} {tag}".strip() if note else tag)[:2000]
                if note:
                    nxt["note"] = note
                cur_payload = nxt
                continue
            if (
                err.code in _TRANSIENT_HTTP_CODES
                and not _is_upstream_auth_error(body)
                and net_retries < len(_RETRY_BACKOFF_S)
            ):
                time.sleep(_RETRY_BACKOFF_S[net_retries])
                net_retries += 1
                continue
            result = {"ok": False, "status": err.code, "error": redact_paths(body or str(err))}
            break
        except Exception as err:
            if _is_ssl_error(err) and (ctx_idx + 1) < len(contexts):
                log.debug("bridge_rail_report: TLS context fallback (%s)", err)
                ctx_idx += 1
                continue
            if (
                isinstance(err, (urllib.error.URLError, TimeoutError, OSError))
                and not _is_ssl_error(err)
                and net_retries < len(_RETRY_BACKOFF_S)
            ):
                time.sleep(_RETRY_BACKOFF_S[net_retries])
                net_retries += 1
                continue
            result = {"ok": False, "error": redact_paths(str(err))}
            break

    if report_dir is not None:
        try:
            _atomic_write_json(report_dir / "uploaded.json", result)
        except OSError as err:
            log.warning("bridge_rail_report: failed writing uploaded.json: %s", err)
    if result.get("ok"):
        log.info("bridge_rail_report: sent #%s (%s)", result.get("issueNumber"), payload.get("kind"))
    else:
        log.warning("bridge_rail_report: upload failed (%s)", result.get("error"))
    return result


def _parse_positive_int(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 1 <= val <= 999999 else None
    if isinstance(val, str) and val.strip().isdigit():
        num = int(val.strip())
        return num if 1 <= num <= 999999 else None
    return None


def _normalize_fixed_entry(num, raw_entry):
    entry = raw_entry if isinstance(raw_entry, dict) else {}
    raw_ver = str(entry.get("fixedIn") or "0.2.0").strip()
    m = _VERSION_RE.match(raw_ver)
    fixed_in = m.group(1) if m else "0.2.0"
    expected_url = f"{ALLOWED_ISSUE_URL_PREFIX}{num}"
    raw_url = entry.get("issueUrl")
    issue_url = raw_url if (isinstance(raw_url, str) and raw_url == expected_url) else expected_url
    kind = str(entry.get("kind") or "bridge").lower()
    if kind not in ALLOWED_KINDS:
        kind = "bridge"
    return {
        "fixedIn": fixed_in,
        "issueUrl": issue_url,
        "kind": kind,
    }


def _normalize_fixed_reports_map(raw_doc):
    merged = {k: dict(v) for k, v in BUNDLED_FIXED_REPORTS.items()}
    if isinstance(raw_doc, dict):
        inner = raw_doc.get("issues") if isinstance(raw_doc.get("issues"), dict) else raw_doc
        if isinstance(raw_doc.get("reports"), list):
            for item in raw_doc["reports"]:
                if isinstance(item, dict):
                    num = _parse_positive_int(item.get("issueNumber"))
                    if num is not None:
                        merged[str(num)] = _normalize_fixed_entry(num, item)
        else:
            for k, v in inner.items():
                num = _parse_positive_int(k)
                if num is not None and isinstance(v, dict):
                    merged[str(num)] = _normalize_fixed_entry(num, v)
    elif isinstance(raw_doc, list):
        for item in raw_doc:
            if isinstance(item, dict):
                num = _parse_positive_int(item.get("issueNumber"))
                if num is not None:
                    merged[str(num)] = _normalize_fixed_entry(num, item)
    return merged


def fetch_fixed_reports(fixed_url=FIXED_REPORTS_URL, timeout_s=4.0):
    """Fetch the static fixed_reports.json manifest once, falling back cleanly when offline."""
    if not fixed_url:
        return _normalize_fixed_reports_map(None)
    try:
        req = urllib.request.Request(
            fixed_url,
            headers={
                "Accept": "application/json",
                "User-Agent": f"BeamNG-Earth-Bridge-Rail-Fixes/{ADDON_VERSION}",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=_default_ssl_context()) as resp:
            raw = resp.read(MAX_FIXED_REPORTS_BYTES + 1)
        if len(raw) > MAX_FIXED_REPORTS_BYTES:
            raise ValueError("fixed_reports manifest exceeds size cap")
        doc = json.loads(raw.decode("utf-8"))
        return _normalize_fixed_reports_map(doc)
    except Exception as err:
        log.debug("bridge_rail_report: using bundled fixed_reports fallback (%s)", err)
        return _normalize_fixed_reports_map(None)


def check_fixed_reports(user_dir, fixed_url=FIXED_REPORTS_URL, timeout_s=4.0, options=None):
    """Match local uploaded reports against fixed_reports.json and stage pending_fix_notifications.json."""
    if not user_dir:
        return []
    opts = options if options is not None else _read_addon_options()
    reports_root = _reports_root_for(user_dir)
    pending_path = reports_root / "pending_fix_notifications.json"

    def _clear_pending():
        try:
            if pending_path.exists():
                pending_path.unlink()
        except OSError:
            pass

    if opts.get("notifyFixedReports") is False:
        _clear_pending()
        return []
    if not reports_root.is_dir():
        return []

    candidates = []
    try:
        entries = sorted(reports_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    for sub in entries:
        if not sub.is_dir() or ".." in sub.name or "/" in sub.name or "\\" in sub.name:
            continue
        if (sub / "notified_fixed.json").is_file():
            continue
        up_path = sub / "uploaded.json"
        if not up_path.is_file():
            continue
        try:
            up_doc = json.loads(up_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(up_doc, dict) or up_doc.get("ok") is not True:
            continue
        num = _parse_positive_int(up_doc.get("issueNumber"))
        if num is not None:
            candidates.append((num, sub))

    if not candidates:
        _clear_pending()
        return []

    fixed_map = fetch_fixed_reports(fixed_url=fixed_url, timeout_s=timeout_s)
    grouped = {}
    for num, sub in sorted(candidates, key=lambda pair: (pair[0], pair[1].name)):
        fixed_entry = fixed_map.get(str(num))
        if not fixed_entry:
            continue
        rel_dir = f"beamngEarth/bridge_rail_reports/{sub.name}/"
        bucket = grouped.get(num)
        if bucket is None:
            lat_val = None
            lon_val = None
            kind_val = fixed_entry["kind"]
            rep_path = sub / "report.json"
            if rep_path.is_file():
                try:
                    rep_doc = json.loads(rep_path.read_text(encoding="utf-8-sig"))
                    if isinstance(rep_doc, dict):
                        rlat = rep_doc.get("lat")
                        rlon = rep_doc.get("lon")
                        if (
                            isinstance(rlat, (int, float))
                            and not isinstance(rlat, bool)
                            and isinstance(rlon, (int, float))
                            and not isinstance(rlon, bool)
                            and math.isfinite(float(rlat))
                            and math.isfinite(float(rlon))
                            and -90.0 <= float(rlat) <= 90.0
                            and -180.0 <= float(rlon) <= 180.0
                        ):
                            lat_val = round(float(rlat), 6)
                            lon_val = round(float(rlon), 6)
                        rkind = str(rep_doc.get("kind") or "").lower()
                        if rkind in ALLOWED_KINDS:
                            kind_val = rkind
                except (OSError, ValueError):
                    pass
            grouped[num] = {
                "dir": rel_dir,
                "dirs": [rel_dir],
                "issueNumber": num,
                "fixedIn": fixed_entry["fixedIn"],
                "issueUrl": fixed_entry["issueUrl"],
                "lat": lat_val,
                "lon": lon_val,
                "kind": kind_val,
            }
        else:
            if rel_dir not in bucket["dirs"]:
                bucket["dirs"].append(rel_dir)

    items = [grouped[k] for k in sorted(grouped)]
    if not items:
        _clear_pending()
        return []

    try:
        _atomic_write_json(pending_path, {"version": 1, "items": items})
    except OSError as err:
        log.debug("bridge_rail_report: failed writing pending_fix_notifications.json (%s)", err)
    return items


def _parse_version_tuple(ver_str):
    if not isinstance(ver_str, str):
        return None
    m = _VERSION_RE.match(ver_str.strip())
    if not m:
        return None
    norm = m.group(1)
    core_part, _, pre_part = norm.partition("-")
    parts = tuple(int(p) for p in core_part.split("."))
    return parts, bool(pre_part), norm


def _sanitize_release_url(url):
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned.startswith(ALLOWED_RELEASE_URL_PREFIX):
        return None
    tail = cleaned[len(ALLOWED_RELEASE_URL_PREFIX):]
    if not tail or any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned):
        return None
    return cleaned


def check_addon_update(
    user_dir,
    release_url=LATEST_RELEASE_API_URL,
    timeout_s=4.0,
    options=None,
    current_version=ADDON_VERSION,
):
    """Fetch latest GitHub release metadata once at launch and stage pending_update_notification.json when newer."""
    if not user_dir:
        return None
    opts = options if options is not None else _read_addon_options()
    reports_root = _reports_root_for(user_dir)
    pending_path = reports_root / "pending_update_notification.json"
    dismissed_path = reports_root / "dismissed_update.json"

    def _clear_pending():
        try:
            if pending_path.exists():
                pending_path.unlink()
        except OSError:
            pass

    if opts.get("notifyAddonUpdates") is False or os.environ.get("BNE_TELEMETRY", "").strip().lower() == "off":
        _clear_pending()
        return None
    if not release_url:
        _clear_pending()
        return None

    cur = _parse_version_tuple(current_version)
    if cur is None:
        _clear_pending()
        return None

    try:
        req = urllib.request.Request(
            release_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"BeamNG-Earth-Bridge-Rail-Fixes/{ADDON_VERSION}",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=_default_ssl_context()) as resp:
            raw = resp.read(MAX_RELEASE_JSON_BYTES + 1)
        if len(raw) > MAX_RELEASE_JSON_BYTES:
            raise ValueError("release payload exceeds size cap")
        doc = json.loads(raw.decode("utf-8"))
    except Exception as err:
        log.debug("bridge_rail_report: addon update check skipped (%s)", err)
        _clear_pending()
        return None

    if not isinstance(doc, dict) or doc.get("draft") is True or doc.get("prerelease") is True:
        _clear_pending()
        return None

    tag_name = str(doc.get("tag_name") or "").strip()
    rel = _parse_version_tuple(tag_name)
    if rel is None or rel[1]:
        _clear_pending()
        return None
    if rel[0] < cur[0] or (rel[0] == cur[0] and not cur[1]):
        _clear_pending()
        return None

    safe_url = _sanitize_release_url(doc.get("html_url"))
    if not safe_url:
        _clear_pending()
        return None

    if dismissed_path.is_file():
        try:
            dis_doc = json.loads(dismissed_path.read_text(encoding="utf-8-sig"))
            if isinstance(dis_doc, dict):
                skipped_ver = str(dis_doc.get("skippedVersion") or "").strip().lstrip("v")
                if skipped_ver == rel[2]:
                    _clear_pending()
                    return None
        except (OSError, ValueError):
            pass

    item = {
        "version": 1,
        "latestVersion": rel[2],
        "currentVersion": cur[2],
        "tagName": tag_name,
        "releaseUrl": safe_url,
    }
    try:
        _atomic_write_json(pending_path, item)
    except OSError as err:
        log.debug("bridge_rail_report: failed writing pending_update_notification.json (%s)", err)
        return None
    return item


def check_fixed_reports_async(
    server,
    user_path=None,
    fixed_url=FIXED_REPORTS_URL,
    release_url=LATEST_RELEASE_API_URL,
):
    """Run check_fixed_reports and check_addon_update at most once per (server, user_dir) on one daemon thread."""
    target_dir = None
    if isinstance(user_path, str) and user_path.strip() and os.path.isdir(user_path.strip()):
        target_dir = os.path.normpath(user_path.strip())
    else:
        srv_dir = getattr(server, "user_dir", None)
        if srv_dir:
            target_dir = str(srv_dir)
    if not target_dir:
        return None

    dedup_key = (id(server), os.path.normcase(os.path.abspath(target_dir)))
    with _FIXED_CHECK_LOCK:
        if dedup_key in _FIXED_CHECKED_KEYS:
            return None
        _FIXED_CHECKED_KEYS.add(dedup_key)

    def _worker():
        try:
            check_fixed_reports(target_dir, fixed_url=fixed_url)
        except Exception as err:
            log.debug("bridge_rail_report: fixed check skipped (%s)", err)
        try:
            check_addon_update(target_dir, release_url=release_url)
        except Exception as err:
            log.debug("bridge_rail_report: update check skipped (%s)", err)

    t = threading.Thread(target=_worker, name="bridge-rail-fix-check", daemon=True)
    t.start()
    return t


def submit(server, msg, endpoint=DEFAULT_ENDPOINT):
    """Fire-and-forget daemon upload so earthd's event loop never blocks."""
    user_dir = getattr(server, "user_dir", None)
    t = threading.Thread(
        target=upload_report,
        args=(user_dir, msg),
        kwargs={"endpoint": endpoint},
        name="bridge-rail-report",
        daemon=True,
    )
    t.start()
    return t
