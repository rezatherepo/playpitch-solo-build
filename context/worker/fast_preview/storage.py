"""Hardened standard-library HTTP storage I/O and input validation for PlayPitch fast preview.

Zero third-party HTTP dependencies (uses Python stdlib `urllib.request`, `http.client`, `ssl`,
`ipaddress`, `socket`) so the worker handler does not introduce direct `requests`/`certifi` edges.

Security controls:
  - Configurable trusted storage host allowlist (`PP_TRUSTED_STORAGE_HOSTS`).
  - HTTPS-only in production (`PP_ALLOW_INSECURE_TEST_URLS=1` permits http/loopback in local tests only).
  - Private / link-local / loopback / metadata IP blocking (SSRF protection).
  - Restricted redirects (default `max_redirects=0`; signed object-storage URLs must not redirect).
  - Streaming download byte cap (`PP_MAX_INPUT_IMAGE_BYTES`, default 20 MiB).
  - Pre-decode image dimension & pixel cap (`PP_MAX_INPUT_IMAGE_PIXELS`, default 24 MP) via Pillow.
  - Strict error sanitization: NEVER leaks signed URL query strings, credentials, or HTTP response bodies.
"""

from __future__ import annotations

import fnmatch
import io
import ipaddress
import os
from pathlib import Path
import re
import socket
import ssl
from typing import Iterable
import urllib.error
import urllib.request
from urllib.parse import urlparse, urlunparse

import numpy as np
from PIL import Image, UnidentifiedImageError

DEFAULT_TRUSTED_STORAGE_HOSTS: tuple[str, ...] = (
    "*.r2.cloudflarestorage.com",
    "*.r2.dev",
    "storage.playpitch.app",
    "assets.playpitch.app",
)

DEFAULT_MAX_INPUT_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB
DEFAULT_MAX_INPUT_IMAGE_PIXELS = 24_000_000       # 24 MP (e.g. 6000x4000)
DEFAULT_MAX_INPUT_IMAGE_DIM = 8192                # Max width or height in px
DEFAULT_HTTP_TIMEOUT_SECONDS = 120
_CHUNK_SIZE = 64 * 1024

_URL_QUERY_RE = re.compile(r"(https?://[^\s'\"<>?]+)\?[^\s'\"<>)]+", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(https?://)([^@\s'\"<>]+)@", re.IGNORECASE)


class StorageError(RuntimeError):
    """Sanitized storage / network failure carrying structured code and retryability."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(sanitize_error_message(message))
        self.code = code
        self.message = sanitize_error_message(message)
        self.retryable = retryable


class StorageSecurityError(StorageError):
    """Non-retryable security policy rejection (scheme, host allowlist, SSRF, redirect, or limit)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=False)


def sanitize_url(url: str) -> str:
    """Return `scheme://host[:port]/path` with ALL query strings, fragments, and userinfo removed."""
    try:
        parsed = urlparse(url.strip())
        host = parsed.hostname or ""
        if not host:
            return "<invalid-url>"
        netloc = f"[{host}]" if ":" in host else host
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
        path = parsed.path or "/"
        return urlunparse((parsed.scheme or "https", netloc, path, "", "", ""))
    except Exception:
        return "<redacted-url>"


def sanitize_error_message(text: str, *, max_len: int = 320) -> str:
    """Scrub signed URL query parameters and userinfo from any exception string."""
    # Strip query strings FIRST before introducing angle brackets in userinfo redaction
    cleaned = _URL_QUERY_RE.sub(r"\1?<redacted>", str(text))
    cleaned = _URL_USERINFO_RE.sub(r"\1<redacted>@", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def get_trusted_storage_hosts(override: Iterable[str] | None = None) -> tuple[str, ...]:
    if override is not None:
        hosts = tuple(h.strip().lower() for h in override if h and h.strip())
        return hosts
    raw = os.environ.get("PP_TRUSTED_STORAGE_HOSTS")
    if raw is not None:
        hosts = tuple(h.strip().lower() for h in raw.split(",") if h.strip())
        return hosts
    return DEFAULT_TRUSTED_STORAGE_HOSTS


def _host_matches_allowlist(hostname: str, allowlist: tuple[str, ...]) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host or not allowlist:
        return False
    for pattern in allowlist:
        pat = pattern.strip().lower().rstrip(".")
        if not pat:
            continue
        if pat.startswith("*."):
            suffix = pat[1:]  # ".example.com"
            if host.endswith(suffix) and len(host) > len(suffix):
                return True
        elif fnmatch.fnmatchcase(host, pat):
            return True
    return False


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _check_host_ip_safety(hostname: str, *, resolve_dns: bool, allow_insecure_test: bool) -> None:
    if allow_insecure_test:
        return
    # 1. Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None
    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise StorageSecurityError(
                "STORAGE_HOST_FORBIDDEN",
                f"Direct private/internal IP storage host is forbidden: {hostname}",
            )
        return

    # 2. Optional DNS resolution check before network connect
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise StorageError(
                "STORAGE_DNS_FAILED",
                f"Could not resolve storage host {hostname}: {exc.strerror or type(exc).__name__}",
                retryable=True,
            ) from exc
        for info in infos:
            addr_str = info[4][0]
            try:
                ip_obj = ipaddress.ip_address(addr_str.split("%")[0])
            except ValueError:
                continue
            if _is_forbidden_ip(ip_obj):
                raise StorageSecurityError(
                    "STORAGE_SSRF_BLOCKED",
                    f"Storage host {hostname} resolved to forbidden internal/private network address",
                )


def validate_storage_url(
    url: object,
    field_name: str,
    *,
    trusted_hosts: Iterable[str] | None = None,
    allow_insecure_test_urls: bool | None = None,
    resolve_dns: bool = False,
) -> str:
    """Validate URL scheme, syntax, userinfo absence, trusted host allowlist, and IP safety."""
    if not isinstance(url, str) or not url.strip():
        raise StorageSecurityError("INVALID_STORAGE_URL", f"{field_name} must be a non-empty URL string")
    raw = url.strip()
    if any(ord(ch) < 32 or ch in (" ", "\t", "\n", "\r") for ch in raw):
        raise StorageSecurityError("INVALID_STORAGE_URL", f"{field_name} contains disallowed whitespace or control chars")

    parsed = urlparse(raw)
    allow_insecure = (
        allow_insecure_test_urls
        if allow_insecure_test_urls is not None
        else (os.environ.get("PP_ALLOW_INSECURE_TEST_URLS") == "1")
    )
    allowed_schemes = ("https", "http") if allow_insecure else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise StorageSecurityError(
            "INSECURE_STORAGE_URL",
            f"{field_name} must use {'https or http (test mode)' if allow_insecure else 'https'}",
        )
    if parsed.username is not None or parsed.password is not None:
        raise StorageSecurityError(
            "INVALID_STORAGE_URL",
            f"{field_name} must not embed credentials in URL userinfo",
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise StorageSecurityError("INVALID_STORAGE_URL", f"{field_name} must include a valid host")

    allowlist = get_trusted_storage_hosts(trusted_hosts)
    if not _host_matches_allowlist(hostname, allowlist):
        raise StorageSecurityError(
            "UNTRUSTED_STORAGE_HOST",
            f"{field_name} host {hostname!r} is not in trusted storage host allowlist",
        )

    _check_host_ip_safety(hostname, resolve_dns=resolve_dns, allow_insecure_test=allow_insecure)
    return raw


class _RestrictedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks redirects by default; if max_redirects > 0, re-validates every redirect target."""

    def __init__(
        self,
        *,
        max_redirects: int,
        field_name: str,
        trusted_hosts: Iterable[str] | None,
        allow_insecure_test: bool,
        resolve_dns: bool,
    ) -> None:
        super().__init__()
        self.max_redirects = max_redirects
        self.field_name = field_name
        self.trusted_hosts = trusted_hosts
        self.allow_insecure_test = allow_insecure_test
        self.resolve_dns = resolve_dns
        self.redirects_seen = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirects_seen += 1
        if self.redirects_seen > self.max_redirects:
            raise StorageSecurityError(
                "STORAGE_REDIRECT_BLOCKED",
                f"{self.field_name} redirect blocked (HTTP {code}; max_redirects={self.max_redirects})",
            )
        validate_storage_url(
            newurl,
            f"{self.field_name}.redirect",
            trusted_hosts=self.trusted_hosts,
            allow_insecure_test_urls=self.allow_insecure_test,
            resolve_dns=self.resolve_dns,
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(
    *,
    field_name: str,
    max_redirects: int,
    trusted_hosts: Iterable[str] | None,
    allow_insecure_test: bool,
    resolve_dns: bool,
) -> urllib.request.OpenerDirector:
    ssl_ctx = ssl.create_default_context()
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.HTTPSHandler(context=ssl_ctx),
        _RestrictedRedirectHandler(
            max_redirects=max_redirects,
            field_name=field_name,
            trusted_hosts=trusted_hosts,
            allow_insecure_test=allow_insecure_test,
            resolve_dns=resolve_dns,
        ),
    ]
    if allow_insecure_test:
        handlers.append(urllib.request.HTTPHandler())
    return urllib.request.build_opener(*handlers)


def download_verified_bytes(
    url: str,
    *,
    field_name: str = "inputs.photos[0].url",
    max_bytes: int | None = None,
    timeout_s: float | None = None,
    max_redirects: int = 0,
    trusted_hosts: Iterable[str] | None = None,
    allow_insecure_test_urls: bool | None = None,
    resolve_dns: bool = True,
) -> bytes:
    """Download a storage object with strict host allowlist, redirect blocking, byte limit, and sanitized errors."""
    allow_insecure = (
        allow_insecure_test_urls
        if allow_insecure_test_urls is not None
        else (os.environ.get("PP_ALLOW_INSECURE_TEST_URLS") == "1")
    )
    validated = validate_storage_url(
        url,
        field_name,
        trusted_hosts=trusted_hosts,
        allow_insecure_test_urls=allow_insecure,
        resolve_dns=resolve_dns,
    )
    byte_limit = int(
        max_bytes
        if max_bytes is not None
        else os.environ.get("PP_MAX_INPUT_IMAGE_BYTES", str(DEFAULT_MAX_INPUT_IMAGE_BYTES))
    )
    timeout = float(
        timeout_s
        if timeout_s is not None
        else os.environ.get("PEACH_HTTP_TIMEOUT_SECONDS", str(DEFAULT_HTTP_TIMEOUT_SECONDS))
    )
    safe_target = sanitize_url(validated)
    opener = _build_opener(
        field_name=field_name,
        max_redirects=max_redirects,
        trusted_hosts=trusted_hosts,
        allow_insecure_test=allow_insecure,
        resolve_dns=resolve_dns,
    )
    req = urllib.request.Request(validated, method="GET", headers={"User-Agent": "PlayPitch-FastPreview/3A1"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status != 200:
                raise StorageError(
                    "INPUT_DOWNLOAD_FAILED",
                    f"Download from {safe_target} returned HTTP {status}",
                    retryable=(status >= 500 or status == 429),
                )
            content_len = resp.headers.get("Content-Length")
            if content_len is not None:
                try:
                    declared = int(content_len)
                except ValueError:
                    declared = -1
                if declared > byte_limit:
                    raise StorageSecurityError(
                        "INPUT_TOO_LARGE",
                        f"Input image at {safe_target} exceeds byte limit ({declared} > {byte_limit})",
                    )
            buf = bytearray()
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                if len(buf) + len(chunk) > byte_limit:
                    raise StorageSecurityError(
                        "INPUT_TOO_LARGE",
                        f"Input image download from {safe_target} exceeded maximum size of {byte_limit} bytes",
                    )
                buf.extend(chunk)
            if not buf:
                raise StorageSecurityError("BAD_INPUT", f"Downloaded input from {safe_target} is empty")
            return bytes(buf)
    except StorageError:
        raise
    except urllib.error.HTTPError as exc:
        # NEVER read or embed exc.read() response body!
        status = int(exc.code)
        raise StorageError(
            "INPUT_DOWNLOAD_FAILED",
            f"Download from {safe_target} failed with HTTP {status}",
            retryable=(status >= 500 or status == 429),
        ) from None
    except urllib.error.URLError as exc:
        reason_name = type(exc.reason).__name__ if exc.reason is not None else "URLError"
        raise StorageError(
            "INPUT_DOWNLOAD_FAILED",
            f"Network error downloading {safe_target}: {reason_name}",
            retryable=True,
        ) from None
    except TimeoutError:
        raise StorageError(
            "INPUT_DOWNLOAD_FAILED",
            f"Timed out downloading {safe_target}",
            retryable=True,
        ) from None
    except OSError as exc:
        raise StorageError(
            "INPUT_DOWNLOAD_FAILED",
            f"I/O error downloading {safe_target}: {type(exc).__name__}",
            retryable=True,
        ) from None


def decode_verified_rgb_image(
    raw_bytes: bytes,
    *,
    max_pixels: int | None = None,
    max_dim: int | None = None,
) -> np.ndarray:
    """Safely decode an image to RGB uint8 with strict decompression-bomb pixel & dimension caps."""
    pixel_limit = int(
        max_pixels
        if max_pixels is not None
        else os.environ.get("PP_MAX_INPUT_IMAGE_PIXELS", str(DEFAULT_MAX_INPUT_IMAGE_PIXELS))
    )
    dim_limit = int(
        max_dim
        if max_dim is not None
        else os.environ.get("PP_MAX_INPUT_IMAGE_DIM", str(DEFAULT_MAX_INPUT_IMAGE_DIM))
    )
    if not raw_bytes:
        raise StorageSecurityError("BAD_INPUT", "Input image payload is empty")

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = pixel_limit
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                raise StorageSecurityError("BAD_INPUT", f"Invalid decoded image dimensions: {w}x{h}")
            if w > dim_limit or h > dim_limit:
                raise StorageSecurityError(
                    "INPUT_IMAGE_TOO_LARGE",
                    f"Input image dimensions {w}x{h} exceed limit of {dim_limit}px per side",
                )
            if (w * h) > pixel_limit:
                raise StorageSecurityError(
                    "INPUT_IMAGE_TOO_LARGE",
                    f"Input image pixel count {w * h} exceeds limit of {pixel_limit} pixels",
                )
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise StorageSecurityError("BAD_INPUT", "Decoded input image is not 3-channel RGB")
            return arr.copy()
    except StorageError:
        raise
    except Image.DecompressionBombError:
        raise StorageSecurityError(
            "INPUT_IMAGE_TOO_LARGE",
            f"Input image rejected by decompression bomb limit ({pixel_limit} pixels)",
        ) from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise StorageSecurityError("BAD_INPUT", "Invalid or unsupported identity reference image") from None
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def put_verified_bytes(
    put_url: str,
    content: bytes,
    *,
    content_type: str = "video/mp4",
    field_name: str = "output.putUrl",
    timeout_s: float | None = None,
    max_redirects: int = 0,
    trusted_hosts: Iterable[str] | None = None,
    allow_insecure_test_urls: bool | None = None,
    resolve_dns: bool = True,
) -> None:
    """Upload verified output bytes via HTTP PUT with strict allowlist, redirect blocking, and sanitized errors."""
    allow_insecure = (
        allow_insecure_test_urls
        if allow_insecure_test_urls is not None
        else (os.environ.get("PP_ALLOW_INSECURE_TEST_URLS") == "1")
    )
    validated = validate_storage_url(
        put_url,
        field_name,
        trusted_hosts=trusted_hosts,
        allow_insecure_test_urls=allow_insecure,
        resolve_dns=resolve_dns,
    )
    timeout = float(
        timeout_s
        if timeout_s is not None
        else os.environ.get("PEACH_HTTP_TIMEOUT_SECONDS", str(DEFAULT_HTTP_TIMEOUT_SECONDS))
    )
    safe_target = sanitize_url(validated)
    opener = _build_opener(
        field_name=field_name,
        max_redirects=max_redirects,
        trusted_hosts=trusted_hosts,
        allow_insecure_test=allow_insecure,
        resolve_dns=resolve_dns,
    )
    req = urllib.request.Request(
        validated,
        data=content,
        method="PUT",
        headers={
            "Content-Type": content_type,
            "Content-Length": str(len(content)),
            "User-Agent": "PlayPitch-FastPreview/3A1",
        },
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if status not in (200, 201, 204):
                raise StorageError(
                    "OUTPUT_UPLOAD_FAILED",
                    f"Upload to {safe_target} returned HTTP {status}",
                    retryable=(status >= 500 or status == 429),
                )
    except StorageError:
        raise
    except urllib.error.HTTPError as exc:
        # NEVER leak presigned URL query strings or remote response body!
        status = int(exc.code)
        raise StorageError(
            "OUTPUT_UPLOAD_FAILED",
            f"Upload to {safe_target} failed with HTTP {status}",
            retryable=(status >= 500 or status == 429),
        ) from None
    except urllib.error.URLError as exc:
        reason_name = type(exc.reason).__name__ if exc.reason is not None else "URLError"
        raise StorageError(
            "OUTPUT_UPLOAD_FAILED",
            f"Network error uploading to {safe_target}: {reason_name}",
            retryable=True,
        ) from None
    except TimeoutError:
        raise StorageError(
            "OUTPUT_UPLOAD_FAILED",
            f"Timed out uploading to {safe_target}",
            retryable=True,
        ) from None
    except OSError as exc:
        raise StorageError(
            "OUTPUT_UPLOAD_FAILED",
            f"I/O error uploading to {safe_target}: {type(exc).__name__}",
            retryable=True,
        ) from None
