"""The HTTPS certificate the server serves, and changing it while it runs.

Three sources, in this order: the files OS_SSL_CERTFILE and OS_SSL_KEYFILE name (never touched here), a pair an
admin uploaded in Settings (kept beside the generated one, the key with mode 600), and the self-signed pair
src/ssl_utils.py generates. An uploaded pair is checked before it is kept: a PEM certificate, its unencrypted
private key (RSA or ECDSA), in its validity period, and a pair Python's ssl takes. The running server then makes
a TLS context from the new pair and gives it to each new connection, so it is served without a restart. (Loading a
pair into the context already in use would not do: a context keeps one certificate for each key type, so an RSA and
an EC one would both stay.)
"""

from __future__ import annotations

import ipaddress
import logging
import os
import ssl
import tempfile
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from src import ssl_utils

logger = logging.getLogger("open-speech")

UPLOADED_CERT_NAME = "uploaded-cert.pem"
UPLOADED_KEY_NAME = "uploaded-key.pem"
# A certificate with its chain, or a key: far below this.
MAX_PEM_BYTES = 256 * 1024
# The ECDSA curves browsers take.
CURVES = (ec.SECP256R1, ec.SECP384R1, ec.SECP521R1)
# A certificate that starts this far ahead is taken: clocks differ.
NOT_YET_VALID_SLACK = timedelta(minutes=5)

_lock = threading.Lock()
# The TLS context the running server listens with (src.main.main sets it; None in tests and tools), what makes a
# context as the server's own was made, and the context of the pair in use now when that isn't the first one.
_context: ssl.SSLContext | None = None
_make: Callable[[str, str], ssl.SSLContext] | None = None
_current: ssl.SSLContext | None = None
# Why the uploaded pair isn't the one served: it couldn't be loaded at this start (prepare()).
_unloadable: str | None = None


class CertificateProblem(ValueError):
    """An uploaded certificate or key that can't be used: ``param`` names the field."""

    def __init__(self, param: str, message: str) -> None:
        super().__init__(message)
        self.param = param


def _no_resumption(context: ssl.SSLContext) -> ssl.SSLContext:
    """No session tickets: a client that resumed a session would keep the certificate of the pair before."""
    context.num_tickets = 0
    context.options |= ssl.OP_NO_TICKET
    return context


def _plain_context(cert: str, key: str) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def _pick(ssl_object, _server_name, _listening) -> None:
    """Called for each new connection, with or without a server name: it gets the pair in use now."""
    current = _current
    if current is not None:
        ssl_object.context = current


def serving(context: ssl.SSLContext | None, make: Callable[[str, str], ssl.SSLContext] | None = None) -> None:
    """Keep the running server's TLS context: from now on each new connection asks which pair is in use. ``make``
    builds a context from a certificate and key file as the server built its own."""
    global _context, _make, _current
    _context, _make, _current = context, make, None
    if context is not None:
        _no_resumption(context).sni_callback = _pick


def _dir() -> Path:
    return Path(ssl_utils.DEFAULT_CERT_DIR)


def uploaded_pair() -> tuple[Path, Path]:
    return _dir() / UPLOADED_CERT_NAME, _dir() / UPLOADED_KEY_NAME


def source(settings) -> str:
    """off (plain HTTP), env (OS_SSL_CERTFILE / OS_SSL_KEYFILE), uploaded, or generated."""
    if not settings.os_ssl_enabled:
        return "off"
    if settings.os_ssl_certfile or settings.os_ssl_keyfile:
        return "env"
    cert, key = uploaded_pair()
    return "uploaded" if _unloadable is None and cert.is_file() and key.is_file() else "generated"


def active_pair(settings) -> tuple[str, str]:
    """The certificate and key files the server serves."""
    kind = source(settings)
    if kind == "uploaded":
        cert, key = uploaded_pair()
        return str(cert), str(key)
    return (settings.os_ssl_certfile or ssl_utils.DEFAULT_CERT_FILE,
            settings.os_ssl_keyfile or ssl_utils.DEFAULT_KEY_FILE)


def _loads(cert: str, key: str) -> str | None:
    """Why Python's ssl refuses the pair, or None."""
    try:
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)
    except (ssl.SSLError, OSError, ValueError) as exc:
        return str(exc)
    return None


def prepare(settings) -> tuple[str, str]:
    """At startup: the pair to serve. An uploaded pair that can no longer be loaded is left where it is and the
    generated one is served instead, so a bad file never keeps the server from starting."""
    global _unloadable
    _unloadable = None
    if source(settings) == "uploaded":
        cert, key = active_pair(settings)
        problem = _loads(cert, key)
        if problem is None:
            logger.info("Serving the HTTPS certificate uploaded in Settings: %s", cert)
            return cert, key
        logger.error("The uploaded HTTPS certificate %s can't be loaded (%s); serving the self-signed one. Upload it "
                     "again in Settings.", cert, problem)
        _unloadable = problem
    cert = settings.os_ssl_certfile or ssl_utils.DEFAULT_CERT_FILE
    key = settings.os_ssl_keyfile or ssl_utils.DEFAULT_KEY_FILE
    ssl_utils.ensure_ssl_certs(cert, key, settings.os_tls_extra_sans)
    return cert, key


# ── Reading a certificate ────────────────────────────────────────────────────


def _names(cert: x509.Certificate) -> list[str]:
    """The DNS names and IP addresses the certificate is for."""
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return [str(attr.value) for attr in cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)]
    return [*san.get_values_for_type(x509.DNSName), *(str(ip) for ip in san.get_values_for_type(x509.IPAddress))]


def covers(names: list[str], host: str) -> bool:
    """Whether one of the certificate's names is ``host`` (a name or an IP address; ``*.`` covers one label)."""
    host = host.strip().strip("[]").rstrip(".").lower()
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    for name in names:
        name = name.rstrip(".").lower()
        if address is not None:
            try:
                if ipaddress.ip_address(name) == address:
                    return True
            except ValueError:
                pass
        elif name == host or (name.startswith("*.") and "." in host and host.split(".", 1)[1] == name[2:]):
            return True
    return False


def describe(pem: bytes, *, host: str = "") -> dict[str, Any]:
    """What a PEM certificate (the first of a chain) says: who it is for, who issued it and until when."""
    certs = x509.load_pem_x509_certificates(pem)
    leaf = certs[0]
    now = datetime.now(timezone.utc)
    names = _names(leaf)
    return {
        "subject": leaf.subject.rfc4514_string(),
        "issuer": leaf.issuer.rfc4514_string(),
        "names": names,
        "not_before": leaf.not_valid_before_utc.isoformat().replace("+00:00", "Z"),
        "not_after": leaf.not_valid_after_utc.isoformat().replace("+00:00", "Z"),
        "days_left": (leaf.not_valid_after_utc - now).days,
        "expired": leaf.not_valid_after_utc <= now,
        "self_signed": leaf.issuer == leaf.subject,
        "chain_length": len(certs),
        "fingerprint_sha256": leaf.fingerprint(hashes.SHA256()).hex(":").upper(),
        "covers_this_address": covers(names, host) if host else None,
    }


def status(settings, *, host: str = "") -> dict[str, Any]:
    """The certificate in use and whether Settings may change it."""
    kind = source(settings)
    view: dict[str, Any] = {"https": kind != "off", "source": kind, "can_change": kind in ("uploaded", "generated"),
                            "certificate": None}
    if kind == "off":
        view["reason"] = "HTTPS is off on this server (OS_SSL_ENABLED=false)."
        return view
    if kind == "env":
        view["reason"] = "This server's certificate is set in its .env (OS_SSL_CERTFILE and OS_SSL_KEYFILE)."
    if _unloadable is not None:
        view["problem"] = ("The uploaded certificate couldn't be loaded when the server started, so the self-signed "
                           "one is in use. Upload it again.")
    cert, _key = active_pair(settings)
    try:
        view["certificate"] = describe(Path(cert).read_bytes(), host=host)
    except (OSError, ValueError) as exc:
        logger.warning("The HTTPS certificate %s can't be read: %s", cert, exc)
    return view


# ── Changing it ──────────────────────────────────────────────────────────────


def check_pair(cert_pem: bytes, key_pem: bytes) -> tuple[bytes, bytes]:
    """The certificate chain (the key's own certificate first) and the key, as they are kept; CertificateProblem
    when they can't be used."""
    for param, data in (("certificate", cert_pem), ("private_key", key_pem)):
        if not data.strip():
            raise CertificateProblem(param, "Choose the file.")
        if len(data) > MAX_PEM_BYTES:
            raise CertificateProblem(param, f"The file is too large. Max: {MAX_PEM_BYTES // 1024} KB")
    try:
        certs = x509.load_pem_x509_certificates(cert_pem)
    except ValueError:
        certs = []
    if not certs:
        raise CertificateProblem("certificate", "This isn't a PEM certificate (it starts with -----BEGIN CERTIFICATE-----).")
    try:
        key = serialization.load_pem_private_key(key_pem, password=None)
    except TypeError:
        raise CertificateProblem("private_key", "The key is protected by a passphrase. Give the key without "
                                                "one.") from None
    except Exception:  # noqa: BLE001 - cryptography raises errors of its own for a key it can't read
        raise CertificateProblem("private_key", "This isn't a PEM private key (it starts with -----BEGIN PRIVATE "
                                                "KEY-----).") from None

    def public(value) -> bytes:
        return value.public_key().public_bytes(serialization.Encoding.DER,
                                               serialization.PublicFormat.SubjectPublicKeyInfo)

    if not (isinstance(key, rsa.RSAPrivateKey)
            or (isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, CURVES))):
        raise CertificateProblem("private_key", "Browsers take RSA and ECDSA (P-256, P-384, P-521) keys only. This "
                                                "key is of another type.")
    own = [cert for cert in certs if public(cert) == public(key)]
    if not own:
        raise CertificateProblem("private_key", "The key doesn't belong to this certificate.")
    leaf = own[0]
    now = datetime.now(timezone.utc)
    if leaf.not_valid_after_utc <= now:
        raise CertificateProblem("certificate", f"The certificate expired on {leaf.not_valid_after_utc:%d %b %Y}.")
    if leaf.not_valid_before_utc > now + NOT_YET_VALID_SLACK:
        raise CertificateProblem("certificate", "The certificate isn't valid before "
                                                f"{leaf.not_valid_before_utc:%d %b %Y}.")
    # The key's certificate, then who issued it, and so on: whatever the file's order, without what isn't its chain.
    chain = [leaf]
    while chain[-1].issuer != chain[-1].subject:
        issuer = next((cert for cert in certs if cert.subject == chain[-1].issuer and cert not in chain), None)
        if issuer is None:
            break
        chain.append(issuer)
    cert_out = b"".join(cert.public_bytes(serialization.Encoding.PEM) for cert in chain)
    key_out = key_pem.strip() + b"\n"
    # What the server itself will do with them.
    with tempfile.TemporaryDirectory() as folder:
        cert_file, key_file = Path(folder) / "cert.pem", Path(folder) / "key.pem"
        cert_file.write_bytes(cert_out)
        key_file.write_bytes(key_out)
        problem = _loads(str(cert_file), str(key_file))
    if problem is not None:
        raise CertificateProblem("certificate", "The server can't use this certificate and key: its key type or "
                                                "size isn't one TLS accepts.")
    return cert_out, key_out


def _write_together(files: list[tuple[Path, bytes, int]]) -> None:
    """Write each file beside its place, then move them all into place: a reader never sees half a file, and a
    write that fails leaves the files that were there."""
    staged: list[tuple[str, Path]] = []
    try:
        for path, data, mode in files:
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
            staged.append((tmp, path))
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, mode)
        for tmp, path in staged:
            os.replace(tmp, path)
    finally:
        for tmp, _path in staged:
            Path(tmp).unlink(missing_ok=True)


def _reload(cert: str, key: str) -> bool:
    """Serve the pair to new connections. False with no running server."""
    global _current
    if _context is None:
        return False
    _current = _no_resumption((_make or _plain_context)(cert, key))
    return True


def install(settings, cert_pem: bytes, key_pem: bytes) -> bool:
    """Keep an uploaded pair and serve it. Returns whether the running server took it (else it applies at the next
    start). CertificateProblem for a pair that can't be used; PermissionError when the certificate is not Settings'
    to change."""
    if source(settings) not in ("uploaded", "generated"):
        raise PermissionError(status(settings).get("reason", ""))
    global _unloadable
    cert_out, key_out = check_pair(cert_pem, key_pem)
    with _lock:
        cert, key = uploaded_pair()
        cert.parent.mkdir(parents=True, exist_ok=True)
        _write_together([(key, key_out, 0o600), (cert, cert_out, 0o644)])
        _unloadable = None
        applied = _reload(str(cert), str(key))
    logger.warning("A new HTTPS certificate was uploaded in Settings (%s)%s", describe(cert_out)["subject"],
                   "" if applied else "; it applies at the next start")
    return applied


def remove(settings) -> bool:
    """Forget the uploaded pair and serve the self-signed one again. Returns as ``install`` does."""
    if source(settings) not in ("uploaded", "generated"):
        raise PermissionError(status(settings).get("reason", ""))
    global _unloadable
    with _lock:
        for path in uploaded_pair():
            path.unlink(missing_ok=True)
        _unloadable = None
        cert, key = active_pair(settings)
        ssl_utils.ensure_ssl_certs(cert, key, settings.os_tls_extra_sans)
        applied = _reload(cert, key)
    logger.warning("The uploaded HTTPS certificate was removed in Settings; serving the self-signed one")
    return applied
