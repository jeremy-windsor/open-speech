"""The HTTPS certificate an admin uploads in Settings (src/tls.py, /api/server/certificate)."""

from __future__ import annotations

import os
import socket
import ssl
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient

from src import ssl_utils, tls


def _pair(name: str = "speech.example.com", *, days: int = 90, names: tuple[str, ...] = (), key=None,
          issuer: tuple | None = None, passphrase: bytes | None = None, starts_in: int = 0) -> tuple[bytes, bytes]:
    """A certificate for ``name`` (self-signed, or signed by ``issuer`` = (certificate, key)) and its key, as PEM.
    ``starts_in`` days from now it becomes valid (0: it is already)."""
    key = key or ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    alt = []
    for entry in (name, *names):
        try:
            alt.append(x509.IPAddress(ip_address(entry)))
        except ValueError:
            alt.append(x509.DNSName(entry))
    builder = (x509.CertificateBuilder().subject_name(subject)
               .issuer_name(issuer[0].subject if issuer else subject).public_key(key.public_key())
               .serial_number(x509.random_serial_number())
               .not_valid_before(now + timedelta(days=starts_in) if starts_in
                                 else now - timedelta(days=1) + timedelta(days=min(days, 0)))
               .not_valid_after(now + timedelta(days=days))
               .add_extension(x509.SubjectAlternativeName(alt), critical=False))
    signer = issuer[1] if issuer else key
    cert = builder.sign(signer, None if isinstance(signer, ed25519.Ed25519PrivateKey) else hashes.SHA256())
    encryption = serialization.BestAvailableEncryption(passphrase) if passphrase else serialization.NoEncryption()
    return (cert.public_bytes(serialization.Encoding.PEM),
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption))


@pytest.fixture
def certs(tmp_path, monkeypatch):
    """The server's certificate folder with a self-signed pair in it, as the image has after its first start."""
    folder = tmp_path / "certs"
    folder.mkdir()
    monkeypatch.setattr(ssl_utils, "DEFAULT_CERT_DIR", str(folder))
    monkeypatch.setattr(ssl_utils, "DEFAULT_CERT_FILE", str(folder / "cert.pem"))
    monkeypatch.setattr(ssl_utils, "DEFAULT_KEY_FILE", str(folder / "key.pem"))
    # An RSA pair, as openssl makes the self-signed one: an uploaded EC pair must displace it all the same.
    cert, key = _pair("localhost", names=("127.0.0.1",), key=rsa.generate_private_key(public_exponent=65537, key_size=2048))
    (folder / "cert.pem").write_bytes(cert)
    (folder / "key.pem").write_bytes(key)
    tls.serving(None)
    yield folder
    tls.serving(None)


def _settings(**values) -> SimpleNamespace:
    return SimpleNamespace(**{"os_ssl_enabled": True, "os_ssl_certfile": "", "os_ssl_keyfile": "",
                              "os_tls_extra_sans": "", **values})


def test_a_certificate_says_who_it_is_for_and_until_when():
    cert, _ = _pair("speech.example.com", days=30, names=("*.lan.example.com", "192.168.1.5"))
    info = tls.describe(cert, host="speech.example.com")
    assert info["names"] == ["speech.example.com", "*.lan.example.com", "192.168.1.5"]
    assert info["subject"] == "CN=speech.example.com" and info["self_signed"] is True
    assert info["expired"] is False and 28 <= info["days_left"] <= 30
    assert info["covers_this_address"] is True
    assert len(info["fingerprint_sha256"].split(":")) == 32


@pytest.mark.parametrize(("host", "covered"), [
    ("speech.example.com", True), ("SPEECH.example.com.", True), ("box.lan.example.com", True),
    ("a.b.lan.example.com", False), ("lan.example.com", False), ("192.168.1.5", True), ("192.168.1.6", False),
    ("[fd00::1]", True), ("other.example.com", False), ("", False),
])
def test_which_addresses_a_certificate_covers(host, covered):
    names = ["speech.example.com", "*.lan.example.com", "192.168.1.5", "fd00::1"]
    assert tls.covers(names, host) is covered


def test_a_pair_is_checked_before_it_is_kept():
    cert, key = _pair()
    other_cert, other_key = _pair("other.example.com")
    for bad_cert, bad_key, param, words in [
        (b"", key, "certificate", "Choose the file"),
        (b"not a certificate", key, "certificate", "isn't a PEM certificate"),
        (cert, b"not a key", "private_key", "isn't a PEM private key"),
        (cert, other_key, "private_key", "doesn't belong to this certificate"),
        (cert, _pair(passphrase=b"secret")[1], "private_key", "passphrase"),
        (*_pair(days=-2), "certificate", "expired on"),
        (*_pair(starts_in=30), "certificate", "isn't valid before"),
        (*_pair(key=ed25519.Ed25519PrivateKey.generate()), "private_key", "RSA and ECDSA"),
        (*_pair(key=ec.generate_private_key(ec.SECP256K1())), "private_key", "RSA and ECDSA"),
        (b"x" * (tls.MAX_PEM_BYTES + 1), key, "certificate", "too large"),
    ]:
        with pytest.raises(tls.CertificateProblem) as refused:
            tls.check_pair(bad_cert, bad_key)
        assert refused.value.param == param and words in str(refused.value), (param, str(refused.value))
    assert other_cert  # a pair of its own passes
    tls.check_pair(other_cert, other_key)


def test_the_keys_own_certificate_goes_first_whatever_order_the_chain_came_in():
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_cert_pem, _ = _pair("Example CA", key=ca_key)
    ca_cert = x509.load_pem_x509_certificate(ca_cert_pem)
    leaf, key = _pair("speech.example.com", issuer=(ca_cert, ca_key))
    kept, _ = tls.check_pair(ca_cert_pem + leaf, key)
    chain = x509.load_pem_x509_certificates(kept)
    assert [c.subject.rfc4514_string() for c in chain] == ["CN=speech.example.com", "CN=Example CA"]
    assert tls.describe(kept)["self_signed"] is False and tls.describe(kept)["chain_length"] == 2


def test_a_chain_is_kept_in_issuing_order_without_what_is_not_its_own():
    root_key, mid_key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    root_pem, _ = _pair("Example Root", key=root_key)
    root = x509.load_pem_x509_certificate(root_pem)
    mid_pem, _ = _pair("Example Intermediate", key=mid_key, issuer=(root, root_key))
    mid = x509.load_pem_x509_certificate(mid_pem)
    leaf, key = _pair("speech.example.com", issuer=(mid, mid_key))
    stranger, _ = _pair("Someone Else")
    kept, _ = tls.check_pair(root_pem + stranger + mid_pem + leaf + mid_pem, key)
    assert [c.subject.rfc4514_string() for c in x509.load_pem_x509_certificates(kept)] == [
        "CN=speech.example.com", "CN=Example Intermediate", "CN=Example Root"]


def test_an_rsa_pair_is_taken_too():
    cert, key = _pair(key=rsa.generate_private_key(public_exponent=65537, key_size=2048))
    assert tls.check_pair(cert, key)[0].startswith(b"-----BEGIN CERTIFICATE-----")


def test_an_uploaded_pair_is_kept_beside_the_generated_one_and_removed_again(certs):
    settings = _settings()
    assert tls.source(settings) == "generated"
    assert tls.status(settings, host="localhost")["certificate"]["subject"] == "CN=localhost"
    cert, key = _pair()
    assert tls.install(settings, cert, key) is False, "no running server in a test: it applies at the next start"
    assert tls.source(settings) == "uploaded"
    assert tls.active_pair(settings) == (str(certs / tls.UPLOADED_CERT_NAME), str(certs / tls.UPLOADED_KEY_NAME))
    assert (certs / tls.UPLOADED_KEY_NAME).read_bytes() == key
    assert not [p.name for p in certs.iterdir() if p.name.count(".") > 1], "no temporary file is left"
    view = tls.status(settings, host="192.168.1.5")
    assert view["source"] == "uploaded" and view["can_change"] is True
    assert view["certificate"]["subject"] == "CN=speech.example.com"
    assert view["certificate"]["covers_this_address"] is False
    assert tls.prepare(settings) == tls.active_pair(settings)
    tls.remove(settings)
    assert tls.source(settings) == "generated" and not (certs / tls.UPLOADED_KEY_NAME).exists()
    assert (certs / "key.pem").exists(), "the self-signed pair was never touched"


def test_a_refused_pair_changes_nothing(certs):
    settings = _settings()
    good_cert, good_key = _pair()
    tls.install(settings, good_cert, good_key)
    with pytest.raises(tls.CertificateProblem):
        tls.install(settings, good_cert, _pair("other.example.com")[1])
    assert (certs / tls.UPLOADED_KEY_NAME).read_bytes() == good_key


def test_a_certificate_set_in_env_or_plain_http_is_not_settings_to_change(certs):
    cert, key = _pair()
    env = _settings(os_ssl_certfile=str(certs / "cert.pem"), os_ssl_keyfile=str(certs / "key.pem"))
    assert tls.status(env)["can_change"] is False and "OS_SSL_CERTFILE" in tls.status(env)["reason"]
    assert tls.status(env)["certificate"]["subject"] == "CN=localhost"
    off = _settings(os_ssl_enabled=False)
    assert tls.status(off) == {"https": False, "source": "off", "can_change": False, "certificate": None,
                               "reason": "HTTPS is off on this server (OS_SSL_ENABLED=false)."}
    for settings in (env, off):
        with pytest.raises(PermissionError):
            tls.install(settings, cert, key)
        with pytest.raises(PermissionError):
            tls.remove(settings)
    assert not (certs / tls.UPLOADED_CERT_NAME).exists()


def test_an_uploaded_pair_that_no_longer_loads_never_keeps_the_server_from_starting(certs, caplog):
    settings = _settings()
    cert, key = _pair()
    tls.install(settings, cert, key)
    (certs / tls.UPLOADED_KEY_NAME).write_bytes(b"damaged")
    assert tls.prepare(settings) == (str(certs / "cert.pem"), str(certs / "key.pem"))
    assert "can't be loaded" in caplog.text
    assert (certs / tls.UPLOADED_CERT_NAME).exists(), "it is left for the admin to replace"
    # What is served is what Settings shows, with why.
    view = tls.status(settings)
    assert view["source"] == "generated" and view["certificate"]["names"] == ["localhost", "127.0.0.1"]
    assert "couldn't be loaded" in view["problem"]
    tls.install(settings, cert, key)
    assert tls.status(settings)["source"] == "uploaded" and "problem" not in tls.status(settings)
    assert tls.prepare(settings) == (str(certs / tls.UPLOADED_CERT_NAME), str(certs / tls.UPLOADED_KEY_NAME))


def test_an_upload_that_cant_be_written_leaves_the_pair_that_was_there(certs, monkeypatch):
    settings = _settings()
    first_cert, first_key = _pair("first.example.com")
    tls.install(settings, first_cert, first_key)
    real_chmod = os.chmod

    def chmod(path, mode):
        if mode == 0o644:   # the certificate, written after the key
            raise OSError(28, "No space left on device")
        real_chmod(path, mode)

    monkeypatch.setattr(tls.os, "chmod", chmod)
    with pytest.raises(OSError):
        tls.install(settings, *_pair("second.example.com"))
    monkeypatch.setattr(tls.os, "chmod", real_chmod)
    assert (certs / tls.UPLOADED_KEY_NAME).read_bytes().strip() == first_key.strip(), "the key is still the first one"
    assert tls.describe((certs / tls.UPLOADED_CERT_NAME).read_bytes())["names"] == ["first.example.com"]
    assert sorted(p.name for p in certs.iterdir()) == ["cert.pem", "key.pem", tls.UPLOADED_CERT_NAME, tls.UPLOADED_KEY_NAME]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no file modes")
def test_the_stored_key_is_the_servers_alone(certs):
    tls.install(_settings(), *_pair())
    assert (certs / tls.UPLOADED_KEY_NAME).stat().st_mode & 0o777 == 0o600


# ── The API ──────────────────────────────────────────────────────────────────


@pytest.fixture
def api(certs, monkeypatch):
    import src.main as main_module

    monkeypatch.setattr(main_module.settings, "os_ssl_enabled", True)
    monkeypatch.setattr(main_module.settings, "os_ssl_certfile", "")
    monkeypatch.setattr(main_module.settings, "os_ssl_keyfile", "")
    return TestClient(main_module.app, base_url="https://speech.example.com", headers={"host": "speech.example.com"})


def _files(cert: bytes, key: bytes) -> dict:
    return {"certificate": ("fullchain.pem", cert, "application/x-pem-file"),
            "private_key": ("privkey.pem", key, "application/x-pem-file")}


def test_an_admin_reads_uploads_and_removes_the_certificate(api, certs, monkeypatch):
    import src.main as main_module

    monkeypatch.setattr(main_module.settings, "os_allowed_hosts", "speech.example.com")
    first = api.get("/api/server/certificate").json()
    assert first["source"] == "generated" and first["can_change"] is True
    assert first["certificate"]["covers_this_address"] is False
    cert, key = _pair()
    put = api.put("/api/server/certificate", files=_files(cert, key))
    assert put.status_code == 200, put.text
    body = put.json()
    assert body["source"] == "uploaded" and body["applied"] is False
    assert body["certificate"]["names"] == ["speech.example.com"] and body["certificate"]["covers_this_address"] is True
    assert key.decode() not in put.text and "PRIVATE KEY" not in put.text
    assert api.get("/api/server/certificate").json()["source"] == "uploaded"
    gone = api.delete("/api/server/certificate")
    assert gone.status_code == 200 and gone.json()["source"] == "generated"


def test_a_bad_upload_names_its_field_and_a_locked_certificate_answers_409(api, certs, monkeypatch):
    import src.main as main_module

    monkeypatch.setattr(main_module.settings, "os_allowed_hosts", "speech.example.com")
    cert, key = _pair()
    refused = api.put("/api/server/certificate", files=_files(cert, _pair("other.example.com")[1]))
    assert refused.status_code == 422
    assert refused.json()["error"] == {"message": "The key doesn't belong to this certificate.",
                                       "code": "certificate_invalid", "param": "private_key"}
    huge = api.put("/api/server/certificate", files=_files(b"x" * (tls.MAX_PEM_BYTES + 1), key))
    assert huge.status_code == 422 and huge.json()["error"]["param"] == "certificate"
    missing = api.put("/api/server/certificate", files={"certificate": ("c.pem", cert)})
    assert missing.status_code == 422
    assert missing.json()["error"] == {"message": "Choose the file.", "code": "certificate_invalid", "param": "private_key"}
    # The key as a text field with no certificate: nothing of it comes back.
    echoed = api.put("/api/server/certificate", data={"private_key": key.decode()})
    assert echoed.status_code == 422 and echoed.json()["error"]["param"] == "certificate"
    assert key.decode().splitlines()[1] not in echoed.text and "PRIVATE KEY" not in echoed.text
    as_text = api.put("/api/server/certificate", data={"certificate": cert.decode(), "private_key": key.decode()})
    assert as_text.status_code == 200 and as_text.json()["source"] == "uploaded", as_text.text
    assert "PRIVATE KEY" not in as_text.text
    assert api.delete("/api/server/certificate").status_code == 200
    monkeypatch.setattr(main_module.settings, "os_ssl_certfile", str(certs / "cert.pem"))
    monkeypatch.setattr(main_module.settings, "os_ssl_keyfile", str(certs / "key.pem"))
    locked = api.put("/api/server/certificate", files=_files(cert, key))
    assert locked.status_code == 409 and locked.json()["error"]["code"] == "certificate_locked"
    assert api.delete("/api/server/certificate").status_code == 409
    assert api.get("/api/server/certificate").json()["can_change"] is False


def test_the_certificate_routes_are_an_admins():
    from src.auth import policy

    for method in ("GET", "PUT", "DELETE"):
        assert policy.declared_policy(method, "/api/server/certificate") == policy.ADMIN


# ── A running server takes the new certificate at once ───────────────────────


def test_main_keeps_the_running_servers_tls_context_for_uploads(certs, monkeypatch):
    import uvicorn

    import src.main as main_module

    monkeypatch.setattr(main_module.settings, "os_ssl_enabled", True)
    monkeypatch.setattr(main_module.settings, "os_ssl_certfile", "")
    monkeypatch.setattr(main_module.settings, "os_ssl_keyfile", "")
    seen = {}

    def run(server, sockets=None):
        seen["ssl"] = server.config.ssl
        server.started = True

    monkeypatch.setattr(uvicorn.Server, "run", run)
    main_module.main()
    assert seen["ssl"] is not None and tls._context is seen["ssl"]
    assert seen["ssl"].sni_callback is tls._pick and seen["ssl"].num_tickets == 0
    assert tls.install(_settings(), *_pair()) is True, "an upload reaches the running server"

    def interrupted(server, sockets=None):
        server.started = True
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn.Server, "run", interrupted)
    main_module.main()   # Ctrl-C ends it without a traceback


def _client() -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _resumed_subject(context: ssl.SSLContext, port: int, session) -> tuple[bool, str, object]:
    """Connect offering ``session`` again: whether it was resumed, the certificate seen, and the new session."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with context.wrap_socket(raw, server_hostname="localhost", session=session) as secure:
            secure.sendall(b"GET / HTTP/1.1" + bytes([13, 10]) + b"Host: localhost" + bytes([13, 10, 13, 10]))
            secure.recv(4096)
            der = secure.getpeercert(binary_form=True)
            return secure.session_reused, x509.load_der_x509_certificate(der).subject.rfc4514_string(), secure.session


def _served_subject(port: int, server_name: str | None = "localhost") -> str:
    """The certificate a new connection gets; ``server_name`` None connects as a client does by IP address (no SNI)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with context.wrap_socket(raw, server_hostname=server_name) as secure:
            der = secure.getpeercert(binary_form=True)
    return x509.load_der_x509_certificate(der).subject.rfc4514_string()


def _served(port: int) -> set[str]:
    """What a connection that names the server gets, and one that doesn't."""
    return {_served_subject(port), _served_subject(port, None)}


def test_a_running_server_serves_an_uploaded_certificate_to_new_connections_without_a_restart(certs):
    import uvicorn

    async def app(scope, receive, send):
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})

    settings = _settings()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cert_file, key_file = tls.prepare(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning",
                            ssl_certfile=cert_file, ssl_keyfile=key_file)
    config.load()
    # As src.main.main() does.
    tls.serving(config.ssl, lambda cert, key: uvicorn.config.create_ssl_context(
        certfile=cert, keyfile=key, password=None, ssl_version=config.ssl_version, cert_reqs=config.ssl_cert_reqs,
        ca_certs=config.ssl_ca_certs, ciphers=config.ssl_ciphers))
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.05)
        assert _served(port) == {"CN=localhost"}
        returning = _client()
        _, _, session = _resumed_subject(returning, port, None)
        assert tls.install(settings, *_pair("speech.example.com")) is True   # an EC pair over the RSA one
        assert _served(port) == {"CN=speech.example.com"}
        resumed, subject, _ = _resumed_subject(returning, port, session)
        assert (resumed, subject) == (False, "CN=speech.example.com"), "a returning client gets the new one too"
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        assert tls.install(settings, *_pair("rsa.example.com", key=rsa_key)) is True
        assert _served(port) == {"CN=rsa.example.com"}
        assert tls.remove(settings) is True
        assert _served(port) == {"CN=localhost"}, "the removed pair is gone, whatever its key type"
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    assert not thread.is_alive(), "uvicorn did not stop"
