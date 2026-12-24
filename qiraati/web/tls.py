"""A self-signed certificate for LAN https, so a phone browser allows the microphone (getUserMedia needs a secure
context). The phone shows a warning once ("not private"): accept it for this address. Generated once, kept in
QIRAATI_TLS_DIR, private key written 0600 and atomically. Supply your own cert/key there to avoid the warning."""
from __future__ import annotations

import datetime as dt
import ipaddress
import os
import tempfile
from pathlib import Path


def _write(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def ensure_cert(directory: Path, ips: list[str], days: int = 825) -> tuple[Path, Path]:
    cert, key = Path(directory) / "cert.pem", Path(directory) / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as e:
        raise RuntimeError("https needs the 'cryptography' package (pip install 'qiraati-ai[lan]'), or put cert.pem "
                           f"and key.pem in {directory}") from e
    k = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "qiraati.local")])
    alt = [x509.DNSName("localhost"), x509.DNSName("qiraati.local"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    for ip in ips:
        try:
            alt.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            pass
    now = dt.datetime.now(dt.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
         .not_valid_after(now + dt.timedelta(days=days))
         .add_extension(x509.SubjectAlternativeName(alt), critical=False)
         .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
         .sign(k, hashes.SHA256()))
    _write(key, k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption()), 0o600)
    _write(cert, c.public_bytes(serialization.Encoding.PEM))
    return cert, key
