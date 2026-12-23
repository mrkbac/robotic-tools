"""TLS certificates for the WebTransport listener."""

from __future__ import annotations

import datetime
import ipaddress
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

if TYPE_CHECKING:
    from collections.abc import Iterable

    from _typeshed import StrPath

Logger = logging.getLogger(__name__)

# Browsers accept serverCertificateHashes only for certificates valid <= 14 days.
_MAX_PINNED_VALIDITY = datetime.timedelta(days=14)
_SELF_SIGNED_VALIDITY = datetime.timedelta(days=13)
_MIN_REMAINING_VALIDITY = datetime.timedelta(days=3)
_CERTIFICATE_PEM_BEGIN = b"-----BEGIN CERTIFICATE-----"


@dataclass(frozen=True, slots=True)
class WebTransportCertificate:
    """PEM TLS certificate and private key for a WebTransport listener."""

    certificate_pem: bytes
    private_key_pem: bytes

    @property
    def sha256(self) -> str:
        """Hex SHA-256 of the DER certificate, for browser ``serverCertificateHashes``."""
        certificate = x509.load_pem_x509_certificate(self.certificate_pem)
        return certificate.fingerprint(hashes.SHA256()).hex()

    @property
    def not_valid_after(self) -> datetime.datetime:
        """When the certificate expires (UTC)."""
        return x509.load_pem_x509_certificate(self.certificate_pem).not_valid_after_utc

    @property
    def needs_browser_pin(self) -> bool:
        """Whether browsers should be given :attr:`sha256` to accept the certificate.

        True for a self-signed certificate that browsers let clients pin: ECDSA
        P-256 and valid for at most 14 days. Any other certificate has to be
        trusted by the client's system instead.
        """
        certificate = x509.load_pem_x509_certificate(self.certificate_pem)
        public_key = certificate.public_key()
        return (
            certificate.issuer == certificate.subject
            and isinstance(public_key, ec.EllipticCurvePublicKey)
            and isinstance(public_key.curve, ec.SECP256R1)
            and certificate.not_valid_after_utc - certificate.not_valid_before_utc
            <= _MAX_PINNED_VALIDITY
        )


def create_self_signed_certificate(
    hostnames: Iterable[str] = ("localhost",),
) -> WebTransportCertificate:
    """Create a 13-day ECDSA P-256 certificate that browsers accept by hash.

    Pass :attr:`WebTransportCertificate.sha256` to the browser's
    ``new WebTransport(url, {serverCertificateHashes: [...]})``.
    """
    names = list(hostnames) or ["localhost"]
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0])])
    alt_names: list[x509.GeneralName] = []
    for name in names:
        try:
            alt_names.append(x509.IPAddress(ipaddress.ip_address(name)))
        except ValueError:
            alt_names.append(x509.DNSName(name))
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + _SELF_SIGNED_VALIDITY)
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .sign(key, hashes.SHA256())
    )
    return WebTransportCertificate(
        certificate_pem=certificate.public_bytes(serialization.Encoding.PEM),
        private_key_pem=key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )


def load_certificate(certfile: StrPath, keyfile: StrPath) -> WebTransportCertificate:
    """Load a PEM certificate and its unencrypted PEM private key.

    Raises ValueError, or TypeError for an encrypted key, when either is
    unreadable or the key does not belong to the certificate.
    """
    return _parse_certificate(Path(certfile).read_bytes(), Path(keyfile).read_bytes())


def _parse_certificate(certificate_pem: bytes, private_key_pem: bytes) -> WebTransportCertificate:
    certificate = x509.load_pem_x509_certificate(certificate_pem)
    private_key = serialization.load_pem_private_key(private_key_pem, password=None)
    public_format = (serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    if private_key.public_key().public_bytes(
        *public_format
    ) != certificate.public_key().public_bytes(*public_format):
        raise ValueError("private key does not match the certificate")
    return WebTransportCertificate(certificate_pem=certificate_pem, private_key_pem=private_key_pem)


def load_or_create_self_signed_certificate(
    directory: StrPath,
    hostnames: Iterable[str] = ("localhost",),
    *,
    min_remaining: datetime.timedelta = _MIN_REMAINING_VALIDITY,
) -> WebTransportCertificate:
    """Reuse the self-signed certificate stored in ``directory``, renewing it when due.

    Clients pin a self-signed certificate by its hash, which therefore stays
    the same across restarts until the certificate has less than
    ``min_remaining`` validity left (browsers accept at most 14 days).
    Key and certificate share one file, replaced atomically, so processes
    sharing ``directory`` never see a mismatched pair.
    """
    folder = Path(directory)
    pairfile = folder / "webtransport.pem"
    now = datetime.datetime.now(datetime.timezone.utc)
    if pairfile.is_file():
        try:
            certificate = _read_certificate_pair(pairfile.read_bytes())
        except (ValueError, TypeError):
            Logger.warning("Replacing unreadable WebTransport certificate in %s", folder)
        else:
            if certificate.not_valid_after - now >= min_remaining:
                return certificate
    certificate = create_self_signed_certificate(hostnames)
    folder.mkdir(parents=True, exist_ok=True)
    _write_private_file(pairfile, certificate.private_key_pem + certificate.certificate_pem)
    return certificate


def _read_certificate_pair(data: bytes) -> WebTransportCertificate:
    """Split a private key followed by its certificate, as written by the cache."""
    start = data.find(_CERTIFICATE_PEM_BEGIN)
    if start <= 0:
        raise ValueError("certificate pair file holds no key and certificate")
    return _parse_certificate(data[start:], data[:start])


def _write_private_file(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with a file only its owner can read."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(data)
    temporary.replace(path)


def certificate_server_name(certificate_pem: bytes) -> str:
    """The name to request when connecting to the holder of this certificate.

    The first DNS subject alternative name, else the common name.
    """
    certificate = x509.load_pem_x509_certificate(certificate_pem)
    try:
        alternative_names = certificate.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value
    except x509.ExtensionNotFound:
        pass
    else:
        dns_names = alternative_names.get_values_for_type(x509.DNSName)
        if dns_names:
            return dns_names[0]
    common_names = certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    if not common_names:
        raise ValueError("certificate names no server")
    return str(common_names[0].value)
