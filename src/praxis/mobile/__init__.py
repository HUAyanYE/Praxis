"""Praxis E2EE Mobile Gateway: P-256 ECDSA + Ephemeral ECDH + HKDF-SHA256 + AES-256-GCM."""

from __future__ import annotations

from praxis.mobile.crypto import (
    E2EECryptoError,
    E2EESessionCipher,
    b64u_decode,
    b64u_encode,
    compute_pair_proof,
    compute_relay_client_token,
    derive_session_keys,
    generate_nonce_16,
    generate_p256_keypair,
    handshake_c2h_transcript,
    handshake_h2c_transcript,
    pair_ack_transcript,
    pair_req_transcript,
    private_key_from_pem,
    private_key_to_pem,
    public_key_from_raw,
    sign_p1363,
    verify_p1363,
)
from praxis.mobile.gateway import MobileE2EEGateway
from praxis.mobile.store import MobileDeviceStore

__all__ = [
    "E2EECryptoError",
    "E2EESessionCipher",
    "MobileDeviceStore",
    "MobileE2EEGateway",
    "b64u_decode",
    "b64u_encode",
    "compute_pair_proof",
    "compute_relay_client_token",
    "derive_session_keys",
    "generate_nonce_16",
    "generate_p256_keypair",
    "handshake_c2h_transcript",
    "handshake_h2c_transcript",
    "pair_ack_transcript",
    "pair_req_transcript",
    "private_key_from_pem",
    "private_key_to_pem",
    "public_key_from_raw",
    "sign_p1363",
    "verify_p1363",
]
