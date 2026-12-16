"""Atomic storage for Host P-256 Identity, Paired Mobile Devices, and One-Time Pairing Tokens."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
from datetime import datetime, timedelta
from pathlib import Path

from praxis.errors import ConfigError
from praxis.mobile.crypto import (
    b64u_decode,
    b64u_encode,
    compute_pair_proof,
    generate_p256_keypair,
    private_key_from_pem,
    private_key_to_pem,
)
from praxis.schemas.mobile import (
    DeviceRegistryState,
    HostIdentityRecord,
    PairedDevice,
    PairingOffer,
    PendingPairingRecord,
)
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.host_security import harden_file_permissions


def _safe_read_json(path: Path, max_bytes: int = 512_000) -> str | None:
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size > max_bytes:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(str(path), flags)
        try:
            raw = os.read(fd, max_bytes + 1)
        finally:
            os.close(fd)
        if len(raw) > max_bytes:
            return None
        return raw.decode("utf-8")
    except OSError:
        return None


def _chmod_600_if_posix(path: Path) -> None:
    harden_file_permissions(path)


class MobileDeviceStore:
    """Manages `~/.praxis/mobile/{host_key.json, devices.json, pairing.json}` atomically."""

    def __init__(self, mobile_dir: Path) -> None:
        self.mobile_dir = mobile_dir
        self.host_key_path = mobile_dir / "host_key.json"
        self.devices_path = mobile_dir / "devices.json"
        self.pairing_path = mobile_dir / "pairing.json"

    def ensure_host_identity(self, *, now: datetime) -> HostIdentityRecord:
        self.mobile_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.host_key_path):
            raw = _safe_read_json(self.host_key_path)
            if raw is not None:
                rec = HostIdentityRecord.model_validate_json(raw)
                # Verify PEM loads cleanly
                private_key_from_pem(rec.private_key_pem)
                return rec
            priv, pub_raw = generate_p256_keypair()
            rec = HostIdentityRecord(
                host_id=f"host_{secrets.token_hex(8)}",
                created_at=now,
                private_key_pem=private_key_to_pem(priv),
                public_key_raw_b64=b64u_encode(pub_raw),
            )
            atomic_write_text(self.host_key_path, rec.model_dump_json(indent=2) + "\n")
            _chmod_600_if_posix(self.host_key_path)
            return rec

    def load_devices(self) -> DeviceRegistryState:
        raw = _safe_read_json(self.devices_path)
        if raw is None:
            return DeviceRegistryState()
        return DeviceRegistryState.model_validate_json(raw)

    def list_devices(self) -> list[PairedDevice]:
        state = self.load_devices()
        return sorted(state.devices.values(), key=lambda d: d.paired_at)

    def get_active_device(self, device_id: str) -> PairedDevice | None:
        dev = self.load_devices().devices.get(device_id)
        if dev is None or dev.revoked:
            return None
        return dev

    def create_pairing_offer(
        self,
        *,
        relay_url: str,
        now: datetime,
        device_name_hint: str = "android",
        ttl_sec: int = 300,
    ) -> PairingOffer:
        clean_relay = relay_url.strip()
        if not clean_relay.lower().startswith(("wss://", "ws://")):
            raise ConfigError(
                "relay_url must start with wss:// (or ws:// for local dev), "
                f"got {clean_relay!r}"
            )
        host = self.ensure_host_identity(now=now)
        token = secrets.token_hex(24)
        expires = now + timedelta(seconds=max(30, min(ttl_sec, 1800)))
        record = PendingPairingRecord(
            pair_token=token,
            device_name_hint=device_name_hint.strip() or "android",
            created_at=now,
            expires_at=expires,
            consumed=False,
        )
        with file_lock(self.pairing_path):
            atomic_write_text(self.pairing_path, record.model_dump_json(indent=2) + "\n")
            _chmod_600_if_posix(self.pairing_path)
        return PairingOffer(
            relay_url=clean_relay,
            host_id=host.host_id,
            host_pub_b64=host.public_key_raw_b64,
            pair_token=token,
            device_name_hint=record.device_name_hint,
            expires_at=expires,
        )

    def consume_pairing_and_register(
        self,
        *,
        host_id: str,
        pair_proof: bytes,
        device_id: str,
        device_name: str,
        device_pub_b64: str,
        now: datetime,
    ) -> PairedDevice:
        device_pub_raw = b64u_decode(device_pub_b64)
        with file_lock(self.pairing_path):
            raw_p = _safe_read_json(self.pairing_path)
            if raw_p is None:
                raise ConfigError("No active pairing session. Run `praxis device pair` on host.")
            pending = PendingPairingRecord.model_validate_json(raw_p)
            if pending.consumed:
                raise ConfigError("Pairing token was already used.")
            if now > pending.expires_at:
                raise ConfigError("Pairing token has expired. Run `praxis device pair` again.")
            expected_proof = compute_pair_proof(
                pending.pair_token,
                host_id,
                device_id,
                device_pub_raw,
            )
            if not hmac.compare_digest(expected_proof, pair_proof):
                raise ConfigError("Invalid pairing proof.")
            consumed_rec = pending.model_copy(update={"consumed": True})
            atomic_write_text(self.pairing_path, consumed_rec.model_dump_json(indent=2) + "\n")

        with file_lock(self.devices_path):
            state = self.load_devices()
            existing_channels = {d.channel_id for d in state.devices.values()}
            safe_slug = "".join(
                ch if ch.isalnum() or ch in ("_", "-") else "_"
                for ch in (device_name.strip().lower() or "mobile")
            ).strip("_-") or "mobile"
            base_cid = f"mobile_{safe_slug}"[:48]
            cid = base_cid
            idx = 2
            while cid in existing_channels:
                cid = f"{base_cid}_{idx}"[:64]
                idx += 1
            device = PairedDevice(
                device_id=device_id,
                name=(device_name.strip() or pending.device_name_hint)[:64],
                channel_id=cid,
                public_key_raw_b64=device_pub_b64,
                paired_at=now,
                last_seen_at=now,
                revoked=False,
                allow_high_risk_approval=False,
            )
            new_devices = dict(state.devices)
            new_devices[device_id] = device
            atomic_write_text(
                self.devices_path,
                DeviceRegistryState(devices=new_devices).model_dump_json(indent=2) + "\n",
            )
            _chmod_600_if_posix(self.devices_path)
            return device

    def touch_last_seen(self, device_id: str, *, now: datetime) -> None:
        with file_lock(self.devices_path):
            state = self.load_devices()
            dev = state.devices.get(device_id)
            if dev is None:
                return
            updated = dict(state.devices)
            updated[device_id] = dev.model_copy(update={"last_seen_at": now})
            atomic_write_text(
                self.devices_path,
                DeviceRegistryState(devices=updated).model_dump_json(indent=2) + "\n",
            )

    def revoke_device(self, device_id_or_prefix: str) -> PairedDevice:
        needle = device_id_or_prefix.strip()
        with file_lock(self.devices_path):
            state = self.load_devices()
            matches = [
                d
                for did, d in state.devices.items()
                if did == needle or did.startswith(needle) or d.channel_id == needle
            ]
            if not matches:
                raise ConfigError(f"Unknown mobile device: {device_id_or_prefix!r}")
            if len(matches) > 1:
                raise ConfigError(
                    f"Ambiguous device reference {device_id_or_prefix!r}: "
                    f"{[d.device_id for d in matches]}"
                )
            target = matches[0]
            updated = dict(state.devices)
            revoked = target.model_copy(update={"revoked": True})
            updated[target.device_id] = revoked
            atomic_write_text(
                self.devices_path,
                DeviceRegistryState(devices=updated).model_dump_json(indent=2) + "\n",
            )
            return revoked
