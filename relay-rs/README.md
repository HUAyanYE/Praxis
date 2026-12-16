# `praxis-relay` — Single-Binary Zero-Knowledge E2EE Relay + Embedded PWA

Compiles to one standalone ~5 MB binary that serves BOTH:
1. The Android E2EE PWA (`/`, `/styles.css`, `/crypto.js`, `/app.js`, `/sw.js`, `/manifest.webmanifest`)
2. The stateless ciphertext-only WebSocket relay (`/ws`)

The server **never** sees plaintext messages, files, diffs, or model keys.

## Build on Linux VPS (or cross-compile)

```bash
cd relay-rs
cargo build --release
sudo cp target/release/praxis-relay /usr/local/bin/praxis-relay
```

## Deploy (Caddy or Nginx)

1. Generate a 256-bit `RELAY_HOST_TOKEN` (`openssl rand -hex 32`). The relay fails closed on startup unless `RELAY_HOST_TOKEN` is set (for local development only, you can opt in with `ALLOW_INSECURE_OPEN_RELAY=1`).
2. Put the same token in your Windows/macOS host `~/.praxis/.env` as `PRAXIS_RELAY_HOST_TOKEN=...`
   and configure `~/.praxis/config.toml`:
   ```toml
   [mobile]
   relay_url = "wss://praxis.yourdomain.com/ws"
   relay_host_token_env = "PRAXIS_RELAY_HOST_TOKEN"
   pwa_origin = "https://praxis.yourdomain.com"
   ```
3. Configure `praxis-relay.service` + `Caddyfile.example` (or `nginx.conf.example`), then start:
   ```bash
   sudo systemctl enable --now praxis-relay
   ```
4. On your PC:
   ```powershell
   praxis restart
   praxis device pair --name android
   ```
5. Open the printed `https://praxis.yourdomain.com/#pair=...` URL in Android Chrome and tap **"Add to Home screen"**.
