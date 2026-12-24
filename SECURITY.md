# Security & Privacy Policy

## Local-First Audio Handling
- HalfSecond Studio runs on `127.0.0.1:8000` by default.
- Uploaded WAV files on `POST /api/audio/qa` are capped at **2 MiB**, validated strictly as PCM16 WAV, and processed **exclusively in memory** with zero disk persistence.
- Push-to-talk microphone capture stays inside a client-side in-memory `Float32Array` buffer with explicit user opt-in, a short TTL, a 1-request-per-turn cap, and an immediate **Clear Buffer** control.
- Security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: no-referrer`) are attached on every API response.

## Never Commit
- Participant identity keys, unredacted contact info, or unconsented raw audio.
- Local SQLite decode caches (`*.sqlite3`) or `.env` files.

## Reporting a Vulnerability
Please open a private GitHub Security Advisory rather than posting exploit details in a public issue.
