# xbridge

Jembatan **API-compatible OpenAI** untuk provider AI chat gratis, ditulis dalam Rust.
Port dari proyek Go `duckai-bridge` dengan arsitektur multi-provider.
Keluaran akhirnya selalu format OpenAI (`/v1/models`, `/v1/chat/completions` streaming
dan non-streaming) — provider di belakangnya boleh HTTP langsung (duck.ai)
atau otomasi DOM browser (Kimi, Claude, ChatGPT, dst.).

## Struktur

```
xbridge/
├── Cargo.toml
├── src/
│   ├── main.rs               # entry point + registrasi provider
│   ├── config.rs             # SEMUA konfigurasi dinamis (flag CLI / env)
│   ├── cdp.rs                # client CDP mentah bersama (Chromium / Lightpanda)
│   ├── browser.rs            # framework provider DOM generik (polling + streaming)
│   ├── server.rs             # layer OpenAI-compatible (selalu format OpenAI di luar)
│   ├── toolcall.rs           # injeksi prompt + parser <tool_call> (text tool calling)
│   ├── providers.rs          # trait Provider + tipe netral (Message, ProviderEvent, ...)
│   └── providers/
│       ├── duckai.rs         # duck.ai client HTTP langsung + SSE + durableStream RSA
│       ├── duckai_vqd.rs     # sumber X-Vqd-Hash-1 duck.ai (statis / CDP capture)
│       ├── kimi.rs           # wrapper tipis per situs browser (SiteConfig)
│       ├── claude.rs  chatgpt.rs  deepseek.rs  gemini.rs  glm.rs  grok.rs
│       ├── meta.rs   mistral.rs   ptero.rs     qwen.rs    arena.rs  qwen_coder.rs
│       └── page_scripts/     # skrip halaman yang dieksekusi DI BROWSER via CDP
│           ├── kimi.js  claude.js  chatgpt.js  ...   # logika DOM per situs
│           ├── chatgpt-tap.js  qwen-tap.js          # MAIN-world taps (document_start)
│           ├── duckai-vqd-capture.js                # snippet capture VQD
│           └── snapshot-glue.js                     # snapshotAll() bersama
└── .github/workflows/ci.yml
```

Pembagian bahasanya disengaja: **Rust** menguasai server, konfigurasi, transport CDP,
orkestrasi polling, dan streaming; **JavaScript di `page_scripts/`** hanya berisi
logika DOM situs yang memang harus berjalan di dalam halaman browser (Rust tidak
punya DOM). Wrapper `.rs` menanamkannya saat compile lewat `include_str!`, jadi
hasil build tetap satu binary tanpa kehilangan tooling JS (`node --check`, console
browser).

## Menambah provider

Provider HTTP langsung: buat `src/providers/<nama>.rs`, implementasikan
`providers::Provider`, daftarkan `pub mod <nama>;` di `src/providers.rs` dan di
`src/main.rs`.

Provider situs web (browser): buat `page_scripts/<nama>.js` yang mengekspor
objek `ZSProvider` dengan primitif minimal — `typeAndSend`, `readAssistant`,
`isGenerating`, `getEditor`, `scanError`, `isTooLongMsg`, `isBusyMsg`,
`assistantCount`, `timings` — lalu wrapper tipis:

```rust
const PAGE_JS: &str = include_str!("page_scripts/<nama>.js");

pub fn provider(browser_cfg: BrowserConfig) -> Arc<dyn Provider> {
    Arc::new(BrowserProvider::new(SiteConfig {
        id: "<nama>", display_name: "<Nama>",
        base_url: "https://…", fresh_chat_url: Some("https://…/"),
        model: ModelInfo::new("<nama>", "<org>"),
        page_js: PAGE_JS, tap_js: None, mode_warning_is_fatal: false,
    }, browser_cfg))
}
```

Pemilihan provider berdasarkan field `model`: provider yang mengiklankan model itu
yang dipakai; jika tidak ada yang cocok, provider pertama (duckai).

## Menjalankan

```bash
cargo build --release

# duck.ai dengan VQD statis:
./target/release/xbridge --listen 0.0.0.0:8788 --vqd-file /tmp/duckai_vqd.txt

# duck.ai auto-capture VQD via browser remote (Lightpanda/Chromium di :9222):
./target/release/xbridge --listen 0.0.0.0:8788 --cdp 192.168.18.18:9222

# Dengan API key (client wajib mengirim Authorization: Bearer <key>):
./target/release/xbridge --api-key rahasia --cdp 127.0.0.1:9222
```

Semua konfigurasi dinamis terpusat di `src/config.rs` (flag CLI, semuanya juga
bisa lewat env):

| Flag | Env | Default | Keterangan |
|---|---|---|---|
| `--listen` | `XBRIDGE_LISTEN` | `0.0.0.0:8788` | Alamat listen HTTP |
| `--api-key` | `XBRIDGE_API_KEY` | — | Bila diisi, `/v1/models` & chat wajib `Bearer` key (`/healthz` tetap terbuka) |
| `--base-url` | `DUCKAIBASE` | `https://duck.ai` | Override base URL duck.ai |
| `--fe-version` | `DUCKAI_FE_VERSION` | (bawaan) | Header `x-fe-version` duck.ai (rawan busuk, bisa dioverride) |
| `--user-agent` | `DUCKAI_USER_AGENT` | (bawaan) | User-Agent ke duck.ai |
| `--default-model` | `XBRIDGE_DEFAULT_MODEL` | `gpt-5.6-luna` | Model bila request tidak menyebut model |
| `--max-input-bytes` | `DUCKAI_MAX_INPUT_BYTES` | `18432` | Batas ukuran request upstream duck.ai |
| `--request-timeout-secs` | `XBRIDGE_REQUEST_TIMEOUT_SECS` | `120` | Timeout HTTP upstream |
| `--rsa-bits` | `DUCKAI_RSA_BITS` | `2048` | Ukuran kunci durableStream RSA |
| `--vqd` / `--vqd-file` | `DUCKAIVQD` | — | Hash statis; precedence flag > file > env > CDP |
| `--cdp` | `XBRIDGE_CDP` | `127.0.0.1:9222` | Endpoint CDP browser (capture VQD + provider browser) |
| `--browser-poll-interval-ms` | `XBRIDGE_BROWSER_POLL_INTERVAL_MS` | `400` | Interval polling provider browser |
| `--browser-response-timeout-secs` | `XBRIDGE_BROWSER_RESPONSE_TIMEOUT_SECS` | `300` | Batas tunggu balasan provider browser |
| `--browser-ready-timeout-secs` | `XBRIDGE_BROWSER_READY_TIMEOUT_SECS` | `60` | Batas tunggu halaman provider siap |
| `--log-level` | `DUCKAI_LOG_LEVEL` | `info` | `debug\|info\|warn\|error` (`RUST_LOG` menang bila di-set) |
| `--no-tool-injection` | — | off | Matikan injeksi prompt tool-calling |

### Browser untuk provider DOM

Provider browser memakai endpoint CDP yang sama (`--cdp`). Dua backend yang
dukung:

- **Chromium remote debugging** dengan profil persisten yang sudah login ke
  tiap situs — target yang realistis untuk aplikasi berat (ChatGPT, Claude,
  Kimi/Lexical, Qwen/Monaco).
- **Lightpanda** — ringan dan CDP-nya terbukti jalan untuk operasi inti
  (createTarget/attach/navigate/evaluate/Network), cukup untuk capture VQD
  duck.ai; editor kompleks di situs login belum tentu berfungsi.

Tidak ada library otomasi browser tambahan: transportnya CDP mentah
(`src/cdp.rs`) atas `tokio-tungstenite`, termasuk perbaikan host websocket
untuk Lightpanda/Chromium remote (URL yang diiklankan browser biasanya
`ws://127.0.0.1:9222/` dari sudut pandangnya sendiri).

### Cara mendapatkan X-Vqd-Hash-1 (duck.ai)

PoW duck.ai butuh DOM asli, jadi tidak bisa dipecahkan di Rust. Ambil dari
browser asli (DevTools → Network → header `x-vqd-hash-1` pada request
`/duckchat/v1/chat`), simpan ke file / env, atau biarkan mode CDP menangkapnya
otomatis dan me-refresh bila ditolak upstream (400/418/429).

## Endpoint (format OpenAI, selalu)

| Method | Path | Keterangan |
|---|---|---|
| GET | `/healthz` | Status, uptime, daftar provider + modelnya (tanpa auth) |
| GET | `/v1/models` | Gabungan semua model provider |
| POST | `/v1/chat/completions` | Chat (stream + non-stream + tool calls) |

Model yang diiklankan: duck.ai (`gpt-5.6-luna` default, `gpt-5.4-mini`,
`claude-haiku-4-5`, `mistral-small-4`, `gpt-oss-120b`, `gemma-4-31b`) dan satu
model per provider browser dengan id sama dengan nama situsnya
(`arena`, `chatgpt`, `claude`, `deepseek`, `gemini`, `glm`, `grok`, `kimi`,
`meta`, `mistral`, `ptero`, `qwen`, `qwen-coder`) — yaitu model yang sedang
terpilih di UI akun browser tersebut.

```bash
curl -s http://127.0.0.1:8788/v1/models

curl -s -X POST http://127.0.0.1:8788/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-5.6-luna","messages":[{"role":"user","content":"Reply PONG only."}]}'

# Streaming:
curl -s -N -X POST http://127.0.0.1:8788/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kimi","stream":true,"messages":[{"role":"user","content":"Latest Python version?"}]}'
```

## Tool calling

Provider tidak mendukung function calling OpenAI, jadi tool calling dilakukan
via teks: server menyuntikkan definisi tool + format
`<tool_call>{...}</tool_call>` ke pesan user pertama (dari `tools[]` client,
atau fallback daftar tool Hermes bila client tidak mengirimnya;
`tool_choice: "none"` mematikannya), lalu mem-parsing tag dari output model
kembali menjadi `tool_calls` OpenAI. Pada streaming, filter incremental
menahan tag yang terpotong antar-chunk sehingga JSON mentah tidak bocor ke
klien. Request browser dikirim sebagai transkrip terflatten dalam chat kosong
baru per request; request ke provider yang sama diserialkan.

## Perbedaan vs versi Go (`duckai-bridge`)

- Multi-provider sejati di belakang satu trait — duck.ai HTTP langsung berdampingan
  dengan 13 provider DOM browser, keluarannya tetap format OpenAI.
- Semua konfigurasi dinamis terpusat di `src/config.rs` sebagai sub-config bertipe.
- CDP bersama `src/cdp.rs` dengan rewrite host websocket untuk browser remote.
- Perbaikan bug Go: konversi role `tool` selalu berlaku (bukan hanya bila ada
  pesan system), dan tag `<tool_call>` tidak bocor pada mode streaming.
- API key opsional, estimasi `usage`, keypair RSA di-cache, error JSON OpenAI-style.
- 45 unit test + syntax check semua `page_scripts/*.js` di CI.

## Status

- `cargo test` hijau (45 test), `cargo clippy -- -D warnings` bersih, `cargo fmt` bersih.
- Smoke test lokal: `/healthz` dan `/v1/models` (19 model) OK, API key menolak
  tanpa key (401) dan menerima dengan key.
- Provider browser belum terverifikasi chat end-to-end: smoke Kimi via Lightpanda
  mencapai lapisan editor situsnya (bukan gagal di CDP/framework) dan berhenti di
  editor Lexical Lightpanda — verifikasi live membutuhkan Chromium dengan sesi
  login. Selector Mistral di script asalnya memang masih tebakan generik.

## Lisensi

Kode Rust: MIT. Script di `src/providers/page_scripts/` mempertahankan header
aslinya (GPL-3.0-or-later dari proyek asal script DOM tersebut).
