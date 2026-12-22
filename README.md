# STT-MCP

Let your AI agents understand audio files, and audio within video. Normalizes audio with FFmpeg -> transcribes -> cleans up after itself.

Which backend runs depends on your hardware: Parakeet or Granite. Your agent will help you choose.
The selection is persisted for both the CLI and MCP server.

## Table of contents

- [Backends](#backends)
- [Installation](#installation)
- [Transcribe from the CLI](#transcribe-from-the-cli)
- [Use as an MCP server](#use-as-an-mcp-server)
- [Operational behavior](#operational-behavior)
- [Contributor and backend verification](#contributor-and-backend-verification)
- [Contributing](#contributing)
- [License](#license)
- [Uninstall](#uninstall)

## Backends

| Backend  | Best for                                             | Runtime                                                     |
| -------- | ---------------------------------------------------- | ----------------------------------------------------------- |
| Parakeet | CPU-only Windows/Linux, Intel Mac, and Apple Silicon | Pinned `parakeet.cpp` v0.4.0 plus a local multilingual GGUF |
| Granite  | Highest-quality verified CUDA path                   | Pinned IBM Granite Speech model on exactly one NVIDIA GPU   |

Windows x86-64 is verified with Parakeet CPU and Granite CUDA. Granite CUDA is also verified on Linux
x86-64 in an Ubuntu 24.04 container under Docker Desktop. Bare-metal Linux, Parakeet on Linux, Intel
macOS, and Apple Silicon are implemented but remain runtime-unverified.

## Installation

The recommended way to install is to point your coding agent at the authoritative runbook.
Copy and paste this instruction into your agent:

> Read [`docs/SETUP.md`](docs/SETUP.md) from top to bottom. Inspect my hardware, show me the
> recommended backend and why, ask me to confirm or choose a supported alternative, then follow the
> runbook to install, configure, and verify STT-MCP. Do not silently choose a backend or skip the
> real speech acceptance test.

The agent must pause for your backend confirmation before it installs backend-specific assets. If
you prefer a manual installation, follow the same runbook directly. Before you continue, install:

- [uv](https://docs.astral.sh/uv/) with managed CPython 3.13;
- `ffmpeg` on `PATH`;
- enough storage for the selected runtime and model.

Dependency and model installation also require network access. Prepare the project and inspect the
machine:

```console
uv --version
uv python install 3.13
ffmpeg -version
uv sync --python 3.13 --locked
uv run stt-mcp setup inspect
```

Review the JSON recommendation, then confirm the backend before you install or configure it.
`setup inspect` never changes configuration.

### Granite

Granite requires a supported NVIDIA/CUDA environment and the optional dependency group:

```console
uv sync --python 3.13 --locked --extra granite
uv run stt-mcp setup configure --backend granite
```

### Parakeet

Download and verify the exact executable and model from the
[Parakeet setup instructions](docs/SETUP.md#4-install-parakeet), then persist their local paths:

```console
uv run stt-mcp setup configure --backend parakeet \
  --parakeet-executable "/path/to/parakeet-cli" \
  --parakeet-model "/path/to/tdt-0.6b-v3-q4_k.gguf" \
  --parakeet-device cpu
```

Parakeet binaries and models are downloaded only during explicit setup, never at runtime.

## Transcribe from the CLI

Publish TXT, Markdown, JSON, SRT, and WebVTT beside the source:

```console
uv run stt-mcp transcribe "/path/to/media.mp4"
```

Choose formats and an output directory:

```console
uv run stt-mcp transcribe "/path/to/media.mp4" --output "/path/to/transcripts" --format json --format srt
```

JSON output includes the effective `backend`. Audio is cut at pauses into windows of at most 30
seconds, and subtitle timing is that coarse window timing on both backends.

### Word timestamps (Granite only, opt-in)

Add `--word-timestamps` to force-align every word against the source audio:

```console
uv run stt-mcp setup aligner
uv run stt-mcp transcribe "/path/to/media.mp4" --word-timestamps
```

Each JSON segment then carries `words` (`text`, `start_seconds`, `end_seconds`, absolute and
monotonic, one per whitespace token of the segment text), `timing_quality` becomes `word`, and
SRT/VTT cues span the first to the last word of each segment. `setup aligner` downloads the pinned
torchaudio `WAV2VEC2_ASR_BASE_960H` weights once and verifies their SHA-256; runtime never
downloads them and fails with a clear error if they are missing or altered. Parakeet rejects the
option with a typed error instead of inventing word times.

## Use as an MCP server

Register a supported client, then restart it:

```console
uv run stt-mcp register omo
uv run stt-mcp register opencode
uv run stt-mcp register claude-desktop
```

Other stdio clients can launch the installed Python environment with:

```text
-m stt_mcp.server
```

Clients that start servers with a reduced environment must pass `HF_HOME` or `HF_HUB_CACHE` when the
model cache is not in its default location. `register omo` does this automatically.

The server exposes:

```text
transcribe(
  source_path: string,
  output_directory?: string,
  formats?: ("txt" | "md" | "json" | "srt" | "vtt")[],
  word_timestamps?: boolean = false
)

start_transcription(
  job_id: UUID,
  source_path: string,
  output_directory?: string,
  formats?: ("txt" | "md" | "json" | "srt" | "vtt")[],
  word_timestamps?: boolean = false
)

get_transcription_status(job_id: UUID)
cancel_transcription(job_id: UUID)
```

If you omit `output_directory`, the output is written beside the source. If you omit `formats`, every
format is published. For long media, use `start_transcription`, then poll
`get_transcription_status` with the same caller-generated UUID. Repeating `start_transcription` with
the same UUID and inputs is idempotent; reusing the UUID with different inputs is rejected.
Completed, failed, and cancelled jobs keep their terminal result or error for later status calls
during the server process lifetime.

## Operational behavior

- One backend is selected and latched for the MCP process.
- One transcription runs at a time; concurrent requests fail immediately as busy.
- Explicit Granite remains fail-closed under its CUDA/NVML safety policy, and the worker refuses to
  start unless every model weight is on CUDA.
- Cancellation closes the active Parakeet process or invalidates the Granite worker.
- Artifacts are atomically published, so failed requests do not leave partial output.
- Runtime code never downloads the Granite model, Parakeet assets, or the word-aligner weights.
- `transcribe` reports progress after each audio chunk for clients that show it or extend timeouts.
- Granite loads only when selected; Parakeet-only imports do not load Torch, Transformers, or NVML.

## Contributor and backend verification

The authoritative verification and real-acceptance sequence is in
[`docs/SETUP.md`](docs/SETUP.md#6-run-static-and-default-test-gates). The default project gates are:

```console
uv sync --python 3.13 --locked --extra granite
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run ty check src tests
uv run mypy
uv run pytest
uv build
```

Run real acceptance with the configured backend:

```powershell
$env:STT_MCP_TEST_MEDIA = (Resolve-Path "D:\path\to\speech.wav").Path
uv run pytest tests/test_mcp_acceptance.py -q -s
Remove-Item Env:STT_MCP_TEST_MEDIA
```

Where GNU Make is available, local convenience targets mirror those commands without replacing the
authoritative runbook. On Windows systems without Make, run the direct `uv` commands above.

```console
make test-fast
make lint
make test
make coverage
make build
make pmat
```

Install the fast Ruff pre-commit checks with `make hooks`. PMAT dead-code analysis should target
`src`. Its Python analyzer reports decorated Typer commands, Pydantic validators, Protocol members,
and interface properties as medium-confidence dead code, even though those entry points are live.

Hosted CI/CD is intentionally not configured. Backend setup and acceptance depend on the user's
hardware, a user-confirmed backend, exact local model assets, and a real speech sample, so the setup
agent runs the runbook on the target computer.

## Contributing

Keep changes focused, use `uv` exclusively, and run the full local quality gates before you hand work
off (`make quality` where GNU Make is available). Changes to setup, backend selection, CUDA policy,
model pins, or client registration must also follow
[`docs/SETUP.md`](docs/SETUP.md) and complete the applicable real CLI and MCP acceptance steps.

Do not weaken Granite's fail-closed GPU checks, introduce runtime model downloads, or claim an
unverified platform/backend pair works.

## License

This project is licensed under the [MIT License](LICENSE). Parakeet runtime and model assets keep
their separate upstream license and attribution requirements, described in
[`docs/SETUP.md`](docs/SETUP.md#4-install-parakeet).

## Uninstall

```console
uv run stt-mcp unregister omo
uv run stt-mcp unregister opencode
uv run stt-mcp unregister claude-desktop
```

The repository workflow installs STT-MCP into `.venv` through `uv sync`; it does not create a uv
tool installation. Delete `.venv` only if you also want to remove that project environment.
Transcripts, configuration, model caches, and downloaded Parakeet assets remain until you remove
them explicitly.
