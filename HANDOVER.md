# Handover

Last updated: 2026-11-25
Repository: https://github.com/michael-borck/reelreader
License: MIT
Main is protected: PR + `validate` checks required, squash only.

## What this is

Reelreader turns a recorded lecture into seekable moments and answers questions
about it with citations. Local-first, BYOK, no telemetry.

One Python engine, three surfaces:

| Surface | Status | Entry point |
|---|---|---|
| CLI / PyPI | working | `reelreader` |
| Local HTTP API | not started (story 11) | `reelreader serve` |
| Desktop (Tauri) | not started (stories 8–9) | `desktop/` does not exist yet |

## Current state

Milestones from `docs/SPEC.md` §20:

- **M0 — skeleton:** done (config, providers, doctor, spec)
- **M1 — text loop:** done (stories 1–7)
- **M2 — desktop:** not started (stories 8–9)
- **M3 — visual:** not started (stories 13, plus the frame view)
- **M4 — full multimodal:** not started (story 14)
- **M5 — ship:** not started (story 16)

Stories 1–7 are complete in `docs/STORIES.md`, except the eval-dependent boxes
deliberately left open for story 12.

What works today, verified on a real spoken clip:

```bash
reelreader add lecture.mp4
reelreader index --model tiny          # transcode, transcribe, segment, embed
reelreader search "p value"
reelreader ask "What is a p value?"
```

- `ask` returned a grounded answer citing `0:00`, dense score 0.737.
- `ask "What is the capital of France?"` returned the abstention message and
  the nearest moment.
- `--json` returns answer, abstention flag, reason, citations, and retrieval
  trace.

Chat was verified against Ollama `gemma4` through the OpenAI-compatible
endpoint. Embeddings were local `bge-small-en-v1.5`.

## Quick start

```bash
cd reelreader
uv venv
uv pip install -e '.[local,asr,dev]'    # local embeddings + Whisper + tooling
.venv/bin/reelreader init
.venv/bin/reelreader doctor
```

Offline chat through Ollama:

```bash
export REELREADER_CHAT_BASE_URL=http://localhost:11434/v1
export REELREADER_CHAT_MODEL=gemma4:latest
export REELREADER_CHAT_API_KEY_ENV=OLLAMA_KEY   # leave OLLAMA_KEY unset
```

Or edit `reelreader.toml`:

```toml
[chat]
provider = "openai"            # the protocol, not the company
base_url = "http://localhost:11434/v1"
model = "gemma4:latest"

[embed]
provider = "local"
model = "BAAI/bge-small-en-v1.5"
dim = 384
```

Anthropic is chat-only (no embeddings API). Configure it as:

```toml
[chat]
provider = "anthropic"
model = "claude-sonnet-4-5"
api_key_env = "ANTHROPIC_API_KEY"
```

## Architecture

```
add ─▶ probe ─▶ transcode ─▶ transcribe ─▶ segment ─▶ embed ─▶ index
                                                        │
question ─▶ retrieve (dense + BM25, RRF) ─▶ grounded prompt ─▶ citations
```

| Path | Responsibility |
|---|---|
| `src/reelreader/cli.py` | Typer command surface |
| `src/reelreader/config.py` | TOML + env precedence, validation |
| `src/reelreader/library.py` | SQLite schema, videos, segments, jobs |
| `src/reelreader/ingest.py` | SHA-256 dedupe, folders, yt-dlp |
| `src/reelreader/media.py` | ffprobe inspection |
| `src/reelreader/pipeline.py` | resumable transcode → transcribe → segment |
| `src/reelreader/transcribe.py` | word times, sentence building, faster-whisper |
| `src/reelreader/segment.py` | 20–42 s moments, clips, wavs, keyframes |
| `src/reelreader/embed.py` | normalised matrices, library manifest |
| `src/reelreader/search.py` | dense, BM25, RRF hybrid |
| `src/reelreader/rag.py` | prompt, citation mapping, abstention |
| `src/reelreader/providers/` | OpenAI-compatible + Anthropic chat; local + OpenAI embeddings |

Data layout (default `~/Reelreader`):

```
library.db
videos/<id>/{source.*,proxy.mp4,audio.wav,transcript.json,segments.json,segments/}
index/manifest.json
index/<id>/text.npy
```

The index is derived data. Deleting `index/` costs time, not content.

## Conventions

- Trunk-based: branch → PR → squash merge. `main` is protected.
- Required checks are the matrix contexts, not the job name:
  `validate / validate (3.11)`, `(3.12)`, `(3.13)`.
- CI calls `michael-borck/app-hq/.github/workflows/ci-python.yml@main`.
- Local gates:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/basedpyright          # standard mode, must be 0/0
.venv/bin/pytest                # 115 tests
```

- No explanatory comments; docstrings say why a module exists.
- `docs/SPEC.md` is the contract. Change it before changing behaviour.
- `CONTEXT.md` holds vocabulary and invariants; read it first.

## Gotchas

1. **Pin `av<19`.** faster-whisper 1.2.x passes `metadata_errors` to
   `av.open`, which PyAV 19 removed. Symptom:
   `open() got an unexpected keyword argument 'metadata_errors'`.
2. **Local embedder is lazy.** Constructing it does not download a model; the
   first `embed_texts` does. Do not make it eager again, or `ask` with no index
   will download ~130 MB before saying "no index".
3. **Manifest row order is load-bearing.** `segment_ids` must match the matrix
   rows. Re-segmenting invalidates the index; the manifest check catches it.
4. **Citations are numbered internally.** The model sees `[1]`, `[2]`; the
   server maps to ids. An answer with no valid citation becomes an abstention.
5. **`MIN_DENSE_SCORE = 0.25` is provisional.** Calibrate it in story 12.
6. **macOS on this exFAT drive creates `._*` files.** Ruff is configured to
   exclude them; delete them before committing if `git status` shows them.
7. **`gh pr create` can return 502 while still creating the PR.** Verify with
   `gh pr list --head <branch>` before retrying, or you will open duplicates.
8. **Tests isolate `HOME` and `cwd`** via `tests/conftest.py`. Keep that fixture
   when adding tests that read config.
9. **Media artifacts are video-only.** Clips are `ultrafast` and carry no audio;
   the sibling `.wav` is the audio. Do not assume a clip has sound.
10. **Large caches:** Whisper models live under `~/.cache/huggingface`; fastembed
    under its own cache. First runs download; later runs are offline.

## Next work

In order, from `docs/STORIES.md`:

1. **Story 8–9 — desktop.** Tauri v2 shell spawning `reelreader serve` as a
   sidecar (SPEC §16, ADR 0001), then the three-pane UI in `docs/UX.md`.
2. **Story 11 — HTTP API.** Endpoints in SPEC §15, SSE progress, launch token.
3. **Story 12 — eval harness.** `data/eval/manual.jsonl`, recall@5, MRR, a
   view × tier matrix. This closes the open boxes in stories 5–6 and calibrates
   the abstention threshold.
4. **Story 13 — visual tier.** Keyframes are already written; add the frame
   embedding and filmstrip.
5. **Story 14 — full multimodal.** Audio/video/fused views, MRL, NaN checks.
6. **Story 16 — packaging.** Wheel + sdist, signing/notarisation, registry entry.

## Five-minute verification

```bash
TMP=$(mktemp -d)
say -v Samantha -o "$TMP/s.aiff" "Today we discuss p values. A p value measures how likely the data are under the null hypothesis."
ffmpeg -y -v error -f lavfi -i "color=c=white:s=640x360:r=10" -i "$TMP/s.aiff" \
  -shortest -c:v libx264 -preset veryfast -c:a aac "$TMP/lecture.mp4"
export REELREADER_LIBRARY="$TMP/lib"
.venv/bin/reelreader add "$TMP/lecture.mp4"
.venv/bin/reelreader index --model tiny
.venv/bin/reelreader search "p value"
REELREADER_CHAT_BASE_URL=http://localhost:11434/v1 \
REELREADER_CHAT_MODEL=gemma4:latest \
REELREADER_CHAT_API_KEY_ENV=OLLAMA_KEY \
  .venv/bin/reelreader ask "What is a p value?"
```

## Where to read next

- `docs/SPEC.md` — product and technical contract
- `docs/UX.md` — the three-pane loop, citation behaviour, presenter window
- `docs/STORIES.md` — backlog with acceptance criteria
- `docs/adr/0001-python-core-tauri-sidecar.md` — why Python + Tauri
- `CONTEXT.md` — vocabulary, invariants, module map
