# cwsb — CoreWeave Sandbox marimo notebooks

`cwsb marimo edit` opens a marimo notebook in your local browser whose kernel
runs on a GPU inside a [CoreWeave Sandbox](https://docs.coreweave.com/products/sandboxes).
The sandbox is an implementation detail: `cwsb` creates, reuses, heals,
snapshots, and deletes it for you. Your project directory stays the source of
truth — notebooks and the dependency lockfile are plain git-tracked files.

This document is written to be sufficient on its own: a human or an AI agent
should be able to install, operate, and troubleshoot `cwsb` from here without
other context.

---

## Requirements

| Requirement | Details |
|---|---|
| `uv` | <https://docs.astral.sh/uv/> — the only local dependency; `cwsb` runs no compute locally |
| Credentials | `CWSANDBOX_API_KEY` — token with the **Sandbox User** IAM role from <https://console.coreweave.com/tokens> — **or** a W&B API key (`WANDB_API_KEY` + `WANDB_ENTITY` set to a sandbox-enabled team). Put either in the project's `.env` (auto-loaded, keep it gitignored) or export it. See [Authentication](#authentication) |
| GPU entitlement | GPU sandboxes are private preview, entitled **per CoreWeave organization**. Unentitled orgs fail at create in <2 s with a clear error (nothing billed) — contact your account team / forge-support@coreweave.com |
| OS | macOS/Linux tested; sandbox side is always Linux x86_64 |

## Install

```sh
uv tool install git+https://github.com/jbutt-wandb/cwsb
```

The repo is **private** for now, so the installer needs GitHub credentials with
access. If your git credential helper is already authenticated, the line above
just works. Otherwise use a personal access token:

```sh
uv tool install git+https://<YOUR_GITHUB_TOKEN>@github.com/jbutt-wandb/cwsb
```

⚠️ Never paste a real token into shared docs, shell histories you publish, or
committed files. The clean long-term path is making the repo public or
org-visible, after which the first form works for everyone.

Upgrade later with `uv tool upgrade cwsb`; remove with `uv tool uninstall cwsb`.

## Quickstart

```sh
mkdir my-notebooks && cd my-notebooks
echo 'CWSANDBOX_API_KEY=...' > .env     # or export it. No sandbox token? Your W&B key
                                        # works too: WANDB_API_KEY=... plus
                                        # WANDB_ENTITY=<sandbox-enabled team> — see Authentication

cwsb init                     # scaffold: pyproject (cu128 torch pins), notebooks/template.py,
                              # .gitignore, uv.lock. Add --vision for the VL/video stack.

cwsb marimo edit              # creates a GPU sandbox (~1-2 min first boot), starts marimo,
                              # prints the URL and opens your browser. Re-running reuses it.

cwsb uv add polars            # lock locally + sync the sandbox venv (~seconds);
                              # re-run the notebook cell and `import polars` works.

cwsb files add data.csv       # upload → /work/data/data.csv  (read it by absolute path)

cwsb down                     # pull notebooks home, snapshot /work, DELETE the sandbox.
                              # Billing stops. Next `edit` restores everything in minutes.
```

`notebooks/template.py` contains ready-to-run cells for common sandbox tasks —
GPU smoke test, browsing `/work` data with a reactive file browser, displaying
media from `/work/data` — copy cells from it rather than writing from scratch.
Because it's scaffolded by the installed `cwsb`, it's always-in-sync
documentation of working idioms, which is especially useful when a coding agent
is driving the sandbox.

## Command reference

Every command is per-project: `cwsb` anchors to the nearest `pyproject.toml`
at or above the current directory (like uv). Side effects are stated explicitly.

| Command | What it does | Side effects |
|---|---|---|
| `cwsb init [--vision] [--cpu]` | Scaffold a sandbox-ready project in the cwd and run `uv lock`. `--vision` adds transformers/torchvision/torchcodec/av; `--cpu` makes a torch-free, cheaper preset | Writes `pyproject.toml`, `.gitignore`, `notebooks/template.py`, `uv.lock`. Refuses if `pyproject.toml` exists (prints adoption steps instead) |
| `cwsb marimo edit [nb.py] [--gpu\|--cpu] [--lifetime 8h] [--fresh] [--no-browser]` | Ensure a sandbox exists (create, restore snapshot, or reuse the running one), push `notebooks/*.py`, ensure marimo is serving, open the browser (deep-linked if `nb.py` given; file is created if missing) | **Creates a billed sandbox** if none is running (billing runs until `down`/`cleanup`/lifetime cap). `--fresh` ignores the saved snapshot. Push overwrites remote notebook copies with local ones |
| `cwsb marimo new [nb.py]` | Create a new local notebook and open it | Same as `edit` |
| `cwsb marimo run <nb.py> [--public]` | Serve a notebook as a read-only app. Token-protected by default; `--public` disables auth on an internet-reachable URL (prints a loud warning) | Restarts the marimo server (edit and run share one port); `edit` switches back |
| `cwsb marimo restart` | Restart the marimo server: fresh kernels, same URL/token. Use after env changes or ghost errors | Running cells die; browser tabs prompt to reconnect |
| `cwsb uv add\|remove <pkg…>` | Update `pyproject.toml` + `uv.lock` locally (nothing installs on your machine — GPU-only wheels are fine) and sync the sandbox venv | Edits pyproject/lock; packages importable in running notebooks in seconds — except packages shipping new native CUDA libs (`nvidia/*`), which need `cwsb marimo restart` (cwsb detects this and says so; `--restart` does it for you). Works with no sandbox (syncs on next `edit`) |
| `cwsb uv sync` | Re-lock if `pyproject.toml` was hand-edited, then sync the sandbox | Same |
| `cwsb files add <path…> [--to /work/data]` | Upload files (≤500 MB each; creates the remote dir) | Overwrites same-named remote files. For bigger files download sandbox-side: `cwsb exec -- curl -L -o /work/data/f <url>` |
| `cwsb files get <remote…> [--to .]` | Download files from the sandbox | Overwrites same-named local files |
| `cwsb push` / `cwsb pull` | Sync `notebooks/*.py` local → sandbox / sandbox → local (top-level `.py` only) | Push favors local copies; pull skips unchanged files |
| `cwsb status` | Project, sandbox state, mode, snapshot id, URL + access token | None (read-only) |
| `cwsb down [--no-weights]` | Pull notebooks → snapshot `/work` (prints size + ETA; retries flaky snapshot RPCs 5×) → delete the sandbox → GC the previous snapshot. `--no-weights` deletes the HF cache (`/work/hf`) first | **Stops billing.** The snapshot (paid storage) is the restore point for the next `edit`. With `--no-weights`, model weights re-download on next use |
| `cwsb cleanup` | Delete ALL sandboxes carrying this project's tag — no pull, no snapshot | **Destroys un-pulled/un-snapshotted work.** Recovery tool for wedged/failed creates and orphans |
| `cwsb exec -- <cmd>` | Run a shell command on the sandbox with the full env (venv on PATH, HF_HOME, LD_LIBRARY_PATH) | Whatever the command does |
| `--project <dir>` (global) | Anchor to an explicit project directory instead of walking up from cwd | — |

## Configuration — `[tool.cwsb]` in pyproject.toml

| Key | Default | Meaning |
|---|---|---|
| `gpu` | `true` | Create GPU sandboxes (1× GPU — currently RTX PRO 6000 96 GB or H100 80 GB, the pool decides). `false` = CPU-only (much cheaper, ~5 s boot) |
| `lifetime` | `"8h"` | Hard lifetime cap per sandbox (`90m`, `2d`, max 30 d). Fixed at creation, **cannot be extended** |
| `tag` | `cwsb-marimo-<dir>-<user>` | Sandbox tag; `cleanup` reaps only this tag. Set explicitly to adopt an existing sandbox/snapshot lineage |
| `port` | `2718` | marimo port behind the HTTPS endpoint |
| `cpu` | preset | CPU cores. Unset uses the preset for the active mode: `8` (GPU) / `4` (CPU-only). An explicit value overrides whichever preset applies |
| `memory` | preset | CPU RAM (e.g. `"64Gi"`). Unset uses the preset: `"32Gi"` (GPU) / `"8Gi"` (CPU-only); an explicit value overrides either. This is host RAM, not GPU memory — raise it (or stream weights to the GPU, see [Concepts](#concepts--read-before-relying-on-this-in-anger)) before loading big checkpoints |
| `mount_size` | `"100Gi"` | Size of the `/work` snapshot mount |
| `image` | `python:3.12-bookworm` | Container image (needs git/gcc/curl for ML stacks) |
| `apt_packages` | `[]` | Extra apt installs at bootstrap (ffmpeg is always installed) |
| `marimo_autorun` | `false` | `false` = opening a notebook in the editor runs nothing (see [Concepts](#concepts--read-before-relying-on-this-in-anger)). `true` restores marimo's run-on-open default. Edit mode only; `cwsb marimo run` apps always execute |

## Authentication

Credentials resolve once per command, in this order:

1. **`CWSANDBOX_API_KEY`** (env or `<project>/.env`) — a CoreWeave token with
   the **Sandbox User** role. If W&B credentials are also available, the key is
   pre-flighted with one cheap RPC: a key the platform **rejects** (expired,
   revoked, mistyped) triggers a loud warning and a fall-back to the W&B
   credentials. Transient network errors never trigger the fall-back — a blip
   must not silently switch identity (and billing entity).
2. **W&B credentials** — `WANDB_API_KEY` (env or `.env`) or a prior
   `wandb login` (`~/.netrc`). The sandbox is created under your W&B
   **entity**, and that entity must be sandbox-enabled — your personal default
   entity usually isn't. Set `WANDB_ENTITY=<sandbox-enabled team>` in `.env`.
   The optional `wandb` dependency ships with `cwsb`; nothing extra to install.

With neither present, every command exits immediately with setup instructions.

## Concepts — read before relying on this in anger

- **Project scoping.** `cwsb` walks up from your cwd to the nearest
  `pyproject.toml`, exactly like uv. Running it inside an unrelated Python repo
  anchors there — use `--project` or cd to the right root. State lives in
  `<root>/.sandbox-state.json` (gitignored): sandbox id, snapshot id, session token.
- **Persistence = `/work` + snapshots, nothing else.** Only the `/work` mount
  survives: the venv, uv cache, `HF_HOME` (model weights), `/work/notebooks`,
  `/work/data`. Anything outside `/work` — including apt packages — dies with
  the sandbox (bootstrap reinstalls apt deps each boot). `cwsb down` takes the
  snapshot; **lifetime-cap expiry does NOT** — it deletes the sandbox with no
  pull and no snapshot, losing everything since your last `down`/`pull`.
- **CPU RAM is small next to the GPU — stream big checkpoints.** The default
  GPU sandbox has 32 Gi of host RAM against 80–96 GB of GPU memory, and
  `from_pretrained` without placement stages weights in CPU RAM first (worse,
  upcast to float32). Pass `dtype="auto", device_map={"": 0}` so weights stream
  straight to the GPU — at the default RAM that's the difference between a
  clean load and an OOM that first kills the kernel, then can take the whole
  VM down; the platform recreates it with an **empty `/work`**, losing
  everything since your last `down` (venv, notebooks, HF cache). For genuinely
  RAM-hungry work raise `memory` in `[tool.cwsb]`; big HF caches may also need
  `mount_size` above its 100Gi default.
- **URL and token rotate every session.** Each created sandbox gets a fresh
  internet-reachable HTTPS URL; marimo's access token is the only auth. Treat
  the tokenized URL as a password. `cwsb status` reprints it.
- **Billing** is per-millisecond from sandbox-ready until deletion, plus paid
  storage for the snapshot between sessions. `cwsb down` when stepping away;
  the lifetime cap is the backstop, not the habit.
- **The cu128 index rule (torch family).** PyPI's default torch-family builds
  are CUDA-13 and ABI-incompatible with this stack. `torch`, `torchvision`,
  `torchaudio`, `torchcodec` must resolve from the `pytorch-cu128` index —
  `cwsb init` pins all four in `[tool.uv.sources]`; add any other torch-family
  lib (xformers, torchao, …) to that list **before** `cwsb uv add`-ing it.
  Watch the version lag: the cu128 index numbers differently (e.g. torchcodec
  is `0.11.x+cu128` there, matched to torch 2.11, while PyPI shows 0.17) —
  loosen version floors accordingly.
- **Opening a notebook runs nothing.** Bootstrap sets marimo's
  `auto_instantiate = false`, so loading a notebook page (or reloading it after
  `cwsb marimo restart`) never executes the cell graph — on a GPU notebook,
  run-on-open can mean a multi-GB model load as a page-load side effect. Press
  run once: running a cell executes only its not-yet-run ancestors, so
  expensive unrelated branches stay cold. Set `marimo_autorun = true` in
  `[tool.cwsb]` to restore marimo's default; either way `cwsb marimo run`
  (app mode) always executes. Applies to every sandbox created after this —
  the config lives outside `/work`, so bootstrap rewrites it on each create,
  snapshot restores included; only a sandbox already running keeps the old
  behavior until recreated.
- **marimo's in-editor package installer is ephemeral.** It bypasses the
  lockfile; the next sync reverts it, and an unpinned banner install can drag
  torch onto an incompatible CUDA build. `cwsb uv add` is the only install
  that sticks.

## Troubleshooting (every entry field-tested)

| Symptom | Cause | Fix |
|---|---|---|
| "no capacity … retrying" / `RESOURCE_EXHAUSTED` on create | GPU pool at capacity | `cwsb` auto-retries ~20 min with backoff; if it gives up, try later or forge-support@coreweave.com |
| `insufficient permission to create a sandbox in entity` (W&B auth) | The W&B entity isn't sandbox-enabled — personal default entities usually aren't | Set `WANDB_ENTITY=<sandbox-enabled team>` in `.env` (cwsb prints this hint). No enabled team? forge-support@coreweave.com |
| "CWSANDBOX_API_KEY was rejected — falling back to W&B credentials." | The sandbox key is expired/revoked/mistyped and W&B credentials were available | Working as intended; mint a fresh token at <https://console.coreweave.com/tokens> (or delete the stale key from `.env`) to silence the warning |
| "create attempt N failed … recreating" during `edit` | Platform-side failed/wedged create (sandbox lands in `failed`, or sits in CREATING >15 min; unbilled) | Handled automatically: the dead sandbox is deleted and recreated, up to 3 attempts / ~30 min total. If all attempts fail, try later or forge-support@coreweave.com |
| Sandbox status `failed` found later (e.g. after an interrupted run) | Same platform-side failure, discovered after the fact | `cwsb cleanup`, then `cwsb marimo edit` |
| "status-poll blip … retrying" while waiting for RUNNING | Per-RPC `Deadline Exceeded` from the status API — the create is still progressing | Handled automatically: polling retries within the wait budget; the create is never aborted for a poll timeout |
| "transient connection issue … retrying" (`failed to connect` / `tcp handshaker shutdown`) | gRPC data-plane blip; self-heals in ~30–60 s, the sandbox keeps running | Handled automatically: commands retry (3×); `down` is maximally stubborn (~5 min) and warns loudly if it still can't reach the sandbox — **re-run `cwsb down`**, it may still be billing |
| Notebook hangs at "Starting kernel…" then "kernel not found"; marimo log says `Rejected WebSocket connection from origin … pass it to --allow-origins` | marimo ≥ 0.26 refuses kernel WebSockets from origins not allow-listed at launch; the public HTTPS endpoint is such an origin | `cwsb` passes `--allow-origins <public origin>` on every launch; a sandbox started by an older `cwsb` just needs `cwsb marimo restart` |
| After `cwsb marimo restart`, open tabs land on marimo's login page | Restart rotates marimo's session cookie (the token itself is unchanged) | Re-visit the `?access_token=` URL that `restart` prints |
| Kernel killed: "ran out of memory … Peak memory: 32768 MiB" — worst case the VM dies too and comes back with an **empty `/work`** | A big allocation (typically a checkpoint staged — often float32-upcast — in CPU RAM) hit the sandbox's RAM limit | Load with `dtype="auto", device_map={"": 0}` so weights stream to the GPU, and/or raise `memory` in `[tool.cwsb]` (see [Concepts](#concepts--read-before-relying-on-this-in-anger)) |
| "kernel not found" in the browser; sandbox `running` but `/work` is empty | The platform restarted the sandbox's VM (observed under kernel-OOM pressure, once idle) — status stays `running` with nothing in the control plane, but `/work` and `/tmp` come back wiped | Handled automatically: the next `cwsb marimo edit` detects the hollow `/work`, warns, re-bootstraps, and re-pushes local files. Everything since the last `cwsb down` snapshot is gone — only `down` snapshots protect `/work`, so `down` when stepping away |
| Notebook shows errors that don't match reality ("Reconnected" banner; traceback cites code not on disk) | marimo resurrects cached session outputs; kernels also go stale when the venv changes under them | `cwsb marimo restart` + hard-refresh the page; stubborn ghosts: `cwsb exec -- rm -rf /work/notebooks/__marimo__/session` first |
| `ImportError: libcudnn.so.9` or other missing nvidia libs after mixed installs | cu12/cu13 nvidia wheels share install dirs and clobber each other's files on uninstall | `cwsb exec -- "cd /work/project && uv sync --locked --reinstall"` (seconds, from warm cache) |
| Notebook insists a just-installed package "is not installed" (marimo "Missing packages" banner), but `cwsb exec -- python -c "import X"` works | The import actually died on a native lib (`OSError: lib*.so*`, e.g. `libnppicc.so.12`) — the running marimo server resolved `LD_LIBRARY_PATH` once at launch, so `nvidia/*` lib dirs installed later are invisible to its kernels; `exec` re-resolves per command, hence the split brain | `cwsb marimo restart` (or `cwsb uv add --restart …`); `cwsb uv add/sync` detects new native lib dirs and tells you when a restart is needed |
| torchcodec `OSError: Could not load this library` | Needs the cu128 build + apt ffmpeg + NVIDIA lib path, all three | All baked in (`init` pins, bootstrap installs ffmpeg, env block exports the lib path). From a bare shell, run via `cwsb exec` so the env applies |
| torchcodec CUDA decoding fails with `OSError: libnppicc.so.12` | torch 2.11 cu128 wheels don't ship NPP; torchcodec's CUDA decoder needs `nvidia-npp-cu12` | `cwsb uv add nvidia-npp-cu12`, then `cwsb marimo restart` (new native lib — see the row above). `cwsb init --vision` scaffolds already pin it |
| Snapshot phase of `down` takes minutes | Snapshot time scales with `/work` payload (torch stack + model weights add up) | Normal — `down` prints the size and an ETA (~1 min at 7 GB, ~7 min at 24 GB); `down --no-weights` drops the HF cache first to keep snapshots small when you've pulled big checkpoints |
| `uv sync` log says `Removed virtual environment … Creating …` on a restored sandbox | Image Python micro-version drift invalidates the venv | Normal — reinstalls everything from the `/work` cache in ~2 s |
| gRPC `UsageError: Channel is closed.` traceback after a command | SDK async teardown noise | Filtered by `cwsb`; ignore any variant that leaks |
| uv warning about `VIRTUAL_ENV` not matching | An active venv vs. the project | Harmless; `cwsb` strips it for inner uv calls |

## Adopting an existing project

`cwsb init` refuses to overwrite a `pyproject.toml`. To adopt: add a
`[tool.cwsb]` section (optional — defaults are fine; set `tag` to keep an
existing sandbox/snapshot lineage), pin any torch-family deps to the
`pytorch-cu128` index in `[tool.uv.sources]` (run `cwsb init` in an empty dir
to copy the exact block), run `uv lock`, then `cwsb marimo edit`.
