# Murmur — handoff

**Location:** `/Users/a/Documents/deepseek-harness/default-workspace/murmur`
**Status:** working prototype, verified, daemon stopped — ready to launch
**One-liner:** hold Right Option (⌥), speak, release — locally transcribed text is pasted at the cursor in any app.

---

## The plan

Build a Wispr-Flow-style dictation tool without rebuilding the engine:

1. Use the existing engine — prebuilt `whisper.cpp` from Homebrew (Metal acceleration, no compiling, no cloud).
2. Write a thin wrapper that owns the three things whisper.cpp does not do:
   - a **global hold-to-talk hotkey** (works while another app is focused),
   - **microphone capture** while the key is held,
   - **pasting** the transcript at the cursor in whatever app is focused.
3. Keep it configurable and debuggable: `config.toml`, a `--doctor` health check, file-transcription mode for testing without a mic.
4. No account, no API key, no network at runtime.

Deliberately out of scope for v1: floating recording HUD, meeting transcription, LLM cleanup pass, app-store packaging.

## What is already done

- [x] `whisper.cpp` 1.9.5 installed via Homebrew (bottle — nothing compiled).
- [x] Model `ggml-large-v3-turbo-q5_0.bin` (547 MB) downloaded to `models/`.
- [x] Python 3.14 venv `.venv/` with `numpy`, `sounddevice`, `pyobjc-framework-Quartz`.
- [x] `murmur.py` — event-tap hotkey → queue → worker thread → record → `whisper-cli` → paste.
- [x] `config.toml`, `setup.sh`, `murmur` launcher, `README.md`, `.gitignore`.
- [x] Single-instance lock (`.murmur.lock`), clean Ctrl-C/SIGTERM shutdown, sound cues, error notifications.
- [x] Silence guard: recordings below a level threshold are dropped and never pasted as `"."`.
- [x] Speed (16 Nov): default model now `ggml-small-q5_1.bin`, kept loaded in a private `whisper-server` (`model.keep_loaded`). Warm take 0.46 s (2.4 s clip) / 0.6 s (9 s clip), was 2.6–3.1 s; same words on test clips. Falls back to `whisper-cli` if the server dies. Large-turbo is still in `models/` for heavy accents. Benchmarks: base 0.2–0.3 s with small slips; large-turbo q8_0 no faster than q5_0.
- [x] Mic switch (17 Nov): PortAudio -9986 after the default input changed (External Microphone -> MacBook Air Microphone); PortAudio caches devices at init. `Recorder.start` now re-inits PortAudio (`sd._terminate/_initialize`) and retries once on failure.
- [ ] Girlfriend install (25 Nov, live): Command Line Tools installed by hand (`xcode-select --install`), because the Homebrew-driven download hung. The Homebrew install first failed with a GitHub SSL timeout, then succeeded when re-run by hand. Last step given: re-run `install.sh`. Final result ("Murmur is ready", permissions, mic) not confirmed yet. Idea: make install.sh retry the Homebrew installer once.
- [x] Sharing with girlfriend (25 Nov): `share.sh` makes `~/Desktop/Murmur.zip` (code only, no models/venv/clips/state/HANDOFF). `install.sh` (her Mac): copies to `~/Murmur`, Homebrew + `whisper-cpp llama.cpp python@3.13`, venv, downloads large-turbo/small/silero + `gemma-3-4b-it-Q4_K_M.gguf`, patches her config.toml cleanup model to Gemma, state `{"language":"nl"}`, builds Murmur.app (only if missing), guides Accessibility + Input Monitoring, opens app once for mic prompt, then LaunchAgent. `LEESMIJ.txt` = Dutch steps for her. Dutch grammar bench (`.bench/nl_cleanup.py`, 14 messy NL transcripts): Qwen2.5-3B 3/14 rejected + one meaning error ("vanavond"->"vannacht"); Gemma-3-4B 14/14 accepted, dt-fixes right (luistert, wordt, betaald), ~1.3 s vs 1.1 s. Both keep some fillers (eh, nou ja). Tested: zip + install steps 1-4 in a fake HOME, fresh venv transcribes Dutch. NOT tested: steps 5-7 (would overwrite this Mac's Murmur.app/LaunchAgent, same label). Own Murmur still uses Qwen (config unchanged); Gemma file is in models/ if wanted.
- [x] Freeze-proofing (18 Nov): user twice found the pill stuck on "Listening · AUTO" and Murmur would not quit. ROOT CAUSE (from `sample`): the worker thread was deadlocked in `Recorder.stop()` -> PortAudio `AudioOutputUnitStop` -> CoreAudio `HALB_Mutex::Lock`, after the input device changed ("microphone changed" in log). State stayed RECORDING; shutdown hit the same lock, so `bootout` left an orphan Python holding `.murmur.lock`. Fixes: (1) `Recorder.stop` closes the stream on a side thread, waits max `MIC_CLOSE_TIMEOUT_S` 1.5 s, keeps the recorded audio; if it times out `recorder.wedged` -> after the take is typed, `_restart()` (kill servers, exit 3; launchd KeepAlive restarts, throttle 30 s); callback ignores buffers via `recorder.active`. (2) `_watchdog` thread every 0.15 s: re-enables a disabled event tap (also handled in the tap callback for DisabledByTimeout/UserInput — seen once at startup), ends a take when the hotkey is physically up for 2 polls (`CGEventSourceKeyState` OR flags state), ends takes > 120 s, restarts if a take hasn't ended 10 s after asking, restarts if BUSY > 60 s. (3) Quit/SIGTERM force-exits after 5 s. `state` is a property stamping `state_since`. Tested in-process: real mic open/close 0.12 s; simulated hung stop returns in 1.5 s with audio and restarts; missed key-up ends in 0.33 s; never-ending take restarts at 10 s; stuck BUSY restarts; quit failsafe armed.
- [x] No clipboard at all (17 Nov): user still saw dictations "copied to clipboard" — macOS 26+ keeps its own clipboard history, so even the brief set-then-restore was recorded. `paste_text` now types the text via `type_text()` (CGEventKeyboardSetUnicodeString, 20 UTF-16 units per event, flags cleared, 8 ms between chunks). `[output] method = "clipboard"` brings back the old Cmd-V paste. Tested with captured events (text exact incl. emoji, clipboard changeCount unchanged); not yet tried in every app — if an app drops/garbles characters, raise the delay or use method = "clipboard".
- [x] Faster Dutch in Auto (17 Nov): when the small model's text already reads as Dutch (`text_language` == "nl"), `_auto` now forces `nl` on the large model instead of running its auto-detect. Dutch 2.9-3.0 s -> 1.75-1.9 s (8 Dutch TTS clips, Xander/Ellen); English unchanged (10 real clips, same text). Large-model auto-detect is still used when the small model's text is empty/unclear/other. Untested risk: Dutch-accented English that the small model writes as Dutch would now be forced to Dutch (never seen in the 10 real English clips).
- [x] Auto language (16 Nov): menu `Auto (English/Dutch)`, now the saved default. `Engines._auto`: small model with auto-detect; if `text_language()` (EN/NL common-word count) says English or too short -> done (~0.5 s); else large model auto-detect (~3 s), forced Dutch if output is neither. Real voice 10/10 right language; TTS 6/7 (robotic Dutch voice read as English). Probability-based detection (verbose_json) was tried and dropped: +1.3 s.
- [x] Murmur.app + real-voice tuning (16 Nov): Python.app has no NSMicrophoneUsageDescription, so background mic was silently denied. `app/build.sh` builds `~/Applications/Murmur.app` (ad-hoc signed C launcher `app/launcher.c` spawning the venv python; bundle id com.murmur.dictation, LSUIElement). LaunchAgent now runs that binary; mic prompt only appeared when opened via `open` once. DO NOT rebuild casually: a new ad-hoc signature can drop the mic grant. Log redirect lives in murmur.py main(). `ensure_microphone_access()` logs/requests mic at start. Last 10 takes kept in `.clips/` (raw+sent wav+json). Real-voice clips: whisper-server now `-bs 5 -bo 5` (fixed "the book of Flight Amalega" -> "to book a flight to Malaga"), dictionary filled with user's names. Dutch on large stays best. Speaking Dutch with EN selected makes Whisper translate to English.
- [x] Auto-start (16 Nov): LaunchAgent `~/Library/LaunchAgents/com.murmur.dictation.plist` runs `.venv/bin/python -u murmur.py` at login, restarts on crash (not after Quit), log `~/Library/Logs/murmur.log` (a log inside ~/Documents made launchd fail with exit 78). TCC now attaches to Python.app: user granted Input Monitoring (Python + python3.14) and Accessibility (Python). Restart: `launchctl kickstart -k gui/$(id -u)/com.murmur.dictation`. Do not also run `./murmur` while it is loaded (lock).
- [x] Short words (16 Nov): "check", "yes", "go", "done" were dropped by the speech gate. MIN_VOICED_S 0.25 -> 0.1, TRIM_END_S 0.12 -> 0.05; all five words now transcribe in en+nl, silence/clicks/noise still dropped.
- [x] Grammar fixer (16 Nov): `cleanup.py` runs Qwen2.5-3B-Instruct Q4_K_M (`models/`, 2.1 GB) in a private `llama-server`; few-shot prompt, temp 0. Guards: length ratio 0.5-1.4, word similarity >= 0.6, no real word may vanish (`lost_words`), added quotes stripped; any failure pastes the raw transcript. Menu toggle `Fix grammar & typos`, saved in `.murmur-state.json`. Adds ~0.2-0.6 s. Prompt-injection test ("write a poem") rejected by the guard.
- [x] Accuracy (16 Nov): start trim 0.15 s -> 0.04 s (it was cutting first words; halved Dutch word errors). Dutch now runs on large-v3-turbo via `model.per_language` (`Engines` class, one whisper-server per model); English stays on small. Dutch TTS bench (12 clips, speech 50 ms after press): small 31% WER/0.56 s, medium 21%/0.90 s, large-turbo 16%/1.27 s. Stock-phrase filter shrunk so real "thank you" is kept.
- [x] Dutch (16 Nov): menu-bar item `🎙 EN/NL` (hud.MenuBar) switches the per-request language, saved in `.murmur-state.json`; pill shows `Listening · NL`. Main loop now pumps NSApp events (hud.pump) so the menu is clickable. Dutch test clip 0.42 s, one word wrong (avondkitten/avondeten) with the small model. Dutch subtitle hallucinations filtered.
- [x] Noise fix (16 Nov): user got random words from key clicks/noise. Now: trim 150 ms start / 120 ms end (key clicks), speech gate = >=0.1 s (was 0.25) of 20 ms frames above 3x noise floor, Silero VAD (`models/ggml-silero-v5.1.2.bin`, `--vad`) in whisper, drop stock hallucinations ("thank you", "you"...). Also fixed `supported_flags`: whisper prints `--help` to stderr, so `-np/-sns/--vad` were never detected before. Tests: silence/clicks/noise dropped; speech 0.30–0.39 s, word-perfect.
- [x] Clipboard kept (16 Nov): `restore_clipboard` now defaults to true and restores every clipboard type (text, images, files) 0.5 s after the paste, via NSPasteboard.
- [x] Language fixed to `en` (16 Nov): `auto` misheard Dutch-accented English as Dutch/Welsh in real use. Auto-send (Enter after paste) was tried and removed at the user's request.
- [x] On-screen indicator (`hud.py`, 16 Nov): pill at bottom-center of the screen with the mouse — red dot + live mic bars + "Listening" while held, amber "Transcribing…" until paste, then hidden. `ui.hud = false` turns it off; `./murmur --hud-demo` shows it for 5 s.
- [x] Quiet-audio normalisation; custom vocabulary via whisper `--prompt`; hotkey configurable (`right_option`, `fn`, `f13`…).

### Verified, with evidence

| Check | Result |
| --- | --- |
| Clean audio → text | `say`-generated clip transcribed **word-perfect** through the real pipeline |
| Hotkey → recording | synthetic Right-Option press produced `listening…` in the daemon log |
| Full cycle | hold → speak (played through speakers, re-captured by mic) → release → transcript printed |
| Clipboard | `pbpaste` returned the exact transcript with trailing space |
| Warm latency | **1.52 s** for a 6 s clip (cold, first ever run: ~7 s Metal compile) |
| Lifecycle | second instance refused; Ctrl-C printed `bye` and exited cleanly |

### Not verified (blocked by the agent's sandbox, not by the code)

- ⌘V actually landing inside a real app: screen recording and AppleScript automation are denied to the agent.
- The permission flow from a normal Terminal: this agent's process already had Accessibility, so the "grant it yourself" path was never exercised end to end.

## Current running state

**Nothing is running.** The last daemon exited cleanly on shutdown (`[murmur] bye`) and released its lock; `.murmur.lock` may still sit on disk but is not held, and a fresh launch was confirmed to work afterwards.

Start it with:

```bash
cd /Users/a/Documents/deepseek-harness/default-workspace/murmur
./murmur --doctor   # permissions first
./murmur            # then run, leave the window open
```

If a copy is ever left running and you see `murmur is already running`, clear it with `pkill -f murmur.py`.

Run it **from a normal terminal, not from inside a sandboxed app** — see the Metal cache gotcha below.

## How it works

```
CGEventTap (listen-only, flagsChanged/keyDown)
  └─ enqueue ("trigger_down" | "trigger_up" | "cancel")
       └─ worker thread
            ├─ sounddevice InputStream (48k/44.1k/32k/16k, mono float32)
            ├─ stop → resample to 16k → speech gate → normalise
            ├─ whisper-cli -m model -f clip.wav -nt -np -sns -l auto [--prompt "Vocabulary: …"]
            └─ pbcopy + CGEvent ⌘V  (or print with paste = false)
```

Threading: the tap callback never blocks (queue only); the worker is single-threaded, so one dictation at a time. A run loop is pumped in 0.25 s slices so Ctrl-C is handled promptly.

## Layout

| Path | Role |
| --- | --- |
| `murmur` | launcher: creates the venv on first run, then `exec`s the wrapper |
| `murmur.py` | everything: config, recorder, whisper client, paste, event tap, doctor |
| `config.toml` | hotkey, model, language, dictionary, paste/clipboard, sounds |
| `setup.sh` | engine + model + venv (idempotent) |
| `README.md` | user-facing, numbered steps |
| `models/ggml-large-v3-turbo-q5_0.bin` | Whisper weights |
| `.venv/` | numpy, sounddevice, pyobjc-framework-Quartz |

## Commands

```bash
./setup.sh                                   # install / repair
./murmur --doctor                            # permissions, model, mic, latency
./murmur                                     # run the daemon
./murmur --file clip.wav --no-paste          # transcribe a file (no mic, no paste)
./murmur --devices                           # list audio devices
pkill -f murmur.py                           # stop
```

Mic-free smoke test that needs no permissions:

```bash
say -v Samantha -o /tmp/t.aiff "Hey Claude, add a test for the parser."
ffmpeg -y -i /tmp/t.aiff -ar 16000 -ac 1 -c:a pcm_s16le /tmp/t.wav
./murmur --file /tmp/t.wav --no-paste
# → Hey Claude, add a test for the parser.
```

## Next steps, in priority order

1. **Permission pass (needs a human):** run `./murmur --doctor` from the terminal the user will actually use, add that app to **Accessibility** + **Input Monitoring**, allow **Microphone**, then quit and reopen the terminal.
2. **Real-world test:** run `./murmur`, focus the Claude web chat, hold ⌥, dictate, press Enter.
3. **Optional polish** (each is a self-contained change):
   - menu-bar item,
   - package as a double-clickable `.app` so permissions attach to Murmur instead of the terminal,
   - streaming partial transcripts, VAD-based auto-stop, multi-language auto-detect,
   - faster path: keep `whisper-server` running to avoid per-utterance model load.

## Gotchas

- **Metal shader cache lives outside the workspace.** Inside a sandbox that blocks `~/Library/Caches`, every `whisper-cli` call recompiles ~50 kernels → **8 s per take instead of 1.5 s**. Run the daemon unsandboxed from Terminal.
- **TCC permissions attach to the terminal app**, not to `murmur.py`. Grant once per terminal (Terminal, iTerm, VS Code…), and restart it afterwards.
- **Python 3.14 is the system framework build**; always use `.venv/bin/python`, never system `pip`.
- **`whisper-cli` flags vary by version.** The code probes `--help` and only passes `-np` / `-sns` when present.
- **Clipboard** is borrowed for the paste and restored after 0.5 s (`output.restore_clipboard`).
- **Right Option + another key** cancels recording, so ⌥-shortcuts still type their special characters.
- **`ps` and screen capture are blocked for the agent**, so `host_app()` falls back to the text "your terminal app" and the doctor cannot visually confirm pastes.
