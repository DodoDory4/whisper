# Whisper

Hold a key, talk, and the words appear wherever your cursor is — Claude, ChatGPT, your editor, anywhere.

Everything runs on this Mac. No account, no API key, no audio leaves the machine.

```
 you hold ⌥ ──▶ microphone ──▶ whisper.cpp (Metal) ──▶ ⌘V at the cursor
```

---

## Step 1 — Install (once, ~2 minutes)

1. Open **Terminal** (Applications → Utilities → Terminal).
2. Paste this line and press Return:

   ```bash
   cd ~/Documents/deepseek-harness/default-workspace/whisper
   ```

3. Paste this and press Return:

   ```bash
   ./setup.sh
   ```

4. Wait. It installs the prebuilt `whisper.cpp` engine, downloads the 547 MB model, and builds the Python environment. At the end it prints a health check.

## Step 2 — Allow permissions (once)

macOS blocks dictation tools until you approve them. The app that needs approval is **your terminal app**, not Whisper itself.

1. Run the checker:

   ```bash
   ./whisper --doctor
   ```

2. It names the app to authorize on the `run from` line. Open **System Settings → Privacy & Security** and add that app to both:

   - **Accessibility** — lets Whisper press ⌘V for you
   - **Input Monitoring** — lets Whisper hear the hotkey from any app

   In each pane: click **+**, pick your terminal in *Applications → Utilities*, enable the switch.

3. Microphone is requested automatically the first time you record — click **Allow**.

4. **Quit your terminal (⌘Q) and open it again.** Permissions only apply to newly launched apps — this step is the one everyone forgets.

5. Verify:

   ```bash
   cd ~/Documents/deepseek-harness/default-workspace/whisper
   ./whisper --doctor
   ```

   You want `keyboard: granted`, `mic test: captured …`, and `ok`.

## Step 3 — Talk

1. Start it and leave the window open:

   ```bash
   ./whisper
   ```

2. Click into any text field — the Claude chat box works.
3. **Hold Right Option (⌥)**, speak, release.
4. The text pastes itself at the cursor. Press Enter to send.
5. Stop with **Ctrl-C**.

- Releasing sooner than 0.3 s does nothing (accidental-tap guard).
- **Esc**, or holding ⌥ plus another key, cancels — so ⌥-shortcuts still work.
- A soft chime means "recording", a lower one means "got it".

## Step 4 — Make it yours (optional)

Edit `config.toml`, then restart:

```toml
[hotkey]
trigger = "fn"             # fn, right_command, right_control, f13…f19
min_seconds = 0.3

[model]
language = "en"            # a touch faster if you only speak English
dictionary = ["Kubernetes", "LangGraph", "Wispr"]   # names it keeps missing

[output]
paste = false              # just print the transcript instead of pasting
```

---

## Speed

| | |
| --- | --- |
| warm transcribe (6 s clip) | ~1.5 s |
| first run after reboot | ~7 s (Metal compiles its kernels once) |
| accuracy | large-v3-turbo, close to large-v3 |

If the *first* run feels slow, that's the one-time compile. If it's slow **every** time, Metal's cache isn't writable — run from Terminal, not from inside a sandboxed app.

## Troubleshooting

**"whisper is already running"** — another copy is in a different window. Close it, or `pkill -f whisper.py`.

**Nothing happens when I hold ⌥** — Accessibility or Input Monitoring is missing, or you didn't restart the terminal after granting. `./whisper --doctor` shows it.

**Text isn't pasted but the transcript appears in the window** — Accessibility is off, or the focused app refuses synthetic paste. Set `paste = false` and copy from the window.

**"Microphone unavailable"** — allow Microphone for your terminal, then restart it.

**`whisper-cli not found`** — `brew install whisper.cpp`, or re-run `./setup.sh`.

**Wrong words / names** — add them to `dictionary` in `config.toml`; they're fed to the model as context.

**⌥ types special characters while dictating** — hold ⌥ *alone* to talk. If a shortcut fires mid-recording, Whisper cancels instead of recording it. For zero interference use `trigger = "fn"` (turn off *Press 🌐 to* in Keyboard settings) or an `f13`-style key.

## Files

| | |
| --- | --- |
| `whisper` | launcher |
| `whisper.py` | the wrapper: hotkey, recorder, speech-to-text client, paste |
| `config.toml` | your settings |
| `setup.sh` | installs engine + model + Python env |
| `models/` | Whisper weights (547 MB) |
| `.venv/` | Python packages |

## On-screen indicator

While you hold the hotkey, a small pill appears at the bottom of the screen: red dot and moving bars = talk now; amber "Transcribing…" = wait for the paste. Set `hud = false` under `[ui]` in `config.toml` to hide it. Preview it with `./whisper --hud-demo`.
