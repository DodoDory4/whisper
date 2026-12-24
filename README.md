# Whisper

Hold **Right Option (⌥)**, talk, let go: your words are typed wherever the cursor is. English and Dutch, detected automatically.

- **Speech to text:** NVIDIA Parakeet TDT 0.6B v3, running locally on the Mac's GPU (~0.1 s per take). Offline fallback: Whisper large-v3-turbo.
- **Grammar fixer:** Groq or Claude if `GROQ_API_KEY` / `ANTHROPIC_API_KEY` are in `.env`; otherwise a local model (Gemma 3 4B).
- Needs an Apple Silicon Mac (M1 or newer) and ~4 GB free disk.

## The pill

- Dim: the key was seen, the microphone is still opening. Talk when the dot turns red (or at the sound).
- Red with bars: listening. Amber: working.
- Short grey flash with a low sound: nothing was typed for that take. Say it again.

Every take is checked against the audio. Speech that got no words is transcribed again; if that still gives nothing, the offline Whisper model has a go. A slow grammar fixer never holds the text back: after a few seconds it is typed as heard.

## Install on a new Mac

Open Terminal and paste:

```bash
git clone https://github.com/DodoDory4/whisper.git ~/Whisper && bash ~/Whisper/install.sh
```

The installer sets up Homebrew, the engine and the models, builds `~/Applications/Whisper.app`, walks you through the **Accessibility** and **Input Monitoring** switches, and starts Whisper at login. It also replaces an old "Murmur" install. Re-running it is safe.

## Updates

Installs made this way update themselves: every 6 hours `update.sh` pulls the newest version from GitHub, downloads any new model and restarts Whisper. If the new version doesn't start, it goes back to the previous one and skips that version. Changes to Homebrew packages, `app/` or the LaunchAgents need `install.sh` again. Log: `~/Library/Logs/whisper-update.log`. Update right now: `bash ~/Whisper/update.sh`.

## Settings

- Menu bar 🎙: Auto (English / Nederlands), or pin one language.
- `config.toml`: shared defaults (hotkey, dictionary of names, pill on/off). Put this Mac's own changes in `config.local.toml` instead; it is not in git, so updates never overwrite it.
- Logs: `~/Library/Logs/whisper.log` (every take with its time; says why when nothing was typed).

## Files

- `whisper.py`: hotkey, recorder, speech to text, typing. `parakeet.py`: Parakeet engine. `cleanup.py`: grammar fixer. `hud.py`: the pill and menu bar.
- `install.sh`: first install. `deps.sh`: Python packages and models. `update.sh`: auto-update.
- `app/`: the tiny `Whisper.app` launcher, so macOS permissions say "Whisper".
