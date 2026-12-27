# Tests

Run before every release.

- `python tests/unit.py` — logic with fake engines and fake macOS modules. Runs anywhere (needs numpy).
- `bash tests/updater.sh` — the updater against a fake server and a fake Whisper, in a throwaway folder. Give it the old `update.sh` as a second path (after the new one) to check the handover from it.
- On a Mac, from a copy of the code (never the live folder), with the app's own Python:
  - `tests/mac_live.py` — the real key handler, worker and Parakeet, with a stand-in microphone. Types nothing, plays nothing, shows nothing.
  - `tests/mac_ui.py` — the real main loop, island and menu, off the screen: no icon, no window to see, a private clipboard. Run it a second time with `terminate` added (macOS ending the app).
  - `tests/mac_sound.py` — the sound helper with a stand-in `afplay`.
  - `tests/mac_leftover.py` — a grammar fixer left behind by a crash is stopped at the next start.

None of them opens the microphone, types, or reads your recordings.
