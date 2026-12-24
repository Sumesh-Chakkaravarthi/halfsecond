# Contributing to HalfSecond

Thank you for helping test, falsify, or improve HalfSecond!

## Core Scientific Standards
1. **No shortcut leakage.** Never pass clean original audio, reference transcripts, or ground-truth targets into a selector. Every PR touching features or datasets must pass `make leak`.
2. **Respect speaker privacy.** Do **not** commit raw human recordings, identity mapping keys, or unconsented transcripts to Git or issues.
3. **Separate simulated vs. real speech.** Clearly tag every benchmark table with its provenance (`SIMULATED`, `FSDD_PILOT`, `NATURAL_DEV`, `NATURAL_SEALED`, or `BILINGUAL_EXTENSION`).
4. **Beat or report honestly.** A tie or a well-documented `-1` regression case is welcome and valuable.

## Local Workflow
```bash
make verify        # Runs static/GLSL/security audit + adversarial leak guard + pytest
make fsdd-dryrun   # Verifies 6-fold speaker-disjoint rotation on non-speech fixtures
make train-smoke   # Verifies PyTorch selector training + temperature scaling on CPU
make run           # Launches 3D WebGL2 Studio on http://127.0.0.1:8000
```

## Pull Request Tips
- Keep changes focused and modular.
- Update tests in `halfsecond-studio/tests/test_backend.py` when adding API endpoints.
- Keep the frontend zero-build (native ES modules, no external CDN dependencies).
