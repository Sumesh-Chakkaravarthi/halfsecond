## Summary
Briefly describe what changed and why.

## Evidence & Hygiene Checklist
- [ ] `make verify` passes (static audit, leak audit, pytest).
- [ ] No raw participant audio, identity keys, `.sqlite3` caches, or model weights are committed.
- [ ] Simulated metrics remain explicitly labeled **SIMULATED** (never presented as real-speech evidence).
- [ ] If touching UI/3D scenes, tested at both narrow (~1024px) and desktop (>=1440px) viewports.
