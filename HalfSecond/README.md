# HalfSecond

**If a voice app could recover only 500 milliseconds, which part should it request?**

Start by opening [the interactive lab](example/explore.html) in a browser. Try the filter **Model broke a correct code**. The included examples are simulated scores. This starter has no recorded speech, live ASR, embedded voice clips or completed neural study. It is an experiment you can falsify.

## Run on a CPU

Use Python 3.11 or 3.12. From this folder in a fresh environment run the following commands.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python engine.py --out run
python viewer.py run
python repeat.py
```

Open `run/explore.html` locally. The last command runs ten simulated seeds and writes `simulated_seeds.json` in your working folder. The reference run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Small numerical differences are possible across environments. The sample folder is a snapshot.

## Run the speech pilot

The included [notebook](HalfSecond.ipynb) contains the complete engine and a cell to download FSDD in a notebook environment with Internet access and Git. You can also use the CLI below. The data stays external to this package. Review the dataset terms before use.

```bash
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git data/fsdd
git -C data/fsdd rev-parse HEAD
python engine.py --recordings data/fsdd/recordings --fold 0 --out results/0
python viewer.py results/0
python rotate.py data/fsdd/recordings
```

The final command runs all six speaker rotations and stores each under `rotations`. Save the Git revision, environment and corpus digest. Each run expects six speakers, 50 examples of each digit per speaker. Point the command at a compatible revision if the upstream corpus changes. Inspect every held-out speaker independently. Keep the protocol fixed before viewing test results. The WAV path was checked with non-speech arrays. The FSDD experiment still needs to be run with the actual corpus.

The [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), by Zohar Jackson and contributors, is provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Follow attribution and share-alike terms for adapted material. Locally, this code centers, normalizes, resamples overlong examples, pads short ones and erases segments to form the benchmark. The upstream canonical split is replaced by a speaker-disjoint research split. No dataset files are included.

## What the numbers mean

- A toy call consists of six independent 500 ms digit slots. The order code is the first three digits, the gate code the last three. Each question is a separate run on the same damaged call. The model knows the target field boundaries. It ranks only its three candidate digits. This makes task localization trivial and cannot establish natural-language understanding.
- In the speech path, the frozen classifier uses log-power features and extremely randomized trees. Train it on two speakers. Use two different speakers for the repair selector, one for threshold tuning and one for test. Rotate. Multiple examples reuse recordings within each split. Treat these as repeated measurements, never as independent people.
- In the simulation, artificially generated recognition scores are degraded using missing-frame fractions. This intentionally favors some baselines. The generator assumes a relationship between corruption and recoverability. Report the results only as a check of code and assumptions.
- We simulate a sender with an original buffer. Replacing a digit uses the classifier prediction for the original, which may itself be wrong. No reference digit enters the policy. Corruption is a stress test using contiguous erasures, with no codec or network timing. A production decoder needs a full contextual re-decode for each replacement.
- `metrics.json` includes a fixed one-window comparison, a threshold sweep tuned only on development data and a hindsight upper bound. The optional policy uses an illustrative penalty of 0.025 per request measured in units of expected field accuracy. It can skip a replay. Skipping keeps the first answer. Human clarification is a separate future action. Compare optional policies at matching request rates before making efficiency claims.
- In `cases.npz`, adjacent rows are alternate questions on one call. Choices 0, 1 and 2 refer to positions inside that field. A choice of -1 keeps the first answer. `delta` stores the change in exact match for each possible replay. `predicted_gain` contains the estimated changes from observable features. `original` indicates that reading all three original digits was correct. That reference costs three windows and can lose to selective repair.
- When investigating model behavior use development examples. The explorer shows test examples for final inspection. Once those influence design, freeze a fresh evaluation set for future claims.

## Next experiment

Collect consented, fictional two-field sentences with randomized field order. Eliminate the known slot mask. Freeze a contextual ASR and a field parser. Sweep 500 ms windows at 100 ms strides in training, measure net changes in exact field accuracy, then train a query-conditioned selector that sees only received evidence. In deployment one request is allowed. Keep every speaker, phrase family, source and corruption variant in its assigned partition. A successful result must beat a field-aware loss × uncertainty baseline at matched cost. The accompanying build plan gives the neural architecture, evaluation design and release checklist.

## Day 3 · Is there room to improve on natural speech?

Use `probe.py` on development clips only. It is separate from the isolated-digit experiment. The optional dependency stack is PyTorch and Hugging Face Transformers. Use a suitable local CPU environment and sufficient disk space for the model. The first run needs Internet to download the public [Wav2Vec2 checkpoint](https://huggingface.co/facebook/wav2vec2-base-960h). It never needs to send your recording to a transcription service.

1. Use local, consented English WAVs, mono 16 kHz PCM16. For example, say “Send fifteen boxes to gate sixty” or “Gate sixty needs fifteen boxes.” Stick to **number boxes** and **gate number** using whole numbers from 0 to 99. The pilot parser is deliberately limited. Inspect ambiguous, misparsed and missing fields separately. The two numbers must be audible in the original.
2. Edit `pilot.csv` with your relative paths, anonymous IDs, spoken values and gaps in milliseconds. The example WAV name and times are placeholders. Enter a blank loss column for intact audio. A gap such as `450-610|2050-2210` means two missing intervals, not the allowed request times. Keep a random-loss set separate from handpicked hard cases. To hear the distinction, compare natural mic noise with packet loss injected after capture.
3. Run the following in the same folder.

```bash
python -m pip install torch "transformers>=4.41,<5"
python probe.py pilot.csv --out probe-results.json
```

Report exact field accuracy for received, original, largest missing interval and best possible replay. The last is a hindsight ceiling with the option to do nothing, not an inference result. Each row stores gain for both questions at every window. The model revision is recorded when available. Use `--revision` to pin the revision on repeats. Full testing also needs the transcript-based field-aware baseline in the plan. This probe has parser and synthetic-array sweep tests, but the live model download and speech decoding have not been verified here. Keep the pilot separate from final evaluation.
