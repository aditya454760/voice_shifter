# Voice Shifter

Run local voice cloning and evaluation with a 45-second reference in English, Hindi or Hinglish. Bring your own authorized recordings. No real speaker audio or voice profiles are distributed here.

**Before using a voice**, read and sign the [operator terms](TERMS.md) and complete the [speaker permission form](CONSENT.md). Use your own voice or an adult speaker who explicitly agrees to cloning. If using your own voice, sign both roles. Store the paperwork outside Git. You are responsible for your use, including any unauthorized cloning. Label every generated clip as AI-generated.

In your private study.json, enter an anonymous record ID in `consent_record` and the last permitted local date in `consent_expires` (YYYY-MM-DD). Set `operator_terms_v1_accepted` and `consent_verified` to true only after signing and checking permission. Leave `consent_withdrawn` false while permission is active. For older studies, start a fresh study using the new template.

On withdrawal, stop running processes and playback immediately, set `consent_withdrawn` to true and follow the deletion agreement. These checks rely on honest declarations. They cannot verify signatures, revoke exported files or interrupt a generation already in progress. Keep all study files, logs and audio out of issues, forks and commits.

## Pilot status

This is an experiment runner. Local trials produced Chatterbox and VoxCPM2 audio. The integrated workflow still needs an end-to-end run. The setup script and optional web server remain experimental. The included control reports are from FFmpeg Flite presets and Whisper Small. They contain no human voice data or model comparisons.

## First run on Windows

Run in the extracted source folder. Use Python 3.11 if available. Setup creates three separate environments, saves resolved package versions, downloads complete weight repositories and caches Whisper Small. This may require substantial disk space. Use an internet connection only for setup. Use a private local folder outside repositories and synced folders. Keep the machine offline for private inference. The offline environment variables discourage network access but do not sandbox dependencies. Only use trusted checkpoints.

~~~powershell
$study = Join-Path $env:LOCALAPPDATA SpeechPilot01
python setup.py $study
$py = Join-Path $study 'envs/eval/Scripts/python.exe'
Copy-Item study.example.json "$study/study.json"
~~~

Check runtime.json for model locations and device. CPU is the default. For CUDA use a compatible PyTorch installation in each relevant environment and change its device to cuda. Keep versions and weights fixed across runs. Setup is a bootstrap, not a tested lockfile. The Vox worker requires a release with VoxCPM2 support.

## Recording protocol

1. Confirm permission for local cloning, synthesis of the exact test texts and listening by the intended listeners. Record scope, revocation method and retention date separately. Keep only a local record ID in consent_record. Flags are operator attestations, not speaker authentication. Stop on withdrawal and remove derived data according to the agreement.
2. Record one person in a quiet room at a fixed mic distance, preferably mono PCM 48 kHz. Capture at least 45 seconds. Use a natural passage unrelated to the tests. Leave short pauses inside the window at both ends. Listen back for echoes, clipping, other voices, background music and cut words.
3. In study.json give the start time in seconds and exact verbatim text for the 45-second interval, including hesitations. Add more windows only if separately transcribed. The selector screens clipping, level and speech coverage, then prefers more speech with less clipping. It does not infer noise quality. No denoising is applied for this baseline.
4. Record separate takes of the three test sentences in study.example.json with the same speaker. Save them under the indicated filenames in the study folder. Use the written target exactly. Never use these takes for enrollment. Exact duplicate checks cannot detect edited overlap. Check manually. For Hinglish the route chooses the Chatterbox language hint and, for a mixed reference, the primary Whisper transcript. Both recognition passes remain available. Pick routes before testing.
5. Set the four checks to true only after review. Run the hash command below and put the printed array into approved_hashes after confirming the file order (reference first, then held-out files). Hashes detect changes after approval. Do not modify the approved manifest during the run.

~~~powershell
& $py lab.py hash $study
# After reviewing and entering hashes
& $py lab.py prepare $study
# Inspect run45/reference.wav and plan.json. Leave the automatic text unedited.
& $py lab.py generate $study
& $py lab.py blind $study
& $py lab.py evaluate $study
~~~

Generation starts a fresh process per model. Each receives only the derived reference as audio input. The Vox reference-only arm supplies reference_wav_path. Both transcript arms also use that same file as prompt_wav_path, changing only prompt_text. The Vox audio-only versus transcript comparison therefore changes conditioning mode as well as text availability. All arms use the same target and paired seed per sentence. A 45s input is not proof of 45s effective context. Chatterbox uses separate encoder and decoder limits and a separate voice embedding path. Vox effective context is unverified. Do not shorten silently if a model fails. Record the error. Keep shorter windows on hold until all arms succeed.

Generation can resume missing outputs under unchanged settings. Use a fresh study folder and copy runtime.json with absolute paths for changed settings. A new prepare requires a fresh run45 folder. Never overwrite original audio. All derived audio, transcripts, ratings and reports stay in the study directory except browser downloads.

## Listening and evaluation

Open run45/listen/index.html locally, or run the optional loopback panel with the command below. Keep key.json and result files hidden from listeners. Use bilingual listeners working independently with headphones. Each prompt has a held-out anchor and four randomized anonymous readings with matched playback format and approximate RMS level. Order is fixed for that panel. Listeners save a JSON each. Store files under unique names in the private study folder, removing browser download copies. Keep one response per person.

~~~powershell
& $py panel.py $study
# After collecting responses
& $py lab.py ratings $study "$study/r1.json" "$study/r2.json"
~~~

- listener_means.json gives 1–5 means and numerical correctness votes by sample. Listen for substitutions, lost negations, code switching, speaker drift and unusual pauses. Rate meaning independently of transcription.
- acoustics.json is written before ECAPA. results.json and results.csv include cosine similarity against the matching held-out take, raw word and character error rates, required entity checks, pitch, timing and resource measurements. Higher cosine indicates greater embedding similarity within this protocol. Never convert it to a replication percentage. Human rows are ASR controls.
- Pitch uses normalized autocorrelation around 60–400 Hz. Median pitch and 90th–10th percentile span differences are in semitones. Duration and speech fraction are rough rhythm indicators. Examine octave errors by ear. Word errors include script and number formatting differences. Entity aliases are review flags and may miss extra or changed quantities. Do not select whichever language pass scores best after seeing results.
- Generation time includes conditioning and waveform transfer, excludes file writing and model load. Load time repeats per worker. RSS is sampled every 50 ms in the worker. GPU memory counts peak PyTorch allocations only. The first generation may include warmup.
- This is a pilot with one seed per sentence. Expand prompts and repeat seeds before drawing conclusions. No ranking or assistant deployment is automatic.

## Reproduce the controls

With FFmpeg including Flite on PATH, run the following in the source directory. Use an unused output folder. Tests generate temporary presets and simulate adapter outputs for the listening workflow. The control command uses actual cached Whisper Small, PyAV, Silero VAD and pitch analysis. It uses two different English presets to test the measuring instruments only.

~~~powershell
& $py -m unittest discover -v
& $py control.py fresh-controls
~~~

## Components

audio_lab.py handles decoding, VAD, transcription and metrics. worker.py contains model adapters. lab.py orchestrates local runs and ECAPA scoring. listening.py builds the panel and imports ratings. panel.py optionally serves playback over loopback. The panel offers no public synthesis endpoint.

Upstream references
- https://github.com/OpenBMB/VoxCPM
- https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/mtl_tts.py
- https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
- https://github.com/SYSTRAN/faster-whisper

## Run Chatterbox separately

After preparing the study, run `& $py lab.py chatter $study` to generate only the Chatterbox samples. Run the full generation step before comparative evaluation. The isolated Chatterbox worker blocks common Python socket operations. Native libraries can bypass this guard, so disconnect before processing private material. Chinese segmentation is disabled to avoid a separate download.

To try expressive synthesis, add a top-level `"chatter_settings": {"exaggeration": 0.68, "cfg_weight": 0.34, "temperature": 0.8}` to study.json before preparation. These are experimental values. Use a fresh study folder per configuration. Each new output report records the settings and reference digest.

With FFmpeg on PATH, run `& $py prosody.py "$study/run45/reference.wav" "$study/run45/chatter-0.wav"`. Results follow input order. Compare median pitch in Hz, pitch range in semitones, level spread in dB and internal pauses in seconds. The first window covers one second from the first voiced frame. These estimates cannot establish speaker identity.


## Paired speaker comparison

Use a fresh study with at least two independently recorded, approved held-out takes. Run setup and prepare as above. Setup downloads each model at the revision recorded in its manifest. Earlier installations without manifests need a fresh setup. Keep private inputs and reports outside Git.

~~~powershell
& $py lab.py paired $study
& $py lab.py identity $study
~~~

The paired run uses the same prompt, seed and reference file for Chatterbox and the reference-only VoxCPM2 arm. It skips transcript conditioning. Both workers use the socket guard. Rerunning checks saved audio, reference and plan hashes before reuse. Use a fresh run when changing models or devices. Older outputs without plan hashes cannot be resumed.

The identity command checks the local ECAPA checkpoint and writes run45/identity.csv. It reports cosine similarity between independent takes, then compares the reference and each generated clip with every held-out take and reports their mean. No embeddings are saved. Interpret the real-take comparisons as context for this speaker. Cosine similarity does not measure intelligibility, naturalness or a percentage match.

The prosody command also reports low-frequency energy balance, spectral tilt, harmonic balance, periodicity and pause fraction. The acoustic profile uses voiced frames between 65 and 300 Hz and returns an empty object when there is insufficient evidence. These exploratory measurements depend on the microphone and recording conditions.

## Optional short CPU trials

To try compact VoxCPM2, set `"compact_vox": true` at the top level of study.json before preparation in a fresh study. Use CPU for Vox. The default remains full precision as supplied by the model. Compact mode dynamically quantizes large linear layers in four model components, uses six inference steps, caps max_len at 68 and disables automatic retries. It still loads the original weights first. Check for truncated words and changes in voice quality. Compare with a separate baseline study before drawing conclusions.

## Blind pace and emphasis trial

After generation, listen to one authorized sample and locate the relevant words. Supply your own times in seconds from the original sample. This example illustrates the syntax only.

~~~powershell
& $py pace_trial.py $study reference-0 --centers 0.25 0.40 --stress 0.70 0.90 --gain 2
~~~

Each center removes roughly 7 to 12 ms with a crossfade. Choose increasing centers at least 60 ms apart and away from the stress interval. Gain is the peak boost in dB, above zero and at most six. The trial creates four randomly numbered, loudness-matched WAV files in run45/trial-reference-0/listen. Compare the original, pace change, stress change and combined edit before opening key.json in the parent folder. The command refuses to overwrite a trial. Keep preferences specific to the clip and speaker.
