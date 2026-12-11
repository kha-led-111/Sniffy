# Sniffy

Per-device smoke warning prototype: a FastAPI service, a browser demo, and the modelling notebook that
produces the model.

**This is an academic demo, not a fire alarm.** The four stages are scenario labels on synthetic replays of
three public sensor recordings, not observed stages of a real fire. Nothing here is a real fire probability,
and the project no longer estimates seconds to ignition.

## What the numbers do and do not show

| Check | Result |
|---|---|
| Synthetic held-recording test, macro-F1 (3 classes scored) | 0.443 |
| Safe minutes that raised an alarm | 46 of 474 (9.7%, target was 5%) |
| Scripted nuisance "Elevated" minutes escalated | 71.7% |
| Scripted Pre-fire/Fire minutes caught by the combined gate | 100% |
| Exact Pre-fire recall / exact Fire recall | 59.6% / 52.0% |
| Simulated warning lead | median 2 scripted minutes, 36 of 36 joint replays alarmed |
| Real-only binary check against the file's own `Fire Alarm` flag, held recording B | macro-F1 0.108, AUC 0.584, recall 0.0 at a 0.5 cutoff |

The synthetic test set is held out by source recording, but its labels come from the same scenario rules
that generated the training rows. There are three independent recordings, no ignition timestamps, and no
independent validation. Treat these numbers as a demonstration of the pipeline, not as evidence of
real-world detection. Fold-by-fold results are in `project/model/sniffy_metrics.json`.

## Layout

```text
Sniffy/
├── requirements.txt                 pinned dependencies
├── .gitignore                       ignores __pycache__, .venv and local files
├── docs/
│   └── sniffy-api-contract.pdf      endpoint contract for the front end and back end
├── smoke_detection_iot.csv          supplied source data, unchanged (62,630 rows)
├── data/
│   └── sniffy_adapted.csv.gz        adapted dataset: real rows + labelled synthetic replays
└── project/
    ├── app/                         the API package
    │   ├── main.py                  FastAPI app (endpoints, request validation, device state)
    │   ├── core.py                  shared minute-feature pipeline and alarm gate
    │   ├── demo.html                the demo page served at /demo
    │   └── demo_presets.json        calibration + replay minutes used by the demo
    ├── model/
    │   ├── sniffy_detector.joblib   fitted model bundle loaded by the API
    │   ├── sniffy_metrics.json      fold-by-fold results
    │   └── sniffy_modelling.ipynb   notebook that regenerates the model, metrics and presets
    └── tests/
        └── test_api.py              smoke test over the API surface
```

## Requirements

Python 3.10 to 3.13. The saved model was fitted with scikit-learn 1.7.2, so keep that pin.

## Quickstart (Windows)

```bat
git clone https://github.com/kha-led-111/Sniffy.git
cd Sniffy
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
cd project
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/demo>. Leave the terminal running; stop with Ctrl+C.

macOS / Linux: `source .venv/bin/activate` instead of the `.bat` line.

The `cd project` matters: the app is a package, so uvicorn has to be started from the folder that
contains `app/`. Run one worker only; device state lives in memory.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | service summary and endpoint list |
| GET | `/health` | reports whether the model bundle loaded |
| POST | `/classify`, `/api/classify` | one reading, or `{"device_id", "readings": [...]}` |
| POST | `/predict`, `/api/predict` | same as `/classify` (kept for older clients) |
| POST | `/predict/batch` | same as `/classify` with a `readings` list, up to 1800 readings |
| GET | `/classify`, `/predict` | a single flat reading passed as query parameters |
| GET | `/demo` | the demo page |
| GET | `/demo/presets` | calibration and replay minutes used by the demo |
| GET | `/devices/{id}` | how many readings that device has seen |
| POST | `/devices/{id}/reset` | drop a device's buffer and baseline |
| POST | `/regression`, `/api/predict-time` | **410 Gone** — seconds-to-fire is not served |
| GET | `/regression` | **410 Gone** — same, kept for old links |
| GET | `/docs` | interactive API docs |

Seconds-to-fire was removed on purpose: neither the source file nor the replays provide verified ignition
times, so the old regression model was predicting a label the data does not contain.

`GET /api/predict-time` is not registered as a route, so it answers `405 Method Not Allowed`; only `POST` on that path returns the 410.

## Browser CORS contract

The API allows browser origins from the comma-separated `CORS_ALLOWED_ORIGINS` environment variable. If unset, it allows these local development origins: `http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, and `http://127.0.0.1:5173`. Whitespace around entries is ignored. Set the variable to the exact frontend origins for deployment, for example `CORS_ALLOWED_ORIGINS=https://frontend.example.com,https://admin.example.com`.

Cross-origin `GET`, `POST`, and preflight `OPTIONS` requests are allowed, and any request header is accepted (`allow_headers` is `*`), so a front end can send `Content-Type`, `X-Device-Id`, `Authorization` or any other header it needs. Credentials are not enabled, and wildcard origins are not used. Requests from origins outside the configured list do not receive an `Access-Control-Allow-Origin` grant. This is a browser access policy, not API authentication.

## Sending readings

All 12 sensor fields are required for every reading. Keys are matched loosely, so `Temperature[C]`,
`temperature` and `temp` all work, and `TVOC[ppb]` / `tvoc` are the same field. Only TVOC, eCO2 and PM2.5
are scored; the other nine are accepted for shape compatibility and ignored. Temperature must be 0 to 50 °C,
and the three scored channels must be non-negative.

```bat
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Temperature[C]\":22,\"Humidity[%]\":51.5,\"TVOC[ppb]\":45,\"eCO2[ppm]\":400,\"Raw H2\":13240,\"Raw Ethanol\":20175,\"Pressure[hPa]\":939.6,\"PM1.0\":2.1,\"PM2.5\":2.2,\"NC0.5\":14.6,\"NC1.0\":2.2,\"NC2.5\":0.05}"
```

The first 180 samples (three minutes at 1 Hz) set the device baseline. Decisions begin after the next
complete minute, so the first usable answer arrives at sample 240. Read `decision_valid` and
`decision_state` before trusting `stage`:

- `calibrating` — still inside the baseline window
- `awaiting_first_minute` — baseline done, waiting for one full minute of data
- `new_minute` — a fresh decision for this minute
- `holding_last_minute` — the last decision, repeated for a partial minute

`warmup: true` and `stage: "Safe"` appear before the first decision; that is a placeholder, not a result.
Samples must be ordered 1 Hz readings; the API counts samples and does not read timestamps. `alarm` is the
combined Pre-fire/Fire gate at `thresholds.prefire_or_fire`; there is no separate Elevated cutoff, so
`thresholds.elevated` is `null`.

## Demo page

`/demo` preloads three calibration minutes and nine replay minutes from `demo_presets.json`. Use **Run demo
minute** to send the typed values as 60 samples, or **Run next replay minute** to step through the recorded
replay. Expected stages after a reset: Safe, Safe, Safe, Safe, Elevated, Pre-fire, Pre-fire, Fire, Fire. The
fourth scripted minute is labelled Elevated but the model says Safe; that mismatch is left in view.

## Notebook and data

`project/model/sniffy_modelling.ipynb` runs in about 30 seconds and rewrites the model, the metrics and the
demo presets. It finds the repository root itself, so it works from the repo root or from `project/model/`
in VS Code or Jupyter; install `requirements.txt` first.

- `smoke_detection_iot.csv` is the supplied file, unchanged (SHA-256 `7bbf5dea…a63f35fabcd3c4a4e6eb7d`, 62,630 rows).
- `data/sniffy_adapted.csv.gz` keeps 31,892 deduplicated real rows from three independent recordings and adds
  64,560 synthetic rows in 108 replays. `data_origin` marks each row; `synthetic_stage` is the script label on
  synthetic rows only. Real rows keep their original readings and the original `Fire Alarm` flag.

The original `Fire Alarm` column is a device flag, not verified ignition truth. The replays are built by
documented rules on measured windows, so their phase boundaries and nuisance types are assumptions.

## Tests

From the `project` folder:

```bat
python tests/test_api.py
```

It covers `/health`, the legacy paths, warmup states, batch/streaming parity, device isolation and reset,
temperature validation and invariance, and the replay sequence.

## License

No license file is included. Without one, the default is all rights reserved: people can read the code but
have no permission to reuse it. If you want it reusable, pick a license (MIT and Apache-2.0 are the usual
choices for a project like this), add it as `LICENSE`, and name it here. That choice is yours.

## Limits

- Three source recordings, one sensor board, no ignition timestamps; the labels are constructed, not observed.
- Temperature is excluded from scoring. The demo shows a fixed 22 °C placeholder because the source file has
  sub-zero readings and the API accepts 0 to 50 °C.
- Device state is in memory: one worker, lost on restart, no persistence and no authentication.
- The API validates ranges, not sensor health. Gaps, duplicated samples or a drifting sensor are not detected.
