# API Endpoints

This document lists the active FastAPI routes in the backend and groups them by router.

Base URL examples:
- Local dev: `http://127.0.0.1:8000`
- OpenAPI docs: `http://127.0.0.1:8000/docs`

Shared notes:
- Most routers are mounted in `app/main.py` with a prefix like `/api/cardiac` or `/api/fusion`.
- Routes that use `get_user_id` read `X-User-Id` from the request header.
- If `X-User-Id` is missing, the backend uses the default user id `demo`.
- File uploads use `multipart/form-data`.
- All responses below are JSON unless noted otherwise.

## Cardiac Router

Prefix: `/api/cardiac`

### `GET /api/cardiac/status`
- Purpose: simple health check for the cardiac router.
- Input: none.
- Output:
```json
{ "status": "ok" }
```

### `GET /api/cardiac/records`
- Purpose: returns available MIT-BIH AF record ids from the local `RECORDS` file.
- Input: none.
- Output: JSON array of strings.
```json
["04015", "04043", "04048"]
```
- Behavior: returns an empty list if the records file does not exist.

### `POST /api/cardiac/mitbih/{record_id}`
- Purpose: load a MIT-BIH record and run the cardiac pipeline.
- Path input:
  - `record_id`: string record id.
- Body input: none.
- Output:
```json
{
  "afibProbability": 0.82,
  "prediction": "AFIB",
  "confidence": 0.71,
  "signalQuality": 0.64,
  "waveform": [0.1, 0.2, 0.3],
  "cardiacIfScore": 0.19
}
```
- Behavior: `prediction` is `"AFIB"` when `afibProbability >= 0.5`, otherwise `"NORMAL"`.

### `POST /api/cardiac/mimic/{record_id}`
- Purpose: load a MIMIC WFDB record and run the cardiac pipeline.
- Path input:
  - `record_id`: string record id.
- Body input: none.
- Output:
```json
{
  "afibProbability": 0.82,
  "prediction": "AFIB",
  "confidence": 0.71,
  "signalQuality": 0.64,
  "waveform": [0.1, 0.2, 0.3],
  "cardiacIfScore": 0.19
}
```
- Behavior: same output structure as `/mitbih/{record_id}`.

### `POST /api/cardiac/upload`
- Purpose: accept a CSV upload and run the cardiac pipeline on the selected column.
- Input: `multipart/form-data`
  - `file`: required upload file.
  - `signalType`: form field, default `"PPG"`.
  - `sampleRate`: form field, default `125.0`.
  - `column`: form field, default `"value"`.
- Output:
```json
{
  "afibProbability": 0.82,
  "prediction": "AFIB",
  "confidence": 0.71,
  "signalQuality": 0.64,
  "waveform": [0.1, 0.2, 0.3],
  "cardiacIfScore": 0.19
}
```
- Behavior: reads the uploaded file bytes, parses the CSV via `IngestionService`, then runs `run_cardiac_pipeline`.

### `POST /api/cardiac/simulate`
- Purpose: generate a synthetic signal and run the cardiac pipeline.
- Input: JSON body, treated as a free-form dict.
  - `scenario`: string, default `"normal"`.
  - `durationSeconds`: number, default `30.0`.
  - `signalType`: string, default `"PPG"`.
- Output:
```json
{
  "afibProbability": 0.82,
  "prediction": "AFIB",
  "confidence": 0.71,
  "signalQuality": 0.64,
  "waveform": [0.1, 0.2, 0.3],
  "cardiacIfScore": 0.19
}
```

## Demo Router

Prefix: `/api/demo`

This router serves canned demo stages for the UI.

### `GET /api/demo/status`
- Purpose: router health check.
- Input: none.
- Output:
```json
{ "status": "ok" }
```

### `POST /api/demo/start`
- Purpose: return the initial demo stage.
- Input: none.
- Output:
```json
{
  "stage": 0,
  "riskScore": 8,
  "alertTier": "NORMAL",
  "narrative": "Baseline: all scores low."
}
```

### `GET /api/demo/stage/{stage_number}`
- Purpose: fetch a specific demo stage.
- Path input:
  - `stage_number`: integer.
- Body input: none.
- Output:
```json
{
  "stage": 2,
  "riskScore": 61,
  "alertTier": "ADVISORY",
  "narrative": "Facial asymmetry detected."
}
```
- Behavior: returns stage `0` if the requested stage is not defined.

### `POST /api/demo/run-full`
- Purpose: return the full ordered demo sequence.
- Input: none.
- Output: array of stage objects.
```json
[
  { "stage": 0, "riskScore": 8, "alertTier": "NORMAL", "narrative": "Baseline: all scores low." },
  { "stage": 1, "riskScore": 42, "alertTier": "ADVISORY", "narrative": "Cardiac onset: AFib probability rising." }
]
```

### `GET /api/demo/scenario/{name}`
- Purpose: load a named demo scenario.
- Path input:
  - `name`: string scenario name.
- Body input: none.
- Output:
```json
{
  "name": "default",
  "stage": 0,
  "message": "Scenario loaded."
}
```

### `POST /api/demo/inject-to-fusion`
- Purpose: placeholder hook that would eventually forward demo data to the fusion pipeline.
- Input: none.
- Output:
```json
{ "ok": true }
```

## Fusion Router

Prefix: `/api/fusion`

### `GET /api/fusion/status`
- Purpose: router health check.
- Input: none.
- Output:
```json
{ "status": "ok" }
```

### `POST /api/fusion/score`
- Purpose: fuse multi-modal scores into one risk result and persist it to history.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON matching `FusionScoreRequest`.
  - Preferred shape:
```json
{
  "scores": {
    "afib_cnn": 0.7,
    "cardiac_if": 0.2,
    "facial_if": 0.4,
    "dysarthria_if": 0.1,
    "parkinsons_if": 0.05,
    "neuro_tests": 0.3
  }
}
```
  - Legacy fields also accepted:
    - `cardiacScore`
    - `faceScore`
    - `voiceScore`
    - `dysarthriaScore`
    - `parkinsonsScore`
- Output structure: `FusionResult`
```json
{
  "risk_score": 58.2,
  "alert_tier": "ADVISORY",
  "confidence": 0.74,
  "contributing_factors": {
    "afib_cnn": 0.21,
    "cardiac_if": 0.09,
    "facial_if": 0.08
  },
  "recommendation": "Moderate risk detected. Consider follow-up screening and monitor symptoms. Key factors: afib_cnn, facial_if.",
  "failure_case": null
}
```
- Behavior:
  - loads the last 10 fusion risk scores for the current user
  - reuses them as history to compute a trend bonus
  - stores the returned fusion result in `TestResult`

### `POST /api/fusion/cardiac-only`
- Purpose: compute a fusion result from cardiac-only inputs.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON matching `CardiacOnlyRequest`.
  - Accepted fields:
    - `afib_prob` or `afibProbability`
    - `cardiac_if` or `cardiacIf`
- Output structure: `FusionResult`
```json
{
  "risk_score": 34.1,
  "alert_tier": "NORMAL",
  "confidence": 0.61,
  "contributing_factors": {
    "afib_cnn": 0.22,
    "cardiac_if": 0.06
  },
  "recommendation": "Low risk detected. Maintain healthy habits and repeat checks periodically.",
  "failure_case": null
}
```
- Behavior: persists the result in `TestResult`.

### `GET /api/fusion/history`
- Purpose: return saved fusion history for the current user.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: none.
- Output: array of previously stored fusion result objects.
```json
[
  {
    "risk_score": 34.1,
    "alert_tier": "NORMAL",
    "confidence": 0.61,
    "contributing_factors": { "afib_cnn": 0.22, "cardiac_if": 0.06 },
    "recommendation": "Low risk detected. Maintain healthy habits and repeat checks periodically.",
    "failure_case": null
  }
]
```

### `POST /api/fusion/reset`
- Purpose: delete fusion history for the current user.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: none.
- Output:
```json
{ "cleared": true }
```

## Neuro Tests Router

Prefix: `/api/neuro-tests`

### `GET /api/neuro-tests/status`
- Purpose: router health check.
- Input: none.
- Output:
```json
{ "status": "ok" }
```

### `POST /api/neuro-tests/reaction-time`
- Purpose: score reaction time trials and store the result.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON matching `ReactionTimePayload`.
```json
{
  "trials": [280, 310, 295]
}
```
- Output:
```json
{
  "average": 295.0,
  "fastest": 280.0,
  "slowest": 310.0,
  "grade": "NORMAL",
  "score": 0.2
}
```
- Behavior:
  - ignores non-positive trial values
  - returns a default normal response if no valid trials are provided
  - stores the result in `NeuroTestResult`

### `POST /api/neuro-tests/cognitive`
- Purpose: score a cognitive test and store the result.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON matching `CognitivePayload`.
  - Accepted fields:
    - `max_span` or `maxSpan`
    - `accuracy`
    - `response_time_ms` or `responseTimeMs`
- Output:
```json
{ "score": 0.63 }
```
- Behavior: combines span, accuracy, and response time into one normalized score and stores it in `NeuroTestResult`.

### `POST /api/neuro-tests/tap-speed`
- Purpose: score tap speed and consistency and store the result.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON matching `TapSpeedPayload`.
```json
{
  "taps": [0.0, 0.18, 0.35, 0.52]
}
```
- Output:
```json
{
  "tapsPerSecond": 5.88,
  "cv": 0.04,
  "score": 0.18
}
```
- Behavior:
  - if the array is too short, returns zeros
  - if the values look like timestamps, the backend converts them into intervals
  - stores the result in `NeuroTestResult`

### `POST /api/neuro-tests/finger-tracking`
- Purpose: accept numeric finger-tracking metrics and turn them into a simple risk score.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: JSON object of numeric fields.
```json
{
  "error": 0.2,
  "variance": 0.3
}
```
- Output:
```json
{ "score": 0.25 }
```
- Behavior: clamps values to `[0, 1]`, averages them, and stores the result in `NeuroTestResult`.

### `POST /api/neuro-tests/combined`
- Purpose: aggregate the latest neuro-test scores into one combined score.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Body input: none.
- Output:
```json
{
  "score": 0.41,
  "streams": {
    "reaction_time": 0.2,
    "cognitive": 0.6,
    "tap_speed": 0.4
  }
}
```
- Behavior:
  - reads the latest score per test type for the current user
  - weights reaction time most heavily
  - returns `{"score": 0.0}` if the user does not exist

## Neurological Router

Prefix: `/api/neurological`

### `POST /api/neurological/face/analyze`
- Purpose: analyze a single face image frame.
- Input: `multipart/form-data`
  - `file`: required image upload.
- Output: `FaceAnalysisResult`
```json
{
  "features": {
    "scores": {
      "mouth_droop": 0.12,
      "eye_droop": 0.08,
      "brow_asymmetry": 0.05,
      "nasolabial_fold": 0.03,
      "smile_symmetry": 0.11,
      "overall_asymmetry": 0.08
    }
  },
  "aggregated_score": 0.08,
  "anomaly_score": 0.14,
  "quality": 0.77,
  "face_detected": true
}
```
- Behavior: runs face feature extraction and optional Isolation Forest scoring.

### `POST /api/neurological/face/session`
- Purpose: analyze multiple face frames and return an aggregated session result.
- Input: `multipart/form-data`
  - `files`: required array of image uploads.
- Output: same schema as `POST /api/neurological/face/analyze`.
- Behavior: averages per-frame features, quality, and anomaly scores.

### `POST /api/neurological/face/baseline`
- Purpose: extract face features and add them to the current user baseline.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Input: `multipart/form-data`
  - `file`: required image upload.
- Output:
```json
{ "added": true, "baselineCount": 3 }
```
- Behavior:
  - stores the extracted facial features in `BaselineSample`
  - adds the feature vector to the Isolation Forest baseline for `IFStream.FACIAL`

### `POST /api/neurological/voice/analyze`
- Purpose: analyze a voice sample.
- Input: `multipart/form-data`
  - `file`: required audio upload.
  - `sr`: form field, default `16000`.
- Output: `VoiceAnalysisResult`
```json
{
  "features": {
    "dysarthria": {
      "scores": {
        "mfcc1_mean": -1.2,
        "mfcc1_std": 0.4,
        "mfcc2_mean": -0.7,
        "mfcc2_std": 0.3,
        "mfcc3_mean": -0.2,
        "mfcc3_std": 0.2,
        "speech_tempo": 3.1,
        "articulation_rate": 4.0,
        "pause_ratio": 0.18,
        "spectral_centroid": 1450.0
      }
    },
    "parkinsons": {
      "scores": {
        "jitter_pct": 0.04,
        "shimmer_db": -16.0,
        "hnr": 11.2,
        "rpde": 0.31,
        "dfa": 0.92,
        "pitch_mean": 180.0,
        "pitch_std": 22.0
      }
    }
  },
  "scores": {
    "dysarthria_score": 0.12,
    "parkinsons_score": 0.21,
    "overall_score": 0.16
  }
}
```
- Behavior: decodes raw bytes as 16-bit PCM-like audio before analysis.

### `POST /api/neurological/voice/baseline`
- Purpose: store a voice baseline for the current user.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Input: `multipart/form-data`
  - `file`: required audio upload.
  - `sr`: form field, default `16000`.
- Output:
```json
{ "added": true, "dysarthriaCount": 2, "parkinsonsCount": 2 }
```
- Behavior:
  - stores both dysarthria and parkinsons feature groups in `BaselineSample`
  - updates the Isolation Forest baseline for both streams

### `GET /api/neurological/baseline/status`
- Purpose: report how many baseline samples exist per stream for the current user.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Input: none.
- Output:
```json
{
  "user": "demo",
  "counts": {
    "FACIAL": 3,
    "DYSARTHRIA": 2,
    "PARKINSONS": 2
  }
}
```
- Behavior: returns `{"user": "<id>", "counts": {}}` if the user does not exist.

### `POST /api/neurological/baseline/reset`
- Purpose: delete all baseline samples for the current user.
- Header input:
  - `X-User-Id`: optional, defaults to `demo`.
- Input: none.
- Output:
```json
{ "cleared": true }
```

### `POST /api/neurological/voice/speech-test`
- Purpose: run a guided speech test using a prompt index plus audio.
- Input: `multipart/form-data`
  - `prompt_index`: required integer form field.
  - `file`: required audio upload.
  - `sr`: form field, default `16000`.
- Output: `VoiceAnalysisResult` with two extra fields added.
```json
{
  "features": {
    "dysarthria": { "scores": {} },
    "parkinsons": { "scores": {} }
  },
  "scores": {
    "dysarthria_score": 0.12,
    "parkinsons_score": 0.21,
    "overall_score": 0.16
  },
  "prompt": "The quick brown fox jumps over the lazy dog.",
  "promptIndex": 0
}
```
- Behavior:
  - selects a prompt from the built-in prompt list
  - falls back to the first prompt if `prompt_index` is out of range

## Quick Router Map

- `/api/cardiac` -> cardiac signal ingestion and pipeline endpoints
- `/api/demo` -> canned UI demo stages
- `/api/fusion` -> multi-modal fusion and history
- `/api/neuro-tests` -> cognitive, reaction-time, tap-speed, finger-tracking tests
- `/api/neurological` -> face, voice, and baseline endpoints

