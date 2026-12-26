# Neyora API Reference

Base URL (local default): `http://localhost:8000`
Interactive OpenAPI docs: `http://localhost:8000/docs`

All responses include security headers:
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: no-referrer`
- `Permissions-Policy: microphone=(self)`

All endpoints are verified directly against `backend/app/api/health.py`, `backend/app/api/routes/*.py`, and `backend/app/schemas/*.py`. No authentication is implemented.

---

## Health

### `GET /health` (also mounted at `GET /api/health`)

Reports API availability and on-disk/in-memory IndicTrans2 status without loading any model weights and without exposing filesystem paths. Not rate-limited.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "device": "cpu",
  "models": {
    "en-indic": { "available": true, "loaded": false },
    "indic-en": { "available": true, "loaded": false }
  }
}
```

---

## Translation

### `POST /api/v1/translate`

Translates English ↔ Nepali text using IndicTrans2 and automatically persists successful pairs to SQLite history (save failures are logged as warnings and do not fail the response).

- **Rate limit:** `RATE_LIMIT_TRANSLATE_PER_MIN` (default `30/min` per client IP)

**Request body (`application/json`):**
| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `text` | `string` | Required, `1..2000` chars, non-blank after strip | Input text |
| `source_language` | `"en" \| "ne"` | Required, must differ from `target_language` | Source language code |
| `target_language` | `"en" \| "ne"` | Required, must differ from `source_language` | Target language code |
| `include_alternatives` | `boolean` | Optional (default `false`) | Return distinct beam-search alternatives (single-segment input only; up to `min(3, TRANSLATION_NUM_BEAMS)`) |

**Response `200 OK`:**
```json
{
  "translated_text": "शुभ प्रभात! तपाईँ आज कस्तो हुनुहुन्छ?",
  "source_language": "en",
  "target_language": "ne",
  "alternatives": [
    "शुभ प्रभात! आज कस्तो हुनुहुन्छ?",
    "शुभ प्रभात! आज तपाईँ कस्तो हुनुहुन्छ?"
  ]
}
```

**Errors:**
- `422 Unprocessable Content`: Blank text, length `> 2000`, invalid language code, identical source/target, or service validation error.
- `429 Too Many Requests`: Rate limit exceeded (includes `Retry-After` header in seconds).
- `503 Service Unavailable`: Required IndicTrans2 checkpoint files missing or model failed to load.
- `500 Internal Server Error`: Unexpected inference error (generic message; internal details logged server-side).

---

## Transcription (Speech-to-Text)

### `POST /api/v1/transcribe`

Transcribes uploaded English or Nepali audio using `faster-whisper` (`small`, CPU `int8`, `vad_filter=True`). Temporary audio files are always deleted after processing.

- **Rate limit:** `RATE_LIMIT_TRANSCRIBE_PER_MIN` (default `15/min` per client IP)

**Request (`multipart/form-data`):**
| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `audio` | file | Required, non-empty, `<= STT_MAX_FILE_SIZE_BYTES` (default `10 MB`), `<= STT_MAX_DURATION_SECONDS` (default `120s`) | Audio recording |
| `language` | form string | Required, `"en"` or `"ne"` | Expected spoken language |

Accepted MIME types: `audio/webm`, `video/webm`, `audio/ogg`, `audio/opus`, `audio/wav`, `audio/x-wav`, `audio/wave`, `audio/mpeg`, `audio/mp3`, `audio/mp4`, `audio/m4a`, `audio/x-m4a`, `audio/aac`, `audio/flac`, `audio/x-flac`. Extensions matching those formats are also accepted when MIME is empty or `application/octet-stream`.

**Response `200 OK`:**
```json
{
  "text": "Good morning, how are you?",
  "language": "en",
  "detected_language": "en",
  "duration_seconds": 1.245,
  "audio_duration_seconds": 2.31
}
```

**Errors:**
- `400 Bad Request`: Empty file, missing audio track, corrupted/undecodable audio, or duration `<= 0` or `> STT_MAX_DURATION_SECONDS`.
- `413 Content Too Large`: File exceeds `STT_MAX_FILE_SIZE_BYTES`.
- `415 Unsupported Media Type`: Unsupported audio MIME type / extension.
- `422 Unprocessable Content`: Missing fields or invalid `language`.
- `429 Too Many Requests`: Rate limit exceeded (`Retry-After` header).
- `503 Service Unavailable`: Whisper model could not be loaded.
- `500 Internal Server Error`: Unexpected transcription failure.

---

## Text-to-Speech

### `POST /api/v1/tts`

Synthesizes Nepali speech locally using Piper ONNX (`ne_NP-chitwan-medium`). English TTS is handled client-side via the browser Web Speech API and does not call this endpoint.

- **Rate limit:** `RATE_LIMIT_TTS_PER_MIN` (default `30/min` per client IP)

**Request body (`application/json`):**
| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `text` | `string` | Required, `1..1000` chars, non-blank after strip | Nepali text to synthesize |
| `language` | `"ne"` | Optional (default `"ne"`) | Only Nepali (`"ne"`) is supported |

**Response `200 OK`:**
- Content-Type: `audio/wav`
- Body: Raw PCM WAV bytes
- Headers:
  - `X-Audio-Duration`: Duration in seconds (float string)
  - `X-Audio-Sample-Rate`: Sample rate in Hz (e.g., `22050`)
  - `Cache-Control: no-store`

**Errors:**
- `422 Unprocessable Content`: Blank text, length `> 1000` (`TTS_MAX_CHARS`), or `language != "ne"`.
- `429 Too Many Requests`: Rate limit exceeded (`Retry-After` header).
- `503 Service Unavailable`: Piper model/config missing or failed to load.
- `500 Internal Server Error`: Unexpected synthesis error or empty audio output.

---

## History CRUD

History endpoints are backed by SQLite (`HISTORY_DB_PATH`). They are not rate-limited in the current implementation.

### `GET /api/v1/history`

Lists saved translations ordered newest-first (`created_at DESC, id DESC`).

- **Query parameters:** `limit` (`integer`, default `50`, range `1..200`)

**Response `200 OK`:**
```json
{
  "items": [
    {
      "id": 1,
      "title": "Good morning! How are you today?",
      "source_text": "Good morning! How are you today?",
      "translated_text": "शुभ प्रभात! तपाईँ आज कस्तो हुनुहुन्छ?",
      "source_language": "en",
      "target_language": "ne",
      "created_at": "2026-12-26T04:30:00.123456+00:00"
    }
  ],
  "total": 1
}
```

### `GET /api/v1/history/{item_id}`

- **Path parameters:** `item_id` (`integer`, `>= 1`)
- **Response `200 OK`:** Single `HistoryItemResponse` object
- **Errors:** `404 Not Found`, `422 Unprocessable Content` (`item_id < 1` or non-integer)

### `PATCH /api/v1/history/{item_id}`

Renames a saved translation entry (collapses internal whitespace).

- **Path parameters:** `item_id` (`integer`, `>= 1`)
- **Request body (`application/json`):** `{ "title": "Greeting" }` (`1..120` chars, non-blank after whitespace collapse)
- **Response `200 OK`:** Updated `HistoryItemResponse` object
- **Errors:** `404 Not Found`, `422 Unprocessable Content`

### `DELETE /api/v1/history/{item_id}`

- **Path parameters:** `item_id` (`integer`, `>= 1`)
- **Response `204 No Content`**
- **Errors:** `404 Not Found`, `422 Unprocessable Content`

### `DELETE /api/v1/history`

Deletes all saved translation entries.

**Response `200 OK`:**
```json
{
  "deleted_count": 3
}
```
