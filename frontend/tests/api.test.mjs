import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { after, before, describe, it } from "node:test";
import ts from "typescript";

let tempDir;
let api;
let languages;

function transpile(relativePath, outFile) {
  const source = readFileSync(path.resolve(process.cwd(), relativePath), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
    fileName: relativePath,
  });
  writeFileSync(outFile, outputText, "utf8");
}

before(async () => {
  tempDir = mkdtempSync(path.join(tmpdir(), "neyora-api-test-"));
  transpile("lib/config.ts", path.join(tempDir, "config.js"));
  transpile("lib/api.ts", path.join(tempDir, "api.js"));
  transpile("lib/languages.ts", path.join(tempDir, "languages.js"));

  api = await import(pathToFileURL(path.join(tempDir, "api.js")).href);
  languages = await import(
    pathToFileURL(path.join(tempDir, "languages.js")).href
  );
});

after(() => {
  if (tempDir) {
    rmSync(tempDir, { recursive: true, force: true });
  }
});

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Neyora frontend API client & language helpers", () => {
  it("translates English -> Nepali with exact backend payload", async () => {
    let capturedUrl = "";
    let capturedInit = null;

    const mockFetch = async (url, init) => {
      capturedUrl = url;
      capturedInit = init;
      return jsonResponse({
        translated_text: "नमस्कार, तपाईँ कस्तो हुनुहुन्छ?",
        source_language: "en",
        target_language: "ne",
      });
    };

    const result = await api.translateText(
      "  Hello, how are you?  ",
      "en",
      "ne",
      { baseUrl: "http://localhost:8000/", fetchImpl: mockFetch }
    );

    assert.equal(capturedUrl, "http://localhost:8000/api/v1/translate");
    assert.equal(capturedInit.method, "POST");
    assert.deepEqual(JSON.parse(capturedInit.body), {
      text: "Hello, how are you?",
      source_language: "en",
      target_language: "ne",
    });
    assert.equal(result.translated_text, "नमस्कार, तपाईँ कस्तो हुनुहुन्छ?");
  });

  it("translates Nepali -> English preserving Devanagari Unicode", async () => {
    const mockFetch = async (_url, init) => {
      const payload = JSON.parse(init.body);
      assert.equal(payload.text, "नेपाल एक सुन्दर हिमाली देश हो।");
      assert.equal(payload.source_language, "ne");
      assert.equal(payload.target_language, "en");
      return jsonResponse({
        translated_text: "Nepal is a beautiful Himalayan country.",
        source_language: "ne",
        target_language: "en",
      });
    };

    const result = await api.translateText(
      "नेपाल एक सुन्दर हिमाली देश हो।",
      "ne",
      "en",
      { baseUrl: "http://localhost:8000", fetchImpl: mockFetch }
    );
    assert.equal(
      result.translated_text,
      "Nepal is a beautiful Himalayan country."
    );
  });

  it("computes opposite language cleanly for swapping", () => {
    assert.equal(languages.getOppositeLanguage("en"), "ne");
    assert.equal(languages.getOppositeLanguage("ne"), "en");
  });

  it("rejects empty/whitespace input before calling fetch", async () => {
    let called = false;
    const mockFetch = async () => {
      called = true;
      return jsonResponse({});
    };

    await assert.rejects(
      () => api.translateText("   ", "en", "ne", { fetchImpl: mockFetch }),
      (err) => err.name === "ApiError" && err.kind === "validation"
    );
    assert.equal(called, false);
  });

  it("rejects identical source and target languages", async () => {
    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "en", {
          fetchImpl: async () => jsonResponse({}),
        }),
      (err) => err.name === "ApiError" && err.kind === "validation"
    );
  });

  it("surfaces a clear network error when the backend is unavailable", async () => {
    const mockFetch = async () => {
      throw new TypeError("Failed to fetch");
    };

    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "ne", {
          baseUrl: "http://localhost:8000",
          fetchImpl: mockFetch,
        }),
      (err) =>
        err.name === "ApiError" &&
        err.kind === "network" &&
        err.message.includes("http://localhost:8000")
    );
  });

  it("handles 503 missing model errors from FastAPI", async () => {
    const mockFetch = async () =>
      jsonResponse({ detail: "Model 'en-indic' is missing required files." }, 503);

    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "ne", {
          baseUrl: "http://localhost:8000",
          fetchImpl: mockFetch,
        }),
      (err) =>
        err.name === "ApiError" &&
        err.kind === "unavailable" &&
        err.status === 503 &&
        err.message.includes("missing required files")
    );
  });

  it("handles 422 FastAPI validation error arrays", async () => {
    const mockFetch = async () =>
      jsonResponse(
        { detail: [{ msg: "Value error, Text must not be empty." }] },
        422
      );

    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "ne", {
          baseUrl: "http://localhost:8000",
          fetchImpl: mockFetch,
        }),
      (err) =>
        err.name === "ApiError" &&
        err.kind === "validation" &&
        err.status === 422 &&
        err.message.includes("Text must not be empty")
    );
  });

  it("handles 500 server errors cleanly", async () => {
    const mockFetch = async () =>
      jsonResponse({ detail: "Translation inference failed." }, 500);

    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "ne", {
          baseUrl: "http://localhost:8000",
          fetchImpl: mockFetch,
        }),
      (err) =>
        err.name === "ApiError" &&
        err.kind === "server" &&
        err.status === 500
    );
  });

  it("propagates AbortError for stale request cancellation", async () => {
    const controller = new AbortController();
    controller.abort();

    const mockFetch = async (_url, init) => {
      if (init.signal.aborted) {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        throw abortErr;
      }
      return jsonResponse({});
    };

    await assert.rejects(
      () =>
        api.translateText("Hello", "en", "ne", {
          signal: controller.signal,
          fetchImpl: mockFetch,
        }),
      (err) => err.name === "AbortError"
    );
  });

  it("fetches backend health status", async () => {
    const mockFetch = async (url) => {
      assert.equal(url, "http://localhost:8000/health");
      return jsonResponse({
        status: "ok",
        device: "cpu",
        models: {
          "en-indic": { available: true, loaded: false, path: "en-indic" },
          "indic-en": { available: true, loaded: false, path: "indic-en" },
        },
      });
    };

    const health = await api.fetchBackendHealth({
      baseUrl: "http://localhost:8000",
      fetchImpl: mockFetch,
    });
    assert.equal(health.status, "ok");
    assert.equal(health.models["en-indic"].available, true);
  });

  it("uploads audio multipart/form-data to /api/v1/transcribe", async () => {
    let capturedUrl = "";
    let capturedBody = null;

    const mockFetch = async (url, init) => {
      capturedUrl = url;
      capturedBody = init.body;
      return jsonResponse({
        text: "Hello, how are you?",
        language: "en",
        detected_language: "en",
        duration_seconds: 1.42,
        audio_duration_seconds: 2.1,
      });
    };

    const blob = new Blob([new Uint8Array([1, 2, 3, 4])], {
      type: "audio/webm;codecs=opus",
    });
    const res = await api.transcribeAudio(blob, "en", {
      baseUrl: "http://localhost:8000",
      fetchImpl: mockFetch,
    });

    assert.equal(capturedUrl, "http://localhost:8000/api/v1/transcribe");
    assert.ok(capturedBody instanceof FormData);
    assert.equal(capturedBody.get("language"), "en");
    assert.equal(capturedBody.get("audio").name, "recording.webm");
    assert.equal(res.text, "Hello, how are you?");
  });

  it("rejects empty audio blobs before calling fetch", async () => {
    let called = false;
    await assert.rejects(
      () =>
        api.transcribeAudio(new Blob([], { type: "audio/webm" }), "ne", {
          fetchImpl: async () => {
            called = true;
            return jsonResponse({});
          },
        }),
      (err) => err.name === "ApiError" && err.kind === "validation"
    );
    assert.equal(called, false);
  });

  it("surfaces transcription server errors clearly", async () => {
    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: "audio/wav" });
    await assert.rejects(
      () =>
        api.transcribeAudio(blob, "ne", {
          baseUrl: "http://localhost:8000",
          fetchImpl: async () =>
            jsonResponse(
              { detail: "Speech-to-text model could not be loaded on the server." },
              503
            ),
        }),
      (err) =>
        err.name === "ApiError" &&
        err.kind === "unavailable" &&
        err.status === 503
    );
  });
});
