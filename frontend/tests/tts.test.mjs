import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { after, before, describe, it } from "node:test";
import ts from "typescript";

let tempDir;
let tts;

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

function createMockSpeechEnv(initialVoices = []) {
  let voices = [...initialVoices];
  const calls = [];
  const spoken = [];
  const listeners = new Set();

  const speechSynthesis = {
    getVoices() {
      return voices;
    },
    speak(utterance) {
      calls.push("speak");
      spoken.push(utterance);
      utterance.onstart?.();
    },
    pause() {
      calls.push("pause");
      const current = spoken.at(-1);
      current?.onpause?.();
    },
    resume() {
      calls.push("resume");
      const current = spoken.at(-1);
      current?.onresume?.();
    },
    cancel() {
      calls.push("cancel");
    },
    addEventListener(type, listener) {
      if (type === "voiceschanged") listeners.add(listener);
    },
    removeEventListener(type, listener) {
      if (type === "voiceschanged") listeners.delete(listener);
    },
  };

  const createUtterance = (text) => ({
    text,
    lang: "",
    voice: null,
    onstart: null,
    onend: null,
    onerror: null,
    onpause: null,
    onresume: null,
  });

  const emitVoices = (nextVoices) => {
    voices = [...nextVoices];
    for (const listener of listeners) {
      listener();
    }
  };

  return {
    env: { speechSynthesis, createUtterance },
    calls,
    spoken,
    emitVoices,
  };
}

before(async () => {
  tempDir = mkdtempSync(path.join(tmpdir(), "neyora-tts-test-"));
  transpile("lib/tts.ts", path.join(tempDir, "tts.js"));
  tts = await import(pathToFileURL(path.join(tempDir, "tts.js")).href);
});

after(() => {
  if (tempDir) {
    rmSync(tempDir, { recursive: true, force: true });
  }
});

describe("Neyora Web Speech API TTS helper", () => {
  it("selects English en-US voice preferentially and ignores unrelated languages", () => {
    const voices = [
      { name: "French", lang: "fr-FR", localService: true },
      { name: "UK English", lang: "en-GB", localService: true },
      { name: "US English", lang: "en-US", localService: false },
      { name: "Nepali", lang: "ne-NP", localService: true },
    ];
    const selected = tts.selectVoiceForLanguage(voices, "en");
    assert.equal(selected?.name, "US English");
  });

  it("selects Nepali ne-NP voice preferentially and never picks Hindi or English", () => {
    const voicesWithNepali = [
      { name: "Hindi", lang: "hi-IN", localService: true },
      { name: "English", lang: "en-US", localService: true },
      { name: "Nepali Generic", lang: "ne", localService: true },
      { name: "Nepali Nepal", lang: "ne-NP", localService: false },
    ];
    assert.equal(
      tts.selectVoiceForLanguage(voicesWithNepali, "ne")?.name,
      "Nepali Nepal"
    );

    const voicesWithoutNepali = [
      { name: "Hindi", lang: "hi-IN", localService: true },
      { name: "English", lang: "en-US", localService: true },
    ];
    assert.equal(tts.selectVoiceForLanguage(voicesWithoutNepali, "ne"), null);
  });

  it("reports a clear error when Nepali voice is missing", () => {
    const mock = createMockSpeechEnv([
      { name: "US English", lang: "en-US", localService: true },
    ]);
    const statuses = [];
    const errors = [];

    const controller = tts.createSpeechController(
      {
        onStatusChange: (s) => statuses.push(s),
        onError: (e) => errors.push(e),
      },
      mock.env
    );

    controller.play("नमस्कार, तपाईँलाई कस्तो छ?", "ne");
    assert.equal(mock.spoken.length, 0);
    assert.equal(statuses.at(-1), "error");
    assert.match(errors.at(-1), /Nepali.*unavailable/i);
    controller.dispose();
  });

  it("does not speak when translated output is empty", () => {
    const mock = createMockSpeechEnv([
      { name: "US English", lang: "en-US", localService: true },
    ]);
    const controller = tts.createSpeechController(
      { onStatusChange: () => {}, onError: () => {} },
      mock.env
    );

    controller.play("   ", "en");
    assert.equal(mock.spoken.length, 0);
    assert.equal(controller.getStatus(), "ready");
    controller.dispose();
  });

  it("supports play, pause, resume, finished, and stop transitions", () => {
    const mock = createMockSpeechEnv([
      { name: "US English", lang: "en-US", localService: true },
    ]);
    const statuses = [];
    const controller = tts.createSpeechController(
      {
        onStatusChange: (s) => statuses.push(s),
        onError: () => {},
      },
      mock.env
    );

    controller.play("Hello world", "en");
    assert.equal(controller.getStatus(), "speaking");
    assert.equal(mock.spoken[0].text, "Hello world");
    assert.equal(mock.spoken[0].lang, "en-US");

    controller.pause();
    assert.equal(controller.getStatus(), "paused");

    controller.resume();
    assert.equal(controller.getStatus(), "speaking");

    mock.spoken[0].onend();
    assert.equal(controller.getStatus(), "finished");

    controller.play("Second run", "en");
    assert.equal(controller.getStatus(), "speaking");
    controller.stop();
    assert.equal(controller.getStatus(), "ready");
    assert.ok(mock.calls.includes("pause"));
    assert.ok(mock.calls.includes("resume"));
    assert.ok(mock.calls.includes("cancel"));

    controller.dispose();
  });

  it("cancels existing speech before playing a new translation (no overlap)", () => {
    const mock = createMockSpeechEnv([
      { name: "US English", lang: "en-US", localService: true },
    ]);
    const controller = tts.createSpeechController(
      { onStatusChange: () => {}, onError: () => {} },
      mock.env
    );

    controller.play("First translation", "en");
    const firstUtterance = mock.spoken[0];

    controller.play("Second translation", "en");
    assert.equal(mock.spoken.length, 2);
    assert.equal(mock.calls.filter((c) => c === "cancel").length, 2);
    // Stale handler from canceled utterance was cleared
    assert.equal(firstUtterance.onend, null);
    assert.equal(controller.getStatus(), "speaking");

    controller.dispose();
  });

  it("handles browsers without speech synthesis support", () => {
    const statuses = [];
    const errors = [];
    const controller = tts.createSpeechController(
      {
        onStatusChange: (s) => statuses.push(s),
        onError: (e) => errors.push(e),
      },
      {}
    );

    controller.play("Hello", "en");
    assert.equal(statuses.at(-1), "error");
    assert.match(errors.at(-1), /not supported/i);
    controller.dispose();
  });

  it("waits for asynchronous voiceschanged event when voices load later", () => {
    const mock = createMockSpeechEnv([]);
    const controller = tts.createSpeechController(
      { onStatusChange: () => {}, onError: () => {} },
      mock.env
    );

    controller.play("नमस्कार", "ne");
    assert.equal(mock.spoken.length, 0);

    mock.emitVoices([{ name: "Nepali Voice", lang: "ne-NP", localService: true }]);
    assert.equal(mock.spoken.length, 1);
    assert.equal(mock.spoken[0].voice?.name, "Nepali Voice");
    assert.equal(controller.getStatus(), "speaking");

    controller.dispose();
  });

  it("treats intentional canceled/interrupted error events as ready", () => {
    const mock = createMockSpeechEnv([
      { name: "US English", lang: "en-US", localService: true },
    ]);
    const errors = [];
    const controller = tts.createSpeechController(
      {
        onStatusChange: () => {},
        onError: (e) => errors.push(e),
      },
      mock.env
    );

    controller.play("Hello", "en");
    mock.spoken[0].onerror({ error: "canceled" });
    assert.equal(controller.getStatus(), "ready");
    assert.equal(errors.at(-1), null);
    controller.dispose();
  });
});
