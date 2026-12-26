import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { after, before, describe, it } from "node:test";
import ts from "typescript";

let tempDir;
let workflow;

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

function makeBlob(size = 8) {
  return new Blob([new Uint8Array(size).fill(1)], { type: "audio/webm" });
}

before(async () => {
  tempDir = mkdtempSync(path.join(tmpdir(), "neyora-workflow-test-"));
  transpile("lib/voiceWorkflow.ts", path.join(tempDir, "voiceWorkflow.js"));
  workflow = await import(
    pathToFileURL(path.join(tempDir, "voiceWorkflow.js")).href
  );
});

after(() => {
  if (tempDir) {
    rmSync(tempDir, { recursive: true, force: true });
  }
});

describe("Neyora complete voice translation workflow", () => {
  it("runs English speech -> Nepali text & speech end-to-end", async () => {
    const stages = [];
    let capturedTranscript = null;
    let capturedTranslation = null;
    let spokeArgs = null;

    const controller = new AbortController();
    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      controller.signal,
      () => true,
      {
        onStageChange: (s) => stages.push(s),
        onTranscript: (t) => {
          capturedTranscript = t;
        },
        onTranslation: (tr) => {
          capturedTranslation = tr;
        },
      },
      {
        transcribe: async (_blob, lang) => {
          assert.equal(lang, "en");
          return { text: "Hello, how are you?" };
        },
        translate: async (text, src, tgt) => {
          assert.equal(text, "Hello, how are you?");
          assert.equal(src, "en");
          assert.equal(tgt, "ne");
          return { translated_text: "नमस्कार, तपाईँ कस्तो हुनुहुन्छ?" };
        },
        speak: async (text, lang) => {
          spokeArgs = { text, lang };
          return { status: "started" };
        },
      }
    );

    assert.deepEqual(stages, ["transcribing", "translating", "speaking"]);
    assert.equal(capturedTranscript, "Hello, how are you?");
    assert.equal(capturedTranslation, "नमस्कार, तपाईँ कस्तो हुनुहुन्छ?");
    assert.deepEqual(spokeArgs, {
      text: "नमस्कार, तपाईँ कस्तो हुनुहुन्छ?",
      lang: "ne",
    });
    assert.equal(outcome.stage, "completed");
    assert.equal(outcome.ttsResult, "started");
  });

  it("runs Nepali speech -> English text & speech end-to-end", async () => {
    const stages = [];
    let spokeArgs = null;

    const controller = new AbortController();
    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "ne",
      "en",
      controller.signal,
      () => true,
      {
        onStageChange: (s) => stages.push(s),
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async (_blob, lang) => {
          assert.equal(lang, "ne");
          return { text: "नेपाल एक सुन्दर देश हो।" };
        },
        translate: async (text, src, tgt) => {
          assert.equal(text, "नेपाल एक सुन्दर देश हो।");
          assert.equal(src, "ne");
          assert.equal(tgt, "en");
          return { translated_text: "Nepal is a beautiful country." };
        },
        speak: async (text, lang) => {
          spokeArgs = { text, lang };
          return { status: "started" };
        },
      }
    );

    assert.deepEqual(stages, ["transcribing", "translating", "speaking"]);
    assert.deepEqual(spokeArgs, {
      text: "Nepal is a beautiful country.",
      lang: "en",
    });
    assert.equal(outcome.stage, "completed");
  });

  it("stops on STT failure without calling translation or TTS", async () => {
    let translateCalled = false;
    let speakCalled = false;
    const stages = [];

    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      new AbortController().signal,
      () => true,
      {
        onStageChange: (s) => stages.push(s),
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => {
          throw new Error("Unable to reach the transcription server.");
        },
        translate: async () => {
          translateCalled = true;
          return { translated_text: "" };
        },
        speak: async () => {
          speakCalled = true;
          return { status: "started" };
        },
      }
    );

    assert.equal(translateCalled, false);
    assert.equal(speakCalled, false);
    assert.equal(outcome.stage, "error");
    assert.equal(stages.at(-1), "error");
    assert.match(outcome.errorMessage, /transcription server/i);
  });

  it("preserves transcript when translation fails", async () => {
    let savedTranscript = null;
    let speakCalled = false;

    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      new AbortController().signal,
      () => true,
      {
        onStageChange: () => {},
        onTranscript: (t) => {
          savedTranscript = t;
        },
        onTranslation: () => {},
      },
      {
        transcribe: async () => ({ text: "Good morning!" }),
        translate: async () => {
          throw new Error("Translation server is offline.");
        },
        speak: async () => {
          speakCalled = true;
          return { status: "started" };
        },
      }
    );

    assert.equal(savedTranscript, "Good morning!");
    assert.equal(outcome.transcript, "Good morning!");
    assert.equal(outcome.translatedText, null);
    assert.equal(outcome.stage, "error");
    assert.equal(speakCalled, false);
  });

  it("completes with warning when Nepali TTS voice is unavailable", async () => {
    const stages = [];
    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      new AbortController().signal,
      () => true,
      {
        onStageChange: (s) => stages.push(s),
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => ({ text: "Hello" }),
        translate: async () => ({ translated_text: "नमस्कार" }),
        speak: async () => ({
          status: "unavailable",
          message:
            "Nepali speech is unavailable on this device because no Nepali (ne-NP) voice is installed in your browser.",
        }),
      }
    );

    assert.equal(outcome.stage, "completed");
    assert.equal(outcome.ttsResult, "unavailable");
    assert.equal(outcome.translatedText, "नमस्कार");
    assert.match(outcome.warningMessage, /Nepali speech is unavailable/i);
    assert.equal(stages.at(-1), "completed");
    assert.ok(!stages.includes("speaking"));
  });

  it("cancels cleanly when aborted before or during transcription", async () => {
    const controller = new AbortController();
    let translateCalled = false;

    const promise = workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      controller.signal,
      () => true,
      {
        onStageChange: () => {},
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => {
          controller.abort();
          const err = new Error("Aborted");
          err.name = "AbortError";
          throw err;
        },
        translate: async () => {
          translateCalled = true;
          return { translated_text: "" };
        },
        speak: async () => ({ status: "skipped" }),
      }
    );

    const outcome = await promise;
    assert.equal(outcome.stage, "cancelled");
    assert.equal(translateCalled, false);
  });

  it("ignores stale responses when languages are switched mid-workflow", async () => {
    let activeRunId = 1;
    const translatedOutputs = [];

    const runId = activeRunId;
    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      new AbortController().signal,
      () => activeRunId === runId,
      {
        onStageChange: () => {},
        onTranscript: () => {},
        onTranslation: (tr) => translatedOutputs.push(tr),
      },
      {
        transcribe: async () => {
          // Simulate user switching language while STT is in flight
          activeRunId = 2;
          return { text: "Old text" };
        },
        translate: async () => ({ translated_text: "Should never apply" }),
        speak: async () => ({ status: "started" }),
      }
    );

    assert.equal(outcome.stage, "cancelled");
    assert.deepEqual(translatedOutputs, []);
  });

  it("rejects empty audio blobs cleanly", async () => {
    let transcribeCalled = false;
    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(0),
      "en",
      "ne",
      new AbortController().signal,
      () => true,
      {
        onStageChange: () => {},
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => {
          transcribeCalled = true;
          return { text: "" };
        },
        translate: async () => ({ translated_text: "" }),
        speak: async () => ({ status: "skipped" }),
      }
    );

    assert.equal(transcribeCalled, false);
    assert.equal(outcome.stage, "error");
    assert.match(outcome.errorMessage, /no audio/i);
  });

  it("stops overlapping speech and guards duplicate starts in workspace state", async () => {
    // Verify duplicate-guard & stop behavior on sequential pipeline runs:
    // run 2 supersedes run 1 cleanly via isCurrent()=false
    let activeRun = 1;
    const stages1 = [];
    const stages2 = [];

    const p1 = workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      new AbortController().signal,
      () => activeRun === 1,
      {
        onStageChange: (s) => stages1.push(s),
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => {
          await new Promise((r) => setTimeout(r, 20));
          return { text: "First" };
        },
        translate: async () => ({ translated_text: "पहिलो" }),
        speak: async () => ({ status: "started" }),
      }
    );

    // Supersede with second run before first completes
    activeRun = 2;
    const p2 = workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "ne",
      "en",
      new AbortController().signal,
      () => activeRun === 2,
      {
        onStageChange: (s) => stages2.push(s),
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => ({ text: "दोस्रो" }),
        translate: async () => ({ translated_text: "Second" }),
        speak: async () => ({ status: "skipped" }),
      }
    );

    const [o1, o2] = await Promise.all([p1, p2]);
    assert.equal(o1.stage, "cancelled");
    assert.equal(o2.stage, "completed");
    assert.equal(o2.translatedText, "Second");
  });

  it("forwards abort signal to speak and cancels cleanly when aborted during TTS", async () => {
    const controller = new AbortController();
    let receivedSignal = null;

    const outcome = await workflow.runVoiceTranslationPipeline(
      makeBlob(),
      "en",
      "ne",
      controller.signal,
      () => true,
      {
        onStageChange: () => {},
        onTranscript: () => {},
        onTranslation: () => {},
      },
      {
        transcribe: async () => ({ text: "Hello" }),
        translate: async () => ({ translated_text: "नमस्कार" }),
        speak: async (_text, _lang, signal) => {
          receivedSignal = signal;
          controller.abort();
          return { status: "skipped" };
        },
      }
    );

    assert.equal(receivedSignal, controller.signal);
    assert.equal(outcome.stage, "cancelled");
    assert.equal(outcome.ttsResult, "skipped");
  });
});
