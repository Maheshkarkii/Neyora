import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { after, before, describe, it } from "node:test";
import ts from "typescript";

let tempDir;
let detect;
let download;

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
  tempDir = mkdtempSync(path.join(tmpdir(), "neyora-features-test-"));
  transpile("lib/languageDetect.ts", path.join(tempDir, "languageDetect.js"));
  transpile("lib/download.ts", path.join(tempDir, "download.js"));

  detect = await import(
    pathToFileURL(path.join(tempDir, "languageDetect.js")).href
  );
  download = await import(
    pathToFileURL(path.join(tempDir, "download.js")).href
  );
});

after(() => {
  if (tempDir) {
    rmSync(tempDir, { recursive: true, force: true });
  }
});

describe("Neyora Stage 13 language detection and download utilities", () => {
  it("detects clear English input", () => {
    const res = detect.detectLanguage("Good morning, how are you today?");
    assert.equal(res.detected, "en");
    assert.ok(res.latinRatio >= 0.8);
  });

  it("detects clear Nepali input", () => {
    const res = detect.detectLanguage("नमस्कार, नेपाल एक सुन्दर हिमाली देश हो।");
    assert.equal(res.detected, "ne");
    assert.ok(res.devanagariRatio >= 0.8);
  });

  it("flags mixed English and Nepali text honestly", () => {
    const res = detect.detectLanguage("आजको meeting office मा हुनेछ");
    assert.equal(res.detected, "mixed");
  });

  it("returns unknown for empty, numeric, or ambiguous short text", () => {
    assert.equal(detect.detectLanguage("").detected, "unknown");
    assert.equal(detect.detectLanguage("12345 !!!").detected, "unknown");
    assert.equal(detect.detectLanguage("a").detected, "unknown");
  });

  it("builds safe dated .txt filenames for downloads", () => {
    const date = new Date("2026-12-24T12:00:00Z");
    assert.equal(
      download.buildTranslationFilename("en", "ne", date),
      "neyora-en-to-ne-2026-12-24.txt"
    );
    assert.equal(
      download.buildTranslationFilename("ne", "en", date),
      "neyora-ne-to-en-2026-12-24.txt"
    );
  });
});
