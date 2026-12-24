import type { LanguageCode } from "@/types";

export function buildTranslationFilename(
  sourceLang: LanguageCode,
  targetLang: LanguageCode,
  date: Date = new Date()
): string {
  const stamp = date.toISOString().slice(0, 10);
  return `neyora-${sourceLang}-to-${targetLang}-${stamp}.txt`;
}

export function downloadTextFile(content: string, filename: string): void {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
