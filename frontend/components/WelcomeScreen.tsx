"use client";

import { ArrowRight } from "lucide-react";
import { SAMPLE_PREVIEWS } from "@/lib/languages";
import type { SampleTranslationPreview } from "@/types";

interface WelcomeScreenProps {
  onLoadSample: (sample: SampleTranslationPreview) => void;
}

export function WelcomeScreen({ onLoadSample }: WelcomeScreenProps) {
  return (
    <section className="mx-auto max-w-2xl pb-6 pt-2 text-center sm:pb-8 sm:pt-4">
      <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-xl border border-border-subtle bg-surface">
        <span className="text-lg font-semibold text-accent-text">ने</span>
      </div>

      <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
        Translate between English and Nepali
      </h1>
      <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-ink-secondary sm:text-[15px]">
        A clean, focused workspace powered by local AI4Bharat IndicTrans2 models
        for private English ↔ Nepali translation.
      </p>

      <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
        {SAMPLE_PREVIEWS.map((sample) => (
          <button
            key={sample.id}
            type="button"
            onClick={() => onLoadSample(sample)}
            className="inline-flex items-center gap-1.5 rounded-full border border-border-subtle bg-surface px-3.5 py-1.5 text-xs font-medium text-ink-secondary transition-colors hover:border-accent/40 hover:bg-accent-soft hover:text-accent-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <span>{sample.label}</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        ))}
      </div>
    </section>
  );
}
