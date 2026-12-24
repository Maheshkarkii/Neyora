"use client";

import { ArrowRight } from "lucide-react";
import { SAMPLE_PREVIEWS } from "@/lib/languages";
import type { SampleTranslationPreview } from "@/types";

interface WelcomeScreenProps {
  onLoadSample: (sample: SampleTranslationPreview) => void;
}

export function WelcomeScreen({ onLoadSample }: WelcomeScreenProps) {
  return (
    <section className="mx-auto max-w-2xl pb-5 pt-1 text-center sm:pb-6 sm:pt-2">
      <div className="mx-auto mb-3.5 flex h-10 w-10 items-center justify-center rounded-xl border border-border-subtle bg-surface">
        <span className="text-base font-semibold text-accent-text">ने</span>
      </div>

      <h1 className="text-balance text-2xl font-semibold tracking-tight text-ink sm:text-[28px]">
        Translate between English and Nepali
      </h1>
      <p className="mx-auto mt-1.5 max-w-lg text-sm leading-relaxed text-ink-secondary">
        A quiet, private workspace powered by local AI4Bharat IndicTrans2 and
        Whisper models.
      </p>

      <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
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
