"use client";

import { PanelLeft } from "lucide-react";
import { LANGUAGES } from "@/lib/languages";
import type { LanguageCode } from "@/types";
import { ThemeToggle } from "./ThemeToggle";

interface HeaderProps {
  sourceLang: LanguageCode;
  targetLang: LanguageCode;
  isSidebarOpen: boolean;
  onOpenSidebar: () => void;
}

export function Header({
  sourceLang,
  targetLang,
  isSidebarOpen,
  onOpenSidebar,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between border-b border-border-subtle bg-canvas/90 px-4 backdrop-blur-sm sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenSidebar}
          aria-label="Open sidebar and history"
          aria-expanded={isSidebarOpen}
          aria-controls="neyora-sidebar"
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border-subtle bg-surface text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent lg:hidden"
        >
          <PanelLeft className="h-4 w-4" />
        </button>

        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate text-sm font-semibold tracking-tight text-ink lg:hidden">
            Neyora
          </span>
          <span className="inline-flex shrink-0 items-center rounded-full border border-border-subtle bg-surface px-2.5 py-1 text-xs font-medium text-ink-secondary">
            {LANGUAGES[sourceLang].name} → {LANGUAGES[targetLang].name}
          </span>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <ThemeToggle />
      </div>
    </header>
  );
}
