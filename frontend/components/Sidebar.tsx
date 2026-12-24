"use client";

import { MessageSquareText, SquarePen, X } from "lucide-react";
import { HISTORY_PLACEHOLDERS } from "@/lib/languages";

import type { BackendStatus } from "./TranslatorWorkspace";

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
  onNewTranslation: () => void;
  backendStatus: BackendStatus;
}

const STATUS_META: Record<BackendStatus, { dot: string; label: string }> = {
  checking: {
    dot: "bg-ink-tertiary animate-pulse",
    label: "Engine: Checking…",
  },
  ready: {
    dot: "bg-emerald-500",
    label: "Engine: IndicTrans2 ready",
  },
  unavailable: {
    dot: "bg-amber-500",
    label: "Engine: Models unavailable",
  },
  offline: {
    dot: "bg-rose-500",
    label: "Engine: Backend offline",
  },
};

export function Sidebar({
  isOpen,
  onClose,
  onNewTranslation,
  backendStatus,
}: SidebarProps) {
  const status = STATUS_META[backendStatus];
  return (
    <>
      {/* Mobile backdrop */}
      <div
        aria-hidden="true"
        onClick={onClose}
        className={`fixed inset-0 z-30 bg-black/40 transition-opacity lg:hidden ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
      />

      <aside
        aria-label="Sidebar navigation"
        className={`fixed inset-y-0 left-0 z-40 flex w-68 flex-col border-r border-border-subtle bg-sidebar transition-transform duration-200 ease-out lg:static lg:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand header */}
        <div className="flex h-14 items-center justify-between px-4">
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-white dark:text-zinc-950">
              <span className="text-sm font-semibold leading-none">ने</span>
            </span>
            <div className="flex items-baseline gap-1.5">
              <span className="text-base font-semibold tracking-tight text-ink">
                Neyora
              </span>
              <span className="text-[10px] font-medium uppercase tracking-wider text-ink-tertiary">
                EN ↔ NE
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close sidebar"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-ink-secondary transition-colors hover:bg-muted hover:text-ink lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Primary action */}
        <div className="px-3 pb-4 pt-2">
          <button
            type="button"
            onClick={() => {
              onNewTranslation();
              onClose();
            }}
            className="flex w-full items-center gap-2.5 rounded-lg border border-border-subtle bg-surface px-3 py-2.5 text-sm font-medium text-ink transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <SquarePen className="h-4 w-4 text-accent-text" />
            <span>New Translation</span>
          </button>
        </div>

        {/* Conversation history placeholder section */}
        <div className="flex-1 overflow-y-auto px-3">
          <div className="mb-2 flex items-center justify-between px-2">
            <h2 className="text-xs font-medium uppercase tracking-wider text-ink-tertiary">
              Recent
            </h2>
            <span className="text-[11px] text-ink-tertiary">Preview</span>
          </div>

          <ul className="space-y-1">
            {HISTORY_PLACEHOLDERS.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  disabled
                  className="flex w-full items-start gap-2.5 rounded-lg px-2.5 py-2 text-left opacity-70 transition-colors"
                >
                  <MessageSquareText className="mt-0.5 h-4 w-4 shrink-0 text-ink-tertiary" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm text-ink-secondary">
                      {item.title}
                    </p>
                    <p className="text-xs text-ink-tertiary">
                      {item.direction} · {item.timestamp}
                    </p>
                  </div>
                </button>
              </li>
            ))}
          </ul>

          <p className="mt-4 px-2 text-xs leading-relaxed text-ink-tertiary">
            Saved translation history will appear here once storage is added in
            a future stage.
          </p>
        </div>

        {/* Status footer */}
        <div className="border-t border-border-subtle px-4 py-3">
          <div className="flex items-center gap-2 text-xs text-ink-secondary">
            <span className={`h-1.5 w-1.5 rounded-full ${status.dot}`} />
            <span>{status.label}</span>
          </div>
        </div>
      </aside>
    </>
  );
}
