"use client";

import { useState } from "react";
import {
  Check,
  MessageSquareText,
  Pencil,
  RotateCcw,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import type { HistoryItem } from "@/types";

import type { BackendStatus } from "./TranslatorWorkspace";

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
  onNewTranslation: () => void;
  backendStatus: BackendStatus;
  historyItems: HistoryItem[];
  activeHistoryId: number | null;
  isHistoryLoading: boolean;
  historyError: string | null;
  onSelectHistory: (item: HistoryItem) => void;
  onRenameHistory: (itemId: number, title: string) => Promise<void>;
  onDeleteHistory: (itemId: number) => Promise<void>;
  onClearHistory: () => Promise<void>;
  onRetryHistory: () => void;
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

function formatDirection(item: HistoryItem): string {
  return `${item.source_language.toUpperCase()} → ${item.target_language.toUpperCase()}`;
}

function formatShortTime(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function Sidebar({
  isOpen,
  onClose,
  onNewTranslation,
  backendStatus,
  historyItems,
  activeHistoryId,
  isHistoryLoading,
  historyError,
  onSelectHistory,
  onRenameHistory,
  onDeleteHistory,
  onClearHistory,
  onRetryHistory,
}: SidebarProps) {
  const [confirmClear, setConfirmClear] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [busyId, setBusyId] = useState<number | null>(null);
  const [isClearing, setIsClearing] = useState(false);
  const [mutationError, setMutationError] = useState<string | null>(null);

  const status = STATUS_META[backendStatus];

  function startEditing(item: HistoryItem) {
    setMutationError(null);
    setEditingId(item.id);
    setDraftTitle(item.title);
  }

  function cancelEditing() {
    setEditingId(null);
    setDraftTitle("");
  }

  async function submitRename(itemId: number) {
    const trimmed = draftTitle.trim();
    if (!trimmed) {
      cancelEditing();
      return;
    }
    setMutationError(null);
    setBusyId(itemId);
    try {
      await onRenameHistory(itemId, trimmed);
      cancelEditing();
    } catch (error) {
      setMutationError(
        error instanceof Error && error.message
          ? error.message
          : "Could not rename history item."
      );
    } finally {
      setBusyId(null);
    }
  }

  async function handleDelete(itemId: number) {
    setMutationError(null);
    setBusyId(itemId);
    try {
      await onDeleteHistory(itemId);
    } catch (error) {
      setMutationError(
        error instanceof Error && error.message
          ? error.message
          : "Could not delete history item."
      );
    } finally {
      setBusyId(null);
    }
  }

  async function handleConfirmClear() {
    setMutationError(null);
    setIsClearing(true);
    try {
      await onClearHistory();
      setConfirmClear(false);
    } catch (error) {
      setConfirmClear(false);
      setMutationError(
        error instanceof Error && error.message
          ? error.message
          : "Could not clear history."
      );
    } finally {
      setIsClearing(false);
    }
  }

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
        id="neyora-sidebar"
        aria-label="Sidebar navigation and translation history"
        className={`fixed inset-y-0 left-0 z-40 flex h-dvh w-72 shrink-0 flex-col border-r border-border-subtle bg-sidebar transition-transform duration-200 ease-out lg:sticky lg:top-0 lg:visible lg:translate-x-0 ${
          isOpen
            ? "visible translate-x-0 shadow-lg lg:shadow-none"
            : "invisible -translate-x-full"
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

        {/* Saved history section */}
        <div className="flex flex-1 flex-col overflow-hidden px-3">
          <div className="mb-2 flex items-center justify-between gap-2 px-2">
            <div className="flex items-center gap-1.5">
              <h2 className="text-xs font-medium uppercase tracking-wider text-ink-tertiary">
                History
              </h2>
              {historyItems.length > 0 && (
                <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-ink-secondary">
                  {historyItems.length}
                </span>
              )}
            </div>

            {historyItems.length > 0 && !confirmClear && (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="rounded px-1.5 py-0.5 text-[11px] font-medium text-ink-tertiary transition-colors hover:bg-rose-50 hover:text-rose-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent dark:hover:bg-rose-950/40 dark:hover:text-rose-400"
              >
                Clear all
              </button>
            )}
          </div>

          {mutationError && (
            <div
              role="alert"
              className="mb-2 flex items-start justify-between gap-2 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-2 text-xs text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/35 dark:text-rose-300"
            >
              <span>{mutationError}</span>
              <button
                type="button"
                onClick={() => setMutationError(null)}
                aria-label="Dismiss history error"
                className="shrink-0 rounded p-0.5 hover:bg-rose-100 dark:hover:bg-rose-900/40"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}

          {confirmClear && (
            <div
              role="alert"
              className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-2 text-xs text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/35 dark:text-rose-300"
            >
              <span>Delete all saved items?</span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => void handleConfirmClear()}
                  disabled={isClearing}
                  className="rounded bg-rose-600 px-2 py-0.5 text-[11px] font-medium text-white hover:bg-rose-700 disabled:opacity-50 dark:bg-rose-500 dark:text-zinc-950"
                >
                  {isClearing ? "…" : "Yes"}
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  disabled={isClearing}
                  className="rounded px-1.5 py-0.5 text-[11px] hover:bg-rose-100 dark:hover:bg-rose-900/40"
                >
                  No
                </button>
              </div>
            </div>
          )}

          <div className="flex-1 overflow-y-auto pb-3">
            {isHistoryLoading && historyItems.length === 0 ? (
              <div className="space-y-2 px-2">
                <div className="h-10 animate-pulse rounded-lg bg-muted" />
                <div className="h-10 animate-pulse rounded-lg bg-muted" />
              </div>
            ) : historyError ? (
              <div className="space-y-2 rounded-lg border border-border-subtle bg-surface p-3 text-xs text-ink-secondary">
                <p>{historyError}</p>
                <button
                  type="button"
                  onClick={onRetryHistory}
                  className="inline-flex items-center gap-1 font-medium text-accent-text hover:underline"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Retry</span>
                </button>
              </div>
            ) : historyItems.length === 0 ? (
              <p className="px-2 py-2 text-xs leading-relaxed text-ink-tertiary">
                No saved translations yet. Your completed translations will
                appear here.
              </p>
            ) : (
              <ul className="space-y-1">
                {historyItems.map((item) => {
                  const isActive = activeHistoryId === item.id;
                  const isEditing = editingId === item.id;
                  const isBusy = busyId === item.id;

                  return (
                    <li
                      key={item.id}
                      className={`group relative rounded-lg transition-colors ${
                        isActive
                          ? "border-l-2 border-accent bg-surface ring-1 ring-border-subtle"
                          : "border-l-2 border-transparent hover:bg-muted/70"
                      }`}
                    >
                      {isEditing ? (
                        <div className="flex items-center gap-1 px-2 py-1.5">
                          <input
                            type="text"
                            value={draftTitle}
                            autoFocus
                            maxLength={120}
                            onChange={(e) => setDraftTitle(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                void submitRename(item.id);
                              } else if (e.key === "Escape") {
                                cancelEditing();
                              }
                            }}
                            aria-label="Rename history item"
                            className="min-w-0 flex-1 rounded border border-border-subtle bg-canvas px-2 py-1 text-xs text-ink focus:border-accent focus:outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => void submitRename(item.id)}
                            disabled={isBusy}
                            aria-label="Save title"
                            className="rounded p-1 text-accent-text hover:bg-accent-soft"
                          >
                            <Check className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={cancelEditing}
                            aria-label="Cancel rename"
                            className="rounded p-1 text-ink-tertiary hover:bg-muted"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ) : (
                        <div className="flex items-start gap-1 pr-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              onSelectHistory(item);
                              onClose();
                            }}
                            aria-current={isActive ? "true" : undefined}
                            className="flex min-w-0 flex-1 items-start gap-2 rounded-lg px-2.5 py-2 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                          >
                            <MessageSquareText
                              className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                                isActive
                                  ? "text-accent-text"
                                  : "text-ink-tertiary"
                              }`}
                            />
                            <div className="min-w-0 flex-1">
                              <p
                                className={`truncate text-sm ${
                                  isActive
                                    ? "font-medium text-ink"
                                    : "text-ink-secondary"
                                }`}
                              >
                                {item.title}
                              </p>
                              <p className="text-[11px] text-ink-tertiary">
                                {formatDirection(item)} ·{" "}
                                {formatShortTime(item.created_at)}
                              </p>
                            </div>
                          </button>

                          <div className="flex shrink-0 items-center gap-0.5 pt-1.5 opacity-100 transition-opacity sm:opacity-0 sm:group-focus-within:opacity-100 sm:group-hover:opacity-100">
                            <button
                              type="button"
                              onClick={() => startEditing(item)}
                              disabled={isBusy}
                              aria-label={`Rename ${item.title}`}
                              title="Rename"
                              className="rounded-md p-1.5 text-ink-tertiary hover:bg-surface hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-40"
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDelete(item.id)}
                              disabled={isBusy}
                              aria-label={`Delete ${item.title}`}
                              title="Delete"
                              className="rounded-md p-1.5 text-ink-tertiary hover:bg-rose-50 hover:text-rose-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 disabled:opacity-40 dark:hover:bg-rose-950/40 dark:hover:text-rose-300"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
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
