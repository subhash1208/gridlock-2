// @ts-nocheck
"use client";

import { MessageCircle, Send, X, Maximize2, Minimize2, Trash2, Loader2 } from "lucide-react";
import { useState, useRef, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "motion/react";
import type { ZoneItem } from "@/types/api";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface AIChatPanelProps {
  zones: ZoneItem[];
  onFilterChange: (params: Record<string, unknown>) => void;
  onFlyTo: (target: { latitude: number; longitude: number }) => void;
  onPinDrop: (pin: { lat: number; lon: number; label: string }) => void;
  onSimulateResult?: (result: Record<string, unknown>) => void;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  thinking?: string[];
}

// ── Collapsible thinking (persisted after stream) ────────────────────────────

function CollapsibleThinking({ steps }: { steps: string[] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mb-1.5">
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] text-[var(--color-text-muted)] transition-colors hover:bg-[var(--color-bg-raised)] hover:text-[var(--color-text-secondary)]"
      >
        <span>{open ? "▾" : "▸"}</span>
        <span>💭 Thought · {steps.length} steps</span>
      </button>
      {open && (
        <motion.div
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: "auto" }}
          exit={{ opacity: 0, height: 0 }}
          className="ml-2 mt-1 rounded-lg border border-violet-500/10 bg-violet-950/20 px-3 py-2"
        >
          <div className="space-y-0.5 text-[11px]">
            {steps.map((step, i) => (
              <div key={i} className={step.startsWith("✓") ? "text-green-500" : step.startsWith("🔧") ? "text-amber-500" : "italic text-[var(--color-text-muted)]"}>
                {step}
              </div>
            ))}
          </div>
        </motion.div>
      )}
    </div>
  );
}

// ── Thinking animation component ─────────────────────────────────────────────

function ThinkingBlock({ phases }: { phases: string[] }) {
  const reasoning = phases.filter(p => !p.startsWith("🔧") && !p.startsWith("✓"));
  const actions = phases.filter(p => p.startsWith("🔧") || p.startsWith("✓"));

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, height: 0, marginBottom: 0 }}
      transition={{ duration: 0.25 }}
      className="rounded-xl border border-violet-500/20 bg-violet-950/30 px-3.5 py-2.5"
    >
      {/* Reasoning section */}
      {reasoning.length > 0 && (
        <div className="mb-2">
          <div className="mb-1 flex items-center gap-1.5">
            <Loader2 className="h-3 w-3 animate-spin text-violet-400" />
            <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-300">Reasoning</span>
          </div>
          <div className="ml-4 border-l border-violet-500/20 pl-3 text-[11px] italic text-[var(--color-text-muted)]">
            {reasoning.map((line, i) => (
              <motion.p key={`r-${i}`} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.1 }}>
                {line}
              </motion.p>
            ))}
          </div>
        </div>
      )}

      {/* Actions section */}
      {actions.length > 0 && (
        <div>
          {reasoning.length > 0 && <div className="my-1.5 border-t border-violet-500/10" />}
          <div className="space-y-0.5 font-mono text-[11px]">
            {actions.map((step, i) => (
              <motion.div key={`a-${i}`} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.12 }}>
                {step.startsWith("✓") ? (
                  <span className="text-green-400">{step}</span>
                ) : (
                  <span className="text-amber-300">{step}</span>
                )}
              </motion.div>
            ))}
          </div>
        </div>
      )}

      {/* Fallback if only loading and no content yet */}
      {reasoning.length === 0 && actions.length === 0 && (
        <div className="flex items-center gap-1.5">
          <Loader2 className="h-3 w-3 animate-spin text-violet-400" />
          <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-300">Thinking</span>
        </div>
      )}
    </motion.div>
  );
}

// ── Main component ───────────────────────────────────────────────────────────

export function AIChatPanel({
  zones,
  onFilterChange,
  onFlyTo,
  onPinDrop,
  onSimulateResult,
}: AIChatPanelProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [isMaximized, setIsMaximized] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [thinkingSteps, setThinkingSteps] = useState<string[]>([]);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-clear conversation when chat window is closed
  const closeChat = () => {
    setIsOpen(false);
    setMessages([]);
    setThinkingSteps([]);
    setInput("");
  };

  // Check if conversation is getting long (8+ messages = 4 exchanges)
  const isNearLimit = messages.length >= 8;

  useEffect(() => {
    if (isOpen) bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isOpen, thinkingSteps]);

  const sendMessage = useCallback(async (text: string) => {
    if (!text.trim() || isLoading) return;

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", text };
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);
    setThinkingSteps([]);

    const assistantId = `a-${Date.now()}`;
    let assistantText = "";

    try {
      const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          history: messages.map((m) => ({ role: m.role, content: m.text })),
        }),
      });

      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      // Seed assistant message so it appears immediately
      setMessages((prev) => [...prev, { id: assistantId, role: "assistant", text: "" }]);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? ""; // keep incomplete last line

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          let event: Record<string, unknown>;
          try {
            event = JSON.parse(line.slice(6));
          } catch {
            continue;
          }

          if (event.type === "thinking") {
            setThinkingSteps((prev) => [...prev, event.text as string]);
          } else if (event.type === "token") {
            assistantText += event.text as string;
            // Strip <think>...</think> and <tool_code>...</tool_output> blocks from displayed text
            const cleaned = assistantText
              .replace(/<think>[\s\S]*?<\/think>\s*/g, "")
              .replace(/<tool_code>[\s\S]*?<\/tool_output>\s*/g, "")
              .replace(/<think>[\s\S]*/g, "")
              .replace(/<tool_code>[\s\S]*/g, "")
              .trim();
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, text: cleaned } : m))
            );
          } else if (event.type === "tool_call") {
            const args = JSON.stringify(event.args).slice(0, 40);
            setThinkingSteps((prev) => [...prev, `🔧 ${event.name}(${args}...)`]);
          } else if (event.type === "tool_result") {
            setThinkingSteps((prev) => [...prev, `✓ ${event.name} returned data`]);
          } else if (event.type === "action") {
            if (event.action === "fly_to") onFlyTo(event.payload as { latitude: number; longitude: number });
            else if (event.action === "pin_drop") onPinDrop(event.payload as { lat: number; lon: number; label: string });
          } else if (event.type === "done") {
            const savedSteps = [...thinkingSteps];
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, thinking: savedSteps } : m))
            );
            setThinkingSteps([]);
            setIsLoading(false);
          }
        }
      }
    } catch {
      setMessages((prev) => [
        ...prev,
        { id: `e-${Date.now()}`, role: "assistant", text: "Sorry, something went wrong. Please try again." },
      ]);
    } finally {
      setIsLoading(false);
      setThinkingSteps([]);
    }
  }, [isLoading, messages, onFlyTo, onPinDrop]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;
    sendMessage(input);
    setInput("");
  };

  return (
    <div style={{ position: "absolute", bottom: "6rem", right: "2.5rem", zIndex: 50 }}>
      {/* ── Expanded panel ───────────────────────────────── */}
      {isOpen && (
        <div
          className="mb-3 flex flex-col overflow-hidden rounded-2xl border border-[var(--color-border-default)] bg-[var(--color-bg-surface)]/95 shadow-2xl transition-all duration-300 backdrop-blur-2xl"
          style={{
            width: isMaximized ? "700px" : "420px",
            height: isMaximized ? "80vh" : "480px",
          }}
        >
          {/* Header */}
          <div className="flex items-center justify-between border-b border-[var(--color-border-default)] px-4 py-3">
            <div className="flex items-center gap-2">
              <MessageCircle className="h-4 w-4 text-violet-400" />
              <span className="text-xs font-semibold uppercase tracking-widest text-[var(--color-text-secondary)]">
                Namma Medha
              </span>
            </div>
            <div className="flex items-center gap-1">
              {messages.length > 0 && (
                <button onClick={() => setMessages([])} className="rounded-md p-1 text-[var(--color-text-muted)] hover:bg-red-500/20 hover:text-red-400 mr-1" aria-label="Clear">
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
              <button onClick={() => setIsMaximized(!isMaximized)} className="rounded-md p-1 text-[var(--color-text-muted)] hover:bg-[var(--color-bg-raised)] hover:text-[var(--color-text-primary)]" aria-label="Resize">
                {isMaximized ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
              </button>
              <button onClick={closeChat} className="rounded-md p-1 text-[var(--color-text-muted)] hover:bg-[var(--color-bg-raised)] hover:text-[var(--color-text-primary)]" aria-label="Close">
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Messages */}
          <div className="flex-1 space-y-3 overflow-y-auto px-4 py-4">
            {messages.length === 0 && !isLoading && (
              <div className="space-y-1.5 pt-2">
                <p className="text-[11px] text-[var(--color-text-muted)]">Try asking:</p>
                {["What's the worst zone?", "What are those circles?", "Predict tomorrow's violations"].map((hint) => (
                  <button
                    key={hint}
                    onClick={() => sendMessage(hint)}
                    className="block w-full rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/50 px-3 py-2.5 text-left text-[13px] text-[var(--color-text-secondary)] hover:border-violet-500/50 hover:bg-violet-500/20 hover:text-[var(--color-text-primary)] transition-colors"
                  >
                    &ldquo;{hint}&rdquo;
                  </button>
                ))}
              </div>
            )}

            <AnimatePresence mode="popLayout">
              {messages.map((m) => (
                <motion.div
                  key={m.id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.25 }}
                  className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {m.role === "user" ? (
                    <span className="inline-block max-w-[80%] rounded-xl bg-violet-600 px-3.5 py-2.5 text-[14px] font-medium text-white shadow-sm">
                      {m.text}
                    </span>
                  ) : (
                    <div className="max-w-[85%]">
                      {m.thinking && m.thinking.length > 0 && (
                        <CollapsibleThinking steps={m.thinking} />
                      )}
                      <div className="rounded-xl border border-[var(--color-border-default)] bg-[var(--color-bg-raised)] px-3.5 py-2.5 text-[14px] leading-relaxed text-[var(--color-text-primary)] shadow-sm whitespace-pre-wrap">
                        {m.text || (
                          <span className="flex items-center gap-2 text-[var(--color-text-muted)] italic text-[13px]">
                            <span className="inline-block h-2 w-2 rounded-full bg-violet-400 animate-pulse" />
                            Thinking...
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>

            {/* Thinking animation — shows WHILE loading */}
            <AnimatePresence>
              {isLoading && thinkingSteps.length > 0 && (
                <ThinkingBlock phases={thinkingSteps} />
              )}
            </AnimatePresence>

            <div ref={bottomRef} />
          </div>

          {/* Input */}
          {/* Context limit warning */}
          {isNearLimit && (
            <div className="flex items-center justify-between border-t border-amber-500/20 bg-amber-500/10 px-4 py-2">
              <p className="text-[11px] text-amber-400">Conversation is getting long — start fresh for best results</p>
              <button onClick={() => setMessages([])} className="rounded-md bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-400 hover:bg-amber-500/30">New Chat</button>
            </div>
          )}

          <form onSubmit={handleSubmit} className="flex gap-2 border-t border-[var(--color-border-default)] p-3">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about violations…"
              className="flex-1 rounded-lg border border-[var(--color-border-default)] bg-[var(--color-bg-raised)]/50 px-3.5 py-2.5 text-[14px] font-medium text-[var(--color-text-primary)] placeholder:text-[var(--color-text-muted)] focus:border-violet-500 focus:outline-none focus:ring-1 focus:ring-violet-500"
            />
            <button
              type="submit"
              disabled={isLoading || !input.trim()}
              className="flex items-center justify-center rounded-lg px-4 py-2 text-white transition-all hover:bg-violet-500 disabled:opacity-40"
              style={{ background: "#7C3AED" }}
              aria-label="Send"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          </form>
        </div>
      )}

      {/* ── Collapsed pill ───────────────────────────────── */}
      {!isOpen && (
        <div className="flex flex-col items-center">
          <div className="relative -mb-4">
            <span className="text-6xl drop-shadow-lg">👮</span>
          </div>
          <button
            onClick={() => setIsOpen(true)}
            className="relative z-10 flex items-center gap-3 rounded-full border-2 border-violet-500/40 bg-[var(--color-bg-surface)]/80 px-7 py-4 font-semibold text-[var(--color-text-primary)] shadow-2xl shadow-violet-500/20 transition-all hover:border-violet-500/70 hover:bg-[var(--color-bg-surface)] hover:scale-105"
            style={{ backdropFilter: "blur(24px)" }}
            aria-label="Open AI assistant"
            type="button"
          >
            <MessageCircle className="h-6 w-6 text-violet-500" />
            <span className="text-[15px] font-semibold text-[var(--color-text-primary)]">Ask Namma Medha</span>
          </button>
        </div>
      )}
    </div>
  );
}
