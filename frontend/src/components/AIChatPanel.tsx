// @ts-nocheck
"use client";

import { MessageCircle, Send, X, Maximize2, Minimize2, Trash2, Loader2 } from "lucide-react";
import { useState, useRef, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "motion/react";
import type { ZoneItem } from "@/types/api";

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
  thinkingPhases?: string[];
  isThinking?: boolean;
}

const THINKING_PHASES = [
  "Analyzing query",
  "Searching 289,839 records",
  "Identifying relevant zones",
  "Computing spatial clusters",
  "Cross-referencing temporal patterns",
  "Evaluating congestion scores",
  "Ranking by severity",
  "Comparing historical trends",
  "Checking displacement models",
  "Generating insights",
];

// ── Typewriter hint ──────────────────────────────────────────────────────────

const HINTS = [
  "Show worst zones on Tuesdays",
  "Which zone needs most officers?",
  "What are those circles on the map?",
  "What caused the drop in week 15?",
  "Simulate 3 officers in Shivajinagar",
];

function TypewriterHint() {
  const [text, setText] = useState("");
  const [hintIdx, setHintIdx] = useState(0);
  const phaseRef = useRef<"typing" | "pausing" | "erasing">("typing");
  const charRef = useRef(0);

  useEffect(() => {
    const hint = HINTS[hintIdx];
    phaseRef.current = "typing";
    charRef.current = 0;
    setText("");

    const timer = setInterval(() => {
      if (phaseRef.current === "typing") {
        charRef.current++;
        setText(hint.slice(0, charRef.current));
        if (charRef.current >= hint.length) {
          phaseRef.current = "pausing";
          setTimeout(() => { phaseRef.current = "erasing"; }, 2000);
        }
      } else if (phaseRef.current === "erasing") {
        charRef.current--;
        setText(hint.slice(0, charRef.current));
        if (charRef.current <= 0) {
          clearInterval(timer);
          setHintIdx((prev) => (prev + 1) % HINTS.length);
        }
      }
    }, 45);
    return () => clearInterval(timer);
  }, [hintIdx]);

  return (
    <span className="text-[13px] text-slate-200">
      {text}<span className="ml-0.5 inline-block h-4 w-0.5 animate-pulse bg-violet-400" />
    </span>
  );
}

// ── Thinking animation component ─────────────────────────────────────────────

function ThinkingBlock({ phases, currentIdx }: { phases: string[]; currentIdx: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, height: 0, marginBottom: 0 }}
      transition={{ duration: 0.25 }}
      className="rounded-xl border border-violet-500/20 bg-violet-950/30 px-3.5 py-2.5"
    >
      <div className="mb-2 flex items-center gap-1.5">
        <Loader2 className="h-3 w-3 animate-spin text-violet-400" />
        <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-300">
          Analyzing
        </span>
      </div>
      <div className="space-y-1 font-mono text-[11px]">
        {phases.slice(0, currentIdx + 1).map((phase, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, x: -6 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.15 }}
            className="flex items-center gap-1.5"
          >
            <span className={`inline-block h-1.5 w-1.5 rounded-full ${
              i < currentIdx ? "bg-emerald-400" : "animate-pulse bg-violet-400"
            }`} />
            <span className={i < currentIdx ? "text-slate-500" : "text-slate-300"}>
              {phase}
            </span>
          </motion.div>
        ))}
      </div>
    </motion.div>
  );
}

// ── Typewriter text component ────────────────────────────────────────────────

function TypewriterText({ text, speed = 12 }: { text: string; speed?: number }) {
  const [displayed, setDisplayed] = useState("");
  const idxRef = useRef(0);

  useEffect(() => {
    idxRef.current = 0;
    setDisplayed("");
    const timer = setInterval(() => {
      idxRef.current += 2; // 2 chars at a time for speed
      if (idxRef.current >= text.length) {
        setDisplayed(text);
        clearInterval(timer);
      } else {
        setDisplayed(text.slice(0, idxRef.current));
      }
    }, speed);
    return () => clearInterval(timer);
  }, [text, speed]);

  return (
    <span>
      {displayed}
      {displayed.length < text.length && (
        <span className="ml-0.5 inline-block h-3.5 w-0.5 animate-pulse bg-violet-400" />
      )}
    </span>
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
  const [thinkingIdx, setThinkingIdx] = useState(0);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll
  useEffect(() => {
    if (isOpen) bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isOpen, thinkingIdx]);

  const sendMessage = useCallback(async (text: string) => {
    if (!text.trim() || isLoading) return;

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", text };
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);
    setThinkingIdx(0);

    // Animate thinking phases
    const thinkingInterval = setInterval(() => {
      setThinkingIdx((prev) => {
        if (prev >= THINKING_PHASES.length - 1) {
          clearInterval(thinkingInterval);
          return prev;
        }
        return prev + 1;
      });
    }, 380);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: [...messages, userMsg].map((m) => ({ role: m.role, content: m.text })) }),
      });
      const data = await res.json();

      clearInterval(thinkingInterval);

      // Small delay after thinking completes before showing answer
      await new Promise((r) => setTimeout(r, 400));

      const assistantMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        text: data.reply || "I don't have information about that.",
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch {
      clearInterval(thinkingInterval);
      const errMsg: ChatMessage = {
        id: `e-${Date.now()}`,
        role: "assistant",
        text: "Sorry, something went wrong. Please try again.",
      };
      setMessages((prev) => [...prev, errMsg]);
    } finally {
      setIsLoading(false);
    }
  }, [isLoading, messages]);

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
          className="mb-3 flex flex-col overflow-hidden rounded-2xl border border-white/10 shadow-2xl transition-all duration-300"
          style={{
            width: isMaximized ? "700px" : "420px",
            height: isMaximized ? "80vh" : "480px",
            background: "rgba(8, 12, 20, 0.92)",
            backdropFilter: "blur(24px)",
          }}
        >
          {/* Header */}
          <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
            <div className="flex items-center gap-2">
              <MessageCircle className="h-4 w-4 text-violet-400" />
              <span className="text-xs font-semibold uppercase tracking-widest text-slate-300">
                Namma Medha
              </span>
            </div>
            <div className="flex items-center gap-1">
              {messages.length > 0 && (
                <button onClick={() => setMessages([])} className="rounded-md p-1 text-slate-500 hover:bg-red-500/20 hover:text-red-400 mr-1" aria-label="Clear">
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
              <button onClick={() => setIsMaximized(!isMaximized)} className="rounded-md p-1 text-slate-500 hover:bg-white/10 hover:text-white" aria-label="Resize">
                {isMaximized ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
              </button>
              <button onClick={() => setIsOpen(false)} className="rounded-md p-1 text-slate-500 hover:bg-white/10 hover:text-white" aria-label="Close">
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Messages */}
          <div className="flex-1 space-y-3 overflow-y-auto px-4 py-4">
            {messages.length === 0 && !isLoading && (
              <div className="space-y-1.5 pt-2">
                <p className="text-[11px] text-slate-500">Try asking:</p>
                {["What's the worst zone?", "What are those circles?", "Predict tomorrow's violations"].map((hint) => (
                  <button
                    key={hint}
                    onClick={() => sendMessage(hint)}
                    className="block w-full rounded-lg border border-white/10 bg-white/5 px-3 py-2.5 text-left text-[13px] text-slate-300 hover:border-violet-500/50 hover:bg-violet-500/20 hover:text-white transition-colors"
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
                    <div className="max-w-[85%] rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2.5 text-[14px] leading-relaxed text-slate-100 shadow-sm">
                      <TypewriterText text={m.text} speed={10} />
                    </div>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>

            {/* Thinking animation — shows WHILE loading */}
            <AnimatePresence>
              {isLoading && (
                <ThinkingBlock phases={THINKING_PHASES} currentIdx={thinkingIdx} />
              )}
            </AnimatePresence>

            <div ref={bottomRef} />
          </div>

          {/* Input */}
          <form onSubmit={handleSubmit} className="flex gap-2 border-t border-white/10 p-3">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about violations…"
              className="flex-1 rounded-lg border border-white/20 bg-slate-800/50 px-3.5 py-2.5 text-[14px] font-medium text-white placeholder:text-slate-400 focus:border-violet-500 focus:outline-none focus:ring-1 focus:ring-violet-500"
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
          <div className="mb-0 min-w-[180px] rounded-lg border border-white/12 bg-[#131929] px-3 py-1.5 shadow-lg">
            <TypewriterHint />
          </div>
          <div className="relative -mb-4">
            <span className="text-6xl drop-shadow-lg">👮</span>
          </div>
          <button
            onClick={() => setIsOpen(true)}
            className="relative z-10 flex items-center gap-3 rounded-full border-2 border-violet-500/40 bg-[#7C3AED]/20 px-7 py-4 font-semibold text-white shadow-2xl shadow-violet-500/20 transition-all hover:border-violet-500/70 hover:bg-[#7C3AED]/30 hover:scale-105"
            style={{ backdropFilter: "blur(24px)" }}
            aria-label="Open AI assistant"
            type="button"
          >
            <MessageCircle className="h-6 w-6 text-violet-300" />
            <span className="text-[15px] font-semibold text-white">Ask Namma Medha</span>
          </button>
        </div>
      )}
    </div>
  );
}
