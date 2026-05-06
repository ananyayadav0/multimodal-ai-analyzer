import { useState, useCallback, useRef, useEffect } from "react";

/* ─────────────────────────────────────────────────────────────────────────────
   Three new features added:
   1. LLM Chat  — ask follow-up questions about the current result using Claude API
   2. Re-upload  — "Re-analyze" button re-submits the same file without re-picking it
   3. History   — left sidebar shows all sessions from this browser session;
                  click any to restore its result instantly
───────────────────────────────────────────────────────────────────────────── */

const FONTS = `
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap');
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Inter', system-ui, sans-serif; background: #f5f4f2; color: #1c1c1e; -webkit-font-smoothing: antialiased; }
button { font-family: inherit; cursor: pointer; }
pre, code { font-family: 'Geist Mono', 'Fira Code', monospace; }
textarea { font-family: inherit; }
@keyframes fadeUp   { from { opacity:0; transform:translateY(5px) } to { opacity:1; transform:none } }
@keyframes spin     { to { transform: rotate(360deg) } }
@keyframes pulse    { 0%,100% { opacity:1 } 50% { opacity:.45 } }
@keyframes msgIn    { from { opacity:0; transform:translateY(4px) } to { opacity:1; transform:none } }
`;

const API     = "http://localhost:8000";
const ACCENT  = "#0d9488";
const A_LIGHT = "#ccfbf1";
const A_BG    = "#f0fdfa";

const TOOL_META = {
  image_classifier: { label:"Image Classifier", tech:"CLIP · zero-shot",       dot:"#64748b" },
  ocr_extractor:    { label:"OCR Extractor",     tech:"TrOCR · transformer",    dot: ACCENT   },
  visual_qa:        { label:"Visual Q&A",         tech:"BLIP-2 · VQA",           dot:"#0284c7" },
  image_captioner:  { label:"Image Captioner",    tech:"BLIP · captioning",      dot:"#0369a1" },
  llm_reasoner:     { label:"LLM Reasoning",      tech:"Mistral-7B · insights",  dot:"#b45309" },
  json_formatter:   { label:"JSON Formatter",     tech:"Schema v1.0",            dot:"#15803d" },
  system:           { label:"System",             tech:"",                       dot:"#dc2626" },
};

const REST_STEPS = [
  { method:"POST", path:"/api/v1/upload"    },
  { method:"POST", path:"/api/v1/process"   },
  { method:"GET",  path:"/api/v1/infer/:id" },
  { method:"GET",  path:"/api/v1/result/:id"},
];

/* ════════════════════════════════════════════════════════════════════ ROOT ══ */
export default function App() {
  const [phase, setPhase]           = useState("idle");
  const [dragOver, setDragOver]     = useState(false);
  const [preview, setPreview]       = useState(null);
  const [filename, setFilename]     = useState("");
  const [currentFile, setCurrentFile] = useState(null);   // ← kept for re-upload
  const [detectedType, setDetected] = useState(null);
  const [activeStep, setActiveStep] = useState(0);
  const [toolChain, setToolChain]   = useState([]);
  const [steps, setSteps]           = useState([]);
  const [result, setResult]         = useState(null);
  const [errorMsg, setError]        = useState("");
  const [tab, setTab]               = useState("insights");

  // ── History (in-memory, this browser session) ──────────────────────────────
  const [history, setHistory]       = useState([]);        // [{id, filename, preview, result, ts}]
  const [historyOpen, setHistOpen]  = useState(true);

  // ── LLM Chat ───────────────────────────────────────────────────────────────
  const [chatMessages, setChatMsgs] = useState([]);        // [{role:"user"|"assistant", text}]
  const [chatInput, setChatInput]   = useState("");
  const [chatLoading, setChatLoad]  = useState(false);

  const esRef   = useRef(null);
  const fileRef = useRef(null);
  const chatEndRef = useRef(null);

  useEffect(() => {
    const el = document.createElement("style");
    el.textContent = FONTS;
    document.head.appendChild(el);
    return () => document.head.removeChild(el);
  }, []);
  useEffect(() => () => esRef.current?.close(), []);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior:"smooth" }); }, [chatMessages]);

  /* ── Upload & pipeline ──────────────────────────────────────────────────── */
  const handleFile = useCallback(async (file) => {
    if (!file?.type.startsWith("image/")) {
      setError("Only image files are supported (JPEG, PNG, WEBP, BMP).");
      setPhase("error"); return;
    }
    // Keep reference for re-upload
    setCurrentFile(file);
    resetPipeline();
    setPreview(URL.createObjectURL(file));
    setFilename(file.name);
    setPhase("uploading");
    setActiveStep(0);
    await runPipeline(file);
  }, []);

  const reAnalyze = useCallback(async () => {
    if (!currentFile) return;
    resetPipeline();
    setPhase("uploading");
    setActiveStep(0);
    await runPipeline(currentFile);
  }, [currentFile]);

  async function runPipeline(file) {
    const form = new FormData();
    form.append("file", file);
    try {
      const r = await fetch(`${API}/api/v1/upload`, { method:"POST", body:form });
      if (!r.ok) { const e = await r.json(); throw new Error(e.detail || "Upload failed"); }
      const data = await r.json();
      setDetected(data.detected_type);
      setActiveStep(1);

      const pr = await fetch(`${API}/api/v1/process`, {
        method:"POST",
        headers:{ "Content-Type":"application/json" },
        body: JSON.stringify({ session_id: data.session_id }),
      });
      if (!pr.ok) { const e = await pr.json(); throw new Error(e.detail || "Process failed"); }
      const pdata = await pr.json();
      setToolChain(pdata.pipeline || []);
      setActiveStep(2);
      setPhase("streaming");
      startSSE(data.session_id, file);
    } catch (e) { setError(e.message); setPhase("error"); }
  }

  function startSSE(sid, file) {
    const es = new EventSource(`${API}/api/v1/infer/${sid}`);
    esRef.current = es;
    es.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "step") {
        setSteps(p => [...p, msg.step]);
      } else if (msg.type === "complete") {
        setResult(msg.result);
        setActiveStep(3);
        setPhase("done");
        es.close();
        // Save to history
        setHistory(prev => [{
          id: sid,
          filename: file.name,
          preview: URL.createObjectURL(file),
          result: msg.result,
          ts: new Date().toLocaleTimeString(),
          type: msg.result?.metadata?.image_type || "unknown",
        }, ...prev].slice(0, 20)); // keep last 20
        // Seed chat with context greeting
        setChatMsgs([{
          role: "assistant",
          text: `I've analyzed **${file.name}** — a ${msg.result?.metadata?.image_type || "document"} with **${msg.result?.metadata?.confidence} confidence**. Ask me anything about it.`,
        }]);
      } else if (msg.type === "error") {
        setError(msg.message); setPhase("error"); es.close();
      }
    };
    es.onerror = () => { setError("Connection lost — is the backend running on :8000?"); setPhase("error"); es.close(); };
  }

  function resetPipeline() {
    esRef.current?.close();
    setSteps([]); setResult(null); setError(""); setActiveStep(0);
    setTab("insights"); setChatMsgs([]); setChatInput("");
  }

  function fullReset() {
    resetPipeline();
    setPhase("idle"); setPreview(null); setFilename("");
    setDetected(null); setToolChain([]); setCurrentFile(null);
  }

  /* ── LLM Chat ─────────────────────────────────────────────────────────────
     Calls the Anthropic /v1/messages API directly from the browser.
     Context = the full extracted result JSON so the model can answer precisely.
  ─────────────────────────────────────────────────────────────────────────── */
  async function sendChat() {
    const text = chatInput.trim();
    if (!text || chatLoading) return;
    setChatInput("");

    const userMsg = { role:"user", text };
    setChatMsgs(prev => [...prev, userMsg]);
    setChatLoad(true);

    // Build system context from current result
    const ctx = result ? JSON.stringify({
      image_type:      result.metadata?.image_type,
      confidence:      result.metadata?.confidence,
      structured_data: result.structured_data,
      ocr_text:        result.ocr_text?.slice(0, 800),
      summary:         result.llm_insights?.summary,
      insights:        result.llm_insights?.insights,
      validations:     result.validations,
    }, null, 2) : "No result available yet.";

    const systemPrompt = `You are an expert document analyst assistant. The user has just analyzed an image. Here is the full structured extraction result:\n\n${ctx}\n\nAnswer questions about this document concisely and precisely. If asked about values not in the data, say so clearly.`;

    // Build message history for context
    const history = chatMessages
      .filter(m => m.role === "user" || m.role === "assistant")
      .map(m => ({ role: m.role === "assistant" ? "assistant" : "user", content: m.text }));
    history.push({ role: "user", content: text });

    try {
      const resp = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1000,
          system: systemPrompt,
          messages: history,
        }),
      });
      const data = await resp.json();
      const reply = data.content?.[0]?.text || "Sorry, I couldn't generate a response.";
      setChatMsgs(prev => [...prev, { role:"assistant", text: reply }]);
    } catch (e) {
      setChatMsgs(prev => [...prev, { role:"assistant", text: `Error: ${e.message}` }]);
    } finally {
      setChatLoad(false);
    }
  }

  /* ── Restore a history session ─────────────────────────────────────────── */
  function restoreSession(entry) {
    esRef.current?.close();
    setPhase("done");
    setPreview(entry.preview);
    setFilename(entry.filename);
    setDetected(entry.type);
    setResult(entry.result);
    setSteps([]);
    setToolChain([]);
    setActiveStep(3);
    setTab("insights");
    setChatMsgs([{
      role:"assistant",
      text: `Restored analysis of **${entry.filename}**. Ask me anything about it.`,
    }]);
  }

  const onDrop     = useCallback((e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); }, [handleFile]);
  const onDragOver = (e) => { e.preventDefault(); setDragOver(true); };
  const isActive   = ["uploading","streaming","done"].includes(phase);

  return (
    <div style={s.root}>
      <Topbar />
      {(isActive || phase === "error") && <RestBar active={activeStep} done={phase==="done"} />}

      <div style={s.appBody}>
        {/* ── History sidebar ─────────────────────────────────────────── */}
        <HistorySidebar
          history={history}
          open={historyOpen}
          onToggle={() => setHistOpen(v => !v)}
          onRestore={restoreSession}
          currentFilename={filename}
        />

        {/* ── Main content ────────────────────────────────────────────── */}
        <main style={s.main}>
          {phase === "idle" && (
            <DropZone
              dragOver={dragOver}
              onDrop={onDrop} onDragOver={onDragOver}
              onDragLeave={() => setDragOver(false)}
              onClick={() => fileRef.current?.click()}
            />
          )}
          {phase === "error" && <ErrorState msg={errorMsg} onReset={fullReset} />}

          {isActive && (
            <div style={s.layout}>
              <aside style={s.sidebar}>
                <ImageCard
                  preview={preview}
                  filename={filename}
                  detectedType={detectedType}
                  onReAnalyze={phase === "done" ? reAnalyze : null}
                  onNew={fullReset}
                />
                {toolChain.length > 0 && <ToolChainCard chain={toolChain} />}
              </aside>

              <div style={s.contentCol}>
                {/* Pipeline progress — hide when done and result is shown */}
                {(phase !== "done" || steps.length > 0) && (
                  <PipelineCard steps={steps} phase={phase} />
                )}
                {result && (
                  <ResultCard result={result} tab={tab} setTab={setTab} />
                )}
                {/* LLM Chat — appears after result is ready */}
                {result && (
                  <ChatCard
                    messages={chatMessages}
                    input={chatInput}
                    loading={chatLoading}
                    onInput={setChatInput}
                    onSend={sendChat}
                    chatEndRef={chatEndRef}
                  />
                )}
              </div>
            </div>
          )}
        </main>
      </div>

      <FooterArch />
      <input ref={fileRef} type="file" accept="image/*" style={{display:"none"}}
        onChange={e => { if (e.target.files[0]) handleFile(e.target.files[0]); e.target.value=""; }} />
    </div>
  );
}

/* ════════════════════════════════════════════════════════ HISTORY SIDEBAR ═══*/
function HistorySidebar({ history, open, onToggle, onRestore, currentFilename }) {
  return (
    <aside style={{ ...s.histSidebar, width: open ? 220 : 40 }}>
      <button style={s.histToggle} onClick={onToggle} title={open ? "Collapse history" : "Expand history"}>
        {open ? "‹" : "›"}
        {!open && history.length > 0 && <span style={s.histBadge}>{history.length}</span>}
      </button>

      {open && (
        <>
          <div style={s.histHeader}>
            <span style={s.histTitle}>History</span>
            <span style={s.histCount}>{history.length} session{history.length !== 1 ? "s" : ""}</span>
          </div>

          {history.length === 0 && (
            <p style={s.histEmpty}>Analyzed images will appear here.</p>
          )}

          <div style={s.histList}>
            {history.map((entry, i) => (
              <button key={entry.id} style={{
                ...s.histItem,
                ...(entry.filename === currentFilename && i === 0 ? s.histItemActive : {}),
              }} onClick={() => onRestore(entry)}>
                <img src={entry.preview} alt={entry.filename} style={s.histThumb} />
                <div style={s.histItemBody}>
                  <p style={s.histItemName}>{entry.filename.length > 18 ? entry.filename.slice(0,16)+"…" : entry.filename}</p>
                  <p style={s.histItemMeta}>{entry.type} · {entry.ts}</p>
                </div>
              </button>
            ))}
          </div>
        </>
      )}
    </aside>
  );
}

/* ═══════════════════════════════════════════════════════════════ TOPBAR ═════*/
function Topbar() {
  return (
    <header style={s.topbar}>
      <div style={s.topbarInner}>
        <div style={s.brand}>
          <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
            <rect x="1" y="1" width="7" height="7" rx="1.5" fill={ACCENT}/>
            <rect x="10" y="1" width="7" height="7" rx="1.5" fill={ACCENT} opacity=".4"/>
            <rect x="1" y="10" width="7" height="7" rx="1.5" fill={ACCENT} opacity=".4"/>
            <rect x="10" y="10" width="7" height="7" rx="1.5" fill={ACCENT}/>
          </svg>
          <span style={s.brandName}>Multimodal Analyzer</span>
          <span style={s.brandSlash}>/</span>
          <span style={s.brandSub}>OCR · Vision · LLM</span>
        </div>
        <div style={s.tagRow}>
          {["CLIP","TrOCR","BLIP-2","Mistral-7B"].map(m => (
            <span key={m} style={s.tag}>{m}</span>
          ))}
          <span style={{...s.tag, color:ACCENT, borderColor:A_LIGHT, background:A_BG}}>Free · No Keys</span>
        </div>
      </div>
    </header>
  );
}

/* ════════════════════════════════════════════════════════════ REST BAR ═══════*/
function RestBar({ active, done }) {
  return (
    <div style={s.restBar}>
      <div style={s.restInner}>
        <span style={s.restLabel}>API</span>
        {REST_STEPS.map((step, i) => {
          const isDone    = i < active || done;
          const isCurrent = i === active && !done;
          return (
            <span key={i} style={s.restItem}>
              {i > 0 && <span style={s.restSep}>›</span>}
              <span style={{ ...s.restStep, ...(isDone ? s.restDone : {}), ...(isCurrent ? s.restCurrent : {}) }}>
                <span style={{ fontWeight:600, color: step.method==="GET" ? "#15803d" : "#b45309" }}>{step.method}</span>
                {" "}{step.path}
              </span>
            </span>
          );
        })}
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════════ DROP ZONE ════════*/
function DropZone({ dragOver, onDrop, onDragOver, onDragLeave, onClick }) {
  return (
    <div style={{ ...s.dropZone, ...(dragOver ? s.dropActive : {}) }}
      onDrop={onDrop} onDragOver={onDragOver} onDragLeave={onDragLeave} onClick={onClick}>
      <div style={s.uploadIconBox}>
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none"
          stroke={dragOver ? ACCENT : "#94a3b8"} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="17 8 12 3 7 8"/>
          <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
      </div>
      <h2 style={s.dropH2}>{dragOver ? "Release to analyze" : "Drop an image to begin"}</h2>
      <p style={s.dropP}>Receipts, invoices, product photos, documents — any image.</p>
      <div style={s.dropCTARow}>
        <span style={s.dropPrimaryBtn}>Choose file</span>
        <span style={s.dropOrText}>or drag and drop</span>
      </div>
      <p style={s.dropHint}>JPEG · PNG · WEBP · BMP · up to 10 MB</p>
      <div style={s.capGrid}>
        {[
          { icon:"◫", label:"OCR Extraction",     sub:"TrOCR reads printed text" },
          { icon:"◎", label:"Computer Vision",    sub:"BLIP-2 extracts fields"   },
          { icon:"◆", label:"LLM Interpretation", sub:"Mistral-7B insights"      },
          { icon:"◻", label:"JSON Output",        sub:"Schema v1.0 integration"  },
        ].map(c => (
          <div key={c.label} style={s.capCard}>
            <span style={s.capIcon}>{c.icon}</span>
            <span style={s.capLabel}>{c.label}</span>
            <span style={s.capSub}>{c.sub}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════════ ERROR STATE ══════*/
function ErrorState({ msg, onReset }) {
  return (
    <div style={s.errorWrap}>
      <div style={s.errorCard}>
        <div style={s.errorDot}/>
        <p style={s.errorTitle}>Something went wrong</p>
        <p style={s.errorMsg}>{msg}</p>
        <button style={s.primaryBtn} onClick={onReset}>Try again</button>
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════════ IMAGE CARD ═══════*/
function ImageCard({ preview, filename, detectedType, onReAnalyze, onNew }) {
  return (
    <div style={s.card}>
      <img src={preview} alt={filename} style={s.previewImg}/>
      <div style={s.cardPad}>
        <p style={s.previewFilename}>{filename}</p>
        {detectedType && (
          <div style={s.detectedRow}>
            <span style={s.detectedLabel}>Detected</span>
            <span style={s.detectedBadge}>{detectedType}</span>
          </div>
        )}
        {/* Re-upload & New buttons */}
        {(onReAnalyze || onNew) && (
          <div style={{display:"flex", gap:6, marginTop:12}}>
            {onReAnalyze && (
              <button style={s.reAnalyzeBtn} onClick={onReAnalyze} title="Re-run the pipeline on this exact image">
                ↻ Re-analyze
              </button>
            )}
            {onNew && (
              <button style={s.newBtn} onClick={onNew}>
                + New image
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════ TOOL CHAIN CARD ════*/
function ToolChainCard({ chain }) {
  return (
    <div style={s.card}>
      <div style={s.cardHeader}>
        <span style={s.cardHeaderLabel}>Tool chain</span>
      </div>
      <div style={s.cardPad}>
        {chain.map((tid, i) => {
          const m = TOOL_META[tid] || {};
          return (
            <div key={i}>
              <div style={s.chainRow}>
                <span style={{...s.chainDot, background: m.dot}}/>
                <div>
                  <div style={s.chainName}>{m.label}</div>
                  <div style={s.chainTech}>{m.tech}</div>
                </div>
              </div>
              {i < chain.length-1 && <div style={s.chainLine}/>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ═════════════════════════════════════════════════════════ PIPELINE CARD ════*/
function PipelineCard({ steps, phase }) {
  return (
    <div style={s.card}>
      <div style={s.cardHeader}>
        <span style={s.cardHeaderLabel}>{phase==="done" ? "Pipeline complete" : "Running pipeline…"}</span>
        <span style={s.cardHeaderRight}>{phase==="done" ? `${steps.length} tools` : "OCR · Vision · LLM"}</span>
      </div>
      <div style={s.cardPad}>
        {steps.length === 0 && <p style={s.waitText}>Waiting for pipeline to start…</p>}
        {steps.map((step, i) => {
          const tid  = step.tool || step.agent || "system";
          const m    = TOOL_META[tid] || TOOL_META.system;
          const done = step.status === "done";
          const err  = step.status === "error";
          const run  = step.status === "running";
          return (
            <div key={i} style={{ ...s.stepRow, animationDelay:`${i*30}ms` }}>
              <div style={{
                ...s.stepDot,
                background: done ? m.dot : err ? "#fecaca" : run ? "#fde68a" : "#f1f5f9",
                borderColor: done ? m.dot : err ? "#fca5a5" : run ? "#fcd34d" : "#e2e8f0",
              }}>
                {done && <span style={{color:"#fff",fontSize:9,fontWeight:700}}>✓</span>}
                {err  && <span style={{color:"#dc2626",fontSize:9}}>✗</span>}
                {run  && <span style={{color:"#b45309",fontSize:9,display:"inline-block",animation:"spin 1s linear infinite"}}>◌</span>}
                {!done&&!err&&!run && <span style={{color:"#cbd5e1",fontSize:9}}>○</span>}
              </div>
              <div style={s.stepBody}>
                <div style={s.stepHead}>
                  <span style={{...s.stepName, color: done ? "#111827" : "#6b7280"}}>{m.label}</span>
                  <span style={s.stepTech}>{m.tech}</span>
                </div>
                <p style={s.stepMsg}>{step.message}</p>
                {step.output_preview && Object.keys(step.output_preview).length > 0 && (
                  <div style={s.previewRow}>
                    {Object.entries(step.output_preview).slice(0,3).map(([k,v]) => (
                      <span key={k} style={s.previewChip}>
                        <span style={{color:"#94a3b8"}}>{k}:</span> {String(v).slice(0,36)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════════ RESULT CARD ═════*/
function ResultCard({ result, tab, setTab }) {
  const { metadata, structured_data, ocr_text, llm_insights, validations } = result;
  const conf = metadata?.confidence;
  const cStyle = {
    high:  { color:"#15803d", bg:"#f0fdf4", border:"#bbf7d0" },
    medium:{ color:"#b45309", bg:"#fffbeb", border:"#fde68a" },
    low:   { color:"#dc2626", bg:"#fef2f2", border:"#fecaca" },
  }[conf] || { color:"#64748b", bg:"#f8fafc", border:"#e2e8f0" };

  const TABS = [
    { id:"insights", label:"LLM Insights"   },
    { id:"data",     label:"Structured Data"},
    { id:"ocr",      label:"OCR Text"       },
    { id:"checks",   label:"Validation"     },
    { id:"json",     label:"Raw JSON"       },
  ];

  const download = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:"application/json"}));
    a.download = `analysis_${metadata?.session_id?.slice(0,8)}.json`;
    a.click();
  };

  return (
    <div style={s.card}>
      <div style={s.resultHeader}>
        <div>
          <p style={s.resultTitle}>Extraction complete</p>
          <p style={s.resultMeta}>
            {metadata?.image_type} · {new Date(metadata?.analyzed_at).toLocaleTimeString()}
            {" · "}session&nbsp;{metadata?.session_id?.slice(0,8)}
          </p>
        </div>
        <div style={{display:"flex",gap:8,alignItems:"center"}}>
          <span style={{...s.confBadge,color:cStyle.color,background:cStyle.bg,borderColor:cStyle.border}}>
            {conf} confidence
          </span>
          <button style={s.dlBtn} onClick={download}>↓ JSON</button>
        </div>
      </div>

      <div style={s.tabBar}>
        {TABS.map(t => (
          <button key={t.id} style={{...s.tabBtn, ...(tab===t.id ? s.tabActive : {})}} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>

      <div style={s.tabContent}>
        {tab==="insights" && (
          <div style={{display:"flex",flexDirection:"column",gap:20}}>
            {llm_insights?.summary && (
              <div>
                <p style={s.sectionLabel}>Executive summary</p>
                <p style={s.summaryText}>{llm_insights.summary}</p>
              </div>
            )}
            {llm_insights?.image_caption && (
              <div>
                <p style={s.sectionLabel}>Image caption · BLIP</p>
                <p style={s.captionText}>{llm_insights.image_caption}</p>
              </div>
            )}
            {llm_insights?.insights?.length > 0 && (
              <div>
                <p style={s.sectionLabel}>Contextual insights · Mistral-7B</p>
                <div style={{display:"flex",flexDirection:"column",gap:8,marginTop:8}}>
                  {llm_insights.insights.map((ins,i) => (
                    <div key={i} style={s.insightRow}>
                      <span style={s.insightNum}>{i+1}</span>
                      <span style={s.insightText}>{ins}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {llm_insights?.enrichments?.length > 0 && (
              <div>
                <p style={s.sectionLabel}>LLM enrichments</p>
                {llm_insights.enrichments.map((e,i) => (
                  <div key={i} style={s.enrichRow}>
                    <span style={{
                      ...s.enrichType,
                      color: e.type==="inferred" ? ACCENT : e.type==="correction" ? "#b45309" : "#15803d",
                      borderColor: e.type==="inferred" ? A_LIGHT : e.type==="correction" ? "#fde68a" : "#bbf7d0",
                      background: e.type==="inferred" ? A_BG : e.type==="correction" ? "#fffbeb" : "#f0fdf4",
                    }}>{e.type}</span>
                    <span style={s.enrichText}>
                      <strong style={{color:"#1c1c1e"}}>{e.field}</strong>
                      {e.value!==undefined ? ` → ${e.value}` : ""}
                      {e.reasoning ? <span style={{color:"#9ca3af"}}> · {e.reasoning}</span> : null}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {tab==="data" && (
          <div>
            <p style={s.noteBar}><code>structured_data</code> — type-specific schema, ready for downstream integration</p>
            <table style={s.dataTable}>
              <tbody>
                {Object.entries(structured_data||{}).map(([k,v]) => (
                  <tr key={k}>
                    <td style={s.dataKey}>{k.replace(/_/g," ")}</td>
                    <td style={s.dataVal}>{String(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab==="ocr" && (
          <div>
            <p style={s.noteBar}>Raw text from <code>TrOCR (microsoft/trocr-base-printed)</code></p>
            {ocr_text ? <pre style={s.ocrBlock}>{ocr_text}</pre>
              : <p style={s.emptyNote}>No OCR text extracted — image may be non-textual.</p>}
          </div>
        )}

        {tab==="checks" && (
          <div style={{display:"flex",flexDirection:"column",gap:8}}>
            {!(validations||[]).length && <p style={s.emptyNote}>No validation checks recorded.</p>}
            {(validations||[]).map((v,i) => (
              <div key={i} style={{...s.valRow, borderLeftColor: v.status==="pass" ? "#15803d" : "#b45309"}}>
                <span style={{fontSize:11,fontWeight:600,color:v.status==="pass"?"#15803d":"#b45309"}}>
                  {v.status==="pass" ? "PASS" : "WARN"}
                </span>
                <span style={{color:"#64748b",fontSize:12,marginLeft:10}}>{v.rule}</span>
                <p style={{color:"#9ca3af",fontSize:12,marginTop:3}}>{v.message}</p>
              </div>
            ))}
          </div>
        )}

        {tab==="json" && (
          <div>
            <p style={s.noteBar}><code>schema_version: "1.0"</code> — full output for downstream consumption</p>
            <pre style={s.jsonBlock}>{JSON.stringify(result,null,2)}</pre>
          </div>
        )}
      </div>

      <div style={s.provenanceRow}>
        <span style={s.provLabel}>Powered by</span>
        {Object.values(metadata?.model_provenance||{}).map((v,i) => (
          <span key={i} style={s.provChip}>{v.split("(")[0].trim()}</span>
        ))}
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════ CHAT CARD ══
   LLM chat grounded on the current extraction result.
   Uses Anthropic /v1/messages API with the full result JSON as system context.
═══════════════════════════════════════════════════════════════════════════ */
function ChatCard({ messages, input, loading, onInput, onSend, chatEndRef }) {
  function handleKey(e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); onSend(); }
  }

  // Simple markdown-ish renderer for **bold** and line breaks
  function renderText(text) {
    const parts = text.split(/(\*\*[^*]+\*\*)/g);
    return parts.map((p, i) =>
      p.startsWith("**") && p.endsWith("**")
        ? <strong key={i}>{p.slice(2,-2)}</strong>
        : p
    );
  }

  return (
    <div style={s.card}>
      <div style={s.cardHeader}>
        <span style={s.cardHeaderLabel}>Ask about this document</span>
        <span style={s.cardHeaderRight}>Claude · grounded on extraction result</span>
      </div>

      {/* Message list */}
      <div style={s.chatMsgList}>
        {messages.map((m, i) => (
          <div key={i} style={{
            ...s.chatMsg,
            ...(m.role === "user" ? s.chatMsgUser : s.chatMsgAssistant),
          }}>
            <span style={{
              ...s.chatRole,
              color: m.role === "user" ? ACCENT : "#64748b",
            }}>
              {m.role === "user" ? "You" : "Assistant"}
            </span>
            <p style={s.chatText}>{renderText(m.text)}</p>
          </div>
        ))}
        {loading && (
          <div style={{...s.chatMsg, ...s.chatMsgAssistant}}>
            <span style={{...s.chatRole, color:"#64748b"}}>Assistant</span>
            <p style={{...s.chatText, color:"#9ca3af"}}>
              <span style={{animation:"spin 1s linear infinite", display:"inline-block", marginRight:6}}>◌</span>
              Thinking…
            </p>
          </div>
        )}
        <div ref={chatEndRef}/>
      </div>

      {/* Suggested questions */}
      {messages.length <= 1 && (
        <div style={s.suggestRow}>
          {[
            "What is the total amount?",
            "Summarize this document",
            "Are there any validation issues?",
            "What date is on this?",
          ].map(q => (
            <button key={q} style={s.suggestChip} onClick={() => { onInput(q); setTimeout(onSend, 50); }}>
              {q}
            </button>
          ))}
        </div>
      )}

      {/* Input row */}
      <div style={s.chatInputRow}>
        <textarea
          style={s.chatInput}
          rows={2}
          placeholder="Ask a question about this document… (Enter to send, Shift+Enter for newline)"
          value={input}
          onChange={e => onInput(e.target.value)}
          onKeyDown={handleKey}
          disabled={loading}
        />
        <button
          style={{...s.chatSendBtn, opacity: loading || !input.trim() ? 0.4 : 1}}
          onClick={onSend}
          disabled={loading || !input.trim()}
        >
          Send
        </button>
      </div>
    </div>
  );
}

/* ══════════════════════════════════════════════════════════════ FOOTER ══════*/
function FooterArch() {
  const nodes = [
    {label:"React UI",   sub:"SSE stream"   },
    {label:"FastAPI",    sub:"REST / async"  },
    {label:"Coordinator",sub:"CLIP routing" },
    {label:"TrOCR",      sub:"OCR"          },
    {label:"BLIP-2",     sub:"Vision QA"    },
    {label:"Redis",      sub:"State cache"  },
    {label:"Mistral-7B", sub:"LLM reason"   },
    {label:"JSON",       sub:"schema v1.0"  },
  ];
  return (
    <footer style={s.footer}>
      <div style={s.footerInner}>
        <span style={s.footerLabel}>Architecture</span>
        <div style={s.archRow}>
          {nodes.map((n,i) => (
            <div key={i} style={{display:"flex",alignItems:"center"}}>
              {i>0 && <span style={s.archArrow}>→</span>}
              <div style={s.archNode}>
                <span style={s.archNodeName}>{n.label}</span>
                <span style={s.archNodeSub}>{n.sub}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </footer>
  );
}

/* ═══════════════════════════════════════════════════════ STYLE TOKENS ════════*/
const s = {
  root:    { minHeight:"100vh", background:"#f5f4f2", color:"#1c1c1e", display:"flex", flexDirection:"column" },
  appBody: { display:"flex", flex:1, overflow:"hidden" },
  main:    { flex:1, maxWidth:1100, margin:"0 auto", width:"100%", padding:"28px 24px 56px", overflow:"auto" },
  layout:  { display:"grid", gridTemplateColumns:"260px 1fr", gap:20, alignItems:"start" },
  sidebar: { display:"flex", flexDirection:"column", gap:14 },
  contentCol: { display:"flex", flexDirection:"column", gap:14 },

  /* History sidebar */
  histSidebar: { background:"#fff", borderRight:"1px solid #e4e6ea", display:"flex", flexDirection:"column", transition:"width .2s", minWidth:40, overflow:"hidden", flexShrink:0 },
  histToggle:  { background:"transparent", border:"none", padding:"14px 10px", fontSize:14, color:"#9ca3af", display:"flex", alignItems:"center", justifyContent:"center", position:"relative", flexShrink:0, borderBottom:"1px solid #f1f5f9" },
  histBadge:   { position:"absolute", top:8, right:6, background:ACCENT, color:"#fff", fontSize:9, fontWeight:700, borderRadius:8, padding:"1px 5px" },
  histHeader:  { padding:"12px 14px 8px", display:"flex", justifyContent:"space-between", alignItems:"baseline", flexShrink:0 },
  histTitle:   { fontSize:12, fontWeight:600, color:"#374151" },
  histCount:   { fontSize:11, color:"#9ca3af" },
  histEmpty:   { fontSize:12, color:"#9ca3af", padding:"10px 14px", lineHeight:1.5 },
  histList:    { overflowY:"auto", flex:1 },
  histItem:    { display:"flex", alignItems:"center", gap:8, padding:"8px 14px", background:"transparent", border:"none", borderBottom:"1px solid #f9fafb", width:"100%", textAlign:"left", cursor:"pointer" },
  histItemActive:{ background: A_BG },
  histThumb:   { width:32, height:32, objectFit:"cover", borderRadius:3, border:"1px solid #e4e6ea", flexShrink:0 },
  histItemBody:{ flex:1, overflow:"hidden" },
  histItemName:{ fontSize:11, fontWeight:500, color:"#374151", overflow:"hidden", textOverflow:"ellipsis", whiteSpace:"nowrap" },
  histItemMeta:{ fontSize:10, color:"#9ca3af" },

  /* Topbar */
  topbar:      { background:"#fff", borderBottom:"1px solid #e4e6ea", height:52, display:"flex", alignItems:"center", padding:"0 24px", flexShrink:0 },
  topbarInner: { maxWidth:1280, margin:"0 auto", width:"100%", display:"flex", alignItems:"center", justifyContent:"space-between" },
  brand:       { display:"flex", alignItems:"center", gap:10 },
  brandName:   { fontSize:14, fontWeight:600, color:"#111827", fontFamily:"'Geist Mono','Fira Code',monospace", letterSpacing:"-0.01em" },
  brandSlash:  { color:"#d1d5db", margin:"0 2px" },
  brandSub:    { fontSize:12, color:"#9ca3af" },
  tagRow:      { display:"flex", gap:6, flexWrap:"wrap" },
  tag:         { fontSize:11, color:"#64748b", border:"1px solid #e2e8f0", padding:"2px 8px", borderRadius:4, background:"#f8fafc", fontFamily:"'Geist Mono',monospace" },

  /* REST bar */
  restBar:    { background:"#fff", borderBottom:"1px solid #f1f5f9", height:36, display:"flex", alignItems:"center", padding:"0 24px", flexShrink:0 },
  restInner:  { maxWidth:1280, margin:"0 auto", width:"100%", display:"flex", alignItems:"center" },
  restLabel:  { fontSize:10, fontWeight:700, color:"#d1d5db", textTransform:"uppercase", letterSpacing:"0.1em", marginRight:14, fontFamily:"'Geist Mono',monospace" },
  restItem:   { display:"inline-flex", alignItems:"center" },
  restSep:    { color:"#e2e8f0", margin:"0 6px" },
  restStep:   { fontSize:11, color:"#cbd5e1", padding:"2px 6px", borderRadius:3, fontFamily:"'Geist Mono',monospace" },
  restDone:   { color:"#15803d", background:"#f0fdf4" },
  restCurrent:{ color:"#b45309", background:"#fffbeb", animation:"pulse 1.4s ease infinite" },

  /* Cards */
  card:           { background:"#fff", border:"1px solid #e4e6ea", borderRadius:6, overflow:"hidden" },
  cardHeader:     { padding:"11px 16px", borderBottom:"1px solid #f1f5f9", display:"flex", justifyContent:"space-between", alignItems:"center" },
  cardHeaderLabel:{ fontSize:12, fontWeight:600, color:"#374151" },
  cardHeaderRight:{ fontSize:11, color:"#9ca3af" },
  cardPad:        { padding:"14px 16px" },

  /* Drop zone */
  dropZone:    { background:"#fff", border:"2px dashed #e2e8f0", borderRadius:6, padding:"56px 40px 40px", textAlign:"center", cursor:"pointer", transition:"all .15s" },
  dropActive:  { borderColor: ACCENT, background: A_BG },
  uploadIconBox:{ width:48, height:48, background:"#f8fafc", border:"1px solid #e2e8f0", borderRadius:8, display:"flex", alignItems:"center", justifyContent:"center", margin:"0 auto 22px" },
  dropH2:      { fontSize:20, fontWeight:600, color:"#111827", marginBottom:8, letterSpacing:"-0.02em" },
  dropP:       { fontSize:14, color:"#6b7280", marginBottom:22, lineHeight:1.6 },
  dropCTARow:  { display:"flex", alignItems:"center", justifyContent:"center", gap:12, marginBottom:8 },
  dropPrimaryBtn:{ background:ACCENT, color:"#fff", padding:"8px 20px", borderRadius:5, fontSize:13, fontWeight:500 },
  dropOrText:  { fontSize:13, color:"#9ca3af" },
  dropHint:    { fontSize:12, color:"#d1d5db", marginBottom:36 },
  capGrid:     { display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:10, maxWidth:580, margin:"0 auto" },
  capCard:     { background:"#fafafa", border:"1px solid #f1f5f9", borderRadius:5, padding:"14px 10px", textAlign:"center", display:"flex", flexDirection:"column", gap:4 },
  capIcon:     { fontSize:15, color:"#94a3b8", marginBottom:3 },
  capLabel:    { fontSize:11, fontWeight:600, color:"#374151" },
  capSub:      { fontSize:10, color:"#9ca3af", lineHeight:1.4 },

  /* Error */
  errorWrap:  { display:"flex", justifyContent:"center", paddingTop:48 },
  errorCard:  { background:"#fff", border:"1px solid #fecaca", borderRadius:6, padding:36, textAlign:"center", maxWidth:400, width:"100%" },
  errorDot:   { width:8, height:8, background:"#dc2626", borderRadius:"50%", margin:"0 auto 16px" },
  errorTitle: { fontSize:15, fontWeight:600, color:"#111827", marginBottom:8 },
  errorMsg:   { fontSize:13, color:"#6b7280", marginBottom:20, lineHeight:1.6 },

  primaryBtn:   { background:ACCENT, color:"#fff", border:"none", padding:"9px 20px", borderRadius:5, fontSize:13, fontWeight:500 },

  /* Image card */
  previewImg:     { width:"100%", display:"block", maxHeight:220, objectFit:"contain", background:"#f8fafc" },
  previewFilename:{ fontSize:11, color:"#9ca3af", marginBottom:6, wordBreak:"break-all", fontFamily:"'Geist Mono',monospace" },
  detectedRow:    { display:"flex", alignItems:"center", gap:8, marginTop:2 },
  detectedLabel:  { fontSize:10, fontWeight:600, color:"#9ca3af", textTransform:"uppercase", letterSpacing:"0.06em" },
  detectedBadge:  { fontSize:12, fontWeight:600, color:ACCENT, background:A_BG, padding:"2px 8px", borderRadius:3, border:`1px solid ${A_LIGHT}` },
  reAnalyzeBtn:   { flex:1, background:A_BG, border:`1px solid ${A_LIGHT}`, color:ACCENT, padding:"7px 10px", borderRadius:4, fontSize:12, fontWeight:500 },
  newBtn:         { flex:1, background:"#f8fafc", border:"1px solid #e2e8f0", color:"#374151", padding:"7px 10px", borderRadius:4, fontSize:12, fontWeight:500 },

  /* Tool chain */
  chainRow:   { display:"flex", alignItems:"center", gap:10, padding:"7px 0" },
  chainDot:   { width:8, height:8, borderRadius:"50%", flexShrink:0 },
  chainName:  { fontSize:12, fontWeight:500, color:"#374151" },
  chainTech:  { fontSize:10, color:"#9ca3af", fontFamily:"'Geist Mono',monospace" },
  chainLine:  { width:1, height:8, background:"#f1f5f9", marginLeft:3 },

  /* Pipeline */
  waitText:    { fontSize:13, color:"#9ca3af", padding:"4px 0" },
  stepRow:     { display:"flex", alignItems:"flex-start", gap:12, padding:"10px 0", borderBottom:"1px solid #f8fafc", animation:"fadeUp .2s ease both" },
  stepDot:     { width:22, height:22, borderRadius:4, border:"1px solid", display:"flex", alignItems:"center", justifyContent:"center", flexShrink:0, marginTop:1 },
  stepBody:    { flex:1 },
  stepHead:    { display:"flex", alignItems:"center", gap:8, marginBottom:3 },
  stepName:    { fontSize:13, fontWeight:500 },
  stepTech:    { fontSize:10, color:"#9ca3af", fontFamily:"'Geist Mono',monospace" },
  stepMsg:     { fontSize:12, color:"#6b7280", lineHeight:1.5 },
  previewRow:  { display:"flex", gap:6, flexWrap:"wrap", marginTop:6 },
  previewChip: { fontSize:10, color:"#64748b", background:"#f8fafc", border:"1px solid #f1f5f9", padding:"2px 6px", borderRadius:3, fontFamily:"'Geist Mono',monospace" },

  /* Result */
  resultHeader:{ padding:"16px 20px", borderBottom:"1px solid #f1f5f9", display:"flex", justifyContent:"space-between", alignItems:"center" },
  resultTitle: { fontSize:14, fontWeight:600, color:"#111827", marginBottom:3 },
  resultMeta:  { fontSize:11, color:"#9ca3af", fontFamily:"'Geist Mono',monospace" },
  confBadge:   { fontSize:11, fontWeight:600, padding:"3px 10px", borderRadius:4, border:"1px solid" },
  dlBtn:       { fontSize:12, fontWeight:500, color:ACCENT, background:A_BG, border:`1px solid ${A_LIGHT}`, padding:"5px 12px", borderRadius:4 },
  tabBar:      { display:"flex", borderBottom:"1px solid #f1f5f9", overflowX:"auto" },
  tabBtn:      { background:"transparent", border:"none", borderBottom:"2px solid transparent", color:"#9ca3af", padding:"10px 18px", fontSize:13, fontWeight:500, whiteSpace:"nowrap" },
  tabActive:   { color:"#111827", borderBottomColor:"#111827" },
  tabContent:  { padding:"20px", maxHeight:400, overflowY:"auto" },
  sectionLabel:{ fontSize:10, fontWeight:700, color:"#9ca3af", textTransform:"uppercase", letterSpacing:"0.1em", marginBottom:10 },
  noteBar:     { fontSize:11, color:"#9ca3af", background:"#f8fafc", border:"1px solid #f1f5f9", padding:"6px 10px", borderRadius:4, marginBottom:14, fontFamily:"'Geist Mono',monospace" },
  summaryText: { fontSize:14, lineHeight:1.85, color:"#374151" },
  captionText: { fontSize:13, color:"#6b7280", fontStyle:"italic", lineHeight:1.7 },
  insightRow:  { display:"flex", gap:12, alignItems:"flex-start" },
  insightNum:  { fontSize:12, fontWeight:700, color:ACCENT, width:18, flexShrink:0, paddingTop:1 },
  insightText: { fontSize:13, color:"#374151", lineHeight:1.65 },
  enrichRow:   { display:"flex", alignItems:"center", gap:10, marginBottom:8 },
  enrichType:  { fontSize:10, fontWeight:700, padding:"2px 7px", borderRadius:3, border:"1px solid", textTransform:"uppercase", letterSpacing:"0.05em" },
  enrichText:  { fontSize:13, color:"#6b7280" },
  dataTable:   { width:"100%", borderCollapse:"collapse" },
  dataKey:     { fontSize:12, color:"#6b7280", padding:"10px 16px 10px 0", width:"40%", borderBottom:"1px solid #f1f5f9", fontWeight:500, textTransform:"capitalize" },
  dataVal:     { fontSize:13, color:"#111827", padding:"10px 0", borderBottom:"1px solid #f1f5f9", fontFamily:"'Geist Mono',monospace" },
  ocrBlock:    { fontSize:12, color:"#374151", background:"#f8fafc", border:"1px solid #e2e8f0", padding:16, borderRadius:4, whiteSpace:"pre-wrap", lineHeight:1.7, overflowX:"auto" },
  jsonBlock:   { fontSize:11, color:"#15803d", background:"#f0fdf4", border:"1px solid #bbf7d0", padding:16, borderRadius:4, whiteSpace:"pre-wrap", lineHeight:1.6, overflowX:"auto" },
  emptyNote:   { fontSize:13, color:"#9ca3af" },
  valRow:      { borderLeft:"3px solid", padding:"10px 14px", background:"#fafafa", borderRadius:"0 4px 4px 0" },
  provenanceRow:{ padding:"10px 20px", borderTop:"1px solid #f1f5f9", display:"flex", flexWrap:"wrap", gap:6, alignItems:"center", background:"#fafafa" },
  provLabel:    { fontSize:10, color:"#d1d5db", fontWeight:700, textTransform:"uppercase", letterSpacing:"0.06em", marginRight:4 },
  provChip:     { fontSize:10, color:"#9ca3af", background:"#f1f5f9", border:"1px solid #e2e8f0", padding:"2px 7px", borderRadius:3, fontFamily:"'Geist Mono',monospace" },

  /* Chat */
  chatMsgList: { padding:"14px 16px", display:"flex", flexDirection:"column", gap:12, maxHeight:320, overflowY:"auto", background:"#fafafa", borderBottom:"1px solid #f1f5f9" },
  chatMsg:     { display:"flex", flexDirection:"column", gap:4, animation:"msgIn .15s ease both" },
  chatMsgUser: { alignItems:"flex-end" },
  chatMsgAssistant: { alignItems:"flex-start" },
  chatRole:    { fontSize:10, fontWeight:700, textTransform:"uppercase", letterSpacing:"0.06em" },
  chatText:    { fontSize:13, lineHeight:1.65, color:"#374151", background:"#fff", border:"1px solid #e4e6ea", padding:"8px 12px", borderRadius:6, maxWidth:"85%" },
  suggestRow:  { padding:"10px 16px", display:"flex", gap:6, flexWrap:"wrap", borderBottom:"1px solid #f1f5f9" },
  suggestChip: { fontSize:11, color:"#64748b", background:"#f8fafc", border:"1px solid #e2e8f0", padding:"4px 10px", borderRadius:4 },
  chatInputRow:{ padding:"12px 16px", display:"flex", gap:8, alignItems:"flex-end" },
  chatInput:   { flex:1, fontSize:13, color:"#1c1c1e", background:"#f8fafc", border:"1px solid #e2e8f0", borderRadius:5, padding:"8px 12px", resize:"none", lineHeight:1.5, outline:"none" },
  chatSendBtn: { background:ACCENT, color:"#fff", border:"none", padding:"8px 16px", borderRadius:5, fontSize:13, fontWeight:500, flexShrink:0, height:36 },

  /* Footer */
  footer:       { borderTop:"1px solid #e4e6ea", background:"#fff", padding:"12px 24px", flexShrink:0 },
  footerInner:  { maxWidth:1280, margin:"0 auto", display:"flex", alignItems:"center", gap:16, flexWrap:"wrap" },
  footerLabel:  { fontSize:10, fontWeight:700, color:"#d1d5db", textTransform:"uppercase", letterSpacing:"0.1em", flexShrink:0 },
  archRow:      { display:"flex", alignItems:"center", flexWrap:"wrap" },
  archArrow:    { color:"#e2e8f0", margin:"0 4px", fontSize:12 },
  archNode:     { display:"flex", flexDirection:"column", alignItems:"center", padding:"4px 10px", border:"1px solid #f1f5f9", borderRadius:4, background:"#fafafa", minWidth:70 },
  archNodeName: { fontSize:10, fontWeight:600, color:"#374151" },
  archNodeSub:  { fontSize:9, color:"#9ca3af" },
};