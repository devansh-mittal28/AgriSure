"use client";

import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
    MapPin, Sprout, Tractor, Calendar, AlertTriangle, TrendingDown,
    CloudRain, ShieldCheck, Activity, ChevronRight, Zap,
} from "lucide-react";
import { cn } from "@/lib/utils";

// ---------------------------------------------------------------------------
// Types – mirrors the Python API response schema
// ---------------------------------------------------------------------------
type Step = "idle" | "analyzing" | "reveal";

interface LocalContext {
    mean_yield: number | null;
    yield_std_dev: number | null;
    climate_volatility_index: number | null;
    historical_loss_ratio: number | null;
}

interface RiskSignal {
    severe_loss_probability: number;
    risk_score: number;
    predicted_yield_anomaly_ratio: number;
    damage_probability: number;
}

interface FinancialOptimization {
    recommended_coverage_level: number;
    expected_roi: number;
    worst_case_estimate: number;
}

interface ApiMeta {
    zip_code: string;
    county: string;
    crop_type: string;
    target_season: string;
    target_year: number;
    reference_year_used: number | null;
    model_sigma: number;
    notes: string[];
}

interface PredictResponse {
    local_context: LocalContext;
    risk_signal: RiskSignal;
    financial_optimization: FinancialOptimization;
    meta: ApiMeta;
}

const SUPPORTED_ZIP_CODES = new Set([
    "53703", "53704", "53705", "53706", "53711", "53713", "53715",
    "53562", "53593", "53597", "53590", "53527", "53532", "53558", "53589", "53575",
    "53538", "53549", "53038", "53551", "53594", "53190", "53094",
    "53910", "53934", "53952", "54457",
]);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function fmt(n: number | null | undefined, decimals = 2): string {
    if (n == null) return "N/A";
    return Number(n).toLocaleString("en-US", { maximumFractionDigits: decimals, minimumFractionDigits: 0 });
}

function fmtCurrency(n: number): string {
    const abs = Math.abs(n);
    const sign = n < 0 ? "-" : "+";
    return `${sign}$${abs.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
}

function fmtPct(n: number | null | undefined, decimals = 1): string {
    if (n == null) return "N/A";
    return `${(n * 100).toFixed(decimals)}%`;
}

function getRiskLabel(prob: number): { label: string; className: string } {
    if (prob < 0.1) return { label: "Low", className: "text-emerald-400" };
    if (prob < 0.25) return { label: "Moderate", className: "text-amber-400" };
    return { label: "High", className: "text-rose-400" };
}

// ---------------------------------------------------------------------------
// Main Component
// ---------------------------------------------------------------------------
export default function SeasonDecisionStudio() {
    const [step, setStep] = useState<Step>("idle");
    const [analyzingProgress, setAnalyzingProgress] = useState(0);
    const [apiData, setApiData] = useState<PredictResponse | null>(null);
    const [apiError, setApiError] = useState<string | null>(null);

    // Form state
    const [zip, setZip] = useState("");
    const [crop, setCrop] = useState("Corn");
    const [acreage, setAcreage] = useState("");
    const [season, setSeason] = useState("Spring 2026");

    const getFriendlyApiError = (message: string): string => {
        const msg = message.toLowerCase();

        if (msg.includes("not a valid 5-digit zip")) {
            return "Please enter a valid 5-digit ZIP code (numbers only).";
        }
        if (msg.includes("not mapped") || msg.includes("3-county demo map")) {
            return "We're coming soon to that location. Please try another ZIP in our current service area.";
        }
        if (msg.includes("unsupported crop_type")) {
            return "That crop isn't supported yet. Please choose Corn, Soybean, or Wheat.";
        }
        return "We couldn't process this request right now. Please review your inputs and try again.";
    };

    const validateInputs = (): string | null => {
        const cleanedZip = zip.trim();
        if (!/^\d{5}$/.test(cleanedZip)) {
            return "Please enter a valid 5-digit ZIP code (numbers only).";
        }

        if (!SUPPORTED_ZIP_CODES.has(cleanedZip)) {
            return "We're coming soon to that location. Please try another ZIP in our current service area.";
        }

        const parsedAcreage = parseFloat(acreage);
        if (!Number.isFinite(parsedAcreage) || parsedAcreage <= 0) {
            return "Please enter a valid acreage greater than 0.";
        }

        if (parsedAcreage > 100000) {
            return "That acreage seems unusually high. Please double-check and try again.";
        }

        if (!/20\d{2}/.test(season)) {
            return "Please choose a valid target season.";
        }

        return null;
    };

    const startAnalysis = async () => {
        const validationError = validateInputs();
        if (validationError) {
            setApiError(validationError);
            setApiData(null);
            setStep("idle");
            return;
        }

        setApiError(null);
        setApiData(null);
        setStep("analyzing");
        setAnalyzingProgress(0);

        // Animate progress steps while fetching in parallel
        const progressTimer1 = setTimeout(() => setAnalyzingProgress(1), 1000);
        const progressTimer2 = setTimeout(() => setAnalyzingProgress(2), 2500);
        const progressTimer3 = setTimeout(() => setAnalyzingProgress(3), 4000);

        // Minimum cinematic delay + real fetch race
        const minDelay = new Promise<void>((r) => setTimeout(r, 5000));

        const fetchPromise = fetch("http://localhost:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                zip_code: zip.trim(),
                crop_type: crop.toLowerCase(),
                acreage: parseFloat(acreage) || 120,
                target_season: season,
            }),
        }).then(async (res) => {
            if (!res.ok) {
                const err = await res.json().catch(() => ({ detail: "Unknown error" }));
                throw new Error(err.detail ?? `HTTP ${res.status}`);
            }
            return res.json() as Promise<PredictResponse>;
        });

        try {
            // Wait for BOTH the minimum animation AND the API — whichever finishes last
            const [data] = await Promise.all([fetchPromise, minDelay]);
            setApiData(data);
            setStep("reveal");
        } catch (e: unknown) {
            const msg = e instanceof Error ? e.message : String(e);
            clearTimeout(progressTimer1);
            clearTimeout(progressTimer2);
            clearTimeout(progressTimer3);
            setApiError(getFriendlyApiError(msg));
            setStep("idle");
        }
    };

    return (
        <div className="min-h-screen bg-black text-slate-100 font-sans selection:bg-emerald-500/30 overflow-x-hidden relative flex flex-col items-center">
            {/* Atmospheric glows */}
            <div className="fixed top-[-20%] left-[-10%] w-[50vw] h-[50vw] bg-emerald-900/10 rounded-full blur-[150px] pointer-events-none" />
            <div className="fixed bottom-[-20%] right-[-10%] w-[40vw] h-[40vw] bg-indigo-900/10 rounded-full blur-[120px] pointer-events-none" />

            <NavBar step={step} onReset={() => setStep("idle")} />

            <div className="w-full flex-1 flex flex-col pt-24 pb-12 px-4 sm:px-6 md:px-12 z-10">
                <AnimatePresence mode="wait">
                    {step === "idle" && (
                        <LaunchPanel
                            key="launch"
                            onStart={startAnalysis}
                            apiError={apiError}
                            zip={zip} setZip={setZip}
                            crop={crop} setCrop={setCrop}
                            acreage={acreage} setAcreage={setAcreage}
                            season={season} setSeason={setSeason}
                        />
                    )}
                    {step === "analyzing" && (
                        <AnalysisOverlay key="analysis" progress={analyzingProgress} />
                    )}
                    {step === "reveal" && apiData && (
                        <DecisionReveal key="reveal" data={apiData} onReset={() => setStep("idle")} />
                    )}
                </AnimatePresence>
            </div>
        </div>
    );
}

// ---------------------------------------------------------------------------
// NavBar
// ---------------------------------------------------------------------------
function NavBar({ step, onReset }: { step: Step; onReset: () => void }) {
    return (
        <motion.nav
            initial={{ opacity: 0, y: -20 }} animate={{ opacity: 1, y: 0 }}
            className="fixed top-0 w-full px-6 md:px-12 py-6 flex justify-between items-center z-50 mix-blend-difference"
        >
            <div className="text-2xl font-bold tracking-tighter cursor-pointer" onClick={onReset}>
                AgriSure<span className="text-emerald-500">.</span>
            </div>
            {step === "reveal" && (
                <button onClick={onReset} className="text-sm font-medium opacity-60 hover:opacity-100 transition-opacity flex items-center gap-2">
                    Start Over <ChevronRight className="w-4 h-4" />
                </button>
            )}
        </motion.nav>
    );
}

// ---------------------------------------------------------------------------
// LaunchPanel
// ---------------------------------------------------------------------------
function LaunchPanel({
    onStart, apiError, zip, setZip, crop, setCrop, acreage, setAcreage, season, setSeason,
}: {
    onStart: () => void; apiError: string | null;
    zip: string; setZip: (v: string) => void;
    crop: string; setCrop: (v: string) => void;
    acreage: string; setAcreage: (v: string) => void;
    season: string; setSeason: (v: string) => void;
}) {
    return (
        <motion.div
            initial={{ opacity: 0, scale: 0.98, filter: "blur(10px)" }}
            animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
            exit={{ opacity: 0, scale: 1.02, filter: "blur(10px)" }}
            transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
            className="max-w-4xl w-full mx-auto mt-12 md:mt-24 flex flex-col items-center"
        >
            <div className="text-center mb-16 space-y-6">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-white/10 bg-white/5 backdrop-blur-md text-xs font-medium uppercase tracking-widest text-emerald-400 mb-4">
                    <Zap className="w-3 h-3" /> Underwriting Intelligence Engine
                </div>
                <h1 className="text-6xl md:text-8xl font-medium tracking-tighter leading-none">
                    Risk &amp; Coverage<br />
                    <span className="text-transparent bg-clip-text bg-gradient-to-r from-emerald-400 to-indigo-500">Unveiled.</span>
                </h1>
                <p className="text-slate-400 text-lg md:text-xl font-light tracking-wide max-w-2xl mx-auto">
                    Input your regional parameters. Our system decodes the local climate volatility to instantly construct your optimal coverage structure.
                </p>
            </div>

            {/* Error banner */}
            {apiError && (
                <div className="w-full mb-6 px-5 py-4 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-200 text-sm">
                    {apiError}
                </div>
            )}

            <div className="w-full bg-[#050505] border border-white/[0.08] rounded-[2.5rem] p-2 shadow-[0_0_100px_rgba(0,0,0,0.5)] relative group">
                <div className="bg-[#0a0a0a] rounded-[2.25rem] p-8 md:p-12 relative overflow-hidden">
                    <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-500/10 blur-[100px] pointer-events-none rounded-full translate-x-1/2 -translate-y-1/2" />

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-x-12 gap-y-10 relative z-10">
                        {/* ZIP */}
                        <div className="space-y-3">
                            <label className="text-xs text-slate-500 uppercase tracking-widest font-semibold flex items-center gap-2">
                                <MapPin className="w-3.5 h-3.5 text-emerald-500" /> Ground Zero (ZIP)
                            </label>
                            <input
                                type="text"
                                placeholder="E.g. 53703"
                                value={zip}
                                onChange={(e) => setZip(e.target.value)}
                                className="w-full bg-transparent border-b border-white/10 px-0 py-3 text-3xl font-light text-white placeholder-white/20 focus:outline-none focus:border-emerald-500 transition-colors font-mono"
                            />
                            <p className="text-xs text-slate-600">Supported: Dane, Jefferson, Adams counties (WI)</p>
                        </div>

                        {/* Acreage */}
                        <div className="space-y-3">
                            <label className="text-xs text-slate-500 uppercase tracking-widest font-semibold flex items-center gap-2">
                                <Tractor className="w-3.5 h-3.5 text-indigo-500" /> Total Scale (Acres)
                            </label>
                            <input
                                type="number"
                                placeholder="E.g. 1500"
                                value={acreage}
                                onChange={(e) => setAcreage(e.target.value)}
                                className="w-full bg-transparent border-b border-white/10 px-0 py-3 text-3xl font-light text-white placeholder-white/20 focus:outline-none focus:border-indigo-500 transition-colors"
                            />
                        </div>

                        {/* Crop */}
                        <div className="space-y-3">
                            <label className="text-xs text-slate-500 uppercase tracking-widest font-semibold flex items-center gap-2">
                                <Sprout className="w-3.5 h-3.5 text-emerald-500" /> Biological Asset
                            </label>
                            <div className="flex gap-2">
                                {["Corn", "Soybean", "Wheat"].map((c) => (
                                    <button
                                        key={c}
                                        onClick={() => setCrop(c)}
                                        className={cn(
                                            "flex-1 py-3 px-4 text-sm font-medium rounded-2xl transition-all border",
                                            crop === c
                                                ? "bg-white text-black border-transparent shadow-[0_0_20px_rgba(255,255,255,0.3)]"
                                                : "bg-white/5 text-slate-400 border-white/10 hover:bg-white/10"
                                        )}
                                    >
                                        {c}
                                    </button>
                                ))}
                            </div>
                        </div>

                        {/* Season */}
                        <div className="space-y-3">
                            <label className="text-xs text-slate-500 uppercase tracking-widest font-semibold flex items-center gap-2">
                                <Calendar className="w-3.5 h-3.5 text-indigo-500" /> Target Horizon
                            </label>
                            <select
                                value={season}
                                onChange={(e) => setSeason(e.target.value)}
                                className="w-full bg-transparent border-b border-white/10 px-0 py-3 text-2xl font-light text-white focus:outline-none focus:border-indigo-500 transition-colors appearance-none cursor-pointer"
                            >
                                <option className="bg-[#0a0a0a]">Spring 2026</option>
                                <option className="bg-[#0a0a0a]">Fall 2026</option>
                                <option className="bg-[#0a0a0a]">Spring 2027</option>
                            </select>
                        </div>
                    </div>

                    <div className="mt-14 flex justify-between items-center relative z-10 border-t border-white/5 pt-8">
                        <div className="text-sm text-slate-500 font-mono hidden md:block">
                            [SYS.RDY] Awaiting execution command
                        </div>
                        <button
                            onClick={onStart}
                            className="w-full md:w-auto group relative inline-flex items-center justify-center px-10 py-5 font-medium text-black transition-all duration-500 bg-white rounded-2xl hover:bg-emerald-400 hover:text-black overflow-hidden"
                        >
                            <span className="relative flex items-center gap-3 z-10 font-bold tracking-wide">
                                INITIATE SCAN
                                <motion.div
                                    className="w-2 h-2 rounded-full bg-black/50"
                                    animate={{ opacity: [1, 0.5, 1] }}
                                    transition={{ duration: 1, repeat: Infinity }}
                                />
                            </span>
                        </button>
                    </div>
                </div>
            </div>
        </motion.div>
    );
}

// ---------------------------------------------------------------------------
// AnalysisOverlay
// ---------------------------------------------------------------------------
function AnalysisOverlay({ progress }: { progress: number }) {
    const steps = [
        "CALIBRATING REGIONAL BASELINE...",
        "COMPUTING CRITICAL LOSS VECTORS...",
        "SYNTHESIZING OPTIMAL STRATEGY...",
    ];

    return (
        <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, scale: 1.1, filter: "blur(20px)" }}
            transition={{ duration: 0.8 }}
            className="absolute inset-0 flex flex-col items-center justify-center z-50 pointer-events-none bg-black"
        >
            <div className="absolute inset-0 opacity-20 bg-[radial-gradient(circle_at_center,rgba(16,185,129,0.3),transparent_60%)]" />

            {/* Scanning reticle */}
            <motion.div
                initial={{ rotate: 0 }} animate={{ rotate: 360 }}
                transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
                className="w-96 h-96 border border-white/5 rounded-full absolute flex items-center justify-center"
            >
                <div className="w-[1px] h-full bg-gradient-to-b from-emerald-500/0 via-emerald-500 to-emerald-500/0 opacity-50 shadow-[0_0_15px_rgba(16,185,129,1)]" />
            </motion.div>

            <div className="relative z-10 flex flex-col items-center gap-12 font-mono">
                <div className="text-emerald-500 animate-pulse text-sm tracking-[0.3em]">PROCESSING</div>

                <div className="text-2xl md:text-4xl text-white font-light tracking-tight text-center min-h-[2.5rem]">
                    <AnimatePresence mode="wait">
                        <motion.div
                            key={progress}
                            initial={{ y: 20, opacity: 0, filter: "blur(10px)" }}
                            animate={{ y: 0, opacity: 1, filter: "blur(0px)" }}
                            exit={{ y: -20, opacity: 0, filter: "blur(10px)" }}
                            transition={{ duration: 0.4 }}
                        >
                            {steps[Math.min(progress, 2)]}
                        </motion.div>
                    </AnimatePresence>
                </div>

                <div className="w-64 h-[1px] bg-white/10 relative overflow-hidden">
                    <motion.div
                        className="absolute top-0 left-0 h-full bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,1)]"
                        initial={{ width: "0%" }}
                        animate={{ width: `${(progress / 3) * 100}%` }}
                        transition={{ ease: "easeInOut", duration: 1.5 }}
                    />
                </div>

                <div className="flex gap-2 text-xs text-slate-600">
                    <span>[LOG]</span>
                    <span>{progress === 0 ? "INIT" : progress === 1 ? "MAPPING" : progress === 2 ? "EVAL" : "DONE"}</span>
                </div>
            </div>
        </motion.div>
    );
}

// ---------------------------------------------------------------------------
// DecisionReveal – fully wired to real API data
// ---------------------------------------------------------------------------
function DecisionReveal({ data, onReset }: { data: PredictResponse; onReset: () => void }) {
    const { local_context: lc, risk_signal: rs, financial_optimization: fo, meta } = data;

    const severePct = rs.severe_loss_probability;
    const riskLabel = getRiskLabel(severePct);

    // Outcome span percentages for visual bar (worst-case vs expected)
    const worstAbs = Math.abs(fo.worst_case_estimate);
    const roiAbs = Math.abs(fo.expected_roi);
    const total = worstAbs + roiAbs || 1;
    const worstPct = Math.round((worstAbs / total) * 100);
    const roiPct = 100 - worstPct;

    // Risk histogram heights (scale to severe-loss probability)
    const p = severePct;
    const barHeights = [0.15, 0.25, p * 0.8, p * 1.2, 1.0, p * 0.9, p * 0.5].map((h) =>
        Math.min(Math.max(h, 0.08), 1.0)
    );

    return (
        <motion.div
            initial={{ opacity: 0, y: 100, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 1.2, ease: [0.16, 1, 0.3, 1] }}
            className="max-w-7xl w-full mx-auto pb-24 mt-4 flex flex-col gap-6"
        >
            {/* County / meta context bar */}
            <motion.div
                initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
                className="flex flex-wrap gap-4 items-center text-xs font-mono text-slate-500"
            >
                <span className="text-emerald-500">[{meta.county} County, WI]</span>
                <span>ZIP {meta.zip_code}</span>
                <span>//</span>
                <span className="capitalize">{meta.crop_type}</span>
                <span>//</span>
                <span>{meta.target_season}</span>
                <span>//</span>
                <span>Ref Year {meta.reference_year_used ?? "N/A"}</span>
            </motion.div>

            {/* ── Bento Grid ── */}
            <div className="grid grid-cols-1 md:grid-cols-12 gap-6 auto-rows-auto">

                {/* HERO CARD – 8 cols */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3, duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    className="md:col-span-8 bg-[#0a0a0a] rounded-[2rem] border border-white/10 p-10 md:p-14 relative overflow-hidden group"
                >
                    <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/5 to-transparent opacity-0 group-hover:opacity-100 transition-all duration-1000" />

                    <div className="flex flex-col h-full justify-between relative z-10">
                        <div className="flex justify-between items-start mb-12">
                            <div>
                                <span className="text-emerald-500 text-xs font-mono uppercase tracking-[0.2em] mb-2 block">Action Required</span>
                                <h2 className="text-4xl text-white font-medium tracking-tight">Optimal Strategy</h2>
                            </div>
                            <div className="h-12 w-12 rounded-full border border-emerald-500/30 flex items-center justify-center bg-emerald-500/10">
                                <ShieldCheck className="w-5 h-5 text-emerald-400" />
                            </div>
                        </div>

                        <div className="flex flex-col md:flex-row items-end gap-8 justify-between">
                            <div>
                                <span className="text-slate-500 text-sm font-medium mb-1 block">Recommended Coverage</span>
                                <div className="text-8xl md:text-[10rem] font-bold tracking-tighter text-white leading-none drop-shadow-[0_0_40px_rgba(255,255,255,0.2)]">
                                    {fo.recommended_coverage_level}<span className="text-5xl text-emerald-500 ml-2">%</span>
                                </div>
                            </div>

                            <div className="space-y-6 text-right pb-4 border-l border-white/10 pl-8">
                                <div>
                                    <div className="text-sm text-slate-500">Expected Net Profit</div>
                                    <div className={cn("text-3xl font-medium", fo.expected_roi >= 0 ? "text-emerald-400" : "text-rose-400")}>
                                        {fmtCurrency(fo.expected_roi)}
                                    </div>
                                </div>
                                <div>
                                    <div className="text-sm text-slate-500">Worst-Case Downside</div>
                                    <div className="text-xl font-medium text-rose-500">
                                        -${fmt(fo.worst_case_estimate, 0)}
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </motion.div>

                {/* RISK TOWER – 4 cols */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.45, duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    className="md:col-span-4 bg-gradient-to-b from-rose-950/20 to-[#0a0a0a] rounded-[2rem] border border-rose-500/20 p-8 flex flex-col relative overflow-hidden"
                >
                    <div className="flex justify-between items-center mb-10 w-full z-10">
                        <span className="text-rose-400 text-xs font-mono uppercase tracking-[0.2em]">Risk Signal</span>
                        <AlertTriangle className="w-4 h-4 text-rose-500 animate-pulse" />
                    </div>

                    <div className="flex-1 flex flex-col justify-center items-center relative z-10">
                        {/* Animated histogram bars */}
                        <div className="w-full h-48 flex items-end justify-center gap-2 mb-6 pointer-events-none">
                            {barHeights.map((h, i) => (
                                <motion.div
                                    key={i}
                                    initial={{ height: 0 }}
                                    animate={{ height: `${h * 100}%` }}
                                    transition={{ duration: 1, delay: 1.5 + i * 0.1, ease: "easeOut" }}
                                    className={cn("w-6 rounded-t-md", h > 0.7 ? "bg-rose-500 shadow-[0_0_15px_rgba(244,63,94,0.6)]" : "bg-white/10")}
                                />
                            ))}
                        </div>

                        <div className="text-center">
                            <div className={cn("font-bold text-5xl tracking-tighter mb-1", riskLabel.className)}>
                                {fmtPct(severePct)}
                            </div>
                            <div className="text-white text-lg font-medium leading-tight mb-2">Severe Loss Probability</div>
                            <div className={cn("inline-block px-3 py-1 rounded-full text-xs font-bold uppercase tracking-widest border mb-3", riskLabel.className, "bg-white/5 border-current/20")}>
                                {riskLabel.label} Risk
                            </div>
                            <p className="text-slate-400 text-xs leading-relaxed max-w-[200px] mx-auto">
                                Elevated downside anomaly detected relative to 10-year baseline.
                            </p>
                        </div>
                    </div>
                </motion.div>

                {/* REGIONAL INTELLIGENCE – full width */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.6, duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    className="md:col-span-12 rounded-[2rem] border border-white/10 bg-[#0a0a0a] p-10 mt-2"
                >
                    <div className="mb-8">
                        <span className="text-indigo-400 text-xs font-mono uppercase tracking-[0.2em]">Local Context</span>
                        <h3 className="text-2xl text-white font-medium mt-2">Regional Intelligence</h3>
                    </div>

                    <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
                        <IntelligenceCard
                            title="Mean Yield"
                            value={fmt(lc.mean_yield, 1)}
                            unit="bu/ac"
                            sub="10-year prior average"
                            icon={<Activity className="w-4 h-4 text-indigo-400" />}
                        />
                        <IntelligenceCard
                            title="Volatility Index"
                            value={fmt(lc.climate_volatility_index, 3)}
                            unit=""
                            sub="Normalized climate variability"
                            icon={<CloudRain className="w-4 h-4 text-amber-400" />}
                        />
                        <IntelligenceCard
                            title="Yield Std Dev"
                            value={fmt(lc.yield_std_dev, 1)}
                            unit="bu/ac"
                            sub="Expected seasonal deviation"
                            icon={<Activity className="w-4 h-4 text-emerald-400" />}
                        />
                        <IntelligenceCard
                            title="Loss Ratio"
                            value={lc.historical_loss_ratio != null ? lc.historical_loss_ratio.toFixed(3) : "N/A"}
                            unit="×"
                            sub="Historical indem./premium"
                            icon={<TrendingDown className="w-4 h-4 text-rose-400" />}
                        />
                    </div>
                </motion.div>

                {/* OUTCOME SPECTRUM – full width */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.75, duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    className="md:col-span-12 rounded-[2rem] border border-white/10 bg-[#0a0a0a] p-10 mt-2 relative overflow-hidden"
                >
                    <div className="absolute top-0 right-0 w-full h-[1px] bg-gradient-to-r from-transparent via-emerald-500/50 to-transparent" />

                    <div className="mb-12">
                        <span className="text-slate-400 text-xs font-mono uppercase tracking-[0.2em]">Outcome Spectrum</span>
                        <h3 className="text-2xl text-white font-medium mt-2">Financial Bounds</h3>
                    </div>

                    <div className="relative w-full h-24 flex items-center justify-center">
                        {/* Track */}
                        <div className="absolute w-full h-4 bg-white/5 rounded-full overflow-hidden flex shadow-[inset_0_2px_10px_rgba(0,0,0,0.5)]">
                            <motion.div
                                initial={{ width: 0 }} animate={{ width: `${worstPct}%` }}
                                transition={{ delay: 1, duration: 1.5, ease: "circOut" }}
                                className="h-full bg-gradient-to-r from-rose-600 to-rose-400"
                            />
                            <motion.div
                                initial={{ width: 0 }} animate={{ width: `${roiPct}%` }}
                                transition={{ delay: 1, duration: 1.5, ease: "circOut" }}
                                className="h-full bg-gradient-to-r from-emerald-400 to-emerald-600"
                            />
                        </div>

                        {/* Center divider */}
                        <div className="absolute w-[2px] h-12 bg-white/30 z-10" style={{ left: `${worstPct}%` }} />

                        {/* Labels */}
                        <motion.div
                            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 2 }}
                            className="absolute left-0 -top-8 text-rose-400 font-mono text-sm tracking-widest"
                        >
                            [-${fmt(fo.worst_case_estimate, 0)}]
                        </motion.div>
                        <motion.div
                            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 2 }}
                            className="absolute right-0 -top-8 text-emerald-400 font-mono text-sm tracking-widest"
                        >
                            [{fmtCurrency(fo.expected_roi)}]
                        </motion.div>

                        {/* Recommendation badge */}
                        <motion.div
                            initial={{ opacity: 0, scale: 0 }} animate={{ opacity: 1, scale: 1 }}
                            transition={{ delay: 2.2, type: "spring" }}
                            className="absolute bg-white text-black px-4 py-2 rounded-full font-bold text-sm shadow-[0_0_20px_rgba(255,255,255,0.4)] whitespace-nowrap z-20"
                            style={{ left: `${worstPct + 2}%` }}
                        >
                            {fo.recommended_coverage_level}% Optimized
                        </motion.div>
                    </div>
                </motion.div>

            </div>

            {/* Reset */}
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.5 }} className="flex justify-center mt-4">
                <button onClick={onReset} className="text-slate-600 hover:text-white transition-colors text-sm underline underline-offset-4">
                    Run Another Scenario
                </button>
            </motion.div>
        </motion.div>
    );
}

// ---------------------------------------------------------------------------
// IntelligenceCard
// ---------------------------------------------------------------------------
function IntelligenceCard({ title, value, unit, sub, icon }: {
    title: string; value: string; unit: string; sub: string; icon: React.ReactNode;
}) {
    return (
        <div className="bg-white/[0.03] border border-white/[0.05] rounded-2xl p-6 flex flex-col justify-between group hover:bg-white/[0.05] transition-colors">
            <div className="flex justify-between items-start mb-6 w-full">
                <span className="text-slate-400 text-xs font-semibold uppercase tracking-wider block">{title}</span>
                <div className="opacity-50 group-hover:opacity-100 transition-opacity">{icon}</div>
            </div>

            <div className="flex items-baseline gap-1">
                <span className="text-4xl font-semibold text-white tracking-tight">{value}</span>
                {unit && <span className="text-xl text-slate-500 font-light">{unit}</span>}
            </div>

            <div className="mt-4 pt-4 border-t border-white/5 text-xs font-mono text-slate-500">{sub}</div>
        </div>
    );
}
