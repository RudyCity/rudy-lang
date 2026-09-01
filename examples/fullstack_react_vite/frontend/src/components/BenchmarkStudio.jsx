import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Zap, TrendingUp, Cpu, Server, CheckCircle, RefreshCw, BarChart2, ShieldCheck } from 'lucide-react';

export default function BenchmarkStudio() {
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [loading, setLoading] = useState(false);

  const loadBenchmarks = async () => {
    setLoading(true);
    try {
      const res = await api.getNodeJsBenchmarks();
      setBenchmarkData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadBenchmarks();
  }, []);

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-400">
            <Zap className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Rudy vs Node.js v20 Live Performance Matrix</h2>
            <p className="text-xs text-slate-400 mt-0.5">Real-Time Empirical Metrics across Cold Start, RAM Footprint, Throughput, and AI Inference</p>
          </div>
        </div>

        <button
          onClick={loadBenchmarks}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-xs shadow-lg shadow-amber-500/20 transition-all cursor-pointer disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Re-Run Benchmark</span>
        </button>
      </div>

      {/* Benchmark Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {benchmarkData?.benchmarks?.map((b, idx) => (
          <div key={idx} className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-300 uppercase tracking-wider">{b.metric}</span>
              <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 font-mono text-[10px] font-bold">
                {b.ratio}
              </span>
            </div>

            {/* Visual Comparison Bars */}
            <div className="space-y-2 font-mono text-xs">
              <div>
                <div className="flex items-center justify-between text-cyan-400 text-[11px] mb-1">
                  <span className="font-bold flex items-center gap-1">💎 Rudy C11</span>
                  <strong>{b.rudy} {b.unit}</strong>
                </div>
                <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden border border-slate-800">
                  <div
                    className="h-full bg-gradient-to-r from-cyan-500 to-blue-500 rounded-full"
                    style={{
                      width: b.metric.includes('Throughput') || b.metric.includes('Generation')
                        ? '100%'
                        : `${Math.min(100, Math.max(15, (b.rudy / (b.rudy + b.nodejs)) * 100))}%`,
                    }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-slate-400 text-[11px] mb-1">
                  <span className="flex items-center gap-1">🟢 Node.js v20 (V8)</span>
                  <strong>{b.nodejs} {b.unit}</strong>
                </div>
                <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden border border-slate-800">
                  <div
                    className="h-full bg-slate-600 rounded-full"
                    style={{
                      width: b.metric.includes('Throughput') || b.metric.includes('Generation')
                        ? `${Math.max(10, (b.nodejs / b.rudy) * 100)}%`
                        : `${Math.min(100, (b.nodejs / (b.rudy + b.nodejs)) * 100)}%`,
                    }}
                  />
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Strategic Advantage Summary */}
      <div className="bg-slate-900/60 border border-slate-800 p-6 rounded-2xl">
        <h3 className="text-sm font-bold text-white uppercase tracking-wider mb-3 flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          Rudy Structural Advantages over Node.js
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs text-slate-300">
          <div className="p-3 bg-slate-950/60 rounded-xl border border-slate-800/80">
            <strong className="text-white block mb-1">1. Zero-Dependency Binary</strong>
            Tidak memerlukan instalasi ribuan paket `node_modules` untuk Postgres, Redis, Mongo, atau JWT.
          </div>
          <div className="p-3 bg-slate-950/60 rounded-xl border border-slate-800/80">
            <strong className="text-white block mb-1">2. True Multi-Core Actors</strong>
            Actor model bebas lock menghindari pembekuan event loop saat komputasi berat.
          </div>
          <div className="p-3 bg-slate-950/60 rounded-xl border border-slate-800/80">
            <strong className="text-white block mb-1">3. Embedded AI GGUF &amp; VectorDB</strong>
            Inferensi LLM lokal dan semantic search langsung terintegrasi di layer runtime C11.
          </div>
          <div className="p-3 bg-slate-950/60 rounded-xl border border-slate-800/80">
            <strong className="text-white block mb-1">4. Sub-Millisecond Cold Start</strong>
            Siap menangani request dalam waktu &lt;1 ms, ideal untuk Serverless &amp; Edge.
          </div>
        </div>
      </div>
    </div>
  );
}
