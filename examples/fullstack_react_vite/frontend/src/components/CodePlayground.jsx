import React, { useState } from 'react';
import { api } from '../services/api';
import { Play, Code2, Sparkles, Terminal, Copy, Check, Clock, AlertTriangle, CheckCircle } from 'lucide-react';

const CODE_PRESETS = [
  {
    name: '1. Hello & Indentation',
    code: `name = "Rudy Universal Web Platform"
version = "7.47.0"
print("========================================")
print("Welcome to:", name)
print("Engine Version:", version)
print("========================================")

items = ["Fast C11", "React Vite", "WebSockets", "SQLite"]
for i in range(len(items)):
    print(f"[{i+1}] {items[i]}")
`,
  },
  {
    name: '2. Recursive Fibonacci & Memoization',
    code: `def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

print("Calculating Fibonacci sequence:")
for i in range(1, 12):
    print(f"Fib({i}) = {fib(i)}")
`,
  },
  {
    name: '3. Data Structures & Math Module',
    code: `import math

points = [
    {"x": 10, "y": 20},
    {"x": 30, "y": 40},
    {"x": 50, "y": 60}
]

print("Calculating Euclidean Distances:")
for p in points:
    dist = math.sqrt(p["x"] ** 2 + p["y"] ** 2)
    print(f"Point ({p['x']}, {p['y']}) -> Distance: {dist:.2f}")
`,
  },
  {
    name: '4. OOP & Custom Classes',
    code: `class ServerMetric:
    def __init__(self, name, value, unit):
        self.name = name
        self.value = value
        self.unit = unit

    def display(self):
        print(f"Telemetry Metric -> {self.name}: {self.value} {self.unit}")

m1 = ServerMetric("Heap Memory", 142.5, "KB")
m2 = ServerMetric("Active Threads", 16, "Cores")
m3 = ServerMetric("Throughput", 45000, "req/sec")

m1.display()
m2.display()
m3.display()
`,
  },
];

export default function CodePlayground() {
  const [code, setCode] = useState(CODE_PRESETS[0].code);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleRunCode = async () => {
    setLoading(true);
    setResult(null);
    try {
      const res = await api.evalCode(code);
      setResult(res);
    } catch (err) {
      setResult({
        status: 'error',
        message: err.message,
        exit_code: 1,
        elapsed_ms: 0,
      });
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header & Preset Switcher */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div>
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400">
              <Code2 className="w-6 h-6" />
            </div>
            <div>
              <h2 className="text-xl font-bold text-white tracking-tight">Interactive Rudy Code Playground</h2>
              <p className="text-xs text-slate-400 mt-0.5">Live in-browser dynamic execution with STDOUT stream capture</p>
            </div>
          </div>
        </div>

        {/* Presets */}
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs text-slate-500 flex items-center gap-1 font-medium">
            <Sparkles className="w-3.5 h-3.5 text-amber-400" /> Presets:
          </span>
          {CODE_PRESETS.map((preset, idx) => (
            <button
              key={idx}
              onClick={() => setCode(preset.code)}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-300 transition-colors border border-slate-700/50 cursor-pointer"
            >
              {preset.name}
            </button>
          ))}
        </div>
      </div>

      {/* Editor & Output Split Screen */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Code Editor Box */}
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl flex flex-col">
          <div className="flex items-center justify-between px-4 py-3 bg-slate-950 border-b border-slate-800 text-xs font-mono text-slate-400">
            <div className="flex items-center gap-2">
              <div className="flex gap-1.5">
                <div className="w-3 h-3 rounded-full bg-red-500/80" />
                <div className="w-3 h-3 rounded-full bg-yellow-500/80" />
                <div className="w-3 h-3 rounded-full bg-green-500/80" />
              </div>
              <span className="ml-2 text-slate-300 font-semibold">script.rdy</span>
            </div>

            <div className="flex items-center gap-3">
              <button
                onClick={handleCopy}
                className="flex items-center gap-1.5 text-slate-400 hover:text-white transition-colors cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-green-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
          </div>

          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck="false"
            className="w-full flex-1 p-4 bg-slate-950 font-mono text-sm text-cyan-300 focus:outline-none resize-none leading-relaxed min-h-[360px]"
            placeholder="Write Rudy code here..."
          />

          <div className="p-4 bg-slate-900 border-t border-slate-800 flex items-center justify-between">
            <span className="text-xs text-slate-500 font-mono">ANSI C11 JIT / Bytecode VM</span>
            <button
              onClick={handleRunCode}
              disabled={loading}
              className="flex items-center gap-2 px-5 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs shadow-lg shadow-cyan-500/20 transition-all cursor-pointer disabled:opacity-50"
            >
              {loading ? <span className="animate-spin">🌀</span> : <Play className="w-4 h-4 fill-slate-950" />}
              <span>{loading ? 'Interpreting...' : 'Execute Script'}</span>
            </button>
          </div>
        </div>

        {/* Live Output Terminal */}
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl flex flex-col">
          <div className="flex items-center justify-between px-4 py-3 bg-slate-950 border-b border-slate-800 text-xs font-mono text-slate-400">
            <div className="flex items-center gap-2">
              <Terminal className="w-4 h-4 text-emerald-400" />
              <span className="text-slate-300 font-semibold">Live Captured STDOUT Output</span>
            </div>
            {result && (
              <span className="flex items-center gap-1 text-slate-400 font-mono">
                <Clock className="w-3.5 h-3.5 text-cyan-400" />
                {result.elapsed_ms.toFixed(2)} ms
              </span>
            )}
          </div>

          <div className="flex-1 p-4 bg-slate-950 font-mono text-xs overflow-auto min-h-[360px] text-slate-300 leading-relaxed">
            {loading ? (
              <div className="flex items-center gap-2 text-cyan-400 py-4">
                <span className="animate-spin">🌀</span>
                <span>Compiling AST & executing bytecode in isolated VM frame...</span>
              </div>
            ) : result ? (
              <div className="space-y-3">
                <div
                  className={`p-3 rounded-lg border flex items-center justify-between ${
                    result.status === 'success'
                      ? 'bg-emerald-950/20 border-emerald-500/30 text-emerald-300'
                      : 'bg-red-950/20 border-red-500/30 text-red-300'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    {result.status === 'success' ? (
                      <CheckCircle className="w-4 h-4 text-emerald-400" />
                    ) : (
                      <AlertTriangle className="w-4 h-4 text-red-400" />
                    )}
                    <span className="font-semibold">{result.message}</span>
                  </div>
                  <span className="text-[10px] px-2 py-0.5 rounded bg-slate-900 border border-slate-800">
                    Exit Code: {result.exit_code}
                  </span>
                </div>

                {result.output ? (
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase tracking-wider mb-1">Standard Output:</div>
                    <pre className="p-3.5 rounded-lg bg-slate-900/90 border border-slate-800 text-cyan-300 whitespace-pre-wrap font-mono text-xs leading-relaxed">
                      {result.output}
                    </pre>
                  </div>
                ) : (
                  <div className="text-slate-500 italic">No output was printed to stdout.</div>
                )}
              </div>
            ) : (
              <div className="h-full flex flex-col items-center justify-center text-slate-600 py-16 text-center">
                <Terminal className="w-10 h-10 mb-2 opacity-40" />
                <p>Click "Execute Script" to run RudyLang code live.</p>
                <p className="text-[11px] mt-1 text-slate-600">STDOUT prints and return values will stream here in realtime.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
