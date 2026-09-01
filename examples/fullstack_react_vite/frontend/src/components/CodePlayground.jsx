import React, { useState } from 'react';
import { api } from '../services/api';
import { Play, Code2, Sparkles, Terminal, Copy, Check, Clock, AlertTriangle, CheckCircle, RotateCcw } from 'lucide-react';

const CODE_PRESETS = [
  {
    name: '1. Hello & Control Flow',
    code: `name = "Rudy Universal Platform"
version = "7.54.1"
print("========================================")
print("Welcome to:", name)
print("Engine Version:", version)
print("========================================")

items = ["ANSI C11", "React 18 + Vite", "WebSockets", "SQLite"]
for i in range(len(items)):
    print(f"[{i+1}] {items[i]}")
`,
  },
  {
    name: '2. Recursive Fibonacci',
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
    name: '3. Math & Vector Calc',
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
    name: '4. OOP & Telemetry Class',
    code: `class ServerMetric:
    def __init__(self, name, value, unit):
        self.name = name
        self.value = value
        self.unit = unit

    def display(self):
        print(f"Telemetry Metric -> {self.name}: {self.value} {self.unit}")

m1 = ServerMetric("Heap Memory", 150.5, "KB")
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
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-zinc-900/60 border border-zinc-800/80 p-5 rounded-xl">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-zinc-800 text-cyan-400 border border-zinc-700/60">
            <Code2 className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-zinc-100">Interactive Rudy Playground</h2>
            <p className="text-xs text-zinc-400">Live dynamic AST compilation and bytecode execution in isolated VM</p>
          </div>
        </div>

        {/* Presets */}
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="text-xs text-zinc-500 flex items-center gap-1 font-mono font-medium">
            <Sparkles className="w-3 h-3 text-cyan-400" /> Presets:
          </span>
          {CODE_PRESETS.map((preset, idx) => (
            <button
              key={idx}
              onClick={() => setCode(preset.code)}
              className="px-2.5 py-1 rounded-md bg-zinc-900 hover:bg-zinc-800 text-xs font-mono font-medium text-zinc-300 transition-colors border border-zinc-800 hover:border-zinc-700 active:scale-[0.98] cursor-pointer"
            >
              {preset.name}
            </button>
          ))}
        </div>
      </div>

      {/* Editor & Output Split Screen */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Code Editor Box */}
        <div className="bg-zinc-900/70 border border-zinc-800/80 rounded-xl overflow-hidden shadow-lg flex flex-col">
          <div className="flex items-center justify-between px-4 py-2.5 bg-zinc-950 border-b border-zinc-800/80 text-xs font-mono text-zinc-400">
            <div className="flex items-center gap-2">
              <div className="flex gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-zinc-700" />
                <span className="w-2.5 h-2.5 rounded-full bg-zinc-700" />
                <span className="w-2.5 h-2.5 rounded-full bg-zinc-700" />
              </div>
              <span className="ml-1 text-zinc-300 font-semibold">script.rdy</span>
            </div>

            <div className="flex items-center gap-3">
              <button
                onClick={handleCopy}
                className="flex items-center gap-1 text-zinc-400 hover:text-zinc-200 transition-colors cursor-pointer text-xs font-mono"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
          </div>

          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck="false"
            className="w-full flex-1 p-4 bg-zinc-950 font-mono text-xs text-cyan-300 focus:outline-none resize-none leading-relaxed min-h-[380px] selection:bg-cyan-500/30 selection:text-cyan-100"
            placeholder="Write Rudy code here..."
          />

          <div className="p-3 bg-zinc-900 border-t border-zinc-800/80 flex items-center justify-between">
            <span className="text-[11px] text-zinc-500 font-mono">ANSI C11 JIT / Bytecode VM</span>
            <button
              onClick={handleRunCode}
              disabled={loading}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-bold text-xs shadow-sm transition-all cursor-pointer disabled:opacity-50 active:scale-[0.98]"
            >
              {loading ? <span className="animate-spin text-xs">🌀</span> : <Play className="w-3.5 h-3.5 fill-zinc-950" />}
              <span>{loading ? 'Executing...' : 'Run Script'}</span>
            </button>
          </div>
        </div>

        {/* Live Output Terminal */}
        <div className="bg-zinc-900/70 border border-zinc-800/80 rounded-xl overflow-hidden shadow-lg flex flex-col">
          <div className="flex items-center justify-between px-4 py-2.5 bg-zinc-950 border-b border-zinc-800/80 text-xs font-mono text-zinc-400">
            <div className="flex items-center gap-2">
              <Terminal className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-zinc-300 font-semibold">Captured Standard Output (STDOUT)</span>
            </div>
            {result && (
              <span className="flex items-center gap-1 text-cyan-400 font-mono text-[11px]">
                <Clock className="w-3 h-3 text-cyan-400" />
                {result.elapsed_ms.toFixed(2)} ms
              </span>
            )}
          </div>

          <div className="flex-1 p-4 bg-zinc-950 font-mono text-xs overflow-auto min-h-[380px] text-zinc-300 leading-relaxed">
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
                      ? 'bg-zinc-900/80 border-emerald-500/40 text-emerald-300'
                      : 'bg-zinc-900/80 border-rose-500/40 text-rose-300'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    {result.status === 'success' ? (
                      <CheckCircle className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                    )}
                    <span className="font-semibold text-xs">{result.message}</span>
                  </div>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-zinc-950 border border-zinc-800 text-zinc-400">
                    Exit Code: {result.exit_code}
                  </span>
                </div>

                {result.output ? (
                  <div>
                    <div className="text-[10px] text-zinc-500 uppercase tracking-wider mb-1 font-mono">Output Stream:</div>
                    <pre className="p-3.5 rounded-lg bg-zinc-900 border border-zinc-800 text-cyan-300 whitespace-pre-wrap font-mono text-xs leading-relaxed">
                      {result.output}
                    </pre>
                  </div>
                ) : (
                  <div className="text-zinc-500 italic text-xs">No output printed to stdout.</div>
                )}
              </div>
            ) : (
              <div className="h-full flex flex-col items-center justify-center text-zinc-600 py-20 text-center">
                <Terminal className="w-8 h-8 mb-2 opacity-30" />
                <p className="text-xs text-zinc-500">Click "Run Script" to execute RudyLang code.</p>
                <p className="text-[11px] mt-1 text-zinc-600">Standard output and returns stream here in real-time.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
