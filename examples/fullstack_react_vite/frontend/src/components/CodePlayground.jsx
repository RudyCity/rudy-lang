import React, { useState } from 'react';
import { Terminal, Play, RotateCcw, Copy, Check, Sparkles, Clock, Zap } from 'lucide-react';
import { evalRudyCode } from '../services/api';

const SNIPPETS = [
  {
    name: '1. Hello & Control Flow',
    code: `# Basic Syntax & Control Flow in RudyLang
name = "Rudy Developer"
print("Halo dari Rudy runtime:", name)

numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
evens = [x * 2 for x in numbers if x % 2 == 0]
print("Genap kuadrat:", evens)
print("Total sum:", sum(evens))
`,
  },
  {
    name: '2. Recursive Fibonacci & Math',
    code: `import math

def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

print("fib(10) =", fib(10))
print("fib(15) =", fib(15))
print("math.sqrt(256) =", math.sqrt(256))
print("math.pow(2, 8)  =", math.pow(2, 8))
`,
  },
  {
    name: '3. SQLite Database Query',
    code: `import sqlite3

with sqlite3.connect(":memory:") as db:
    db.execute("CREATE TABLE users (id INT, name TEXT, role TEXT)")
    db.execute("INSERT INTO users VALUES (1, 'Alice', 'Engineer')")
    db.execute("INSERT INTO users VALUES (2, 'Bob', 'Designer')")
    db.execute("INSERT INTO users VALUES (3, 'Charlie', 'Architect')")
    
    rows = db.query("SELECT * FROM users")
    for r in rows:
        print("User:", r["name"], "| Role:", r["role"])
`,
  },
  {
    name: '4. JSON & Hashlib Crypto',
    code: `import json
import hashlib

data = {
    "framework": "RudyLang",
    "version": "7.46.0",
    "architecture": "C11 Native",
    "is_production": True
}

json_str = json.dumps(data)
print("Serialized JSON:", json_str)

sha = hashlib.sha256(json_str)
print("SHA-256 Digest :", sha.hexdigest())
`,
  },
];

export default function CodePlayground() {
  const [code, setCode] = useState(SNIPPETS[0].code);
  const [output, setOutput] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleRun = async () => {
    setIsRunning(true);
    try {
      const res = await evalRudyCode(code);
      setOutput(res);
    } catch (err) {
      setOutput({
        status: 'error',
        message: err.message,
        exit_code: 1,
      });
    } finally {
      setIsRunning(false);
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header & Snippet Selector */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-2xl bg-slate-900/60 border border-slate-800">
        <div>
          <div className="flex items-center space-x-2">
            <Terminal className="w-5 h-5 text-cyan-400" />
            <h2 className="text-xl font-bold text-white">Live Rudy Code Playground</h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Write RudyLang code and execute it in real-time against the live C11 backend VM.
          </p>
        </div>

        {/* Quick Snippet Selector */}
        <div className="flex items-center space-x-2 overflow-x-auto pb-1 scrollbar-none">
          <span className="text-xs font-semibold text-slate-500 mr-1 whitespace-nowrap">Load Preset:</span>
          {SNIPPETS.map((s, idx) => (
            <button
              key={idx}
              onClick={() => {
                setCode(s.code);
                setOutput(null);
              }}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-950 border border-slate-800 text-slate-300 hover:text-cyan-300 hover:border-cyan-500/50 whitespace-nowrap transition-all"
            >
              {s.name}
            </button>
          ))}
        </div>
      </div>

      {/* Code Editor & Execution Terminal Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Editor Box */}
        <div className="rounded-2xl bg-slate-900/90 border border-slate-800 overflow-hidden flex flex-col h-[520px]">
          {/* Editor Header Toolbar */}
          <div className="flex items-center justify-between px-4 py-2.5 bg-slate-950 border-b border-slate-800">
            <div className="flex items-center space-x-2">
              <div className="flex space-x-1.5">
                <div className="w-3 h-3 rounded-full bg-rose-500/80" />
                <div className="w-3 h-3 rounded-full bg-amber-500/80" />
                <div className="w-3 h-3 rounded-full bg-emerald-500/80" />
              </div>
              <span className="text-xs font-mono text-slate-400 font-medium ml-2">script.rdy</span>
            </div>

            <div className="flex items-center space-x-2">
              <button
                onClick={handleCopy}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800 transition-colors"
                title="Copy code"
              >
                {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4" />}
              </button>

              <button
                onClick={() => setCode('')}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800 transition-colors"
                title="Clear code"
              >
                <RotateCcw className="w-4 h-4" />
              </button>

              <button
                onClick={handleRun}
                disabled={isRunning || !code.trim()}
                className="flex items-center space-x-1.5 px-3 py-1 rounded-lg bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white text-xs font-semibold shadow-md shadow-emerald-600/20 disabled:opacity-50 transition-all"
              >
                <Play className={`w-3.5 h-3.5 ${isRunning ? 'animate-spin' : 'fill-white'}`} />
                <span>{isRunning ? 'Running...' : 'Run Code (Ctrl+Enter)'}</span>
              </button>
            </div>
          </div>

          {/* Textarea Code Input */}
          <div className="flex-1 p-4 bg-slate-950 font-mono text-sm">
            <textarea
              value={code}
              onChange={(e) => setCode(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                  e.preventDefault();
                  handleRun();
                }
              }}
              spellCheck="false"
              className="w-full h-full bg-transparent text-cyan-200 font-mono text-xs md:text-sm leading-relaxed resize-none focus:outline-none placeholder:text-slate-700"
              placeholder="# Write RudyLang code here..."
            />
          </div>
        </div>

        {/* Terminal Output Box */}
        <div className="rounded-2xl bg-slate-900/90 border border-slate-800 overflow-hidden flex flex-col h-[520px]">
          {/* Terminal Header */}
          <div className="flex items-center justify-between px-4 py-2.5 bg-slate-950 border-b border-slate-800">
            <div className="flex items-center space-x-2">
              <Zap className="w-4 h-4 text-amber-400" />
              <span className="text-xs font-mono text-slate-300 font-semibold">Execution Output &amp; Telemetry</span>
            </div>

            {output && (
              <div className="flex items-center space-x-3 text-xs font-mono">
                <span className="text-slate-400 flex items-center">
                  <Clock className="w-3 h-3 mr-1 text-slate-500" />
                  {output.elapsed_ms || 0.05} ms
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                    output.status === 'success'
                      ? 'bg-emerald-950 text-emerald-300 border border-emerald-800/50'
                      : 'bg-rose-950 text-rose-300 border border-rose-800/50'
                  }`}
                >
                  {output.status === 'success' ? 'EXIT 0 (OK)' : 'ERROR'}
                </span>
              </div>
            )}
          </div>

          {/* Terminal Body */}
          <div className="flex-1 p-4 bg-slate-950 font-mono text-xs overflow-y-auto space-y-3">
            {output ? (
              <div>
                <div className="text-slate-500 mb-2">=== Rudy C11 VM Result ===</div>
                <div className="text-emerald-400 font-semibold mb-2">
                  ✓ {output.message}
                </div>
                <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800 text-slate-300 whitespace-pre-wrap leading-relaxed">
                  {output.output || 'Code executed cleanly with return code 0.'}
                </div>
                <div className="mt-4 pt-3 border-t border-slate-800 text-[11px] text-slate-500 flex justify-between">
                  <span>Engine: {output.engine || 'Rudy v7.46.0'}</span>
                  <span>Execution: C-Native Interpreted</span>
                </div>
              </div>
            ) : (
              <div className="h-full flex flex-col items-center justify-center text-slate-600 space-y-2">
                <Terminal className="w-10 h-10 stroke-1" />
                <p className="text-xs">Click "Run Code" to compile and execute on the Rudy backend.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
