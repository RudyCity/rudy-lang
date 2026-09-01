import React from 'react';
import { Cpu, Server, Globe, Layers, ArrowRight, CheckCircle2, Shield, Zap, Sparkles } from 'lucide-react';

export default function ArchitectureView() {
  const layers = [
    {
      title: '1. Frontend Layer (React 18 + Vite 6)',
      desc: 'High-performance Single Page Application (SPA) with responsive Tailwind CSS, dynamic state management, and asynchronous REST communication.',
      badge: 'Client SPA (Port 5173 / dist)',
      icon: Globe,
      color: 'cyan',
      items: [
        'React Virtual DOM & Concurrent Mode',
        'Vite 6 Lightning Fast HMR & Rollup Bundler',
        'Direct CORS HTTP/1.1 REST Client Services',
        'Live Code Editor & Telemetry Dashboard',
      ],
    },
    {
      title: '2. REST Gateway & Network Layer (Rudy C11 Async IOCP)',
      desc: 'Ultra-fast ANSI C native HTTP listener handling non-blocking sockets, request routing, CORS headers, and JSON serialization.',
      badge: 'C-Native HTTP Gateway (Port 8080)',
      icon: Server,
      color: 'emerald',
      items: [
        'Pure ANSI C11 Socket Engine (Winsock2 / POSIX)',
        'Full CORS Preflight (OPTIONS 204 No-Content)',
        'Fast FNV-1a 64-Bit Request Routing Pipeline',
        'Zero-Copy Buffer Streaming & Response Cache',
      ],
    },
    {
      title: '3. Core Execution Engine (Rudy VM & JIT Compiler)',
      desc: 'Stack-based virtual machine with Pratt parsing, 64 optimized opcodes, fused super-instructions, and generational mark-sweep GC.',
      badge: 'Rudy Runtime v7.46.0',
      icon: Cpu,
      color: 'indigo',
      items: [
        'Tier-2 Super-Instructions & Inline Caching (MIC/PIC)',
        'Nursery Arena Bump Allocator & Tri-Color Gray Stack',
        'Native standard modules: sqlite3, json, time, os, sys',
        'Integrated live evaluation sandbox (/api/eval)',
      ],
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800">
        <div className="flex items-center space-x-2">
          <Cpu className="w-5 h-5 text-cyan-400" />
          <h2 className="text-xl font-bold text-white">Fullstack System Architecture</h2>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          How React Vite and RudyLang C11 Native Runtime interact seamlessly end-to-end.
        </p>
      </div>

      {/* Visual Workflow Cards */}
      <div className="space-y-4">
        {layers.map((layer, idx) => {
          const Icon = layer.icon;
          return (
            <div
              key={idx}
              className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-4 hover:border-slate-700 transition-colors"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-800">
                <div className="flex items-center space-x-3">
                  <div className="p-2.5 rounded-xl bg-slate-950 border border-slate-800">
                    <Icon className="w-5 h-5 text-cyan-400" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-white">{layer.title}</h3>
                    <p className="text-xs text-slate-400">{layer.desc}</p>
                  </div>
                </div>

                <span className="self-start sm:self-auto px-3 py-1 rounded-full text-xs font-mono font-semibold bg-slate-950 text-cyan-300 border border-cyan-800/40">
                  {layer.badge}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                {layer.items.map((item, itemIdx) => (
                  <div
                    key={itemIdx}
                    className="flex items-center space-x-2.5 p-2.5 rounded-xl bg-slate-950/60 border border-slate-800/60 text-xs text-slate-300"
                  >
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0" />
                    <span>{item}</span>
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      {/* Production Deployment Highlight */}
      <div className="p-6 rounded-2xl bg-gradient-to-r from-cyan-950/40 via-slate-900 to-indigo-950/40 border border-slate-800">
        <div className="flex items-center space-x-2 text-cyan-400 font-bold text-sm mb-2">
          <Sparkles className="w-4 h-4" />
          <span>Single-Binary Standalone Deployment</span>
        </div>
        <p className="text-xs text-slate-300 leading-relaxed">
          When running <code className="text-cyan-300 font-mono">npm run build</code>, Vite compiles the React assets into the <code className="text-cyan-300 font-mono">dist/</code> folder. The Rudy HTTP Server automatically serves both the backend REST API endpoints (<code className="text-cyan-300 font-mono">/api/*</code>) and the frontend static single-page app (<code className="text-cyan-300 font-mono">index.html</code>) in one single, portable process!
        </p>
      </div>
    </div>
  );
}
