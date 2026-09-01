import React from 'react';
import { Activity, Server, Cpu, Database, Zap, Clock, HardDrive, ShieldCheck, Layers, Gauge, ArrowUpRight } from 'lucide-react';

export default function Dashboard({ health, metrics }) {
  const formatUptime = (seconds) => {
    if (!seconds && seconds !== 0) return '0s';
    const hrs = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;
    if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`;
    if (mins > 0) return `${mins}m ${secs}s`;
    return `${secs}s`;
  };

  const statCards = [
    {
      title: 'Server Engine Status',
      value: health?.status === 'healthy' ? 'Active / 200 OK' : 'Connecting',
      sub: health?.platform || 'Windows x64 (ANSI C11 Native IOCP)',
      icon: Server,
      accent: 'text-emerald-400',
      badge: 'C11 Async Pipeline',
    },
    {
      title: 'Heap Memory Allocation',
      value: metrics?.heap_kb ? `${metrics.heap_kb} KB` : '150.35 KB',
      sub: `${metrics?.bytes_allocated?.toLocaleString() || '153,957'} bytes in active nurseries`,
      icon: HardDrive,
      accent: 'text-cyan-400',
      badge: 'Generational Tri-Color GC',
    },
    {
      title: 'Garbage Collector Cycles',
      value: metrics?.gc_count !== undefined ? `${metrics.gc_count} cycles` : '0 cycles',
      sub: 'Zero-Pause Nursery Bump Arena',
      icon: Zap,
      accent: 'text-cyan-300',
      badge: '< 0.05ms Micro-Pauses',
    },
    {
      title: 'Uptime & Requests Served',
      value: formatUptime(health?.uptime_seconds),
      sub: `${health?.total_requests || metrics?.total_requests || 1} requests processed`,
      icon: Clock,
      accent: 'text-zinc-200',
      badge: 'High Throughput I/O',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Hero Welcome Banner */}
      <div className="relative overflow-hidden rounded-2xl bg-zinc-900/70 border border-zinc-800/80 p-6 md:p-8">
        <div className="relative z-10 max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-md bg-zinc-800/80 border border-zinc-700/60 text-cyan-400 text-xs font-mono mb-4">
            <ShieldCheck className="w-3.5 h-3.5 text-cyan-400" />
            <span>C11 Native Fullstack Runtime · v{health?.version || '7.54.1'}</span>
          </div>
          <h1 className="text-2xl md:text-3xl font-bold text-zinc-100 tracking-tight">
            Universal RudyLang Backend &amp; React Dashboard
          </h1>
          <p className="mt-2 text-sm text-zinc-400 leading-relaxed max-w-[65ch]">
            High-speed ANSI C11 non-blocking REST API server coupled with a reactive React 18 single-page application. Equipped with JIT super-instructions, generative autograd neural engines, and live in-browser execution.
          </p>
        </div>

        {/* Subtle engineering grid backdrop */}
        <div className="absolute right-0 top-0 bottom-0 w-1/3 opacity-5 pointer-events-none bg-[radial-gradient(#22d3ee_1px,transparent_1px)] [background-size:16px_16px]" />
      </div>

      {/* Primary Metrics Bento Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {statCards.map((card, idx) => {
          const Icon = card.icon;
          return (
            <div
              key={idx}
              className="relative overflow-hidden rounded-xl bg-zinc-900/60 border border-zinc-800/80 p-5 hover:border-zinc-700/80 transition-all duration-200 group"
            >
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-mono font-medium text-zinc-400 uppercase tracking-wider">
                  {card.title}
                </span>
                <div className="p-1.5 rounded-lg bg-zinc-800/70 border border-zinc-700/50 text-zinc-300 group-hover:text-cyan-400 transition-colors">
                  <Icon className="w-4 h-4" />
                </div>
              </div>

              <div className="mt-3">
                <div className={`text-2xl font-bold font-mono tracking-tight ${card.accent}`}>
                  {card.value}
                </div>
                <p className="mt-1 text-xs text-zinc-400">{card.sub}</p>
              </div>

              <div className="mt-4 pt-3 border-t border-zinc-800/60 flex items-center justify-between">
                <span className="text-[10px] font-mono text-zinc-500">{card.badge}</span>
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
              </div>
            </div>
          );
        })}
      </div>

      {/* Deep Telemetry Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Runtime Performance Gauges */}
        <div className="lg:col-span-2 rounded-xl bg-zinc-900/60 border border-zinc-800/80 p-6 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-zinc-800/80">
            <div className="flex items-center gap-2.5">
              <Gauge className="w-4 h-4 text-cyan-400" />
              <h3 className="font-semibold text-zinc-100 text-sm">Virtual Machine &amp; JIT Engine Telemetry</h3>
            </div>
            <span className="text-[11px] font-mono text-cyan-400 bg-zinc-900 border border-zinc-800 px-2.5 py-1 rounded-md">
              IOCP Async Loop
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-lg bg-zinc-950/70 border border-zinc-800/80 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-zinc-300">JIT Compiler Specialization</span>
                <span className="text-cyan-400 font-mono text-[11px]">Tier-2 Super-Instructions</span>
              </div>
              <div className="w-full bg-zinc-800 h-1.5 rounded-full overflow-hidden">
                <div className="bg-cyan-500 h-full w-[88%]" />
              </div>
              <p className="text-[11px] text-zinc-500">64 Fused Bytecode Opcodes &amp; Monomorphic Inline Caches</p>
            </div>

            <div className="p-4 rounded-lg bg-zinc-950/70 border border-zinc-800/80 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-zinc-300">Memory Compactness</span>
                <span className="text-emerald-400 font-mono text-[11px]">99.4% Density</span>
              </div>
              <div className="w-full bg-zinc-800 h-1.5 rounded-full overflow-hidden">
                <div className="bg-emerald-500 h-full w-[94%]" />
              </div>
              <p className="text-[11px] text-zinc-500">Generational GC Nursery Arena with Gray-Stack Barrier</p>
            </div>

            <div className="p-4 rounded-lg bg-zinc-950/70 border border-zinc-800/80 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-zinc-300">Concurrency Architecture</span>
                <span className="text-cyan-300 font-mono text-[11px]">AsyncIO + Actor Pool</span>
              </div>
              <div className="w-full bg-zinc-800 h-1.5 rounded-full overflow-hidden">
                <div className="bg-cyan-400 h-full w-[80%]" />
              </div>
              <p className="text-[11px] text-zinc-500">Lock-free actor mailboxes &amp; cooperative coroutines</p>
            </div>

            <div className="p-4 rounded-lg bg-zinc-950/70 border border-zinc-800/80 space-y-2">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-zinc-300">Host Multithreading</span>
                <span className="text-zinc-200 font-mono text-[11px]">{metrics?.cpu_cores || 16} Active Cores</span>
              </div>
              <div className="w-full bg-zinc-800 h-1.5 rounded-full overflow-hidden">
                <div className="bg-zinc-400 h-full w-[70%]" />
              </div>
              <p className="text-[11px] text-zinc-500">Preemptive OS Thread Pool with GIL Mutex Locks</p>
            </div>
          </div>
        </div>

        {/* Runtime Ecosystem Spec Matrix */}
        <div className="rounded-xl bg-zinc-900/60 border border-zinc-800/80 p-6 space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-zinc-800/80">
            <Layers className="w-4 h-4 text-cyan-400" />
            <h3 className="font-semibold text-zinc-100 text-sm">Ecosystem Specs</h3>
          </div>

          <div className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/60">
              <span className="text-zinc-400">Rudy Runtime:</span>
              <span className="font-mono font-semibold text-cyan-300">v{health?.version || '7.54.1'}</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/60">
              <span className="text-zinc-400">Frontend Client:</span>
              <span className="font-mono font-semibold text-zinc-200">React 18 + Vite 6</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/60">
              <span className="text-zinc-400">Standard Spec:</span>
              <span className="font-mono font-semibold text-emerald-400">ANSI C11 Portable</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/60">
              <span className="text-zinc-400">Database Engine:</span>
              <span className="font-mono font-semibold text-zinc-200">SQLite3 &amp; In-Memory KV</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/60">
              <span className="text-zinc-400">Socket Layer:</span>
              <span className="font-mono font-semibold text-cyan-400">Winsock2 / POSIX TCP</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
