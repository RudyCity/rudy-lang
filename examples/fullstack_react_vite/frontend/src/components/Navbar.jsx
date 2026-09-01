import React from 'react';
import { useAuth } from '../context/AuthContext';
import { Activity, CheckSquare, Terminal, LayoutDashboard, Database, Cpu, Lock, LogOut, Server, HardDrive, Bot, Zap } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, health, onOpenLogin }) {
  const { user, isAuthenticated, logout } = useAuth();

  const tabs = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'tasks', label: 'Tasks', icon: CheckSquare },
    { id: 'database', label: 'Database', icon: Database },
    { id: 'ai', label: 'AI & RAG', icon: Bot },
    { id: 'benchmark', label: 'Benchmark', icon: Zap },
    { id: 'storage', label: 'Storage', icon: HardDrive },
    { id: 'workers', label: 'Actors', icon: Cpu },
    { id: 'playground', label: 'Playground', icon: Terminal },
    { id: 'api', label: 'API', icon: Server },
    { id: 'architecture', label: 'Architecture', icon: Activity },
  ];

  return (
    <header className="sticky top-0 z-50 w-full border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur-xl">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16 gap-4">
          {/* Brand Logo & Runtime Version */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-zinc-900 border border-zinc-700/60 flex items-center justify-center shadow-inner">
              <span className="text-base">💎</span>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-zinc-100 text-sm tracking-tight font-mono">
                  Rudy<span className="text-cyan-400">Lang</span>
                </span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-zinc-900 text-cyan-400 border border-zinc-800 font-medium">
                  v{health?.version || '7.54.1'}
                </span>
              </div>
              <p className="text-[10px] text-zinc-500 font-mono hidden sm:block">ANSI C11 Native Runtime</p>
            </div>
          </div>

          {/* Segmented Navigation Bar */}
          <nav className="hidden lg:flex items-center gap-1 bg-zinc-900/90 p-1 rounded-xl border border-zinc-800/80 overflow-x-auto">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all duration-150 active:scale-[0.98] cursor-pointer ${
                    isActive
                      ? 'bg-zinc-800 text-cyan-300 shadow-sm border border-zinc-700/60 font-semibold'
                      : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/50'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-cyan-400' : 'text-zinc-400'}`} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right Status & Auth Strip */}
          <div className="flex items-center gap-2.5">
            {isAuthenticated ? (
              <div className="flex items-center gap-2 bg-zinc-900 border border-zinc-800 rounded-lg px-2.5 py-1">
                <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                <span className="text-xs font-medium text-zinc-200 font-mono">{user?.username}</span>
                <button
                  onClick={logout}
                  title="Sign Out"
                  className="p-1 text-zinc-400 hover:text-rose-400 transition-colors ml-1 cursor-pointer active:scale-95"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button
                onClick={onOpenLogin}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-xs font-medium text-zinc-200 border border-zinc-700/60 hover:border-cyan-500/50 transition-all cursor-pointer active:scale-[0.98]"
              >
                <Lock className="w-3.5 h-3.5 text-cyan-400" />
                <span>Sign In</span>
              </button>
            )}

            {/* Live Server Indicator */}
            <div className="flex items-center gap-2 bg-zinc-900 border border-zinc-800/80 rounded-lg px-2.5 py-1.5">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-60"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
              <span className="text-[11px] font-mono font-medium text-emerald-400">ONLINE</span>
            </div>
          </div>
        </div>

        {/* Mobile / Tablet Horizontal Tab Scroll Strip */}
        <div className="lg:hidden flex items-center gap-1 py-2 border-t border-zinc-900 overflow-x-auto scrollbar-none">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium shrink-0 transition-all active:scale-[0.98] ${
                  isActive
                    ? 'bg-zinc-800 text-cyan-300 border border-zinc-700/60 font-semibold'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>
    </header>
  );
}
