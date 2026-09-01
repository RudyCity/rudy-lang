import React from 'react';
import { useAuth } from '../context/AuthContext';
import { Activity, CheckSquare, Terminal, LayoutDashboard, Database, Cpu, Lock, LogOut, UserCheck, Server, HardDrive, Bot, Zap } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, health, onOpenLogin }) {
  const { user, isAuthenticated, logout } = useAuth();

  const tabs = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'tasks', label: 'Task Store (SQLite)', icon: CheckSquare },
    { id: 'database', label: 'Database Hub', icon: Database },
    { id: 'ai', label: 'AI & RAG', icon: Bot },
    { id: 'benchmark', label: 'Node vs Rudy', icon: Zap },
    { id: 'storage', label: 'Blob Storage', icon: HardDrive },
    { id: 'workers', label: 'Actor Pool', icon: Cpu },
    { id: 'playground', label: 'Code Playground', icon: Terminal },
    { id: 'api', label: 'REST Explorer', icon: Server },
    { id: 'architecture', label: 'Architecture', icon: Activity },
  ];

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16 gap-4">
          {/* Logo & Version */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <span className="text-xl">💎</span>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-white text-base tracking-tight font-mono">
                  Rudy<span className="text-cyan-400">Lang</span>
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-cyan-950/80 text-cyan-400 border border-cyan-800/60 font-semibold">
                  v{health?.version || '7.47.0'}
                </span>
              </div>
              <p className="text-[10px] text-slate-500 font-mono hidden sm:block">ANSI C11 Native Fullstack Server</p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="hidden md:flex items-center gap-1 bg-slate-900/90 p-1 rounded-xl border border-slate-800/80">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                    isActive
                      ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-slate-950 shadow-md shadow-cyan-500/15 font-bold'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-slate-950' : ''}`} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* User Auth & Server Status Badge */}
          <div className="flex items-center gap-3">
            {isAuthenticated ? (
              <div className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-xl px-2.5 py-1">
                <div className="w-2 h-2 rounded-full bg-emerald-400" />
                <span className="text-xs font-semibold text-slate-200 font-mono">{user?.username}</span>
                <button
                  onClick={logout}
                  title="Sign Out"
                  className="p-1 text-slate-400 hover:text-red-400 transition-colors ml-1 cursor-pointer"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button
                onClick={onOpenLogin}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-xs font-semibold text-cyan-400 border border-cyan-500/30 hover:border-cyan-500 transition-all cursor-pointer"
              >
                <Lock className="w-3.5 h-3.5" />
                <span>Sign In (JWT)</span>
              </button>
            )}

            {/* Live Indicator */}
            <div className="hidden sm:flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-xl px-3 py-1.5">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
              <span className="text-[11px] font-mono font-medium text-emerald-400">ONLINE</span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
