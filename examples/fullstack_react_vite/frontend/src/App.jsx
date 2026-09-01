import React, { useState, useEffect } from 'react';
import { AuthProvider } from './context/AuthContext';
import Navbar from './components/Navbar';
import Dashboard from './components/Dashboard';
import TaskManager from './components/TaskManager';
import WorkerPool from './components/WorkerPool';
import DatabaseStudio from './components/DatabaseStudio';
import AiAssistant from './components/AiAssistant';
import BenchmarkStudio from './components/BenchmarkStudio';
import StorageManager from './components/StorageManager';
import CodePlayground from './components/CodePlayground';
import ApiExplorer from './components/ApiExplorer';
import ArchitectureView from './components/ArchitectureView';
import LoginModal from './components/LoginModal';
import { api } from './services/api';

function MainApp() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [isLoginOpen, setIsLoginOpen] = useState(false);

  const fetchServerStatus = async () => {
    try {
      const [h, m] = await Promise.all([api.getHealth(), api.getMetrics()]);
      setHealth(h);
      setMetrics(m);
    } catch (err) {
      console.warn('Backend connection issue:', err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchServerStatus();
    const interval = setInterval(fetchServerStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col selection:bg-cyan-500 selection:text-white">
      {/* Top Navigation */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        health={health}
        onOpenLogin={() => setIsLoginOpen(true)}
      />

      {/* Main View Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'dashboard' && <Dashboard metrics={metrics} health={health} />}
        {activeTab === 'tasks' && <TaskManager />}
        {activeTab === 'database' && <DatabaseStudio />}
        {activeTab === 'ai' && <AiAssistant />}
        {activeTab === 'benchmark' && <BenchmarkStudio />}
        {activeTab === 'storage' && <StorageManager />}
        {activeTab === 'workers' && <WorkerPool />}
        {activeTab === 'playground' && <CodePlayground />}
        {activeTab === 'api' && <ApiExplorer />}
        {activeTab === 'architecture' && <ArchitectureView />}
      </main>

      {/* Login Modal */}
      <LoginModal isOpen={isLoginOpen} onClose={() => setIsLoginOpen(false)} />

      {/* Footer */}
      <footer className="border-t border-slate-850 bg-slate-950 py-6 text-center text-xs text-slate-500 font-mono">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>RudyLang Universal Platform — Native ANSI C11 Runtime</span>
          <span>React 18 + Vite 6 + Tailwind CSS SPA</span>
        </div>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <MainApp />
    </AuthProvider>
  );
}
