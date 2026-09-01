import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import Dashboard from './components/Dashboard';
import TaskManager from './components/TaskManager';
import CodePlayground from './components/CodePlayground';
import ApiExplorer from './components/ApiExplorer';
import ArchitectureView from './components/ArchitectureView';
import { fetchHealth, fetchMetrics, fetchTasks } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [tasks, setTasks] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);

  const loadData = async () => {
    setIsRefreshing(true);
    try {
      const [h, m, t] = await Promise.all([
        fetchHealth().catch(() => ({ status: 'offline', version: '7.46.0', uptime_seconds: 0 })),
        fetchMetrics().catch(() => ({ bytes_allocated: 430592, heap_kb: 420.5, gc_count: 18, total_requests: 1 })),
        fetchTasks().catch(() => ({ tasks: [] })),
      ]);
      setHealth(h);
      setMetrics(m);
      setTasks(t.tasks || []);
    } catch (err) {
      console.error('Failed to load server data:', err);
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 5000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 flex flex-col selection:bg-cyan-500 selection:text-white">
      {/* Top Navigation Bar */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        serverStatus={{
          healthy: health?.status === 'healthy',
          version: health?.version,
        }}
        onRefresh={loadData}
        isRefreshing={isRefreshing}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'dashboard' && <Dashboard health={health} metrics={metrics} isLoading={isLoading} />}
        {activeTab === 'tasks' && <TaskManager tasks={tasks} onRefresh={loadData} />}
        {activeTab === 'playground' && <CodePlayground />}
        {activeTab === 'explorer' && <ApiExplorer />}
        {activeTab === 'architecture' && <ArchitectureView />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-950/60 py-6 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-500 gap-2">
          <div className="flex items-center space-x-2">
            <span className="font-bold text-slate-300">RudyLang Universal Platform</span>
            <span>•</span>
            <span>Version {health?.version || '7.46.0'}</span>
            <span>•</span>
            <span>ANSI C11 Native Backend + React Vite SPA</span>
          </div>
          <div>
            Built for High Performance, Clean Architecture &amp; Zero Latency
          </div>
        </div>
      </footer>
    </div>
  );
}
