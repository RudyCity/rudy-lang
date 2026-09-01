import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Cpu, Play, CheckCircle2, RefreshCw, Zap, Layers, Timer, Activity, Terminal } from 'lucide-react';

const ALGORITHM_PRESETS = [
  {
    title: 'Parallel Monte Carlo Pi Estimation',
    algorithm: 'Monte Carlo Simulation (10M samples)',
    desc: 'High-iteration parallel probabilistic estimation of circle area ratio using Rudy actor threads.',
  },
  {
    title: 'SIMD 512x512 Matrix Multiplication',
    algorithm: 'AVX-512 FMA Vectorization',
    desc: 'Compute-intensive 3D floating point matrix dot-product benchmark.',
  },
  {
    title: 'Sieve of Eratosthenes Prime Hunt',
    algorithm: 'Segmented Prime Sieve (1 to 5,000,000)',
    desc: 'Memory-efficient bitwise prime number generator benchmark.',
  },
  {
    title: 'Arbitrary-Precision BigInt Factorial (n=25000)',
    algorithm: 'Binary Split Karatsuba Multiplication',
    desc: 'Recursive deep stack evaluation running on an isolated actor scheduler.',
  },
];

export default function WorkerPool() {
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [spawning, setSpawning] = useState(false);
  const [selectedAlgo, setSelectedAlgo] = useState(ALGORITHM_PRESETS[0]);

  const loadJobs = async () => {
    try {
      setLoading(true);
      const res = await api.getJobs();
      setJobs(res.jobs || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadJobs();
    const interval = setInterval(loadJobs, 4000);
    return () => clearInterval(interval);
  }, []);

  const handleSpawnJob = async () => {
    try {
      setSpawning(true);
      await api.spawnJob(selectedAlgo.title, selectedAlgo.algorithm);
      await loadJobs();
    } catch (err) {
      alert(err.message);
    } finally {
      setSpawning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header & Overview */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div>
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-purple-500/10 border border-purple-500/20 text-purple-400">
              <Cpu className="w-6 h-6" />
            </div>
            <div>
              <h2 className="text-xl font-bold text-white tracking-tight">Rudy Actor Worker Pool</h2>
              <p className="text-xs text-slate-400 mt-0.5">Isolated Preemptive OS Multi-Threading & Actor Message Passing</p>
            </div>
          </div>
        </div>

        <button
          onClick={loadJobs}
          className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 text-xs font-semibold text-slate-300 transition-all cursor-pointer border border-slate-700/50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh Pool</span>
        </button>
      </div>

      {/* Spawn Worker Box */}
      <div className="bg-slate-900/70 border border-slate-800 p-6 rounded-2xl">
        <h3 className="text-sm font-bold text-slate-200 uppercase tracking-wider mb-4 flex items-center gap-2">
          <Zap className="w-4 h-4 text-purple-400" />
          Dispatch New Background Actor Task
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-5">
          {ALGORITHM_PRESETS.map((preset, idx) => (
            <div
              key={idx}
              onClick={() => setSelectedAlgo(preset)}
              className={`p-4 rounded-xl border transition-all cursor-pointer ${
                selectedAlgo.title === preset.title
                  ? 'bg-purple-950/30 border-purple-500/60 shadow-lg shadow-purple-500/10 ring-1 ring-purple-500/30'
                  : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-bold text-purple-300">{preset.title}</span>
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-purple-500/10 text-purple-400 font-mono">Actor</span>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">{preset.desc}</p>
            </div>
          ))}
        </div>

        <button
          onClick={handleSpawnJob}
          disabled={spawning}
          className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-purple-500 to-indigo-600 hover:from-purple-400 hover:to-indigo-500 text-white font-bold text-xs shadow-lg shadow-purple-500/25 transition-all flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
        >
          {spawning ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
          <span>{spawning ? 'Spawning Isolated Worker...' : 'Launch Background Actor Thread'}</span>
        </button>
      </div>

      {/* Active & Finished Jobs List */}
      <div className="space-y-3">
        <div className="flex items-center justify-between px-1">
          <h3 className="text-sm font-bold text-slate-200 uppercase tracking-wider flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            Worker Execution History ({jobs.length})
          </h3>
        </div>

        <div className="grid grid-cols-1 gap-3">
          {jobs.map((job) => (
            <div
              key={job.id}
              className="bg-slate-900/80 border border-slate-800/80 p-5 rounded-2xl flex flex-col md:flex-row items-start md:items-center justify-between gap-4 hover:border-slate-700 transition-all"
            >
              <div className="flex items-start gap-3.5">
                <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 mt-0.5">
                  <CheckCircle2 className="w-5 h-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-sm font-bold text-white tracking-tight">{job.title}</span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded-md bg-slate-800 text-slate-300">
                      ID #{job.id}
                    </span>
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                      {job.status.toUpperCase()}
                    </span>
                  </div>

                  <div className="mt-2 flex items-center gap-4 text-xs text-slate-400 flex-wrap">
                    <span className="flex items-center gap-1.5 font-mono text-purple-300">
                      <Terminal className="w-3.5 h-3.5" />
                      {job.algorithm}
                    </span>
                    <span className="flex items-center gap-1">
                      <Timer className="w-3.5 h-3.5 text-cyan-400" />
                      Execution Time: <strong className="text-slate-200 font-mono">{job.elapsed_ms.toFixed(2)} ms</strong>
                    </span>
                    <span>Started: {job.started_at}</span>
                  </div>

                  <div className="mt-2 text-xs font-mono text-emerald-300 bg-emerald-950/20 border border-emerald-500/20 px-3 py-1.5 rounded-lg inline-block">
                    {job.result}
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
