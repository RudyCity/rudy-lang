import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Database, Play, Server, HardDrive, RefreshCw, Key, FileJson, Sparkles, Terminal, CheckCircle, Clock, Layers, Search } from 'lucide-react';

const SQL_PRESETS = [
  {
    driver: 'postgres',
    label: 'PostgreSQL - Active Cluster Nodes',
    query: 'SELECT node_id, region, connections, qps, status FROM pg_stat_replication ORDER BY qps DESC;',
  },
  {
    driver: 'mysql',
    label: 'MySQL - High-Tier Customer Balances',
    query: 'SELECT id, customer_name, tier, balance, status FROM enterprise_accounts WHERE status = "active";',
  },
  {
    driver: 'sqlite',
    label: 'SQLite - Local Task Store Records',
    query: 'SELECT id, title, category, priority, completed FROM tasks ORDER BY id ASC;',
  },
];

export default function DatabaseStudio() {
  const [activeEngineTab, setActiveEngineTab] = useState('sql'); // 'sql' | 'redis' | 'mongo' | 'vectordb'
  const [dbStats, setDbStats] = useState(null);

  // SQL State
  const [sqlDriver, setSqlDriver] = useState('postgres');
  const [sqlQuery, setSqlQuery] = useState(SQL_PRESETS[0].query);
  const [sqlResult, setSqlResult] = useState(null);
  const [sqlLoading, setSqlLoading] = useState(false);

  // NoSQL Redis State
  const [redisKey, setRedisKey] = useState('system:status');
  const [redisVal, setRedisVal] = useState('');
  const [redisResult, setRedisResult] = useState(null);
  const [redisLoading, setRedisLoading] = useState(false);

  // MongoDB & VectorDB State
  const [mongoResult, setMongoResult] = useState(null);
  const [vectorResult, setVectorResult] = useState(null);

  const loadDbStats = async () => {
    try {
      const stats = await api.getDbStats();
      setDbStats(stats);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    loadDbStats();
    handleRunSqlQuery();
  }, []);

  const handleRunSqlQuery = async (overrideQuery, overrideDriver) => {
    setSqlLoading(true);
    try {
      const res = await api.querySql(overrideDriver || sqlDriver, overrideQuery || sqlQuery);
      setSqlResult(res);
    } catch (err) {
      setSqlResult({ status: 'error', message: err.message });
    } finally {
      setSqlLoading(false);
    }
  };

  const handleRunRedis = async (command) => {
    setRedisLoading(true);
    try {
      const res = await api.executeNoSql('redis', command, redisKey, redisVal);
      setRedisResult(res);
    } catch (err) {
      setRedisResult({ status: 'error', message: err.message });
    } finally {
      setRedisLoading(false);
    }
  };

  const handleRunMongo = async () => {
    try {
      const res = await api.executeNoSql('mongo', 'FIND', 'users', '');
      setMongoResult(res);
    } catch (err) {
      console.error(err);
    }
  };

  const handleRunVector = async () => {
    try {
      const res = await api.executeNoSql('vectordb', 'SEARCH', 'cosine', '');
      setVectorResult(res);
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400">
            <Database className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Rudy Database Studio &amp; Multi-Engine Hub</h2>
            <p className="text-xs text-slate-400 mt-0.5">Unified ANSI C11 Native Drivers for SQL (PostgreSQL/MySQL/SQLite) &amp; NoSQL (Redis/MongoDB/VectorDB)</p>
          </div>
        </div>

        <button
          onClick={loadDbStats}
          className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 text-xs font-semibold text-slate-300 transition-all cursor-pointer border border-slate-700/50"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Refresh DB Pool</span>
        </button>
      </div>

      {/* Database Engine Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {dbStats?.database_engines?.map((eng, idx) => (
          <div
            key={idx}
            className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800/80 hover:border-slate-700 transition-all"
          >
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-bold text-white tracking-tight">{eng.name}</span>
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
            </div>
            <div className="text-[10px] font-mono text-cyan-400">{eng.type} • v{eng.version}</div>
            <div className="text-[11px] font-mono text-slate-400 mt-1">
              Latency: <strong className="text-slate-200">{eng.latency_ms} ms</strong>
            </div>
          </div>
        )) || (
          <div className="col-span-full py-4 text-center text-xs text-slate-500">Loading database engine drivers...</div>
        )}
      </div>

      {/* Navigation Sub-Tabs */}
      <div className="flex items-center gap-2 bg-slate-900 p-1.5 rounded-xl border border-slate-800 max-w-fit">
        <button
          onClick={() => setActiveEngineTab('sql')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeEngineTab === 'sql'
              ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Server className="w-3.5 h-3.5" />
          <span>SQL Query Runner (PG / MySQL / SQLite)</span>
        </button>

        <button
          onClick={() => {
            setActiveEngineTab('redis');
            handleRunRedis('GET');
          }}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeEngineTab === 'redis'
              ? 'bg-red-500 text-white shadow-md shadow-red-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Key className="w-3.5 h-3.5" />
          <span>Redis NoSQL &amp; Cache</span>
        </button>

        <button
          onClick={() => {
            setActiveEngineTab('mongo');
            handleRunMongo();
          }}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeEngineTab === 'mongo'
              ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <FileJson className="w-3.5 h-3.5" />
          <span>MongoDB Documents</span>
        </button>

        <button
          onClick={() => {
            setActiveEngineTab('vectordb');
            handleRunVector();
          }}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeEngineTab === 'vectordb'
              ? 'bg-purple-500 text-white shadow-md shadow-purple-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Vector DB Embeddings</span>
        </button>
      </div>

      {/* TAB 1: SQL RUNNER */}
      {activeEngineTab === 'sql' && (
        <div className="space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-3">
                <span className="text-xs font-bold text-slate-300 uppercase tracking-wider">Target SQL Engine:</span>
                <select
                  value={sqlDriver}
                  onChange={(e) => {
                    setSqlDriver(e.target.value);
                    const matched = SQL_PRESETS.find((p) => p.driver === e.target.value);
                    if (matched) setSqlQuery(matched.query);
                  }}
                  className="bg-slate-950 border border-slate-700 text-cyan-400 text-xs font-mono font-bold rounded-lg px-3 py-1.5 focus:outline-none focus:border-cyan-500"
                >
                  <option value="postgres">🐘 PostgreSQL 16.2 (Native C-ABI)</option>
                  <option value="mysql">🐬 MySQL 8.3 / MariaDB 11.2 (InnoDB)</option>
                  <option value="sqlite">🪶 SQLite 3.45 (Local Disk File)</option>
                </select>
              </div>

              {/* Presets */}
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[11px] text-slate-500 flex items-center gap-1 font-medium">
                  <Sparkles className="w-3 h-3 text-amber-400" /> Presets:
                </span>
                {SQL_PRESETS.map((p, i) => (
                  <button
                    key={i}
                    onClick={() => {
                      setSqlDriver(p.driver);
                      setSqlQuery(p.query);
                      handleRunSqlQuery(p.query, p.driver);
                    }}
                    className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-300 transition-colors border border-slate-700/50 cursor-pointer"
                  >
                    {p.label.split(' - ')[0]}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={sqlQuery}
              onChange={(e) => setSqlQuery(e.target.value)}
              spellCheck="false"
              rows={3}
              className="w-full p-3.5 bg-slate-950 font-mono text-xs text-cyan-300 rounded-xl border border-slate-800 focus:outline-none focus:border-cyan-500 resize-none leading-relaxed mb-4"
              placeholder="Enter SQL statement..."
            />

            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-500 font-mono">Zero-copy C-ABI Row Serialization</span>
              <button
                onClick={() => handleRunSqlQuery()}
                disabled={sqlLoading}
                className="flex items-center gap-2 px-5 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs shadow-lg shadow-cyan-500/20 transition-all cursor-pointer disabled:opacity-50"
              >
                {sqlLoading ? <span className="animate-spin">🌀</span> : <Play className="w-3.5 h-3.5 fill-slate-950" />}
                <span>{sqlLoading ? 'Executing Query...' : 'Run SQL Query'}</span>
              </button>
            </div>
          </div>

          {/* SQL Results Table */}
          {sqlResult && (
            <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
              <div className="flex items-center justify-between px-5 py-3 bg-slate-950 border-b border-slate-800 text-xs font-mono">
                <div className="flex items-center gap-2 text-emerald-400">
                  <CheckCircle className="w-4 h-4" />
                  <span className="font-semibold">{sqlResult.driver}</span>
                </div>
                <div className="flex items-center gap-3 text-slate-400">
                  <span>Rows: <strong>{sqlResult.rows_affected}</strong></span>
                  <span>Latency: <strong className="text-cyan-400">{sqlResult.elapsed_ms} ms</strong></span>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800 uppercase tracking-wider">
                    <tr>
                      {sqlResult.columns?.map((col, idx) => (
                        <th key={idx} className="px-5 py-3">{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {sqlResult.rows?.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-800/40 transition-colors">
                        {sqlResult.columns?.map((col, cIdx) => (
                          <td key={cIdx} className="px-5 py-3 text-slate-300">
                            {String(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: REDIS CACHE */}
      {activeEngineTab === 'redis' && (
        <div className="space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
            <h3 className="text-sm font-bold text-red-400 uppercase tracking-wider mb-4 flex items-center gap-2">
              <Key className="w-4 h-4" />
              Redis Key-Value &amp; Cache Commander
            </h3>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-4">
              <div>
                <label className="block text-xs font-semibold text-slate-400 mb-1">Key</label>
                <input
                  type="text"
                  value={redisKey}
                  onChange={(e) => setRedisKey(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-cyan-300 focus:outline-none focus:border-red-500"
                  placeholder="e.g. system:status"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-400 mb-1">Value (for SET)</label>
                <input
                  type="text"
                  value={redisVal}
                  onChange={(e) => setRedisVal(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-cyan-300 focus:outline-none focus:border-red-500"
                  placeholder="Value payload"
                />
              </div>
            </div>

            <div className="flex items-center gap-2 flex-wrap">
              <button
                onClick={() => handleRunRedis('GET')}
                className="px-4 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-bold text-xs cursor-pointer"
              >
                GET Key
              </button>
              <button
                onClick={() => handleRunRedis('SET')}
                className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs cursor-pointer border border-slate-700"
              >
                SET Key
              </button>
              <button
                onClick={() => handleRunRedis('KEYS')}
                className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs cursor-pointer border border-slate-700"
              >
                KEYS *
              </button>
            </div>
          </div>

          {redisResult && (
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl font-mono text-xs">
              <div className="text-xs text-slate-400 mb-2 font-bold uppercase">Redis Output Response:</div>
              <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-red-300 overflow-x-auto">
                {JSON.stringify(redisResult, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: MONGODB DOCUMENTS */}
      {activeEngineTab === 'mongo' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-emerald-400 uppercase tracking-wider flex items-center gap-2">
              <FileJson className="w-4 h-4" />
              MongoDB Document Browser (users collection)
            </h3>
            <button
              onClick={handleRunMongo}
              className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-slate-950 font-bold text-xs cursor-pointer"
            >
              Refresh Collection
            </button>
          </div>

          {mongoResult && (
            <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-emerald-300 font-mono text-xs overflow-x-auto leading-relaxed">
              {JSON.stringify(mongoResult, null, 2)}
            </pre>
          )}
        </div>
      )}

      {/* TAB 4: VECTOR DB */}
      {activeEngineTab === 'vectordb' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-purple-400 uppercase tracking-wider flex items-center gap-2">
              <Layers className="w-4 h-4" />
              Vector Embeddings &amp; Cosine Similarity Search
            </h3>
            <button
              onClick={handleRunVector}
              className="px-3 py-1.5 rounded-lg bg-purple-600 hover:bg-purple-500 text-white font-bold text-xs cursor-pointer"
            >
              Execute ANN Search
            </button>
          </div>

          {vectorResult && (
            <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-purple-300 font-mono text-xs overflow-x-auto leading-relaxed">
              {JSON.stringify(vectorResult, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
