import React, { useState } from 'react';
import { Network, Send, CheckCircle2, Clock, Copy, Check } from 'lucide-react';

const ENDPOINTS = [
  {
    id: 'health',
    method: 'GET',
    path: '/api/health',
    desc: 'Returns system health, version, platform, uptime and server telemetry.',
    body: null,
  },
  {
    id: 'metrics',
    method: 'GET',
    path: '/api/metrics',
    desc: 'Returns live heap allocation bytes, GC cycle counts, CPU cores and VM status.',
    body: null,
  },
  {
    id: 'tasks_get',
    method: 'GET',
    path: '/api/tasks',
    desc: 'Fetches the list of all persistent tasks stored on the Rudy server.',
    body: null,
  },
  {
    id: 'tasks_post',
    method: 'POST',
    path: '/api/tasks',
    desc: 'Creates a new task item on the server.',
    body: JSON.stringify(
      {
        title: 'New Feature from API Explorer',
        category: 'Backend',
        priority: 'High',
      },
      null,
      2
    ),
  },
  {
    id: 'eval',
    method: 'POST',
    path: '/api/eval',
    desc: 'Submits a RudyLang snippet to be executed dynamically by the backend VM.',
    body: JSON.stringify(
      {
        code: 'import math\nprint("sqrt(10000) =", math.sqrt(10000))',
      },
      null,
      2
    ),
  },
];

export default function ApiExplorer() {
  const [selectedEndpoint, setSelectedEndpoint] = useState(ENDPOINTS[0]);
  const [customBody, setCustomBody] = useState('');
  const [response, setResponse] = useState(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleSelect = (ep) => {
    setSelectedEndpoint(ep);
    setCustomBody(ep.body || '');
    setResponse(null);
  };

  const handleSend = async () => {
    setLoading(true);
    const startTime = performance.now();
    try {
      const options = {
        method: selectedEndpoint.method,
        headers: { 'Content-Type': 'application/json' },
      };
      if (selectedEndpoint.method === 'POST' || selectedEndpoint.method === 'PUT') {
        options.body = customBody || selectedEndpoint.body;
      }

      const res = await fetch(`http://127.0.0.1:8080${selectedEndpoint.path}`, options);
      const data = await res.json();
      const endTime = performance.now();

      setResponse({
        status: res.status,
        statusText: res.statusText,
        durationMs: (endTime - startTime).toFixed(2),
        data: data,
      });
    } catch (err) {
      const endTime = performance.now();
      setResponse({
        status: 500,
        statusText: 'Network / Connection Error',
        durationMs: (endTime - startTime).toFixed(2),
        data: { error: err.message },
      });
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = () => {
    if (!response) return;
    navigator.clipboard.writeText(JSON.stringify(response.data, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800">
        <div className="flex items-center space-x-2">
          <Network className="w-5 h-5 text-cyan-400" />
          <h2 className="text-xl font-bold text-white">Interactive REST API Explorer</h2>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Inspect, send requests, and test live responses directly from the Rudy HTTP Server endpoints.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Endpoint List Sidebar */}
        <div className="lg:col-span-4 space-y-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider px-1">
            Available Endpoints
          </span>
          <div className="space-y-2 mt-2">
            {ENDPOINTS.map((ep) => {
              const isSelected = selectedEndpoint.id === ep.id;
              const isGet = ep.method === 'GET';
              return (
                <button
                  key={ep.id}
                  onClick={() => handleSelect(ep)}
                  className={`w-full text-left p-3.5 rounded-xl border transition-all ${
                    isSelected
                      ? 'bg-cyan-950/60 border-cyan-500/50 shadow-sm shadow-cyan-500/10'
                      : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center space-x-2">
                    <span
                      className={`text-[10px] font-mono font-bold px-2 py-0.5 rounded ${
                        isGet ? 'bg-emerald-950 text-emerald-300 border border-emerald-800/60' : 'bg-indigo-950 text-indigo-300 border border-indigo-800/60'
                      }`}
                    >
                      {ep.method}
                    </span>
                    <span className="font-mono text-xs font-bold text-white truncate">{ep.path}</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400 line-clamp-1">{ep.desc}</p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Request & Response Console */}
        <div className="lg:col-span-8 space-y-4">
          {/* Request Header Box */}
          <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center space-x-2 font-mono text-sm">
                <span
                  className={`px-2.5 py-1 rounded text-xs font-bold ${
                    selectedEndpoint.method === 'GET'
                      ? 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                      : 'bg-indigo-950 text-indigo-300 border border-indigo-800'
                  }`}
                >
                  {selectedEndpoint.method}
                </span>
                <span className="text-white font-semibold">http://127.0.0.1:8080{selectedEndpoint.path}</span>
              </div>

              <button
                onClick={handleSend}
                disabled={loading}
                className="flex items-center justify-center space-x-1.5 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white text-xs font-semibold shadow-md shadow-cyan-600/20 disabled:opacity-50 transition-all"
              >
                <Send className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                <span>{loading ? 'Sending...' : 'Send Request'}</span>
              </button>
            </div>

            <p className="text-xs text-slate-300">{selectedEndpoint.desc}</p>

            {/* Request Body Textarea for POST */}
            {selectedEndpoint.method === 'POST' && (
              <div className="space-y-1.5 pt-2">
                <label className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                  Request Payload (JSON)
                </label>
                <textarea
                  value={customBody}
                  onChange={(e) => setCustomBody(e.target.value)}
                  className="w-full h-32 px-3 py-2 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-cyan-200 focus:outline-none focus:border-cyan-500 resize-none"
                />
              </div>
            )}
          </div>

          {/* Response Box */}
          <div className="rounded-2xl bg-slate-900/80 border border-slate-800 overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3 bg-slate-950 border-b border-slate-800">
              <div className="flex items-center space-x-3">
                <span className="text-xs font-semibold text-slate-300">Server Response</span>
                {response && (
                  <div className="flex items-center space-x-2 text-xs font-mono">
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-950 text-emerald-300 border border-emerald-800/50">
                      {response.status} {response.statusText}
                    </span>
                    <span className="text-slate-400 flex items-center text-[11px]">
                      <Clock className="w-3 h-3 mr-1 text-slate-500" />
                      {response.durationMs} ms
                    </span>
                  </div>
                )}
              </div>

              {response && (
                <button
                  onClick={handleCopy}
                  className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800 transition-colors"
                  title="Copy response"
                >
                  {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4 text-slate-400" />}
                </button>
              )}
            </div>

            <div className="p-4 bg-slate-950 min-h-[220px] max-h-[360px] overflow-y-auto">
              {response ? (
                <pre className="font-mono text-xs text-cyan-300 leading-relaxed">
                  {JSON.stringify(response.data, null, 2)}
                </pre>
              ) : (
                <div className="h-44 flex flex-col items-center justify-center text-slate-600 text-xs">
                  <Network className="w-8 h-8 mb-2 stroke-1" />
                  Click "Send Request" to test this endpoint.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
