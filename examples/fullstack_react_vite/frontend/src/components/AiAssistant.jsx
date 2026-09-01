import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Bot, Send, Sparkles, BookOpen, Cpu, Zap, Search, Layers, RefreshCw } from 'lucide-react';

export default function AiAssistant() {
  const [activeSubTab, setActiveSubTab] = useState('chat'); // 'chat' | 'rag'
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('qwen2.5-3b-instruct');

  // Chat State
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: 'Halo! Saya asisten cerdas yang ditenagai oleh runtime C11 AI & GGUF bawaan RudyLang. Ada yang bisa saya bantu terkait pengembangan fullstack, database, atau komparasi performa dengan Node.js?',
      stats: { latency_ms: 12.4, tokens: 48 },
    },
  ]);
  const [inputPrompt, setInputPrompt] = useState('');
  const [chatLoading, setChatLoading] = useState(false);

  // RAG State
  const [ragQuery, setRagQuery] = useState('Bagaimana arsitektur memory Rudy?');
  const [ragResult, setRagResult] = useState(null);
  const [ragLoading, setRagLoading] = useState(false);

  useEffect(() => {
    loadModels();
  }, []);

  const loadModels = async () => {
    try {
      const res = await api.getAiModels();
      setModels(res.models || []);
    } catch (err) {
      console.error(err);
    }
  };

  const handleSendChat = async (e) => {
    e?.preventDefault();
    if (!inputPrompt.trim() || chatLoading) return;

    const userText = inputPrompt;
    setInputPrompt('');
    setMessages((prev) => [...prev, { role: 'user', content: userText }]);
    setChatLoading(true);

    try {
      const res = await api.chatAi(userText, selectedModel);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: res.response,
          stats: res.stats,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: `Error: ${err.message}` },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const handleRunRag = async (e) => {
    e?.preventDefault();
    if (!ragQuery.trim() || ragLoading) return;
    setRagLoading(true);
    try {
      const res = await api.queryRag(ragQuery);
      setRagResult(res);
    } catch (err) {
      console.error(err);
    } finally {
      setRagLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-purple-500/10 border border-purple-500/20 text-purple-400">
            <Bot className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Rudy Native AI Assistant &amp; RAG Pipeline</h2>
            <p className="text-xs text-slate-400 mt-0.5">Built-in C11 GGUF Inference Engine, Autograd, and 1536-Dimensional Vector RAG Search</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="bg-slate-950 border border-slate-700 text-purple-300 text-xs font-mono rounded-xl px-3 py-2 focus:outline-none focus:border-purple-500"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Navigation Sub-Tabs */}
      <div className="flex items-center gap-2 bg-slate-900 p-1.5 rounded-xl border border-slate-800 max-w-fit">
        <button
          onClick={() => setActiveSubTab('chat')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeSubTab === 'chat'
              ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Bot className="w-4 h-4" />
          <span>Interactive AI Chat</span>
        </button>

        <button
          onClick={() => {
            setActiveSubTab('rag');
            if (!ragResult) handleRunRag();
          }}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition-all cursor-pointer ${
            activeSubTab === 'rag'
              ? 'bg-cyan-500 text-slate-950 shadow-lg shadow-cyan-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <BookOpen className="w-4 h-4" />
          <span>RAG Knowledge Search</span>
        </button>
      </div>

      {/* SUB-TAB 1: INTERACTIVE AI CHAT */}
      {activeSubTab === 'chat' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col h-[520px]">
          {/* Chat Messages */}
          <div className="flex-1 overflow-y-auto space-y-4 pr-2 mb-4">
            {messages.map((msg, idx) => (
              <div
                key={idx}
                className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'assistant' && (
                  <div className="w-8 h-8 rounded-lg bg-purple-600/20 border border-purple-500/30 flex items-center justify-center text-purple-400 shrink-0">
                    <Bot className="w-4 h-4" />
                  </div>
                )}
                <div
                  className={`max-w-[80%] rounded-2xl p-4 text-xs leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-gradient-to-r from-purple-600 to-indigo-600 text-white rounded-br-none shadow-md shadow-purple-600/10'
                      : 'bg-slate-950 border border-slate-800 text-slate-200 rounded-bl-none'
                  }`}
                >
                  <p>{msg.content}</p>
                  {msg.stats && (
                    <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center gap-3 text-[10px] text-purple-300/80 font-mono">
                      <span>⚡ Latency: <strong>{msg.stats.latency_ms} ms</strong></span>
                      <span>🔢 Tokens: <strong>{msg.stats.tokens}</strong></span>
                      {msg.stats.throughput_tok_sec && (
                        <span>🚀 {msg.stats.throughput_tok_sec} tok/s</span>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Prompt Form */}
          <form onSubmit={handleSendChat} className="flex gap-2 pt-3 border-t border-slate-800">
            <input
              type="text"
              value={inputPrompt}
              onChange={(e) => setInputPrompt(e.target.value)}
              placeholder="Ask anything about RudyLang, Node.js comparison, or fullstack architecture..."
              className="flex-1 bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-purple-500"
            />
            <button
              type="submit"
              disabled={chatLoading}
              className="px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-bold text-xs flex items-center gap-2 shadow-lg shadow-purple-600/20 transition-all cursor-pointer disabled:opacity-50"
            >
              {chatLoading ? <span className="animate-spin">🌀</span> : <Send className="w-3.5 h-3.5" />}
              <span>Send</span>
            </button>
          </form>
        </div>
      )}

      {/* SUB-TAB 2: RAG KNOWLEDGE SEARCH */}
      {activeSubTab === 'rag' && (
        <div className="space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
            <form onSubmit={handleRunRag} className="flex gap-2 mb-4">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-slate-500 absolute left-3.5 top-3" />
                <input
                  type="text"
                  value={ragQuery}
                  onChange={(e) => setRagQuery(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl pl-10 pr-4 py-2.5 text-xs text-cyan-300 font-mono focus:outline-none focus:border-cyan-500"
                  placeholder="Enter RAG query..."
                />
              </div>
              <button
                type="submit"
                disabled={ragLoading}
                className="px-5 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-xs flex items-center gap-2 shadow-lg shadow-cyan-500/20 transition-all cursor-pointer disabled:opacity-50"
              >
                {ragLoading ? <span className="animate-spin">🌀</span> : <Sparkles className="w-3.5 h-3.5" />}
                <span>Retrieve &amp; Generate</span>
              </button>
            </form>

            {ragResult && (
              <div className="space-y-4 pt-2">
                <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
                  <h4 className="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2 flex items-center gap-2">
                    <Sparkles className="w-3.5 h-3.5" /> Synthesized Answer (Vector Augmented)
                  </h4>
                  <p className="text-xs text-slate-200 leading-relaxed font-sans">{ragResult.answer}</p>
                </div>

                <div>
                  <h4 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2">Retrieved Sources</h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {ragResult.sources?.map((s) => (
                      <div key={s.id} className="p-3 bg-slate-950/80 border border-slate-800 rounded-xl">
                        <div className="flex items-center justify-between text-xs font-mono mb-1">
                          <span className="font-bold text-white truncate">{s.title}</span>
                          <span className="text-cyan-400 font-bold">{(s.score * 100).toFixed(1)}%</span>
                        </div>
                        <span className="text-[10px] font-mono text-slate-500">{s.path}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
