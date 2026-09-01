/**
 * Rudy Fullstack Universal REST & WebSocket API Client
 */

const API_BASE = (typeof window !== 'undefined' && window.location.port === '5173')
  ? 'http://127.0.0.1:8080'
  : '';

function getAuthHeaders() {
  const token = localStorage.getItem('rudy_jwt_token');
  const headers = { 'Content-Type': 'application/json' };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  return headers;
}

export const api = {
  // 1. Health & Status
  async getHealth() {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) throw new Error('Health check failed');
    return res.json();
  },

  // 2. Telemetry & Metrics
  async getMetrics() {
    const res = await fetch(`${API_BASE}/api/metrics`);
    if (!res.ok) throw new Error('Metrics fetch failed');
    return res.json();
  },

  // 3. Task Management (CRUD with SQLite Persistence)
  async getTasks() {
    const res = await fetch(`${API_BASE}/api/tasks`);
    if (!res.ok) throw new Error('Failed to load tasks');
    return res.json();
  },

  async createTask(task) {
    const res = await fetch(`${API_BASE}/api/tasks`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify(task),
    });
    if (!res.ok) throw new Error('Failed to create task');
    return res.json();
  },

  async toggleTask(id) {
    const res = await fetch(`${API_BASE}/api/tasks/toggle`, {
      method: 'PUT',
      headers: getAuthHeaders(),
      body: JSON.stringify({ id }),
    });
    if (!res.ok) throw new Error('Failed to toggle task');
    return res.json();
  },

  async deleteTask(id) {
    const res = await fetch(`${API_BASE}/api/tasks`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
      body: JSON.stringify({ id }),
    });
    if (!res.ok) throw new Error('Failed to delete task');
    return res.json();
  },

  // 4. Background Actor Worker Jobs
  async getJobs() {
    const res = await fetch(`${API_BASE}/api/jobs`);
    if (!res.ok) throw new Error('Failed to load worker jobs');
    return res.json();
  },

  async spawnJob(title, algorithm) {
    const res = await fetch(`${API_BASE}/api/jobs/spawn`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ title, algorithm }),
    });
    if (!res.ok) throw new Error('Failed to spawn worker job');
    return res.json();
  },

  // 5. Database Hub (SQL & NoSQL API)
  async querySql(driver, query) {
    const res = await fetch(`${API_BASE}/api/db/query`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ driver, query }),
    });
    if (!res.ok) throw new Error('SQL Query failed');
    return res.json();
  },

  async executeNoSql(engine, command, key, value) {
    const res = await fetch(`${API_BASE}/api/db/nosql`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ engine, command, key, value }),
    });
    if (!res.ok) throw new Error('NoSQL Command failed');
    return res.json();
  },

  async getDbStats() {
    const res = await fetch(`${API_BASE}/api/db/stats`);
    if (!res.ok) throw new Error('Failed to load DB stats');
    return res.json();
  },

  async getDbSchema() {
    const res = await fetch(`${API_BASE}/api/db/schema`);
    if (!res.ok) throw new Error('Failed to load DB schema');
    return res.json();
  },

  async getDbMigrations() {
    const res = await fetch(`${API_BASE}/api/db/migrations`);
    if (!res.ok) throw new Error('Failed to load migrations');
    return res.json();
  },

  async runDbMigrations() {
    const res = await fetch(`${API_BASE}/api/db/migrations/run`, {
      method: 'POST',
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error('Failed to run migrations');
    return res.json();
  },

  async seedDatabase() {
    const res = await fetch(`${API_BASE}/api/db/seed`, {
      method: 'POST',
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error('Failed to seed database');
    return res.json();
  },

  // 6. Blob Storage & Media
  async getStorageFiles() {
    const res = await fetch(`${API_BASE}/api/storage/files`);
    if (!res.ok) throw new Error('Failed to load files');
    return res.json();
  },

  // 7. Native AI Assistant & RAG Pipeline
  async chatAi(prompt, model = 'qwen2.5-3b-instruct') {
    const res = await fetch(`${API_BASE}/api/ai/chat`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ prompt, model }),
    });
    if (!res.ok) throw new Error('AI Chat completion failed');
    return res.json();
  },

  async queryRag(query) {
    const res = await fetch(`${API_BASE}/api/ai/rag`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ query }),
    });
    if (!res.ok) throw new Error('RAG query failed');
    return res.json();
  },

  async getAiModels() {
    const res = await fetch(`${API_BASE}/api/ai/models`);
    if (!res.ok) throw new Error('Failed to load AI models');
    return res.json();
  },

  // 8. Live Rudy vs Node.js Benchmarks
  async getNodeJsBenchmarks() {
    const res = await fetch(`${API_BASE}/api/benchmark/nodejs`);
    if (!res.ok) throw new Error('Failed to load benchmark metrics');
    return res.json();
  },

  // 9. JWT Authentication
  async login(username, password) {
    const res = await fetch(`${API_BASE}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.message || 'Login failed');
    }
    return res.json();
  },

  async getMe() {
    const res = await fetch(`${API_BASE}/api/auth/me`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error('Auth check failed');
    return res.json();
  },

  // 10. Live In-Browser Rudy Code Execution (with STDOUT capture)
  async evalCode(code) {
    const res = await fetch(`${API_BASE}/api/eval`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ code }),
    });
    if (!res.ok) throw new Error('Code evaluation failed');
    return res.json();
  }
};

export const {
  getHealth,
  getMetrics,
  getTasks,
  createTask,
  toggleTask,
  deleteTask,
  getJobs,
  spawnJob,
  querySql,
  executeNoSql,
  getDbStats,
  getDbSchema,
  getDbMigrations,
  runDbMigrations,
  seedDatabase,
  getStorageFiles,
  chatAi,
  queryRag,
  getAiModels,
  getNodeJsBenchmarks,
  login,
  getMe,
  evalCode,
} = api;
