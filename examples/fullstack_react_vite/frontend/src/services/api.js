// RudyLang REST API Client Service

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8080';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
  return res.json();
}

export async function fetchMetrics() {
  const res = await fetch(`${API_BASE_URL}/api/metrics`);
  if (!res.ok) throw new Error(`Metrics fetch failed: ${res.statusText}`);
  return res.json();
}

export async function fetchTasks() {
  const res = await fetch(`${API_BASE_URL}/api/tasks`);
  if (!res.ok) throw new Error(`Tasks fetch failed: ${res.statusText}`);
  return res.json();
}

export async function createTask(task) {
  const res = await fetch(`${API_BASE_URL}/api/tasks`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(task),
  });
  if (!res.ok) throw new Error(`Create task failed: ${res.statusText}`);
  return res.json();
}

export async function toggleTask(id) {
  const res = await fetch(`${API_BASE_URL}/api/tasks/toggle`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  });
  if (!res.ok) throw new Error(`Toggle task failed: ${res.statusText}`);
  return res.json();
}

export async function deleteTask(id) {
  const res = await fetch(`${API_BASE_URL}/api/tasks`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  });
  if (!res.ok) throw new Error(`Delete task failed: ${res.statusText}`);
  return res.json();
}

export async function evalRudyCode(code) {
  const res = await fetch(`${API_BASE_URL}/api/eval`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  if (!res.ok) throw new Error(`Eval request failed: ${res.statusText}`);
  return res.json();
}
