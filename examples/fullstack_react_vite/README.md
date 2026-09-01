# 🚀 RudyLang Fullstack Platform (React + Vite + Rudy Backend)

A complete, production-ready Fullstack Web Application showcasing **RudyLang (Rudy)** as the high-speed ANSI C11 native backend REST API server and **React + Vite** as the modern reactive frontend client.

---

## 🏗️ Architecture

```mermaid
graph LR
    subgraph Frontend ["React 18 + Vite 6 (Port 5173 / dist)"]
        UI[Interactive UI & Components]
        Dash[Telemetry Dashboard]
        Tasks[Task Manager CRUD]
        Playground[Live Code Playground]
        Explorer[REST API Explorer]
    end

    subgraph Backend ["Rudy C11 Runtime (Port 8080)"]
        Server[C-Native HTTP Listener]
        Router[REST Router & CORS Engine]
        DB[SQLite / In-Memory Store]
        Exec[Rudy VM Dynamic Code Runner]
    end

    UI <-->|JSON REST API + CORS| Server
    Server --> Router
    Router --> DB
    Router --> Exec
    Server -->|Static SPA Fallback| UI
```

---

## ⚡ Quick Start

### 1. Run Backend & Frontend Concurrently
```powershell
.\examples\fullstack_react_vite\start_fullstack.ps1
```
Or double-click `start_fullstack.bat`.

### 2. Run Backend Only
```powershell
.\build\Release\rudy.exe examples\fullstack_react_vite\backend\server.rdy
```
Backend will start on `http://127.0.0.1:8080`.

### 3. Run Frontend Only (Vite Dev Server)
```powershell
cd examples\fullstack_react_vite\frontend ; npm install ; npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Server health, version, platform, and uptime |
| `GET` | `/api/metrics` | Heap memory allocations, GC cycles, CPU cores |
| `GET` | `/api/tasks` | List all persistent tasks |
| `POST` | `/api/tasks` | Create a new task item (`title`, `category`, `priority`) |
| `PUT` | `/api/tasks/toggle` | Toggle task completion state (`id`) |
| `DELETE` | `/api/tasks` | Delete task by ID (`id`) |
| `POST` | `/api/eval` | Execute dynamic RudyLang code snippet and return result |
| `GET` | `/*` | Single-page application static assets fallback (`index.html`) |

---

## 📦 Single-Binary Production Deployment

To package the frontend into static assets served directly by the Rudy backend:

```powershell
cd examples\fullstack_react_vite\frontend ; npm run build
```

Then simply start Rudy:
```powershell
.\build\Release\rudy.exe examples\fullstack_react_vite\backend\server.rdy
```
Navigate to `http://127.0.0.1:8080` to access the fullstack app served directly by Rudy!
