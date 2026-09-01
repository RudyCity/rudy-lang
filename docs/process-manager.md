# Rudy Process Supervisor & Daemon Manager (`rudy pm`)

`rudy pm` is a built-in process manager (similar to PM2 / Systemd) designed for production deployments, background clustering, crash recovery, and rolling zero-downtime reloads.

---

## 1. CLI Commands Reference

| Command | Description | Example |
|---|---|---|
| `rudy pm start <file.rdy>` | Launch script under high-availability supervisor | `rudy pm start server.rdy` |
| `rudy pm list` | Display all active worker instances and memory telemetry | `rudy pm list` |
| `rudy pm restart <id/all>` | Execute rolling zero-downtime restart | `rudy pm restart all` |
| `rudy pm stop <id/all>` | Send graceful SIGTERM shutdown | `rudy pm stop all` |
| `rudy pm logs <id>` | Stream aggregated output logs | `rudy pm logs 0` |

---

## 2. High-Availability Supervision

When started with `rudy pm start`, the supervisor:
1. Spawns child worker processes.
2. Monitors memory consumption against thresholds.
3. Automatically restarts workers upon unhandled exceptions or hardware signals (`on-failure` policy).
4. Enables seamless zero-downtime updates via socket handoff.

---

## 3. Production Example

```powershell
# Start production API server
.\build\Release\rudy.exe pm start main.rdy

# Check status
.\build\Release\rudy.exe pm list

# Rolling restart with 0 dropped connections
.\build\Release\rudy.exe pm restart all
```
