---
name: rudy-polyglot-and-web
description: >
  Panduan ekosistem Polyglot Web, JavaScript/TypeScript runtime, Server-Side Rendering (SSR),
  WebSocket Server, WebGPU, WebAssembly, dan Native 2D GUI pada bahasa Rudy (RudyLang v7.7.0+ / v7.21.0+).
  Mencakup modul JS engine (import js, V8, QuickJS, Bun-style evaluation), React JSX VDOM parsing,
  render_to_string / SSR, Node.js module shims (fs, path, events), RFC 6455 WebSocket Server
  (import websocket), WebGPU compute backend, WebAssembly engine (import wasm), serta zero-dependency
  Native 2D Canvas GUI (import gui).
  Trigger ketika user menyebut: "rudy polyglot", "rudy js", "rudy javascript", "rudy typescript",
  "rudy v8", "rudy quickjs", "rudy bun", "rudy websocket", "rudy ssr", "rudy fullstack",
  "rudy webgpu", "rudy wasm", "rudy gui", "rudy react", "rudy jsx", "rudy web",
  "rudy python", "rudy py", "rudy cpython", "rudy pypi", "rudy numpy".
metadata:
  author: RudyCity
  version: "7.21.0"
  category: Polyglot Web & Fullstack Runtime
---

# Rudy Polyglot & Fullstack Web Runtime (`rudy-polyglot-and-web`)

Rudy v7.21.0 menyediakan engine polyglot terpadu dalam satu binary mandiri: mengeksekusi JavaScript/TypeScript, me-render komponen React JSX secara SSR, streaming real-time via WebSocket, dan merender window native 2D GUI 60 FPS.

---

## 1. Polyglot JavaScript Engine (`import js`)

Mengeksekusi kode JavaScript secara instan dan mengonversi tipe data JS <-> Rudy secara otomatis:

### API:
- `js.is_available() -> bool`: Cek status runtime JS (V8 / QuickJS).
- `js.eval(code_str) -> Value`: Eksekusi ekspresi/skrip JavaScript.
- `js.eval_jsx(jsx_str) -> dict`: Parsing string React JSX menjadi struktur Virtual DOM (`VNode`).
- `js.render_to_string(vdom) -> str`: Render VNode menjadi string HTML production.
- `js.ssr(jsx_str) -> str`: Satu baris helper JSX ke HTML markup.
- `js.require(module_name) -> dict`: Memuat shim modul Node.js (`fs`, `path`, `events`, `crypto`).

```rudy
import js

# 1. Evaluasi Ekspresi JS
result = js.eval("Array.from({length: 5}, (_, i) => i * 10)")
print("Hasil JS Array:", result)  # [0, 10, 20, 30, 40]

# 2. Evaluasi Objek JSON & Fungsi JS
user = js.eval("({ name: 'Rudy User', getWelcome() { return 'Halo dari JS Engine!'; } })")
print("User Name:", user["name"])

# 3. Node.js Module Shim Interop
fs_shim = js.require("fs")
path_shim = js.require("path")
print("Path separator:", path_shim["sep"])
```

---

## 2. Server-Side Rendering (SSR) Komponen React JSX

Rudy dapat me-render komponen JSX langsung di server tanpa memerlukan NodeJS eksternal:

```rudy
import js

jsx_code = """
<div class="card shadow-lg">
    <h2 class="title">Rudy High-Performance SSR</h2>
    <p class="desc">Rendered in pure C under 0.05ms.</p>
    <button class="btn btn-primary" onClick={handleClick}>Checkout Now</button>
</div>
"""

# Ubah JSX menjadi HTML string
html = js.ssr(jsx_code)
print("Generated HTML Markup:")
print(html)
```

---

## 3. Native RFC 6455 WebSocket Server (`import websocket`)

Menyediakan real-time full-duplex communication server untuk aplikasi chat, dashboard, dan streaming:

### API:
- `websocket.Server(host, port) -> Server`: Membuat WebSocket server listener.
- `server.is_running() -> bool`: Status server.
- `server.broadcast(message)`: Mengirim pesan ke seluruh client web dan mobile yang terkoneksi.
- `server.recv() -> dict / str`: Mengambil pesan client yang masuk dari antrean.
- `server.close()`: Menutup server.

```rudy
import websocket
import time

ws = websocket.Server("0.0.0.0", 8080)
print("WebSocket Server aktif di ws://0.0.0.0:8080")

# Loop broadcast event
for i in range(5):
    time.sleep(1.0)
    event_payload = f'{{"event": "METRICS_UPDATE", "cpu_usage": {30 + i * 2}, "timestamp": {time.time()}}}'
    ws.broadcast(event_payload)
    print(f"Broadcasted event #{i + 1}")

ws.close()
```

---

## 4. Standalone Native 2D Canvas GUI (`import gui`)

Rudy menyertakan engine GUI 2D vector mandiri zero-dependency untuk membuat aplikasi desktop native 60 FPS:

```rudy
import gui

# Buat Window Native
win = gui.Window("Rudy Enterprise Dashboard", 800, 600)

while win.is_open():
    # Gambar Background Card
    win.draw_rect(50, 50, 700, 500, "#0F172A")
    
    # Gambar Header & Teks
    win.draw_text("Rudy Native 2D GUI Engine", 80, 100, 24, "#38BDF8")
    win.draw_text("Status: System Online (60 FPS)", 80, 140, 16, "#22C55E")
    
    # Gambar Tombol Aksi
    win.draw_rect(80, 200, 160, 45, "#6366F1")
    win.draw_text("Execute Task", 105, 228, 16, "#FFFFFF")
    
    # Render Framebuffer ke Display
    win.render()
    win.poll_events()
```

---

## 5. WebAssembly & WebGPU Compute

- **WebAssembly Engine (`import wasm`)**: Memuat dan mengeksekusi modul bytecode `.wasm` native dari C/Rust.
- **WebGPU Backend (`import webgpu`)**: Menjalankan compute shader WGSL lintas platform browser & desktop.

---

## 6. Dynamic CPython Polyglot Bridge & PyPI Interop (`import py` / `import python`)

Rudy menyediakan loader CPython dinamis untuk berinteraksi langsung dengan ekosistem dan pustaka Python nyata dari sistem host (NumPy, Requests, Pandas, Torch, Math, dll.) dengan sintaksis alami:

### Fitur & Kemampuan:
- **Direct Dot Notation**: Panggil method atau baca atribut langsung pada modul dan objek Python (`math.sqrt(144)`, `requests.get(...)`, `resp.status_code`, `resp.ok`).
- **Subscript Indexing & In-Place Mutation**: Akses indeks (`arr[0]`, `arr[-1]`) dan mutasi langsung (`arr[0] = 999`) pada array NumPy, DataFrame, dan koleksi Python.
- **Iterasi Native & len()**: Loop `for item in arr:` dan `len(arr)` bekerja langsung pada objek Python/NumPy.
- **Keyword Arguments (`kwargs`)**: `py.call_kw(func, args, kwargs)`.
- **Refleksi Objek**: `py.dir(obj)` mengekstrak daftar atribut dan method sebagai list Rudy.
- **Tensor Bridge**: Konversi dua arah Rudy `ObjTensor` ↔ NumPy `ndarray` via `py.to_tensor()` dan `py.from_tensor()`.
- **Statement & Script Execution (`py.exec`)**: Eksekusi skrip/statement Python multi-baris; mengembalikan hasil evaluasi ekspresi terakhir secara otomatis (atau representasi string fallback jika objek non-primitif).
- **Propagasi Exception**: Error CPython presisi via `PyErr_Fetch` (misal `math domain error`, `ZeroDivisionError`, traceback dengan nomor baris).

```rudy
import py

np = py.import_module("numpy")
arr = np.array([100, 200, 300, 400])

print("Sum:", arr.sum())         # 1000
print("First:", arr[0])          # 100
arr[0] = 999
print("Length:", len(arr))       # 4

for val in arr:
    print("item ->", val)

# Panggil fungsi ber-kwargs
py.exec("def build_user(name, role='user'): return f'{name}: {role}'")
print(py.call_kw("build_user", ["Alice"], {"role": "admin"}))
```

