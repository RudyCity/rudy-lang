# Mobile & Flutter Cross-Platform Runtime in RudyLang

RudyLang includes a native **`mobile`** and **`flutter`** bridge written in ANSI C (C11) that enables developers to build and run cross-platform applications targeting **Android, iOS, and Flutter UI** using Rudy scripts and direct platform channels.

> **Support tier:** T3 Best-effort — see [SUPPORT.md](../SUPPORT.md).
>
> **What is real vs. simulated:** `mobile.platform()`, `mobile.is_mobile()`,
> `mobile.battery_level()` and `mobile.screen_size()` read the host now —
> Windows uses `GetSystemPowerStatus` / `GetSystemMetrics` + `GetDpiForSystem`
> (Linux reads `/sys/class/power_supply/BAT0/capacity`). `battery_level()`
> returns `-1.0` and the screen metrics return `0` when the platform cannot
> report them. `mobile.show_toast()` / `mobile.vibrate()` remain no-ops on
> desktop, and `mobile.camera_capture()` **raises** — no camera backend (JNI,
> Media Foundation, V4L2) ships in this build. The Flutter bridge
> (`flutter.Engine`) keeps a real in-process two-way message queue but does not
> attach a Flutter embedder: `flutter.is_available()` now reports `False` unless a
> real Dart/Flutter SDK or engine embedder is found, and `Engine.is_running()`
> reflects the embedder. The message queue (`send_message`/`recv_message`) keeps
> working without it. `rudy main.dart` needs a real `dart` or `flutter` on `PATH`.

---

## ⚡ Key Highlights

* **Cross-Platform Device APIs**: Native device capabilities (Haptics, Battery, Toasts, Screen Metrics, Camera) abstracted into unified Rudy APIs.
* **Embedded Flutter Engine Bridge**: Run Flutter UI components alongside the Rudy bytecode VM with two-way binary message channels.
* **Direct CLI Launch**: Run `.dart` and mobile scripts directly using `rudy main.dart`.

---

## 📦 API Reference & Guide

### 1. Device Environment & Hardware APIs (`import mobile`)

```python
import mobile

# 1. Environment Detection
print("Platform Name :", mobile.platform())   # "android" / "ios" / "windows" / "linux" / "darwin"
print("Is Mobile     :", mobile.is_mobile())  # True / False

# 2. Battery & Power Telemetry
battery = mobile.battery_level()
print("Battery Level :", battery, "%")

# 3. Screen Metrics
screen = mobile.screen_size()
# keys: width, height, density (e.g. 1080, 2400, 3.0)
print("Screen Dimensions:", screen['width'], "x", screen['height'], "| Density:", screen['density'])

# 4. Native UI & Haptic Feedback
mobile.show_toast("Operation completed successfully!")
mobile.vibrate(duration_ms=100) # Trigger haptic feedback

# 5. Camera Capture
# photo = mobile.camera_capture()
```

---

### 2. Embedded Flutter Engine Bridge (`import flutter`)

```python
import flutter

# 1. Verify Flutter embedder availability
if flutter.is_available():
    # 2. Initialize embedded Flutter engine instance
    engine = flutter.Engine("./flutter_bundle")
    print("Flutter Engine Running:", engine.is_running()) # True

    # 3. Send structured data across Platform Channel to Flutter UI
    payload = {
        'action': 'UPDATE_USER_STATE',
        'user_id': 1042,
        'balance': 1500000.0,
        'theme': 'dark'
    }
    engine.send_message("rudy_state_channel", payload)

    # 4. Receive events or user gestures from Flutter UI
    event = engine.recv_message("rudy_state_channel")
    print("Received Gesture from Flutter UI:", event)
```

---

### 3. Real React Native Mobile Framework (`import react_native` / `js.require("react-native")`)

```python
import react_native as rn
import js

# 1. Environment & Framework Telemetry
print("React Native Available:", rn.is_available())
print("React Native Version  :", rn.version()) # "0.76.0"

# 2. Dimensions & Platform
platform = rn.Platform()
print("Target OS:", platform['OS']) # "android" / "ios" / "windows" / "macos" / "linux"

# 3. Create Styles using StyleSheet
styles = rn.StyleSheet({
    "container": {"flex": 1, "backgroundColor": "#0f172a", "padding": 20},
    "title": {"fontSize": 24, "color": "#38bdf8"}
})

# 4. Construct Component Layout Tree
header = rn.Text({"style": styles['styles']['title']}, "Rudy Mobile")
button = rn.Button({"title": "Click Me", "color": "#2563eb"})
app_view = rn.View({"style": styles['styles']['container']}, [header, button])

# 5. Polyglot JavaScript require('react-native')
js_rn = js.require("react-native")
print("JS React Native Version:", js_rn['version'])
```

---

### 4. Rudy Mobile CLI Toolchain (`rudy mobile`)

Rudy v7.56.0 includes a full mobile CLI toolchain:

```powershell
# 1. Initialize a new cross-platform mobile project
rudy mobile init my_mobile_app flutter

# 2. Compile and package native mobile binaries
rudy mobile build android --release
rudy mobile build ios --release

# 3. Generate cross-platform FFI bridge files
rudy mobile generate-bridges src/mobile_bridges
```

Generated Bridge Artifacts:
- **Android**: `RudyEngine.java` & `rudy_jni.c` (JNI C-Bridge)
- **iOS**: `RudyBridge.swift` & `RudyCBridge.h` (CocoaPods/SPM Framework)
- **Flutter**: `rudy_flutter_plugin.dart` (MethodChannels & BinaryMessenger)

---

## 🔗 See Also

* [`polyglot.md`](polyglot.md) — JavaScript, React JSX, React Native, and Flutter polyglot execution.
* [`wasm.md`](wasm.md) — WebAssembly runtime for web-based applications.
