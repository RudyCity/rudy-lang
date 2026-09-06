---
name: rudy-mobile-and-crossplatform
description: >
  Panduan pengembangan dan deployment aplikasi mobile (Android / iOS), integrasi Flutter Engine,
  serta kompilasi cross-platform pada bahasa Rudy (RudyLang v7.7.0+ / v7.21.0+).
  Mencakup Flutter Engine Embedder & Platform Channels (import flutter), embedding Rudy runtime
  di Android via NDK/JNI, embedding di iOS via Swift/Objective-C frameworks,
  manajemen lifecycle mobile, thread safety, serta build pipeline cross-platform.
  Trigger ketika user menyebut: "rudy mobile", "rudy android", "rudy ios", "rudy flutter",
  "rudy dart", "rudy ndk", "rudy jni", "rudy cross platform", "aplikasi mobile rudy",
  "build apk rudy", "build ios rudy".
metadata:
  author: RudyCity
  version: "7.21.0"
  category: Mobile & Cross-Platform Development
---

# Rudy Mobile & Flutter Integration (`rudy-mobile-and-crossplatform`)

Rudy dirancang dengan footprint memori sangat ramping (<2MB runtime) sehingga sangat ideal untuk di-embed ke dalam aplikasi mobile **Android**, **iOS**, maupun aplikasi berbasis **Flutter / Dart**.

---

## 1. Flutter Engine Embedder & Platform Channel (`import flutter`)

Rudy v7.21.0 menyertakan jembatan komunikasi dua arah (*two-way platform channel*) dengan Flutter Engine:

### API:
- `flutter.is_available() -> bool`: Memeriksa ketersediaan runtime Flutter Embedder C.
- `flutter.Engine(app_bundle_path) -> Engine`: Menginisiasi instance Flutter Engine.
- `engine.is_running() -> bool`: Memeriksa status hidup Flutter UI.
- `engine.send_message(channel, data)`: Mengirim pesan data (dict/list/str) ke Dart Flutter.
- `engine.recv_message(channel) -> Value`: Menerima pesan balasan dari Flutter.

```rudy
import flutter

print("Flutter Engine Available:", flutter.is_available())

# 1. Inisialisasi Flutter Engine
engine = flutter.Engine("./flutter_assets")

# 2. Kirim Data State ke Flutter UI
payload = {
    "user_id": "usr_99812",
    "username": "RudyDeveloper",
    "balance": 150000.0,
    "theme": "dark"
}
engine.send_message("user_profile_sync", payload)
print("State dikirim ke Flutter Platform Channel.")

# 3. Baca Event Interaksi dari Flutter UI
event = engine.recv_message("user_profile_sync")
print("Menerima aksi dari Flutter:", event)
```

---

## 2. Embedding Rudy di Android (NDK & JNI)

Interpreter Rudy dapat dikompilasi sebagai shared library `.so` menggunakan Android NDK:

### Contoh JNI C Bridge (`rudy_jni.c`):
```c
#include <jni.h>
#include "rudy/vm.h"

JNIEXPORT jstring JNICALL
Java_com_rudycity_app_RudyBridge_executeRudyScript(JNIEnv *env, jobject thiz, jstring script) {
    const char *source = (*env)->GetStringUTFChars(env, script, NULL);
    
    // Inisialisasi VM & Jalankan Script
    initVM();
    InterpretResult result = interpret(source);
    freeVM();
    
    (*env)->ReleaseStringUTFChars(env, script, source);
    
    if (result == INTERPRET_OK) {
        return (*env)->NewStringUTF(env, "SUCCESS");
    } else {
        return (*env)->NewStringUTF(env, "ERROR");
    }
}
```

### Kotlin Caller (`MainActivity.kt`):
```kotlin
class RudyBridge {
    external fun executeRudyScript(script: String): String

    companion object {
        init {
            System.loadLibrary("rudy_runtime")
        }
    }
}
```

---

## 3. Embedding Rudy di iOS (Swift & Objective-C)

Rudy dapat dibundel sebagai Cocoa Touch Framework / XCFramework di Xcode:

### Swift Wrapper (`RudyRunner.swift`):
```swift
import Foundation
import RudyRuntime

public class RudyRunner {
    public static func run(script: String) -> Bool {
        initVM()
        let result = interpret(script)
        freeVM()
        return result == INTERPRET_OK
    }
}
```

---

## 4. Manajemen Memori & Thread Safety di Lingkungan Mobile

1. **Background Worker Threads**: Jalankan komputasi skrip Rudy di thread terpisah (Background Dispatch Queue / Coroutines) agar UI thread mobile tetap lancar pada 60/120 FPS.
2. **Low Memory Warnings**: Panggil `gc.collect()` saat menerima sinyal `onTrimMemory()` di Android atau `applicationDidReceiveMemoryWarning()` di iOS.
3. **Ukuran Binary Ramping**: Binary runtime Rudy yang di-strip hanya berukuran ~1.5 MB, sangat hemat bandwidth download pengguna.
