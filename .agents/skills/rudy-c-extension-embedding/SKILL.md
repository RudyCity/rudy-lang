---
name: rudy-c-extension-embedding
description: >
  Panduan pengembangan modul ekstensi native C dan embedding interpreter
  bahasa Rudy (RudyLang v7.7.0+) ke dalam aplikasi host C/C++.
  Mencakup C API SDK (include/rudy/), penulisan fungsi native NativeFn,
  pendaftaran modul via registerBuiltin(), konversi tipe data C <-> Value/Obj*,
  aturan proteksi stack memory GC safety (push(OBJ_VAL(x))), error handling,
  serta contoh kode host embedding mandiri.
  Trigger ketika user menyebut: "rudy c extension", "embed rudy", "rudy native module",
  "rudy c api", "rudy registerbuiltin", "rudy embedding", "panggil c dari rudy",
  "integrasi c rudy", "c ffi rudy", "rudy c plugin", "tulis modul c rudy", "rudy c header".
metadata:
  author: RudyCity
  version: "7.7.0"
  category: Native Extensions & C FFI
---

# Rudy Native C Extensions & Host Embedding (`rudy-c-extension-embedding`)

Rudy dirancang dengan arsitektur C11 murni yang sangat mudah diintegrasikan dengan aplikasi C/C++ lainnya, baik sebagai interpreter tertanam (*embedded scripting engine*) maupun melalui pembuatan modul native extension.

---

## 1. Signature Native Function (`NativeFn`)

Semua fungsi C yang dapat dipanggil dari skrip Rudy memiliki tipe signature:

```c
typedef Value (*NativeFn)(int argCount, Value* args);
```

- `argCount`: Jumlah argumen yang dikirim pemanggil Rudy.
- `args`: Array pointer ke nilai `Value` argumen. `args[0]` adalah argumen pertama.
- **Return Value**: Harus mengembalikan `Value` yang valid (misal `INT_VAL(res)`, `BOOL_VAL(b)`, atau `NIL_VAL`).

---

## 2. Konversi Tipe Data C <-> Rudy `Value`

| Tipe Rudy | C ke Rudy `Value` | Rudy `Value` ke C |
|---|---|---|
| `int` | `INT_VAL(int64_t val)` | `AS_INT(val)` |
| `float` | `FLOAT_VAL(double val)` | `AS_FLOAT(val)` |
| `bool` | `BOOL_VAL(bool b)` | `AS_BOOL(val)` |
| `None` | `NIL_VAL` | `IS_NIL(val)` (cek tipe) |
| `str` | `OBJ_VAL(copyString(chars, len))` | `AS_STRING(val)->chars` |
| `list` | `OBJ_VAL(newList())` | `AS_LIST(val)` |
| `dict` | `OBJ_VAL(newDict())` | `AS_DICT(val)` |

---

## 3. ⚠️ Aturan Wajib Keselamatan Garbage Collector (GC Safety)

> [!CRITICAL]
> **Lindungi Objek Baru di Evaluasi Stack!**
> Kapan pun Anda mengalokasikan objek baru di heap (seperti `copyString`, `newList`, atau `newDict`), dorong objek tersebut ke stack VM menggunakan `push(OBJ_VAL(obj))` sebelum melakukan alokasi berikutnya.
> 
> Jika terjadi alokasi berikutnya dan GC Mark-and-Sweep terpicu, objek yang belum terdaftar di stack dapat dianggap sampah (*unreachable*) dan dibebaskan secara prematur. Setelah selesai, lakukan `pop()`.

```c
static Value nativeCreateUser(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) {
        runtimeError("create_user expects (name: str, age: int)");
        return NIL_VAL;
    }

    // 1. Alokasikan objek baru
    ObjDict* userDict = newDict();
    
    // 2. LINDUNGI DARI GC DENGAN PUSH KE STACK
    push(OBJ_VAL(userDict));

    // 3. Tambahkan data
    ObjString* keyName = copyString("name", 4);
    push(OBJ_VAL(keyName)); // Lindungi key
    dictSet(userDict, OBJ_VAL(keyName), args[0]);
    pop(); // pop keyName

    ObjString* keyAge = copyString("age", 3);
    push(OBJ_VAL(keyAge)); // Lindungi key
    dictSet(userDict, OBJ_VAL(keyAge), args[1]);
    pop(); // pop keyAge

    // 4. Pop userDict sebelum mengembalikannya
    pop();
    return OBJ_VAL(userDict);
}
```

---

## 4. Mendaftarkan Fungsi & Modul Native (`registerBuiltin`)

Gunakan fungsi `registerBuiltin(const char* name, NativeFn function)` di `src/builtin.c`:

```c
// Daftarkan fungsi global
registerBuiltin("my_c_function", nativeMyCFunction);

// Daftarkan fungsi dengan namespace modul
registerBuiltin("crypto.sha3", nativeSha3);
```

---

## 5. Embedding Interpreter Rudy di Aplikasi Host C/C++

Untuk menjalankan skrip Rudy dari program host C/C++ mandiri:

```c
#include <stdio.h>
#include "rudy/common.h"
#include "rudy/vm.h"

int main(int argc, char* argv[]) {
    // 1. Inisialisasi Virtual Machine Rudy
    initVM();

    // 2. Eksekusi kode sumber Rudy
    const char* source = 
        "name = 'Host C Application'\n"
        "print(f'Hello from Rudy embedded inside {name}!')\n"
        "total = sum([x * 2 for x in range(10)])\n"
        "print('Calculated sum in Rudy:', total)\n";

    InterpretResult result = interpret(source);

    if (result == INTERPRET_COMPILE_ERROR) {
        printf("Terjadi kesalahan kompilasi script Rudy!\n");
    } else if (result == INTERPRET_RUNTIME_ERROR) {
        printf("Terjadi kesalahan runtime script Rudy!\n");
    } else {
        printf("Script Rudy berhasil dieksekusi dengan sukses!\n");
    }

    // 3. Bersihkan memori dan shutdown VM
    freeVM();
    return 0;
}
```
