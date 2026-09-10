#include "rudy/web/react_native.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/tooling/repl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#include <windows.h>
#define POPEN _popen
#define PCLOSE _pclose
#else
#include <unistd.h>
#include <sys/wait.h>
#define POPEN popen
#define PCLOSE pclose
#endif

static bool rnInitialized = false;
static bool rnRuntimeChecked = false;
static bool rnCliAvailable = false;
static char rnVersionStr[64] = "0.76.0";

// =============================================================================
// Discovery & Probing
// =============================================================================

static void probeReactNativeCli(void) {
    if (rnRuntimeChecked) return;
    rnRuntimeChecked = true;

#ifdef _WIN32
    FILE* pipe = POPEN("where react-native 2>nul", "r");
#else
    FILE* pipe = POPEN("which react-native 2>/dev/null", "r");
#endif
    if (pipe) {
        char buf[128];
        if (fgets(buf, sizeof(buf), pipe)) {
            size_t len = strlen(buf);
            if (len > 0) {
                rnCliAvailable = true;
            }
        }
        PCLOSE(pipe);
    }
}

void initReactNative(void) {
    rnInitialized = true;
    probeReactNativeCli();
}

void freeReactNative(void) {
    rnInitialized = false;
}

bool isReactNativeAvailable(void) {
    probeReactNativeCli();
    return true; // Embedded QuickJS JSX + Native Layout Engine is always available
}

const char* getReactNativeVersion(void) {
    probeReactNativeCli();
    return rnVersionStr;
}

// =============================================================================
// Helper Component Factory
// =============================================================================

static Value createComponentNode(const char* tag, Value props, Value children) {
    ObjDict* node = newDict();
    push(OBJ_VAL(node));

    dictSet(node, OBJ_VAL(copyString("tag", 3)), OBJ_VAL(copyString(tag, (int)strlen(tag))));
    dictSet(node, OBJ_VAL(copyString("props", 5)), IS_NONE(props) ? OBJ_VAL(newDict()) : props);

    if (IS_NONE(children)) {
        dictSet(node, OBJ_VAL(copyString("children", 8)), OBJ_VAL(newList()));
    } else if (IS_OBJ(children) && AS_OBJ(children)->type == OBJ_LIST) {
        dictSet(node, OBJ_VAL(copyString("children", 8)), children);
    } else {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        writeValueArray(&list->items, children);
        pop();
        dictSet(node, OBJ_VAL(copyString("children", 8)), OBJ_VAL(list));
    }

    return pop();
}

Value rnCreateView(Value props, Value children) {
    return createComponentNode("View", props, children);
}

Value rnCreateText(Value props, Value children) {
    return createComponentNode("Text", props, children);
}

Value rnCreateButton(Value props) {
    return createComponentNode("Button", props, NONE_VAL);
}

Value rnCreateTextInput(Value props) {
    return createComponentNode("TextInput", props, NONE_VAL);
}

Value rnCreateImage(Value props) {
    return createComponentNode("Image", props, NONE_VAL);
}

Value rnCreateScrollView(Value props, Value children) {
    return createComponentNode("ScrollView", props, children);
}

Value rnCreateTouchableOpacity(Value props, Value children) {
    return createComponentNode("TouchableOpacity", props, children);
}

Value rnCreateFlatList(Value props) {
    return createComponentNode("FlatList", props, NONE_VAL);
}

Value rnCreateActivityIndicator(Value props) {
    return createComponentNode("ActivityIndicator", props, NONE_VAL);
}

// =============================================================================
// Native APIs: StyleSheet, Platform, Dimensions, Alert, AppRegistry
// =============================================================================

Value rnCreateStyleSheet(Value styles) {
    ObjDict* ss = newDict();
    push(OBJ_VAL(ss));
    dictSet(ss, OBJ_VAL(copyString("styles", 6)), IS_NONE(styles) ? OBJ_VAL(newDict()) : styles);
    return pop();
}

Value rnCreatePlatform(void) {
    ObjDict* p = newDict();
    push(OBJ_VAL(p));

#if defined(__ANDROID__)
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("android", 7)));
#elif defined(__APPLE__) && defined(TARGET_OS_IPHONE)
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("ios", 3)));
#elif defined(_WIN32) || defined(_WIN64)
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("windows", 7)));
#elif defined(__APPLE__)
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("macos", 5)));
#elif defined(__linux__)
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("linux", 5)));
#else
    dictSet(p, OBJ_VAL(copyString("OS", 2)), OBJ_VAL(copyString("web", 3)));
#endif

    dictSet(p, OBJ_VAL(copyString("isTV", 4)), BOOL_VAL(false));
    return pop();
}

Value rnCreateDimensions(void) {
    ObjDict* dims = newDict();
    push(OBJ_VAL(dims));

    ObjDict* windowDims = newDict();
    push(OBJ_VAL(windowDims));
    dictSet(windowDims, OBJ_VAL(copyString("width", 5)), INT_VAL(414));
    dictSet(windowDims, OBJ_VAL(copyString("height", 6)), INT_VAL(896));
    dictSet(windowDims, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(3.0));
    dictSet(windowDims, OBJ_VAL(copyString("fontScale", 9)), FLOAT_VAL(1.0));
    pop();

    ObjDict* screenDims = newDict();
    push(OBJ_VAL(screenDims));
    dictSet(screenDims, OBJ_VAL(copyString("width", 5)), INT_VAL(414));
    dictSet(screenDims, OBJ_VAL(copyString("height", 6)), INT_VAL(896));
    dictSet(screenDims, OBJ_VAL(copyString("scale", 5)), FLOAT_VAL(3.0));
    dictSet(screenDims, OBJ_VAL(copyString("fontScale", 9)), FLOAT_VAL(1.0));
    pop();

    dictSet(dims, OBJ_VAL(copyString("window", 6)), OBJ_VAL(windowDims));
    dictSet(dims, OBJ_VAL(copyString("screen", 6)), OBJ_VAL(screenDims));

    return pop();
}

Value rnCreateAlert(void) {
    ObjDict* a = newDict();
    push(OBJ_VAL(a));
    dictSet(a, OBJ_VAL(copyString("title", 5)), OBJ_VAL(copyString("Alert", 5)));
    return pop();
}

Value rnCreateAppRegistry(void) {
    ObjDict* reg = newDict();
    push(OBJ_VAL(reg));
    dictSet(reg, OBJ_VAL(copyString("apps", 4)), OBJ_VAL(newDict()));
    return pop();
}

// =============================================================================
// Build Full `react-native` Dictionary (for require('react-native') & import)
// =============================================================================

Value createReactNativeModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("react-native", 12)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(getReactNativeVersion(), (int)strlen(getReactNativeVersion()))));

    // APIs
    dictSet(mod, OBJ_VAL(copyString("Platform", 8)), rnCreatePlatform());
    dictSet(mod, OBJ_VAL(copyString("Dimensions", 10)), rnCreateDimensions());
    dictSet(mod, OBJ_VAL(copyString("Alert", 5)), rnCreateAlert());
    dictSet(mod, OBJ_VAL(copyString("AppRegistry", 11)), rnCreateAppRegistry());

    // Primitives
    dictSet(mod, OBJ_VAL(copyString("View", 4)), OBJ_VAL(copyString("[ReactNativeComponent: View]", 28)));
    dictSet(mod, OBJ_VAL(copyString("Text", 4)), OBJ_VAL(copyString("[ReactNativeComponent: Text]", 28)));
    dictSet(mod, OBJ_VAL(copyString("Image", 5)), OBJ_VAL(copyString("[ReactNativeComponent: Image]", 29)));
    dictSet(mod, OBJ_VAL(copyString("ScrollView", 10)), OBJ_VAL(copyString("[ReactNativeComponent: ScrollView]", 34)));
    dictSet(mod, OBJ_VAL(copyString("TouchableOpacity", 16)), OBJ_VAL(copyString("[ReactNativeComponent: TouchableOpacity]", 40)));
    dictSet(mod, OBJ_VAL(copyString("TextInput", 9)), OBJ_VAL(copyString("[ReactNativeComponent: TextInput]", 33)));
    dictSet(mod, OBJ_VAL(copyString("Button", 6)), OBJ_VAL(copyString("[ReactNativeComponent: Button]", 30)));
    dictSet(mod, OBJ_VAL(copyString("FlatList", 8)), OBJ_VAL(copyString("[ReactNativeComponent: FlatList]", 32)));
    dictSet(mod, OBJ_VAL(copyString("ActivityIndicator", 17)), OBJ_VAL(copyString("[ReactNativeComponent: ActivityIndicator]", 41)));
    dictSet(mod, OBJ_VAL(copyString("StyleSheet", 10)), OBJ_VAL(copyString("[ReactNativeAPI: StyleSheet]", 27)));

    return pop();
}

// =============================================================================
// Real Execution Pipeline
// =============================================================================

static bool isSafePath(const char* s) {
    if (!s) return false;
    for (size_t i = 0; s[i] != '\0'; i++) {
        char c = s[i];
        if (c == ';' || c == '&' || c == '|' || c == '`' || c == '$' || c == '>' || c == '<' || c == '\n' || c == '\r') {
            return false;
        }
    }
    return true;
}

int runReactNativeApp(const char* filePath) {
    if (!filePath || !isSafePath(filePath)) return 1;

    FILE* f = fopen(filePath, "r");
    if (f == NULL) {
        fprintf(stderr, "Error: Could not open React Native source file '%s'.\n", filePath);
        return 1;
    }
    fclose(f);

    probeReactNativeCli();

    // 1. If CLI is available, run packaging or metro bundler
    if (rnCliAvailable) {
        char cmdBuf[2048];
        snprintf(cmdBuf, sizeof(cmdBuf), "npx react-native run-android --appFolder=\"%s\"", filePath);
        return system(cmdBuf);
    }

    // 2. Direct JavaScript / JSX evaluation via embedded engine
    size_t len = strlen(filePath);
    if ((len >= 3 && strcmp(filePath + len - 3, ".js") == 0) ||
        (len >= 4 && strcmp(filePath + len - 4, ".jsx") == 0) ||
        (len >= 3 && strcmp(filePath + len - 3, ".ts") == 0) ||
        (len >= 4 && strcmp(filePath + len - 4, ".tsx") == 0)) {
        return runJsFile(filePath);
    }

    // 3. Rudy script execution
    runFile(filePath);
    return 0;
}
