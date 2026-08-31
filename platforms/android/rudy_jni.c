#include rudy/rudy_embed.h
#include <jni.h>
#include <string.h>

JNIEXPORT jint JNICALL
Java_dev_rudylang_RudyVM_init(JNIEnv* env, jobject thiz) {
    (void)env; (void)thiz;
    rudy_init();
    return 0;
}

JNIEXPORT jint JNICALL
Java_dev_rudylang_RudyVM_eval(JNIEnv* env, jobject thiz, jstring code) {
    (void)thiz;
    const char* nativeCode = (*env)->GetStringUTFChars(env, code, 0);
    int res = rudy_eval(nativeCode);
    (*env)->ReleaseStringUTFChars(env, code, nativeCode);
    return res;
}

JNIEXPORT void JNICALL
Java_dev_rudylang_RudyVM_free(JNIEnv* env, jobject thiz) {
    (void)env; (void)thiz;
    rudy_free();
}