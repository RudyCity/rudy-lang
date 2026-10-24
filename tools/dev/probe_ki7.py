import io
t = open("src/ai/cuda_autograd.c", "rb").read().decode("utf-8", "replace")
i = t.find("g_cudaRoPEFwd(pX")
print("ROPE :", repr(t[i:i + 200]))
j = t.find("if (dx) dx->onGpu = true;")
print("RMSBW:", repr(t[j:j + 160]))
print("CRLF:", "\r\n" in t)
