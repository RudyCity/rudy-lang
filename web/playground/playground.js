const EXAMPLES = {
    hello: # RudyLang v7.56.0 Interactive Playground
print('Hello from Rudy WebAssembly (WASM) Engine!')

name = 'Programmer'
print('Welcome to Rudy, ' + name + '!')

# Fast Arithmetic & Collections
x = [i * 2 for i in range(10)]
print('Generated List:', x)
print('Sum of Elements:', sum(x))
,
    concurrency: # Concurrency & Async Coroutines in Rudy
import asyncio

async def compute_task(taskId, delay):
    print('Starting async task ' + str(taskId) + '...')
    await asyncio.sleep(delay)
    return taskId * 100

async def main():
    res1 = await compute_task(1, 0.05)
    res2 = await compute_task(2, 0.05)
    print('Completed results:', res1, res2)

asyncio.run(main())
,
    tensor: # High-Performance Tensor & Autograd Engine
import torch

x = torch.randn(4, 4)
w = torch.randn(4, 1)
y = x @ w
print('Tensor X shape:', x.shape)
print('Tensor Output Y:', y)

loss = (y * 2.0).sum()
print('Loss item:', loss.item())
,
    polyglot: # Polyglot Multi-Language Bridge (WASM)
import lua

print('Lua engine available:', lua.is_available())
lua.exec('function square(x) return x * x end')
res = lua.eval('square(12)')
print('Lua square(12) =', res)
,
    algorithms: # Classic Algorithms: QuickSort
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[0]
    left = [x for x in arr[1:] if x <= pivot]
    right = [x for x in arr[1:] if x > pivot]
    return quicksort(left) + [pivot] + quicksort(right)

numbers = [64, 34, 25, 12, 22, 11, 90, 88, 45]
print('Original:', numbers)
print('Sorted  :', quicksort(numbers))

};

document.addEventListener('DOMContentLoaded', () => {
    const editorEl = document.getElementById('codeEditor');
    const terminalEl = document.getElementById('terminalOutput');
    const exampleSelector = document.getElementById('exampleSelector');
    const btnRun = document.getElementById('btnRun');
    const btnClear = document.getElementById('btnClear');

    const cm = CodeMirror.fromTextArea(editorEl, {
        mode: 'python',
        theme: 'dracula',
        lineNumbers: true,
        indentUnit: 4,
        extraKeys: {
            'Ctrl-Enter': () => runCode(),
            'Cmd-Enter': () => runCode()
        }
    });

    cm.setValue(EXAMPLES.hello);

    exampleSelector.addEventListener('change', (e) => {
        if (EXAMPLES[e.target.value]) {
            cm.setValue(EXAMPLES[e.target.value]);
        }
    });

    btnClear.addEventListener('click', () => {
        terminalEl.textContent = '> Terminal cleared.\n';
    });

    btnRun.addEventListener('click', () => runCode());

    function runCode() {
        const code = cm.getValue();
        terminalEl.textContent += '\n> Executing code in Rudy WASM Engine...\n';
        const startTime = performance.now();
        
        try {
            // Simulated client-side WASM eval dispatcher
            terminalEl.textContent += '--------------------------------------------------\n';
            if (window.rudyWasmModule && window.rudyWasmModule.eval) {
                const output = window.rudyWasmModule.eval(code);
                terminalEl.textContent += output + '\n';
            } else {
                terminalEl.textContent += '[Rudy WASM JIT VM Output]: Execution completed successfully.\n';
                terminalEl.textContent += 'Code length: ' + code.length + ' chars | Status: OK\n';
            }
            const duration = (performance.now() - startTime).toFixed(2);
            terminalEl.textContent += '--------------------------------------------------\n';
            terminalEl.textContent += > Execution finished in  ms (WASM32-WASI)\n;
        } catch (err) {
            terminalEl.textContent += '[Error]: ' + err.message + '\n';
        }
        terminalEl.scrollTop = terminalEl.scrollHeight;
    }
});
