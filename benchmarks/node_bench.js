// ==============================================================================
// Node.js Benchmark Suite for Comparative Analysis with Rudy
// ==============================================================================

const fs = require('fs');
const process = require('process');

console.log("NODE_BENCH_START");

// 1. Recursive Fibonacci (fib(32))
function fib(n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

let t0 = performance.now();
let fib_res = fib(32);
let t_fib = (performance.now() - t0) / 1000.0;
console.log(`BENCH_FIB:${t_fib.toFixed(4)}:${fib_res}`);

// 2. Heavy JSON Parse and Stringify (100,000 iterations)
let data = { id: 101, name: "Rudy Programmer", scores: [98, 95, 100], active: true };
t0 = performance.now();
for (let i = 0; i < 100000; i++) {
    let s = JSON.stringify(data);
    let d = JSON.parse(s);
}
let t_json = (performance.now() - t0) / 1000.0;
console.log(`BENCH_JSON:${t_json.toFixed(4)}`);

// 3. Array Sorting (QuickSort 50,000 elements)
let arr = [];
for (let i = 0; i < 50000; i++) {
    arr.push((i * 37 + 13) % 50000);
}

function quicksort(items) {
    if (items.length <= 1) return items;
    let mid = Math.floor(items.length / 2);
    let pivot = items[mid];
    let less = [];
    let greater = [];
    for (let i = 0; i < items.length; i++) {
        if (i === mid) continue;
        if (items[i] <= pivot) less.push(items[i]);
        else greater.push(items[i]);
    }
    return quicksort(less).concat([pivot], quicksort(greater));
}

t0 = performance.now();
let sorted_arr = quicksort(arr);
let t_sort = (performance.now() - t0) / 1000.0;
console.log(`BENCH_SORT:${t_sort.toFixed(4)}:${sorted_arr.length}`);

// 4. Regex Pattern Search and Replace (100,000 iterations)
let sample_text = "Order #12345: item XYZ-9988 priced at $199.99 for user_456";
t0 = performance.now();
for (let i = 0; i < 100000; i++) {
    let m = sample_text.match(/XYZ-\d+/);
    let res_str = sample_text.replace(/\$\d+\.\d+/, "$0.00");
}
let t_regex = (performance.now() - t0) / 1000.0;
console.log(`BENCH_REGEX:${t_regex.toFixed(4)}`);

// 5. File I/O Bulk Write & Read (20,000 records)
t0 = performance.now();
let writeContent = "";
for (let i = 0; i < 20000; i++) {
    writeContent += `Record #${i}: benchmark payload data line\n`;
}
fs.writeFileSync("bench_tmp_node.txt", writeContent, "utf8");

let readContent = fs.readFileSync("bench_tmp_node.txt", "utf8");
let lines_count = readContent.split('\n').filter(l => l.length > 0).length;
let t_io = (performance.now() - t0) / 1000.0;
console.log(`BENCH_IO:${t_io.toFixed(4)}:${lines_count}`);

// 6. Memory Telemetry
let mem = process.memoryUsage();
let rss_mb = mem.rss / (1024.0 * 1024.0);
console.log(`BENCH_MEM:${rss_mb.toFixed(2)}:${rss_mb.toFixed(2)}`);

console.log("NODE_BENCH_END");
