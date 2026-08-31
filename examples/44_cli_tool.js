// Example 44: Node.js CLI Tool using process, path, and fs in RudyLang

const process = require('process');
const path = require('path');
const fs = require('fs');
const os = require('os');

console.log("=== Rudy Node.js CLI Environment ===");
console.log("OS Platform :", os.platform());
console.log("Architecture:", os.arch());
console.log("Process PID :", process.pid);
console.log("Current CWD :", process.cwd());
console.log("Path sep    :", path.sep);
console.log("Path join   :", path.join('src', 'node_compat.c'));
console.log("FS exists   :", fs.existsSync('include/rudy/common.h'));
console.log("=== CLI Tool Completed Successfully ===");