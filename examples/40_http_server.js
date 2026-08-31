// Example 40: Native Node.js-Compatible HTTP Server in RudyLang
// Statically-linked single binary executing JavaScript via embedded runtime

const http = require('http');
const url = require('url');

console.log("=== 1. Starting Rudy HTTP Server ===");
console.log("HTTP Status 200:", http.STATUS_CODES['200']);
console.log("Supported HTTP Methods:", http.METHODS);

const server = http.createServer((req, res) => {
    const parsedUrl = url.parse(req.url, true);
    console.log([HTTP]  );
    
    res.writeHead(200, {
        'Content-Type': 'application/json',
        'Server': 'Rudy-Node-Compat/1.0'
    });
    
    res.end(JSON.stringify({
        status: "ok",
        message: "Hello from RudyLang Single-Binary Node.js Replacement!",
        path: parsedUrl.pathname,
        timestamp: Date.now()
    }));
});

console.log("HTTP Server Instance:", server);
console.log("=== Example 40 HTTP Server Demo Ready ===");