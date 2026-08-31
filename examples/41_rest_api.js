// Example 41: REST API with Query & Body Parsing in Rudy Node.js Runtime

const http = require('http');
const url = require('url');
const querystring = require('querystring');

console.log("=== 1. Rudy Node.js REST API Example ===");

const users = [
    { id: 1, name: "Alice", role: "Developer" },
    { id: 2, name: "Bob", role: "Designer" }
];

console.log("Registered In-Memory Users:", users);
console.log("Querystring parse test:", querystring.parse("name=Rudy&version=7.23.0"));
console.log("=== REST API Server Configured ===");