// Example 45: CommonJS require() & EventEmitter in RudyLang

const events = require('events');
const util = require('util');
const crypto = require('crypto');

console.log("=== Rudy CommonJS Module System ===");
console.log("Events EventEmitter:", events.EventEmitter);
console.log("Util format test    :", util.format("Hello %s (code %d)", "World", 42));
console.log("Crypto UUID         :", crypto.randomUUID());
console.log("=== Module System Example Done ===");