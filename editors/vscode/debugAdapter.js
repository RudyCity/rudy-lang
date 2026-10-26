/* Rudy DAP bridge (P3-3, Task 36).
 *
 * VS Code spawns this file as the debug adapter for type "rudy". It is a
 * thin pass-through: `rudy dap <program>` already speaks the DAP base
 * protocol (Content-Length framing over stdio), so the bridge forwards
 * frames between VS Code and the rudy process and only synthesizes the
 * process-level bits VS Code expects that the server does not send.
 */
'use strict';

const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');

let rudyProc = null;

function framedWrite(stream, obj) {
    const body = Buffer.from(JSON.stringify(obj), 'utf8');
    stream.write(`Content-Length: ${body.length}\r\n\r\n`);
    stream.write(body);
}

function main() {
    const sessions = new Map(); // vscode-issued seq not needed; single session v1

    process.stdin.on('data', () => { /* handled by the framer below */ });

    // --- read DAP from VS Code (stdin) ---
    let buf = Buffer.alloc(0);
    process.stdin.on('data', (chunk) => {
        buf = Buffer.concat([buf, chunk]);
        for (;;) {
            const headerEnd = buf.indexOf('\r\n\r\n');
            if (headerEnd < 0) return;
            const header = buf.slice(0, headerEnd).toString('utf8');
            const m = /Content-Length:\s*(\d+)/i.exec(header);
            if (!m) return;
            const need = parseInt(m[1], 10);
            if (buf.length < headerEnd + 4 + need) return;
            const body = buf.slice(headerEnd + 4, headerEnd + 4 + need).toString('utf8');
            buf = buf.slice(headerEnd + 4 + need);
            let msg;
            try { msg = JSON.parse(body); } catch (e) { continue; }
            handleVsCodeMessage(msg);
        }
    });

    function handleVsCodeMessage(msg) {
        if (msg.type !== 'request') return;
        if (msg.command === 'initialize') {
            framedWrite(process.stdout, {
                seq: ++seqCounter, type: 'response', request_seq: msg.seq,
                success: true, command: 'initialize',
                body: {
                    supportsConfigurationDoneRequest: true,
                    supportsConditionalBreakpoints: false,
                    supportsEvaluateForHovers: false,
                    supportTerminateDebuggee: true,
                    supportsSetVariable: false,
                    exceptionBreakpointFilters: [],
                },
            });
            return;
        }
        if (msg.command === 'launch') {
            const program = msg.arguments && msg.arguments.program;
            if (!program || !fs.existsSync(program)) {
                framedWrite(process.stdout, {
                    seq: ++seqCounter, type: 'response', request_seq: msg.seq,
                    success: false, command: 'launch',
                    message: `program not found: ${program}`,
                });
                return;
            }
            const exe = (process.env.RUDY_SERVER_PATH || 'rudy').split(/[\\/]/).pop();
            const exeDir = (process.env.RUDY_SERVER_PATH || 'rudy').includes('/')
                ? path.dirname(process.env.RUDY_SERVER_PATH) : undefined;
            rudyProc = spawn(exe, ['dap', program], {
                cwd: exeDir || path.dirname(program),
                stdio: ['pipe', 'pipe', 'pipe'],
                env: Object.assign({}, process.env),
            });
            rudyProc.stderr.on('data', (d) => {
                const event = {
                    seq: ++seqCounter, type: 'event', event: 'output',
                    body: { category: 'stderr', output: d.toString() },
                };
                framedWrite(process.stdout, event);
            });
            rudyProc.stdout.on('data', onRudyData);
            rudyProc.on('exit', (code) => {
                framedWrite(process.stdout, {
                    seq: ++seqCounter, type: 'event', event: 'exited',
                    body: { exitCode: code === null ? 0 : code },
                });
                framedWrite(process.stdout, {
                    seq: ++seqCounter, type: 'event', event: 'terminated', body: {},
                });
            });
            framedWrite(process.stdout, {
                seq: ++seqCounter, type: 'response', request_seq: msg.seq,
                success: true, command: 'launch', body: {},
            });
            return;
        }
        // everything else goes straight to rudy
        if (rudyProc) framedWrite(rudyProc.stdin, msg);
        else {
            framedWrite(process.stdout, {
                seq: ++seqCounter, type: 'response', request_seq: msg.seq,
                success: false, command: msg.command, message: 'no debuggee running',
            });
        }
    }

    // --- read DAP from rudy (stdout) -> VS Code ---
    let rbuf = Buffer.alloc(0);
    function onRudyData(chunk) {
        rbuf = Buffer.concat([rbuf, chunk]);
        for (;;) {
            const headerEnd = rbuf.indexOf('\r\n\r\n');
            if (headerEnd < 0) return;
            const header = rbuf.slice(0, headerEnd).toString('utf8');
            const m = /Content-Length:\s*(\d+)/i.exec(header);
            if (!m) return;
            const need = parseInt(m[1], 10);
            if (rbuf.length < headerEnd + 4 + need) return;
            const body = rbuf.slice(headerEnd + 4, headerEnd + 4 + need);
            rbuf = rbuf.slice(headerEnd + 4 + need);
            try {
                const msg = JSON.parse(body.toString('utf8'));
                // pass through; events/responses already well-formed
                framedWrite(process.stdout, msg);
            } catch (e) { /* drop malformed */ }
        }
    }
}

let seqCounter = 0;
main();
