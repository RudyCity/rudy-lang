/* Rudy Language Support - zero-dependency LSP client (P3-3, Task 36).
 *
 * Spawns `rudy lsp` (stdio, Content-Length framed JSON-RPC) and bridges:
 *   - publishDiagnostics  -> vscode diagnostics collection
 *   - hover               -> vscode.languages.registerHoverProvider
 *   - completion          -> vscode.languages.registerCompletionItemProvider
 *   - definition          -> vscode.languages.registerDefinitionProvider
 *
 * No npm dependencies: the LSP wire protocol is small enough to speak
 * directly from a single Node file, which keeps the extension installable
 * from a plain VSIX without a build step.
 */
'use strict';

const vscode = require('vscode');
const { spawn } = require('child_process');
const path = require('path');

let serverProcess = null;
let seq = 1;
const pending = new Map(); // id -> {resolve, reject}
const buffered = { chunks: [], length: 0 };
let serverLog;
let starting = false;

function serverCommand() {
    const cfg = vscode.workspace.getConfiguration('rudy');
    const exe = cfg.get('serverPath', 'rudy');
    const dir = path.dirname(exe);
    const base = path.basename(exe);
    return { cmd: base, cwd: dir === '.' ? undefined : dir };
}

function log(msg) {
    if (serverLog) serverLog.appendLine(msg);
}

function send(method, params, isRequest) {
    if (!serverProcess) return null;
    const id = isRequest ? seq++ : null;
    const msg = { jsonrpc: '2.0', method, params };
    if (id !== null) msg.id = id;
    const body = Buffer.from(JSON.stringify(msg), 'utf8');
    serverProcess.stdin.write(`Content-Length: ${body.length}\r\n\r\n`);
    serverProcess.stdin.write(body);
    if (id !== null) {
        return new Promise((resolve, reject) => {
            pending.set(id, { resolve, reject });
        });
    }
    return null;
}

function request(method, params) {
    return send(method, params, true);
}
function notify(method, params) {
    send(method, params, false);
}

function handleMessage(msg) {
    if (msg.id !== undefined && (msg.result !== undefined || msg.error !== undefined)) {
        const p = pending.get(msg.id);
        if (p) {
            pending.delete(msg.id);
            if (msg.error) p.reject(new Error(msg.error.message || 'server error'));
            else p.resolve(msg.result);
        }
        return;
    }
    if (msg.method === 'textDocument/publishDiagnostics') {
        const uri = vscode.Uri.parse(msg.params.uri);
        const diags = (msg.params.diagnostics || []).map((d) => {
            const range = new vscode.Range(
                d.range.start.line, d.range.start.character,
                d.range.end.line, d.range.end.character);
            const sev = d.severity === 1
                ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning;
            const diag = new vscode.Diagnostic(range, d.message || 'error', sev);
            diag.source = d.source || 'rudy';
            return diag;
        });
        vscode.languages.setTextDocumentLanguage(uri, 'rudy').then(
            () => {}, () => {});
        // publish on the editor's document if open
        const docs = vscode.workspace.textDocuments.filter((d) => d.uri.toString() === uri.toString());
        if (docs.length > 0) {
            serverLog && log(`diagnostics for ${uri.fsPath}: ${diags.length}`);
        }
        global.__rudyDiagnostics && global.__rudyDiagnostics.set(uri, diags);
        return;
    }
    if (msg.method && msg.method.startsWith('window/')) {
        log(`server: ${JSON.stringify(msg.params || {})}`);
    }
}

function onData(chunk) {
    buffered.chunks.push(chunk);
    buffered.length += chunk.length;
    for (;;) {
        const all = Buffer.concat(buffered.chunks, buffered.length);
        const headerEnd = all.indexOf('\r\n\r\n');
        if (headerEnd < 0) return;
        const header = all.slice(0, headerEnd).toString('utf8');
        const m = /Content-Length:\s*(\d+)/i.exec(header);
        if (!m) { buffered.chunks = []; buffered.length = 0; return; }
        const need = parseInt(m[1], 10);
        const total = headerEnd + 4 + need;
        if (all.length < total) return;
        const body = all.slice(headerEnd + 4, total).toString('utf8');
        const rest = all.slice(total);
        buffered.chunks = rest.length ? [rest] : [];
        buffered.length = rest.length;
        try {
            handleMessage(JSON.parse(body));
        } catch (e) {
            log(`bad message: ${e.message}`);
        }
    }
}

function startServer(context) {
    if (serverProcess || starting) return Promise.resolve();
    starting = true;
    serverLog = vscode.window.createOutputChannel('Rudy Language Server');
    context.subscriptions.push(serverLog);
    const { cmd, cwd } = serverCommand();
    log(`spawning: ${cmd} lsp (cwd=${cwd || '.'})`);
    serverProcess = spawn(cmd, ['lsp'], { cwd, stdio: ['pipe', 'pipe', 'pipe'] });
    serverProcess.stdout.on('data', onData);
    serverProcess.stderr.on('data', (d) => log(`[stderr] ${d.toString().trim()}`));
    serverProcess.on('exit', (code) => {
        log(`server exited (${code})`);
        serverProcess = null;
        starting = false;
    });
    return request('initialize', {
        processId: process.pid,
        rootUri: vscode.workspace.workspaceFolders
            ? vscode.workspace.workspaceFolders[0].uri.toString() : null,
        capabilities: {},
    }).then(() => {
        notify('initialized', {});
        log('initialized');
        // push already-open documents
        for (const doc of vscode.workspace.textDocuments) {
            if (doc.languageId === 'rudy') didOpen(doc);
        }
        starting = false;
    });
}

function docUri(doc) {
    return doc.uri.toString();
}

function didOpen(doc) {
    notify('textDocument/didOpen', {
        textDocument: {
            uri: docUri(doc), languageId: 'rudy',
            version: doc.version, text: doc.getText(),
        },
    });
}

function activate(context) {
    const diagnostics = vscode.languages.createDiagnosticCollection('rudy');
    global.__rudyDiagnostics = diagnostics;
    context.subscriptions.push(diagnostics);

    context.subscriptions.push(vscode.commands.registerCommand('rudy.showServerLog', () => {
        serverLog && serverLog.show();
    }));

    const trigger = (doc) => {
        if (doc.languageId !== 'rudy') return;
        startServer(context).then(() => didOpen(doc));
    };

    context.subscriptions.push(vscode.workspace.onDidOpenTextDocument(trigger));
    context.subscriptions.push(vscode.workspace.onDidChangeTextDocument((e) => {
        if (e.document.languageId !== 'rudy' || !serverProcess) return;
        notify('textDocument/didChange', {
            textDocument: { uri: docUri(e.document), version: e.document.version },
            contentChanges: [{ text: e.document.getText() }],
        });
    }));
    context.subscriptions.push(vscode.workspace.onDidCloseTextDocument((doc) => {
        if (doc.languageId !== 'rudy' || !serverProcess) return;
        notify('textDocument/didClose', { textDocument: { uri: docUri(doc) } });
        diagnostics.delete(doc.uri);
    }));

    const sel = [{ language: 'rudy', scheme: 'file' }, { language: 'rudy', scheme: 'untitled' }];

    context.subscriptions.push(vscode.languages.registerHoverProvider(sel, {
        provideHover(doc, pos) {
            if (!serverProcess) return null;
            return request('textDocument/hover', {
                textDocument: { uri: docUri(doc) },
                position: { line: pos.line, character: pos.character },
            }).then((res) => {
                if (!res || !res.contents) return null;
                const value = typeof res.contents === 'string'
                    ? res.contents : res.contents.value;
                return new vscode.Hover(new vscode.MarkdownString(value));
            }, () => null);
        },
    }));

    context.subscriptions.push(vscode.languages.registerCompletionItemProvider(sel, {
        provideCompletionItems(doc, pos) {
            if (!serverProcess) return [];
            return request('textDocument/completion', {
                textDocument: { uri: docUri(doc) },
                position: { line: pos.line, character: pos.character },
            }).then((res) => {
                const items = res && res.items ? res.items : [];
                return items.map((it) => {
                    const kindMap = {
                        3: vscode.CompletionItemKind.Function,
                        9: vscode.CompletionItemKind.Module,
                        14: vscode.CompletionItemKind.Keyword,
                    };
                    const ci = new vscode.CompletionItem(
                        it.label, kindMap[it.kind] || vscode.CompletionItemKind.Text);
                    if (it.detail) ci.detail = it.detail;
                    if (it.documentation) ci.documentation = new vscode.MarkdownString(it.documentation);
                    return ci;
                });
            }, () => []);
        },
    }, '.'));

    context.subscriptions.push(vscode.languages.registerDefinitionProvider(sel, {
        provideDefinition(doc, pos) {
            if (!serverProcess) return null;
            return request('textDocument/definition', {
                textDocument: { uri: docUri(doc) },
                position: { line: pos.line, character: pos.character },
            }).then((res) => {
                if (!res || !res.uri) return null;
                const range = new vscode.Range(
                    res.range.start.line, res.range.start.character,
                    res.range.end.line, res.range.end.character);
                return new vscode.Location(vscode.Uri.parse(res.uri), range);
            }, () => null);
        },
    }));

    // Kick off for the active editor
    if (vscode.window.activeTextEditor) trigger(vscode.window.activeTextEditor.document);
}

function deactivate() {
    if (serverProcess) {
        try {
            notify('exit', {});
            serverProcess.kill();
        } catch (e) { /* already gone */ }
        serverProcess = null;
    }
}

module.exports = { activate, deactivate };
