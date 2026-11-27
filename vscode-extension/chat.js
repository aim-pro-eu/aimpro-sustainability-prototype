// The chat view: the developer talks to the local coding agent about the open file. Replies stream in; each shows what it
// cost and how sure the figure is. When the developer asks for a change, the agent proposes the whole updated file, which
// the developer reviews as a diff and applies (undoable with Cmd/Ctrl+Z). The page loads nothing from outside.
const vscode = require('vscode');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { Gateway, chatTurn, proposedFile, reindent } = require('./agent');

const SCHEME = 'aimpro-proposal';

class ChatView {
  constructor(state, cfg, onTurn) {
    Object.assign(this, { state, cfg, onTurn, proposals: {}, texts: new Map() });
    this.emitter = new vscode.EventEmitter();
  }

  register(context) {
    context.subscriptions.push(
      vscode.window.registerWebviewViewProvider('aimproAgent.chat', this, { webviewOptions: { retainContextWhenHidden: true } }),
      vscode.workspace.registerTextDocumentContentProvider(SCHEME, { provideTextDocumentContent: uri => this.texts.get(uri.toString()) || '',
        onDidChange: this.emitter.event }),
      vscode.window.onDidChangeActiveTextEditor(() => this.postFile()),
      vscode.languages.onDidChangeDiagnostics(() => this.postFile()),
      vscode.workspace.onDidChangeTextDocument(e => { const ed = vscode.window.activeTextEditor; if (ed && e.document === ed.document) this.postFile(); }));
  }

  resolveWebviewView(view) {
    this.view = view;
    view.webview.options = { enableScripts: true, localResourceRoots: [] };
    view.webview.html = this.html();
    view.webview.onDidReceiveMessage(m => this.receive(m).catch(e => this.post({ type: 'error', id: m.id, error: e.message })));
  }

  post(m) { if (this.view) this.view.webview.postMessage(m); }
  gw() { return new Gateway(this.cfg().get('gatewayUrl')); }

  // The file the chat is about: the active editor (a webview view does not change it).
  editor() {
    const ed = vscode.window.activeTextEditor;
    return ed && ed.document.uri.scheme !== SCHEME ? ed : null;
  }

  postFile() {
    const ed = this.editor();
    if (!ed) { this.post({ type: 'file', file: null }); return; }
    const d = ed.document, o = this.indent(ed);
    this.post({ type: 'file', file: vscode.workspace.asRelativePath(d.uri), language: d.languageId, lines: d.lineCount, tabSize: o.tabSize, insertSpaces: o.insertSpaces,
      problems: vscode.languages.getDiagnostics(d.uri).length, selection: ed.selection.isEmpty ? null : `${ed.selection.start.line + 1}-${ed.selection.end.line + 1}` });
  }

  // The open file's indentation, as VS Code detected it.
  indent(ed) {
    const o = ed.options, tabSize = typeof o.tabSize === 'number' ? o.tabSize : 4, insertSpaces = o.insertSpaces !== false;
    return { tabSize, insertSpaces, eol: ed.document.eol === vscode.EndOfLine.CRLF ? '\r\n' : '\n',
      text: insertSpaces ? `${tabSize} spaces` : 'tabs' };
  }

  async status() {
    try {
      const st = await this.gw().status();
      this.post({ type: 'status', st, region: this.cfg().get('region'), models: { small: this.cfg().get('smallModel'), large: this.cfg().get('largeModel') } });
    } catch (e) { this.post({ type: 'status', error: e.message }); }
  }

  // The editor's tools that gather the context. Each is timed and recorded by the gateway as a ToolCall of the turn.
  gather() {
    const ed = this.editor();
    if (!ed) return { editor: null, tools: [] };
    const d = ed.document, file = vscode.workspace.asRelativePath(d.uri), tools = [];
    let t0 = Date.now();
    const text = d.getText();
    tools.push({ tool: 'readActiveFile', durationMs: Date.now() - t0, input: file, result: `${d.lineCount} lines, ${text.length} characters` });
    t0 = Date.now();
    const problems = vscode.languages.getDiagnostics(d.uri).map(x => `line ${x.range.start.line + 1}: ${x.message}`).join('\n');
    tools.push({ tool: 'listProblems', durationMs: Date.now() - t0, input: file, result: problems || 'none' });
    const sel = ed.selection;
    return { tools, doc: d, opts: this.indent(ed), editor: { file, language: d.languageId, text, problems, workspace: vscode.workspace.name || '', indent: this.indent(ed).text,
      selection: sel.isEmpty ? null : d.getText(sel), selectionLines: sel.isEmpty ? null : `${sel.start.line + 1}-${sel.end.line + 1}` } };
  }

  async receive(m) {
    if (m.type === 'ready') { this.postFile(); await this.status(); }
    // Another grid: CO2 is computed with that grid's intensity record, in a new session.
    if (m.type === 'grid') {
      await this.cfg().update('region', m.region, vscode.ConfigurationTarget.Global);
      this.state.session = null;
      await this.status();
    }
    if (m.type === 'copy') { await vscode.env.clipboard.writeText(m.text); this.post({ type: 'copied', key: m.key }); }
    // A snippet from a reply, at the cursor of the open file, with the file's indentation and the cursor line's indent.
    if (m.type === 'insert') {
      const ed = this.editor();
      if (!ed) { this.post({ type: 'inserted', key: m.key, error: 'Open a file first.' }); return; }
      const o = this.indent(ed), pos = ed.selection.start;
      const base = ed.document.lineAt(pos.line).text.match(/^[ \t]*/)[0];
      // Dedent the snippet, give it the file's indentation, then the indentation of the cursor's line.
      const src = m.text.replace(/\n+$/, '').split('\n'), lead = l => l.match(/^[ \t]*/)[0];
      const width = l => lead(l).replace(/\t/g, ' '.repeat(o.tabSize)).length;
      const min = Math.min(...src.filter(l => l.trim()).map(width));
      const ded = src.map(l => ' '.repeat(Math.max(0, width(l) - min)) + l.slice(lead(l).length)).join('\n');
      const lines = reindent(ded, o).text.split(o.eol);
      const text = lines.map((l, k) => k === 0 ? l : (l ? base + l : l)).join(o.eol);
      const ok = await ed.edit(b => b.replace(ed.selection, text));
      await vscode.window.showTextDocument(ed.document, ed.viewColumn);
      this.post({ type: 'inserted', key: m.key, file: vscode.workspace.asRelativePath(ed.document.uri), error: ok ? null : 'VS Code refused the edit.' });
    }
    if (m.type === 'send') {
      const g = m.withFile ? this.gather() : { editor: null, tools: [] };
      const model = m.size === 'large' ? this.cfg().get('largeModel') : this.cfg().get('smallModel');
      const r = await chatTurn(this.gw(), this.state, m.text, g.editor, g.tools, model, this.cfg().get('developer'), ev => {
        if (ev.type === 'intent') this.post({ type: 'intent', id: m.id, name: ev.activityName, binding: ev.binding, editing: ev.editing });
        if (ev.type === 'token') this.post({ type: 'token', id: m.id, text: ev.text });
      }, this.cfg().get('region'));
      this.onTurn(r);
      this.post({ type: 'reply', id: m.id, r, sessionWh: this.state.totalWh });
      const raw = r.editing && g.doc ? proposedFile(r.result) : null;
      const fixed = raw != null ? reindent(raw, g.opts) : null, proposal = fixed && fixed.text;
      const same = (a, b) => a.replace(/\s+$/gm, '').trim() === b.replace(/\s+$/gm, '').trim();
      if (proposal && !same(proposal, g.doc.getText())) {
        const oldText = g.doc.getText(), newText = proposal.endsWith('\n') || !oldText.endsWith('\n') ? proposal : proposal + '\n';
        this.proposals[m.id] = { uri: g.doc.uri, version: g.doc.version, oldText, newText, file: g.editor.file, session: r.session, workflow: r.workflow };
        this.post({ type: 'proposal', id: m.id, file: g.editor.file, oldLines: g.doc.lineCount, newLines: newText.split('\n').length - 1,
          shorter: newText.length < 0.6 * oldText.length, indent: g.opts.text,
          reindented: fixed.scaled ? `${fixed.scaled.from} spaces` : g.opts.insertSpaces && /^\t/m.test(raw) ? 'tabs'
            : !g.opts.insertSpaces && /^ {2,}\S/m.test(raw) ? 'spaces' : null });
      }
    }
    if (m.type === 'review' && this.proposals[m.id]) {
      const p = this.proposals[m.id];
      const uri = vscode.Uri.parse(`${SCHEME}:/${p.workflow}/${p.file.split('/').pop()}`);
      this.texts.set(uri.toString(), p.newText);
      this.emitter.fire(uri);
      await vscode.commands.executeCommand('vscode.diff', p.uri, uri, `${p.file} ↔ agent's proposal (${p.workflow})`);
    }
    if (m.type === 'apply' && this.proposals[m.id]) {
      const p = this.proposals[m.id];
      const doc = await vscode.workspace.openTextDocument(p.uri);
      if (doc.version !== p.version) { this.post({ type: 'applied', id: m.id, error: `${p.file} changed after the agent read it. Ask again.` }); return; }
      const edit = new vscode.WorkspaceEdit();
      edit.replace(p.uri, new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length)), p.newText);
      const ok = await vscode.workspace.applyEdit(edit);
      if (ok) {
        await this.gw().post('/gateway/event', { session: p.session, workflow: p.workflow, kind: 'edit-applied' }).catch(() => {});
        await vscode.window.showTextDocument(doc, { preview: false });
        delete this.proposals[m.id];
      }
      this.post({ type: 'applied', id: m.id, file: p.file, error: ok ? null : 'VS Code refused the edit.' });
    }
  }

  // The page: its style and script are read from media/ and inlined under a nonce, so nothing is loaded from elsewhere.
  html() {
    const nonce = crypto.randomBytes(16).toString('base64');
    const read = f => fs.readFileSync(path.join(__dirname, 'media', f), 'utf8');
    return `<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'nonce-${nonce}'; script-src 'nonce-${nonce}';">
<style nonce="${nonce}">${read('chat.css')}</style></head><body>
<header id="head">
  <div id="status">Checking that everything runs on this machine…</div>
  <label id="gridrow" hidden>Grid <select id="grid" title="CO2 = energy × the carbon intensity of the hour of the call on this zone (Electricity Maps). Changing it starts a new session."></select></label>
</header>
<main id="log"><div id="examples"></div></main>
<footer>
  <div id="file">No file open.</div>
  <textarea id="prompt" rows="3" placeholder="Ask about the open file, or ask for a change. Ctrl or Cmd + Enter sends."></textarea>
  <div class="row">
    <select id="size" title="Model"><option value="small">small</option><option value="large">large</option></select>
    <label><input type="checkbox" id="withFile" checked> with the open file</label>
    <button id="send" class="act">Send</button>
  </div>
  <div id="total"></div>
</footer>
<script nonce="${nonce}">${read('chat-view.js')}</script></body></html>`;
  }
}

module.exports = { ChatView };
