// VS Code side of the coding agent: commands, the editor's tools, and a status bar entry showing the consumption.
const vscode = require('vscode');
const { Gateway, TASKS, runTask, describe } = require('./agent');
const { ChatView } = require('./chat');

function activate(context) {
  const state = { session: null, totalWh: 0 };
  const out = vscode.window.createOutputChannel('AIM-PRO coding agent');
  const bar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  bar.command = 'aimproAgent.menu';
  bar.text = '$(pulse) Agent';
  bar.tooltip = 'Coding agent: choose a task. Every call is measured by the AIM-PRO gateway.';
  bar.show();

  const cfg = () => vscode.workspace.getConfiguration('aimproAgent');

  // Says, on start, whether everything the agent uses runs on this machine.
  (async () => {
    try {
      const st = await new Gateway(cfg().get('gatewayUrl')).status();
      const g = (st.grids || []).find(x => x.region === cfg().get('region'));
      bar.tooltip = st.offline
        ? `Offline: models run on this machine (${st.models.join(', ')}); energy ${st.measurement}.` + (g ? ` CO2 from the hourly carbon intensity of the ${g.name} grid (Electricity Maps)${g.gCO2PerKWh != null ? ', ' + g.gCO2PerKWh + ' g/kWh now' : ''}.` : '') + (st.refusedRemoteModels.length ? ` Remote models refused: ${st.refusedRemoteModels.join(', ')}.` : '')
        : `Not offline: the model runtime ${st.modelRuntime} is not local or does not answer. Tasks are refused.`;
      bar.text = st.offline ? '$(pulse) Agent (offline)' : '$(warning) Agent';
    } catch (e) {
      bar.text = '$(warning) Agent';
      bar.tooltip = 'The AIM-PRO gateway does not answer: ' + e.message;
    }
  })();

  const editorContext = () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed) throw new Error('Open a file first.');
    const doc = ed.document;
    const selection = ed.selection.isEmpty ? doc.getText() : doc.getText(ed.selection);
    return {
      selection: selection.slice(0, 6000), file: vscode.workspace.asRelativePath(doc.uri), language: doc.languageId,
      workspace: vscode.workspace.name || '',
      tools: {
        readFile: async () => doc.getText(),
        listProblems: async () => vscode.languages.getDiagnostics(doc.uri)
          .map(d => `line ${d.range.start.line + 1}: ${d.message}`).join('\n'),
      },
    };
  };

  async function run(name) {
    let ctx;
    try { ctx = editorContext(); } catch (e) { vscode.window.showWarningMessage(e.message); return; }
    const gw = new Gateway(cfg().get('gatewayUrl'));
    const models = { small: cfg().get('smallModel'), large: cfg().get('largeModel') };
    bar.text = `$(sync~spin) ${TASKS[name].label}…`;
    try {
      const end = await runTask(gw, state, name, ctx, models, cfg().get('developer'), cfg().get('region'));
      state.totalWh += end.consumption.energyWh || 0;
      bar.text = `$(pulse) ${((end.consumption.energyWh || 0) * 1000).toFixed(1)} mWh · session ${(state.totalWh * 1000).toFixed(1)} mWh`;
      bar.tooltip = describe(end);
      out.appendLine(`\n== ${TASKS[name].label} (${ctx.file})`);
      out.appendLine(describe(end));
      if (end.conformance && end.conformance.length) out.appendLine('  model records not conforming: ' + end.conformance.join('; '));
      const result = await vscode.workspace.openTextDocument({ content: end.result, language: ctx.language });
      await vscode.window.showTextDocument(result, vscode.ViewColumn.Beside, true);
      out.show(true);
    } catch (e) {
      bar.text = '$(pulse) Agent';
      vscode.window.showErrorMessage('Coding agent: ' + e.message + ' Is the AIM-PRO server running?');
    }
  }

  // The chat, in its own view of the activity bar. It shares the session and the running total with the tasks.
  const chat = new ChatView(state, cfg, r => {
    state.totalWh += r.consumption.energyWh || 0;
    bar.text = `$(pulse) ${((r.consumption.energyWh || 0) * 1000).toFixed(1)} mWh · session ${(state.totalWh * 1000).toFixed(1)} mWh`;
    out.appendLine(`\n== Chat: ${r.activityName} (${r.workflow}, ${r.model}): ${((r.consumption.energyWh || 0) * 1000).toFixed(1)} mWh ${(r.consumption.confidence || '').toLowerCase()}`);
  });
  chat.register(context);
  context.subscriptions.push(vscode.commands.registerCommand('aimproAgent.openChat', () => vscode.commands.executeCommand('aimproAgent.chat.focus')));

  for (const name of Object.keys(TASKS)) context.subscriptions.push(vscode.commands.registerCommand('aimproAgent.' + name, () => run(name)));
  context.subscriptions.push(vscode.commands.registerCommand('aimproAgent.menu', async () => {
    const pick = await vscode.window.showQuickPick(Object.entries(TASKS).map(([k, t]) => ({ label: t.label, description: t.type, k })),
      { placeHolder: 'Task for the coding agent (its consumption is measured)' });
    if (pick) run(pick.k);
  }));
  context.subscriptions.push(vscode.commands.registerCommand('aimproAgent.openSession', () => {
    if (!state.session) { vscode.window.showInformationMessage('No task has run in this window yet.'); return; }
    vscode.env.openExternal(vscode.Uri.parse(`${cfg().get('gatewayUrl')}/coding.html?session=${state.session}`));
  }));
  context.subscriptions.push(bar, out);
}

function deactivate() {}

module.exports = { activate, deactivate };
