// The coding agent's workflows. No VS Code dependency: the editor supplies the tools, and every model call and
// tool call goes through the AIM-PRO gateway, which returns its result and its consumption.

// Offline by design: the gateway must be on this machine, and it forwards only to local models.
const LOOPBACK = ['127.0.0.1', 'localhost', '[::1]', '::1'];
const isLocal = url => { try { return LOOPBACK.includes(new URL(url).hostname); } catch (e) { return false; } };

class Gateway {
  constructor(url) {
    if (!isLocal(url)) throw new Error(`The gateway ${url} is not on this machine. The agent only works offline, through a local gateway.`);
    this.url = url.replace(/\/$/, '');
  }
  async status() {
    const r = await fetch(this.url + '/gateway/status');
    return r.json();
  }
  // Checks that the runtime and the models this task needs are on this machine before anything is sent.
  async requireOffline(models) {
    const st = await this.status();
    if (!st.offline) throw new Error(`The model runtime ${st.modelRuntime} is not a local one, or does not answer.`);
    const missing = models.filter(m => !st.models.includes(m));
    if (missing.length) throw new Error(`${missing.join(', ')} is not a local model. Local models: ${st.models.join(', ') || 'none'}.`);
    return st;
  }
  async post(path, body) {
    const r = await fetch(this.url + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || `gateway answered ${r.status}`);
    return j;
  }
}

// One workflow = one task the developer asked for. Each step is recorded as a ModelCall or a ToolCall of the workflow.
class Run {
  constructor(gw, session, workflow) { Object.assign(this, { gw, session, workflow, steps: [] }); }
  async chat(purpose, model, system, user, maxTokens = 400) {
    const r = await this.gw.post('/gateway/chat', { session: this.session, workflow: this.workflow, purpose, model, maxTokens,
      messages: [{ role: 'system', content: system }, { role: 'user', content: user }] });
    this.steps.push(r);
    return r.result;
  }
  async tool(name, input, fn) {
    const t0 = Date.now();
    const result = await fn();
    const r = await this.gw.post('/gateway/tool', { session: this.session, workflow: this.workflow, tool: name,
      durationMs: Date.now() - t0, input, result: String(result).slice(0, 4000) });
    this.steps.push(r);
    return result;
  }
}

const SYSTEM = 'You are a concise coding assistant inside an editor. Answer with code when code is asked for, without long explanations.';

// The tasks: which activity type of the coding model they are, and the steps they take.
const TASKS = {
  explain: { type: 'explain_code', label: 'Explain the selection',
    async run(r, ctx, m) {
      return r.chat('explain', m.small, SYSTEM, `Explain briefly what this ${ctx.language} code does:\n\n${ctx.selection}`, 250);
    } },
  writeTests: { type: 'write_tests', label: 'Write tests for the selection',
    async run(r, ctx, m) {
      const plan = await r.chat('plan the tests', m.small, SYSTEM,
        `List, in at most five short lines, the cases a unit test should cover for this ${ctx.language} code:\n\n${ctx.selection}`, 150);
      const file = await r.tool('readFile', ctx.file, () => ctx.tools.readFile());
      return r.chat('write the tests', m.small, SYSTEM,
        `Write ${ctx.language} unit tests for the selected code, covering these cases:\n${plan}\n\nSelected code:\n${ctx.selection}\n\nWhole file, for imports and names:\n${String(file).slice(0, 4000)}`, 500);
    } },
  fix: { type: 'fix_problem', label: 'Fix the reported problems',
    async run(r, ctx, m) {
      const problems = await r.tool('listProblems', ctx.file, () => ctx.tools.listProblems());
      const fix = await r.chat('propose a fix', m.large, SYSTEM,
        `The editor reports these problems:\n${problems || '(none reported)'}\n\nFix them in this ${ctx.language} code and return only the corrected code:\n\n${ctx.selection}`, 400);
      const check = await r.chat('check the fix', m.small, SYSTEM,
        `Does this corrected code still have any of these problems? Answer "ok" or name the remaining problem in one line.\nProblems:\n${problems}\n\nCode:\n${fix}`, 60);
      return `${fix}\n\n// Check: ${check.trim()}`;
    } },
  refactor: { type: 'refactor_code', label: 'Refactor the selection',
    async run(r, ctx, m) {
      return r.chat('refactor', m.large, SYSTEM, `Refactor this ${ctx.language} code for readability without changing its behaviour. Return only the code:\n\n${ctx.selection}`, 500);
    } },
  format: { type: 'format_code', label: 'Format the selection',
    async run(r, ctx, m) {
      return r.chat('format', m.small, SYSTEM, `Reformat this ${ctx.language} code. Return only the code:\n\n${ctx.selection}`, 300);
    } },
};

// A session uses one carbon intensity record (the grid of the configured region); a new region starts a new session.
async function ensureSession(gw, state, developer, workspace, region = 'FR') {
  if (state.session && state.region !== region) state.session = null;
  if (!state.session) { state.session = (await gw.post('/gateway/session', { developer, workspace, region })).id; state.region = region; }
  return state.session;
}

// Runs one task; returns the result text plus the consumption of the whole workflow and of each step.
async function runTask(gw, state, name, ctx, models, developer, region) {
  const task = TASKS[name];
  await gw.requireOffline([models.small, models.large]);
  const session = await ensureSession(gw, state, developer, ctx.workspace, region);
  const { workflow } = await gw.post('/gateway/workflow/start', { session, activityType: task.type, command: name,
    input: ctx.selection, file: ctx.file, language: ctx.language });
  const run = new Run(gw, session, workflow);
  const result = await task.run(run, ctx, models);
  const end = await gw.post('/gateway/workflow/end', { session, workflow, result });
  return { session, workflow, result, ...end };
}

// One chat message, streamed: the gateway records the editor's tool calls, recognises the task, then streams the answer of
// the chosen local model. onEvent receives {type: 'intent'}, {type: 'token', text} and finally {type: 'done', ...}.
async function chatTurn(gw, state, prompt, editor, tools, model, developer, onEvent = () => {}, region) {
  await gw.requireOffline([model]);
  const session = await ensureSession(gw, state, developer, (editor && editor.workspace) || '', region);
  const res = await fetch(gw.url + '/gateway/chat-turn', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session, prompt, model, editor, tools }) });
  if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.error || `gateway answered ${res.status}`); }
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = '', done = null;
  for (;;) {
    const { done: end, value } = await reader.read();
    if (end) break;
    buf += dec.decode(value, { stream: true });
    let k;
    while ((k = buf.indexOf('\n')) >= 0) {
      const ev = JSON.parse(buf.slice(0, k)); buf = buf.slice(k + 1);
      if (ev.type === 'error') throw new Error(ev.error);
      if (ev.type === 'done') done = { ...ev, session };
      onEvent(ev);
    }
  }
  if (!done) throw new Error('The gateway closed the stream before the answer was complete.');
  return done;
}

// Gives a proposed file the indentation of the file it replaces: tabs or spaces, and the file's indent width. A proposal
// indented by another unit (2 spaces for a 4-space file) is rescaled, but only when every indented line is a whole number
// of units, so alignment of continuation lines is never guessed. Returns { text, changed }.
function reindent(text, { insertSpaces = true, tabSize = 4, eol = '\n' } = {}) {
  const lines = String(text).replace(/\r\n/g, '\n').split('\n');
  const parsed = lines.map(l => { const w = l.match(/^[ \t]*/)[0]; return { n: w.replace(/\t/g, ' '.repeat(tabSize)).length, rest: l.slice(w.length), w }; });
  const ind = parsed.filter(p => p.rest && p.n).map(p => p.n);
  const unit = ind.length ? Math.min(...ind) : 0;
  const scale = unit && unit !== tabSize && [2, 3, 4, 8].includes(unit) && ind.every(n => n % unit === 0) ? tabSize / unit : 1;
  const out = parsed.map(p => {
    if (!p.rest) return '';
    const n = Math.round(p.n * scale);
    const w = insertSpaces ? ' '.repeat(n) : '\t'.repeat(Math.floor(n / tabSize)) + ' '.repeat(n % tabSize);
    return w + p.rest;
  });
  const result = out.join(eol);
  return { text: result, changed: result !== lines.join(eol), scaled: scale !== 1 ? { from: unit, to: tabSize } : null };
}

// The last fenced code block of a reply: the complete file the agent proposes, when it was asked to change the file.
function proposedFile(text) {
  const blocks = [...String(text).matchAll(/```[^\n`]*\n([\s\S]*?)```/g)];
  return blocks.length ? blocks[blocks.length - 1][1] : null;
}

function describe(end) {
  const c = end.consumption, mwh = v => (v * 1000).toFixed(1) + ' mWh';
  const g = end.grid, grid = g && g.gCO2PerKWh != null ? ` on the ${g.name} grid (${g.gCO2PerKWh} g/kWh${g.hour ? ' at ' + g.hour : ''}${g.estimated ? ', estimated' : ''}, Electricity Maps)` : '';
  const lines = [`${end.workflow}: ${mwh(c.energyWh || 0)} in total (${(c.confidence || 'none').toLowerCase()}), ${((c.co2g || 0) * 1000).toFixed(2)} mg CO2e${grid}`];
  for (const s of end.steps) lines.push(`  ${s.id} ${s.kind} ${s.purpose}${s.model ? ' on ' + s.model : ''}: ${mwh(s.consumption.energyWh || 0)} ${(s.consumption.confidence || '').toLowerCase()}`);
  for (const o of end.observations) lines.push(`  ${o.positive ? 'in favour' : 'to consider'}: ${o.text}`);
  return lines.join('\n');
}

module.exports = { Gateway, TASKS, runTask, chatTurn, proposedFile, reindent, describe, isLocal };
