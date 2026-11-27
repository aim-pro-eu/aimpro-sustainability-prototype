// Runs the coding agent's tasks against the gateway with the editor's tools replaced by plain functions.
// Usage: node test/run_workflows.js [task ...]   (default: every task)
const fs = require('fs');
const path = require('path');
const { Gateway, TASKS, runTask, describe } = require('../agent');

(async () => {
  const file = path.join(__dirname, '..', 'sample', 'inventory.py');
  const text = fs.readFileSync(file, 'utf8');
  const ctx = {
    selection: text.split('\n\n\n')[0], file: 'sample/inventory.py', language: 'python', workspace: 'sample',
    tools: {
      readFile: async () => text,
      listProblems: async () => 'line 4: "=+" assigns +x instead of adding to total (pylint: confusing-with-statement)',
    },
  };
  const gw = new Gateway(process.env.GATEWAY || 'http://127.0.0.1:8770');
  const state = {};
  const tasks = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(TASKS);
  for (const name of tasks) {
    const t0 = Date.now();
    const end = await runTask(gw, state, name, ctx, { small: 'gemma3:4b', large: 'qwen3.8:latest' }, 'developer-test');
    console.log(`\n== ${name} (${((Date.now() - t0) / 1000).toFixed(1)} s)\n${describe(end)}`);
    console.log('  conformance:', end.conformance.length ? end.conformance : 'all records conform');
    console.log('  result:', end.result.replace(/\s+/g, ' ').slice(0, 140));
  }
  console.log('\nsession', state.session);
})().catch(e => { console.error(e); process.exit(1); });
