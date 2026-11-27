// The chat page inside VS Code. It renders the agent's replies (paragraphs, lists, inline code and code blocks with line
// numbers, indentation guides and token colours) and talks to the extension by messages only.
const api = acquireVsCodeApi();
const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const mwh = v => (v * 1000).toFixed(1) + ' mWh';
const mg = v => (v * 1000).toFixed(2) + ' mg CO2e';
const nearEnd = () => { const l = $('#log'); return l.scrollHeight - l.scrollTop - l.clientHeight < 60; };
const toEnd = () => { $('#log').scrollTop = $('#log').scrollHeight; };

let n = 0, keys = 0, turns = {}, file = null, fileLang = '', tab = 4, grids = [];
const blocks = {};   // key -> code text, for Copy and Insert

// ------------------------------------------------------------------ syntax colours

const KW = {
  py: 'False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case self cls',
  c: 'abstract async await boolean break case catch char class const continue default delete do double else enum export extends false final finally float fn for func function go if impl implements import in instanceof int interface let long match mod mut namespace new null package private protected pub public readonly return self static struct super switch this throw throws true try type typeof undefined use var void while with yield',
  sh: 'if then else elif fi for while do done case esac in function return local export echo exit',
};
function family(lang) {
  const l = (lang || '').toLowerCase();
  if (/^(py|python|python3)$/.test(l)) return 'py';
  if (/^(js|javascript|jsx|ts|typescript|tsx|java|c|h|cpp|c\+\+|cc|cs|csharp|go|rust|rs|kotlin|kt|swift|php|scala|dart)$/.test(l)) return 'c';
  if (/^(sh|bash|zsh|shell|console)$/.test(l)) return 'sh';
  return '';
}
// Colours one line; `st` carries an open triple-quoted string or block comment to the next line.
function colour(line, fam, st) {
  const out = [], push = (cls, t) => { if (t) out.push(cls ? [cls, t] : [null, t]); };
  const kw = new Set((KW[fam] || '').split(' '));
  let i = 0;
  if (st.open) {
    const end = line.indexOf(st.open, 0);
    if (end < 0) { push(st.cls, line); return out; }
    push(st.cls, line.slice(0, end + st.open.length)); i = end + st.open.length; st.open = null;
  }
  while (i < line.length) {
    const rest = line.slice(i);
    let m;
    if ((fam === 'py' || fam === 'sh') && rest[0] === '#') { push('com', rest); break; }
    if (fam === 'c' && rest.startsWith('//')) { push('com', rest); break; }
    if (fam === 'c' && rest.startsWith('/*')) {
      const end = rest.indexOf('*/', 2);
      if (end < 0) { push('com', rest); st.open = '*/'; st.cls = 'com'; break; }
      push('com', rest.slice(0, end + 2)); i += end + 2; continue;
    }
    if (fam === 'py' && (m = rest.match(/^[rbfuRBFU]{0,2}("""|''')/))) {
      const q = m[1], end = rest.indexOf(q, m[0].length);
      if (end < 0) { push('str', rest); st.open = q; st.cls = 'str'; break; }
      push('str', rest.slice(0, end + 3)); i += end + 3; continue;
    }
    if ((m = rest.match(fam === 'py' ? /^[rbfuRBFU]{0,2}("(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?)/ : /^("(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|`(?:\\.|[^`\\])*`?)/))) {
      push('str', m[0]); i += m[0].length; continue;
    }
    if ((m = rest.match(/^(0[xob][\da-fA-F_]+|\d[\d_]*(\.\d+)?([eE][+-]?\d+)?)/)) && !/\w/.test(line[i - 1] || '')) { push('num', m[0]); i += m[0].length; continue; }
    if (fam === 'py' && (m = rest.match(/^@[\w.]+/))) { push('dec', m[0]); i += m[0].length; continue; }
    if ((m = rest.match(/^[A-Za-z_$][\w$]*/))) {
      const w = m[0], after = rest.slice(w.length);
      push(kw.has(w) ? 'kw' : /^\s*\(/.test(after) ? 'fn' : /^[A-Z][a-z]\w*$/.test(w) && fam ? 'ty' : null, w);
      i += w.length; continue;
    }
    push(null, rest[0]); i += 1;
  }
  return out;
}

// ------------------------------------------------------------------ markdown, the subset local models write

function inline(node, text) {
  const re = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(__[^_\n]+__)|(\*[^*\s][^*\n]*\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    node.append(text.slice(last, m.index));
    const t = m[0];
    node.append(t[0] === '`' ? el('code', '', t.slice(1, -1)) : /^(\*\*|__)/.test(t) ? el('b', '', t.slice(2, -2)) : el('em', '', t.slice(1, -1)));
    last = re.lastIndex;
  }
  node.append(text.slice(last));
}

function codeBlock(code, lang, complete) {
  const box = el('div', 'code'), head = el('div', 'chead');
  const lines = code.replace(/\n$/, '').split('\n'), count = code ? lines.length : 0;
  const shown = lang || fileLang || 'code';
  head.append(el('span', 'lang', shown + ' · ' + count + ' line' + (count === 1 ? '' : 's')));
  if (complete && count) {
    const key = 'k' + (++keys);
    blocks[key] = code;
    const copy = el('button', '', 'Copy'), ins = el('button', '', 'Insert at cursor');
    copy.dataset.key = ins.dataset.key = key;
    copy.onclick = () => api.postMessage({ type: 'copy', key, text: code });
    ins.title = 'Inserts the code at the cursor of the open file, with the file\u2019s indentation';
    ins.onclick = () => { ins.disabled = true; api.postMessage({ type: 'insert', key, text: code }); };
    head.append(copy);
    if (file) head.append(ins);
  }
  const pre = el('pre'), fam = family(lang || fileLang), st = {};
  for (const line of lines) {
    const l = el('span', 'l'), lead = line.match(/^[ \t]*/)[0];
    if (lead) l.append(el('span', 'ind', lead.replace(/\t/g, ' '.repeat(tab))));
    for (const [cls, t] of colour(line.slice(lead.length), fam, st)) l.append(cls ? el('span', cls, t) : document.createTextNode(t));
    pre.append(l);
  }
  box.append(head, pre);
  if (complete && count > 20) {
    box.classList.add('folded');
    const more = el('button', 'more', 'Show all ' + count + ' lines');
    more.onclick = () => { const f = box.classList.toggle('folded'); more.textContent = f ? 'Show all ' + count + ' lines' : 'Show fewer lines'; };
    box.append(more);
  }
  return box;
}

const LIST = /^\s*([-*+]|\d+[.)])\s+/, FENCE = /^\s*```\s*([\w+#.-]*)\s*$/;
function render(node, src, done) {
  node.replaceChildren();
  const lines = src.replace(/\r\n/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    const f = lines[i].match(FENCE);
    if (f) {
      const body = []; let closed = false; i++;
      while (i < lines.length) { if (/^\s*```\s*$/.test(lines[i])) { closed = true; i++; break; } body.push(lines[i]); i++; }
      node.append(codeBlock(body.join('\n'), f[1], closed || done));
      continue;
    }
    if (!lines[i].trim()) { i++; continue; }
    const h = lines[i].match(/^\s*#{1,4}\s+(.*)/);
    if (h) { const d = el('div', 'h'); inline(d, h[1]); node.append(d); i++; continue; }
    if (LIST.test(lines[i])) {
      const list = el(/^\s*\d/.test(lines[i]) ? 'ol' : 'ul');
      while (i < lines.length && LIST.test(lines[i])) { const li = el('li'); inline(li, lines[i].replace(LIST, '')); list.append(li); i++; }
      node.append(list); continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !LIST.test(lines[i]) && !/^\s*#{1,4}\s/.test(lines[i])) { para.push(lines[i]); i++; }
    const p = el('p'); inline(p, para.join('\n')); node.append(p);
  }
  if (!done) (node.lastElementChild && node.lastElementChild.tagName === 'P' ? node.lastElementChild : node).append(el('span', 'caret'));
}

// ------------------------------------------------------------------ the conversation

function add(cls, who) {
  const d = el('div', 'msg ' + cls), body = el('div', 'body');
  d.append(el('div', 'who', who), body); $('#log').append(d); toEnd();
  return { d, body };
}
function send(text) {
  text = (text || $('#prompt').value).trim();
  if (!text || $('#send').disabled) return;
  const id = ++n;
  const ex = $('#examples'); if (ex) ex.remove();
  const me = add('me', 'You' + ($('#withFile').checked && file ? ' · about ' + file : ''));
  me.body.textContent = text;
  const a = add('agent', 'Agent');
  const task = el('div', 'task', 'recognising the task…'); a.d.insertBefore(task, a.body);
  turns[id] = { ...a, task, got: '', frame: 0 };
  $('#prompt').value = ''; $('#send').disabled = true;
  api.postMessage({ type: 'send', id, text, size: $('#size').value, withFile: $('#withFile').checked });
}
$('#send').onclick = () => send();
$('#prompt').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); send(); } });
$('#grid').onchange = e => api.postMessage({ type: 'grid', region: e.target.value });

const gridText = g => g.name + ' · ' + g.region + (g.gCO2PerKWh != null ? ' · ' + g.gCO2PerKWh + ' g/kWh now' : '');
function cost(r) {
  const c = r.consumption, g = r.grid, box = el('div', 'cost');
  box.append(el('b', '', mwh(c.energyWh || 0) + ' ' + (c.confidence || '').toLowerCase()), ' · ' + mg(c.co2g || 0) +
    (g && g.gCO2PerKWh != null ? ' on the ' + g.name + ' grid (' + g.gCO2PerKWh + ' g/kWh' + (g.hour ? ' at ' + g.hour : '') + (g.estimated ? ', estimated; updated when measured' : '') + ', Electricity Maps) · ' : ' · no carbon intensity yet · '));
  const det = el('details'), ul = el('ul');
  det.append(el('summary', '', r.steps.length + ' steps'), ul);
  for (const s of r.steps) ul.append(el('li', '', s.purpose + (s.model ? ' on ' + s.model : '') + ': ' + mwh(s.consumption.energyWh || 0) +
    ' ' + (s.consumption.confidence || '').toLowerCase()));
  box.append(det);
  return box;
}

window.addEventListener('message', ({ data: m }) => {
  const t = turns[m.id];
  if (m.type === 'file') {
    file = m.file; fileLang = m.language || ''; tab = m.tabSize || 4;
    document.documentElement.style.setProperty('--tab', tab + 'ch');
    $('#file').textContent = m.file
      ? m.file + ' · ' + m.language + ' · ' + m.lines + ' lines · ' + (m.insertSpaces ? m.tabSize + ' spaces' : 'tabs') + ' · ' +
        m.problems + ' problem' + (m.problems === 1 ? '' : 's') + (m.selection ? ' · lines ' + m.selection + ' selected' : '')
      : 'No file open: the chat answers without a file.';
    $('#file').title = $('#file').textContent;
  }
  if (m.type === 'status') {
    if (m.error || !m.st.offline) { $('#status').textContent = 'Not offline: ' + (m.error || 'the model runtime is not local') + '. Messages are refused.'; return; }
    $('#status').textContent = 'Offline · local models ' + m.st.models.join(', ') + ' · energy from ' + m.st.measurement;
    $('#size').options[0].textContent = 'small · ' + m.models.small; $('#size').options[1].textContent = 'large · ' + m.models.large;
    grids = m.st.grids || [];
    if (grids.length) {
      $('#gridrow').hidden = false;
      $('#grid').replaceChildren(...grids.map(g => { const o = el('option', '', gridText(g)); o.value = g.region; o.selected = g.region === m.region; return o; }));
      const g = grids.find(x => x.region === m.region);
      if (g) $('#grid').title = 'CO2 = energy × the carbon intensity of the hour of the call on this zone (Electricity Maps, read from the local cache). Changing the zone starts a new session.';
    }
    const ex = $('#examples');
    if (ex && !ex.childElementCount && m.st.examples) {
      ex.append(el('p', 'hint', 'Start from an example:'));
      for (const x of m.st.examples) { const b = el('button', '', x.text); b.append(el('span', '', x.name)); b.onclick = () => send(x.text); ex.append(b); }
    }
  }
  if (m.type === 'copied') document.querySelectorAll('[data-key="' + m.key + '"]').forEach(b => { if (b.textContent === 'Copy') { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); } });
  if (m.type === 'inserted') document.querySelectorAll('[data-key="' + m.key + '"]').forEach(b => {
    if (b.textContent.startsWith('Insert')) { b.disabled = false; b.textContent = m.error ? 'Insert at cursor' : 'Inserted in ' + m.file.split('/').pop(); if (m.error) b.title = m.error; }
  });
  if (!t) return;
  if (m.type === 'intent') t.task.textContent = m.name + (m.binding.continued ? ' (continuing)' : m.binding.uncertain ? ' (uncertain)' : '') +
    (m.editing ? ' · will propose a change to the file' : '') + ' · answering…';
  if (m.type === 'token') {
    t.got += m.text;
    if (!t.frame) t.frame = requestAnimationFrame(() => { const stick = nearEnd(); t.frame = 0; render(t.body, t.got, false); if (stick) toEnd(); });
  }
  if (m.type === 'error') { $('#send').disabled = false; t.task.textContent = ''; t.d.append(el('div', 'err', m.error)); }
  if (m.type === 'reply') {
    $('#send').disabled = false;
    if (t.frame) cancelAnimationFrame(t.frame);
    const r = m.r, stick = nearEnd();
    render(t.body, r.result, true);
    t.task.textContent = r.activityName + (r.binding.continued ? ' (continuing)' : r.binding.uncertain ? ' (uncertain)' : '') + ' · ' + r.model;
    t.d.append(cost(r));
    for (const o of r.observations) t.d.append(el('div', 'obs' + (o.positive ? ' good' : ''), o.text));
    const g = r.grid;
    $('#total').textContent = 'This window: ' + mwh(m.sessionWh) + ' for the chat and the tasks' + (g ? ', CO2 on the ' + g.name + ' grid.' : '.');
    if (stick) toEnd();
  }
  if (m.type === 'proposal') {
    const p = el('div', 'prop');
    p.append(el('div', '', 'The agent proposes a new version of ' + m.file + ' (' + m.oldLines + ' lines now, ' + m.newLines + ' proposed).' +
      (m.shorter ? ' It is much shorter than the file: review it before applying.' : '')));
    if (m.reindented) p.append(el('div', 'note', 'Indentation set to the file\u2019s ' + m.indent + ' (the reply used ' + m.reindented + ').'));
    const btns = el('div', 'btns'), review = el('button', 'sec', 'Review the change'), apply = el('button', 'act', 'Apply to ' + m.file.split('/').pop());
    review.onclick = () => api.postMessage({ type: 'review', id: m.id });
    apply.onclick = () => { apply.disabled = true; api.postMessage({ type: 'apply', id: m.id }); };
    btns.append(review, apply); p.append(btns); t.d.append(p); t.prop = p; toEnd();
  }
  if (m.type === 'applied') t.prop && t.prop.append(el('div', m.error ? 'err' : 'note', m.error || 'Applied to ' + m.file + '. Undo with Cmd or Ctrl + Z in the file.'));
});
api.postMessage({ type: 'ready' });
