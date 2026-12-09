const $ = (s, r = document) => r.querySelector(s);

function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') n.className = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (v === true) n.setAttribute(k, '');
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) n.append(k.nodeType ? k : document.createTextNode(k));
  return n;
}

// Read-only copy (GitHub Pages): the pages read a snapshot of the server's answers, made by tools/build_pages.py, and
// what needs the server (asking the tutor, assessing, deciding) explains that it only works locally.
const STATIC = location.hostname.endsWith('github.io') || !!document.querySelector('meta[name="static-snapshot"]') ||
  (() => { try { return localStorage.getItem('static-snapshot') === '1'; } catch (e) { return false; } })();
const READ_ONLY = 'This is a read-only copy of the prototype, built from recorded sessions. Asking the tutor, assessing and reviewing need the local server and local models: see the README.';
const snapKey = p => p.replace(/^\//, '').replace(/[^A-Za-z0-9._-]+/g, '_');
if (STATIC) {
  const real = window.fetch.bind(window);
  window.fetch = (url, opts) => {
    const u = String(url);
    if (u.startsWith('/api/') || u.startsWith('/gateway/')) {
      if (u === '/api/estimate' && opts && opts.body) {      // the estimate of a scenario is in the snapshot too
        let id = ''; try { id = JSON.parse(opts.body).id || ''; } catch (e) {}
        return real('snapshot/' + snapKey('/api/estimate/' + id) + '.json');
      }
      if (opts && opts.method && opts.method !== 'GET') {
        const body = JSON.stringify({ type: 'error', error: READ_ONLY }) + '\n';
        return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'application/json' } }));
      }
      return real('snapshot/' + snapKey(u) + '.json');
    }
    return real(url, opts);
  };
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  if (STATIC && !r.ok) return { error: 'Not in this snapshot of the prototype.' };
  return r.json();
}

const fmtWh = v => !v ? '0 mWh' : v < 0.1 ? (v * 1000).toFixed(v < 0.001 ? 2 : 0) + ' mWh' : v.toFixed(2) + ' Wh';
const fmtG = v => !v ? '0 mg CO2e' : v < 0.1 ? (v * 1000).toFixed(v < 0.001 ? 2 : 1) + ' mg CO2e' : v.toFixed(2) + ' g CO2e';
const fmtUnit = (v, unit) => unit === 'Wh' ? fmtWh(v) : unit === 'gCO2e' ? fmtG(v) : v.toPrecision(3) + ' ' + unit;
const param = k => new URLSearchParams(location.search).get(k);

// Top bar. With a scenario, a second row names it and links its three views: sheet, class results, learner session.
function topbar(here, scenario, view) {
  const links = [['index.html', 'Scenarios'], ['teacher.html', 'New scenario'], ['learner.html', 'Learners'], ['coding.html', 'Coding agent'], ['alm.html', 'ALM agents'], ['model.html', 'Metamodel']];
  return el('header', { class: 'top' },
    el('div', { class: 'bar' },
      el('a', { class: 'brand', href: 'index.html' }, el('b', {}, 'AIM-PRO'), el('span', {}, 'Sustainability view')),
      el('nav', {}, links.map(([h, t]) => el('a', { href: h, class: h === here ? 'on' : null }, t)))),
    STATIC ? el('div', { class: 'snapshot' }, READ_ONLY) : null,
    scenario ? context(scenario, view) : null);
}

function context(sc, view) {
  const v = [['sheet', 'teacher.html', 'Scenario sheet'], ['class', 'class.html', 'Class results'], ['assess', 'review.html', 'Assessment'], ['learner', 'student.html', 'Learner session']];
  return el('div', { class: 'context' },
    el('div', { class: 'where' }, el('span', {}, 'Scenario'), sc.name),
    el('nav', {}, v.map(([k, h, t]) => el('a', { href: `${h}?scenario=${sc.id}`, class: k === view ? 'on' : null, 'aria-current': k === view ? 'page' : null }, t))));
}

// Adds or replaces the scenario row of the top bar once the scenario is known.
function setContext(sc, view) {
  const h = $('header.top');
  const old = h.querySelector('.context');
  const n = context(sc, view);
  old ? old.replaceWith(n) : h.append(n);
}

// Tabs: buttons [data-tab] inside root show the matching [data-pane]. Returns a function that selects a tab.
function wireTabs(root, first) {
  const btns = [...root.querySelectorAll('[data-tab]')], panes = [...root.querySelectorAll('[data-pane]')];
  const pick = name => {
    btns.forEach(b => b.setAttribute('aria-selected', b.dataset.tab === name));
    panes.forEach(p => p.hidden = p.dataset.pane !== name);
  };
  btns.forEach(b => { b.setAttribute('role', 'tab'); b.onclick = () => pick(b.dataset.tab); });
  pick(first || btns[0].dataset.tab);
  return pick;
}

// A model object shown as a typed tree: class name first, then its features.
function tree(obj) {
  const node = v => {
    if (v === null || v === undefined) return el('span', { class: 'key' }, 'null');
    if (Array.isArray(v)) {
      if (!v.length) return el('span', { class: 'key' }, '[ ]');
      if (v.every(x => typeof x !== 'object')) return document.createTextNode('[' + v.join(', ') + ']');
      return el('ul', {}, v.map(x => el('li', {}, node(x))));
    }
    if (typeof v === 'object') {
      const cls = v._class || v.type;
      const head = cls ? el('span', { class: 'cls' }, cls + (v.id ? ' ' + v.id : v._class && v.name ? ' ' + v.name : '')) : null;
      const rows = Object.entries(v).filter(([k]) => v._class ? !k.startsWith('_') : k !== 'type').map(([k, x]) => {
        const simple = x === null || typeof x !== 'object' || (Array.isArray(x) && x.every(y => typeof y !== 'object'));
        return el('li', {}, el('span', { class: 'key' }, k + (simple ? ' = ' : '')), node(x));
      });
      return el('span', {}, head, el('ul', {}, rows));
    }
    const s = typeof v === 'number' ? String(+v.toPrecision(4)) : String(v);
    return document.createTextNode(s.length > 400 ? s.slice(0, 400) + '…' : s);
  };
  return el('div', { class: 'tree' }, el('ul', {}, el('li', {}, node(obj))));
}

// GreenComp links of a competency, short form: "1.3 Promoting nature (S1); 2.1 Systems thinking (K1, A3)".
const gcShort = list => (list || []).map(g => `${g.competence} (${g.statements.map(s => s.id).join(', ')})`).join('; ');

function meter(value, threshold) {
  const pct = Math.max(0, Math.min(100, 100 * value / (threshold || 1)));
  return el('div', { class: 'meter' + (value > threshold ? ' over' : '') }, el('i', { style: `width:${pct}%` }));
}

// Definition objects of the AIM Pro metamodels (Certification Design and aIm), found by id or name.
function defs(meta) {
  if (meta._defs) return meta._defs;
  const all = [], walk = o => {
    if (Array.isArray(o)) o.forEach(walk);
    else if (o && typeof o === 'object' && o._class) { all.push(o); Object.values(o).forEach(walk); }
  };
  walk(meta.certification.objects); walk(meta.aim.objects);
  return (meta._defs = all);
}
const byKey = (meta, k) => defs(meta).find(o => o.id === k || o.name === k);
function blueprintOf(meta, spec) {
  const s = (spec.provenance.sources || []).find(x => x.startsWith('Certification Design::AssessmentBlueprint '));
  const m = s && s.match(/AssessmentBlueprint (\S+)/);
  return m ? byKey(meta, m[1]) : null;
}
const lower = o => (o || '').replace(/_/g, ' ').toLowerCase();
