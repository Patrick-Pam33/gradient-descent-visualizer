// UI: builds the controls, runs the chosen optimizers on the chosen model (optim.js) and draws four Plotly charts.
{
  const O = window.Optim;
  const $ = id => document.getElementById(id);
  const fmt = (v, d = 3) => (!isFinite(v) ? String(v) : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : (+v.toFixed(d)).toString());
  const KEY = 'gdviz-v3';

  // ---------- hyperparameter inputs, one block per optimizer ----------
  const HP = {
    gdLr: 'Learning rate η', sgdLr: 'Learning rate η', batch: 'Batch size',
    momLr: 'Learning rate η', momBeta: 'Momentum β', nagLr: 'Learning rate η', beta: 'Momentum β',
    adagradLr: 'Learning rate η', rmsLr: 'Learning rate η', rho: 'Decay ρ',
    adamLr: 'Learning rate η', b1: 'β₁ (1st moment)', b2: 'β₂ (2nd moment)',
    alpha: 'Step size α (1 = pure)', mu: 'Damping μ (adds μI)', bfgsC: 'Armijo constant c',
    gnaSigma: 'Step σ (> 0)', gnaAlpha: 'α (≥ 3)', gnaGamma: 'Fractional order γ (0 to 1]'
  };
  const HP_IDS = Object.keys(HP);
  const BASE = ['lam', 'mp', 'w0', 'b0', 'iters', 'tol'];
  const DEFAULT_METHODS = ['gd', 'nag', 'newton', 'gna'];

  // model select, grouped
  const groups = {};
  for (const [k, m] of Object.entries(O.MODELS)) (groups[m.group] = groups[m.group] || []).push(`<option value="${k}">${m.name}</option>`);
  $('model').innerHTML = Object.entries(groups).map(([g, o]) => `<optgroup label="${g}">${o.join('')}</optgroup>`).join('');

  $('methods').innerHTML = Object.entries(O.METHODS).map(([k, m]) =>
    `<label class="check"><input type="checkbox" value="${k}" id="m_${k}"><i data-m="${k}"></i>${m.name}</label>`).join('');
  $('hyper').innerHTML = Object.entries(O.METHODS).map(([k, m]) =>
    `<div class="grp hp" data-m="${k}"><h3>${m.name}</h3><div class="two">${m.params.map(id =>
      `<div><label for="${id}">${HP[id]}</label><input id="${id}" type="number" step="any" min="0"></div>`).join('')}</div></div>`).join('');

  let seed = 7, S = null, step = 0, timer = null;
  const chosen = () => Object.keys(O.METHODS).filter(k => $('m_' + k).checked);

  // ---------- state & defaults ----------
  function readParams() {
    const p = { model: $('model').value, center: $('center').checked && !O.MODELS[$('model').value].noCenter, methods: chosen() };
    for (const k of [...BASE, ...HP_IDS]) p[k] = parseFloat($(k).value);
    p.iters = Math.min(2000, Math.max(1, Math.round(p.iters) || 100));
    if (!(p.tol >= 0)) p.tol = 1e-6;
    // GNA's stated ranges: σ > 0, α ≥ 3, 0 < γ ≤ 1
    if (!(p.gnaSigma > 0)) p.gnaSigma = 0.01;
    if (!(p.gnaAlpha >= 3)) p.gnaAlpha = 3;
    if (!(p.gnaGamma > 0)) p.gnaGamma = 0.01; else if (p.gnaGamma > 1) p.gnaGamma = 1;
    return p;
  }

  // Suggested settings come from O.defaults: curvature at θ* sets the learning rates.
  function setDefaults(keepModelParams) {
    const kind = $('model').value, spec = O.MODELS[kind], center = $('center').checked && !spec.noCenter;
    if (!keepModelParams) { $('lam').value = spec.lam; $('mp').value = spec.mp ?? ''; }
    const M = O.makeModel(kind, O.makeData(kind, seed, center), parseFloat($('lam').value) || 0, parseFloat($('mp').value));
    const d = O.defaults(kind, M, O.minimize(M), center);
    for (const id of HP_IDS) $(id).value = d.p[id];
    $('w0').value = d.start[0]; $('b0').value = d.start[1];
    $('iters').value = d.p.iters; $('tol').value = d.p.tol;
  }

  function modelUi() {
    const spec = O.MODELS[$('model').value];
    $('mpBox').hidden = spec.mp === undefined;
    if (spec.mpLabel) $('mpLabel').textContent = spec.mpLabel;
    $('lamLabel').textContent = spec.reg === 'l1' ? 'L1 regularization λ' : spec.reg === 'enet' ? 'Regularization strength λ' : 'L2 regularization λ';
    $('center').disabled = !!spec.noCenter;
  }
  function methodUi() {
    const on = chosen();
    for (const g of document.querySelectorAll('.grp')) g.hidden = !on.includes(g.dataset.m);
    const c = colors();
    for (const i of document.querySelectorAll('.methods i')) i.style.background = c.m[i.dataset.m];
  }

  function save() {
    try {
      const o = { seed, model: $('model').value, center: $('center').checked, slice: $('slice').value, methods: chosen() };
      for (const k of [...BASE, ...HP_IDS]) o[k] = $(k).value;
      localStorage.setItem(KEY, JSON.stringify(o));
    } catch (e) { /* storage unavailable: fine */ }
  }
  function load() {
    try {
      const o = JSON.parse(localStorage.getItem(KEY) || 'null');
      if (!o || !O.MODELS[o.model]) return false;
      seed = o.seed || 7;
      $('model').value = o.model;
      if (o.slice) $('slice').value = o.slice;
      $('center').checked = !!o.center;
      for (const k of Object.keys(O.METHODS)) $('m_' + k).checked = (o.methods || DEFAULT_METHODS).includes(k);
      for (const k of [...BASE, ...HP_IDS]) if (o[k] !== undefined && o[k] !== '') $(k).value = o[k];
      return true;
    } catch (e) { return false; }
  }

  // ---------- compute ----------
  function compute() {
    const p = readParams();
    const D = O.makeData(p.model, seed, p.center);
    const M = O.makeModel(p.model, D, p.lam || 0, p.mp);
    const ts = O.minimize(M), Js = M.f(ts[0], ts[1]);
    const He = O.eig2(M.H(ts[0], ts[1]));
    const view = O.defaults(p.model, M, ts, p.center).view;
    let wr = view[0].slice(), br = view[1].slice();
    const sp = [(wr[1] - wr[0]) / 2, (br[1] - br[0]) / 2];
    const start = [isFinite(p.w0) ? p.w0 : 0, isFinite(p.b0) ? p.b0 : 0];
    wr = [Math.min(wr[0], start[0] - 0.15 * sp[0]), Math.max(wr[1], start[0] + 0.15 * sp[0])];
    br = [Math.min(br[0], start[1] - 0.15 * sp[1]), Math.max(br[1], start[1] + 0.15 * sp[1])];

    const N = 70, ws = [], bs = [], Z = [];
    for (let i = 0; i < N; i++) { ws.push(wr[0] + (wr[1] - wr[0]) * i / (N - 1)); bs.push(br[0] + (br[1] - br[0]) * i / (N - 1)); }
    let zmax = -Infinity;
    for (let j = 0; j < N; j++) { const row = []; for (let i = 0; i < N; i++) { const v = M.f(ws[i], bs[j]); row.push(v); if (v > zmax) zmax = v; } Z.push(row); }

    // smallest Hessian eigenvalue over the view: ≥ 0 everywhere ⇒ convex on this region
    let minEig = Infinity, minAt = null;
    for (let i = 0; i <= 24; i++) for (let j = 0; j <= 24; j++) {
      const w = wr[0] + (wr[1] - wr[0]) * i / 24, b = br[0] + (br[1] - br[0]) * j / 24, e = O.eig2(M.H(w, b)).min;
      if (e < minEig) { minEig = e; minAt = [w, b]; }
    }

    const runs = p.methods.map(m => {
      const r = O.run(m, M, start, p, D.F.length);
      return { m, ...r, hit: r.path.findIndex(q => q[2] - Js < 1e-6) };
    });

    // cut the 3D bowl a little above the start's cost so paths are not dwarfed by the corners
    const sorted = Z.flat().sort((a, b) => a - b);
    const zcap = Math.min(zmax, Math.max(M.f(start[0], start[1]) * 1.25 - 0.25 * Js, sorted[Math.floor(sorted.length * 0.6)]));
    const Zs = Z.map(row => row.map(v => (v <= zcap ? v : null)));
    S = { p, D, M, ts, Js, He, wr, br, ws, bs, Z, Zs, zmax: zcap, minEig, minAt, runs, start };
  }

  // ---------- theme ----------
  function colors() {
    const probe = document.createElement('span');
    document.body.appendChild(probe);
    const get = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; };
    const c = { ink: get('--ink'), mute: get('--mute'), line: get('--line'), bg: get('--bg') };
    probe.remove();
    const m = c.bg.match(/\d+/g), dark = !!m && (+m[0] + +m[1] + +m[2]) < 300;
    c.dark = dark;
    c.scale = dark
      ? [[0, '#4fb3e8'], [0.35, '#1f6fa8'], [0.7, '#163d66'], [1, '#0e2540']]
      : [[0, '#2b8fd0'], [0.3, '#7cc6ee'], [0.65, '#cbe8f8'], [1, '#f4fafe']];
    c.surf = dark ? [[0, '#4fb3e8'], [0.4, '#1f6fa8'], [1, '#13314f']] : [[0, '#1f7fc4'], [0.45, '#7cc6ee'], [1, '#e6f4fc']];
    c.m = dark
      ? { gd: '#f1f5f9', sgd: '#a3adb8', momentum: '#4cd787', nag: '#ff7a1a', adagrad: '#c39bff', rmsprop: '#3fe0d0', adam: '#ffcf70', newton: '#ff5c8a', bfgs: '#ff4d3d', gna: '#ff6bf5' }
      : { gd: '#10223a', sgd: '#6b7785', momentum: '#1e8a4c', nag: '#ff7a1a', adagrad: '#7b3fb0', rmsprop: '#00857f', adam: '#a0620c', newton: '#c2185b', bfgs: '#e03c31', gna: '#c800c0' };
    return c;
  }

  const baseLayout = c => ({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, sans-serif', size: 13, color: c.ink },
    margin: { l: 56, r: 16, t: 10, b: 46 },
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, bgcolor: 'rgba(0,0,0,0)' },
    hoverlabel: { font: { family: 'Inter, sans-serif' } }
  });
  const axis = (c, title, extra) => Object.assign({ title: { text: title }, gridcolor: c.line, zerolinecolor: c.line, linecolor: c.line }, extra || {});
  // the camera button in each chart's toolbar saves an SVG (vector), not a PNG
  const cfg = id => ({ responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'], toImageButtonOptions: { format: 'svg', filename: id } });
  const NAME = m => O.METHODS[m].name;

  // ---------- draw ----------
  function slicePath(r, k) {
    // stop drawing once a path leaves a generous box around the view (diverging runs)
    const { wr, br } = S, dw = wr[1] - wr[0], db = br[1] - br[0], out = [];
    for (let i = 0; i <= Math.min(k, r.path.length - 1); i++) {
      const q = r.path[i];
      out.push(q);
      if (q[0] < wr[0] - dw || q[0] > wr[1] + dw || q[1] < br[0] - db || q[1] > br[1] + db) break;
    }
    return out;
  }
  const maxStep = () => Math.max(0, ...S.runs.map(r => r.path.length - 1));

  function drawAll() {
    const c = colors();
    const { ws, bs, Z, Js, ts, runs } = S;
    $('step').max = maxStep();
    step = Math.min(step, maxStep());
    $('step').value = step;
    $('stepOut').textContent = `k = ${step}`;

    // contours of log(J − Jmin) so the levels near the minimizer show too
    const Lz = Z.map(row => row.map(v => Math.log10(Math.max(v - Js, 0) + 1e-3)));
    const contour = [{
      type: 'contour', x: ws, y: bs, z: Lz, text: Z, colorscale: c.scale, showscale: false, ncontours: 28,
      contours: { coloring: 'fill', showlines: true }, line: { color: c.dark ? 'rgba(255,255,255,.18)' : 'rgba(16,34,58,.22)', width: 1 },
      hovertemplate: 'w = %{x:.3f}<br>b = %{y:.3f}<br>J = %{text:.4f}<extra></extra>', name: 'J'
    }];
    runs.forEach(r => {
      const q = slicePath(r, step);
      contour.push({
        type: 'scatter', mode: 'lines+markers', name: NAME(r.m), x: q.map(v => v[0]), y: q.map(v => v[1]),
        line: { color: c.m[r.m], width: 2.5 }, marker: { color: c.m[r.m], size: 5 },
        hovertemplate: `${NAME(r.m)}<br>w = %{x:.4f}<br>b = %{y:.4f}<extra></extra>`
      });
    });
    contour.push({ type: 'scatter', mode: 'markers', name: 'Minimizer θ*', x: [ts[0]], y: [ts[1]], marker: { symbol: 'star', size: 16, color: '#ffd23f', line: { color: c.ink, width: 1 } }, hovertemplate: `θ* = (${fmt(ts[0], 4)}, ${fmt(ts[1], 4)})<br>J* = ${fmt(Js, 5)}<extra></extra>` });
    contour.push({ type: 'scatter', mode: 'markers', name: 'Start', x: [S.start[0]], y: [S.start[1]], marker: { symbol: 'circle-open', size: 14, color: c.ink, line: { width: 2 } }, hoverinfo: 'skip' });
    Plotly.react('contour', contour, Object.assign(baseLayout(c), {
      xaxis: axis(c, 'w (weight)', { range: S.wr }), yaxis: axis(c, 'b (bias)', { range: S.br }), dragmode: 'pan', uirevision: S.p.model + S.p.center + seed
    }), cfg('contour'));

    surf3d.setData({ ws, bs, Z, Jmin: Js, Jmax: S.zmax, ts, wr: S.wr, br: S.br, ink: c.ink, line: c.line });
    drawFrame();

    drawConvex(c);
    drawCurve(c);
    drawText(c);
  }

  function drawConvex(c) {
    const { M, ts, He, wr, br, Js } = S;
    const kind = $('slice').value;
    const sw = (wr[1] - wr[0]) / 2, sb = (br[1] - br[0]) / 2;
    let d, label, ext;
    if (kind === 'w') { d = [1, 0]; label = 'w (b fixed at b*)'; ext = sw; }
    else if (kind === 'b') { d = [0, 1]; label = 'b (w fixed at w*)'; ext = sb; }
    else {
      const v = kind === 'flat' ? He.vMin : He.vMax;
      // longest t so θ* + t·v stays inside the plotted box
      ext = Math.min(sw / Math.max(Math.abs(v[0]), 1e-9), sb / Math.max(Math.abs(v[1]), 1e-9));
      d = v; label = `t, where θ = θ* + t·(${fmt(v[0], 2)}, ${fmt(v[1], 2)})`;
    }
    const T = [], J = [];
    for (let i = 0; i <= 200; i++) {
      const t = -ext + 2 * ext * i / 200;
      T.push(kind === 'w' ? ts[0] + t : kind === 'b' ? ts[1] + t : t);
      J.push(M.f(ts[0] + t * d[0], ts[1] + t * d[1]));
    }
    const i1 = 25, i2 = 170;
    Plotly.react('convex', [
      { type: 'scatter', mode: 'lines', x: T, y: J, name: 'J along the slice', line: { color: '#2b8fd0', width: 3 }, hovertemplate: '%{x:.3f}, J = %{y:.4f}<extra></extra>' },
      { type: 'scatter', mode: 'lines+markers', x: [T[i1], T[i2]], y: [J[i1], J[i2]], name: 'Chord: a convex curve stays below it', line: { color: '#ff7a1a', width: 2, dash: 'dash' }, marker: { size: 9, color: '#ff7a1a' }, hoverinfo: 'skip' },
      { type: 'scatter', mode: 'markers', x: [kind === 'w' ? ts[0] : kind === 'b' ? ts[1] : 0], y: [Js], name: 'θ*', marker: { symbol: 'star', size: 14, color: '#ffd23f', line: { color: c.ink, width: 1 } }, hoverinfo: 'skip' }
    ], Object.assign(baseLayout(c), { xaxis: axis(c, label), yaxis: axis(c, 'J'), margin: { l: 56, r: 16, t: 10, b: 50 } }), cfg('convex'));

    // midpoint test along the slice: every midpoint at or below its chord ⇒ convex along this line
    let ok = true;
    for (let i = 0; i + 40 <= 200 && ok; i += 5) if (J[i + 20] > (J[i] + J[i + 40]) / 2 + 1e-9 * (1 + Math.abs(J[i]))) ok = false;
    const convex = S.minEig >= -1e-9;
    const kinks = !M.smooth ? ' This cost has kinks, so the Hessian misses curvature at them; it is still convex, being a sum of convex pieces.' : '';
    $('convexSub').textContent = `Hessian eigenvalues at θ*: ${fmt(He.min, 4)} and ${fmt(He.max, 4)}. Smallest eigenvalue anywhere in view: ${fmt(S.minEig, 4)}${convex ? ', never negative, so J is convex here.' : ` at (${fmt(S.minAt[0], 2)}, ${fmt(S.minAt[1], 2)}), so J is NOT convex.`} Chord test on this slice: ${ok ? 'passes' : 'fails'}.${kinks}`;
  }

  function drawCurve(c) {
    const traces = S.runs.map(r => ({
      type: 'scatter', mode: 'lines+markers', name: NAME(r.m),
      x: r.path.map((_, i) => i), y: r.path.map(q => Math.max(q[2] - S.Js, 1e-16)),
      line: { color: c.m[r.m], width: 2.5 }, marker: { size: 4, color: c.m[r.m] },
      hovertemplate: `${NAME(r.m)}<br>k = %{x}<br>J − J* = %{y:.3e}<extra></extra>`
    }));
    Plotly.react('curve', traces, Object.assign(baseLayout(c), {
      xaxis: axis(c, 'iteration k'), yaxis: axis(c, 'J(θₖ) − J*', { type: 'log', exponentformat: 'power' }),
      shapes: [{ type: 'line', x0: step, x1: step, yref: 'paper', y0: 0, y1: 1, line: { color: c.mute, width: 1, dash: 'dot' } }]
    }), cfg('curve'));
  }

  // ---------- text ----------
  const SQ = 'J(w,b) = (1/2n) Σᵢ (w xᵢ + b − yᵢ)²';
  const MODEL_TEXT = {
    linreg: [SQ, 'A quadratic bowl. Its Hessian is the same everywhere, so Newton lands on θ* in one step. With raw x (mean ≈ 3) the bowl is a long, tilted valley, which is what makes gradient descent zigzag. The data has 3 outliers, which pull this fit up.'],
    ridge: [SQ + ' + (λ/2) w²', 'Least squares plus an L2 penalty on w. The penalty adds λ to the curvature along w, which shrinks w toward 0 and makes the bowl rounder.'],
    lasso: [SQ + ' + λ |w|', 'The L1 penalty adds a crease along w = 0. The cost is convex but not differentiable there, so the methods use a subgradient; with enough λ the minimizer sits exactly on w = 0 (sparsity).'],
    enet: [SQ + ' + λ ( r|w| + (1−r)/2 · w² )', 'A blend of lasso and ridge: r sets the L1 share. Convex, with a crease at w = 0 when r > 0.'],
    huber: ['J = (1/n) Σᵢ H_δ(w xᵢ + b − yᵢ),  H_δ(r) = r²/2 if |r| ≤ δ, else δ(|r| − δ/2)', 'Quadratic for small residuals and linear for large ones, so the 3 outliers barely move the fit. Convex, but the curvature drops to 0 where residuals pass δ, which is why pure Newton jumps far from a distant start; lower α or add μ.'],
    logcosh: ['J = (1/n) Σᵢ log cosh(w xᵢ + b − yᵢ)', 'A smooth cousin of Huber: like r²/2 near 0 and like |r| far out. Convex and twice differentiable, but nearly flat curvature far away can make full Newton steps overshoot.'],
    quantile: ['J = (1/n) Σᵢ ρ_τ(yᵢ − w xᵢ − b),  ρ_τ(r) = max(τr, (τ−1)r)', 'The pinball loss fits the τ-th quantile of y instead of the mean. It is piecewise linear: convex, but with no curvature at all, so gradient methods need small or decaying steps.'],
    poly: ['J = (1/2n) Σᵢ (w xᵢ² + b − yᵢ)²', 'Still linear in the parameters (the feature is x²), so the cost is a convex quadratic bowl, just stretched differently.'],
    poisson: ['J = (1/n) Σᵢ [ e^{zᵢ} − yᵢ zᵢ ],  zᵢ = w xᵢ + b', 'Negative log-likelihood for count data with a log link. Convex; curvature grows exponentially in z, so the steepness differs a lot across the plot.'],
    logreg: ['J = (1/n) Σᵢ [ log(1 + e^{zᵢ}) − yᵢ zᵢ ] + (λ/2) w²,  zᵢ = w xᵢ + b', 'Convex but not quadratic: far from θ* the surface flattens into ramps. The small λ keeps the minimum finite. Pure Newton can overshoot from far away.'],
    softmax: ['J = (1/n) Σᵢ −log softmax(zᵢ)_{yᵢ},  z_k = k·w·x − k²·b, k = 0,1,2', 'Three ordered classes with tied weights, so there are still only two parameters. The logits are linear in θ, so the cross-entropy is convex.'],
    svm2: ['J = (1/n) Σᵢ max(0, 1 − yᵢ(w xᵢ + b))² + (λ/2) w²', 'The squared hinge (L2-SVM) is convex and differentiable, so every method applies, Newton with the generalized Hessian over margin violators.'],
    svm1: ['J = (1/n) Σᵢ max(0, 1 − yᵢ(w xᵢ + b)) + (λ/2) w²', 'Convex but piecewise linear, so it has kinks and no Hessian. The methods use a subgradient, and Newton only sees λ + μ as curvature. With a fixed step none of them settle exactly.'],
    expo: ['J = (1/n) Σᵢ e^{−yᵢ(w xᵢ + b)} + (λ/2) w²', "AdaBoost's loss. Convex and smooth, but it grows exponentially for misclassified points, so curvature far from θ* is much larger than near it."],
    perceptron: ['J = (1/n) Σᵢ max(0, −yᵢ(w xᵢ + b)) + (λ/2) w²', 'The perceptron criterion has a trivial minimizer at θ = 0 (predict nothing, pay nothing). That is why the SVM adds a margin of 1. Convex, piecewise linear.'],
    nn: ['J = (1/2n) Σᵢ (w·tanh(b·xᵢ) − yᵢ)²', 'One hidden tanh unit. NOT convex: there are two mirror-image minima, (w, b) and (−w, −b), with a saddle point at the origin. Newton heads for any stationary point, saddles included; methods may land in either minimum.']
  };
  const RULE = p => ({
    gd: `θ ← θ − η ∇J(θ),  η = ${fmt(p.gdLr, 4)}`,
    sgd: `θ ← θ − η ∇J_B(θ) on a random batch B of ${Math.round(p.batch)} points,  η = ${fmt(p.sgdLr, 4)}`,
    momentum: `v ← β v − η ∇J(θ),  θ ← θ + v,  η = ${fmt(p.momLr, 4)}, β = ${fmt(p.momBeta, 3)}`,
    nag: `v ← β v − η ∇J(θ + β v),  θ ← θ + v,  η = ${fmt(p.nagLr, 4)}, β = ${fmt(p.beta, 3)}`,
    adagrad: `G ← G + g²,  θ ← θ − η g / (√G + ε),  η = ${fmt(p.adagradLr, 4)}`,
    rmsprop: `E ← ρE + (1−ρ) g²,  θ ← θ − η g / (√E + ε),  η = ${fmt(p.rmsLr, 4)}, ρ = ${fmt(p.rho, 3)}`,
    adam: `m ← β₁m + (1−β₁)g,  v ← β₂v + (1−β₂)g²,  θ ← θ − η m̂ / (√v̂ + ε),  η = ${fmt(p.adamLr, 4)}`,
    newton: `θ ← θ − α (∇²J(θ) + μI)⁻¹ ∇J(θ),  α = ${fmt(p.alpha, 3)}, μ = ${fmt(p.mu, 4)}`,
    bfgs: `θ ← θ − s·B ∇J(θ), B updated from gradient changes, s by Armijo backtracking (c = ${fmt(p.bfgsC, 4)})`,
    gna: `yₖ = 2xₖ − xₖ₋₁,  xₖ₊₁ = a₁xₖ + a₂ Σₙ bₙ(xₖ₊₁₋ₙ − xₖ₋ₙ) + a₃yₖ − a₄∇J(yₖ),  bₙ = (n+1)^{1−γ} − n^{1−γ},  σₖ = σ(k+α−1)/k,  σ = ${fmt(p.gnaSigma, 4)}, α = ${fmt(p.gnaAlpha, 3)}, γ = ${fmt(p.gnaGamma, 3)}`
  });

  function drawText(c) {
    const { p, runs, ts, Js, He } = S, spec = O.MODELS[p.model], [eq, why] = MODEL_TEXT[p.model];
    $('contourSub').textContent = `${spec.name}${runs.length ? ' with ' + runs.map(r => NAME(r.m)).join(', ') : ''}. Condition number of the Hessian at θ*: ${He.min > 1e-12 ? fmt(He.max / He.min, 1) : '∞'}; the higher it is, the thinner the valley and the stronger the zigzag.`;

    const status = r => r.status === 'converged' ? `converged in ${r.path.length - 1} steps`
      : r.status === 'diverged' ? `diverged after ${r.path.length - 1} steps` : 'stopped at the iteration cap';
    $('figs').innerHTML = runs.length ? runs.map(r => {
      const last = r.path[r.path.length - 1];
      const big = r.hit >= 0 ? r.hit : (r.status === 'diverged' ? '∞' : '>' + (r.path.length - 1));
      return `<div class="fig"><b>${big}</b><span><i style="background:${c.m[r.m]}"></i>${NAME(r.m)}: steps to within 10⁻⁶ of J*</span><br><span>${status(r)}, J = ${fmt(last[2], 5)}</span></div>`;
    }).join('') : '<div class="fig"><b>–</b><span>Tick at least one optimizer.</span></div>';

    const tips = [];
    const L = He.max;
    if (runs.some(r => r.m === 'gd') && M_smooth() && L > 1e-6) tips.push(`For gradient descent the step must stay below 2/L = ${fmt(2 / L, 4)} (L is the largest Hessian eigenvalue at θ*). Close to that limit the iterate bounces across the valley: the zigzag. Above it, it diverges.`);
    const nt = runs.find(r => r.m === 'newton');
    if (nt && M_smooth() && nt.status !== 'diverged' && nt.hit < 0) tips.push('<span class="warn">Newton did not settle.</span> Where the Hessian is nearly flat (or not positive definite) a full Newton step overshoots or heads for a saddle. Lower α (damped Newton), raise μ, or start closer.');
    if (runs.some(r => r.status === 'diverged')) tips.push('<span class="warn">A run diverged.</span> Lower its learning rate, or for Newton lower α or raise μ.');
    if (runs.some(r => r.m === 'gna')) tips.push('GNA (Algorithm 5) extrapolates to yₖ = 2xₖ − xₖ₋₁, takes a gradient step there, and adds a fractional-order memory of all past steps weighted by bₙ. With γ = 1 the memory vanishes and it becomes a Nesterov-style method with step σₖ → σ. Smaller γ means longer memory.');
    if (runs.some(r => r.m === 'sgd')) tips.push('SGD uses a random batch each step, so its path is noisy and it hovers around θ* instead of settling, unless the learning rate is lowered.');
    const R = RULE(p);
    $('notes').innerHTML = `<h2>What you are looking at</h2>
      <div class="cols">
        <div><h3>Cost function: ${spec.name}</h3><div class="eq">${eq}</div><p>${why}</p>
          <p>Minimizer θ* = (${fmt(ts[0], 4)}, ${fmt(ts[1], 4)}), J* = ${fmt(Js, 5)}${p.center ? `. The feature is centered (mean ${fmt(S.D.mean, 3)} subtracted).` : '.'}</p></div>
        <div><h3>Update rule${runs.length > 1 ? 's' : ''}</h3>${runs.map(r => `<div class="eq">${R[r.m]}</div>`).join('')}
          ${tips.map(t => `<p>${t}</p>`).join('')}</div>
        <div><h3>Reading the charts</h3>
          <p>The contour plot is the 3D surface seen from above. Gradients cross contour lines at right angles, so in a narrow valley gradient descent heads for the far wall instead of the minimizer and zigzags.</p>
          <p>Momentum and Nesterov average those bounces out. Adagrad, RMSProp and Adam rescale each coordinate separately. Newton and BFGS use curvature to cut straight across.</p></div>
      </div>`;
  }
  const M_smooth = () => S.M.smooth;

  // ---------- events ----------
  function rerun() {
    stop(); compute();
    const animate = S.runs.length && !matchMedia('(prefers-reduced-motion: reduce)').matches;
    step = animate ? 0 : maxStep(); u = step;
    drawAll(); save();
    if (animate) play(); else $('play').textContent = 'Replay';
  }

  // ---------- animation: balls drain along each path, ripples at the minimizer ----------
  // u is continuous time measured in iterations; between iterates the ball eases in and out,
  // so it visibly lands on each iterate (the zigzag) before moving on.
  const surf3d = new window.Surface3D($('surf3d'));
  const fx = $('contourFx');
  let u = 0, playing = false, last = 0, ripple = 0, tail = 0, raf = 0;
  const ease = t => t * t * (3 - 2 * t);
  function posAt(r, t) {
    const n = r.path.length - 1, k = Math.min(Math.floor(t), n);
    if (k >= n) return r.path[n];
    const a = r.path[k], b = r.path[k + 1], f = ease(t - k);
    return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), S.M.f(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))];
  }
  function drawFrame() {
    if (!S) return;
    const c = colors(), k = Math.floor(u);
    const paths = S.runs.map(r => ({ color: c.m[r.m], pts: slicePath(r, k).concat(u < r.path.length - 1 ? [posAt(r, u)] : []) }));
    const balls = S.runs.map(r => ({ color: c.m[r.m], p: posAt(r, u) }));
    const rip = playing || tail > 0 ? ripple : null;
    surf3d.render({ paths, balls, ripple: rip });
    drawFx(balls, paths, rip, c);
  }
  // overlay on the contour plot: current segment, ball and drain ripples, in data coordinates
  function drawFx(balls, paths, rip, c) {
    const gd = $('contour'), fl = gd._fullLayout, r = fx.getBoundingClientRect();
    fx.setAttribute('viewBox', `0 0 ${Math.round(r.width)} ${Math.round(r.height)}`);
    if (!fl || !fl.xaxis || !fl.xaxis.l2p) { fx.innerHTML = ''; return; }
    const sz = fl._size, X = w => (sz.l + fl.xaxis.l2p(w)).toFixed(1), Y = b => (sz.t + fl.yaxis.l2p(b)).toFixed(1), out = [];
    out.push(`<defs><clipPath id="fxclip"><rect x="${sz.l}" y="${sz.t}" width="${sz.w}" height="${sz.h}"/></clipPath></defs><g clip-path="url(#fxclip)">`);
    if (rip != null) {
      for (let k = 0; k < 3; k++) {
        const ph = ((rip / 1.6) + k / 3) % 1;
        out.push(`<circle cx="${X(S.ts[0])}" cy="${Y(S.ts[1])}" r="${(6 + 46 * ph).toFixed(1)}" fill="none" stroke="${c.dark ? '#fff' : '#10223a'}" stroke-opacity="${((c.dark ? 0.8 : 0.6) * (1 - ph)).toFixed(3)}" stroke-width="2"/>`);
      }
    }
    for (const p of paths) {
      const n = p.pts.length; if (n < 2) continue;
      const a = p.pts[n - 2], b = p.pts[n - 1];
      out.push(`<line x1="${X(a[0])}" y1="${Y(a[1])}" x2="${X(b[0])}" y2="${Y(b[1])}" stroke="${p.color}" stroke-width="2.5"/>`);
    }
    for (const ball of balls) {
      const x = +X(ball.p[0]), y = +Y(ball.p[1]);
      out.push(`<circle cx="${x}" cy="${y}" r="7.5" fill="${ball.color}" stroke="rgba(0,0,0,.5)"/><circle cx="${(x - 2.3).toFixed(1)}" cy="${(y - 2.3).toFixed(1)}" r="2.5" fill="#fff" fill-opacity=".85"/>`);
    }
    out.push('</g>');
    fx.innerHTML = out.join('');
  }

  // 3D surface export: download as .svg (works on GitHub Pages), or copy the SVG text
  function surfaceSvg() { return surf3d.toSVG(colors().bg); }
  $('svgDl').addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([surfaceSvg()], { type: 'image/svg+xml' }));
    const a = document.createElement('a'); a.href = url; a.download = 'cost-surface.svg';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
  $('svgCopy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(surfaceSvg()); $('svgMsg').textContent = 'SVG copied.'; }
    catch (e) { $('svgMsg').textContent = 'Copy was blocked by the browser.'; }
    setTimeout(() => { $('svgMsg').textContent = ''; }, 2500);
  });

  function showStep(k) {
    step = k;
    $('step').value = k;
    $('stepOut').textContent = `k = ${k}`;
    if (!S.runs.length) return;
    const idx = S.runs.map((_, i) => i + 1);
    const qs = S.runs.map(r => slicePath(r, k));
    Plotly.restyle('contour', { x: qs.map(q => q.map(v => v[0])), y: qs.map(q => q.map(v => v[1])) }, idx);
    Plotly.relayout('curve', { 'shapes[0].x0': k, 'shapes[0].x1': k });
  }
  function seek(t) {
    u = Math.max(0, Math.min(t, maxStep()));
    const k = Math.floor(u);
    if (k !== step) showStep(k);
    drawFrame();
  }

  function tick(now) {
    const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now;
    ripple += dt;
    const max = maxStep();
    if (playing) {
      // about 10 s for a 100-step run at normal speed; short runs (Newton) still get 2.5 steps a second
      const rate = Math.max(2.5, max / 10) * (+$('speed').value || 1);
      const nu = u + rate * dt;
      if (nu >= max) { seek(max); playing = false; tail = 2.5; $('play').textContent = 'Replay'; }
      else seek(nu);
    } else if (tail > 0) { tail -= dt; drawFrame(); }
    if (playing || tail > 0) raf = requestAnimationFrame(tick); else { raf = 0; drawFrame(); }
  }
  function startLoop() { if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick); } }
  function stop() { playing = false; $('play').textContent = S && u >= maxStep() ? 'Replay' : 'Play'; }
  function play() {
    if (playing) return stop();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { seek(maxStep()); return; }
    if (u >= maxStep()) { u = 0; step = -1; seek(0); }
    playing = true; tail = 0; $('play').textContent = 'Pause';
    startLoop();
  }

  for (const id of [...BASE.filter(k => k !== 'lam' && k !== 'mp'), ...HP_IDS]) $(id).addEventListener('change', rerun);
  // λ or the model parameter change the cost itself, so re-suggest step sizes for it
  for (const id of ['lam', 'mp']) $(id).addEventListener('change', () => { setDefaults(true); rerun(); });
  $('methods').addEventListener('change', () => { methodUi(); rerun(); });
  $('model').addEventListener('change', () => { modelUi(); setDefaults(false); rerun(); });
  $('center').addEventListener('change', () => { setDefaults(true); rerun(); });
  $('slice').addEventListener('change', () => { drawConvex(colors()); save(); });
  $('newData').addEventListener('click', () => { seed = Math.floor(Math.random() * 1e9); setDefaults(true); rerun(); });
  $('reset').addEventListener('click', () => {
    seed = 7; $('center').checked = false;
    for (const k of Object.keys(O.METHODS)) $('m_' + k).checked = DEFAULT_METHODS.includes(k);
    methodUi(); setDefaults(false); rerun();
  });
  $('play').addEventListener('click', play);
  $('step').addEventListener('input', () => { stop(); seek(+$('step').value); });
  

  // redraw when the viewer's theme changes
  const themeObs = new MutationObserver(() => { if (S) { methodUi(); drawAll(); } });
  themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (S) { methodUi(); drawAll(); } });

  // ---------- start ----------
  if (!window.Plotly || !O) {
    $('notes').innerHTML = '<h2>Charts could not load</h2><p>The page needs the Plotly library from cdn.plot.ly. Check the network connection and reload.</p>';
  } else {
    if (!load()) {
      $('model').value = 'linreg';
      for (const k of DEFAULT_METHODS) $('m_' + k).checked = true;
      setDefaults(false);
    }
    modelUi(); methodUi();
    rerun();
    // click the contour map to pick a new start point
    $('contour').on('plotly_relayout', () => drawFrame());
    window.addEventListener('resize', () => drawFrame());
    $('contour').on('plotly_click', ev => {
      const pt = ev.points && ev.points[0];
      if (!pt) return;
      $('w0').value = +(+pt.x).toFixed(2);
      $('b0').value = +(+pt.y).toFixed(2);
      rerun();
    });
  }
}
