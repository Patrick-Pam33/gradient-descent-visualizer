// Math core: synthetic data, cost functions (value, gradient, Hessian) and optimizers.
// No DOM here, so it can be tested in Node:  node -e "require('./optim.js')"
// Every model has exactly two parameters, θ = (w, b), so its cost can be drawn as a surface.
(function (root) {
  'use strict';

  // ---------- random numbers (seeded, so a seed always gives the same data) ----------
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
  function poisson(r, lam) { const L = Math.exp(-lam); let k = 0, p = 1; do { k++; p *= r(); } while (p > L); return k - 1; }

  const sigmoid = z => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const softplus = z => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));
  const logcosh = r => { const a = Math.abs(r); return a + Math.log1p(Math.exp(-2 * a)) - Math.LN2; };

  // ---------- per-sample losses ℓ(z, y) with first and second derivative in z ----------
  // z is the model's score w·φ(x) + b. mp is the model's extra parameter (Huber δ, quantile τ).
  const LOSS = {
    sq: (z, y) => { const r = z - y; return [r * r / 2, r, 1]; },
    huber: (z, y, d) => { const r = z - y, a = Math.abs(r); return a <= d ? [r * r / 2, r, 1] : [d * (a - d / 2), d * Math.sign(r), 0]; },
    logcosh: (z, y) => { const r = z - y, t = Math.tanh(r); return [logcosh(r), t, 1 - t * t]; },
    pinball: (z, y, tau) => { const r = y - z; return r > 0 ? [tau * r, -tau, 0] : [(tau - 1) * r, 1 - tau, 0]; },
    poisson: (z, y) => { const e = Math.exp(Math.min(z, 50)); return [e - y * z, e - y, e]; },
    logistic: (z, y) => { const p = sigmoid(z); return [softplus(z) - y * z, p - y, p * (1 - p)]; },
    sqhinge: (z, y) => { const h = 1 - y * z; return h > 0 ? [h * h, -2 * h * y, 2] : [0, 0, 0]; },
    hinge: (z, y) => { const h = 1 - y * z; return h > 0 ? [h, -y, 0] : [0, 0, 0]; },
    exp: (z, y) => { const e = Math.exp(Math.min(-y * z, 50)); return [e, -y * e, e]; },
    perceptron: (z, y) => { const m = -y * z; return m > 0 ? [m, -y, 0] : [0, 0, 0]; }
  };

  // ---------- the model catalogue ----------
  // data: which synthetic set. phi: feature map. reg: l2 | l1 | enet. lam: default λ.
  // span / spanC: half-widths of the plotted (w, b) box, raw and centered feature.
  // smooth: false when the cost has kinks (subgradients only, no true Hessian).
  const MODELS = {
    linreg:   { group: 'Regression', name: 'Linear regression (least squares)', loss: 'sq', data: 'reg', reg: 'l2', lam: 0, span: [3, 8], spanC: [3, 5] },
    ridge:    { group: 'Regression', name: 'Ridge regression (L2)', loss: 'sq', data: 'reg', reg: 'l2', lam: 2, span: [3, 8], spanC: [3, 5] },
    lasso:    { group: 'Regression', name: 'Lasso regression (L1)', loss: 'sq', data: 'reg', reg: 'l1', lam: 2, span: [3, 8], spanC: [3, 5], smooth: false },
    enet:     { group: 'Regression', name: 'Elastic net (L1 + L2)', loss: 'sq', data: 'reg', reg: 'enet', lam: 2, mp: 0.5, mpLabel: 'L1 share r (0 = ridge, 1 = lasso)', span: [3, 8], spanC: [3, 5], smooth: false },
    huber:    { group: 'Regression', name: 'Huber regression (robust)', loss: 'huber', data: 'reg', reg: 'l2', lam: 0, mp: 1, mpLabel: 'Huber threshold δ', span: [3, 8], spanC: [3, 5] },
    logcosh:  { group: 'Regression', name: 'Log-cosh regression', loss: 'logcosh', data: 'reg', reg: 'l2', lam: 0, span: [3, 8], spanC: [3, 5] },
    quantile: { group: 'Regression', name: 'Quantile regression (pinball loss)', loss: 'pinball', data: 'reg', reg: 'l2', lam: 0, mp: 0.8, mpLabel: 'Quantile τ (0 to 1)', span: [3, 8], spanC: [3, 5], smooth: false },
    poly:     { group: 'Regression', name: 'Polynomial regression (y ≈ w·x² + b)', loss: 'sq', data: 'poly', phi: 'x2', reg: 'l2', lam: 0, span: [1.2, 5], spanC: [1.2, 3] },
    poisson:  { group: 'Regression', name: 'Poisson regression (count data)', loss: 'poisson', data: 'poisson', reg: 'l2', lam: 0, span: [1, 2], spanC: [1, 1.2] },
    logreg:   { group: 'Classification', name: 'Logistic regression (log loss)', loss: 'logistic', data: 'bin01', reg: 'l2', lam: 0.01, span: [4, 14], spanC: [4, 5] },
    softmax:  { group: 'Classification', name: 'Softmax regression (3 classes)', custom: 'softmax', data: 'multi3', reg: 'l2', lam: 0.01, span: [3, 6], spanC: [3, 4] },
    svm2:     { group: 'Classification', name: 'SVM, squared hinge (smooth)', loss: 'sqhinge', data: 'binpm', reg: 'l2', lam: 0.1, span: [3, 9], spanC: [3, 4] },
    svm1:     { group: 'Classification', name: 'SVM, hinge (non-smooth)', loss: 'hinge', data: 'binpm', reg: 'l2', lam: 0.1, span: [3, 9], spanC: [3, 4], smooth: false },
    expo:     { group: 'Classification', name: 'Exponential loss (AdaBoost-style)', loss: 'exp', data: 'binpm', reg: 'l2', lam: 0.01, span: [2.5, 8], spanC: [2.5, 3] },
    perceptron: { group: 'Classification', name: 'Perceptron loss (+ L2)', loss: 'perceptron', data: 'binpm', reg: 'l2', lam: 0.05, span: [2, 6], spanC: [2, 3], smooth: false },
    nn:       { group: 'Neural network', name: 'Tiny neural net: ŷ = w·tanh(b·x) (non-convex)', custom: 'nn', data: 'nn', reg: 'l2', lam: 0, view: [[-3.5, 3.5], [-3.5, 3.5]], noCenter: true }
  };

  // ---------- data ----------
  function makeData(kind, seed, center) {
    const spec = MODELS[kind], r = rng(seed), n = 40;
    let X = [], Y = [];
    for (let i = 0; i < n; i++) {
      switch (spec.data) {
        case 'reg': { const x = r() * 6; let y = 1.5 * x + 2 + 0.8 * gauss(r); if (i < 3) y += 7; X.push(x); Y.push(y); break; } // 3 outliers
        case 'poly': { const x = -3 + 6 * r(); X.push(x); Y.push(0.5 * x * x + 1 + 0.5 * gauss(r)); break; }
        case 'poisson': { const x = 3 * r(); X.push(x); Y.push(poisson(r, Math.exp(0.7 * x - 0.3))); break; }
        case 'bin01': case 'binpm': { const c = i % 2, x = (c ? 4 : 2) + 0.9 * gauss(r); X.push(x); Y.push(spec.data === 'bin01' ? c : (c ? 1 : -1)); break; }
        case 'multi3': { const c = i % 3, x = 1 + 2 * c + 0.8 * gauss(r); X.push(x); Y.push(c); break; }
        case 'nn': { const x = -2 + 4 * r(); X.push(x); Y.push(2 * Math.tanh(1.5 * x) + 0.2 * gauss(r)); break; }
      }
    }
    let F = spec.phi === 'x2' ? X.map(x => x * x) : X.slice();
    let mean = 0;
    if (center && !spec.noCenter) { mean = F.reduce((s, v) => s + v, 0) / n; F = F.map(v => v - mean); }
    return { X, F, Y, mean };
  }

  // ---------- cost functions ----------
  // Returns { f(w,b), g(w,b,idx?), H(w,b) -> [Hww, Hwb, Hbb], smooth }.
  // g accepts an optional list of sample indices (mini-batch) for SGD.
  function makeModel(kind, data, lam, mp) {
    const spec = MODELS[kind], { F, Y } = data, n = F.length, ALL = [...Array(n).keys()];
    if (mp === undefined || !isFinite(mp)) mp = spec.mp;
    // regularizer on w only (the bias is not penalized)
    const rf = spec.reg === 'l1' ? w => lam * Math.abs(w) : spec.reg === 'enet' ? w => lam * (mp * Math.abs(w) + (1 - mp) / 2 * w * w) : w => lam / 2 * w * w;
    const rg = spec.reg === 'l1' ? w => lam * Math.sign(w) : spec.reg === 'enet' ? w => lam * (mp * Math.sign(w) + (1 - mp) * w) : w => lam * w;
    const rh = spec.reg === 'l1' ? 0 : spec.reg === 'enet' ? lam * (1 - mp) : lam;
    const smooth = spec.smooth !== false;

    if (spec.custom === 'softmax') {
      // logits z_k = k·w·x − k²·b for classes k = 0, 1, 2 (tied weights, two parameters).
      // Still softmax cross-entropy and still convex, since the logits are linear in θ.
      const per = (w, b, i, want) => {
        const x = F[i], z = [0, w * x - b, 2 * w * x - 4 * b], m = Math.max(...z);
        const e = z.map(v => Math.exp(v - m)), s = e[0] + e[1] + e[2], p = e.map(v => v / s);
        const A = [[0, 0], [x, -1], [2 * x, -4]];
        if (want === 0) return m + Math.log(s) - z[Y[i]];
        let gw = 0, gb = 0;
        for (let k = 0; k < 3; k++) { const d = p[k] - (k === Y[i] ? 1 : 0); gw += d * A[k][0]; gb += d * A[k][1]; }
        if (want === 1) return [gw, gb];
        let mw = 0, mb = 0, a = 0, c = 0, dd = 0;
        for (let k = 0; k < 3; k++) { mw += p[k] * A[k][0]; mb += p[k] * A[k][1]; a += p[k] * A[k][0] ** 2; c += p[k] * A[k][0] * A[k][1]; dd += p[k] * A[k][1] ** 2; }
        return [a - mw * mw, c - mw * mb, dd - mb * mb];
      };
      return {
        smooth,
        f(w, b) { let s = 0; for (let i = 0; i < n; i++) s += per(w, b, i, 0); return s / n + rf(w); },
        g(w, b, idx = ALL) { let gw = 0, gb = 0; for (const i of idx) { const q = per(w, b, i, 1); gw += q[0]; gb += q[1]; } return [gw / idx.length + rg(w), gb / idx.length]; },
        H(w, b) { let a = 0, c = 0, d = 0; for (let i = 0; i < n; i++) { const q = per(w, b, i, 2); a += q[0]; c += q[1]; d += q[2]; } return [a / n + rh, c / n, d / n]; }
      };
    }

    if (spec.custom === 'nn') {
      // one hidden tanh unit, squared error: J = (1/2n) Σ (w·tanh(b·x) − y)²
      return {
        smooth,
        f(w, b) { let s = 0; for (let i = 0; i < n; i++) { const r = w * Math.tanh(b * F[i]) - Y[i]; s += r * r; } return s / (2 * n) + rf(w); },
        g(w, b, idx = ALL) {
          let gw = 0, gb = 0;
          for (const i of idx) { const x = F[i], t = Math.tanh(b * x), r = w * t - Y[i]; gw += r * t; gb += r * w * x * (1 - t * t); }
          return [gw / idx.length + rg(w), gb / idx.length];
        },
        H(w, b) {
          let a = 0, c = 0, d = 0;
          for (let i = 0; i < n; i++) {
            const x = F[i], t = Math.tanh(b * x), s = 1 - t * t, r = w * t - Y[i];
            a += t * t; c += w * x * s * t + r * x * s; d += (w * x * s) ** 2 - 2 * r * w * x * x * t * s;
          }
          return [a / n + rh, c / n, d / n];
        }
      };
    }

    // generalized linear model: z = w·φ(x) + b
    const L = LOSS[spec.loss];
    return {
      smooth,
      f(w, b) { let s = 0; for (let i = 0; i < n; i++) s += L(w * F[i] + b, Y[i], mp)[0]; return s / n + rf(w); },
      g(w, b, idx = ALL) { let gw = 0, gb = 0; for (const i of idx) { const d = L(w * F[i] + b, Y[i], mp)[1]; gw += d * F[i]; gb += d; } return [gw / idx.length + rg(w), gb / idx.length]; },
      H(w, b) { let a = 0, c = 0, d = 0; for (let i = 0; i < n; i++) { const h = L(w * F[i] + b, Y[i], mp)[2]; a += h * F[i] * F[i]; c += h * F[i]; d += h; } return [a / n + rh, c / n, d / n]; }
    };
  }

  // eigenvalues / eigenvectors of a symmetric 2×2 [a c; c d]
  function eig2([a, c, d]) {
    const m = (a + d) / 2, r = Math.hypot((a - d) / 2, c), l1 = m - r, l2 = m + r;
    let v = Math.abs(c) > 1e-14 ? [l1 - d, c] : (a <= d ? [1, 0] : [0, 1]);
    const k = Math.hypot(v[0], v[1]); v = [v[0] / k, v[1] / k];
    return { min: l1, max: l2, vMin: v, vMax: [-v[1], v[0]] };
  }

  function nelderMead(f, x0, step, iters) {
    const mk = p => ({ p, v: f(p[0], p[1]) });
    let S = [x0, [x0[0] + step[0], x0[1]], [x0[0], x0[1] + step[1]]].map(mk);
    for (let k = 0; k < iters; k++) {
      S.sort((A, B) => A.v - B.v);
      const [B, G, W] = S, c = [(B.p[0] + G.p[0]) / 2, (B.p[1] + G.p[1]) / 2];
      const at = t => mk([c[0] + t * (W.p[0] - c[0]), c[1] + t * (W.p[1] - c[1])]);
      const R = at(-1);
      if (R.v < B.v) { const E = at(-2); S[2] = E.v < R.v ? E : R; }
      else if (R.v < G.v) S[2] = R;
      else { const C = at(0.5); if (C.v < W.v) S[2] = C; else S = [B, mk([(B.p[0] + G.p[0]) / 2, (B.p[1] + G.p[1]) / 2]), mk([(B.p[0] + W.p[0]) / 2, (B.p[1] + W.p[1]) / 2])]; }
    }
    S.sort((A, B) => A.v - B.v);
    return S[0].p;
  }

  // Reference minimizer θ*: coarse grid search, then polish (safeguarded Newton if smooth,
  // Nelder–Mead otherwise). The grid start also keeps non-convex models off saddle points.
  function minimize(M) {
    let best = [0, 0], bv = Infinity;
    for (let i = 0; i <= 60; i++) for (let j = 0; j <= 60; j++) {
      const w = -8 + 16 * i / 60, b = -30 + 60 * j / 60, v = M.f(w, b);
      if (v < bv) { bv = v; best = [w, b]; }
    }
    let [w, b] = best;
    if (M.smooth) {
      for (let k = 0; k < 300; k++) {
        const [gw, gb] = M.g(w, b);
        if (Math.hypot(gw, gb) < 1e-13) break;
        let [a, c, d] = M.H(w, b);
        const e = eig2([a, c, d]).min, shift = e < 1e-10 ? 1e-10 - e + 1e-6 : 0; // keep the system positive definite
        a += shift; d += shift;
        const det = a * d - c * c;
        let sw = (d * gw - c * gb) / det, sb = (a * gb - c * gw) / det;
        if (!isFinite(sw) || !isFinite(sb)) { sw = gw; sb = gb; }
        const f0 = M.f(w, b); let t = 1;
        while (t > 1e-14 && !(M.f(w - t * sw, b - t * sb) <= f0)) t /= 2;
        w -= t * sw; b -= t * sb;
      }
      return [w, b];
    }
    let p = [w, b];
    for (let r = 0; r < 5; r++) p = nelderMead((x, y) => M.f(x, y), p, [0.2, 0.75], 400);
    return p;
  }

  // Gamma function (Lanczos approximation, g = 7), accurate to ~1e-15 for x > 0
  const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function gammaFn(x) {
    if (x < 0.5) return Math.PI / (Math.sin(Math.PI * x) * gammaFn(1 - x));
    x -= 1;
    let a = LG[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
    return Math.sqrt(2 * Math.PI) * Math.pow(t, x + 0.5) * Math.exp(-t) * a;
  }

  // ---------- optimizers ----------
  const METHODS = {
    gd:       { name: 'Gradient descent', params: ['gdLr'] },
    sgd:      { name: 'Mini-batch SGD', params: ['sgdLr', 'batch'] },
    momentum: { name: 'Momentum (heavy ball)', params: ['momLr', 'momBeta'] },
    nag:      { name: 'Nesterov accelerated', params: ['nagLr', 'beta'] },
    adagrad:  { name: 'Adagrad', params: ['adagradLr'] },
    rmsprop:  { name: 'RMSProp', params: ['rmsLr', 'rho'] },
    adam:     { name: 'Adam', params: ['adamLr', 'b1', 'b2'] },
    newton:   { name: "Newton's method", params: ['alpha', 'mu'] },
    bfgs:     { name: 'BFGS (quasi-Newton)', params: ['bfgsC'] },
    gna:      { name: 'GNA', params: ['gnaSigma', 'gnaAlpha', 'gnaGamma'] }
  };

  // Run one optimizer from start. Returns { path: [[w, b, J], ...], status }.
  function run(method, M, start, p, n) {
    let w = start[0], b = start[1];
    const path = [[w, b, M.f(w, b)]], eps = 1e-8;
    let status = 'max', vw = 0, vb = 0, sw = 0, sb = 0, t = 0;
    let Hi = null, g = M.g(w, b);
    const r = rng(12345), N = n || 40;
    const hist = [[w, b], [w, b]]; // GNA: x0 = x1 = start
    for (let k = 0; k < p.iters; k++) {
      t++;
      switch (method) {
        case 'gd': w -= p.gdLr * g[0]; b -= p.gdLr * g[1]; break;
        case 'sgd': {
          const B = Math.max(1, Math.min(N, Math.round(p.batch))), idx = [];
          for (let i = 0; i < B; i++) idx.push(Math.floor(r() * N));
          const q = M.g(w, b, idx); w -= p.sgdLr * q[0]; b -= p.sgdLr * q[1]; break;
        }
        case 'momentum': vw = p.momBeta * vw - p.momLr * g[0]; vb = p.momBeta * vb - p.momLr * g[1]; w += vw; b += vb; break;
        case 'nag': {
          const q = M.g(w + p.beta * vw, b + p.beta * vb);
          vw = p.beta * vw - p.nagLr * q[0]; vb = p.beta * vb - p.nagLr * q[1]; w += vw; b += vb; break;
        }
        case 'adagrad': sw += g[0] * g[0]; sb += g[1] * g[1]; w -= p.adagradLr * g[0] / (Math.sqrt(sw) + eps); b -= p.adagradLr * g[1] / (Math.sqrt(sb) + eps); break;
        case 'rmsprop':
          sw = p.rho * sw + (1 - p.rho) * g[0] * g[0]; sb = p.rho * sb + (1 - p.rho) * g[1] * g[1];
          w -= p.rmsLr * g[0] / (Math.sqrt(sw) + eps); b -= p.rmsLr * g[1] / (Math.sqrt(sb) + eps); break;
        case 'adam': {
          vw = p.b1 * vw + (1 - p.b1) * g[0]; vb = p.b1 * vb + (1 - p.b1) * g[1];
          sw = p.b2 * sw + (1 - p.b2) * g[0] * g[0]; sb = p.b2 * sb + (1 - p.b2) * g[1] * g[1];
          const c1 = 1 - p.b1 ** t, c2 = 1 - p.b2 ** t;
          w -= p.adamLr * (vw / c1) / (Math.sqrt(sw / c2) + eps); b -= p.adamLr * (vb / c1) / (Math.sqrt(sb / c2) + eps); break;
        }
        case 'newton': {
          let [a, c, d] = M.H(w, b); a += p.mu; d += p.mu;
          const det = a * d - c * c;
          let dw, db;
          if (Math.abs(det) < 1e-14) { dw = g[0]; db = g[1]; } // singular Hessian: fall back to a gradient step
          else { dw = (d * g[0] - c * g[1]) / det; db = (a * g[1] - c * g[0]) / det; }
          w -= p.alpha * dw; b -= p.alpha * db; break;
        }
        case 'bfgs': {
          if (!Hi) { const s0 = 1 / Math.max(eig2(M.H(w, b)).max, 1e-3); Hi = [s0, 0, s0]; } // inverse-Hessian guess
          let dw = -(Hi[0] * g[0] + Hi[1] * g[1]), db = -(Hi[1] * g[0] + Hi[2] * g[1]);
          let slope = g[0] * dw + g[1] * db;
          if (!(slope < 0)) { Hi = [1, 0, 1]; dw = -g[0]; db = -g[1]; slope = -(g[0] ** 2 + g[1] ** 2); }
          const f0 = M.f(w, b); let s = 1;
          while (s > 1e-10 && !(M.f(w + s * dw, b + s * db) <= f0 + p.bfgsC * s * slope)) s /= 2; // Armijo backtracking
          const nw = w + s * dw, nb = b + s * db, ng = M.g(nw, nb);
          const S = [nw - w, nb - b], Yv = [ng[0] - g[0], ng[1] - g[1]], sy = S[0] * Yv[0] + S[1] * Yv[1];
          if (sy > 1e-12) { // H ← (I − ρsyᵀ) H (I − ρysᵀ) + ρssᵀ
            const rho = 1 / sy, Hy = [Hi[0] * Yv[0] + Hi[1] * Yv[1], Hi[1] * Yv[0] + Hi[2] * Yv[1]], yHy = Yv[0] * Hy[0] + Yv[1] * Hy[1];
            const k2 = (1 + rho * yHy) * rho;
            Hi = [Hi[0] - rho * 2 * Hy[0] * S[0] + k2 * S[0] * S[0], Hi[1] - rho * (Hy[0] * S[1] + Hy[1] * S[0]) + k2 * S[0] * S[1], Hi[2] - rho * 2 * Hy[1] * S[1] + k2 * S[1] * S[1]];
          }
          w = nw; b = nb; break;
        }
      }
      if (method === 'gna') {
        // Algorithm 5 (GNA). k = t starts at 1; hist[k] = x_k.
        //   y_k = x_k + (x_k − x_{k−1})
        //   b_n = (n+1)^(1−γ) − n^(1−γ)   (so b_0 = 1)
        //   σ_k = σ (k + α − 1) / k,   μ_k = 1 / ((α − 1) Γ(2 − γ) σ_k^((1−γ)/2))
        //   D = k − 1 + (α − 1) μ_k b_0
        //   a1 = (α−1) μ_k b_0 / D,  a2 = (α−1) μ_k / D,  a3 = (k − 1) / D,  a4 = σ_k k / D
        //   d_k = a1 x_k + a2 Σ_{n=1}^{k−1} b_n (x_{k+1−n} − x_{k−n})
        //   s_k = a3 y_k − a4 ∇f(y_k)      (minus: a descent step; see README)
        //   x_{k+1} = d_k + s_k
        const k = t, A = p.gnaAlpha, G = p.gnaGamma, xk = hist[k], xm = hist[k - 1];
        const y = [2 * xk[0] - xm[0], 2 * xk[1] - xm[1]];
        const sk = p.gnaSigma * (k + A - 1) / k;
        const mu = 1 / ((A - 1) * gammaFn(2 - G) * Math.pow(sk, (1 - G) / 2));
        const D = k - 1 + (A - 1) * mu;
        const a1 = (A - 1) * mu / D, a2 = (A - 1) * mu / D, a3 = (k - 1) / D, a4 = sk * k / D;
        let mw = 0, mb = 0;
        for (let m = 1; m <= k - 1; m++) {
          const bn = Math.pow(m + 1, 1 - G) - Math.pow(m, 1 - G);
          mw += bn * (hist[k + 1 - m][0] - hist[k - m][0]); mb += bn * (hist[k + 1 - m][1] - hist[k - m][1]);
        }
        const gy = M.g(y[0], y[1]);
        w = a1 * xk[0] + a2 * mw + a3 * y[0] - a4 * gy[0];
        b = a1 * xk[1] + a2 * mb + a3 * y[1] - a4 * gy[1];
        hist.push([w, b]);
      }
      const J = M.f(w, b);
      if (!isFinite(J) || !isFinite(w) || !isFinite(b) || Math.abs(w) > 1e6 || Math.abs(b) > 1e6) { status = 'diverged'; break; }
      path.push([w, b, J]);
      g = M.g(w, b);
      if (Math.hypot(g[0], g[1]) < p.tol) { status = 'converged'; break; }
    }
    return { path, status };
  }

  // Suggested hyperparameters for a model, from the curvature L at θ* and the plotted box.
  // GD sits at 1.9/L, near its 2/L stability limit, so the zigzag is obvious.
  function defaults(kind, M, ts, center) {
    const spec = MODELS[kind];
    let view, sp;
    if (spec.view) { view = spec.view; sp = [(view[0][1] - view[0][0]) / 2, (view[1][1] - view[1][0]) / 2]; }
    else { sp = center ? spec.spanC : spec.span; view = [[ts[0] - sp[0], ts[0] + sp[0]], [ts[1] - sp[1], ts[1] + sp[1]]]; }
    const start = kind === 'nn' ? [0.4, -2.6] : [+(ts[0] - 0.6 * sp[0]).toFixed(1), +(ts[1] + 0.5 * sp[1]).toFixed(1)];
    // L = largest curvature seen at θ* or at the start (losses like exp grow steeper far away)
    const L = Math.max(eig2(M.H(ts[0], ts[1])).max, eig2(M.H(start[0], start[1])).max), scale = (sp[0] + sp[1]) / 2;
    const curv = !['hinge', 'pinball', 'perceptron'].includes(spec.loss) && L > 1e-6;
    const base = curv ? 1 / L : scale / 60; // subgradient methods: step ~ box size
    return {
      view, start, L,
      p: {
        gdLr: +((spec.smooth === false ? 1 : 1.9) * base).toPrecision(2), sgdLr: +(0.8 * base).toPrecision(2), batch: 8,
        momLr: +(0.15 * base).toPrecision(2), momBeta: 0.9,
        nagLr: +(1 * base).toPrecision(2), beta: 0.9,
        adagradLr: +(scale / 6).toPrecision(2), rmsLr: +(scale / 50).toPrecision(2), rho: 0.9,
        adamLr: +(scale / 25).toPrecision(2), b1: 0.9, b2: 0.999,
        alpha: 1, mu: spec.smooth === false ? 1 : 0.0001, bfgsC: 0.0001,
        gnaSigma: +(0.5 * base).toPrecision(2), gnaAlpha: 3, gnaGamma: 0.9,
        iters: 100, tol: 0.000001
      }
    };
  }

  const api = { gammaFn, rng, makeData, makeModel, eig2, minimize, run, defaults, MODELS, METHODS, nelderMead };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Optim = api;
})(typeof self !== 'undefined' ? self : this);
