// A small 3D surface renderer that draws into an <svg> (vector output, no WebGL needed).
// Draws a height-coloured, shaded mesh of J(w, b), optimizer paths riding on it, balls, and
// "drain" ripples at the minimizer. Drag to rotate. toSVG() returns a standalone SVG file.
(function (root) {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';

  // vivid height colormap: low = deep violet/blue, high = orange/red
  const STOPS = [[0, [38, 24, 110]], [0.15, [36, 90, 200]], [0.32, [25, 165, 200]], [0.5, [60, 196, 138]], [0.66, [182, 222, 78]], [0.8, [255, 210, 63]], [0.92, [255, 122, 26]], [1, [222, 51, 92]]];
  function cmap(t) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 1; i < STOPS.length; i++) {
      if (t <= STOPS[i][0]) {
        const [p0, c0] = STOPS[i - 1], [p1, c1] = STOPS[i], f = (t - p0) / (p1 - p0);
        return [c0[0] + f * (c1[0] - c0[0]), c0[1] + f * (c1[1] - c0[1]), c0[2] + f * (c1[2] - c0[2])];
      }
    }
    return STOPS[STOPS.length - 1][1];
  }
  const ZH = 1.1; // vertical exaggeration of the normalized height
  const LIGHT = (() => { const v = [-0.45, -0.55, 0.7], n = Math.hypot(...v); return v.map(x => x / n); })();
  const r1 = v => Math.round(v * 10) / 10;
  const pts = P => P.map(p => r1(p[0]) + ',' + r1(p[1])).join(' ');
  const esc = s => String(s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

  class Surface3D {
    constructor(svg) {
      this.svg = svg;
      svg.setAttribute('xmlns', NS);
      svg.innerHTML = '<g class="s3-surf"></g><g class="s3-dyn"></g>';
      this.gs = svg.querySelector('.s3-surf'); this.gd = svg.querySelector('.s3-dyn');
      this.yaw = -0.7; this.pitch = 0.62;
      this.dirty = true; this.d = null; this.frame = null; this.pending = false;
      let drag = null;
      svg.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY }; svg.setPointerCapture(e.pointerId); });
      svg.addEventListener('pointermove', e => {
        if (!drag) return;
        this.yaw += (e.clientX - drag.x) * 0.01;
        this.pitch = Math.max(0.08, Math.min(1.52, this.pitch + (e.clientY - drag.y) * 0.008));
        drag = { x: e.clientX, y: e.clientY };
        this.dirty = true; this.schedule();
      });
      const end = () => { drag = null; };
      svg.addEventListener('pointerup', end); svg.addEventListener('pointercancel', end);
      this.ro = new ResizeObserver(() => { this.dirty = true; this.schedule(); });
      this.ro.observe(svg);
    }
    schedule() { if (!this.pending) { this.pending = true; requestAnimationFrame(() => { this.pending = false; this.redraw(); }); } }

    // d: { ws, bs, Z (rows over b, cols over w), Jmin, Jmax (surface is cut off smoothly above Jmax), ts, wr, br, ink, line }
    setData(d) {
      this.d = d;
      const stride = Math.max(1, Math.ceil(d.ws.length / 40));
      const ix = []; for (let i = 0; i < d.ws.length; i += stride) ix.push(i);
      if (ix[ix.length - 1] !== d.ws.length - 1) ix.push(d.ws.length - 1);
      const jy = []; for (let j = 0; j < d.bs.length; j += stride) jy.push(j);
      if (jy[jy.length - 1] !== d.bs.length - 1) jy.push(d.bs.length - 1);
      this.gx = ix.map(i => this.nx(d.ws[i]));
      this.gy = jy.map(j => this.ny(d.bs[j]));
      this.gz = jy.map(j => ix.map(i => (d.Z[j][i] == null || !isFinite(d.Z[j][i]) ? null : (d.Z[j][i] - d.Jmin) / Math.max(d.Jmax - d.Jmin, 1e-12))));
      this.dirty = true;
    }
    nx(w) { const [a, b] = this.d.wr; return 2 * (w - a) / (b - a) - 1; }
    ny(v) { const [a, b] = this.d.br; return 2 * (v - a) / (b - a) - 1; }
    nz(J) { const { Jmin, Jmax } = this.d; return Math.max(0, Math.min(1, (J - Jmin) / Math.max(Jmax - Jmin, 1e-12))); }

    // orthographic camera: yaw about the vertical axis, pitch = elevation
    proj(x, y, z) {
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const xr = x * cy - y * sy, yr = x * sy + y * cy, zz = (z - 0.5) * ZH;
      return [this.ox + this.s * xr, this.oy - this.s * (zz * cp + yr * sp), -yr * cp + zz * sp];
    }

    size() {
      const r = this.svg.getBoundingClientRect();
      const W = Math.max(50, Math.round(r.width)), H = Math.max(50, Math.round(r.height));
      this.svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      this.svg.setAttribute('width', W); this.svg.setAttribute('height', H);
      this.W = W; this.H = H;
      this.s = Math.min(W, H * 1.1) * 0.31; this.ox = W / 2; this.oy = H / 2 + 34;
    }

    // static layer: floor, axes, shaded surface (one <polygon> per cell, far to near), height contours
    buildSurface() {
      this.size();
      const d = this.d, gx = this.gx, gy = this.gy, gz = this.gz, nI = gx.length, nJ = gy.length, out = [];
      const fl = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => this.proj(x, y, 0));
      out.push(`<polygon points="${pts(fl)}" fill="none" stroke="${d.line}"/>`);
      for (let t = -0.5; t <= 0.501; t += 0.5) {
        const a = this.proj(t, -1, 0), b = this.proj(t, 1, 0), c = this.proj(-1, t, 0), e = this.proj(1, t, 0);
        out.push(`<polyline points="${pts([a, b])}" stroke="${d.line}" fill="none"/><polyline points="${pts([c, e])}" stroke="${d.line}" fill="none"/>`);
      }
      const lab = (x, y, z, txt, anchor) => { const p = this.proj(x, y, z); out.push(`<text x="${r1(p[0])}" y="${r1(p[1])}" fill="${d.ink}" font-family="Inter, sans-serif" font-size="12" text-anchor="${anchor || 'middle'}">${esc(txt)}</text>`); };
      lab(0, -1.25, 0, 'w'); lab(-1.25, 0, 0, 'b');
      const z0 = this.proj(-1, 1, 0), z1 = this.proj(-1, 1, 1);
      out.push(`<polyline points="${pts([z0, z1])}" stroke="${d.line}" fill="none"/>`);
      { const p = z1; out.push(`<text x="${r1(p[0] - 6)}" y="${r1(p[1] + 4)}" fill="${d.ink}" font-family="Inter, sans-serif" font-size="12" text-anchor="end">J = ${esc(+d.Jmax.toPrecision(3))}</text>`); }
      { const p = z0; out.push(`<text x="${r1(p[0] - 6)}" y="${r1(p[1] + 4)}" fill="${d.ink}" font-family="Inter, sans-serif" font-size="12" text-anchor="end">J* = ${esc(+d.Jmin.toPrecision(3))}</text>`); }

      const quads = [];
      for (let j = 0; j < nJ - 1; j++) for (let i = 0; i < nI - 1; i++) {
        const za = gz[j][i], zb = gz[j][i + 1], zc = gz[j + 1][i + 1], ze = gz[j + 1][i];
        if (za == null || zb == null || zc == null || ze == null) continue;
        let poly = [[gx[i], gy[j], za], [gx[i + 1], gy[j], zb], [gx[i + 1], gy[j + 1], zc], [gx[i], gy[j + 1], ze]];
        if (poly.every(v => v[2] > 1)) continue;
        if (poly.some(v => v[2] > 1)) { // clip against the cut-off height z = 1, so the rim is smooth
          const o = [];
          for (let e = 0; e < poly.length; e++) {
            const A = poly[e], B = poly[(e + 1) % poly.length], ia = A[2] <= 1, ib = B[2] <= 1;
            if (ia) o.push(A);
            if (ia !== ib) { const f = (1 - A[2]) / (B[2] - A[2]); o.push([A[0] + f * (B[0] - A[0]), A[1] + f * (B[1] - A[1]), 1]); }
          }
          poly = o;
          if (poly.length < 3) continue;
        }
        const P = poly.map(v => this.proj(v[0], v[1], v[2]));
        const dx = gx[i + 1] - gx[i], dy = gy[j + 1] - gy[j];
        const nxv = -((zb - za + zc - ze) / 2) * ZH / dx, nyv = -((ze - za + zc - zb) / 2) * ZH / dy, nn = Math.hypot(nxv, nyv, 1);
        const lam = Math.max(0, (nxv * LIGHT[0] + nyv * LIGHT[1] + LIGHT[2]) / nn);
        quads.push({ P, depth: P.reduce((t, p) => t + p[2], 0) / P.length, z: poly.reduce((t, v) => t + v[2], 0) / poly.length, lam });
      }
      quads.sort((p, q) => p.depth - q.depth);
      for (const q of quads) {
        const col = cmap(q.z), k = 0.55 + 0.5 * q.lam;
        const fill = `rgb(${Math.min(255, col[0] * k) | 0},${Math.min(255, col[1] * k) | 0},${Math.min(255, col[2] * k) | 0})`;
        out.push(`<polygon points="${pts(q.P)}" fill="${fill}" stroke="${fill}" stroke-width="0.6" stroke-linejoin="round"/>`);
      }
      // height contours on the surface
      const segs = [];
      for (const lvl of [0.04, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]) {
        for (let j = 0; j < nJ - 1; j++) for (let i = 0; i < nI - 1; i++) {
          const z = [gz[j][i], gz[j][i + 1], gz[j + 1][i + 1], gz[j + 1][i]];
          if (z.some(v => v == null)) continue;
          const xy = [[gx[i], gy[j]], [gx[i + 1], gy[j]], [gx[i + 1], gy[j + 1]], [gx[i], gy[j + 1]]], cut = [];
          for (let e = 0; e < 4; e++) {
            const za = z[e], zb = z[(e + 1) % 4];
            if ((za - lvl) * (zb - lvl) < 0) { const f = (lvl - za) / (zb - za), A = xy[e], B = xy[(e + 1) % 4]; cut.push(this.proj(A[0] + f * (B[0] - A[0]), A[1] + f * (B[1] - A[1]), lvl)); }
          }
          if (cut.length >= 2) segs.push(`M${r1(cut[0][0])},${r1(cut[0][1])}L${r1(cut[1][0])},${r1(cut[1][1])}`);
        }
      }
      out.push(`<path d="${segs.join('')}" stroke="rgba(255,255,255,.35)" stroke-width="0.8" fill="none"/>`);
      this.gs.innerHTML = out.join('');
      this.dirty = false;
    }

    // f: { paths: [{ color, pts: [[w, b, J], ...] }], balls: [{ color, p: [w, b, J] }], ripple: seconds or null }
    render(f) { this.frame = f; this.redraw(); }
    redraw() {
      if (!this.d) return;
      if (this.dirty) this.buildSurface();
      const d = this.d, f = this.frame || {}, out = [];
      const P = q => this.proj(this.nx(q[0]), this.ny(q[1]), this.nz(q[2]) + 0.012);
      if (f.ripple != null) {
        for (let k = 0; k < 3; k++) {
          const ph = ((f.ripple / 1.6) + k / 3) % 1, r = 0.04 + 0.32 * ph, ring = [];
          for (let a = 0; a <= 40; a++) {
            const t = a / 40 * 2 * Math.PI, w = d.ts[0] + r * Math.cos(t) * (d.wr[1] - d.wr[0]) / 2, b = d.ts[1] + r * Math.sin(t) * (d.br[1] - d.br[0]) / 2;
            ring.push(this.proj(this.nx(w), this.ny(b), 0.01));
          }
          out.push(`<polyline points="${pts(ring)}" fill="none" stroke="#fff" stroke-opacity="${(0.85 * (1 - ph)).toFixed(3)}" stroke-width="2"/>`);
        }
      }
      for (const path of f.paths || []) {
        const Q = path.pts.filter(q => q[2] <= d.Jmax * 1.0001 + 1e-12).map(P);
        if (Q.length < 2) continue;
        out.push(`<polyline points="${pts(Q)}" fill="none" stroke="#fff" stroke-opacity=".75" stroke-width="5" stroke-linejoin="round"/><polyline points="${pts(Q)}" fill="none" stroke="${path.color}" stroke-width="2.5" stroke-linejoin="round"/>`);
      }
      const m = this.proj(this.nx(d.ts[0]), this.ny(d.ts[1]), 0);
      out.push(`<circle cx="${r1(m[0])}" cy="${r1(m[1])}" r="5" fill="#ffd23f" stroke="${d.ink}"/>`);
      for (const ball of f.balls || []) {
        if (!(ball.p[2] <= d.Jmax * 1.0001 + 1e-12)) continue;
        const p = P(ball.p);
        out.push(`<circle cx="${r1(p[0])}" cy="${r1(p[1])}" r="7" fill="${ball.color}" stroke="rgba(0,0,0,.45)"/><circle cx="${r1(p[0] - 2.2)}" cy="${r1(p[1] - 2.2)}" r="2.4" fill="#fff" fill-opacity=".85"/>`);
      }
      this.gd.innerHTML = out.join('');
    }

    // standalone SVG file of the current view, with a background so it reads on its own
    toSVG(bg) {
      return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="${NS}" width="${this.W}" height="${this.H}" viewBox="0 0 ${this.W} ${this.H}"><rect width="100%" height="100%" fill="${bg}"/>${this.gs.innerHTML}${this.gd.innerHTML}</svg>`;
    }
  }
  root.Surface3D = Surface3D;
  root.surfaceColormap = cmap;
})(self);
