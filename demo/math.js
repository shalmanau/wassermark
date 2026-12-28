// Self-contained numeric core of the 12-question example. The input data
// consists of sentence similarities and projections, never the label or
// precomputed detection results. See research/semantic/demo.py for checks.
(() => {
  "use strict";
  const fill = (n, fn) => Array.from({length: n}, (_, i) => fn(i));
  const sum = a => a.reduce((x, y) => x + y, 0);
  const mean = a => sum(a) / a.length;
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const matrix = (r, c, fn) => fill(r, i => fill(c, j => fn(i, j)));

  // Cyclic Jacobi iteration for a symmetric real matrix. Return its
  // eigenvectors as columns and omit the structural zero after centering.
  function modes(a, centered = true) {
    const m = a.length;
    const q = matrix(m, m, (i, j) => Number(i === j));
    for (let sweep = 0; sweep < 64; sweep++) {
      let rotated = false;
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          const off = a[i][j];
          if (Math.abs(off) <= 1e-14) continue;
          rotated = true;
          const z = (a[j][j] - a[i][i]) / (2 * off);
          const t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.hypot(1, z));
          const c = 1 / Math.hypot(t, 1), s = t * c;
          a[i][i] -= t * off;
          a[j][j] += t * off;
          a[i][j] = a[j][i] = 0;
          for (let k = 0; k < m; k++) {
            if (k !== i && k !== j) {
              const u = a[k][i], v = a[k][j];
              a[i][k] = a[k][i] = c * u - s * v;
              a[j][k] = a[k][j] = s * u + c * v;
            }
            const u = q[k][i], v = q[k][j];
            q[k][i] = c * u - s * v;
            q[k][j] = s * u + c * v;
          }
        }
      }
      if (!rotated) {
        const ids = fill(m, i => i).sort((i, j) => a[j][j] - a[i][i]);
        const width = centered ? m - 1 : m;
        if (a[ids[width - 1]][ids[width - 1]] <= a[ids[0]][ids[0]] * 1e-12)
          throw new Error("Недостаточно независимых карточек");
        return ids.slice(0, width).map(i => ({v: q.map(row => row[i]), sigma: Math.sqrt(a[i][i])}));
      }
    }
    throw new Error("Не удалось разложить матрицу сходств");
  }

  // (H XX' H)^(-1/2) H XG on the observed subset, where H removes row
  // means. H1 uses the first column. H5b also scales each row to unit norm.
  function features(data, ids) {
    const m = ids.length, n = data.cards.length;
    if (m < 2 || m > n) throw new RangeError("Недопустимая длина списка");
    const gram = ids.map(i => ids.map(j => data.gram[i][j]));
    const row = gram.map(mean), all = mean(row);
    const centered = matrix(m, m, (i, j) => gram[i][j] - row[i] - row[j] + all);
    const projection = fill(n + 1, col => {
      const raw = ids.map(i => data.projection[i][col]), mu = mean(raw);
      return raw.map(x => x - mu);
    });
    const output = matrix(m, n + 1, () => 0);
    for (const {v, sigma} of modes(centered)) {
      const weights = projection.map(p => dot(v, p) / sigma);
      for (let i = 0; i < m; i++)
        for (let j = 0; j <= n; j++) output[i][j] += v[i] * weights[j];
    }
    const scale = Math.sqrt(1 - 1 / m);
    return {
      vector: output.map(row => row[0]),
      slots: output.map(row => row.slice(1).map(x => x / scale))
    };
  }

  // H8 uses the uncentered polar factor. Positions depend solely on the
  // received length. Six fixed key projections suffice for all lengths.
  function relative(data, ids) {
    const m = ids.length, k = 6;
    const gram = ids.map(i => ids.map(j => data.gram[i][j]));
    const projection = fill(k, a => ids.map(i => data.relative[i][a]));
    const polar = matrix(m, k, () => 0);
    for (const {v, sigma} of modes(gram, false)) {
      const weights = projection.map(p => dot(v, p) / sigma);
      for (let i = 0; i < m; i++)
        for (let a = 0; a < k; a++) polar[i][a] += v[i] * weights[a];
    }
    const grid = fill(m, i => {
      const w = fill(k, () => 0);
      const q = (2 * i + 1) * (k - 1), left = Math.floor(q / (2 * m));
      w[left + 1] = q % (2 * m);
      w[left] = 2 * m - w[left + 1];
      const length = Math.hypot(...w);
      return w.map(x => x / length);
    });
    const center = fill(k, a => mean(grid.map(row => row[a])));
    const l = grid.map(row => row.map((x, a) => x - center[a]));
    const scale = Math.sqrt(sum(l.map(row => dot(row, row))));
    const votes = matrix(m, m, (i, j) => dot(polar[i], l[j]) / scale);
    const z8 = sum(votes.map((row, i) => row[i]));
    return {z8, p8: normalTail(z8), votes};
  }

  // Taylor series near zero, Laplace continued fraction for the Mills
  // ratio in the tails. Validated independently against SciPy.
  function normalTail(z) {
    const x = Math.abs(z), density = Math.exp(-x*x/2) / Math.sqrt(2*Math.PI);
    let p;
    if (x < 3) {
      let term = x, s = x;
      for (let j = 1; j <= 52; j++) {
        term *= x*x / (2*j + 1);
        s += term;
      }
      p = 0.5 - density*s;
    } else {
      let v = 0;
      for (let j = 100; j > 0; j--) v = j / (x + v);
      p = density / (x + v);
    }
    return z >= 0 ? p : 1 - p;
  }

  // Exact maximum-weight assignment on a fixed 12 × 12 matrix via subset DP.
  // State = set of cards used in the first popcount(state) slots.
  function assignment(s) {
    const n = s.length, states = 1 << n;
    const best = new Float64Array(states).fill(-Infinity);
    const chosen = new Uint8Array(states), count = new Uint8Array(states);
    best[0] = 0;
    for (let mask = 1; mask < states; mask++) {
      count[mask] = count[mask >> 1] + (mask & 1);
      const slot = count[mask] - 1;
      for (let i = 0; i < n; i++) {
        if (!(mask & (1 << i))) continue;
        const val = best[mask ^ (1 << i)] + s[i][slot];
        if (val > best[mask]) {
          best[mask] = val;
          chosen[mask] = i;
        }
      }
    }
    const out = [];
    for (let mask = states - 1; mask; mask ^= 1 << chosen[mask]) out.push(chosen[mask]);
    return out.reverse();
  }

  function orders(data) {
    const original = fill(data.cards.length, i => i);
    const ids = original.map(i => data.variants.length * i);
    const {vector, slots} = features(data, ids);
    const h1 = original.slice().sort((i, j) => vector[i] - vector[j]);
    return {original, h1, h5: assignment(slots), h8: assignment(relative(data, ids).votes)};
  }

  function kendall(vector) {
    let count = [1], inversions = 0;
    const scale = Math.max(1, ...vector.map(Math.abs));
    for (let i = 1; i < vector.length; i++) {
      const next = new Array(count.length + i).fill(0);
      for (let j = 0; j <= i; j++)
        count.forEach((v, k) => {next[j + k] += v;});
      count = next;
      for (let j = 0; j < i; j++) {
        const diff = vector[j] - vector[i];
        if (Math.abs(diff) <= 1e-10 * scale) return {inversions: null, p1: 1};
        if (diff > 0) inversions++;
      }
    }
    return {inversions, p1: sum(count.slice(0, inversions + 1)) / sum(count)};
  }

  function choose(n, k) {
    let out = 1;
    for (let i = 1; i <= k; i++) out = out * (n + 1 - i) / i;
    return out;
  }

  // Prefix sums on the reachable cells of each rank. In the MA(1) model
  // an immediately adjacent previous column gets a variance correction.
  function logEvidence(data, s) {
    const m = s.length, n = s[0].length, tau = data.tau;
    const weights = s.map(row => row.map(x => Math.exp(tau * x - tau * tau / 2)));
    const bonus = Math.expm1(tau * tau / (2 * (m - 1)));
    let z = 0, priorSum = 0;
    for (let skip = 0; skip <= Math.min(data.skips, m - 1); skip++) {
      const k = m - skip, h = m - k + 1, w = n - k + 1;
      let dp = matrix(h, w, (i, j) => weights[i][j]);
      for (let r = 1; r < k; r++) {
        const prefix = new Array(w).fill(0);
        const next = matrix(h, w, () => 0);
        for (let i = 0; i < h; i++) {
          let total = 0;
          for (let j = 0; j < w; j++) {
            prefix[j] += dp[i][j];
            total += prefix[j];
            next[i][j] = weights[i + r][j + r] * (total + bonus * prefix[j]);
          }
        }
        dp = next;
      }
      const prior = data.ratio ** skip;
      z += prior * sum(dp.map(sum)) / (choose(m, k) * choose(n, k));
      priorSum += prior;
    }
    return Math.log(z / priorSum);
  }

  // If score is exactly equal to a stored cutoff, count that draw as a tie.
  function interval(data, m, score) {
    const cuts = data.cutoffs[m], denom = data.draws + 1;
    let lo = 0;
    for (let i = 0; i < cuts.length; i++) {
      if (score > cuts[i]) return [(lo + 1) / denom, data.ranks[i] / denom];
      lo = data.ranks[i];
    }
    return [(lo + 1) / denom, 1];
  }

  function detect(data, ids) {
    const {vector, slots} = features(data, ids);
    const logE = logEvidence(data, slots);
    return {...kendall(vector), ...relative(data, ids), logE, p5: interval(data, ids.length, logE)};
  }

  const api = {orders, detect, interval, normalTail};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.WM = api;
})();
