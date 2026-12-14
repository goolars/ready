/* Ready without a server: the same calculations as server.py and features.py, run in the visitor's browser.
   The page uses this when it is hosted as plain files (GitHub Pages). Plan rules and percentiles follow
   server.py line by line; the EEG spectrum (MNE Welch) and alpha peak (FOOOF) follow features.py.
   Tips come from the built-in rules here: the language model needs the server. */
(function (root) {
'use strict';

const SRC = typeof document !== 'undefined' && document.currentScript ? document.currentScript.src : '';
let NORMS = null, SAMPLES = null;
const getJSON = async name => (await fetch(new URL(name, SRC || globalThis.location.href))).json();
async function ready() {
  if (!NORMS) NORMS = await getJSON('norms.json');
  if (!SAMPLES) SAMPLES = await getJSON('samples.json');
}

/* ---------- numbers rounded and printed exactly as Python does ---------- */
function pyRound(x, n = 0) {  // round-half-even on the exact binary value, like Python's round()
  const s = Math.abs(x).toFixed(Math.min(100, n + 60)), [ip, fp = ''] = s.split('.');
  let v = BigInt(ip + fp.slice(0, n));
  const rest = fp.slice(n), cmp = rest[0] > '5' ? 1 : rest[0] < '5' ? -1 : (/[1-9]/.test(rest.slice(1)) ? 1 : 0);
  if (cmp > 0 || (cmp === 0 && v % 2n === 1n)) v += 1n;
  const r = Number(v) / 10 ** n;
  return x < 0 ? -r : r;
}
function erf(x) {  // to ~1e-15: Taylor series near zero, continued fraction for erfc further out
  const ax = Math.abs(x);
  if (ax < 3) {
    let sum = ax, term = ax, k = 0;
    while (Math.abs(term) > 1e-17 * Math.abs(sum)) { k++; term *= -ax * ax / k; sum += term / (2 * k + 1); }
    return Math.sign(x) * 2 / Math.sqrt(Math.PI) * sum;
  }
  let f = 0;  // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
  for (let k = 60; k >= 1; k--) f = (k / 2) / (ax + f);
  const erfc = Math.exp(-ax * ax) / Math.sqrt(Math.PI) / (ax + f);
  return Math.sign(x) * (1 - erfc);
}
const ncdf = z => 0.5 * (1 + erf(z / Math.SQRT2));
const pct = z => Math.trunc(Math.min(99, Math.max(1, pyRound(ncdf(z) * 100))));
const ordinal = n => `${n}${10 <= n % 100 && n % 100 <= 20 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' })[n % 10] || 'th'}`;
const fmt1 = x => pyRound(x, 1).toFixed(1);

/* ---------- norms and percentiles (server.py) ---------- */
const BROWSER_LATENCY_MS = 65;
const femaleWeight = sex => ({ female: 1.0, male: 0.0 })[(sex || '').toLowerCase()] ?? 0.5;
const normExpected = (key, age, sex) => { const n = NORMS[key]; return n.intercept + n.slope_per_year * age + (n.female || 0) * femaleWeight(sex); };
function alphaInfo(f, age, sex) {  // server.py alpha_info()
  const key = f.alpha_cog_hz ? 'alpha_cog' : 'iaf', hz = f.alpha_cog_hz || f.iaf_hz, n = NORMS[key];
  const expected = normExpected(key, age, sex), z = (hz - expected) / n.resid_sd, e = n.retest_sd / n.resid_sd;
  return { alpha_hz: hz, iaf_hz: f.iaf_hz, expected_for_age_hz: pyRound(expected, 2), percentile_for_age: pct(z),
           percentile_range: [pct(z - e), pct(z + e)], retest_variation_hz: pyRound(n.retest_sd, 2) };
}
function rtPercentile(rt, age, sex) {
  const lab = Math.max(120.0, rt - BROWSER_LATENCY_MS);
  return pct(-(Math.log(lab) - normExpected('rt_log_ms', age, sex)) / NORMS.rt_log_ms.resid_sd);
}
const tmtPercentile = (ratio, age, sex) => pct(-(Math.log(Math.max(ratio, 0.5)) - normExpected('tmt_log_ratio', age, sex)) / NORMS.tmt_log_ratio.resid_sd);
function contextNotes(sleep, caffeine, alphabet, hasTmt) {
  const notes = [];
  if (alphabet === 'other' && hasTmt) notes.push('Your first language uses another script and the switching test uses A, B, C, so your switching result may read low.');
  if (sleep === 'over9') notes.push('Long sleep can leave you groggy, so your speed may read a little low.');
  if (caffeine === 'more') notes.push('Extra caffeine can speed up reactions, so your speed may read a little high.');
  return notes;
}

/* ---------- the plan (server.py plan_rows): fixed rules on the results ---------- */
const SOUND_COST_MEAN = 6.0, SOUND_WEIGHT = 8.4 ** 2 / (8.4 ** 2 + 18.5 ** 2);
function roundPairs(rounds) {
  const sil = rounds.filter(r => !r.sound).map(r => r.hits), snd = rounds.filter(r => r.sound).map(r => r.hits);
  return sil.slice(0, Math.min(sil.length, snd.length)).map((a, i) => [a, snd[i]]);
}
function planRows(caps, mem, sleep, tmtRatio, rounds) {
  const rows = [];
  if (mem) {
    const s = mem.silent_pct, n = mem.sound_pct, d = s - n;
    const pairs = rounds && rounds.length ? roundPairs(rounds) : [];
    let r, impact, prio;
    // Weigh four rounds against what is known about everyone (server.py, analysis/where_rule.py).
    const post = SOUND_COST_MEAN + SOUND_WEIGHT * (d - SOUND_COST_MEAN);
    if (post >= 2) {
      r = ['Study in silence', 'Use the quiet floor of the library or earplugs, and skip music with lyrics while you learn.'];
      if (d >= 10) { impact = `Sound cost you about 1 in ${Math.max(2, pyRound(s / d))} digits`; prio = d / 10; }
      else if (d > 0) { impact = `${d} points lower with sound, as for most people`; prio = 0.3; }
      else { impact = 'Too close to call in four rounds, and sound lowers recall for most people'; prio = 0.3; }
    } else if (post <= -2) {
      r = ['Add background sound', 'Try a café or brown noise in your headphones, and keep lyrics out of it.'];
      impact = `You recalled ${-d} points more with sound`; prio = -d / 12;
    } else {
      r = ['Study anywhere', "Sound didn't hold you back, so pick whatever place is easiest to get to."];
      impact = `You recalled ${-d} points more with sound`; prio = 0.2;
    }
    const same = d > 0 ? pairs.filter(([a, b]) => a > b).length : d < 0 ? pairs.filter(([a, b]) => b > a).length : null;
    const viz = { type: 'bars', silent: s, sound: n, impact };
    if (pairs.length && same !== null) viz.consistency = `${d > 0 ? 'Lower' : 'Higher'} with sound in ${same} of ${pairs.length} round pairs`;
    rows.push({ key: 'WHERE', label: 'Where', action: r[0], tip: r[1], priority: prio, viz });
  }
  const wm = caps['Working memory'];
  if (mem || wm != null) {
    const s = mem ? mem.silent_pct : null;
    const big = s != null ? s >= 86 : wm >= 60, small = s != null ? s < 65 : wm < 40;
    const r = big ? ['Take on whole problems', 'Work multi-step problems from start to finish before you check your notes or the solution.']
      : small ? ['Learn in small chunks', 'Split each topic into a few short points, write every step down and sketch diagrams.']
      : ['Chunk new material', 'Learn new topics in small pieces, then practise whole problems once the pieces click.'];
    const viz = s != null ? { type: 'digits', held: pyRound(s * 7 / 100, 1) } : { type: 'scale', pct: wm, caption: `Working memory, ${ordinal(wm)} percentile` };
    const prio = small ? (s != null ? (75 - s) / 10 : (50 - wm) / 15) : (big ? 0.1 : 0.3);
    rows.push({ key: 'CHUNKS', label: 'Chunk size', action: r[0], tip: r[1], priority: prio, viz });
  }
  const flex = caps['Mental flexibility'];
  if (flex != null) {
    const r = flex < 40 ? ['One subject per block', 'Put your phone in another room, keep one tab open and finish one subject before starting the next.']
      : flex >= 60 ? ['Mix topics when practising', 'Shuffle problem types within a practice session, which helps you pick the right method on exams.']
      : ['Learn in blocks, review mixed', 'Learn each new topic on its own, then mix topics together when you review.'];
    const cap = `${ordinal(flex)} percentile for your age` + (tmtRatio ? ` · ${fmt1(tmtRatio)}× slower when switching` : '');
    const prio = flex < 40 ? (50 - flex) / 15 : (flex >= 60 ? 0.2 : 0.4);
    rows.push({ key: 'MIXING', label: 'Switching', action: r[0], tip: r[1], priority: prio, viz: { type: 'scale', pct: flex, caption: cap } });
  }
  if (sleep === 'under6') rows.push({ key: 'SLEEP', label: 'Sleep', action: 'Protect your sleep', priority: 1.5,
    tip: 'Memories settle while you sleep, so get a full night before exams and retake these tests rested.',
    viz: { type: 'text', value: '< 6 h', caption: 'Sleep last night' } });
  return rows;
}
async function profile(req) {
  await ready();
  req = { ...req, age: +req.age };  // the server's request model reads age as a number
  const caps = { 'Processing speed': null, 'Working memory': null, 'Mental flexibility': null, 'Verbal learning': null, 'Reasoning': null };
  if (req.lab_percentiles) for (const [c, v] of Object.entries(req.lab_percentiles)) if (c in caps) caps[c] = v;
  if (req.rt_ms) caps['Processing speed'] = rtPercentile(req.rt_ms, req.age, req.sex);
  if (req.tmt_ratio) caps['Mental flexibility'] = tmtPercentile(req.tmt_ratio, req.age, req.sex);
  const mem = req.mem_silent != null && req.mem_sound != null ? { silent_pct: pyRound(req.mem_silent * 100), sound_pct: pyRound(req.mem_sound * 100) } : null;
  const shown = planRows(caps, mem, req.sleep, req.tmt_ratio, req.mem_rounds).sort((a, b) => b.priority - a.priority);
  shown.forEach((r, i) => { r.start = i === 0 && r.priority >= 1 && shown.length > 1; });
  return { plan: shown, speed: caps['Processing speed'] != null ? { rt_ms: req.rt_ms, percentile: caps['Processing speed'] } : null,
           memory: mem, context_notes: contextNotes(req.sleep, req.caffeine, req.alphabet, !!req.tmt_ratio), card: '', writer: null, note: '' };
}

/* ---------- reading recordings (MNE read_raw_edf / bdf, Mind Monitor CSV) ---------- */
class RecordingError extends Error {}
const POSTERIOR = new Set(['O1', 'O2', 'OZ', 'POZ', 'PO3', 'PO4', 'PO7', 'PO8', 'PZ', 'P3', 'P4', 'TP9', 'TP10']);
const NOT_EEG = /ECG|EKG|EOG|EMG|RESP|PHOTIC|SPO2|PULSE|STATUS|TRIG|ANNOT|IBI|BURSTS|SUPPR/;
const site = name => name.toUpperCase().replace(/EEG/g, ' ').split(/[-\s:/_.]+/).filter(Boolean)[0] || '';
const UNIT = { 'uV': 1e-6, '\u00b5V': 1e-6, '\u03bcV': 1e-6, '\x83\xcaV': 1e-6, 'mV': 1e-3 };  // as MNE: any other label counts as volts

function readEDF(buf, bdf) {
  const u8 = new Uint8Array(buf), dv = new DataView(buf);
  const txt = (o, n) => { let s = ''; for (let i = o; i < o + n; i++) s += String.fromCharCode(u8[i]); return s.trim(); };
  const hb = parseInt(txt(184, 8), 10), nrec0 = parseInt(txt(236, 8), 10), ns = parseInt(txt(252, 4), 10);
  const rdur = parseFloat(txt(244, 8)) || 1;  // MNE reads a record length of 0 as 1 s
  if (!(ns > 0) || !(hb >= 256 * (ns + 1)) || !(rdur > 0) || buf.byteLength < hb) throw new Error('bad header');
  let o = 256;
  const field = w => { const a = []; for (let i = 0; i < ns; i++) a.push(txt(o + i * w, w)); o += ns * w; return a; };
  const labels = field(16); field(80); const dims = field(8);
  const pmin = field(8).map(Number), pmax = field(8).map(Number), dmin = field(8).map(Number), dmax = field(8).map(Number);
  field(80); const spr = field(8).map(Number);
  const bps = bdf ? 3 : 2, recBytes = spr.reduce((a, b) => a + b, 0) * bps;
  if (!(recBytes > 0)) throw new Error('bad header');
  const fit = Math.floor((buf.byteLength - hb) / recBytes), nrec = nrec0 > 0 ? Math.min(nrec0, fit) : fit;
  const maxSpr = Math.max(...spr), starts = spr.map((_, i) => spr.slice(0, i).reduce((a, b) => a + b, 0) * bps);
  const chans = labels.map((l, i) => i).filter(i => spr[i] === maxSpr && !/ANNOTATION/i.test(labels[i]));
  return {
    names: chans.map(i => labels[i]), sfreq: maxSpr / rdur, n: nrec * maxSpr,
    read(j) {  // channel j of `names`, in volts
      const i = chans[j], cal = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]), off = pmin[i] - dmin[i] * cal;
      const scale = UNIT[dims[i]] ?? 1, out = new Float64Array(nrec * spr[i]);
      for (let r = 0, k = 0; r < nrec; r++) {
        let p = hb + r * recBytes + starts[i];
        for (let s = 0; s < spr[i]; s++, p += bps) {
          let v;
          if (bdf) { v = u8[p] | (u8[p + 1] << 8) | (u8[p + 2] << 16); if (v & 0x800000) v -= 0x1000000; } else v = dv.getInt16(p, true);
          out[k++] = (v * cal + off) * scale;
        }
      }
      return out;
    },
  };
}
function readMuseCSV(text) {
  const lines = text.split(/\r?\n/), head = lines[0].split(',').map(h => h.trim());
  const cols = head.map((h, i) => [h, i]).filter(([h]) => h.toUpperCase().startsWith('RAW_'));
  if (!cols.length) throw new RecordingError('this CSV has no RAW_TP9/RAW_AF7/RAW_AF8/RAW_TP10 columns. Export raw EEG from the Mind Monitor app');
  const data = cols.map(() => []);
  for (let li = 1; li < lines.length; li++) {
    if (!lines[li]) continue;
    const f = lines[li].split(','), v = cols.map(([, i]) => (f[i] === undefined || f[i].trim() === '') ? NaN : Number(f[i]));
    if (v.some(Number.isNaN)) continue;  // like pandas dropna()
    v.forEach((x, j) => data[j].push(x * 1e-6));
  }
  const arrays = data.map(a => Float64Array.from(a));
  return { names: cols.map(([h]) => h.slice(4)), sfreq: 256.0, n: arrays[0].length, read: j => arrays[j] };
}

/* ---------- spectrum: scipy spectrogram as MNE calls it (Hamming, 4 s segments, 50% overlap, mean removed) ---------- */
const TW = new Map(), BLUE = new Map();
function fft2(re, im) {
  const n = re.length;
  let t = TW.get(n);
  if (!t) { t = { c: new Float64Array(n / 2), s: new Float64Array(n / 2) }; for (let k = 0; k < n / 2; k++) { t.c[k] = Math.cos(2 * Math.PI * k / n); t.s[k] = Math.sin(2 * Math.PI * k / n); } TW.set(n, t); }
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { let x = re[i]; re[i] = re[j]; re[j] = x; x = im[i]; im[i] = im[j]; im[j] = x; }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, step = n / size;
    for (let i = 0; i < n; i += size) for (let k = 0; k < half; k++) {
      const wr = t.c[k * step], wi = -t.s[k * step], a = i + k, b = a + half;
      const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
      re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
    }
  }
}
function dft(n) {  // any length: radix-2 directly, otherwise Bluestein's chirp-z through a power-of-2 FFT
  if ((n & (n - 1)) === 0) return fft2;
  if (BLUE.has(n)) return BLUE.get(n);
  let m = 1; while (m < 2 * n - 1) m <<= 1;
  const cr = new Float64Array(n), ci = new Float64Array(n);
  for (let k = 0; k < n; k++) { const a = Math.PI * ((k * k) % (2 * n)) / n; cr[k] = Math.cos(a); ci[k] = -Math.sin(a); }
  const br = new Float64Array(m), bi = new Float64Array(m);
  br[0] = cr[0]; bi[0] = -ci[0];
  for (let k = 1; k < n; k++) { br[k] = br[m - k] = cr[k]; bi[k] = bi[m - k] = -ci[k]; }
  fft2(br, bi);
  const f = (re, im) => {
    const ar = new Float64Array(m), ai = new Float64Array(m);
    for (let k = 0; k < n; k++) { ar[k] = re[k] * cr[k] - im[k] * ci[k]; ai[k] = re[k] * ci[k] + im[k] * cr[k]; }
    fft2(ar, ai);
    for (let k = 0; k < m; k++) { const x = ar[k] * br[k] - ai[k] * bi[k]; ai[k] = -(ar[k] * bi[k] + ai[k] * br[k]); ar[k] = x; }
    fft2(ar, ai);
    for (let k = 0; k < n; k++) { const xr = ar[k] / m, xi = -ai[k] / m; re[k] = xr * cr[k] - xi * ci[k]; im[k] = xr * ci[k] + xi * cr[k]; }
  };
  BLUE.set(n, f);
  return f;
}
function welch(x, fs, nper, nover, ks) {
  const step = nper - nover, nseg = Math.floor((x.length - nover) / step), F = dft(nper);
  const win = new Float64Array(nper); let wss = 0;
  for (let i = 0; i < nper; i++) { win[i] = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / nper); wss += win[i] * win[i]; }
  const out = new Float64Array(ks.length), re = new Float64Array(nper), im = new Float64Array(nper);
  for (let s = 0; s < nseg; s++) {
    const o = s * step; let mean = 0;
    for (let i = 0; i < nper; i++) mean += x[o + i];
    mean /= nper;
    for (let i = 0; i < nper; i++) { re[i] = (x[o + i] - mean) * win[i]; im[i] = 0; }
    F(re, im);
    ks.forEach((k, j) => { out[j] += re[k] * re[k] + im[k] * im[k]; });
  }
  ks.forEach((k, j) => { out[j] *= (k > 0 && !(nper % 2 === 0 && k === nper / 2) ? 2 : 1) / (fs * wss) / nseg; });
  return out;
}


/* ---------- MNE raw.filter(1, 45): FIR band-pass, Hamming 'firwin' design, zero phase, odd-reflected edges ---------- */
function firwinLow(n, cutoff) {  // scipy.signal.firwin(n, cutoff, window='hamming', fs=2)
  const a = (n - 1) / 2, h = new Float64Array(n); let sum = 0;
  for (let i = 0; i < n; i++) {
    const x = cutoff * (i - a), sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    h[i] = cutoff * sinc * (0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1))); sum += h[i];
  }
  for (let i = 0; i < n; i++) h[i] /= sum;
  return h;
}
function bandpassTaps(sfreq, lFreq, hFreq) {
  const nyq = sfreq / 2, lTr = Math.min(Math.max(lFreq * 0.25, 2), lFreq), hTr = Math.min(Math.max(hFreq * 0.25, 2), nyq - hFreq);
  let N = Math.max(Math.ceil(3.3 * 1.0 / Math.min(hTr, lTr) * 1 * sfreq), 1); N += (N - 1) % 2;
  let F = [lFreq - lTr, lFreq, hFreq, hFreq + hTr], G = [0, 1, 1, 0];
  if (F[3] !== nyq) { F.push(nyq); G.push(0); }
  if (F[0] !== 0) { F.unshift(0); G.unshift(0); }
  F = F.map(v => v / nyq);
  const h = new Float64Array(N);
  let pf = F[F.length - 1], pg = G[G.length - 1];
  if (pg === 1) h[(N - 1) / 2] = 1;
  for (let k = F.length - 2; k >= 0; k--) {
    if (G[k] !== pg) {
      let tn = pyRound(3.3 / ((pf - F[k]) / 2)); tn += 1 - tn % 2;
      if (tn > N) throw new Error('filter too short');
      const th = firwinLow(tn, (pf + F[k]) / 2), off = (N - tn) >> 1, sg = G[k] === 0 ? -1 : 1;
      for (let i = 0; i < tn; i++) h[off + i] += sg * th[i];
    }
    pg = G[k]; pf = F[k];
  }
  return h;
}
function filterPair(a, b, h) {  // zero-phase FIR on two channels at once (real and imaginary parts of one FFT)
  const n = a.length, nh = h.length, edge = Math.max(Math.min(nh, n) - 1, 0), ne = n + 2 * edge;
  let L = 1; while (L < ne + nh - 1) L <<= 1;
  const re = new Float64Array(L), im = new Float64Array(L);
  const pad = (x, out) => {
    for (let i = 0; i < edge; i++) out[i] = 2 * x[0] - x[edge - i];
    out.set(x, edge);
    for (let i = 0; i < edge; i++) out[edge + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  };
  pad(a, re); if (b) pad(b, im);
  let H = HF.get(h); if (!H || H.re.length !== L) {
    const hr = new Float64Array(L), hi = new Float64Array(L); hr.set(h); fft2(hr, hi); H = { re: hr, im: hi }; HF.set(h, H);
  }
  fft2(re, im);
  for (let k = 0; k < L; k++) { const x = re[k] * H.re[k] - im[k] * H.im[k]; im[k] = -(re[k] * H.im[k] + im[k] * H.re[k]); re[k] = x; }
  fft2(re, im);  // inverse FFT by conjugation
  const shift = (nh - 1) / 2 + edge, ya = new Float64Array(n), yb = b ? new Float64Array(n) : null;
  for (let k = 0; k < n; k++) { ya[k] = re[k + shift] / L; if (yb) yb[k] = -im[k + shift] / L; }
  return [ya, yb];
}
const HF = new WeakMap();

/* ---------- FOOOF 1.1 ('fixed' aperiodic, as features.py sets it up) ---------- */
function lineFit(lf, y, mask) {  // least squares y = off - exp * log10(f)
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < y.length; i++) if (!mask || mask[i]) { n++; sx += lf[i]; sy += y[i]; sxx += lf[i] * lf[i]; sxy += lf[i] * y[i]; }
  const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
  return [(sy - slope * sx) / n, -slope];
}
const apGen = (lf, [off, ex]) => lf.map(l => off - ex * l);
const gauss = (f, params) => f.map(x => { let s = 0; for (let i = 0; i < params.length; i += 3) s += params[i + 1] * Math.exp(-((x - params[i]) ** 2) / (2 * params[i + 2] ** 2)); return s; });
function percentile(a, q) {
  const s = Float64Array.from(a).sort(), pos = (s.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}
const std = a => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };
function solve(A, b) {  // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-300) return null;
    for (let r = c + 1; r < n; r++) { const k = M[r][c] / M[c][c]; for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let j = r + 1; j < n; j++) s -= M[r][j] * x[j]; x[r] = s / M[r][r]; }
  return x;
}
/* ---------- scipy.optimize.curve_fit with bounds = least_squares 'trf' (scipy 1.13), ported step for step ---------- */
const EPS = 2.220446049250313e-16;
const F64 = new Float64Array(1), I64 = new BigInt64Array(F64.buffer);
function nextafter(a, b) {
  if (Number.isNaN(a) || Number.isNaN(b)) return NaN;
  if (a === b) return b;
  if (a === 0) return b > 0 ? 5e-324 : -5e-324;
  F64[0] = a; I64[0] += (b > a) === (a > 0) ? 1n : -1n; return F64[0];
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const vnorm = a => Math.sqrt(dot(a, a));
const matvec = (J, s) => J.map(row => dot(row, s));
function findActive(x, lb, ub, rtol) {
  return x.map((xi, i) => {
    let a = 0;
    if (rtol === 0) { if (xi <= lb[i]) a = -1; if (xi >= ub[i]) a = 1; return a; }
    const lo = xi - lb[i], up = ub[i] - xi;
    if (Number.isFinite(lb[i]) && lo <= Math.min(up, rtol * Math.max(1, Math.abs(lb[i])))) a = -1;
    if (Number.isFinite(ub[i]) && up <= Math.min(lo, rtol * Math.max(1, Math.abs(ub[i])))) a = 1;
    return a;
  });
}
function strictlyFeasible(x, lb, ub, rstep) {
  const act = findActive(x, lb, ub, rstep);
  return x.map((xi, i) => {
    let v = xi;
    if (act[i] === -1) v = rstep === 0 ? nextafter(lb[i], ub[i]) : lb[i] + rstep * Math.max(1, Math.abs(lb[i]));
    if (act[i] === 1) v = rstep === 0 ? nextafter(ub[i], lb[i]) : ub[i] - rstep * Math.max(1, Math.abs(ub[i]));
    return v < lb[i] || v > ub[i] ? 0.5 * (lb[i] + ub[i]) : v;
  });
}
function clScaling(x, g, lb, ub) {
  const v = x.map(() => 1), dv = x.map(() => 0);
  x.forEach((xi, i) => {
    if (g[i] < 0 && Number.isFinite(ub[i])) { v[i] = ub[i] - xi; dv[i] = -1; }
    if (g[i] > 0 && Number.isFinite(lb[i])) { v[i] = xi - lb[i]; dv[i] = 1; }
  });
  return [v, dv];
}
function stepToBound(x, s, lb, ub) {
  const steps = x.map((xi, i) => s[i] !== 0 ? Math.max((lb[i] - xi) / s[i], (ub[i] - xi) / s[i]) : Infinity);
  const min = Math.min(...steps);
  return [min, steps.map((st, i) => (st === min ? 1 : 0) * Math.sign(s[i]))];
}
function intersectTR(x, s, Delta) {
  const a = dot(s, s); if (a === 0) throw new Error('`s` is zero.');
  const b = dot(x, s), c = dot(x, x) - Delta * Delta; if (c > 0) throw new Error('`x` is not within the trust region.');
  const d = Math.sqrt(b * b - a * c), q = -(b + (b < 0 || Object.is(b, -0) ? -d : d)), t1 = q / a, t2 = c / q;
  return t1 < t2 ? [t1, t2] : [t2, t1];
}
function quad1d(J, g, s, diag, s0) {
  const v = matvec(J, s); let a = dot(v, v);
  a += dot(s.map((si, i) => si * diag[i]), s); a *= 0.5;
  let b = dot(g, s);
  if (!s0) return [a, b];
  const u = matvec(J, s0); b += dot(u, v);
  let c = 0.5 * dot(u, u) + dot(g, s0);
  const sd = s0.map((si, i) => si * diag[i]); b += dot(sd, s); c += 0.5 * dot(sd, s0);
  return [a, b, c];
}
function minQuad1d(a, b, lb, ub, c = 0) {
  const t = [lb, ub];
  if (a !== 0) { const e = -0.5 * b / a; if (lb < e && e < ub) t.push(e); }
  let best = 0; const y = t.map(ti => ti * (a * ti + b) + c);
  for (let i = 1; i < y.length; i++) if (y[i] < y[best]) best = i;
  return [t[best], y[best]];
}
function evalQuad(J, g, s, diag) {
  const Js = matvec(J, s); return 0.5 * (dot(Js, Js) + dot(s.map((si, i) => si * diag[i]), s)) + dot(s, g);
}
function svdThin(A) {  // one-sided Jacobi; returns columns of U, singular values (descending), columns of V
  const M = A.length, n = A[0].length;
  const U = Array.from({ length: n }, (_, j) => Float64Array.from({ length: M }, (_, i) => A[i][j]));
  const V = Array.from({ length: n }, (_, j) => Float64Array.from({ length: n }, (_, i) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 80; sweep++) {
    let rotated = false;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      const up = U[p], uq = U[q]; let al = 0, be = 0, ga = 0;
      for (let i = 0; i < M; i++) { al += up[i] * up[i]; be += uq[i] * uq[i]; ga += up[i] * uq[i]; }
      if (ga === 0 || Math.abs(ga) <= 1e-15 * Math.sqrt(al * be)) continue;
      rotated = true;
      const z = (be - al) / (2 * ga), t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (let i = 0; i < M; i++) { const a = up[i], b = uq[i]; up[i] = c * a - s * b; uq[i] = s * a + c * b; }
      const vp = V[p], vq = V[q];
      for (let i = 0; i < n; i++) { const a = vp[i], b = vq[i]; vp[i] = c * a - s * b; vq[i] = s * a + c * b; }
    }
    if (!rotated) break;
  }
  const sv = U.map(vnorm), order = sv.map((_, i) => i).sort((a, b) => sv[b] - sv[a]);
  return { U: order.map(j => sv[j] > 0 ? U[j].map(v => v / sv[j]) : U[j].map(() => 0)), s: order.map(j => sv[j]), V: order.map(j => V[j]) };
}
function solveLsqTR(n, m, uf, s, V, Delta, initialAlpha) {
  const Vdot = w => { const p = new Array(n).fill(0); for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) p[i] += V[j][i] * w[j]; return p; };
  const suf = s.map((si, i) => si * uf[i]);
  const phiAndDeriv = alpha => {
    const denom = s.map(si => si * si + alpha), pn = vnorm(suf.map((v, i) => v / denom[i]));
    return [pn - Delta, -suf.reduce((a, v, i) => a + v * v / denom[i] ** 3, 0) / pn];
  };
  const fullRank = m >= n ? s[n - 1] > EPS * m * s[0] : false;
  if (fullRank) { const p = Vdot(uf.map((v, i) => v / s[i])).map(v => -v); if (vnorm(p) <= Delta) return [p, 0.0]; }
  let upper = vnorm(suf) / Delta, lower = 0.0;
  if (fullRank) { const [phi, dphi] = phiAndDeriv(0.0); lower = -phi / dphi; }
  let alpha = initialAlpha == null || (!fullRank && initialAlpha === 0) ? Math.max(0.001 * upper, Math.sqrt(lower * upper)) : initialAlpha;
  for (let it = 0; it < 10; it++) {
    if (alpha < lower || alpha > upper) alpha = Math.max(0.001 * upper, Math.sqrt(lower * upper));
    const [phi, dphi] = phiAndDeriv(alpha);
    if (phi < 0) upper = alpha;
    const ratio = phi / dphi;
    lower = Math.max(lower, alpha - ratio);
    alpha -= (phi + Delta) * ratio / Delta;
    if (Math.abs(phi) < 0.01 * Delta) break;
  }
  const p = Vdot(suf.map((v, i) => v / (s[i] * s[i] + alpha))).map(v => -v), k = Delta / vnorm(p);
  return [p.map(v => v * k), alpha];
}
function selectStep(x, Jh, diagH, gH, p, pH, d, Delta, lb, ub, theta) {
  const inB = x.every((xi, i) => xi + p[i] >= lb[i] && xi + p[i] <= ub[i]);
  if (inB) return [p, pH, -evalQuad(Jh, gH, pH, diagH)];
  const [pStride, hits] = stepToBound(x, p, lb, ub);
  let rH = pH.map((v, i) => (hits[i] ? -v : v)), r = rH.map((v, i) => d[i] * v);
  p = p.map(v => v * pStride); pH = pH.map(v => v * pStride);
  const xOnBound = x.map((xi, i) => xi + p[i]);
  const toTr = intersectTR(pH, rH, Delta)[1], toBound = stepToBound(xOnBound, r, lb, ub)[0];
  const rStride = Math.min(toBound, toTr);
  let rl, ru;
  if (rStride > 0) { rl = (1 - theta) * pStride / rStride; ru = rStride === toBound ? theta * toBound : toTr; } else { rl = 0; ru = -1; }
  let rValue;
  if (rl <= ru) {
    const [a, b, c] = quad1d(Jh, gH, rH, diagH, pH), [rs, rv] = minQuad1d(a, b, rl, ru, c);
    rH = rH.map((v, i) => v * rs + pH[i]); r = rH.map((v, i) => v * d[i]); rValue = rv;
  } else rValue = Infinity;
  p = p.map(v => v * theta); pH = pH.map(v => v * theta);
  const pValue = evalQuad(Jh, gH, pH, diagH);
  let agH = gH.map(v => -v), ag = agH.map((v, i) => d[i] * v);
  const toTr2 = Delta / vnorm(agH), toBound2 = stepToBound(x, ag, lb, ub)[0];
  const [a2, b2] = quad1d(Jh, gH, agH, diagH), [agStride, agValue] = minQuad1d(a2, b2, 0, toBound2 < toTr2 ? theta * toBound2 : toTr2);
  agH = agH.map(v => v * agStride); ag = ag.map(v => v * agStride);
  if (pValue < rValue && pValue < agValue) return [p, pH, -pValue];
  if (rValue < pValue && rValue < agValue) return [r, rH, -rValue];
  return [ag, agH, -agValue];
}
function jac2point(fun, x0, f0, lb, ub) {
  const n = x0.length, rstep = Math.sqrt(EPS), cols = [];
  for (let i = 0; i < n; i++) {
    let h = rstep * (x0[i] >= 0 ? 1 : -1) * Math.max(1.0, Math.abs(x0[i]));
    const lo = x0[i] - lb[i], up = ub[i] - x0[i], xh = x0[i] + h;
    const fitting = Math.abs(h) <= Math.max(lo, up);
    if ((xh < lb[i] || xh > ub[i]) && fitting) h = -h;
    else if (!fitting) h = up >= lo ? up : -lo;
    const x = x0.slice(); x[i] = x0[i] + h;
    const dx = x[i] - x0[i], f = fun(x);
    cols.push(f.map((v, k) => (v - f0[k]) / dx));
  }
  return f0.map((_, k) => cols.map(c => c[k]));
}
function curveFitTRF(fun, p0, lb, ub, maxNfev) {
  const n = p0.length, ftol = 1e-8, xtol = 1e-8, gtol = 1e-8;
  const x0 = strictlyFeasible(p0, lb, ub, 1e-10);
  let x = x0, f = fun(x), nfev = 1;
  const m = f.length;
  let J = jac2point(fun, x, f, lb, ub), cost = 0.5 * dot(f, f);
  const grad = (J, f) => { const g = new Array(n).fill(0); for (let k = 0; k < m; k++) for (let i = 0; i < n; i++) g[i] += J[k][i] * f[k]; return g; };
  let g = grad(J, f), [v] = clScaling(x, g, lb, ub);
  let Delta = vnorm(x0.map((xi, i) => xi / Math.sqrt(v[i])));
  if (Delta === 0) Delta = 1.0;
  let alpha = 0.0, status = null;
  for (;;) {
    let dv; [v, dv] = clScaling(x, g, lb, ub);
    const gNorm = Math.max(...g.map((gi, i) => Math.abs(gi * v[i])));
    if (gNorm < gtol) status = 1;
    if (status !== null || nfev === maxNfev) break;
    const d = v.map(Math.sqrt), diagH = g.map((gi, i) => gi * dv[i]), gH = d.map((di, i) => di * g[i]);
    const Jh = J.map(row => row.map((v, i) => v * d[i]));
    const { U, s, V } = svdThin([...Jh, ...diagH.map((dh, i) => diagH.map((_, j) => (i === j ? Math.sqrt(dh) : 0)))]);
    const uf = U.map(u => { let t = 0; for (let k = 0; k < m; k++) t += u[k] * f[k]; return t; });
    const theta = Math.max(0.995, 1 - gNorm);
    let actual = -1, xNew, fNew, costNew;
    while (actual <= 0 && nfev < maxNfev) {
      let pH; [pH, alpha] = solveLsqTR(n, m, uf, s, V, Delta, alpha);
      const p = pH.map((v, i) => v * d[i]);
      const [step, stepH, predicted] = selectStep(x, Jh, diagH, gH, p, pH, d, Delta, lb, ub, theta);
      xNew = strictlyFeasible(x.map((xi, i) => xi + step[i]), lb, ub, 0);
      fNew = fun(xNew); nfev++;
      const stepHNorm = vnorm(stepH);
      if (!fNew.every(Number.isFinite)) { Delta = 0.25 * stepHNorm; continue; }
      costNew = 0.5 * dot(fNew, fNew);
      actual = cost - costNew;
      let ratio, DeltaNew = Delta;
      if (predicted > 0) ratio = actual / predicted; else if (predicted === 0 && actual === 0) ratio = 1; else ratio = 0;
      if (ratio < 0.25) DeltaNew = 0.25 * stepHNorm; else if (ratio > 0.75 && stepHNorm > 0.95 * Delta) DeltaNew = Delta * 2.0;
      const stepNorm = vnorm(step), fOk = actual < ftol * cost && ratio > 0.25, xOk = stepNorm < xtol * (xtol + vnorm(x));
      status = fOk && xOk ? 4 : fOk ? 2 : xOk ? 3 : null;
      if (status !== null) break;
      alpha *= Delta / DeltaNew;
      Delta = DeltaNew;
    }
    if (actual > 0) { x = xNew; f = fNew; cost = costNew; J = jac2point(fun, x, f, lb, ub); g = grad(J, f); }
  }
  return x;
}
function fooof(freqs, spectrum, range, opts) {
  const [W0, W1] = opts.peak_width_limits, stdLim = [W0 / 2, W1 / 2];
  const keep = freqs.map(x => x >= range[0] && x <= range[1]);
  const f = freqs.filter((_, i) => keep[i]), ps = spectrum.filter((_, i) => keep[i]).map(Math.log10), lf = f.map(Math.log10);
  const fr = [f[0], f[f.length - 1]], res = f[1] - f[0];
  // robust aperiodic fit
  const init = apGen(lf, lineFit(lf, ps)), flat0 = ps.map((v, i) => Math.max(0, v - init[i]));
  const thr = percentile(flat0, 0.025), ap0 = lineFit(lf, ps, flat0.map(v => v <= thr));
  const flatSpec = ps.map((v, i) => v - apGen(lf, ap0)[i]);
  // find peaks
  let flat = flatSpec.slice(), guess = [];
  while (guess.length < opts.max_n_peaks) {
    let mi = 0; for (let i = 1; i < flat.length; i++) if (flat[i] > flat[mi]) mi = i;
    const mh = flat[mi];
    if (mh <= 2.0 * std(flat)) break;
    if (!(mh > 0)) break;
    const half = 0.5 * mh;
    let le = null, ri = null;
    for (let v = mi - 1; v > 0; v--) if (flat[v] <= half) { le = v; break; }
    for (let v = mi + 1; v < flat.length; v++) if (flat[v] <= half) { ri = v; break; }
    const sides = [le, ri].filter(v => v !== null).map(v => Math.abs(v - mi));
    let gs = sides.length ? Math.min(...sides) * 2 * res / (2 * Math.sqrt(2 * Math.log(2))) : (W0 + W1) / 2;
    gs = Math.min(stdLim[1], Math.max(stdLim[0], gs));
    guess.push([f[mi], mh, gs]);
    const g = gauss(f, [f[mi], mh, gs]);
    flat = flat.map((v, i) => v - g[i]);
  }
  guess = guess.filter(([cf, , w]) => Math.abs(cf - fr[0]) > w && Math.abs(cf - fr[1]) > w);
  guess.sort((a, b) => a[0] - b[0]);
  const drop = new Set();
  for (let i = 0; i < guess.length - 1; i++) {
    if (guess[i][0] + guess[i][2] * 0.75 > guess[i + 1][0] - guess[i + 1][2] * 0.75) drop.add(guess[i][1] <= guess[i + 1][1] ? i : i + 1);
  }
  guess = guess.filter((_, i) => !drop.has(i));
  let gp = [];
  if (guess.length) {
    const lo = [], hi = [];
    for (const [cf, , w] of guess) {
      lo.push(cf - 3 * w > fr[0] ? cf - 3 * w : fr[0], 0, stdLim[0]);
      hi.push(cf + 3 * w < fr[1] ? cf + 3 * w : fr[1], Infinity, stdLim[1]);
    }
    const p = curveFitTRF(q => gauss(f, q).map((v, i) => v - flatSpec[i]), guess.flat(), lo, hi, 5000);
    for (let i = 0; i < p.length; i += 3) gp.push([p[i], p[i + 1], p[i + 2]]);
    gp.sort((a, b) => a[0] - b[0]);
  }
  const peakFit = gauss(f, gp.flat()), ap = lineFit(lf, ps.map((v, i) => v - peakFit[i])), apFit = apGen(lf, ap);
  const model = peakFit.map((v, i) => v + apFit[i]);
  const peaks = gp.map(([cf, , w]) => {
    let ind = 0; for (let i = 1; i < f.length; i++) if (Math.abs(f[i] - cf) < Math.abs(f[ind] - cf)) ind = i;
    return [cf, model[ind] - apFit[ind], w * 2];
  });
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length, mp = mean(ps), mm = mean(model);
  let sxy = 0, sxx = 0, syy = 0;
  ps.forEach((v, i) => { sxy += (v - mp) * (model[i] - mm); sxx += (v - mp) ** 2; syy += (model[i] - mm) ** 2; });
  return { aperiodic: ap, peaks, r2: (sxy / Math.sqrt(sxx * syy)) ** 2, freqs: f, flat: ps.map((v, i) => v - apFit[i]) };
}

/* ---------- features.py extract() ---------- */
function extract(rec, fileName) {
  const dur = (rec.n - 1) / rec.sfreq;
  if (!(dur >= 10)) throw new RecordingError('it is only a few seconds long. Record at least 90 seconds with your eyes closed');
  const eeg = rec.names.map((n, i) => i).filter(i => !NOT_EEG.test(rec.names[i].toUpperCase()));
  const all = eeg.length ? eeg : rec.names.map((n, i) => i);
  const post = all.filter(i => POSTERIOR.has(site(rec.names[i])));
  const chans = post.length ? post : all;
  const nfft = Math.trunc(4 * rec.sfreq), nover = Math.trunc(2 * rec.sfreq), ks = [], freqs = [];
  for (let k = 0; k <= nfft / 2; k++) { const fq = k * (rec.sfreq / nfft); if (fq >= 1 && fq <= 40) { ks.push(k); freqs.push(fq); } }
  const taps = bandpassTaps(rec.sfreq, 1.0, Math.min(45.0, rec.sfreq / 2 - 1)), sig = [];
  for (let j = 0; j < chans.length; j += 2) sig.push(...filterPair(rec.read(chans[j]), j + 1 < chans.length ? rec.read(chans[j + 1]) : null, taps).filter(Boolean));
  const P = sig.map(x => welch(x, rec.sfreq, nfft, nover, ks));
  const spec = freqs.map((_, j) => { const v = P.map(p => p[j]).sort((a, b) => a - b), m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; });
  const fm = fooof(freqs, spec, [2, 40], { peak_width_limits: [1, 8], max_n_peaks: 6 });
  const alpha = fm.peaks.filter(pk => pk[0] >= 7 && pk[0] <= 14);
  const best = alpha.length ? alpha.reduce((a, b) => (b[1] > a[1] ? b : a)) : null;
  const band = (lo, hi) => spec.reduce((s, v, j) => s + (freqs[j] >= lo && freqs[j] < hi ? v : 0), 0), total = band(1, 40);
  const iaf = best ? best[0] : null;
  let cog = null;  // alpha centre of gravity (features.py)
  if (iaf) {
    let sw = 0, sfw = 0;
    fm.freqs.forEach((fq, i) => {
      if (fq >= Math.max(7.0, iaf - 2.5) && fq <= Math.min(14.0, iaf + 2.5)) { const w = Math.max(0, 10 ** fm.flat[i] - 1); sw += w; sfw += fq * w; }
    });
    cog = sw > 0 ? sfw / sw : null;
  }
  const out = {
    file: fileName, duration_s: pyRound(dur, 1), n_channels_used: chans.length,
    iaf_hz: iaf ? pyRound(iaf, 2) : null, alpha_cog_hz: cog ? pyRound(cog, 2) : null, alpha_peak_power: pyRound(best ? best[1] : 0, 3),
    aperiodic_exponent: pyRound(fm.aperiodic[1], 3), aperiodic_offset: pyRound(fm.aperiodic[0], 3),
    rel_theta: pyRound(band(4, 8) / total, 4), rel_alpha: pyRound(band(8, 13) / total, 4), rel_beta: pyRound(band(13, 30) / total, 4),
    fit_r2: pyRound(fm.r2, 3),
  };
  const hz = [], lp = [];
  freqs.forEach((fq, j) => { if (fq >= 2 && fq <= 30) { hz.push(fq); lp.push(Math.log10(spec[j] + 1e-30)); } });
  const step = hz.length > 1 ? Math.max(1, Math.trunc(pyRound(0.5 / (hz[1] - hz[0])))) : 1;
  out.spectrum = { hz: hz.filter((_, i) => i % step === 0).map(x => pyRound(x, 2)), log_power: lp.filter((_, i) => i % step === 0).map(x => pyRound(x, 3)) };
  const problems = [];
  if (dur < 90) problems.push('recording shorter than 90 s');
  if (iaf === null) problems.push('no clear alpha peak (eyes open, drowsy, or noisy signal?)');
  if (fm.r2 < 0.9) problems.push('spectrum fit poor (likely artifacts)');
  out.quality_ok = !problems.length; out.quality_issues = problems;
  return out;
}

/* ---------- the same answers the server's /api endpoints give ---------- */
async function eeg(file, age, sex) {
  await ready();
  const name = file.name || 'x.edf', suffix = (name.match(/\.[^.]+$/) || ['.edf'])[0].toLowerCase();
  if (!['.edf', '.bdf', '.csv'].includes(suffix)) throw new Error('Upload an EDF or BDF file, or a Muse CSV export (Mind Monitor).');
  let f;
  try {
    const buf = file.buffer || await file.arrayBuffer();
    const rec = suffix === '.csv' ? readMuseCSV(new TextDecoder().decode(buf)) : readEDF(buf, suffix === '.bdf');
    f = extract(rec, name);
  } catch (e) {
    if (e instanceof RecordingError) throw new Error(`Couldn't use this recording: ${e.message}.`);
    throw new Error("Couldn't read this file. Upload a resting EEG recording as EDF or BDF, or a Muse CSV from Mind Monitor.");
  }
  const out = { features: f, quality_ok: f.quality_ok, quality_issues: f.quality_issues };
  if (f.quality_ok) out.alpha = alphaInfo(f, +age, sex);
  return out;
}
async function demoList() { await ready(); return SAMPLES.map(s => ({ id: s.id, age: s.age, sex: s.sex })); }
async function demo(id, age, sex) {
  await ready();
  const s = SAMPLES.find(x => x.id === id);
  if (!s) throw new Error('Not Found');
  const n = age == null || age === '' ? 0 : +age, [a, x] = n ? [n, sex || null] : [s.age, s.sex];  // as the server: no age, use the sample's own
  return { id, age: a, sex: x, features: s.features, alpha: s.features.quality_ok ? alphaInfo(s.features, a, x) : null };
}

root.ReadyLocal = { profile, eeg, demoList, demo, _test: { setData(n, s) { NORMS = n; SAMPLES = s; }, extract, readEDF, readMuseCSV, pyRound, erf } };
})(typeof window !== 'undefined' ? window : globalThis);
