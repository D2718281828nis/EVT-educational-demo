// Section 0: a 3σ exceedance of Gaussian noise versus an extreme value in the
// sense of EVT. Pure functions, no DOM; the page draws what noiseVsExtreme returns.
import { makeRng, quantile, quantileSorted, gpdFit, gpdPpf } from "./core.js";

/** Complementary error function (Numerical Recipes erfcc, |relative error| < 1.2e-7). */
export function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
/** α(k) = P(|Z| > k) for Z ~ N(0, 1): the share of pure noise outside m ± kσ. */
export const twoSidedTail = (k) => erfc(k / Math.SQRT2);

/** μ_r(p) = p^-1 + … + p^-r: mean number of samples until the first run of r exceedances (M1 of the live demo). */
export function muR(p, r) {
  let s = 0;
  for (let j = 1; j <= r; j++) s += p ** -j;
  return s;
}

/** Tail probability P(Z > z) from a GPD fitted to the excesses over u (u is the q-quantile). */
export function gpdTail(z, u, q, shape, scale) {
  if (z <= u) return NaN;
  const y = z - u;
  if (Math.abs(shape) < 1e-9) return (1 - q) * Math.exp(-y / scale);
  const t = 1 + shape * y / scale;
  return t <= 0 ? 0 : (1 - q) * t ** (-1 / shape);
}

/** π = 1 − (1 − P)^N, stable for tiny P. */
export const reachProbability = (P, N) => (P >= 1 ? 1 : -Math.expm1(N * Math.log1p(-P)));

/**
 * x_t = m + σ ε_t (+ optional burst). The ±kσ band uses the parameters m, σ.
 * EVT: z_t = |x_t − m| / σ; u = q-quantile of z on the baseline [0, B); GPD on z − u;
 * q_EVT = u + GPD⁻¹((p − q)/(1 − q)) with p = (1 − a)^(1/N); for every exceedance of the band:
 * P̂(z) from the GPD, the expected count N·P̂ on the test part and
 * π = 1 − (1 − P̂)^N, the chance that noise alone reaches z somewhere in the test part.
 * Short records: below 5 excesses nothing is fitted (`fitted` = false) and ξ = 0, σ̂ = 1 is assumed; at or below u the
 * baseline's empirical tail is used, and so is its empirical p-quantile when p ≤ q.
 */
export function noiseVsExtreme(o) {
  const { n, m, sigma, k, seed, event, amp, q, a } = o;
  const rng = makeRng(seed, "evt-basics");
  const B = Math.floor(n * o.baselineShare);
  const onset = Math.floor(n * 0.8), duration = Math.max(6, Math.round(n * 0.015));
  const tau = duration / 3;
  const noise = new Float64Array(n), burst = new Float64Array(n), x = new Float64Array(n), z = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    noise[t] = sigma * rng.normal();
    if (event && t >= onset && t < onset + duration) burst[t] = amp * sigma * Math.exp(-(t - onset) / tau);
    x[t] = m + noise[t] + burst[t];
    z[t] = Math.abs(x[t] - m) / sigma;
  }
  const alpha = twoSidedTail(k);

  // POT/GPD on the baseline only, then frozen.
  const base = z.slice(0, B), ascending = base.slice().sort();
  const u = quantileSorted(ascending, q);
  const excess = Array.from(base).filter((v) => v > u).map((v) => v - u);
  // "gumbel": ξ = 0, the domain of attraction of the Gaussian; the MLE of the scale is then the mean excess.
  const meanExcess = excess.reduce((acc, v) => acc + v, 0) / Math.max(1, excess.length);
  const fitted = excess.length >= 5;
  const fit = !fitted ? { shape: 0, scale: 1 } : o.tail === "gumbel" ? { shape: 0, scale: meanExcess } : gpdFit(excess);
  const N = n - B;
  // p is chosen so that noise alone exceeds q_EVT somewhere in the N test samples with probability a.
  const p = (1 - a) ** (1 / N);
  const qEvt = p > q ? u + gpdPpf((p - q) / (1 - q), fit.shape, fit.scale) : quantileSorted(ascending, p);
  const shareAbove = (v) => {
    let lo = 0, hi = B;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (ascending[mid] > v) hi = mid; else lo = mid + 1; }
    return (B - lo) / B;
  };
  const tailAt = (v) => (v > u ? gpdTail(v, u, q, fit.shape, fit.scale) : shareAbove(v));

  const exceed = [];
  for (let t = 0; t < n; t++) {
    if (z[t] <= k) continue;
    const tailGpd = tailAt(z[t]);
    const tailNormal = twoSidedTail(z[t]);
    exceed.push({
      t, x: x[t], z: z[t], inBaseline: t < B, fromEvent: burst[t] > 0,
      tailGpd, tailNormal,
      expected: N * tailGpd,
      pi: reachProbability(tailGpd, N),
      extreme: z[t] > qEvt,
    });
  }
  // Empirical survival of the baseline above u, thinned for drawing.
  const sorted = Array.from(base).filter((v) => v > u).sort((a, b) => b - a);
  const survival = sorted.map((v, i) => ({ z: v, s: (i + 1) / B }));
  return {
    n, B, N, onset: event ? onset : null, duration, x, z, burst, alpha, u, qEvt, fit, fitted, tailAt, excessCount: excess.length, meanExcess,
    exceed, survival, p,
    expectedOutside: n * alpha, sdOutside: Math.sqrt(n * alpha * (1 - alpha)),
    arl0Band: 1 / alpha, arl0Evt: 1 / (1 - p),
  };
}

/** Every quantity the decision computes for one standardised value z, in the order in which it computes them. */
export function decisionTrace(d, z, { q, a, k }) {
  const y = z > d.u ? z - d.u : null;
  const beyond = y === null ? null : gpdSurvival(y, d.fit.shape, d.fit.scale);
  const tail = d.tailAt(z), pi = reachProbability(tail, d.N);
  return {
    z, y, beyond, tail, expected: d.N * tail, pi,
    piNormal: reachProbability(twoSidedTail(z), d.N),
    verdict: z > d.qEvt ? "extreme" : z > k ? "anomaly" : "bulk",
  };
}

/**
 * Repeat the decision on `draws` fresh noise records with the current settings.
 * falseRate: share of event-free records where some test sample is called an EVT extreme (nominal: a).
 * band: mean number of ±kσ exceedances per record. hitRate: share of records with the burst where it is called extreme.
 */
export function repeatDecision(o, draws = 200) {
  let falseCalls = 0, band = 0, hits = 0;
  for (let i = 0; i < draws; i++) {
    const seed = `${o.seed}-mc-${i}`;
    const clean = noiseVsExtreme({ ...o, seed, event: false });
    band += clean.exceed.length;
    if (clean.exceed.some((e) => e.extreme && !e.inBaseline)) falseCalls++;
    if (o.event) {
      const withEvent = noiseVsExtreme({ ...o, seed, event: true });
      if (withEvent.exceed.some((e) => e.extreme && e.fromEvent)) hits++;
    }
  }
  return { draws, falseRate: falseCalls / draws, band: band / draws, hitRate: o.event ? hits / draws : null };
}

// ------------------------------------------------- the Gaussian tail and the GPD
const SQRT_2PI = Math.sqrt(2 * Math.PI);
export const normalPdf = (x) => Math.exp(-0.5 * x * x) / SQRT_2PI;
/** One-sided 1 − Φ(x). */
export const normalSf = (x) => 0.5 * erfc(x / Math.SQRT2);
/** Reciprocal hazard a(u) = (1 − Φ(u))/φ(u): the GPD scale σ̃(u) that the Gaussian excess tends to. */
export const reciprocalHazard = (u) => normalSf(u) / normalPdf(u);
/** Penultimate shape ξ_u = a′(u) = u·a(u) − 1 ≈ −1/u²: the best local GPD shape for the Gaussian tail at u. */
export const penultimateShape = (u) => u * reciprocalHazard(u) - 1;
/** Gaussian mean excess e(v) = φ(v)/(1 − Φ(v)) − v. */
export const gaussianMeanExcess = (v) => 1 / reciprocalHazard(v) - v;
/** GPD survival P(Y > y) = (1 + ξy/σ̃)^(−1/ξ); 0 beyond the endpoint when ξ < 0. */
export function gpdSurvival(y, shape, scale) {
  if (Math.abs(shape) < 1e-9) return Math.exp(-y / scale);
  const t = 1 + shape * y / scale;
  return t <= 0 ? 0 : t ** (-1 / shape);
}

// --------------------------------------- bulk, anomaly or extreme: Gaussian noise + Pareto shocks
/** z with P(|Z| > z) = tail for Z ~ N(0, 1), by bisection. */
export function twoSidedLevel(tail) {
  let lo = 0, hi = 40;
  for (let i = 0; i < 90; i++) { const mid = (lo + hi) / 2; if (twoSidedTail(mid) > tail) lo = mid; else hi = mid; }
  return (lo + hi) / 2;
}
/** GPD sample by inversion: y = σ̃((1 − U)^(−ξ) − 1)/ξ. */
const gpdSample = (uniform, shape, scale) => {
  const v = 1 - uniform();
  return Math.abs(shape) < 1e-9 ? -scale * Math.log(v) : (scale * (v ** -shape - 1)) / shape;
};

/**
 * x_t = m + σε_t + shock_t. With probability `rate` per sample a shock of size σ·(3 + Y), Y ~ GPD(ξ₀, β), random sign:
 * a second population with a heavy (Pareto) tail.
 * Robust background: m̂ = median, σ̂ = 1.4826·MAD (the shocks barely move them); z_t = (x_t − m̂)/σ̂.
 * Classes: bulk |z| ≤ k; anomaly k < |z| ≤ z*; extreme |z| > z*, where z* is the level that n Gaussian samples
 * exceed with probability a: P(|Z| > z*) = 1 − (1 − a)^(1/n). Gaussian noise alone puts nothing above z* with probability 1 − a.
 * The extremes are then collected and their excesses y = |z| − z* are fitted by a GPD. The anomalies are not fitted: their
 * excesses over k are cut off at z* − k, so a GPD fit there would be biased; they are compared with the Gaussian tail instead.
 */
export function bulkAnomalyExtreme(o) {
  const { n, m, sigma, k, a, rate, shockShape, shockScale, seed } = o;
  const rng = makeRng(seed, "bulk-anomaly-extreme");
  const x = new Float64Array(n), shock = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    if (rng.uniform() < rate) shock[t] = (rng.uniform() < 0.5 ? -1 : 1) * sigma * (3 + gpdSample(rng.uniform, shockShape, shockScale));
    x[t] = m + sigma * rng.normal() + shock[t];
  }
  const mHat = quantile(x, 0.5);
  const sHat = 1.4826 * quantile(Array.from(x, (v) => Math.abs(v - mHat)), 0.5);
  const z = Float64Array.from(x, (v) => (v - mHat) / sHat);
  const zStar = twoSidedLevel(1 - (1 - a) ** (1 / n));
  const cls = new Uint8Array(n); // 0 bulk, 1 anomaly, 2 extreme
  const anomalyExcess = [], extremeExcess = [];
  const confusion = { shockExtreme: 0, shockAnomaly: 0, shockBulk: 0, noiseExtreme: 0, noiseAnomaly: 0 };
  for (let t = 0; t < n; t++) {
    const az = Math.abs(z[t]);
    cls[t] = az > zStar ? 2 : az > k ? 1 : 0;
    if (cls[t] === 1) anomalyExcess.push(az - k);
    if (cls[t] === 2) extremeExcess.push(az - zStar);
    const isShock = shock[t] !== 0;
    if (isShock) confusion[cls[t] === 2 ? "shockExtreme" : cls[t] === 1 ? "shockAnomaly" : "shockBulk"]++;
    else if (cls[t] === 2) confusion.noiseExtreme++;
    else if (cls[t] === 1) confusion.noiseAnomaly++;
  }
  const fitOf = (ex) => (ex.length >= 5 ? gpdFit(ex) : null);
  return {
    n, x, z, shock, cls, mHat, sHat, zStar, k,
    counts: [n - anomalyExcess.length - extremeExcess.length, anomalyExcess.length, extremeExcess.length],
    expectedAnomalies: n * Math.max(0, twoSidedTail(k) - twoSidedTail(zStar)), expectedNoiseExtremes: n * twoSidedTail(zStar),
    shocks: confusion.shockExtreme + confusion.shockAnomaly + confusion.shockBulk, confusion,
    anomalyExcess, extremeExcess, extremeFit: fitOf(extremeExcess),
    // Threshold stability: the shock excess over z* is GPD(ξ₀, β + ξ₀(z* − 3)) if the noise is ignored.
    theoryExtreme: { shape: shockShape, scale: shockScale + shockShape * (zStar - 3) },
    theoryAnomaly: { shape: penultimateShape(k), scale: reciprocalHazard(k) },
  };
}
