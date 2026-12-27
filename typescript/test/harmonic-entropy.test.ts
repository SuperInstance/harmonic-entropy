/**
 * Tests for the TypeScript port. Run from typescript/:
 *   node --test "test/*.test.ts"
 * (Node >= 22 strips types natively; no build step, no dependencies.)
 */
import assert from "node:assert/strict";
import test from "node:test";
import {
  entropyOfProbs,
  estimateAll,
  harmonicEntropyCounts,
  harmonicEntropySamples,
  harmonicNumber,
  varLogP,
  zipfProbs,
} from "../src/index.ts";

const close = (a: number, b: number, tol = 1e-12) =>
  assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);

test("harmonic numbers", () => {
  assert.equal(harmonicNumber(0), 0);
  close(harmonicNumber(1), 1);
  close(harmonicNumber(4), 25 / 12, 1e-14);
  close(harmonicNumber(10), 2.9289682539682538, 1e-13);
  const m = 1_000_000;
  close(harmonicNumber(m), Math.log(m) + 0.5772156649015329 + 1 / (2 * m), 1e-11);
});

test("degenerate and empty", () => {
  assert.equal(harmonicEntropyCounts([1000]), 0);
  assert.equal(harmonicEntropyCounts([]), null);
  assert.equal(harmonicEntropyCounts([0, 0]), null);
  assert.equal(estimateAll([]), null);
});

test("uniform", () => {
  const e = estimateAll(Array(10).fill(100))!;
  close(e.plugIn, Math.log(10));
  close(e.harmonic, harmonicNumber(1000) - harmonicNumber(100));
  assert.ok(e.harmonic < e.plugIn);
  assert.ok(e.millerMadow > e.plugIn);
});

test("all singletons", () => {
  const e = estimateAll(Array(100).fill(1))!;
  close(e.plugIn, Math.log(100));
  close(e.harmonic, harmonicNumber(100) - 1);
  close(e.chaoShen, e.plugIn);
  assert.equal(e.singletons, 100);
});

test("known distribution", () => {
  const truth = entropyOfProbs([0.5, 0.3, 0.2]);
  close(truth, 1.0296530140645737);
  const e = estimateAll([500, 300, 200])!;
  for (const v of [e.harmonic, e.plugIn, e.millerMadow, e.chaoShen]) {
    close(v, truth, 0.01);
  }
  close(varLogP([0.25, 0.25, 0.25, 0.25]), 0, 1e-14);
});

test("samples API", () => {
  const sample = [1, 2, 2, 3, 3, 3, 1, 2, 3, 3];
  close(harmonicEntropySamples(sample)!, harmonicEntropyCounts([2, 3, 5])!, 1e-14);
  assert.equal(harmonicEntropySamples([]), null);
});

test("zipf", () => {
  for (const s of [1.5, 2.0, 2.5, 3.0]) {
    const p = zipfProbs(s, 200_000);
    close(p.reduce((a, b) => a + b, 0), 1, 1e-9);
  }
  assert.deepEqual(zipfProbs(1.0, 100), []);
  assert.ok(
    entropyOfProbs(zipfProbs(1.5, 200_000)) >
      entropyOfProbs(zipfProbs(2.5, 200_000)),
  );
});
