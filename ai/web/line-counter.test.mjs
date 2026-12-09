import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const source = await readFile(new URL("./line-counter.js", import.meta.url), "utf8");
const { RadiatorLineCounter } = await import(
  `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`
);

const boxAt = (x, y) => ({ x: x - 10, y: y - 10, width: 20, height: 20, score: 0.9 });

test("counts one object once when it crosses negative to positive", () => {
  const counter = new RadiatorLineCounter({
    line: { x1: 0, y1: 100, x2: 200, y2: 100 },
    maxDistance: 60,
  });
  assert.equal(counter.update([boxAt(50, 70)]).total, 0);
  assert.equal(counter.update([boxAt(52, 90)]).total, 0);
  const crossed = counter.update([boxAt(54, 120)]);
  assert.equal(crossed.total, 1);
  assert.equal(crossed.events.length, 1);
  assert.equal(counter.update([boxAt(56, 140)]).total, 1);
});

test("does not count an object first observed beyond the line", () => {
  const counter = new RadiatorLineCounter({
    line: { x1: 0, y1: 100, x2: 200, y2: 100 },
  });
  assert.equal(counter.update([boxAt(50, 130)]).total, 0);
});

test("respects crossing direction and confidence threshold", () => {
  const counter = new RadiatorLineCounter({
    line: { x1: 0, y1: 100, x2: 200, y2: 100 },
    direction: "positive-to-negative",
  });
  counter.update([boxAt(50, 70)]);
  assert.equal(counter.update([boxAt(50, 130)]).total, 0);
  counter.reset();
  counter.update([boxAt(50, 130)]);
  assert.equal(counter.update([{ ...boxAt(50, 70), score: 0.1 }]).total, 0);
});

test("expires tracks after missed frames and reset clears total", () => {
  const counter = new RadiatorLineCounter({
    line: { x1: 0, y1: 100, x2: 200, y2: 100 },
    maxMissedFrames: 1,
  });
  counter.update([boxAt(50, 70)]);
  counter.update([]);
  const expired = counter.update([]);
  assert.equal(expired.activeTracks.length, 0);
  counter.reset();
  assert.equal(counter.update([boxAt(50, 70)]).total, 0);
});
