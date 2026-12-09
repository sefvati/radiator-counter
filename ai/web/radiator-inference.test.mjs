import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";\n\nconst moduleSource = await readFile(new URL("./radiator-inference.js", import.meta.url), "utf8");\nconst { decodeYolo26 } = await import(`data:text/javascript;base64,${Buffer.from(moduleSource).toString("base64")}`);

const base = {
  inputWidth: 640,
  inputHeight: 640,
  originalWidth: 640,
  originalHeight: 640,
  scale: 1,
  confidenceThreshold: 0.35,
  classId: 0,
};

test("decodes a valid radiator box", () => {
  const result = decodeYolo26([[10, 20, 110, 220, 0.9, 0]], base);
  assert.equal(result.length, 1);
  assert.deepEqual(
    { x: result[0].x, y: result[0].y, width: result[0].width, height: result[0].height },
    { x: 10, y: 20, width: 100, height: 200 },
  );
});

test("filters low confidence and other classes", () => {
  const result = decodeYolo26([
    [0, 0, 20, 20, 0.2, 0],
    [0, 0, 20, 20, 0.95, 1],
  ], base);
  assert.equal(result.length, 0);
});

test("reverses letterbox padding and scale", () => {
  const result = decodeYolo26([[160, 80, 480, 400, 0.8, 0]], {
    ...base,
    inputWidth: 640,
    inputHeight: 640,
    originalWidth: 1280,
    originalHeight: 640,
    scale: 0.5,
    padX: 0,
    padY: 160,
  });
  assert.equal(result.length, 1);
  assert.deepEqual(
    { x: result[0].x, y: result[0].y, width: result[0].width, height: result[0].height },
    { x: 320, y: 0, width: 640, height: 480 },
  );
});

test("accepts flat Float32Array output and rejects malformed shape", () => {
  const result = decodeYolo26(new Float32Array([1, 2, 11, 12, 0.8, 0]), base);
  assert.equal(result.length, 1);
  assert.throws(() => decodeYolo26(new Float32Array([1, 2, 3]), base), /divisible by 6/);
});
