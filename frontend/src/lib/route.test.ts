import assert from "node:assert/strict";
import { test } from "node:test";
import { hashForThread, threadFromHash } from "./route.ts";

test("a thread id round-trips through the hash", () => {
  const id = "3f2b6c1e-9d0a-4b7e-8c11-0a1b2c3d4e5f";
  assert.equal(threadFromHash(hashForThread(id)), id);
});

test("anything else is the home page", () => {
  for (const hash of ["", "#", "#/t/", "#/t/a/b", "#/other/x", "#/t/a b"]) assert.equal(threadFromHash(hash), null);
  assert.equal(hashForThread(null), "");
});
