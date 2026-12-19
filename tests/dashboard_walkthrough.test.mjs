import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const source = new URL("../src/dispatch_eval/studies/dashboard_walkthrough.js", import.meta.url);
const context = {};
runInNewContext(readFileSync(source, "utf8"), context);
const {buildDispatchDemo} = context;

test("batched matching lowers initial pickup travel in the two-car example", () => {
  const greedy = buildDispatchDemo("greedy", 2);
  const batched = buildDispatchDemo("batched", 2);
  const total = result => result.first.reduce((sum, pair) => sum + pair.pickup, 0);

  assert.equal(greedy.first.length, 2);
  assert.equal(batched.first.length, 2);
  assert.ok(total(batched) < total(greedy));
});

test("only available cars can take second-round pickups or be rebalanced", () => {
  const policies = ["greedy", "batched", "value_aware", "fluid_rebalance", "lookahead_rebalance"];
  for (const policy of policies) {
    for (const fleetSize of [2, 5, 8]) {
      const scenario = buildDispatchDemo(policy, fleetSize);
      assert.equal(scenario.cars.length, fleetSize);
      for (const move of scenario.moves) assert.ok(scenario.idle.some(car => car.id === move.car.id));
      for (const pair of scenario.next) assert.equal(pair.car.state, "idle");
      assert.equal(new Set(scenario.next.map(pair => pair.car.id)).size, scenario.next.length);
    }
  }
  assert.equal(buildDispatchDemo("lookahead_rebalance", 2).moves.length, 0);
  assert.ok(buildDispatchDemo("lookahead_rebalance", 5).moves.length > 0);
});
