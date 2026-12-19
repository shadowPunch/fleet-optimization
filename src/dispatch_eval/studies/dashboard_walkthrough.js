// A small deterministic teaching scenario, separate from the fitted NYC simulator.
const demoCars = [
  [3, 3], [6, 3], [7, 5], [6, 5], [4, 5], [2, 0], [5, 0], [1, 5],
].map((at, index) => ({id: "ABCDEFGH"[index], at}));
const demoWaves = [
  [
    {id: "R1", at: [4, 3], dest: [6, 1]},
    {id: "R2", at: [2, 3], dest: [2, 2]},
    {id: "R3", at: [5, 4], dest: [7, 5]},
  ],
  [
    {id: "R4", at: [2, 1], dest: [5, 2]},
    {id: "R5", at: [1, 2], dest: [2, 4]},
    {id: "R6", at: [6, 1], dest: [5, 3]},
  ],
];
const demoDemand = [
  {at: [6, 1], weight: 0.55}, {at: [5, 2], weight: 0.30}, {at: [2, 1], weight: 0.15},
];
const demoSample = [[2, 1], [2, 2], [1, 2]].map(at => ({at, count: 1}));
const nextWaveMinute = 8;
const blockDistance = ([x, y], [otherX, otherY]) => Math.abs(x - otherX) + Math.abs(y - otherY);
const withinUnit = value => Math.min(1, Math.max(0, value));

function roadPosition(from, to, fraction) {
  const horizontal = Math.abs(to[0] - from[0]);
  const travelled = blockDistance(from, to) * withinUnit(fraction);
  return [
    from[0] + Math.sign(to[0] - from[0]) * Math.min(horizontal, travelled),
    from[1] + Math.sign(to[1] - from[1]) * Math.max(0, travelled - horizontal),
  ];
}

function bestDemoMatching(cars, requests, cost) {
  // With at most eight cars, exact search over available-car masks is enough
  // to show the same batch objective without shipping a second LP solver.
  const cache = new Map();
  function best(index, used) {
    if (index === requests.length) return {score: 0, pairs: []};
    const key = index * (1 << cars.length) + used;
    if (cache.has(key)) return cache.get(key);
    const request = requests[index];
    let winner = best(index + 1, used);
    cars.forEach((car, j) => {
      if (used & (1 << j)) return;
      const price = cost(car, request);
      if (!Number.isFinite(price)) return;
      const rest = best(index + 1, used | (1 << j));
      const matches = rest.pairs.length + 1;
      const score = rest.score + price;
      if (matches > winner.pairs.length || (matches === winner.pairs.length && score < winner.score)) {
        winner = {score, pairs: [{car, request}, ...rest.pairs]};
      }
    });
    cache.set(key, winner);
    return winner;
  }
  return best(0, 0).pairs;
}

function matchDemoRiders(policy, cars, requests, time) {
  let pairs;
  if (policy === "greedy") {
    const idle = [...cars];
    pairs = [];
    for (const request of requests) {
      if (!idle.length) break;
      const best = idle.reduce((a, b) => blockDistance(a.at, request.at) <= blockDistance(b.at, request.at) ? a : b);
      pairs.push({car: best, request});
      idle.splice(idle.indexOf(best), 1);
    }
  } else {
    pairs = bestDemoMatching(cars, requests, (car, request) => {
      const pickup = blockDistance(car.at, request.at);
      if (pickup > 4) return Infinity;
      const dropAt = time + pickup + blockDistance(request.at, request.dest);
      // In this example the East drop-off loses nearby demand briefly at 17:00.
      const future = request.dest[0] >= 6 && request.dest[1] <= 2 && dropAt >= 6 && dropAt < 9 ? 4 : 0;
      return pickup + (policy === "batched" ? 0 : future);
    });
  }
  return pairs.map(({car, request}) => {
    const pickup = blockDistance(car.at, request.at);
    const trip = blockDistance(request.at, request.dest);
    return {car, request, pickup, trip, release: pickup + 2 + trip};
  });
}

function demoTargets(policy, idleCount) {
  if (policy === "lookahead_rebalance") return demoSample;
  if (policy !== "fluid_rebalance") return [];
  const targets = demoDemand.map(zone => {
    const raw = zone.weight * idleCount;
    const count = Math.floor(raw);
    return {at: zone.at, count, remainder: raw - count};
  });
  let remaining = idleCount - targets.reduce((total, target) => total + target.count, 0);
  for (const target of [...targets].sort((a, b) => b.remainder - a.remainder)) {
    if (remaining-- <= 0) break;
    target.count++;
  }
  return targets.filter(target => target.count > 0);
}

function buildDispatchDemo(policy, fleetSize) {
  const cars = demoCars.slice(0, fleetSize);
  const first = matchDemoRiders(policy, cars, demoWaves[0], 0);
  const trips = new Map(first.map(pair => [pair.car.id, pair]));
  const idle = cars.filter(car => !trips.has(car.id));
  const targets = demoTargets(policy, idle.length);
  const slots = targets.flatMap(target => Array.from({length: target.count}, () => ({at: target.at})));
  const moves = bestDemoMatching(idle, slots, (car, target) => blockDistance(car.at, target.at))
    .map(({car, request}) => ({car, to: request.at, duration: blockDistance(car.at, request.at)}))
    .filter(move => move.duration > 0);
  const relocations = new Map(moves.map(move => [move.car.id, move]));
  const carAt = (car, time) => {
    const pair = trips.get(car.id);
    const move = relocations.get(car.id);
    if (pair) {
      const {request, pickup, trip, release} = pair;
      const at = roadPosition(request.at, request.dest, (time - pickup - 2) / Math.max(trip, 1));
      return {...car, at, state: time < release ? "trip" : "idle"};
    }
    if (move) {
      return {...car, at: roadPosition(car.at, move.to, time / move.duration), state: time < move.duration ? "moving" : "idle"};
    }
    return {...car, state: "idle"};
  };
  const ready = cars.map(car => carAt(car, nextWaveMinute));
  const backlog = demoWaves[0].filter(request => !first.some(pair => pair.request === request));
  const waiting = [...backlog, ...demoWaves[1]];
  const next = matchDemoRiders(policy, ready.filter(car => car.state === "idle"), waiting, nextWaveMinute);
  return {cars, first, idle, targets, moves, ready, waiting, next, carAt};
}

function setupDispatchWalkthrough() {
  const map = byId("walk-map");
  const ctx = map.getContext("2d");
  if (!ctx) return;
  const width = map.width, height = map.height;
  map.width = width * 2;
  map.height = height * 2;
  ctx.scale(2, 2);

  const steps = [
    {title: "Requests arrive", note: "Queue riders", ms: 1400},
    {title: "Match pickups", note: "Assign available cars", ms: 3000},
    {title: "Stage idle cars", note: "Move toward forecast demand", ms: 3000},
    {title: "Next wave", note: "Match again", ms: 3000},
  ];
  const starts = steps.map((_, i) => steps.slice(0, i).reduce((total, step) => total + step.ms, 0));
  const duration = starts.at(-1) + steps.at(-1).ms;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const colors = {street: "#3e526b", car: "#a7c2fc", request: "#ffb667", trip: "#c2b3ff", moving: "#75ddbd", grid: "#203147", text: "#c0cee1"};
  const point = ([column, row]) => [48 + column * 76, 43 + row * 45];
  const playButton = byId("walk-play");
  const slider = byId("walk-progress");
  const stepButtons = [];
  let policy = "lookahead_rebalance", fleet = 5, time = 0, stage = -1, animation = null;
  let demo = buildDispatchDemo(policy, fleet);

  function linePath(points, color, width, dashed = false) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dashed ? [5, 5] : []);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [i, [x, y]] of points.entries()) {
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function mapText(message, x, y, color = colors.text, size = 13, align = "left") {
    ctx.fillStyle = color;
    ctx.font = `650 ${size}px system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(message, x, y);
  }

  function drawGrid(label) {
    ctx.fillStyle = "#111b2b";
    ctx.fillRect(0, 0, width, height);
    for (let column = 0; column <= 8; column++) {
      const [x] = point([column, 0]);
      linePath([[x, 33], [x, 328]], column % 2 ? colors.grid : colors.street, 1);
    }
    for (let row = 0; row <= 6; row++) {
      const [, y] = point([0, row]);
      linePath([[39, y], [672, y]], row % 2 ? colors.grid : colors.street, 1);
    }
    for (let row = 0; row < 6; row++) {
      for (let column = 0; column < 8; column++) {
        const [x, y] = point([column, row]);
        ctx.fillStyle = (column + row) % 3 ? "#172538" : "#1a2a3d";
        ctx.fillRect(x + 7, y + 7, 62, 31);
        ctx.fillStyle = "#21324a";
        ctx.fillRect(x + 13, y + 13, 14, 19);
        ctx.fillRect(x + 33, y + 13, 29, 19);
      }
    }
    mapText("WEST", 39, 20);
    mapText("UPTOWN", 459, 20);
    mapText("MIDTOWN", 674, 126, colors.text, 12, "right");
    mapText("SOUTH", 674, 343, colors.text, 12, "right");
    mapText(label, 674, 20, colors.text, 12, "right");
  }

  function route(from, to, color, dashed = false, offset = 0) {
    if (blockDistance(from, to) === 0) return;
    const [x, y] = point(from), [tx, ty] = point(to);
    const bend = point([to[0], from[1]]);
    // Offset coincident routes a few pixels while the moving car stays on the road.
    linePath([[x, y], [x, y + offset], [bend[0], bend[1] + offset], [tx, ty]], color, 2.5, dashed);
  }

  function vehicle(car, state = "idle", offset = 0) {
    const [x, y] = point(car.at);
    const color = colors[state] ?? colors.car;
    ctx.fillStyle = color;
    ctx.strokeStyle = "#111b2b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x - 13, y - 9 + offset, 26, 18, 4);
    ctx.fill();
    ctx.stroke();
    mapText(car.id, x, y + offset, "#18263b", 12, "center");
  }

  function requestMarker(request, served) {
    const [x, y] = point(request.at);
    ctx.fillStyle = served ? "#775034" : colors.request;
    ctx.beginPath();
    ctx.moveTo(x, y - 13);
    ctx.lineTo(x + 15, y);
    ctx.lineTo(x, y + 13);
    ctx.lineTo(x - 15, y);
    ctx.closePath();
    ctx.fill();
    mapText(request.id, x, y - 19, colors.request, 12, "center");
  }

  function forecastMarker(target) {
    const [x, y] = point(target.at);
    ctx.fillStyle = "#14283a";
    ctx.strokeStyle = colors.moving;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    mapText(String(target.count), x, y, colors.moving, 12, "center");
  }

  function drawPickups(cars, requests, assignments, progress) {
    const matched = new Map();
    const served = new Set();
    assignments.forEach(({car, request}, i) => {
      const delay = policy === "greedy" ? i * 0.09 : 0;
      const travel = withinUnit((progress - delay) / (0.97 - delay));
      route(car.at, request.at, colors.request, false, i % 2 ? 5 : -5);
      matched.set(car.id, {...car, at: roadPosition(car.at, request.at, travel)});
      if (travel >= 1) served.add(request.id);
    });
    for (const request of requests) requestMarker(request, served.has(request.id));
    for (const car of cars) {
      const moving = matched.get(car.id);
      vehicle(moving ?? car, moving ? "idle" : car.state, moving && progress >= 0.97 ? 16 : 0);
    }
  }

  function drawStaging(progress) {
    const minute = nextWaveMinute * progress;
    for (const pair of demo.first) route(pair.request.at, pair.request.dest, colors.trip, false, 5);
    for (const move of demo.moves) route(move.car.at, move.to, colors.moving, true, -4);
    for (const target of demo.targets) forecastMarker(target);
    for (const request of demoWaves[0]) {
      if (!demo.first.some(pair => pair.request === request)) requestMarker(request, false);
    }
    for (const car of demo.cars) {
      const current = demo.carAt(car, minute);
      vehicle(current, current.state);
    }
  }

  function showStage(index) {
    const setup = `Three requests arrive. ${fleet} cars are idle. The labels R1 through R3 show the order the requests arrived.`;
    const match = {
      greedy: "Each request takes the closest remaining car, oldest request first.",
      batched: "Hungarian matching considers the full batch and chooses the feasible pairing with the shortest total pickup travel.",
      value_aware: "The batch score adds the future value of each drop-off. In this example, a car arriving in the East after 17:00 may face a temporary demand gap.",
      fluid_rebalance: "Value-aware matching serves the current requests. The fluid policy will then use demand shares to allocate spare cars.",
      lookahead_rebalance: "Value-aware matching serves the current requests. Lookahead will then sample where the next pickups may occur.",
    };
    const reposition = {
      fluid_rebalance: "The mint circles show target car counts based on expected demand. A transportation LP assigns the spare cars to those targets.",
      lookahead_rebalance: "The mint circles show three sampled pickups in the West. A transportation LP assigns spare cars to the sampled locations.",
    };
    const staging = !reposition[policy] ? "Idle cars stay in their current blocks as assigned cars complete their trips."
      : demo.idle.length ? reposition[policy] : "Every available car is assigned to a rider. Rebalancing needs idle cars.";
    const available = demo.ready.filter(car => car.state === "idle").length;
    const next = `Three new requests join the queue. ${available} of ${fleet} cars are ready to take a request. Trips and moves in progress keep other cars busy.`;
    const passages = [setup, match[policy], staging, next];
    setText("walk-policy", policyName(policy));
    setText("walk-stage", steps[index].title);
    setText("walk-detail", passages[index]);
    setText("walk-first", index < 1 ? "—" : `${demo.first.length} / ${demoWaves[0].length}`);
    setText("walk-moves", index < 2 ? "—" : String(demo.moves.length));
    setText("walk-next", index < 3 ? "—" : `${demo.next.length} / ${demo.waiting.length}`);
    const pickups = index === 3 ? demo.next : demo.first;
    setText("walk-travel", index === 0 ? "—" : `${pickups.reduce((sum, pair) => sum + pair.pickup, 0)} min`);
    map.setAttribute("aria-label", `${steps[index].title} on the example street grid. ${passages[index]}`);
    stepButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
  }

  function render() {
    const index = starts.findLastIndex(start => time >= start);
    const progress = withinUnit((time - starts[index]) / steps[index].ms);
    if (index !== stage) {
      stage = index;
      showStage(stage);
    }
    stepButtons[stage].style.setProperty("--phase-progress", `${progress * 100}%`);
    slider.value = Math.round(1000 * time / duration);
    slider.setAttribute("aria-valuetext", steps[stage].title);
    const motion = reducedMotion.matches ? 1 : progress;
    drawGrid(index === 3 ? "17:02 · NEXT ROUND" : "16:54 · FIRST ROUND");
    if (index === 0) drawPickups(demo.cars, demoWaves[0], [], 0);
    if (index === 1) drawPickups(demo.cars, demoWaves[0], demo.first, motion);
    if (index === 2) drawStaging(motion);
    if (index === 3) drawPickups(demo.ready, demo.waiting, demo.next, motion);
  }

  function pause() {
    if (animation !== null) cancelAnimationFrame(animation);
    animation = null;
    setText("walk-play", time >= duration ? "Replay" : "Play");
  }

  function play() {
    if (time >= duration) time = 0;
    const origin = performance.now() - time;
    setText("walk-play", "Pause");
    function tick(now) {
      time = Math.min(duration, Math.max(0, now - origin));
      render();
      if (time < duration) animation = requestAnimationFrame(tick);
      else pause();
    }
    animation = requestAnimationFrame(tick);
  }

  function chooseScene() {
    pause();
    demo = buildDispatchDemo(policy, fleet);
    time = 0;
    stage = -1;
    setText("walk-play", "Play");
    render();
  }

  function setupOptions(id, options, selected, select) {
    const host = byId(id);
    for (const [value, title] of options) {
      const button = html("button", {type: "button", textContent: title});
      button.value = value;
      button.setAttribute("aria-pressed", String(value === selected));
      button.addEventListener("click", () => {
        select(value);
        for (const option of host.children) option.setAttribute("aria-pressed", String(option === button));
        chooseScene();
      });
      host.append(button);
    }
  }

  setupOptions("walk-policies", Object.keys(policies).map(id => [id, policyName(id)]), policy, value => { policy = value; });
  setupOptions("walk-fleets", [2, 5, 8].map(size => [size, `${size} cars`]), fleet, value => { fleet = value; });
  steps.forEach((step, i) => {
    const button = html("button", {type: "button"});
    button.append(html("strong", {textContent: step.title}), html("small", {textContent: step.note}));
    button.addEventListener("click", () => {
      pause();
      time = starts[i];
      render();
      setText("walk-play", "Play");
    });
    stepButtons.push(button);
    byId("walk-steps").append(button);
  });
  slider.addEventListener("input", () => {
    time = duration * Number(slider.value) / 1000;
    pause();
    render();
  });
  playButton.addEventListener("click", () => animation === null ? play() : pause());
  byId("walk-restart").addEventListener("click", chooseScene);
  render();
}

if (typeof document !== "undefined") setupDispatchWalkthrough();
