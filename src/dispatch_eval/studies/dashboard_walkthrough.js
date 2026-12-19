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
const repositionMinute = 2;
const nextWaveMinute = 10;
const blockDistance = ([x, y], [otherX, otherY]) => Math.abs(x - otherX) + Math.abs(y - otherY);
const withinUnit = value => Math.min(1, Math.max(0, value));

function roadPosition(from, to, fraction) {
  const horizontal = Math.abs(to[0] - from[0]);
  const vertical = Math.abs(to[1] - from[1]);
  const travelled = blockDistance(from, to) * withinUnit(fraction);
  const xDirection = Math.sign(to[0] - from[0]);
  const yDirection = Math.sign(to[1] - from[1]);
  const corner = Math.min(horizontal, vertical, 0.18);
  // Round the intersection so heading and position are continuous through a turn.
  if (corner > 0 && Math.abs(travelled - horizontal) < corner) {
    const t = (travelled - horizontal + corner) / (2 * corner);
    return [to[0] - xDirection * corner * (1 - t) ** 2, from[1] + yDirection * corner * t ** 2];
  }
  return [
    from[0] + xDirection * Math.min(horizontal, travelled),
    from[1] + yDirection * Math.max(0, travelled - horizontal),
  ];
}

function roadPose(car, from, to, fraction, state) {
  if (blockDistance(from, to) === 0) return {...car, at: to, state};
  const t = withinUnit(fraction);
  const before = roadPosition(from, to, t - 0.004);
  const after = roadPosition(from, to, t + 0.004);
  const angle = Math.atan2((after[1] - before[1]) * 45, (after[0] - before[0]) * 76);
  return {...car, at: roadPosition(from, to, t), angle, state};
}

function ridePose(pair, time) {
  const {car, request, pickup, trip, release} = pair;
  if (time < 0) return {...car, state: "idle"};
  if (time < pickup + 2) {
    return roadPose(car, car.at, request.at, time / Math.max(pickup, 1), "pickup");
  }
  return roadPose(car, request.at, request.dest, (time - pickup - 2) / Math.max(trip, 1), time < release ? "trip" : "idle");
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
    if (pair) return ridePose(pair, time);
    if (move && time >= repositionMinute) {
      const elapsed = time - repositionMinute;
      return roadPose(car, car.at, move.to, elapsed / move.duration, elapsed < move.duration ? "moving" : "idle");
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
  const [width, height] = [map.width, map.height];
  map.width = width * 2;
  map.height = height * 2;
  ctx.scale(2, 2);

  const steps = [
    {title: "Requests arrive", note: "Riders join the queue", start: -1.5},
    {title: "Match pickups", note: "Cars drive to their riders", start: 0},
    {title: "Stage idle cars", note: "Move spare cars toward demand", start: repositionMinute},
    {title: "Next wave", note: "Dispatch the available cars", start: nextWaveMinute},
  ];
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const sprites = createDispatchSprites();
  const colors = {idle: "#a7c2fc", pickup: "#ffb667", trip: "#c2b3ff", moving: "#75ddbd", text: "#c0cee1"};
  const point = ([column, row]) => [48 + column * 76, 43 + row * 45];
  const stepButtons = [];
  let policy = "lookahead_rebalance", fleet = 5, stage = -1, finalMinute;
  let demo = buildDispatchDemo(policy, fleet);
  let upcoming = new Map();

  function linePath(points, color, width, dashed = false) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dashed ? [6, 6] : []);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (const position of points.slice(1)) ctx.lineTo(...position);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function mapText(message, x, y, color = colors.text, size = 13, align = "left") {
    ctx.fillStyle = color;
    ctx.font = `700 ${size}px system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(message, x, y);
  }

  function drawGrid() {
    ctx.fillStyle = "#1b2a3f";
    ctx.fillRect(0, 0, width, height);
    for (let row = 0; row < 6; row++) {
      for (let column = 0; column < 8; column++) {
        const [x, y] = point([column, row]);
        ctx.fillStyle = "#101c2d";
        ctx.fillRect(x + 10, y + 10, 56, 25);
        ctx.fillStyle = (column + row) % 3 ? "#263953" : "#304664";
        ctx.fillRect(x + 15, y + 14, 14, 17);
        ctx.fillRect(x + 33, y + 14, 28, 17);
      }
    }
    for (let column = 0; column <= 8; column++) {
      const [x] = point([column, 0]);
      linePath([[x, 33], [x, 328]], "#52637a88", 1, true);
    }
    for (let row = 0; row <= 6; row++) {
      const [, y] = point([0, row]);
      linePath([[39, y], [672, y]], "#52637a88", 1, true);
    }
    mapText("WEST", 39, 20);
    mapText("UPTOWN", 459, 20);
    mapText("MIDTOWN", 674, 126, colors.text, 12, "right");
    mapText("SOUTH", 674, 343, colors.text, 12, "right");
  }

  function route(from, to, color, dashed = false) {
    if (blockDistance(from, to) === 0) return;
    const positions = Array.from({length: 15}, (_, i) => point(roadPosition(from, to, i / 14)));
    linePath(positions, color, 2.5, dashed);
  }

  function forecast(target) {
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

  function drawPhase(time) {
    drawGrid();
    if (time >= repositionMinute && time < nextWaveMinute) demo.targets.forEach(forecast);

    const planned = [
      ...demo.first.map(pair => [pair, 0]),
      ...demo.next.map(pair => [pair, nextWaveMinute]),
    ];
    for (const [pair, start] of planned) {
      const local = time - start;
      if (local >= 0 && local < pair.pickup) route(pair.car.at, pair.request.at, colors.pickup);
      if (local >= pair.pickup && local < pair.release) route(pair.request.at, pair.request.dest, colors.trip);
    }
    for (const move of demo.moves) {
      if (time >= repositionMinute && time < repositionMinute + move.duration) {
        route(move.car.at, move.to, colors.moving, true);
      }
    }

    const requests = time < nextWaveMinute ? demoWaves[0] : [...demoWaves[0], ...demoWaves[1]];
    for (const [index, request] of requests.entries()) {
      if (index < 3 && time < steps[0].start + index * 0.5) continue;
      const pickup = planned.find(([pair]) => pair.request === request);
      const boardedAt = pickup ? pickup[1] + pickup[0].pickup : Infinity;
      const boarding = withinUnit((time - boardedAt) / 0.9);
      if (boarding === 1) continue;
      const [x, y] = point(request.at);
      const stride = boarding > 0 ? Math.sin(boarding * Math.PI * 5) : 0;
      sprites.passenger(ctx, x - 16 * (1 - boarding), y - 18 * (1 - boarding), colors.pickup, stride);
      if (boarding === 0) mapText(request.id, x - 16, y - 40, colors.pickup, 14, "center");
    }

    for (const car of demo.cars) {
      const next = upcoming.get(car.id);
      const current = next && time >= nextWaveMinute ? ridePose(next, time - nextWaveMinute) : demo.carAt(car, time);
      const [x, y] = point(current.at);
      sprites.car(ctx, x, y, colors[current.state], current.angle ?? 0);
      mapText(car.id, x + 18, y + 17, "#ecf4ff", 13, "center");
    }
  }

  function showStage(index) {
    const match = {
      greedy: "The oldest request gets the nearest available car. Drivers then travel to their assigned riders.",
      batched: "Hungarian matching compares the full batch and picks the feasible assignment with the shortest total pickup travel.",
      value_aware: "The batch score accounts for pickup travel and the predicted drop-off. Here, a temporary demand gap makes a late East drop-off less attractive.",
      fluid_rebalance: "Value-aware matching serves the current requests. Fluid rebalancing then uses demand shares to position spare cars.",
      lookahead_rebalance: "Value-aware matching serves the current requests. Lookahead then samples where the next pickups may occur.",
    };
    const reposition = {
      fluid_rebalance: "Mint circles show target car counts from expected demand. A transportation LP picks the lowest-cost moves.",
      lookahead_rebalance: "Mint circles show three sampled pickups in the West. A transportation LP assigns spare cars to those locations.",
    };
    const staging = !reposition[policy] ? "Idle cars stay in their current blocks as assigned cars complete trips."
      : demo.idle.length ? reposition[policy] : "All available cars are assigned to riders. Rebalancing needs spare cars.";
    const available = demo.ready.filter(car => car.state === "idle").length;
    const passages = [
      `Three requests arrive in order. ${fleet} cars are idle when the first wave begins.`,
      match[policy],
      staging,
      `Three new requests join the queue. ${available} of ${fleet} cars are free to pick up a rider. Other cars are still on trips or repositioning.`,
    ];
    setText("walk-policy", policyName(policy));
    setText("walk-stage", steps[index].title);
    setText("walk-detail", passages[index]);
    setText("walk-first", index < 1 ? "—" : `${demo.first.length} / ${demoWaves[0].length}`);
    setText("walk-moves", index < 2 ? "—" : String(demo.moves.length));
    setText("walk-next", index < 3 ? "—" : `${demo.next.length} / ${demo.waiting.length}`);
    const pickups = index === 3 ? demo.next : demo.first;
    setText("walk-travel", index === 0 ? "—" : `${pickups.reduce((sum, pair) => sum + pair.pickup, 0)} min`);
    map.setAttribute("aria-label", `${steps[index].title}. ${passages[index]}`);
    stepButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
  }

  function render(elapsed) {
    const time = steps[0].start + elapsed;
    const index = steps.findLastIndex(step => time >= step.start);
    if (index !== stage) {
      stage = index;
      showStage(stage);
    }
    const next = steps[stage + 1]?.start ?? finalMinute;
    const progress = withinUnit((time - steps[stage].start) / (next - steps[stage].start));
    stepButtons[stage].style.setProperty("--phase-progress", `${progress * 100}%`);
    byId("walk-progress").setAttribute("aria-valuetext", steps[stage].title);
    const timeOfDay = 60 * (16 * 60 + 54) + Math.floor(time * 60);
    const clock = [Math.floor(timeOfDay / 3600), Math.floor(timeOfDay / 60) % 60, timeOfDay % 60];
    setText("walk-clock", clock.map(part => String(part).padStart(2, "0")).join(":"));
    drawPhase(reducedMotion.matches ? Math.floor(time * 2) / 2 : time);
  }

  const player = makeMotionPlayer({button: byId("walk-play"), slider: byId("walk-progress"), onFrame: render, duration: 24, rate: 1.1});

  function chooseScene() {
    demo = buildDispatchDemo(policy, fleet);
    upcoming = new Map(demo.next.map(pair => [pair.car.id, pair]));
    finalMinute = nextWaveMinute + Math.max(4, ...demo.next.map(pair => pair.release)) + 0.5;
    stage = -1;
    player.reset(finalMinute - steps[0].start);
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
  for (const step of steps) {
    const button = html("button", {type: "button"});
    button.append(html("strong", {textContent: step.title}), html("small", {textContent: step.note}));
    button.addEventListener("click", () => player.seek(step.start - steps[0].start));
    stepButtons.push(button);
    byId("walk-steps").append(button);
  }
  byId("walk-restart").addEventListener("click", chooseScene);
  chooseScene();
}

if (typeof document !== "undefined") setupDispatchWalkthrough();
