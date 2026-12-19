function setupDispatchWalkthrough() {
  // This teaching scenario uses one minute per block. The study uses fitted zone travel times.
  const cars = {A: [3, 3], B: [6, 3], C: [8, 6], D: [7, 6], E: [8, 5]};
  const riders = {R1: [4, 3], R2: [2, 3]};
  const oldestFirst = [["A", "R1"], ["B", "R2"]];
  const shortestBatch = [["B", "R1"], ["A", "R2"]];
  const dropoff = [6, 1];
  const fluidTargets = [["C", [6, 1]], ["D", [5, 2]], ["E", [5, 1]]];
  const sampledTargets = [["C", [1, 2]], ["D", [2, 1]], ["E", [1, 1]]];
  const minutes = (from, to) => Math.abs(from[0] - to[0]) + Math.abs(from[1] - to[1]);
  const waitTotal = pairs => pairs.reduce((sum, [car, rider]) => sum + minutes(cars[car], riders[rider]), 0);
  const pickupResult = pairs => ["Total pickup travel", `${waitTotal(pairs)} min`];
  const waiting = {
    title: "Two pickups are waiting",
    detail: "R1 arrived first. A and B are nearby, while C, D and E are idle in the south.",
  };
  const matching = {
    title: "Match the waiting riders",
    detail: "Value-aware matching serves R1 and R2. The other three cars are still idle.",
    matches: oldestFirst,
  };
  const examples = {
    greedy: [
      waiting,
      {
        title: "Send the nearest car to R1",
        detail: "R1 arrived first, so it gets car A. A can reach R1 in 1 minute.",
        matches: oldestFirst.slice(0, 1),
      },
      {
        title: "Match the next request",
        detail: "Car B is the closest remaining car for R2. Its pickup takes 4 minutes.",
        matches: oldestFirst,
        result: pickupResult(oldestFirst),
      },
    ],
    batched: [
      waiting,
      {
        title: "Score both pickups as a batch",
        detail: "The 4-minute pickup limit leaves cars A and B eligible. The matcher compares all feasible pairings.",
        candidates: true,
      },
      {
        title: "Minimize total pickup travel",
        detail: "Send B to R1 and A to R2. A slightly longer first pickup makes the two pickups faster overall.",
        matches: shortestBatch,
        result: pickupResult(shortestBatch),
      },
    ],
    value_aware: [
      waiting,
      {
        title: "Account for where each trip ends",
        detail: "Car B would drop R1 off at 17:00, a minute after A. The later arrival adds 4 minutes of modeled future cost.",
        candidates: true,
        destination: "16:59 or 17:00",
      },
      {
        title: "Minimize pickup and future cost",
        detail: "Send A to R1 for the earlier drop-off. This pairing’s score is 5 minutes versus 7 for pickup-only matching.",
        matches: oldestFirst,
        destination: "16:59",
        result: ["Pickup + future cost", "5 min"],
      },
    ],
    fluid_rebalance: [
      waiting,
      matching,
      {
        title: "Move idle cars toward expected demand",
        detail: "Target two cars Uptown and one in Midtown based on current demand shares. A transportation LP picks the lowest-cost moves.",
        matches: oldestFirst,
        moves: fluidTargets,
        result: ["Target split", "2 Uptown · 1 Midtown"],
      },
    ],
    lookahead_rebalance: [
      waiting,
      matching,
      {
        title: "Stage cars for likely near-term pickups",
        detail: "One sample of upcoming demand puts all three pickups in the West. A transportation LP routes the idle cars there before those requests arrive.",
        matches: oldestFirst,
        moves: sampledTargets,
        result: ["Sampled demand", "3 pickups in the West"],
      },
    ],
  };

  const map = byId("walk-map");
  const ctx = map.getContext("2d");
  if (!ctx) return;
  const width = map.width, height = map.height;
  map.width = width * 2;
  map.height = height * 2;
  ctx.scale(2, 2);

  const ink = {street: "#314257", grid: "#203147", text: "#94a8c1", car: "#a7c2fc", rider: "#ffb667", forecast: "#75ddbd"};
  const place = ([column, row]) => [47 + column * 75, 39 + row * 45];

  function path(points, color, thickness, pattern = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.setLineDash(pattern);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    points.forEach(([x, y], i) => i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function textAt(message, x, y, color, size = 13, align = "left") {
    ctx.fillStyle = color;
    ctx.font = `600 ${size}px system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(message, x, y);
  }

  function streets() {
    ctx.fillStyle = "#111b2b";
    ctx.fillRect(0, 0, width, height);
    for (let column = 0; column <= 8; column++) {
      const [x] = place([column, 0]);
      path([[x, 29], [x, 327]], column % 2 === 0 ? ink.street : ink.grid, 1);
    }
    for (let row = 0; row <= 6; row++) {
      const [, y] = place([0, row]);
      path([[35, y], [666, y]], row % 2 === 0 ? ink.street : ink.grid, 1);
    }
    for (let column = 0; column < 8; column++) {
      for (let row = 0; row < 6; row++) {
        const [x, y] = place([column, row]);
        ctx.fillStyle = (column + row) % 3 === 0 ? "#1a2a3d" : "#172538";
        ctx.fillRect(x + 6, y + 6, 63, 33);
        ctx.fillStyle = "#203147";
        ctx.fillRect(x + 12, y + 12, 15, 20);
        ctx.fillRect(x + 31, y + 12, 29, 20);
      }
    }
    textAt("WEST", 37, 18, ink.text);
    textAt("UPTOWN", 460, 18, ink.text);
    textAt("16:54", 665, 18, "#d2deec", 13, "right");
    textAt("MIDTOWN", 665, 123, ink.text, 12, "right");
    textAt("SOUTH", 665, 341, ink.text, 12, "right");
  }

  function arrow(start, end, color) {
    const angle = Math.atan2(end[1] - start[1], end[0] - start[0]);
    const x = start[0] + 0.68 * (end[0] - start[0]);
    const y = start[1] + 0.68 * (end[1] - start[1]);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (const side of [-1, 1]) {
      ctx.lineTo(x - 10 * Math.cos(angle + side * 0.47), y - 10 * Math.sin(angle + side * 0.47));
    }
    ctx.closePath();
    ctx.fill();
  }

  function route(from, to, lift, color, pattern = []) {
    const [x, y] = place(from), [endX, endY] = place(to);
    const bend = y + lift;
    path([[x, y], [x, bend], [endX, bend], [endX, endY]], color, 2.5, pattern);
    arrow([x, bend], [endX, bend], color);
  }

  function carMarker(id, position) {
    const [x, y] = place(position);
    ctx.fillStyle = ink.car;
    ctx.beginPath();
    ctx.roundRect(x - 13, y - 10, 26, 20, 4);
    ctx.fill();
    textAt(id, x, y, "#17243a", 13, "center");
  }

  function riderMarker(id, position) {
    const [x, y] = place(position);
    ctx.fillStyle = ink.rider;
    ctx.beginPath();
    ctx.moveTo(x, y - 13);
    ctx.lineTo(x + 15, y);
    ctx.lineTo(x, y + 13);
    ctx.lineTo(x - 15, y);
    ctx.closePath();
    ctx.fill();
    textAt(id, x, y, "#2d1e16", 10, "center");
  }

  function destinationMarker(position, caption, color) {
    const [x, y] = place(position);
    ctx.fillStyle = "#142133";
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (caption) textAt(caption, x + 13, y, color, 12);
  }

  function drawScene(frame) {
    streets();
    if (frame.candidates) {
      for (const [index, [car, rider]] of [...oldestFirst, ...shortestBatch].entries()) {
        route(cars[car], riders[rider], [-17, 19, -27, 30][index], "#7e8fa7", [3, 5]);
      }
    }
    if (frame.destination) {
      route(riders.R1, dropoff, -53, "#bcb1f2", [4, 4]);
      destinationMarker(dropoff, frame.destination, "#d5c9ff");
    }
    for (const [index, [car, rider]] of (frame.matches ?? []).entries()) {
      route(cars[car], riders[rider], index === 0 ? -17 : 19, ink.rider);
    }
    for (const [index, [car, target]] of (frame.moves ?? []).entries()) {
      route(cars[car], target, -21 - index * 12, ink.forecast, [5, 5]);
      destinationMarker(target, car, ink.forecast);
    }
    for (const [id, position] of Object.entries(cars)) carMarker(id, position);
    for (const [id, position] of Object.entries(riders)) riderMarker(id, position);
  }

  let policy = "lookahead_rebalance";
  let step = 2;
  let timer = null;
  const stepLabels = ["Setup", "Evaluate", "Decision"];
  const policyButtons = byId("walk-policies");
  const stepButtons = byId("walk-steps");
  const playButton = byId("walk-play");

  function render() {
    const frame = examples[policy][step];
    drawScene(frame);
    setText("walk-policy", policyName(policy));
    setText("walk-stage", frame.title);
    setText("walk-detail", frame.detail);
    byId("walk-result").hidden = !frame.result;
    setText("walk-result-label", frame.result?.[0] ?? "");
    setText("walk-result-value", frame.result?.[1] ?? "");
    const pickups = frame.matches?.map(([car, rider]) => `${car} to ${rider}`).join(", ");
    map.setAttribute("aria-label", pickups ? `Illustrative dispatch map. Pickups ${pickups}. ${frame.detail}` : frame.detail);
    for (const button of policyButtons.children) {
      button.setAttribute("aria-pressed", String(button.dataset.policy === policy));
    }
    for (const button of stepButtons.children) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.step) === step));
    }
    setText("walk-play", timer !== null ? "Pause" : step === 2 ? "Replay walkthrough" : "Play walkthrough");
  }

  function stop() {
    clearInterval(timer);
    timer = null;
  }

  for (const id of Object.keys(examples)) {
    const button = html("button", {type: "button", textContent: policyName(id)});
    button.dataset.policy = id;
    button.addEventListener("click", () => {
      stop();
      policy = id;
      step = 2;
      render();
    });
    policyButtons.append(button);
  }
  stepLabels.forEach((name, index) => {
    const button = html("button", {type: "button", textContent: name});
    button.dataset.step = index;
    button.addEventListener("click", () => {
      stop();
      step = index;
      render();
    });
    stepButtons.append(button);
  });
  playButton.addEventListener("click", () => {
    if (timer !== null) stop();
    else {
      if (step === 2) step = 0;
      timer = setInterval(() => {
        step++;
        if (step === 2) stop();
        render();
      }, 2500);
    }
    render();
  });
  render();
}

setupDispatchWalkthrough();
