function setupProblemExplainer() {
  const canvas = byId("problem-scene");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const [width, height] = [canvas.width, canvas.height];
  canvas.width = width * 2;
  canvas.height = height * 2;
  ctx.scale(2, 2);

  const sprites = createDispatchSprites();
  const motionPreference = matchMedia("(prefers-reduced-motion: reduce)");
  const ink = "#ecf3ff", muted = "#aabfdc", amber = "#ffb667", mint = "#7fe1c1", blue = "#a7c2fc";
  const {trips, zones} = DATA.eda.summary;
  const median = DATA.validation.quantiles.find(row => row.quantile === 0.5);
  const shortage = DATA.studies.shortage;
  const baseline = shortage?.policies?.find(row => row.policy === "greedy");
  const lookahead = shortage?.policies?.find(row => row.policy === "lookahead_rebalance");
  const chapters = [
    {
      label: "The mismatch", title: "Why riders wait", duration: 5,
      detail: "Requests can surge in one part of Manhattan while idle cars are scattered elsewhere. The time it takes a driver to cross town becomes part of the rider’s wait.",
      draw: drawMismatch,
    },
    {
      label: "The decision", title: "Match now. Move ahead.", duration: 6,
      detail: "Dispatch matches cars to riders who are already waiting. Rebalancing moves spare cars toward forecast demand before the next request arrives.",
      draw: drawDecision,
    },
    {
      label: "The study", title: "A model built from real trips", duration: 6,
      detail: `The simulator learned from Manhattan Uber trips recorded by NYC TLC. On held-out days, median wait was ${seconds(median?.held_out_wait)} observed and ${seconds(median?.simulated_wait, 1)} simulated. Five policies were compared across resampled demand.`,
      draw: drawStudy,
    },
    {
      label: "The result", title: "Scarce drivers make positioning matter", duration: 6,
      detail: shortage && baseline && lookahead
        ? `In the simulated shortage with ${fmt(shortage.fleet_size)} cars, lookahead cut average wait from ${seconds(baseline.mean_wait_seconds)} to ${seconds(lookahead.mean_wait_seconds)}. Gains were smaller with larger fleets.`
        : "The benchmark compares wait, rider service and fleet requirements across dispatch policies at the same fleet size.",
      draw: drawResult,
    },
  ];
  const starts = chapters.map((_, i) => chapters.slice(0, i).reduce((sum, chapter) => sum + chapter.duration, 0));
  const duration = starts.at(-1) + chapters.at(-1).duration;
  const buttons = [];
  let active = -1;

  function ease(t) {
    return 1 - (1 - withinUnit(t)) ** 3;
  }

  function title(message, x, y, size = 30, color = ink, alignment = "left") {
    ctx.font = `750 ${size}px system-ui, sans-serif`;
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.textAlign = alignment;
    ctx.fillText(message, x, y);
  }

  function panel(x, y, w, h, fill) {
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 12);
    ctx.fill();
  }

  function line(points, color, dashed = false, thickness = 2) {
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.setLineDash(dashed ? [7, 6] : []);
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (const point of points.slice(1)) ctx.lineTo(...point);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function ring(x, y, radius, color, opacity) {
    ctx.save();
    ctx.globalAlpha *= opacity;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function drawMismatch(p) {
    title("Demand shifts across town", 25, 31);
    panel(25, 62, 610, 196, "#14233a");
    for (let x = 54; x < 626; x += 60) line([[x, 78], [x, 239]], "#273c56");
    for (let y = 94; y < 245; y += 40) line([[42, y], [616, y]], "#273c56");
    line([[125, 134], [295, 134], [295, 174], [500, 174]], "#7389a7", true);
    for (const [i, x] of [105, 160, 215].entries()) {
      sprites.car(ctx, x + 13 * ease(p * 2), i % 2 ? 189 : 134, blue, 0, 1.22);
    }
    for (const [i, x] of [454, 495, 545, 585].entries()) {
      const reveal = ease((p - i * 0.12) * 5);
      if (reveal === 0) continue;
      ring(x, 162, 11 + 15 * ((p * 2 + i / 4) % 1), amber, reveal * 0.55);
      sprites.passenger(ctx, x, 166, amber, 0, reveal * 1.15);
    }
    title("IDLE CARS", 37, 282, 15, muted);
    title("RIDE REQUESTS", 624, 282, 15, amber, "right");
  }

  function drawDecision(p) {
    title("The same streets. Two decisions.", 25, 31);
    const cases = [
      {x: 25, label: "REACT AFTER A REQUEST", when: 0.45, color: amber},
      {x: 335, label: "MOVE TOWARD FORECAST DEMAND", when: 0.10, color: mint},
    ];
    for (const comparison of cases) {
      const {x, label, when, color} = comparison;
      panel(x, 63, 300, 210, "#17263d");
      title(label, x + 15, 86, 13, color);
      line([[x + 24, 177], [x + 275, 177]], "#2b4564", false, 35);
      line([[x + 24, 177], [x + 275, 177]], "#8196b1", true);
      const travel = ease((p - when) * 2);
      if (when < 0.2 && p < 0.45) ring(x + 246, 153, 18, mint, 0.9);
      if (p >= 0.45) sprites.passenger(ctx, x + 246, 148, amber);
      sprites.car(ctx, x + 55 + 182 * travel, 177, color, 0, 1.25);
      title(when > 0.2 ? "Assign when the request arrives" : "Staging starts before the request", x + 15, 248, 13, muted);
    }
  }

  function drawStudy(p) {
    title("From trip records to a simulator", 25, 31);
    const stats = [
      [25, "NYC TLC TRIPS", Number.isFinite(trips) ? fmt(Math.round(trips * ease(p * 2))) : "NYC TLC", amber],
      [336, "MANHATTAN TAXI ZONES", Number.isFinite(zones) ? fmt(Math.round(zones * ease((p - 0.13) * 2))) : "NYC", mint],
    ];
    for (const [x, label, value, color] of stats) {
      panel(x, 66, 300, 98, "#192b44");
      title(label, x + 14, 89, 13, muted);
      title(value, x + 14, 130, 37, color);
    }
    panel(25, 180, 611, 101, "#192b44");
    title("HELD-OUT MEDIAN WAIT", 39, 203, 13, muted);
    if (median) {
      title(`${seconds(median.held_out_wait)} observed`, 39, 242, 24);
      title(`${seconds(median.simulated_wait, 1)} simulated`, 622, 242, 24, mint, "right");
    }
  }

  function drawResult(p) {
    title("Average rider wait at the same fleet size", 25, 31, 27);
    if (!shortage || !baseline || !lookahead) {
      title("Compare the policies in the Dashboard.", 25, 120, 22, muted);
      return;
    }
    title(`SIMULATED SHORTAGE  /  ${fmt(shortage.fleet_size)} CARS`, 25, 66, 13, muted);
    for (const [i, [label, wait, color]] of [
      ["Greedy", baseline.mean_wait_seconds, blue],
      ["Lookahead", lookahead.mean_wait_seconds, mint],
    ].entries()) {
      const y = 102 + i * 68;
      const share = ease((p - i * 0.11) * 2);
      title(label, 25, y, 16);
      panel(25, y + 13, Math.max(1, share * 507 * wait / baseline.mean_wait_seconds), 24, color);
      title(seconds(wait), 622, y + 26, 22, color, "right");
    }
    panel(25, 248, 610, 43, "#1c3446");
    title(`${pct(lookahead.gain_vs_reference_pct)} shorter waits in this scenario`, 40, 270, 18, mint);
  }

  function render(time) {
    const index = starts.findLastIndex(start => start <= time);
    const chapter = chapters[index];
    const p = withinUnit((time - starts[index]) / chapter.duration);
    const visual = motionPreference.matches ? 1 : p;
    if (active !== index) {
      active = index;
      setText("problem-chapter", chapter.title);
      setText("problem-detail", chapter.detail);
      canvas.setAttribute("aria-label", `${chapter.title}. ${chapter.detail}`);
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
      if (!motionPreference.matches) {
        byId("problem-chapter").animate([
          {opacity: 0.65, transform: "translateY(4px)"},
          {opacity: 1, transform: "translateY(0)"},
        ], {duration: 260, easing: "ease-out"});
      }
    }
    buttons[index].style.setProperty("--chapter-progress", `${p * 100}%`);
    byId("problem-progress").setAttribute("aria-valuetext", chapter.label);
    setText("problem-time", `0:${String(Math.floor(time)).padStart(2, "0")}`);
    ctx.fillStyle = "#101a2c";
    ctx.fillRect(0, 0, width, height);
    ctx.save();
    ctx.globalAlpha = 0.72 + 0.28 * ease(visual * 7);
    ctx.translate(10 * (1 - ease(visual * 7)), 0);
    chapter.draw(visual);
    ctx.restore();
  }

  const player = makeMotionPlayer({button: byId("problem-play"), slider: byId("problem-progress"), onFrame: render, duration, idleLabel: "Play explainer"});
  chapters.forEach(({label}, i) => {
    const button = html("button", {type: "button", textContent: label});
    button.addEventListener("click", () => player.seek(starts[i] + 0.72 * chapters[i].duration));
    buttons.push(button);
    byId("problem-chapters").append(button);
  });
  // Show the complete opening illustration before the viewer starts playback.
  player.seek(1.8);
}

setupProblemExplainer();
