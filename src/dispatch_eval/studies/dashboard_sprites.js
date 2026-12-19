function createDispatchSprites() {
  const cars = new Map();
  const people = new Map();

  function sprite(width, height, paint) {
    const canvas = document.createElement("canvas");
    canvas.width = width * 2;
    canvas.height = height * 2;
    const ctx = canvas.getContext("2d");
    ctx.scale(2, 2);
    ctx.translate(width / 2, height / 2);
    paint(ctx);
    return canvas;
  }

  function rect(ctx, color, x, y, w, h, radius = 2) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    ctx.fill();
  }

  function oval(ctx, color, x, y, wx, hy) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(x, y, wx, hy, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  function carImage(color) {
    if (!cars.has(color)) cars.set(color, sprite(46, 30, ctx => {
      oval(ctx, "#07101bb0", 0, 3, 21, 10);
      for (const x of [-13, 8]) {
        for (const y of [-11, 7]) rect(ctx, "#080f1b", x, y, 8, 4);
      }
      rect(ctx, "#0a1322", -20, -9, 40, 18, 6);
      rect(ctx, color, -19, -8, 37, 16, 5);
      rect(ctx, "#273b54", -11, -6, 21, 12, 3);
      rect(ctx, "#92bbd1", 7, -5, 4, 10, 1);
      rect(ctx, "#657e9d", -11, -5, 3, 10, 1);
      rect(ctx, color, -7, -4, 13, 8, 3);
      rect(ctx, "#fff8d0", 15, -6, 3, 3, 1);
      rect(ctx, "#fff8d0", 15, 3, 3, 3, 1);
      rect(ctx, "#fd9f89", -19, -6, 2, 3, 1);
      rect(ctx, "#fd9f89", -19, 3, 2, 3, 1);
      rect(ctx, "#ffffffb8", -3, -2, 6, 4, 1);
    }));
    return cars.get(color);
  }

  function personImage(color, stride) {
    const phase = Math.round(3 * stride);
    const key = `${color}/${phase}`;
    if (!people.has(key)) people.set(key, sprite(26, 34, ctx => {
      oval(ctx, "#07101bb0", 0, 13, 9, 3);
      rect(ctx, "#b4c6e1", -5, 4, 4, 9 + phase, 2);
      rect(ctx, "#b4c6e1", 1, 4, 4, 9 - phase, 2);
      rect(ctx, color, -9, -4, 18, 10, 4);
      oval(ctx, "#fbd6b0", 0, -8, 5, 5);
      oval(ctx, "#383851", -1, -11, 4.5, 2.5);
    }));
    return people.get(key);
  }

  function draw(ctx, image, x, y, scale, angle) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    const [width, height] = [image.width * scale / 2, image.height * scale / 2];
    ctx.drawImage(image, -width / 2, -height / 2, width, height);
    ctx.restore();
  }

  return {
    car(ctx, x, y, color, angle = 0, scale = 1) {
      draw(ctx, carImage(color), x, y, scale, angle);
    },
    passenger(ctx, x, y, color, stride = 0, scale = 1) {
      draw(ctx, personImage(color, stride), x, y, scale, 0);
    },
  };
}

function makeMotionPlayer({button, slider, onFrame, duration, rate = 1, idleLabel = "Play"}) {
  let time = 0, frame = null, previous = null;

  function render() {
    slider.value = Math.round(Number(slider.max) * time / duration);
    onFrame(time);
  }

  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    previous = null;
    button.textContent = time >= duration ? "Replay" : idleLabel;
  }

  function seek(position) {
    time = Math.max(0, Math.min(duration, position));
    pause();
    render();
  }

  function tick(now) {
    if (previous !== null) time = Math.min(duration, time + rate * Math.min((now - previous) / 1000, 0.10));
    previous = now;
    render();
    if (time < duration) frame = requestAnimationFrame(tick);
    else pause();
  }

  button.addEventListener("click", () => {
    if (frame !== null) {
      pause();
      return;
    }
    if (time >= duration) time = 0;
    button.textContent = "Pause";
    frame = requestAnimationFrame(tick);
  });
  slider.addEventListener("input", () => seek(duration * Number(slider.value) / Number(slider.max)));
  return {
    seek,
    reset(newDuration = duration) {
      duration = newDuration;
      seek(0);
    },
  };
}
