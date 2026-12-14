'use strict';

const sizeSeries = [
  { family: 'gemma', label: 'Google · Gemma 4', color: '#244d75', dash: [] },
  { family: 'qwen', label: 'Alibaba · Qwen 3.5', color: '#944a21', dash: [6, 4] },
].map((series) => ({
  ...series,
  models: BENCHMARK.models
    .filter((model) => model.family === series.family)
    .sort((left, right) => left.parameters - right.parameters),
}));

function drawSizeChart(context, series) {
  const { canvas } = context;
  const { width, height } = canvas.getBoundingClientRect();
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

  const models = series.flatMap((entry) => entry.models);
  const sizes = models.map((model) => model.parameters);
  const minSize = Math.log2(Math.min(...sizes) / 1.25);
  const maxSize = Math.log2(Math.max(...sizes) * 1.25);
  const minAccuracy = Math.min(90, Math.floor(Math.min(...models.map((model) => rate(model.field))) * 10) * 10);
  const plot = { left: 45, right: width - 16, top: 33, bottom: height - 54 };
  const x = (size) => plot.left + (plot.right - plot.left) * (Math.log2(size) - minSize) / (maxSize - minSize);
  const y = (accuracy) => plot.bottom - (plot.bottom - plot.top) * (accuracy - minAccuracy) / (100 - minAccuracy);

  const style = getComputedStyle(canvas);
  context.font = `12px ${style.fontFamily}`;
  context.fillStyle = style.getPropertyValue('--muted').trim();
  context.strokeStyle = style.getPropertyValue('--rule').trim();
  context.textBaseline = 'middle';
  context.textAlign = 'left';
  context.fillText('Field accuracy', plot.left, 14);
  context.beginPath();
  context.textAlign = 'right';
  for (let accuracy = minAccuracy; accuracy <= 100; accuracy += 10) {
    const position = y(accuracy);
    context.moveTo(plot.left, position);
    context.lineTo(plot.right, position);
    context.fillText(`${accuracy}%`, plot.left - 8, position);
  }
  context.textAlign = 'center';
  for (let power = Math.ceil(minSize); power <= maxSize; power += 1) {
    const size = 2 ** power;
    const position = x(size);
    context.moveTo(position, plot.top);
    context.lineTo(position, plot.bottom);
    context.fillText(number.format(size), position, plot.bottom + 16);
  }
  context.stroke();
  context.fillText('Total parameters (billions)', (plot.left + plot.right) / 2, height - 13);

  for (const { family, color, dash, models: familyModels } of series) {
    const points = familyModels.map((model) => ({
      x: x(model.parameters),
      y: y(rate(model.field) * 100),
      label: model.shortLabel ?? model.label,
    }));
    context.beginPath();
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.setLineDash(dash);
    for (const point of points) context.lineTo(point.x, point.y);
    context.stroke();

    context.fillStyle = color;
    for (const point of points) {
      context.beginPath();
      context.arc(point.x, point.y, 3.5, 0, Math.PI * 2);
      context.fill();
      const nearRightEdge = point.x + context.measureText(point.label).width + 9 > plot.right;
      const labelOnLeft = family === 'gemma' || nearRightEdge;
      context.textAlign = labelOnLeft ? 'right' : 'left';
      const labelX = point.x + (labelOnLeft ? -9 : 9);
      context.fillText(point.label, nearRightEdge ? point.x : labelX, point.y + (labelOnLeft ? -11 : 11));
    }
  }
}

const sizeCanvas = document.getElementById('size-chart');
const sizeContext = sizeCanvas.getContext('2d');
if (sizeContext) {
  const models = sizeSeries.flatMap((entry) => entry.models);
  const values = models.map((model) => `${model.label}, ${number.format(model.parameters)} billion parameters, ${formatScore(model.field)}`);
  sizeCanvas.setAttribute('aria-label', `Field accuracy by model size. ${values.join('. ')}.`);

  const legend = document.getElementById('size-legend');
  for (const { label, color, dash } of sizeSeries) {
    const item = document.createElement('li');
    item.textContent = label;
    item.style.setProperty('--series-color', color);
    if (dash.length) item.classList.add('dashed');
    legend.append(item);
  }

  document.getElementById('size-figure').hidden = false;
  const sizeObserver = new ResizeObserver(() => drawSizeChart(sizeContext, sizeSeries));
  sizeObserver.observe(sizeCanvas);
}
