'use strict';

const number = new Intl.NumberFormat('en-US');
const percentage = new Intl.NumberFormat('en-US', {
  style: 'percent',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const metrics = ['field', 'weighted', 'record'];
const tableModels = BENCHMARK.models
  .map((model, dataIndex) => ({ model, dataIndex }))
  .sort((left, right) => left.model.family.localeCompare(right.model.family));
const modelLabels = new Map(BENCHMARK.models.map(({ id, label }) => [id, label]));
const customLabels = {
  birthday: 'Date of birth',
  expire_date: 'Expiration date',
  washington_dc: 'Washington, DC',
  marblecounter: 'Marble counter',
  redfabric: 'Red fabric',
  woodslab: 'Wood slab',
  woodtable: 'Wood table',
  rotate_ccw: 'Rotate counterclockwise',
  rotate_cw: 'Rotate clockwise',
};

function labelFor(key) {
  return customLabels[key] ?? key.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function rate([correct, total]) {
  return total > 0 ? correct / total : 0;
}

function formatScore(counts) {
  return counts[1] > 0 ? percentage.format(rate(counts)) : '—';
}

function formatCount([correct, total]) {
  return `${number.format(correct)} / ${number.format(total)}`;
}

function rowWithHeading(label) {
  const row = document.createElement('tr');
  const heading = document.createElement('th');
  heading.scope = 'row';
  heading.textContent = label;
  row.append(heading);
  return row;
}

function showResults(runs, target) {
  const rows = runs.map((run, index) => {
    const row = rowWithHeading(run.label ?? modelLabels.get(run.id));
    if (index > 0 && run.family !== runs[index - 1].family) {
      row.classList.add('family-start');
    }
    for (const metric of metrics) {
      const counts = run[metric];
      const cell = row.insertCell();
      const detail = document.createElement('span');
      detail.className = 'score-count';
      detail.textContent = formatCount(counts);
      cell.textContent = formatScore(counts);
      cell.append(detail);
    }
    return row;
  });
  document.getElementById(target).replaceChildren(...rows);
}

function spread(counts) {
  const rates = counts.map(rate);
  return Math.max(...rates) - Math.min(...rates);
}

function addModelHeadings() {
  const row = document.getElementById('breakdown-heading');
  for (const { model } of tableModels) {
    const heading = document.createElement('th');
    heading.scope = 'col';
    heading.textContent = model.shortLabel ?? model.label;
    row.append(heading);
  }
}

function showBreakdown(group) {
  const entries = Object.entries(BENCHMARK.breakdown[group]);
  if (group === 'field') entries.sort(([, left], [, right]) => spread(right) - spread(left));

  const rows = entries.map(([name, results]) => {
    const row = rowWithHeading(labelFor(name));
    for (const { dataIndex } of tableModels) {
      const counts = results[dataIndex];
      const cell = row.insertCell();
      cell.title = `${formatCount(counts)} fields correct`;
      cell.textContent = formatScore(counts);
    }
    return row;
  });

  const sortText = group === 'field' ? ', sorted by the largest gap between models' : '';
  document.getElementById('breakdown-caption').textContent = `Field accuracy by ${group}${sortText}.`;
  document.getElementById('group-heading').textContent = labelFor(group);
  document.getElementById('breakdown-rows').replaceChildren(...rows);
}

const groupPicker = document.getElementById('breakdown-group');
groupPicker.addEventListener('change', () => showBreakdown(groupPicker.value));
showResults(BENCHMARK.ocrComparison, 'ocr-results');
showResults(tableModels.map(({ model }) => model), 'model-results');
const fullImageGemma = BENCHMARK.models.find(({ id }) => id === 'twelveb');
showResults([
  { ...fullImageGemma, label: 'Gemma 4 12B MLX · Full image' },
  BENCHMARK.cardCropV0,
  BENCHMARK.cardCropV1,
], 'crop-results');
addModelHeadings();
showBreakdown(groupPicker.value);

const sampleDialog = document.getElementById('sample-dialog');
if (typeof sampleDialog.showModal === 'function') {
  const sampleLink = document.getElementById('sample-link');
  sampleLink.setAttribute('aria-haspopup', 'dialog');
  sampleLink.addEventListener('click', (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    sampleDialog.showModal();
  });
}
