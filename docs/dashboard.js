'use strict';

const number = new Intl.NumberFormat('en-US');
const percentage = new Intl.NumberFormat('en-US', {
  style: 'percent',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const metrics = {
  field: { description: 'Share of eligible fields that matched the answer key.', unit: 'fields correct' },
  weighted: { description: 'Name, birthday, expiration date, and height carry triple weight.', unit: 'weighted points earned' },
  record: { description: 'Share of images with every eligible field correct.', unit: 'perfect records' },
};
const groups = { field: 'Field', state: 'State', background: 'Background', preset: 'Preset' };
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

function makeElement(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function makeBar(counts) {
  const track = makeElement('span', 'track');
  const bar = makeElement('span');
  track.setAttribute('aria-hidden', 'true');
  bar.style.width = `${100 * rate(counts)}%`;
  track.append(bar);
  return track;
}

function showMetric(metric) {
  const { description, unit } = metrics[metric];
  const cards = BENCHMARK.models.map((model) => {
    const counts = model[metric];
    const card = makeElement('article', `model-card model-${model.id}`);
    card.append(
      makeElement('h3', null, `Gemma 4 ${model.label}`),
      makeElement('p', 'score', formatScore(counts)),
      makeElement('p', 'score-count', `${formatCount(counts)} ${unit}`),
      makeBar(counts),
    );
    return card;
  });
  document.getElementById('metric-description').textContent = description;
  document.getElementById('model-results').replaceChildren(...cards);
}

function spread(counts) {
  const rates = counts.map(rate);
  return Math.max(...rates) - Math.min(...rates);
}

function showBreakdown(group) {
  const entries = Object.entries(BENCHMARK.breakdown[group]);
  if (group === 'field') entries.sort(([, left], [, right]) => spread(right) - spread(left));

  const rows = entries.map(([name, results]) => {
    const row = makeElement('tr');
    const header = makeElement('th', null, labelFor(name));
    header.scope = 'row';
    row.append(header);
    for (const [index, counts] of results.entries()) {
      const cell = makeElement('td', `model-${BENCHMARK.models[index].id}`);
      cell.title = `${formatCount(counts)} fields correct`;
      cell.append(makeElement('span', 'table-score', formatScore(counts)), makeBar(counts));
      row.append(cell);
    }
    return row;
  });

  const sortText = group === 'field' ? ', sorted by the largest gap between models' : '';
  document.getElementById('breakdown-caption').textContent = `Field accuracy by ${group}${sortText}.`;
  document.getElementById('group-heading').textContent = groups[group];
  document.getElementById('breakdown-rows').replaceChildren(...rows);
}

function connectOptions(id, display) {
  const buttons = Array.from(document.getElementById(id).querySelectorAll('button'));
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const option of buttons) option.setAttribute('aria-pressed', String(option === button));
      display(button.value);
    });
  }
  display(buttons.find((button) => button.getAttribute('aria-pressed') === 'true').value);
}

connectOptions('metric-options', showMetric);
connectOptions('breakdown-options', showBreakdown);
