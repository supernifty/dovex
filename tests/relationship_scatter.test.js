const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '../static/main.js'), 'utf8');

function scatterPlots(label, rows) {
  const plots = {};
  const element = {
    each() {}, empty() {}, append() {}, html() {}, text() {},
    width() { return 800; },
    prop() { return false; },
  };
  const context = vm.createContext({
    $: selector => ({
      ...element,
      val() { return selector === '#relationship_feature' ? '0' : label; },
    }),
    numeric: { transpose() { return []; } },
    Plotly: {
      purge() {},
      newPlot(target, data, layout) {
        plots[target] = JSON.parse(JSON.stringify({ data, layout }));
      },
    },
  });
  vm.runInContext(source, context);
  Object.assign(context.g, {
    data: {
      meta: {
        header: ['Feature', 'X', 'Category', 'Numeric label', 'Other X'],
        datatype: ['numeric', 'numeric', 'categorical', 'numeric', 'numeric'],
      },
      data: rows,
    },
    excluded_cols: new Set([2, 3]),
    summary: { columns: { 0: { distinct: {} } } },
    graph_axis_style: new Set(),
    colours: ['#3366cc', '#dc3912'],
  });
  context.show_relationships();
  return plots;
}

const rows = [
  [10, 1, 'A', 100, 11],
  [20, 2, 'B', 200, 12],
  [30, 3, 'A', 300, 13],
  [40, 4, '', 400, 14],
  [50, 5, '<b>tag</b>', 500, 15],
];

test('categorical point labels produce named traces with consistent colors', () => {
  const plots = scatterPlots('2', rows);
  for (const [target, xs] of [['corr_1', [1, 2, 3, 4, 5]], ['corr_4', [11, 12, 13, 14, 15]]]) {
    const { data, layout } = plots[target];
    assert.equal(layout.showlegend, true);
    assert.deepEqual(data.map(t => t.name), ['A', 'B', '(missing)', '&lt;b&gt;tag&lt;/b&gt;']);
    assert.deepEqual(data.map(t => t.marker.color), ['#3366cc', '#dc3912', '#3366cc', '#dc3912']);
    assert.deepEqual(data.map(t => t.x), [[xs[0], xs[2]], [xs[1]], [xs[3]], [xs[4]]]);
    assert.deepEqual(data.map(t => t.y), [[10, 30], [20], [40], [50]]);
    assert.deepEqual(data.map(t => t.text), [['A', 'A'], ['B'], [''], ['&lt;b&gt;tag&lt;/b&gt;']]);
    assert.ok(data.every(t => t.type === 'scatter' && t.mode === 'markers' && t.marker.size === 8));
  }
});

test('a single categorical value still has a legend', () => {
  const { data, layout } = scatterPlots('2', [rows[0], rows[2]]).corr_1;
  assert.equal(layout.showlegend, true);
  assert.deepEqual(data.map(t => t.name), ['A']);
});

test('numeric or absent point labels retain a single unlabelled trace', () => {
  for (const [label, hover] of [['3', [100, 200, 300, 400, 500]], ['', ['', '', '', '', '']]]) {
    const { data, layout } = scatterPlots(label, rows).corr_1;
    assert.notEqual(layout.showlegend, true);
    assert.equal(data.length, 1);
    assert.equal(data[0].name, undefined);
    assert.deepEqual(data[0].x, [1, 2, 3, 4, 5]);
    assert.deepEqual(data[0].y, [10, 20, 30, 40, 50]);
    assert.deepEqual(data[0].text, hover);
    const colors = data[0].marker.color;
    assert.ok(Array.isArray(colors) ? colors.every(c => c === '#3366cc') : colors === '#3366cc');
  }
});
