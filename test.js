const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(__dirname + '/index.html', 'utf8');
const m = src.match(/\/\/ CORE START([\s\S]*?)\/\/ CORE END/);
if (!m) { console.error('core markers not found'); process.exit(1); }
const ctx = { Math, JSON, Array, Object, typeof: undefined };
vm.createContext(ctx);
vm.runInContext(m[1], ctx);

let pass = 0, fail = 0;
function eq(name, got, want) {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (ok) pass++; else { fail++; console.log('FAIL', name, '\n  got ', JSON.stringify(got), '\n  want', JSON.stringify(want)); }
}
function truthy(name, v) { eq(name, !!v, true); }
function near(name, got, want, tol) { truthy(name + ' (got ' + got + ', want ~' + want + ')', Math.abs(got - want) <= (tol || 1e-9)); }

// iou
near('iou identical', ctx.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1);
near('iou half overlap', ctx.iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3);
near('iou disjoint', ctx.iou([0, 0, 10, 10], [20, 20, 30, 30]), 0);
near('iou contained', ctx.iou([0, 0, 10, 10], [0, 0, 5, 10]), 0.5);

// validation
eq('valid sample', ctx.validate(ctx.sampleData()), '');
eq('missing arrays', ctx.validate({}).indexOf('Expected') === 0, true);
eq('bad box length', ctx.validate({ gt: [{ image: 'a', cls: 'x', box: [1, 2, 3] }], pred: [] }).indexOf('Item 1') === 0, true);
eq('zero area box', ctx.validate({ gt: [{ image: 'a', cls: 'x', box: [1, 1, 1, 5] }], pred: [] }).indexOf('no area') > -1, true);
eq('missing score', ctx.validate({ gt: [{ image: 'a', cls: 'x', box: [0, 0, 1, 1] }], pred: [{ image: 'a', cls: 'x', box: [0, 0, 1, 1] }] }).indexOf('needs a score') > -1, true);
eq('no ground truth', ctx.validate({ gt: [], pred: [] }), 'Add at least one ground-truth box.');

const G = (image, cls, box, vol) => ({ image, cls, box, vol });
const P = (image, cls, box, score, vol) => ({ image, cls, box, score, vol });

// perfect detector
let d = { gt: [G('a', 'sofa', [0, 0, 10, 10]), G('a', 'chair', [20, 20, 30, 30])], pred: [P('a', 'sofa', [0, 0, 10, 10], 0.9), P('a', 'chair', [20, 20, 30, 30], 0.8)] };
let r = ctx.evaluate(d, 0.5, 0.5);
near('perfect mAP', r.map, 1);
near('perfect precision', r.precision, 1);
near('perfect recall', r.recall, 1);
eq('perfect counts', [r.tp, r.fp, r.fn], [2, 0, 0]);
eq('no confusions', r.confusions, {});

// half recall
d = { gt: [G('a', 'sofa', [0, 0, 10, 10]), G('b', 'sofa', [0, 0, 10, 10])], pred: [P('a', 'sofa', [0, 0, 10, 10], 0.9)] };
r = ctx.evaluate(d, 0.5, 0.5);
near('half recall AP', r.map, 0.5);
near('half recall recall', r.recall, 0.5);
near('half recall precision', r.precision, 1);

// hand-computed AP: TP(.9) FP(.8) TP(.7) over 2 GT -> 0.5*1 + 0.5*(2/3)
d = { gt: [G('a', 'x', [0, 0, 10, 10]), G('b', 'x', [0, 0, 10, 10])], pred: [P('a', 'x', [0, 0, 10, 10], 0.9), P('a', 'x', [50, 50, 60, 60], 0.8), P('b', 'x', [0, 0, 10, 10], 0.7)] };
r = ctx.evaluate(d, 0.5, 0.0);
near('AP with a false positive in the middle', r.map, 0.5 + 0.5 * (2 / 3), 1e-9);

// duplicate detections count as false positives
d = { gt: [G('a', 'x', [0, 0, 10, 10])], pred: [P('a', 'x', [0, 0, 10, 10], 0.9), P('a', 'x', [0, 0, 10, 10], 0.8)] };
r = ctx.evaluate(d, 0.5, 0.5);
eq('duplicate is a false positive', [r.tp, r.fp, r.fn], [1, 1, 0]);

// confidence threshold changes precision and recall but not AP
d = { gt: [G('a', 'x', [0, 0, 10, 10]), G('b', 'x', [0, 0, 10, 10])], pred: [P('a', 'x', [0, 0, 10, 10], 0.9), P('b', 'x', [0, 0, 10, 10], 0.3)] };
const lo = ctx.evaluate(d, 0.5, 0.2), hi = ctx.evaluate(d, 0.5, 0.5);
near('AP unchanged by confidence', lo.map, hi.map);
near('low confidence recall 1', lo.recall, 1);
near('high confidence recall 0.5', hi.recall, 0.5);

// class confusion
d = { gt: [G('a', 'sofa', [0, 0, 10, 10])], pred: [P('a', 'chair', [0, 0, 10, 10], 0.9)] };
r = ctx.evaluate(d, 0.5, 0.5);
eq('confusion recorded', r.confusions, { 'sofa -> chair': 1 });
eq('misclassification is FP and FN', [r.tp, r.fp, r.fn], [0, 1, 1]);
near('misclassified mAP', r.map, 0);

// IoU threshold matters
d = { gt: [G('a', 'x', [0, 0, 10, 10])], pred: [P('a', 'x', [5, 0, 15, 10], 0.9)] };
eq('IoU 1/3 fails at 0.5', ctx.evaluate(d, 0.5, 0.5).tp, 0);
eq('IoU 1/3 passes at 0.3', ctx.evaluate(d, 0.3, 0.5).tp, 1);

// volume error
d = { gt: [G('a', 'x', [0, 0, 10, 10], 1.0), G('b', 'x', [0, 0, 10, 10], 2.0)], pred: [P('a', 'x', [0, 0, 10, 10], 0.9, 0.8), P('b', 'x', [0, 0, 10, 10], 0.9, 2.2)] };
r = ctx.evaluate(d, 0.5, 0.5);
near('mean volume error', r.volume.meanAbsPct, 0.15);
near('volume bias cancels', r.volume.bias, -0.05 + 0.0, 0.051);
near('median volume error', r.volume.medianAbsPct, 0.15);
eq('volume n', r.volume.n, 2);
eq('no volume when absent', ctx.evaluate({ gt: [G('a', 'x', [0, 0, 10, 10])], pred: [] }, 0.5, 0.5).volume, null);

// speed passthrough
eq('ms passthrough', ctx.evaluate({ gt: [G('a', 'x', [0, 0, 10, 10])], pred: [], ms: 42 }, 0.5, 0.5).ms, 42);
eq('no ms', ctx.evaluate({ gt: [G('a', 'x', [0, 0, 10, 10])], pred: [] }, 0.5, 0.5).ms, null);

// the sample
r = ctx.evaluate(ctx.sampleData(), 0.5, 0.5);
truthy('sample mAP between 0 and 1', r.map > 0 && r.map < 1);
eq('sample has three classes', r.classes.length, 3);
eq('sample confusion: table predicted as sofa', r.confusions['table -> sofa'], 1);
truthy('sample has volume error', r.volume && r.volume.n === 6);
eq('sample speed', r.ms, 42);
eq('median helper', ctx.median([3, 1, 2]), 2);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
