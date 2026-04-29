#!/usr/bin/env node

const fs = require('fs');

const DATA_DIR = '/Users/sjalq/git/ai-price/data';

const ITEMS = [
  { name: 'gender',        label: 'gender (binary)' },
  { name: 'age',           label: 'age (years)' },
  { name: 'iq',            label: 'IQ' },
  { name: 'dollars',       label: 'dollars in bank' },
  { name: 'resting_hr',    label: 'resting HR (bpm)' },
  { name: 'sleep_hours',   label: 'sleep (hours/night)' },
  { name: 'body_fat',      label: 'body fat %' },
  { name: 'muscle_mass',   label: 'muscle mass (kg)' },
  { name: 'btc',           label: 'BTC held' },
];

// Items to add quadratic terms for (skip gender since it's binary)
const QUAD_ITEMS = ITEMS.filter(i => i.name !== 'gender');

function loadPairsWithRaw() {
  const files = fs.readdirSync(DATA_DIR).filter(f => f.endsWith('.json'));
  const allPairs = [];

  for (const file of files) {
    const data = JSON.parse(fs.readFileSync(`${DATA_DIR}/${file}`, 'utf8'));
    if (!data.rounds) continue;

    for (const round of data.rounds) {
      for (let i = 0; i < round.ranking.length; i++) {
        for (let j = i + 1; j < round.ranking.length; j++) {
          const better = round.ranking[i];
          const worse = round.ranking[j];
          const bB = round.bundles[better];
          const bW = round.bundles[worse];

          // Linear diffs
          const linear = ITEMS.map(item => bB[item.name] - bW[item.name]);

          // Quadratic diffs: x_i^2 - x_j^2
          const quad = QUAD_ITEMS.map(item => bB[item.name] ** 2 - bW[item.name] ** 2);

          allPairs.push({ linear, quad, margin: j - i });
        }
      }
    }
  }
  return allPairs;
}

function solveOLS(pairs) {
  const nLinear = ITEMS.length;
  const nQuad = QUAD_ITEMS.length;
  const K = nLinear + nQuad;

  const XtX = Array.from({ length: K }, () => Array(K).fill(0));
  const Xty = Array(K).fill(0);

  for (const pair of pairs) {
    const x = [...pair.linear, ...pair.quad];
    const y = pair.margin;
    for (let i = 0; i < K; i++) {
      Xty[i] += x[i] * y;
      for (let j = 0; j < K; j++) {
        XtX[i][j] += x[i] * x[j];
      }
    }
  }

  const aug = XtX.map((row, i) => [...row, Xty[i]]);
  for (let col = 0; col < K; col++) {
    let maxRow = col;
    for (let row = col + 1; row < K; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[maxRow][col])) maxRow = row;
    }
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    const pivot = aug[col][col];
    if (Math.abs(pivot) < 1e-12) return null;
    for (let j = col; j <= K; j++) aug[col][j] /= pivot;
    for (let row = 0; row < K; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = col; j <= K; j++) { aug[row][j] -= factor * aug[col][j]; }
    }
  }

  return aug.map(row => row[K]);
}

function main() {
  console.log('=== Diminishing Returns Analysis ===\n');

  const pairs = loadPairsWithRaw();
  console.log(`Loaded ${pairs.length} pairs\n`);

  if (pairs.length < 200) {
    console.log('Not enough data yet.');
    process.exit(1);
  }

  const weights = solveOLS(pairs);
  if (!weights) { console.log('OLS failed.'); process.exit(1); }

  const nLinear = ITEMS.length;
  const linearW = weights.slice(0, nLinear);
  const quadW = weights.slice(nLinear);

  // Normalize by dollars (linear dollar coefficient)
  const DOLLAR_IDX = ITEMS.findIndex(i => i.name === 'dollars');
  const wDollar = linearW[DOLLAR_IDX];

  console.log('Model: marginal_value(x) = w_linear + 2 * w_quad * x');
  console.log('       (in $/unit, normalized by dollar coefficient)\n');
  console.log('Item                      w_linear      w_quad     Diminishing?');
  console.log('----------------------------------------------------------------');

  const results = [];

  QUAD_ITEMS.forEach((item, qi) => {
    const li = ITEMS.findIndex(i => i.name === item.name);
    const wLin = linearW[li] / wDollar;
    const wQuad = quadW[qi] / wDollar;

    // For "good" items (IQ, sleep, muscle, dollars, btc): diminishing if w_quad < 0
    // For "bad" items (age, resting_hr, body_fat): they have negative linear coeff,
    //   diminishing marginal HARM if w_quad > 0 (less bad at higher levels)
    const isNegativeItem = ['age', 'resting_hr', 'body_fat'].includes(item.name);
    let diminishing;
    if (item.name === 'dollars') {
      diminishing = '(numeraire)';
    } else if (isNegativeItem) {
      diminishing = wQuad > 0 ? 'YES (harm decreases)' : 'NO (harm increases)';
    } else {
      diminishing = wQuad < 0 ? 'YES' : 'NO';
    }

    const label = item.label.padEnd(22);
    console.log(`  ${label}  ${wLin.toFixed(2).padStart(10)}  ${wQuad.toFixed(4).padStart(10)}   ${diminishing}`);

    if (item.name !== 'dollars') {
      results.push({ item, wLin, wQuad, isNegativeItem });
    }
  });

  console.log('\n\n=== Marginal Value Curves ($/unit at different levels) ===\n');

  for (const r of results) {
    const { item, wLin, wQuad, isNegativeItem } = r;
    // marginal value at point x = wLin + 2 * wQuad * x
    let points;
    switch (item.name) {
      case 'age': points = [20, 30, 40, 50, 60, 70]; break;
      case 'iq': points = [70, 85, 100, 115, 130, 145]; break;
      case 'resting_hr': points = [50, 60, 70, 80, 90]; break;
      case 'sleep_hours': points = [4, 5, 6, 7, 8, 9]; break;
      case 'body_fat': points = [10, 15, 20, 25, 30, 35]; break;
      case 'muscle_mass': points = [20, 25, 30, 35, 40, 50]; break;
      case 'btc': points = [0.1, 0.5, 1, 2, 5, 8]; break;
      default: continue;
    }

    console.log(`  ${item.label}:`);
    const row = points.map(x => {
      const mv = wLin + 2 * wQuad * x;
      return `${x}=${mv >= 0 ? '+' : ''}$${mv.toFixed(0)}`;
    });
    console.log(`    ${row.join('  |  ')}`);
    console.log('');
  }
}

main();
