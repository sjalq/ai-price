#!/usr/bin/env node

const fs = require('fs');
const path = require('path');

const DATA_DIR = '/Users/sjalq/git/ai-price/data';
const BOOTSTRAP_SAMPLES = 5000;

const ITEMS = [
  { name: 'gender',        label: 'gender (0=female, 1=male)'              },
  { name: 'age',           label: 'age (years)'                            },
  { name: 'iq',            label: 'IQ'                                     },
  { name: 'dollars',       label: 'dollars in bank'                        },
  { name: 'resting_hr',    label: 'resting heart rate before bed (bpm)'    },
  { name: 'sleep_hours',   label: 'hours of sleep per night'               },
  { name: 'body_fat',      label: 'body fat %'                             },
  { name: 'muscle_mass',   label: 'muscle mass (kg)'                       },
  { name: 'btc',           label: 'BTC held'                               },
];
const DOLLAR_IDX = 3;
const K = ITEMS.length;

function loadAllPairs() {
  const files = fs.readdirSync(DATA_DIR).filter(f => f.endsWith('.json'));
  let allPairs = [];
  let totalBatches = 0;

  for (const file of files) {
    const data = JSON.parse(fs.readFileSync(path.join(DATA_DIR, file), 'utf8'));
    allPairs = allPairs.concat(data.pairs);
    totalBatches += data.batches || 0;
    console.log(`  Loaded ${file}: ${data.pairs.length} pairs from ${data.batches} batches (${data.model})`);
  }

  console.log(`  Total: ${allPairs.length} pairs from ${files.length} files\n`);
  return { allPairs, files: files.length, totalBatches };
}

function solveOLS(pairs) {
  const n = pairs.length;
  const XtX = Array.from({ length: K }, () => Array(K).fill(0));
  const Xty = Array(K).fill(0);

  for (const pair of pairs) {
    const x = pair.diff;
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
      for (let j = col; j <= K; j++) aug[row][j] -= factor * aug[col][j];
    }
  }
  return aug.map(row => row[K]);
}

function computePrices(weights) {
  const wDollar = weights[DOLLAR_IDX];
  if (Math.abs(wDollar) < 1e-12) return null;
  return ITEMS.map((item, i) => ({
    name: item.name,
    label: item.label,
    pricePerUnit: weights[i] / wDollar,
  }));
}

function bootstrap(allPairs) {
  const results = [];
  for (let s = 0; s < BOOTSTRAP_SAMPLES; s++) {
    const sample = Array.from({ length: allPairs.length }, () =>
      allPairs[Math.floor(Math.random() * allPairs.length)]
    );
    const w = solveOLS(sample);
    if (!w) continue;
    const prices = computePrices(w);
    if (!prices) continue;
    results.push(prices);
  }
  return results;
}

function main() {
  console.log('=== AI Revealed Preference Price Analysis ===\n');
  console.log('Loading data files...');

  const { allPairs, files, totalBatches } = loadAllPairs();

  if (allPairs.length < 50) {
    console.log('Not enough data. Need at least 50 pairs.');
    process.exit(1);
  }

  console.log('Running OLS regression...');
  const weights = solveOLS(allPairs);
  if (!weights) { console.log('OLS failed.'); process.exit(1); }

  const prices = computePrices(weights);
  if (!prices) { console.log('Price computation failed.'); process.exit(1); }

  console.log(`Running ${BOOTSTRAP_SAMPLES} bootstrap samples for confidence intervals...`);
  const bsResults = bootstrap(allPairs);
  console.log(`  ${bsResults.length} successful bootstrap samples\n`);

  console.log('============================================================');
  console.log('  DOLLAR VALUE PER UNIT (Revealed Preference Estimates)');
  console.log('============================================================\n');

  let maxRelErr = 0;

  for (const p of prices) {
    if (p.name === 'dollars') continue;
    const idx = ITEMS.findIndex(it => it.name === p.name);
    const values = bsResults.map(r => r[idx].pricePerUnit).sort((a, b) => a - b);
    const lo = values[Math.floor(values.length * 0.025)];
    const hi = values[Math.floor(values.length * 0.975)];
    const median = values[Math.floor(values.length * 0.5)];
    const halfWidth = (hi - lo) / 2;
    const relErr = Math.abs(median) > 1 ? halfWidth / Math.abs(median) : Infinity;
    if (relErr > maxRelErr) maxRelErr = relErr;

    const pad = p.label.padEnd(45);
    console.log(`  ${pad} $${p.pricePerUnit.toFixed(2).padStart(10)}`);
    console.log(`  ${''.padEnd(45)} 95% CI: [$${lo.toFixed(2)}, $${hi.toFixed(2)}]`);
    console.log(`  ${''.padEnd(45)} Relative error: ${(relErr * 100).toFixed(1)}%`);
    console.log('');
  }

  console.log('------------------------------------------------------------');
  console.log(`  Total pairwise comparisons: ${allPairs.length}`);
  console.log(`  Data files: ${files}`);
  console.log(`  Worst relative error: ${(maxRelErr * 100).toFixed(1)}%`);
  console.log(`  Target: <=10%`);
  console.log(`  Status: ${maxRelErr <= 0.10 ? 'CONVERGED' : 'NEEDS MORE DATA'}`);
  console.log('============================================================');

  if (maxRelErr > 0.10) {
    const ratio = maxRelErr / 0.10;
    const moreBatches = Math.ceil(totalBatches * (ratio * ratio - 1));
    console.log(`\n  Estimate: ~${moreBatches} more batches needed for convergence.`);
    console.log(`  (Standard errors shrink as 1/sqrt(n))\n`);
  }
}

main();
