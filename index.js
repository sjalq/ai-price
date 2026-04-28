#!/usr/bin/env node

const { exec } = require('child_process');
const { promisify } = require('util');
const fs = require('fs');
const path = require('path');
const os = require('os');
const execAsync = promisify(exec);

const PARALLEL = 4;
const BUNDLES_PER_ROUND = 10;
const MIN_BATCHES = 6;
const MAX_BATCHES = 60;
const TARGET_ACCURACY = 0.10;
const BOOTSTRAP_SAMPLES = 1000;
const MODEL = process.env.PRICE_MODEL || 'sonnet';

const ITEMS = [
  { name: 'iq_points',     label: 'IQ points permanently added',              min: 1,   max: 20,    step: 1   },
  { name: 'dollars',       label: 'dollars received',                          min: 100, max: 10000, step: 100 },
  { name: 'rhr_reduction', label: 'bpm lower resting heart rate before bed',   min: 1,   max: 15,    step: 1   },
  { name: 'sleep_hours',   label: 'extra hours of sleep per night',            min: 0.5, max: 3,     step: 0.5 },
  { name: 'fat_reduction', label: 'body fat % reduction',                      min: 1,   max: 10,    step: 1   },
  { name: 'muscle_gain',   label: 'kg muscle mass gained',                     min: 1,   max: 10,    step: 1   },
];

const DOLLAR_IDX = ITEMS.findIndex(i => i.name === 'dollars');

function randInRange(min, max, step) {
  const steps = Math.round((max - min) / step);
  return min + Math.floor(Math.random() * (steps + 1)) * step;
}

function generateBundles(n) {
  return Array.from({ length: n }, () => {
    const bundle = {};
    for (const item of ITEMS) {
      bundle[item.name] = randInRange(item.min, item.max, item.step);
    }
    return bundle;
  });
}

function formatBundle(bundle, idx) {
  const letter = String.fromCharCode(65 + idx);
  return `${letter}: +${bundle.iq_points} IQ points, $${bundle.dollars}, -${bundle.rhr_reduction} bpm resting HR, +${bundle.sleep_hours}h sleep/night, -${bundle.fat_reduction}% body fat, +${bundle.muscle_gain}kg muscle`;
}

function buildPrompt(bundles) {
  const lines = bundles.map((b, i) => formatBundle(b, i));
  return `You are choosing between these ${bundles.length} bundles of permanent life improvements. Each bundle gives you ALL listed benefits simultaneously and permanently. Rank them from the bundle you would most want to the one you would least want.

${lines.join('\n')}

Respond with ONLY the letters in order from best to worst, comma-separated. Example format: C,A,B,D,E,F,G,H,I,J
No explanation. Just the letters.`;
}

async function queryModel(prompt) {
  const tmpFile = path.join(os.tmpdir(), `ai-price-${Date.now()}-${Math.random().toString(36).slice(2)}.txt`);
  fs.writeFileSync(tmpFile, prompt);
  try {
    const { stdout } = await execAsync(
      `cat "${tmpFile}" | claude -p --model ${MODEL} --no-session-persistence`,
      { timeout: 120000, maxBuffer: 1024 * 1024 }
    );
    return stdout.trim();
  } finally {
    try { fs.unlinkSync(tmpFile); } catch {}
  }
}

function parseRanking(response, n) {
  const cleaned = response.replace(/\s+/g, '').toUpperCase();
  const regex = new RegExp(`([A-J],){${n - 1}}[A-J]`);
  const match = cleaned.match(regex);
  if (!match) return null;

  const letters = match[0].split(',');
  if (letters.length !== n) return null;

  const indices = letters.map(l => l.charCodeAt(0) - 65);
  const unique = new Set(indices);
  if (unique.size !== n) return null;
  if (indices.some(i => i < 0 || i >= n)) return null;

  return indices;
}

function extractPairs(bundles, ranking) {
  const pairs = [];
  for (let i = 0; i < ranking.length; i++) {
    for (let j = i + 1; j < ranking.length; j++) {
      const better = ranking[i];
      const worse = ranking[j];
      const diff = ITEMS.map(item => bundles[better][item.name] - bundles[worse][item.name]);
      pairs.push({ diff, margin: j - i });
    }
  }
  return pairs;
}

function solveOLS(pairs) {
  const n = pairs.length;
  const k = ITEMS.length;

  const XtX = Array.from({ length: k }, () => Array(k).fill(0));
  const Xty = Array(k).fill(0);

  for (const pair of pairs) {
    const x = pair.diff;
    const y = pair.margin;
    for (let i = 0; i < k; i++) {
      Xty[i] += x[i] * y;
      for (let j = 0; j < k; j++) {
        XtX[i][j] += x[i] * x[j];
      }
    }
  }

  const aug = XtX.map((row, i) => [...row, Xty[i]]);

  for (let col = 0; col < k; col++) {
    let maxRow = col;
    for (let row = col + 1; row < k; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[maxRow][col])) maxRow = row;
    }
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];

    const pivot = aug[col][col];
    if (Math.abs(pivot) < 1e-12) return null;

    for (let j = col; j <= k; j++) aug[col][j] /= pivot;
    for (let row = 0; row < k; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = col; j <= k; j++) {
        aug[row][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map(row => row[k]);
}

function computePrices(weights) {
  const wDollar = weights[DOLLAR_IDX];
  if (Math.abs(wDollar) < 1e-12) return null;
  return ITEMS.map((item, i) => ({
    name: item.name,
    label: item.label,
    weight: weights[i],
    pricePerUnit: weights[i] / wDollar,
  }));
}

function bootstrapCI(allPairs) {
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

function checkAccuracy(bsResults) {
  if (bsResults.length < 100) return { converged: false, maxError: Infinity, details: [] };

  const details = ITEMS.map((item, i) => {
    if (item.name === 'dollars') return { name: item.name, label: item.label, error: 0 };

    const values = bsResults.map(r => r[i].pricePerUnit).sort((a, b) => a - b);
    const lo = values[Math.floor(values.length * 0.025)];
    const hi = values[Math.floor(values.length * 0.975)];
    const median = values[Math.floor(values.length * 0.5)];

    const halfWidth = (hi - lo) / 2;
    const relError = Math.abs(median) > 1 ? halfWidth / Math.abs(median) : Infinity;

    return { name: item.name, label: item.label, error: relError, lo, hi, median };
  });

  const maxError = Math.max(...details.filter(d => d.name !== 'dollars').map(d => d.error));
  return { converged: maxError <= TARGET_ACCURACY, maxError, details };
}

async function runBatch() {
  const tasks = Array.from({ length: PARALLEL }, async (_, taskIdx) => {
    const bundles = generateBundles(BUNDLES_PER_ROUND);
    const prompt = buildPrompt(bundles);

    try {
      const response = await queryModel(prompt);
      const ranking = parseRanking(response, BUNDLES_PER_ROUND);
      if (!ranking) {
        console.log(`  [Task ${taskIdx}] Failed to parse: "${response.slice(0, 80)}..."`);
        return [];
      }
      console.log(`  [Task ${taskIdx}] Got ranking: ${ranking.map(i => String.fromCharCode(65 + i)).join(',')}`);
      return extractPairs(bundles, ranking);
    } catch (err) {
      console.log(`  [Task ${taskIdx}] Error: ${err.message.slice(0, 80)}`);
      return [];
    }
  });

  const results = await Promise.all(tasks);
  return results.flat();
}

function printCurrentEstimates(prices, accuracy) {
  console.log('');
  console.log('  Current price estimates ($ per unit):');
  for (const p of prices) {
    if (p.name === 'dollars') continue;
    const detail = accuracy.details.find(d => d.name === p.name);
    const errStr = detail && isFinite(detail.error) ? ` (+-${(detail.error * 100).toFixed(1)}%)` : '';
    console.log(`    ${p.label}: $${p.pricePerUnit.toFixed(2)}${errStr}`);
  }
  console.log(`  Worst accuracy: ${(accuracy.maxError * 100).toFixed(1)}% (target: ${TARGET_ACCURACY * 100}%)`);
  console.log('');
}

async function main() {
  console.log('=== AI Revealed Preference Pricing ===');
  console.log(`Model: ${MODEL}`);
  console.log(`Parallelism: ${PARALLEL} queries per batch`);
  console.log(`Target accuracy: <=${TARGET_ACCURACY * 100}% relative error (95% CI half-width)`);
  console.log(`Items: ${ITEMS.filter(i => i.name !== 'dollars').map(i => i.label).join(', ')}`);
  console.log(`Numeraire: dollars`);
  console.log('');

  let allPairs = [];
  let batchNum = 0;
  let totalQueries = 0;
  let converged = false;

  while (!converged && batchNum < MAX_BATCHES) {
    batchNum++;
    console.log(`--- Batch ${batchNum} (${PARALLEL} parallel queries) ---`);

    const newPairs = await runBatch();
    allPairs = allPairs.concat(newPairs);
    totalQueries += PARALLEL;

    console.log(`  New pairs: ${newPairs.length}, Total pairs: ${allPairs.length}`);

    if (batchNum >= MIN_BATCHES && allPairs.length > 200) {
      const weights = solveOLS(allPairs);
      if (weights) {
        const prices = computePrices(weights);
        if (prices) {
          const bsResults = bootstrapCI(allPairs);
          const accuracy = checkAccuracy(bsResults);
          printCurrentEstimates(prices, accuracy);

          if (accuracy.converged) {
            converged = true;
          }
        }
      }
    } else {
      console.log(`  (Need at least ${MIN_BATCHES} batches before checking convergence)\n`);
    }
  }

  console.log('');
  console.log('============================================');
  console.log('         FINAL RESULTS');
  console.log('============================================');
  console.log(`Total queries: ${totalQueries}`);
  console.log(`Total pairwise comparisons: ${allPairs.length}`);
  console.log(`Converged: ${converged}`);
  console.log('');

  const weights = solveOLS(allPairs);
  const prices = computePrices(weights);
  const bsResults = bootstrapCI(allPairs);

  console.log('Dollar value per unit of each item:');
  console.log('--------------------------------------------');
  for (const p of prices) {
    if (p.name === 'dollars') continue;
    const values = bsResults.map(r => r.find(x => x.name === p.name).pricePerUnit).sort((a, b) => a - b);
    const lo = values[Math.floor(values.length * 0.025)];
    const hi = values[Math.floor(values.length * 0.975)];
    const median = values[Math.floor(values.length * 0.5)];
    const relErr = Math.abs(median) > 1 ? ((hi - lo) / (2 * Math.abs(median)) * 100).toFixed(1) : '?';
    console.log(`  ${p.label}`);
    console.log(`    Point estimate: $${p.pricePerUnit.toFixed(2)}`);
    console.log(`    95% CI:         $${lo.toFixed(2)} - $${hi.toFixed(2)}`);
    console.log(`    Relative error: ${relErr}%`);
    console.log('');
  }

  console.log('Interpretation: These are the dollar amounts the model');
  console.log('implicitly values each unit of improvement at, derived');
  console.log('purely from its revealed ranking preferences.');
}

main().catch(err => {
  console.error('Fatal:', err.message);
  process.exit(1);
});
