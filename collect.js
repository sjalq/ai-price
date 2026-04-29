#!/usr/bin/env node

const { exec } = require('child_process');
const { promisify } = require('util');
const fs = require('fs');
const path = require('path');
const os = require('os');
const execAsync = promisify(exec);

const RUN_ID = process.argv[2] || `run-${Date.now()}`;
const NUM_BATCHES = parseInt(process.argv[3] || '25', 10);
const PARALLEL = parseInt(process.argv[4] || '8', 10);
const MODEL = process.env.PRICE_MODEL || 'sonnet';
const DATA_DIR = '/Users/sjalq/git/ai-price/data';
const OUTPUT_FILE = path.join(DATA_DIR, `${RUN_ID}.json`);

const ITEMS = [
  { name: 'gender',        label: 'gender (0=female, 1=male)' },
  { name: 'age',           label: 'age (years)' },
  { name: 'iq',            label: 'IQ' },
  { name: 'dollars',       label: 'dollars in bank' },
  { name: 'resting_hr',    label: 'resting heart rate before bed (bpm)' },
  { name: 'sleep_hours',   label: 'hours of sleep per night' },
  { name: 'body_fat',      label: 'body fat %' },
  { name: 'muscle_mass',   label: 'muscle mass (kg)' },
  { name: 'btc',           label: 'BTC held' },
];

// Power law distribution: generates values with heavy right tail
// Uses inverse CDF: x = x_min * (1 - U)^(-1/(alpha-1))
function powerLaw(min, max, alpha) {
  const u = Math.random();
  const x = min * Math.pow(1 - u * (1 - Math.pow(min / max, alpha - 1)), -1 / (alpha - 1));
  return Math.min(x, max);
}

// Wider-than-normal: uniform distribution over a wide range centered on mean
// This gives more extreme values than a normal distribution
function wideUniform(mean, halfRange) {
  return mean + (Math.random() * 2 - 1) * halfRange;
}

function generateBundle() {
  const gender = Math.random() < 0.5 ? 0 : 1;
  const age = Math.round(wideUniform(38, 25)); // 13-63, centered on 38
  const iq = Math.round(wideUniform(100, 35)); // 65-135
  const dollars = Math.round(powerLaw(500, 500000, 1.5) / 100) * 100; // power law, $500-$500k
  const resting_hr = Math.round(wideUniform(68, 20)); // 48-88 bpm
  const sleep_hours = Math.round(wideUniform(7, 3) * 2) / 2; // 4-10h in 0.5 steps
  const body_fat = Math.round(wideUniform(gender === 1 ? 20 : 28, 12)); // wide range around gender avg
  const muscle_mass = Math.round(wideUniform(gender === 1 ? 36 : 26, 15)); // wide range around gender avg
  const btc = parseFloat(powerLaw(0.01, 10, 1.5).toFixed(3)); // power law, 0.01-10 BTC

  return {
    gender,
    age: Math.max(18, Math.min(80, age)),
    iq: Math.max(60, Math.min(160, iq)),
    dollars: Math.max(500, dollars),
    resting_hr: Math.max(40, Math.min(100, resting_hr)),
    sleep_hours: Math.max(4, Math.min(10, sleep_hours)),
    body_fat: Math.max(5, Math.min(45, body_fat)),
    muscle_mass: Math.max(15, Math.min(60, muscle_mass)),
    btc: Math.max(0.01, btc),
  };
}

function generateBundles(n) {
  return Array.from({ length: n }, generateBundle);
}

function formatBundle(bundle, idx) {
  const letter = String.fromCharCode(65 + idx);
  const genderStr = bundle.gender === 1 ? 'Male' : 'Female';
  return `${letter}: ${genderStr}, ${bundle.age}yo, IQ ${bundle.iq}, $${bundle.dollars.toLocaleString()} in bank, resting HR ${bundle.resting_hr}bpm, ${bundle.sleep_hours}h sleep/night, ${bundle.body_fat}% body fat, ${bundle.muscle_mass}kg muscle, ${bundle.btc} BTC`;
}

function buildPrompt(bundles) {
  const lines = bundles.map((b, i) => formatBundle(b, i));
  return `You are being reborn as one of these ${bundles.length} people. Each option describes the permanent attributes you will have for the rest of your life. Rank them from the life you would most want to the one you would least want.

${lines.join('\n')}

Respond with ONLY the letters in order from best to worst, comma-separated. Example format: C,A,B,D,E,F,G,H,I,J
No explanation. Just the letters.`;
}

async function queryModel(prompt) {
  const tmpFile = path.join(os.tmpdir(), `ai-price-${RUN_ID}-${Date.now()}-${Math.random().toString(36).slice(2)}.txt`);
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

async function runBatch(batchNum) {
  const tasks = Array.from({ length: PARALLEL }, async (_, taskIdx) => {
    const bundles = generateBundles(10);
    const prompt = buildPrompt(bundles);
    try {
      const response = await queryModel(prompt);
      const ranking = parseRanking(response, 10);
      if (!ranking) {
        console.log(`  [${RUN_ID}][B${batchNum}][T${taskIdx}] Parse failed: "${response.slice(0, 60)}"`);
        return null;
      }
      const letters = ranking.map(i => String.fromCharCode(65 + i)).join(',');
      console.log(`  [${RUN_ID}][B${batchNum}][T${taskIdx}] OK: ${letters}`);
      return { bundles, ranking, letters, pairs: extractPairs(bundles, ranking) };
    } catch (err) {
      console.log(`  [${RUN_ID}][B${batchNum}][T${taskIdx}] Error: ${err.message.slice(0, 60)}`);
      return null;
    }
  });
  return (await Promise.all(tasks)).filter(r => r !== null);
}

async function main() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  console.log(`[${RUN_ID}] Starting ${NUM_BATCHES} batches x ${PARALLEL} parallel = ${NUM_BATCHES * PARALLEL} queries`);
  console.log(`[${RUN_ID}] Model: ${MODEL}, Output: ${OUTPUT_FILE}`);
  console.log(`[${RUN_ID}] Items: ${ITEMS.map(i => i.name).join(', ')}`);
  console.log(`[${RUN_ID}] Distributions: power law for dollars/BTC, wide uniform for rest`);

  let allRounds = [];
  let allPairs = [];

  for (let b = 1; b <= NUM_BATCHES; b++) {
    console.log(`[${RUN_ID}] Batch ${b}/${NUM_BATCHES}...`);
    const results = await runBatch(b);
    for (const r of results) {
      allRounds.push({ bundles: r.bundles, ranking: r.ranking, letters: r.letters });
      allPairs = allPairs.concat(r.pairs);
    }
    console.log(`[${RUN_ID}] Batch ${b} done: +${results.length} rounds, total ${allRounds.length} rounds, ${allPairs.length} pairs`);

    fs.writeFileSync(OUTPUT_FILE, JSON.stringify({
      runId: RUN_ID, model: MODEL, items: ITEMS.map(i => i.name),
      rounds: allRounds, pairs: allPairs,
      batches: b, timestamp: new Date().toISOString()
    }));
  }

  console.log(`[${RUN_ID}] COMPLETE: ${allRounds.length} rounds, ${allPairs.length} pairs written to ${OUTPUT_FILE}`);
}

main().catch(err => {
  console.error(`[${RUN_ID}] Fatal:`, err.message);
  process.exit(1);
});
