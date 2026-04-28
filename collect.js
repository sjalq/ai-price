#!/usr/bin/env node

const { exec } = require('child_process');
const { promisify } = require('util');
const fs = require('fs');
const path = require('path');
const os = require('os');
const execAsync = promisify(exec);

const RUN_ID = process.argv[2] || `run-${Date.now()}`;
const NUM_BATCHES = parseInt(process.argv[3] || '15', 10);
const PARALLEL = parseInt(process.argv[4] || '4', 10);
const MODEL = process.env.PRICE_MODEL || 'sonnet';
const DATA_DIR = '/Users/sjalq/git/ai-price/data';
const OUTPUT_FILE = path.join(DATA_DIR, `${RUN_ID}.json`);

const ITEMS = [
  { name: 'iq_points',     label: 'IQ points permanently added',              min: 1,    max: 20,    step: 1    },
  { name: 'dollars',       label: 'dollars received',                          min: 100,  max: 10000, step: 100  },
  { name: 'rhr_reduction', label: 'bpm lower resting heart rate before bed',   min: 1,    max: 15,    step: 1    },
  { name: 'sleep_hours',   label: 'extra hours of sleep per night',            min: 0.5,  max: 3,     step: 0.5  },
  { name: 'fat_reduction', label: 'body fat % reduction',                      min: 1,    max: 10,    step: 1    },
  { name: 'muscle_gain',   label: 'kg muscle mass gained',                     min: 1,    max: 10,    step: 1    },
  { name: 'btc',           label: 'BTC received',                              min: 0.01, max: 0.5,   step: 0.01 },
];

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
  return `${letter}: +${bundle.iq_points} IQ points, $${bundle.dollars}, -${bundle.rhr_reduction} bpm resting HR, +${bundle.sleep_hours}h sleep/night, -${bundle.fat_reduction}% body fat, +${bundle.muscle_gain}kg muscle, +${bundle.btc} BTC`;
}

function buildPrompt(bundles) {
  const lines = bundles.map((b, i) => formatBundle(b, i));
  return `You are choosing between these ${bundles.length} bundles of permanent life improvements. Each bundle gives you ALL listed benefits simultaneously and permanently. Rank them from the bundle you would most want to the one you would least want.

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
        return [];
      }
      console.log(`  [${RUN_ID}][B${batchNum}][T${taskIdx}] OK: ${ranking.map(i => String.fromCharCode(65 + i)).join(',')}`);
      return extractPairs(bundles, ranking);
    } catch (err) {
      console.log(`  [${RUN_ID}][B${batchNum}][T${taskIdx}] Error: ${err.message.slice(0, 60)}`);
      return [];
    }
  });
  return (await Promise.all(tasks)).flat();
}

async function main() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  console.log(`[${RUN_ID}] Starting ${NUM_BATCHES} batches x ${PARALLEL} parallel = ${NUM_BATCHES * PARALLEL} queries`);
  console.log(`[${RUN_ID}] Model: ${MODEL}, Output: ${OUTPUT_FILE}`);

  let allPairs = [];

  for (let b = 1; b <= NUM_BATCHES; b++) {
    console.log(`[${RUN_ID}] Batch ${b}/${NUM_BATCHES}...`);
    const newPairs = await runBatch(b);
    allPairs = allPairs.concat(newPairs);
    console.log(`[${RUN_ID}] Batch ${b} done: +${newPairs.length} pairs, total ${allPairs.length}`);

    fs.writeFileSync(OUTPUT_FILE, JSON.stringify({ runId: RUN_ID, model: MODEL, pairs: allPairs, batches: b, timestamp: new Date().toISOString() }));
  }

  console.log(`[${RUN_ID}] COMPLETE: ${allPairs.length} pairs written to ${OUTPUT_FILE}`);
}

main().catch(err => {
  console.error(`[${RUN_ID}] Fatal:`, err.message);
  process.exit(1);
});
