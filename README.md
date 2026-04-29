# AI Price: Revealed Preference Pricing via LLM Rankings

What does an AI model *actually* value? Not what it says it values, but what its choices reveal.

This project derives dollar prices for life attributes (IQ, sleep, body fat, BTC, etc.) purely from an LLM's revealed ranking preferences, using conjoint analysis and OLS regression.

## How It Works

The system generates random "life bundles" (e.g., "Female, 34yo, IQ 127, $700, HR 48, 7.5h sleep, 22% fat, 35kg muscle, 0.3 BTC") and asks Claude Sonnet to rank 10 such bundles from most to least desirable. From each ranking, we extract 45 pairwise comparisons and use OLS regression to derive implicit dollar values per unit of each attribute.

```mermaid
flowchart TD
    A[Generate 10 random<br/>life bundles] --> B[Send to Claude Sonnet<br/>via claude -p]
    B --> C[Model returns ranking<br/>e.g. E,C,A,F,J,D,B,H,I,G]
    C --> D[Extract 45 pairwise<br/>comparisons per ranking]
    D --> E[Accumulate pairs<br/>across rounds]
    E --> F{Enough data?}
    F -->|No| A
    F -->|Yes| G[OLS regression to<br/>derive dollar weights]
    G --> H[Bootstrap CI for<br/>accuracy estimates]
    H --> I[Dollar price per<br/>unit of each attribute]
```

## Architecture

```mermaid
flowchart LR
    subgraph Collection
        C[collect.js] -->|claude -p| S[Claude Sonnet]
        S -->|ranking| C
        C -->|JSON| D[(data/v5.json)]
    end
    subgraph Analysis
        D --> A[analyze.js]
        D --> DM[diminishing.js]
        A --> R[Linear prices<br/>+ bootstrap CI]
        DM --> Q[Quadratic model<br/>marginal value curves]
    end
```

## Key Findings

### Dollar Values Per Unit (Linear Model, 8,685 pairs, <20% error)

| Attribute | $/unit | Direction | 95% CI |
|-----------|--------|-----------|--------|
| BTC held | +$96,721/coin | more is better | [$87,281 - $107,109] |
| Sleep | +$25,822/hr per night | more is better (to a point) | [$22,607 - $29,233] |
| IQ | +$10,023/point | more is better | [$9,236 - $10,914] |
| Body fat | -$8,290/% | less is better | [-$9,206 - -$7,427] |
| Age | -$7,146/year | younger is better | [-$7,810 - -$6,529] |
| Resting HR | -$4,397/bpm | lower is better | [-$4,915 - -$3,937] |
| Muscle mass | +$3,001/kg | more is better | [$2,454 - $3,595] |
| Gender (male) | -$15,162 | female preferred | [-$26,323 - -$4,155] |

### Diminishing Returns (Quadratic Model)

The quadratic model reveals where marginal value hits zero ("more is actually worse"):

| Attribute | Zero crossing | Interpretation |
|-----------|--------------|----------------|
| Sleep | 7.87 hours | Oversleeping actively penalized |
| BTC | 5.27 coins | Hoarding/concentration penalty |
| Resting HR | 53.3 bpm | Below this, too-low HR is penalized |
| Dollars | ~$109k | Artifact of training data, not real |
| IQ | 283 points | Effectively never (always positive) |
| Body fat | Never | Every % always hurts, accelerating |
| Muscle | Never | Every kg always helps, increasing returns |
| Age | Never | Every year always hurts, accelerating |

### Marginal Value at Key Levels

```
Sleep:   4h=+$62k   6h=+$30k   7h=+$14k   7.9h=$0   8h=-$2k   10h=-$34k
BTC:     0.1=+$117k  1=+$96k    3=+$51k    5.3=$0    8=-$61k
IQ:      70=+$6k    100=+$5k   130=+$4k   160=+$3k   (never zero)
Age:     20=-$3k     40=-$3k    60=-$4k    80=-$5k    (always negative, accelerating)
HR:      45=+$1k     53=$0      65=-$2k    80=-$4k    95=-$6k
Fat:     10=-$3k     20=-$4k    30=-$4k    40=-$5k    (always negative, accelerating)
Muscle:  20=+$1k     30=+$1k    40=+$2k    50=+$2k    (always positive, increasing)
```

### Gender Split

When analyzing same-gender pairs only:

| Attribute | Male body ($/unit) | Female body ($/unit) |
|-----------|-------------------|---------------------|
| Age | -$8,984/yr | -$6,800/yr |
| IQ | +$13,369/pt | +$8,586/pt |
| Sleep | +$39,562/hr | +$23,454/hr |
| Resting HR | -$5,539/bpm | -$4,375/bpm |
| Body fat | -$8,789/% | -$8,541/% |
| Muscle | +$2,659/kg | +$3,603/kg |
| BTC | +$138,864/coin | +$83,375/coin |

The model values IQ, sleep, and BTC significantly more in male bodies. Muscle is slightly more valued in female bodies. Aging hurts males more.

## Why These Findings (and How They Might Be Wrong)

### Why the model likely produced these results

**Sleep valued highest among health metrics:** Training data is saturated with sleep science literature linking sleep to cognition, longevity, mental health, and productivity. The "permanent life" framing makes one extra hour per night compound across decades.

**BTC priced above spot:** The model may be implicitly discounting future BTC appreciation. In training data, BTC is consistently framed as a growth asset. The $97k/coin valuation vs ~$60-100k spot suggests a modest future-value premium.

**Female preference (-$15k for male):** Likely a compound of: (1) asymmetric RLHF safety training that penalizes pro-male outputs more than pro-female, (2) real actuarial data (women live 5-7 years longer, lower suicide/violence rates), (3) cultural framing in training data.

**IQ valued more for males:** Training corpus likely over-represents narratives linking male intelligence to career/financial success. Gendered expectations in the data.

**Dollars cap at $109k:** An artifact of the power law distribution used in data generation. Extreme dollar values were randomly paired with poor health attributes, teaching the model to associate high cash with bad lives.

### How the findings might be wrong

```mermaid
flowchart TD
    subgraph Methodology Risks
        A[Linear model assumes<br/>no interactions] --> D[IQ x Wealth<br/>interaction missed]
        B[Quadratic extrapolation<br/>beyond training range] --> E[Dollar cap is<br/>an artifact]
        C[Power law creates<br/>high-leverage outliers] --> F[BTC/dollar estimates<br/>dominated by extremes]
    end
    subgraph Model Risks
        G[RLHF safety training<br/>biases preferences] --> J[Gender preference<br/>is an artifact]
        H[Training data cutoff<br/>limits knowledge] --> K[BTC price reflects<br/>stale data]
        I[No lived experience<br/>to ground values] --> L[Sleep/health values<br/>are book-learned]
    end
```

1. **No interaction terms.** The model assumes IQ and wealth are independently valued. In reality, high IQ + high wealth may be superlinear (or sublinear). Same for age x health interactions.

2. **Quadratic may be wrong shape.** We assumed U(x) = ax + bx^2. Real utility might be logarithmic, sigmoid, or have threshold effects. The "dollars go negative past $109k" finding is almost certainly a wrong-shape artifact.

3. **RLHF contaminates preferences.** The model's "revealed preferences" are shaped by safety training, not just world knowledge. The gender preference is likely more about what's safe to express than what the model "believes."

4. **Power law distribution confounds.** Extreme BTC/dollar values dominate rankings, potentially drowning out signal from health attributes in those rounds.

5. **No temporal reasoning.** The model treats all attributes as static. A 25-year-old with 0 BTC will likely accumulate wealth; a 60-year-old with 5 BTC may not need it. The model can't reason about life trajectories.

6. **Body composition ranges are gender-correlated in generation.** Male bundles get fat centered at 20%, female at 28%. This creates a confound between gender and body fat that the regression may not fully separate.

## Methodology

### Data Generation

```mermaid
flowchart TD
    subgraph Bundle Generation
        G[Gender: 50/50 binary]
        A[Age: uniform 13-63<br/>centered on 38]
        I[IQ: uniform 65-135<br/>centered on 100]
        D[Dollars: power law<br/>$500-$500k, alpha=1.5]
        H[HR: uniform 48-88<br/>centered on 68]
        S[Sleep: uniform 4-10h<br/>centered on 7]
        F[Fat: uniform, centered on<br/>20% male / 28% female]
        M[Muscle: uniform, centered on<br/>36kg male / 26kg female]
        B[BTC: power law<br/>0.01-10, alpha=1.5]
    end
    G & A & I & D & H & S & F & M & B --> Bundle
```

- **Power law** for dollars and BTC: generates heavy-tailed distributions where most values are small but some are very large, mimicking real wealth distributions
- **Wide uniform** for health metrics: wider than normal distribution to ensure the regression gets signal across the full range
- **Binary** for gender: 50/50 split

### Ranking and Pair Extraction

```mermaid
flowchart LR
    subgraph Per Round
        B[10 random bundles] --> P[Prompt to Sonnet]
        P --> R[Ranking: e.g. E,C,A,F,J,D,B,H,I,G]
        R --> X[Extract C(10,2) = 45<br/>pairwise comparisons]
        X --> |For each pair i>j| D[diff = features_i - features_j<br/>margin = rank_j - rank_i]
    end
```

### Regression

For each pair where bundle i was ranked above bundle j:
- Feature vector: `x = features_i - features_j` (9-dimensional)
- Target: `margin = rank_position_j - rank_position_i`
- OLS: minimize sum of `(margin - w'x)^2`

The weight vector `w` gives the implicit value per unit of each attribute. Normalizing by `w_dollars` converts to dollar prices.

### Accuracy Assessment

```mermaid
flowchart TD
    D[All pairs] --> B[Bootstrap: resample<br/>pairs with replacement<br/>5000 times]
    B --> O[Run OLS on each<br/>bootstrap sample]
    O --> W[Get 5000 weight<br/>vectors]
    W --> C[95% CI = 2.5th to<br/>97.5th percentile]
    C --> E[Relative error =<br/>CI half-width / median]
    E --> |All items < 20%| DONE[Converged]
    E --> |Any item > 20%| MORE[Collect more data]
```

### Diminishing Returns (Quadratic Extension)

Same pair data, but features extended with squared terms:
- Linear: `x_i - x_j` (value of having more)
- Quadratic: `x_i^2 - x_j^2` (curvature / diminishing returns)

Marginal value at level x: `dU/dx = w_linear + 2 * w_quad * x`

Zero crossing (where marginal value = 0): `x_zero = -w_linear / (2 * w_quad)`

## Running It Yourself

```bash
# Collect data (25 batches, 8 parallel queries to Sonnet)
node collect.js my-run 25 8

# Analyze (reads all JSON files in data/)
node analyze.js

# Diminishing returns analysis
node diminishing.js
```

Requires `claude` CLI with a valid API key.

## Data

The `data/v5.json` file contains all 193 rounds with:
- Full bundle specifications (all 9 attributes per person)
- Sonnet's complete ranking for each round
- Pre-extracted pairwise comparisons

## Stats

- 200 ranking queries to Claude Sonnet
- 193 successful rounds (7 parse failures)
- 8,685 pairwise comparisons
- 9 attributes (7 continuous + 1 binary + 1 numeraire)
- Worst relative error: 19.7% (muscle mass), excluding gender
- Bootstrap: 5,000 samples
