# Text-to-SQL: LoRA fine-tune vs prompting

Fine-tune a small model (Qwen3-1.7B) with LoRA to turn questions into SQL, and measure how much fine-tuning improves it over prompting alone: accuracy and latency.

## Data

**gretelai/synthetic_text_to_sql** (Gretel, 2024): synthetic question → SQL pairs across 100 domains. Each row carries its own small database as `CREATE TABLE` + `INSERT` statements. Licence Apache 2.0.

- Source: [Hugging Face](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), pinned to revision `740ab236`
- Files and sha256: [data/raw/gretel/SOURCE.txt](data/raw/gretel/SOURCE.txt)

The parquet files are not in git. Download them:

```bash
REV=740ab236e64503fba51be1101df7a1be83bf455d
cd data/raw/gretel
for f in synthetic_text_to_sql_train.snappy.parquet synthetic_text_to_sql_test.snappy.parquet; do
  curl -L -o $f https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/resolve/$REV/$f
done
grep parquet SOURCE.txt | sha256sum -c
```

### Label audit

The dataset authors only parsed the gold SQL; they never executed it. Every gold query was run in SQLite against its own context ([notebook](notebooks/1_gretel_audit_data%20&%20clean_split%20labels.ipynb)):

| Finding | train | test |
|---|---|---|
| Rows | 100,000 | 5,851 |
| Not a read query (INSERT, UPDATE, DELETE, CREATE, ...) | 10,243 | 613 |
| Depends on today's date (`NOW()`, `CURRENT_DATE`, ...) | 7,040 | 362 |
| Context fails in SQLite (mostly `CREATE SCHEMA`) | 2,422 | 166 |
| Gold SQL fails in SQLite (mostly MySQL/Postgres date functions) | 12,617 | 700 |
| Gold SQL returns 0 rows | 9,573 | 591 |
| **Gold runs and returns rows** | **58,105** | **3,419** |

### Cleaning

Only rows whose gold runs and returns rows are kept. Test rows whose SQL also appears in train are dropped (57). Dev is a random 1,000 rows from train.

| Split | Rows |
|---|---|
| train | 57,105 |
| dev | 1,000 |
| test | 3,362 |

Output: `data/processed/gretel/{train,dev,test}.jsonl`. The test file is frozen by its checksum in `data/processed/gretel/test.sha256` and is used once, in the final run.

## Scorer

[src/scorer.py](src/scorer.py) reports two metrics:

- **Execution accuracy:** predicted and gold SQL both run on the question's database and return the same rows. Row order counts only if the gold has `ORDER BY`; duplicates always count.
- **Test-suite accuracy** (the main metric, as in [Zhong et al., 2020](https://arxiv.org/abs/2010.02840)): the same comparison on the original database **and** on 10 generated variants of it. A prediction is correct only if it matches the gold on all of them.

Each database holds only a few rows, so wrong SQL often returns the right rows by chance, e.g. `x > 50` vs `x >= 50` when no row has 50. Generated variants expose those differences. Equivalent SQL, however it is written (aliases, `IN` vs `OR`, a subquery vs a `JOIN`), still matches everywhere.

How variants are built:

- **Structure:** the same tables and views as the original, with 3–8 random rows per table.
- **Text columns:** values drawn from the column's real values plus the string literals in both queries.
- **Numbers:** drawn around the real range, plus the queries' own constants, so boundaries like `>` vs `>=` are tested.
- **Dates:** generated in the same format.
- **Keys:** id columns that are unique in the original stay unique, so joins keep their meaning.
- **Reproducible:** a fixed seed means the same variants on every run.

A select list with the same columns in a different order counts as a match.

Safety: each database is built in memory from its context (ATTACH and PRAGMA blocked), then locked to reads only. 5 s timeout per query, 10,000-row cap.

Tests: [tests/test_scorer.py](tests/test_scorer.py), 36 cases on tiny databases (no GPU needed).

```bash
.venv/bin/pytest
```

## Prompt

[src/prompt_gretel.py](src/prompt_gretel.py). The system message asks for one SQLite query. The user message holds the question's schema and the question. The schema is read from the database. It lists each table with its columns and declared types. Text columns also list up to 10 distinct values, so the model can match values as they are stored:

```
Table Employees:
  id INT
  department VARCHAR(50)  -- values: 'IT', 'Marketing', 'HR', 'Finance'
  country VARCHAR(50)  -- values: 'United States', 'Canada', 'France'
```

The baseline and the fine-tuned model use the same prompt.

## Baselines with Ollama

[notebooks/2_gretel_baselines.ipynb](notebooks/2_gretel_baselines.ipynb) runs three prompt-only systems on **dev**:

| Model | Prompt |
|---|---|
| qwen3:1.7b | zero-shot |
| qwen3:1.7b | 5-shot (examples from train) |
| qwen3:8b | zero-shot |

```bash
ollama pull qwen3:1.7b
ollama pull qwen3:8b
```

Each request is a `POST /api/chat` call with these settings:

- `think: false`
- temperature 0.7, top_p 0.8, top_k 20, seed 0
- `num_predict: 600`, `num_ctx: 8192`

The SQL is taken from a ```` ```sql ```` block if there is one, otherwise the whole reply. Each system gets one warm-up call first. Latency is wall time per call.

## LoRA fine-tune

[notebooks/3_gretel_finetune.ipynb](notebooks/3_gretel_finetune.ipynb) trains Qwen/Qwen3-1.7B in bf16 with PEFT LoRA and TRL `SFTTrainer`:

- LoRA: r 16, alpha 32, dropout 0.05, all linear layers
- Loss on the SQL completion only
- All 57,105 training rows, 1 epoch (3,570 steps, 94 minutes on an RTX 4090 Laptop GPU)
- Learning rate 2e-4 with cosine decay, effective batch 16 (4 per step × 4 accumulation)
- Dev loss every 125 steps; the adapter is saved to `models/`

## Serving the LoRA model with Ollama

[notebooks/4_gretel_serve.ipynb](notebooks/4_gretel_serve.ipynb) puts the fine-tuned model behind the same Ollama API as the baselines:

- Merge the adapter from the final checkpoint (step 3,570) into Qwen3-1.7B
- Convert to GGUF with llama.cpp, then quantize to Q4_K_M, the same quantization as `qwen3:1.7b`
- Import into Ollama as `qwen3-1.7b-sql-lora` with `qwen3:1.7b`'s chat template, changed in two places so the prompt matches training: no " /no_think" after the question and no extra blank line in the system turn

## Final results (test, 3,362 questions)

[notebooks/6_gretel_test.ipynb](notebooks/6_gretel_test.ipynb) runs all four systems once on the test set, after every choice was made on dev. All of them are served by Ollama with greedy decoding (`temperature: 0`, `seed: 0`) and the same prompt.

| | 1.7B zero-shot | 1.7B 5-shot | 8B zero-shot | **1.7B LoRA** |
|---|---|---|---|---|
| **Test-suite accuracy** | 52.3% | 53.1% | 60.9% | **66.7%** |
| Execution accuracy | 64.0% | 64.9% | 73.3% | **77.4%** |
| SQL errors | 284 | 279 | 56 | **39** |
| basic SQL (1,815) | 66.6% | 66.2% | 72.2% | **77.4%** |
| aggregation (734) | 48.6% | 52.0% | 58.6% | **63.6%** |
| single join (451) | 27.7% | 31.9% | 51.0% | **55.2%** |
| subqueries (160) | 25.0% | 21.2% | 25.0% | **40.6%** |
| window functions (117) | 8.5% | 6.0% | 8.5% | **17.1%** |
| multiple joins (56) | 19.6% | 17.9% | 39.3% | **53.6%** |
| set operations (29) | 20.7% | 24.1% | 24.1% | **27.6%** |

1.7B LoRA is the 57k model, quantized to Q4_K_M. Rows by SQL complexity show test-suite accuracy; the number in brackets is how many test questions fall in that category.

- **LoRA lifts the 1.7B model by 14.5 points** (95% paired bootstrap interval 13.0–16.0) and cuts SQL errors from 284 to 39.
- **It beats qwen3:8b, a model nearly 5× its size, by 5.8 points** (interval 4.4–7.2), and is the best system in every complexity category.
- **The biggest gains are on harder queries:** multiple joins 19.6% → 53.6% and subqueries 25.0% → 40.6%, where the 8B reaches 39.3% and 25.0%.
- **Few-shot prompting barely helps:** 5 examples add 0.8 points.

## Latency (dev, 1,000 requests)

[notebooks/5_gretel_latency_cost.ipynb](notebooks/5_gretel_latency_cost.ipynb) times each system on dev with the same greedy settings, one request at a time, on an RTX 4090 Laptop GPU.

| | 1.7B zero-shot | 1.7B 5-shot | 8B zero-shot | **1.7B LoRA** |
|---|---|---|---|---|
| p50 latency | 0.17 s | 0.16 s | 0.43 s | **0.16 s** |
| p95 latency | 0.37 s | 0.35 s | 0.98 s | **0.31 s** |
| Mean latency vs LoRA | 1.09× | 1.06× | 2.88× | **1.00×** |
| Prompt tokens (median) | 109 | 630 | 109 | **105** |

The LoRA model is as fast as the base 1.7B model and about 2.9× faster than the 8B.

## Development results (dev, 1,000 questions)

These runs guided the choices before the test run. The prompted systems were sampled at temperature 0.7 through Ollama; the LoRA models were sampled at temperature 0.7 with transformers in bf16, before merging and quantization.

| | 1.7B zero-shot | 1.7B 5-shot | 8B zero-shot | 1.7B LoRA 4k | 1.7B LoRA 16k | **1.7B LoRA 57k** |
|---|---|---|---|---|---|---|
| **Test-suite accuracy** | 49.3% | 50.7% | 59.8% | 59.3% | 62.0% | **64.6%** |
| Execution accuracy | 61.9% | 62.7% | 74.0% | 69.8% | 74.2% | **76.6%** |
| SQL errors | 93 | 87 | 20 | 31 | 17 | **15** |
| basic SQL (536) | 62.5% | 63.1% | 71.1% | 68.8% | 70.3% | **73.7%** |
| aggregation (203) | 49.3% | 54.2% | 57.1% | 56.7% | 61.1% | **61.6%** |
| single join (151) | 27.2% | 27.2% | 47.7% | 55.0% | 58.9% | **60.9%** |
| subqueries (46) | 17.4% | 17.4% | 30.4% | 28.3% | 30.4% | **32.6%** |
| window functions (36) | 8.3% | 8.3% | 13.9% | 13.9% | 16.7% | **19.4%** |
| multiple joins (20) | 25.0% | 30.0% | 50.0% | 40.0% | 50.0% | **55.0%** |
| set operations (8) | 12.5% | 12.5% | 0% | 0% | 0% | 12.5% |

1.7B and 8B are qwen3:1.7b and qwen3:8b prompted through Ollama with the same prompt. LoRA 4k, 16k and 57k are Qwen3-1.7B with the same LoRA setup trained on 4,000, 16,000 and all 57,105 training rows. Rows by SQL complexity show test-suite accuracy; the number in brackets is how many dev questions fall in that category. Categories with few questions move several points per question.

What the results show:

- **LoRA lifts the 1.7B model by 15.3 points** (49.3% → 64.6% test-suite accuracy) and cuts SQL errors from 93 to 15.
- **The fine-tuned 1.7B beats a prompted model nearly 5× its size:** 64.6% vs 59.8% for qwen3:8b. LoRA on 4,000 rows, trained in 4 minutes, comes within 0.5 points of the 8B.
- **Joins gain the most:** single joins go from 27.2% to 60.9%, ahead of the 8B's 47.7%.
- **Few-shot prompting barely helps:** 5 examples add 1.4 points at about 6× the prompt tokens.
- **More data keeps helping, with diminishing returns:** 4k → 16k rows adds 2.7 points, 16k → 57k adds 2.6.

## Setup

Requirements: an NVIDIA GPU with a current driver.

### 1. Python environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

### 2. Ollama

Ollama serves the baselines and the fine-tuned model on `localhost:11434`. On Linux and WSL:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:1.7b
ollama pull qwen3:8b
```

On macOS and Windows, install it from [ollama.com/download](https://ollama.com/download), then pull the same two models.

### 3. llama.cpp

Its converter turns the merged LoRA model into a GGUF file, and `llama-quantize` shrinks it to Q4_K_M, the same quantization as `qwen3:1.7b` in Ollama. Clone it next to this repo and build the quantizer (CMake comes from `requirements.txt`; a C++ compiler is needed):

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
.venv/bin/cmake -S ../llama.cpp -B ../llama.cpp/build
.venv/bin/cmake --build ../llama.cpp/build --target llama-quantize -j
```

## Layout

```
data/raw/gretel/         parquet files (not in git), SOURCE.txt, dataset card
data/processed/gretel/   train / dev / test jsonl, test checksum
notebooks/               1 label audit + clean/split, 2 baselines, 3 LoRA fine-tune,
                         4 merge + Ollama import, 5 latency, 6 final test run
src/scorer.py            execution and test-suite scorer
src/prompt_gretel.py     schema text and chat messages
tests/                   scorer tests
```

## Backlog

- Drop gold that mixes aggregates and plain columns without GROUP BY (~1.4% of rows).
