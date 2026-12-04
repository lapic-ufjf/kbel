# Evaluation

| Script | Dataset | Gold triples |
|---|---|---|
| `scripts/evaluate_trex.py` | T-REx | aligned automatically |
| `scripts/evaluate_docred.py` | Linked-DocRED, human-annotated splits | human annotation linked to Wikidata |

```bash
python scripts/evaluate_docred.py download
python scripts/evaluate_docred.py run --limit 50 --kb wikidata --extractor relik --disambiguator sim
python scripts/evaluate_docred.py run --limit 10 --constructor llm
python scripts/evaluate_docred.py grid --limit 10 --kbs wikidata,wikidata-vdb --extractors relik,mrebel --disambiguators naive,sim
python scripts/evaluate_docred.py summary evaluation/runs/docred/*.jsonl
```

Commands: `run`, `grid`, `rediagnose`, `summary`, `show` (and `download` for DocRED). Plugin options are `-E` (extractor), `-D` (disambiguator), `-C` (coreference), `-K` (knowledge base) and `-X` (constructor). LLM plugins use OpenRouter by default (`OPENROUTER_API_KEY` or `LLM_API_KEY`, also read from `.env`).

- **Metrics**: precision, recall and F1 at `strict`, `entity_pair` and `entities` levels, on Wikidata ids; literals only with `--include-literals`.
- **Output**: one JSONL line per document with triples, links, statements, stage times and call traces. Runs resume where they stopped.
- **Diagnosis**: each triple is labelled `correct`, `extraction`, `entity_search`, `entity_disambiguation`, `inverted_direction`, `relation_not_in_gold`, `property_search` or `property_disambiguation`.

## Reference results on DocRED

Strict micro F1 on the first 10 dev documents (124 gold triples), 10 candidates, LLM plugins on `openai/gpt-4o-mini`:

| Extractor | `wikidata` naive | sim | llm | `wikidata-vdb` naive | sim | llm | s/doc |
|---|---|---|---|---|---|---|---|
| `relik` | 0.095 | 0.104 | **0.123** | 0.079 | 0.063 | 0.097 | 4–10 |
| `mrebel` | 0.108 | 0.103 | 0.118 | 0.075 | 0.058 | 0.090 | 11–17 |
| `llm` | 0.032 | 0.041 | 0.057 | 0.019 | 0.024 | 0.024 | 14–32 |
| `kggen` | 0.000 | 0.000 | 0.012 | 0.000 | 0.000 | 0.011 | 12–25 |

With 10 documents, 0.01 is one or two triples: read trends only.
