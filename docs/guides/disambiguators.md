# Disambiguators

| Name | Strategy | Extra |
|---|---|---|
| `naive` | candidate labelled exactly as the term, else the first result; no model | none |
| `sim` | embedding similarity between candidate and sentence/context | `similarity` |
| `llm` | an LLM chooses a candidate, or answers that none matches | `llm` |

Options of `sim`:

| Option | Default |
|---|---|
| `model_name` | `BAAI/bge-small-en-v1.5` |
| `sentence_weight`, `context_weight`, `term_weight` | `1.0`, `0.75`, `0.0` |
| `rank_weight`, `exact_match_weight` | `0.2`, `0.1` |
| `cache_size` | `50000` |
| `device`, `model` | automatic |
