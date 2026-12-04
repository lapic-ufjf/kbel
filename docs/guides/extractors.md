# Triple extraction

| Name | Approach | Predicates |
|---|---|---|
| `mrebel` | multilingual seq2seq model | Wikidata property labels |
| `relik` | retriever and reader relation extraction | Wikidata property labels |
| `relik-cie` | ReLiK entity linking and relations | Wikidata property labels |
| `openie` | Stanford OpenIE, rule based, English | phrases of the text |
| `kggen` | LLM: entities, then relations | free text |
| `kggen-cluster` | KGGen with clustering of equivalent entities | free text |
| `llm` | prompted LLM; accepts a custom `prompt` | Wikidata labels when one fits |
| `wikontic` | LLM extraction refined against the Wikidata ontology | Wikidata labels (structured mode) |

## Main options

| Extractor | Options (defaults) |
|---|---|
| `mrebel` | `model_name` (`Babelscape/mrebel-large`), `source_language` (`en_XX`, 18 languages), `num_beams` (3), `batch_size` (8), `device` |
| `relik`, `relik-cie` | `model_name`, `python`, `device` (cpu), `min_confidence` (0.0), `batch_size` (8); `relik-cie`: `use_entity_titles`, `keep_unlinked`. The CIE index takes about 8 GB of memory |
| `openie` | `resolve_coref` (True), `remove_citations`, `remove_parentheticals`, `remove_subsumed`, `host`, `port`, `corenlp_home`, `memory` (4G) |
| `kggen` | `model` (`openrouter/openai/gpt-4o-mini`, any LiteLLM string), `api_key`, `api_base`, `temperature`, `max_tokens`, `batch_size`, `max_workers`; `kggen-cluster`: `cluster_edges`, `context` |
| `llm` | `model` or the `model_*` options |
| `wikontic` | `structured` (True), `model` (`openai/gpt-4o-mini`), `language` (`en`, `ru`), `batch_size` (2), `workers` (8), `backend`, `qdrant_url`, `mongo_uri`, `reuse_ontology` |

The structured mode of `wikontic` embeds an ontology when the extractor is created (a few minutes on CPU) and makes several LLM calls per text.
