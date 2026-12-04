# Knowledge bases

Knowledge bases are KIF `Search` plugins, given by name or instance.

| Name | Backend | Notes |
|---|---|---|
| `wikidata` | Wikidata API search | precise for names; weak for free-text predicates |
| `wikidata-vdb` | Wikidata Vector Database | semantic search; `rerank=True` uses a cross-encoder |
| `wikidata-ddgs` | Wikidata through DuckDuckGo | |
| `dbpedia` | DBpedia Lookup | |
| `pubchem` | PubChem | chemistry |
| `empty` | no results | offline tests |

`sorted(Search.registry)` lists every backend available.

```python
from kif_lib.search import Search

KBEL(Search('wikidata-vdb', limit=20, rerank=True), disambiguator='sim', search_limit=20)
```
