# Pipeline

## The KBEL object

```python
KBEL(knowledge_base=None, disambiguator=None, extractor=None,
     search_limit=10, coreference=None, constructor=None)
```

Each part can be a name or a configured instance, and can be changed later.

```python
from kbel import KBEL, Disambiguator, TripleExtractor

kbel = KBEL('wikidata', disambiguator='sim', extractor='mrebel', coreference='fastcoref')
kbel.knowledge_base = 'wikidata-vdb'
kbel.disambiguator = Disambiguator('sim', context_weight=1.0)
kbel.extractor = TripleExtractor('mrebel', num_beams=6)
```

| Method | Input → output | Needs |
|---|---|---|
| `candidates_lookup` | mention → candidates | knowledge base |
| `link` | mention → ranked links | knowledge base, disambiguator |
| `link_many` | mentions → links of each (iterator) | knowledge base, disambiguator |
| `resolve_coreference` | text → resolved text | coreference (optional) |
| `extract` | text → triples (iterator) | extractor |
| `extract_and_link` | text → triples with links (iterator) | extractor, knowledge base, disambiguator |
| `construct` | document → KIF statements (iterator) | extractor, knowledge base, disambiguator, or a constructor |
| `construct_with` | text + your extraction function → statements | knowledge base, disambiguator |

When a coreference resolver is configured, every method that takes a text resolves it first.

## Operations

### Look up and link

```python
for c in kbel.candidates_lookup(mention, limit=3):
    print(c.iri, c.label, c.description)

for r in kbel.link(mention, search_limit=10, limit=3):
    print(r.candidate.label, r.score)
```

`search_limit` is how many candidates are retrieved, `limit` how many results are returned. A mention may carry a wider `context` (e.g. its paragraph), used by `sim` and `llm`. Properties are linked with `entity_type=EntityType.PROPERTY`. HTTP 429/5xx and network errors are retried with exponential backoff (`kbel.search_retries`, default 6; `kbel.search_backoff`, default 1 s).

### Extract triples

```python
for triple in kbel.extract(document):          # yields as each unit finishes
    print(triple)

list(kbel.extract(text, graph=True, graph_path='graph.svg'))   # needs GraphViz (except .dot)
```

Units are **sentences** for `openie`, `mrebel` and `relik`, and **paragraphs** for `llm`, `kggen` and `wikontic` (long ones are cut between sentences at 250 words). Override with `unit='sentence'` or `unit='paragraph'`.

### Extract and link

```python
for triple, (subjects, predicates, objects) in kbel.extract_and_link(text, limit=1):
    print(triple, subjects, predicates, objects)
```

The object is resolved according to the datatype of the linked predicate. A part that cannot be linked gets an empty list.

### Construct statements

```python
for statement in kbel.construct(document, language='en', search_limit=10, max_concurrency=8):
    print(statement)
```

The pipeline resolves coreferences, splits the text, extracts triples, links subject and predicate, builds the object and yields one statement per resolved triple. Identical mentions are linked once and repeated statements are yielded once.

| Property datatype | Object in the text | Statement value |
|---|---|---|
| item (or unknown) | `London` | linked `Item` |
| property | `place of birth` | `Property` |
| time | `23 June 1912`, `June 2010`, `1990s` | `Time` with the written precision |
| quantity | `3 million`, `78 kilograms` | `Quantity`; the unit is linked to an item |
| string, external id | `Lady Lovelace` | `String` / `ExternalId` |
| monolingual text | `Ada Lovelace` | `Text` in the mention's language |
| url | `https://example.org` | `IRI` |
| any | `unknown`, `some value` | `SomeValueSnak` |
| any | `none`, `nobody`, `n/a` | `NoValueSnak` |

Literals are parsed, not searched. A triple whose subject, property, unit or literal cannot be resolved is skipped.

### Iterators and async

Every multi-item process is a lazy iterator: results arrive in order as soon as they are ready, at most `max_concurrency` calls run at a time, and closing the iterator cancels pending work. Sync methods also work inside Jupyter.

| Sync | Async |
|---|---|
| `kbel.link(m)` | `await kbel.alink(m)` |
| `kbel.candidates_lookup(m)` | `await kbel.acandidates_lookup(m)` |
| `kbel.resolve_coreference(t)` | `await kbel.aresolve_coreference(t)` |
| `kbel.extract(t)` | `async for x in kbel.aextract(t)` |
| `kbel.extract_and_link(t)` | `async for x in kbel.aextract_and_link(t)` |
| `kbel.link_many(ms)` | `async for x in kbel.alink_many(ms)` |
| `kbel.construct(t)` | `async for s in kbel.aconstruct(t)` |
