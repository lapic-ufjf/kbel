# Coreference resolution

A resolver rewrites a text with its references made explicit, so extractors see names instead of pronouns.

| Name | Approach | Setup |
|---|---|---|
| `fastcoref` | F-COREF; `model_name='lingmess'` is more accurate | extra `coreference` |
| `spacy` | spaCy experimental coreference (`en_coreference_web_trf`), English | own environment (~1 GB) |
| `maverick` | Maverick, English, CC BY-NC 4.0 | own environment (~2 GB) |

```python
from kbel import CoreferenceResolver

resolver = CoreferenceResolver('fastcoref', replace='pronouns', representative='first')
resolver.resolve(text)
resolver.clusters(text)
list(resolver.iter_resolve(texts))
```

| Option | Default | Meaning |
|---|---|---|
| `replace` | `'pronouns'` | or `'all'` to also replace nominal mentions |
| `representative` | `'first'` | or `'longest'` mention names the cluster |
| `max_words` | `8` | longer mentions never name a cluster |
| `batch_size` | `8` | texts per call |

The environments of `spacy` and `maverick` can be replaced with `python=` or the variables `KBEL_SPACY_COREF_PYTHON` and `KBEL_MAVERICK_PYTHON`.
