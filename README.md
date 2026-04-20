# Domain-Specific NLP Classification Engine

A production NLP pipeline for classifying and extracting structured values from high-volume, unstructured business case descriptions.

Built to solve a problem that standard NLP libraries could not: processing informal, multilingual, abbreviation-heavy text written by non-technical business users, where the terminology, entity types, and action categories are entirely domain-specific.

---

## The Problem

Standard NLP libraries (spaCy, NLTK, Hugging Face) are trained on general language. They perform well on formal text but struggle when:

- Users write informally and inconsistently ("pls chng disc to 30%", "could u update the SL to NBD?")
- The same concept has dozens of valid phrasings
- Entities (product codes, serial numbers, contract IDs) follow proprietary formats
- Text arrives in multiple languages with mixed month names and date formats
- Negation detection matters ("change to NBD" vs "not NBD" vs "should not have NBD")
- Two values of the same type appear and the correct one must be resolved positionally

This pipeline handles all of the above.

---

## How It Works

The pipeline processes each case through seven stages:

```
Raw text
    ↓
1. Pre-processing       — tokenisation, encoding, spacing, contraction expansion
    ↓
2. Date normalisation   — multilingual month names, all numeric formats, ambiguity detection
    ↓
3. Amount/currency      — US/European formats, shorthand (100k), symbol → ISO code
    ↓
4. Entity extraction    — n-gram set intersection against domain reference sets
    ↓
5. Entity tagging       — replace entities with placeholder tokens in text
    ↓
6. NLP classification   — spaCy grammar extraction + regex patterns + dictionary matching
    ↓
7. Value resolution     — negation handling, directional parsing, conflict resolution
    ↓
Structured output + eligibility decision
```

---

## Key Technical Decisions

### Why set intersection for entity extraction

Rather than running regex patterns for each entity type against each sentence, the pipeline generates all word n-grams from the processed text and intersects the resulting set against pre-loaded reference sets. This approach scales efficiently — adding 10,000 new entities to a reference set has no impact on processing time.

```python
# Generate all contiguous word n-grams
wordlist = []
for sent in text:
    words = sent.split()
    for j, k in itertools.combinations(range(len(words) + 1), 2):
        wordlist.append(' '.join(words[j:k]))
wordlist = set(wordlist)

# Single intersection call catches all entities of each type
item_matches   = wordlist.intersection(item_reference_set)
level_matches  = wordlist.intersection(level_reference_set)
party_matches  = wordlist.intersection(party_reference_set)
```

### Why three classification methods

No single method catches everything:

1. **spaCy grammar extraction** — handles natural language variation through dependency parsing and lemmatisation. "Please update", "could you change", "we need to modify" all resolve to the same action.

2. **Direct regex pattern matching** — handles abbreviated and shorthand language that grammar parsing misses. Sales users write "disc 30%" not "please change the discount to 30 percent".

3. **Dictionary sequence matching** — catches known trigger phrases that appear verbatim after entity replacement and normalisation.

### Why positional analysis for conflict resolution

When a sentence contains two values of the same type, position relative to directional keywords and negation determines which is the target:

```python
# "change from NBD, not PSP" — which is the target?
# Find position of 'not' relative to each value
npos = sentence.find('not')
if position_val1 < npos < position_val2:
    target = val1  # 'not' negates val2, val1 is the target
elif npos <= position_val1:
    target = val2  # 'not' negates val1, val2 is the target
```

### Multilingual date handling

Cases arrive from global teams. Dates appear in mixed-language formats:

```python
# Portuguese/Italian month names corrected before parsing
"julio 2024"   → "jul 2024"
"junho 2024"   → "jun 2024"
"dezembro 23"  → "dec 23"

# All numeric formats handled with ambiguity detection
"12/01/2024"  → flagged ambiguous (is it Dec 1 or Jan 12?)
"25/01/2024"  → unambiguous (day must be 25, month is 1)
"2024-01-25"  → unambiguous ISO format
```

---

## Eligibility Scoring

After classification and value extraction, a two-tier exclusion framework determines whether a case can be fully automated, sent for human review, or excluded:

```python
# Tier 1: structural exclusions (e.g. special characters, multi-opportunity)
# Tier 2: value-level exclusions (e.g. ambiguous date, missing mandatory field)

if not exclusions_1 and not exclusions_2:
    if automatable_categories_found and not non_automatable_categories:
        eligibility = 'auto'      # fully automatable

elif all exclusions within acceptable lists:
    if automatable_categories_found:
        eligibility = 'review'    # automatable with human review

else:
    eligibility = 'skip'          # cannot be automated
```

---

## Project Structure

```
nlp_classifier/
  nlp_pipeline.py       — main pipeline (pre-processing, extraction, classification)
  requirements.txt      — dependencies
  README.md
```

---

## Requirements

```
spacy>=3.0.0
pandas>=1.3.0
numpy>=1.21.0
nltk>=3.6.0
regex>=2021.8.0
python-dateutil>=2.8.0
word2number>=1.1
```

Download the spaCy model:
```bash
python -m spacy download en_core_web_lg
```

---

## Usage

```python
from nlp_pipeline import process_case

# Define your domain reference sets
reference_sets = {
    "item_ids":     {"ITEM-001", "ITEM-002"},   # known item identifiers
    "level_vals":   {"standard", "premium"},     # service level values
    "product_refs": {"product-a", "product-b"},  # product family names
    "party_refs":   {"partner-001"},             # party / customer IDs
    "model_refs":   {"model-100"},               # product model codes
}

result = process_case(
    case_text="Please update the discount to 30% and extend end date to 31 Mar 2025",
    reference_sets=reference_sets,
    grammar_functions=[],       # your domain grammar functions
    classification_dict=set(),  # your domain classification phrases
)

print(result["eligibility"])        # 'auto', 'review', or 'skip'
print(result["categories"])         # identified action categories
print(result["extracted_values"])   # structured extracted values
print(result["exclusions"])         # exclusion codes by tier
```

---

## What This Does Not Include

This repository contains the core NLP pipeline mechanics. Domain-specific components that are proprietary to the original deployment have been removed:

- The classification taxonomy (category names and their business meanings)
- The pattern library (regex patterns tuned to specific business phrasings)
- The grammar function library (spaCy functions for domain-specific structures)
- The reference data (entity lookup sets built from proprietary databases)
- The RPA output layer (downstream automation integration)
- The reporting pipeline (aggregation and operational dashboards)

The pipeline architecture, NLP approach, entity extraction method, value resolution logic, and eligibility scoring framework are all present and functional.

---

## Background

Built to process thousands of business case descriptions per week in a global operations environment. Standard NLP libraries were evaluated and found insufficient for the domain — the terminology, entity formats, and linguistic patterns were specific enough to require a purpose-built approach.

The system classified cases into automatable and non-automatable categories, extracted the structured values needed to action each case, and output a machine-readable record consumed by an RPA bot — replacing manual analyst work at scale.

**Production impact: 200+ analyst hours freed per week across global operations.**

---

## Author

Aaron O'Sullivan — Data Platform Engineer
[github.com/aaron-osullivan](https://github.com/aaron-osullivan)
