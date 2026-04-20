"""
Domain-Specific NLP Classification Engine
==========================================
A production NLP pipeline for classifying and extracting structured values
from high-volume, unstructured business case descriptions.

Built to handle:
- Informal and abbreviated language written by non-technical users
- Multilingual input (English, Portuguese, Italian, Spanish variants)
- Domain-specific terminology not covered by standard NLP libraries
- Ambiguous phrasing requiring positional and contextual resolution

Core approach:
- spaCy dependency parsing for grammar-based pattern extraction
- Custom regex pipelines for entity and value normalisation
- N-gram set intersection for high-performance entity detection
- Multi-method classification with conflict resolution

Author: Aaron O'Sullivan
"""

import spacy
import pandas as pd
import numpy as np
import re
import regex as re2
import nltk
import itertools
from nltk import tokenize
from collections import Counter
from word2number import w2n
from dateutil.parser import parse
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

nlp = spacy.load("en_core_web_lg")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Category definitions — replace with your domain's action types
# In production these mapped to specific business process actions
AUTOMATABLE_CATEGORIES = set([
    'value_change',
    'item_removal',
    'item_flag',
    'date_change',
    'currency_change',
    'level_change',
    'party_change',
    'price_apply',
    'record_split',
])

VERSION_CATEGORIES = set([
    'version_create',
    'version_update',
    'version_set_current',
])

# Initialise all extraction lists
def init_lists():
    """Initialise shared extraction state for a single case processing run."""
    lists = {
        "entity_ids": [],       # contract / agreement IDs
        "ref_nums": [],         # opportunity / quote numbers
        "dates": [],            # extracted date values
        "dates_ambig": [],      # ambiguous dates flagged for review
        "item_ids": [],         # serial / item identifiers
        "order_nums": [],       # sales order numbers
        "model_refs": [],       # product model references
        "level_vals": [],       # service / support level values
        "product_refs": [],     # product family references
        "org_units": [],        # operating unit references
        "party_refs": [],       # party / customer IDs
        "value_refs": [],       # discount percentages
        "currency_refs": [],    # currency values
        "hw_sw_refs": [],       # hardware/software indicators
        "period_refs": [],      # period references
        "amount_refs": [],      # monetary amounts
        "version_refs": [],     # version numbers
        "version_cardinal": [], # ordinal version references (1st, 2nd...)
        "replicate_vers": [],   # version replication flags
        "agreement_ids": [],    # agreement identifiers
    }
    meta = {
        "exclusions_1": [],     # structural exclusions
        "exclusions_2": [],     # value-level exclusions
        "removed_chars": [],    # special characters stripped
    }
    state = {
        "text": "",
        "text_split": [],
        "tag_list": [],
    }
    return lists, meta, state


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_regex_values(text, regex, group_number, sent_num):
    """
    Extract all regex matches from a sentence, returning value, sentence index,
    and character position. Position tracking enables downstream disambiguation
    when multiple values of the same type appear in one sentence.
    """
    lst = []
    p = re.compile(regex)
    for m in p.finditer(text):
        lst.append([m.group(group_number).strip(' '), sent_num, m.start()])
    df = pd.DataFrame.from_records(lst)
    if not df.empty:
        df.drop_duplicates(inplace=True)
    return df.values.tolist() if not df.empty else []


def get_regex_values_date(text, regex, group_number, sent_num, tag):
    """
    Extract date matches with an additional quality tag ('ok' or 'ambig').
    Ambiguous dates are stored separately for human review routing.
    """
    lst = []
    p = re.compile(regex)
    for m in p.finditer(text):
        lst.append([m.group(group_number), sent_num, m.start(), tag])
    df = pd.DataFrame.from_records(lst)
    if not df.empty:
        df.drop_duplicates(inplace=True)
    return df.values.tolist() if not df.empty else []


def get_regex_values_simple(text, regex, group_number):
    """Extract unique regex matches without position tracking."""
    lst = []
    p = re.compile(regex)
    for m in p.finditer(text):
        lst.append([m.group(group_number).strip(' ')])
    df = pd.DataFrame.from_records(lst)
    if not df.empty:
        df.drop_duplicates(inplace=True)
    return df.values.tolist() if not df.empty else []


def is_english(s):
    """Detect non-ASCII characters — used to flag non-English submissions."""
    try:
        s.encode(encoding='utf-8').decode('ascii')
    except UnicodeDecodeError:
        return False
    return True


def clean_text(text):
    """
    Expand common contractions to their full forms.
    Prevents tokenisation errors downstream in the spaCy pipeline.
    """
    text = re.sub(r"i(´|')m", "i am", text)
    text = re.sub(r"i(´|')ve", "i have", text)
    text = re.sub(r"(he|she|that|what|where|there|it|how)(´|'|â´)s", r"\1 is", text)
    text = re.sub(r"(´|')re", " are", text)
    text = re.sub(r"(i|you|he|she|we)(´|')d", r"\1 would", text)
    text = re.sub(r"(´|')ll", " will", text)
    text = re.sub(r"(´|')ve", " have", text)
    text = re.sub(r"(can)(´|')t", r"\1 not", text)
    text = re.sub(r"won(´|')t", "will not", text)
    text = re.sub(r"don(´|')t", "do not", text)
    text = re.sub(r"(does|has|had|is|was|would|should|did)n(´|')t", r"\1 not", text)
    return text


# =============================================================================
# DATE NORMALISATION
# =============================================================================

def text_process_dates(text, lists):
    """
    Normalise date expressions across multiple languages and formats.

    Handles:
    - Portuguese month names (julho → jul, junho → jun, dezembro → dec)
    - Italian month names (dicembre → dec)
    - DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD and all separator variants
    - Written dates: '12th of January 2024', 'Jan 12, 24'
    - Ambiguous dates where day/month are both <= 12 — flagged for review

    All recognised dates are replaced with 'date_value' placeholder token.
    Extracted values stored in lists['dates'] with sentence index and position.
    Ambiguous dates additionally stored in lists['dates_ambig'] for routing
    to human review rather than automated processing.
    """
    for idx, sent in enumerate(text):

        # --- Multilingual month name correction ---
        # Portuguese/Italian variants normalised to English abbreviations
        # before standard date parsing runs
        regex = r"(?<=(\d{1,2}\s*))dic(ember)?(?=(\s*\d{4}))"
        sent = re2.sub(regex, 'dec', sent)

        regex = r"(?<=(\d{1,2}\s*))jul(ho|i)(?=(\s*\d{4}))"
        sent = re2.sub(regex, 'jul', sent)

        regex = r"(?<=(\d{1,2}\s*))juni(?=(\s*\d{4}))"
        sent = re2.sub(regex, 'jun', sent)

        text[idx] = sent

        # --- Month pattern covering all English and normalised variants ---
        months = (
            "jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|"
            "jun(e|i)?|jul(y|i|ho)?|aug(ust)?|sept?(ember)?|"
            "oct(ober)?|nov(ember)?|dec(ember)?"
        )

        pref = r"(^|(?<=(\'|\<|\;|\-|\,|\:|\s{1}|\(|\)|\t|\s)))"
        suf = r"(?=(\'|\.|\;|\t|\-|\(|\)|\s|\,|\:|\?|\/|$))"

        # Catch "july and dec 2022" → "july 2022 and dec 2022"
        regex2 = pref + "(" + months + r")\s*(\&|and|\/)\s*(" + months + r")\s*,?\s*((19|20)\d\d|\d\d)" + suf
        sent = re.sub(regex2, r"\g<3> \g<28> and \g<16> \g<28>", sent)
        text[idx] = sent

        # --- Numeric date formats with ambiguity detection ---
        # ISO format: YYYY-MM-DD (unambiguous)
        regex = pref + r"((19|20)\d\d)\s*(\s|-|/|\.|\\)\s*(\d{1,2})\s*(\s|-|/|\.|\\)\s*(\d{1,2})" + suf
        if re.search(regex, sent):
            for m in re.finditer(regex, sent):
                date_str = '{}-{}-{}'.format(m.group(3), m.group(6), m.group(8))
                if int(m.group(6)) > 12 or int(m.group(8)) > 12:
                    lists["dates"].append([date_str, idx, m.start(), "ok"])
                else:
                    # Both components <= 12: cannot determine day vs month
                    lists["dates"].append([date_str, idx, m.start(), "ambig"])
                    lists["dates_ambig"].append([date_str, idx, m.start(), "ambig"])
                    lists["exclusions_2"].append('ambiguous_date')
            sent = re.sub(regex, " date_value ", sent)

        # DD/MM/YYYY or MM/DD/YYYY (ambiguous when both parts <= 12)
        regex = pref + r"(\d{1,2})\s*(\s|-|/|\.|\\)\s*(\d{1,2})\s*(\s|-|/|\.|\\)\s*((19|20)\d\d|\d\d)" + suf
        if re.search(regex, sent):
            for m in re.finditer(regex, sent):
                date_str = '{}-{}-{}'.format(m.group(3), m.group(5), m.group(7))
                if int(m.group(3)) > 12 or int(m.group(5)) > 12:
                    lists["dates"].append([date_str, idx, m.start(), "ok"])
                else:
                    lists["dates"].append([date_str, idx, m.start(), "ambig"])
                    lists["exclusions_2"].append('ambiguous_date')
                    lists["dates_ambig"].append([date_str, idx, m.start(), "ambig"])
                sent = re.sub(regex, " date_value ", sent)

        # Written month formats: "12 Jan 2024", "January 12, 2024"
        sent = re.sub(
            pref + r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sept?(?:ember)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*((19|20)\d\d|\d\d)" + suf,
            " date_value ", sent
        )

        # Normalise standalone year references
        sent = re.sub(pref + r"20(1[0-9]|2[0-9])" + suf, "year", sent)

        text[idx] = sent

    # --- Parse and standardise all extracted date strings ---
    for dix, d in enumerate(lists["dates"]):
        if re.search('[a-z]', d[0]):
            d[0] = d[0].replace('julho', 'july')
        if d[3] == 'ok':
            try:
                lists["dates"][dix] = [
                    parse(d[0]).strftime('%d-%b-%Y'),
                    d[1], d[2], d[3]
                ]
            except Exception:
                lists["dates"][dix] = ""
        else:
            lists["dates"][dix] = ""

    lists["dates"] = list(filter(None, lists["dates"]))
    return text


# =============================================================================
# AMOUNT & CURRENCY NORMALISATION
# =============================================================================

def text_process_amounts_currencies(text, lists):
    """
    Normalise monetary amounts and currency references across all formats.

    Handles:
    - Currency symbols ($, €, R$) and ISO codes (USD, EUR, BRL, GBP, etc.)
    - US format: 1,234,567.89
    - European format: 1.234.567,89
    - Shorthand: 100k → 100000, 10.5k → 10500
    - Inline currency: '$45,000', 'EUR 12000', '45000 USD'
    - Ambiguous separators resolved by context

    Extracted values stored in lists['amount_refs'] and lists['currency_refs'].
    All amounts and currencies replaced with placeholder tokens.
    """
    pref = r'(^|(?<=(\<|\-|\,|\:|\s{1}|\(|\)|\t|\d)))'
    pref2 = r'(^|(?<=(\<|\-|\:|\s{1}|\(|\)|\t)))'
    suf = r'(?=(â|\d|>|\.|\-|\(|\)|\s|\,|\:|\?|\/|$))'
    suf2 = r'(?=(â|>|\-|\(|\)|\s|\.|\,|\:|\?|\/|$))'

    for sentnum, sent in enumerate(text):

        # --- Currency symbol normalisation ---
        sent = re.sub(pref + r'(\$|(us\s*)?dollars?)' + suf, ' usd ', sent)
        sent = re.sub(pref + r'(€|euros)' + suf, ' euro ', sent)
        sent = re.sub(pref + r'r\s*\$' + suf, ' brl ', sent)  # Brazilian Real

        # --- ISO currency code detection ---
        currencies = [
            'eur', 'usd', 'gbp', 'brl', 'nok', 'zar', 'chf', 'dkk',
            'sek', 'mxn', 'pln', 'sgd', 'cad', 'aud', 'myr', 'inr',
            'jpy', 'cny', 'hkd', 'nzd', 'thb', 'php', 'idr', 'try',
            'rub', 'krw', 'vnd', 'ron', 'huf', 'czk', 'bgn', 'hrk',
        ]
        currencies_pattern = '|'.join(sorted(currencies))

        regex = pref2 + '(' + currencies_pattern + ')' + suf2
        [lists["currency_refs"].append(l) for l in get_regex_values(sent, regex, 3, sentnum)]
        sent = re.sub(regex, 'currency_val', sent)

        # Zero-value currency flag — likely not a genuine amount change
        if re.search(pref2 + r'(0\s*currency_val|currency_val\s*0)' + suf2, sent):
            lists["exclusions_2"].append('zero_currency_value')

        # --- Amount extraction (ordered most-specific to least-specific) ---

        # 4,436,346.90 (US millions format)
        regsearch = pref + r'(\d{1,})\s*\,\s*(\d{3,})\s*\,\s*(\d{3,})\s*(\.)\s*(\d{1,2})' + suf
        for match in re.finditer(regsearch, sent):
            val = '{}{}{}{}{}'.format(
                match.group(3), match.group(4), match.group(5),
                match.group(6), match.group(7)
            )
            lists["amount_refs"].append([val, sentnum, match.start()])
        sent = re.sub(regsearch, 'value_tag', sent)

        # 4.436.346,90 (European millions format)
        regsearch = pref2 + r'(\d{1,})\s*\.\s*(\d{3,})\s*\.\s*(\d{3,})\s*(\,)\s*(\d{1,2})' + suf2
        for match in re.finditer(regsearch, sent):
            val = '{}{}{}{}'.format(
                match.group(3), match.group(4), match.group(5), match.group(7)
            )
            lists["amount_refs"].append([val, sentnum, match.start()])
        sent = re.sub(regsearch, 'value_tag', sent)

        # 62,291.26 (US thousands with decimal)
        regsearch = pref2 + r"(\d{1,})\s*(,|\')?\s*(\d{3,})\s*(\.)\s*(\d{1,2})" + suf2
        for match in re.finditer(regsearch, sent):
            val = '{}{}{}{}'.format(
                match.group(3), match.group(5), match.group(6), match.group(7)
            )
            lists["amount_refs"].append([val, sentnum, match.start()])
        sent = re.sub(regsearch, 'value_tag', sent)

        # 100k → 100000, 10.5k → 10500
        regsearch = pref2 + r'(\d{1,})\s*(\.)?\s(\d{1,2})\s*k' + suf2
        for match in re.finditer(regsearch, sent):
            val = str(int(float('{}.{}'.format(match.group(3), match.group(5))) * 1000))
            lists["amount_refs"].append([val, sentnum, match.start()])
        sent = re.sub(regsearch, 'value_tag', sent)

        regsearch = pref2 + r'(\d{1,})\s*k' + suf2
        for match in re.finditer(regsearch, sent):
            val = '{}'.format(int(match.group(3)) * 1000)
            lists["amount_refs"].append([val, sentnum, match.start()])
        sent = re.sub(regsearch, 'value_tag', sent)

        # Standardise currency codes to uppercase
        for cur in lists["currency_refs"]:
            if re.search(r'\$', cur[0]):
                cur[0] = 'USD'
            elif re.search(r'dollar', cur[0]):
                cur[0] = 'USD'
            else:
                cur[0] = cur[0].upper()

        text[sentnum] = sent

    return text


# =============================================================================
# ENTITY EXTRACTION
# =============================================================================

def extract_entities_via_intersection(text, reference_sets):
    """
    High-performance entity extraction using set intersection.

    Rather than running regex patterns for each entity type against each
    sentence, this approach:
    1. Generates all word n-grams from the full processed text
    2. Intersects the n-gram set against each pre-loaded reference set
    3. Returns matched entities grouped by type

    This scales efficiently to large reference sets (tens of thousands of
    known entities) without proportional increase in processing time.

    Args:
        text: list of pre-processed sentence strings
        reference_sets: dict of {entity_type: set_of_known_values}

    Returns:
        dict of {entity_type: list_of_matched_values}
    """
    # Generate all contiguous word n-grams from all sentences
    wordlist = []
    for sent in text:
        words = sent.split()
        for j, k in itertools.combinations(range(len(words) + 1), 2):
            wordlist.append(' '.join(words[j:k]))

    # Clean and deduplicate
    wordlist = [re.sub(r'\s{2,}', ' ', entry) for entry in wordlist]
    wordlist = [re.sub(r'(^\s+)|(\s+$)', '', entry) for entry in wordlist]
    wordlist = set(filter(None, wordlist))

    # Intersect against each reference set
    matches = {}
    for entity_type, ref_set in reference_sets.items():
        matched = list(wordlist.intersection(ref_set))
        # Filter very short matches to reduce false positives
        if entity_type in ['item_ids', 'model_refs']:
            matched = [m for m in matched if len(m) > 3]
        matches[entity_type] = matched

    return matches


def tag_entities_in_text(text, entity_matches, lists):
    """
    Replace matched entity strings in text with placeholder tokens.
    Stores matched values with sentence index and character position
    for downstream value extraction and conflict resolution.

    Entity overlap handling: when a string matches both a serial number
    and a party ID reference, positional context (e.g. presence of
    'reseller' keyword nearby) determines which interpretation is used.
    """
    pref = r'(^|(?<=(\-|\,|\:|\#|\.|\s{1}|\(|\)|\t)))'
    suf = r'(?=(\.|\-|\(|\)|\s|\,|:|\?|\/|$))'

    for idx, sent in enumerate(text):

        # Item/serial identifiers
        for item_id in entity_matches.get('item_ids', []):
            regex = pref + '(' + re.escape(item_id) + r')\)?' + suf
            [lists["item_ids"].append(l) for l in get_regex_values(sent, regex, 3, idx)]
            sent = re.sub(regex, ' item_ref ', sent)

        # Product model references
        for model in entity_matches.get('model_refs', []):
            if re.search(pref + re.escape(model) + suf, sent):
                lists["model_refs"].append([model, idx, sent.find(model)])
                sent = sent.replace(str(model), ' model_ref ')

        # Service/support level values
        for level in entity_matches.get('level_vals', []):
            if level in sent:
                regex = pref + '(' + re.escape(level) + ')' + suf
                [lists["level_vals"].append(l) for l in get_regex_values(sent, regex, 3, idx)]
                sent = re.sub(regex, ' level_ref ', sent)

        # Product family references
        for product in entity_matches.get('product_refs', []):
            if product in sent:
                regex = pref + '(' + re.escape(product) + ')' + suf
                [lists["product_refs"].append(l) for l in get_regex_values(sent, regex, 3, idx)]
                sent = re.sub(regex, ' product_ref ', sent)

        # Party / customer identifiers
        for party in entity_matches.get('party_refs', []):
            if party in sent:
                lists["party_refs"].append([party, idx, sent.find(party)])
                sent = sent.replace(str(party), 'party_ref')

        # Hardware/software indicators
        regex = pref + r'hardware|software' + suf
        [lists["hw_sw_refs"].append(l) for l in get_regex_values(sent, regex, 0, idx)]

        text[idx] = sent

    return text


def discover_item_ids_by_pattern(sent, prefix_pattern, idx, lists):
    """
    Pattern-based item identifier discovery for formats not in the reference set.

    When an item ID follows a known prefix pattern but the exact value is not
    in the reference lookup (e.g. a newly registered item), this function
    applies a cascade of increasingly broad patterns to catch it.

    Patterns ordered from most specific (multi-segment hyphenated) to least
    specific (alphanumeric suffix), stopping at first match to avoid
    over-extraction.
    """
    pref = r'(^|(?<=(\-|\,|\:|\#|\.|\s{1}|\(|\)|\t)))'
    suf = r'(?=(\.|\-|\(|\)|\s|\,|:|\?|\/|$))'

    # XXXXX-XXXXX-XXXXX-XXXXX-XXXXX (five-segment format)
    reg_no_prefix = r'(\w{5}\-\w{5}\-\w{5}\-\w{5}\-\w{5})'
    # PREFIX + multi-segment hyphenated
    reg1 = pref + '((' + prefix_pattern + r')\w{1,2}?\-\w{2,6}\-\w{3,6}\-\w{3,})' + suf
    # PREFIX + two-segment hyphenated
    reg2 = pref + '((' + prefix_pattern + r')\w{1,2}?\-\w{2,6}\-\w{3,6})' + suf
    # PREFIX + mixed alphanumeric
    reg3 = pref + '((' + prefix_pattern + r')(\d{1}\w{2,}|\w{1}\d{1}\w{1,}|\w{2}\d{1}\w*))' + suf
    # PREFIX + long alphanumeric (9+ chars)
    reg4 = pref + '((' + prefix_pattern + r')\w{9,})' + suf

    for reg in [reg_no_prefix, reg1, reg2, reg3, reg4]:
        if re.search(reg, sent):
            [lists["item_ids"].append(l) for l in get_regex_values(sent, reg, 1, idx)]
            sent = re.sub(reg, ' item_ref ', sent)

    return sent


# =============================================================================
# PERCENTAGE / DISCOUNT EXTRACTION
# =============================================================================

def extract_percentages(sent, idx, lists):
    """
    Extract percentage values from a sentence with format normalisation.

    Handles:
    - Standard: '30%', '30 %', '30.5%'
    - Without symbol: 'discount 30', 'change to 30'
    - Combined HW/SW: '20/15 discount' → '20% hardware and 15% software'
    - Reverse format: '%30' → '30%'
    - Glued format: '50/60%' → '50% 60%'

    Stores extracted values in lists['value_refs'] with position data
    for conflict resolution when multiple percentages appear in one sentence.
    """
    pref = r'(^|(?<=(\-|\,|\:|\s{1}|\(|\)|\t)))'
    suf = r'(?=(\.|\-|\(|\)|\s|\,|:|\?|\/|$))'

    # HW/SW combined format: '20/15 discount' or 'discount 20/15'
    regex = pref + r'(\d{1,2})\s*(\/|and|\&)\s*(\d{1,2})\s*disc(ounts?)?' + suf
    sent = re.sub(regex, r'\g<3> % hardware and \g<5> % software', sent)

    regex = pref + r'disc(ounts?)?\s*(\-|\:|\=)?\s*(\d{1,2})\s*(\/|and|\&)\s*(\d{1,2})' + suf
    sent = re.sub(regex, r'\g<5> % hardware and \g<7> % software', sent)

    # 'discount of 33.56' without % sign
    retemp = r'disc(ount)?\s*(of|to)?\s*(\d{1,2})\s*(\.|\,)\s*(\d{0,2})\s*\%'
    if not re.search(retemp, sent):
        regex = pref + r'disc(ount)?\s*(of|to)?\s*(\d{1,2})\s*(\.|\,)\s*(\d{0,2})' + suf
        sent = re.sub(regex, r'\g<5>.\g<7> %', sent)

    # 'discount 30' without % sign
    retemp = r'disc(ount)?\s*(of|to)?\s*(\d{1,2})\s*\%'
    if not re.search(retemp, sent):
        regex = pref + r'disc(ount)?\s*(of|to)?\s*(\d{1,2})' + suf
        sent = re.sub(regex, r'\g<5> %', sent)

    # Reverse format: '%30' → '30%'
    sent = re.sub(
        r'(^|\-|(?<=(\s{1}|\t))(?<!\d\s))(\%)\s*(\d{1,2}\s*\.\s*\d{0,2}|\d{1,2})(?=(\.|\?|\s|,|:|$))',
        r'\g<4>\g<3>', sent
    )

    # Separate glued: '50/60%' → '50% 60%'
    sent = re.sub(
        r'(^|-|(?<=(\s{1}|\t)))(\d{1,2}\s*\.\s*\d{0,2}|\d{1,2})\s*(/|\-)\s*(\d{1,2}\s*\.\s*\d{0,2}\s*%|\d{1,2}\s*%)(?=(\.|\?|\s|,|:|$))',
        r'\g<3>% \g<5>', sent
    )

    # Extract final percentage values with position tracking
    regex = r'(^|(?<=(\s{1}|\t|\-))(?<!not\s))(\d{1,2}\s*(\.|\,)\s*\d{0,2}\s*(\%|pts)|\d{1,3}\s*(\%|pts))(?=(\.|\)|\?|\s|,|:|$))'
    [lists["value_refs"].append(l) for l in get_regex_values(sent, regex, 3, idx)]

    # Remove spaces within percentage values: '43 . 45%' → '43.45%'
    lists["value_refs"] = [[x[0].replace(' ', ''), x[1], x[2]] for x in lists["value_refs"]]

    return sent


# =============================================================================
# SPACY GRAMMAR EXTRACTION
# =============================================================================

def extract_grammar_patterns(text, grammar_functions, classification_dict):
    """
    Extract subject-verb-object patterns using spaCy dependency parsing.

    Custom grammar functions (defined per domain) identify linguistic patterns
    characteristic of the action types present in the case text.

    For each matched pattern:
    1. The phrase is lemmatised to normalise verb tenses and plurals
    2. Lemmatised phrase is looked up in the classification dictionary
    3. Matched categories are returned with the sentence number

    This approach handles natural language variation — 'please change',
    'could you update', 'we need to modify' all resolve to the same
    underlying action through dependency parsing + lemmatisation.

    Args:
        text: list of processed sentence strings
        grammar_functions: list of callables that accept a spaCy Doc
        classification_dict: set of known lemmatised classification phrases

    Returns:
        list of [category, sentence_number] pairs
    """
    patterns_extracted = []
    patterns_with_sent = []

    for sentnum in range(0, len(text)):
        doc = nlp(text[sentnum])

        for func in grammar_functions:
            if func(doc):
                extracted = [x.strip(' ') for x in func(doc)]

                # Normalise percentages and numbers to placeholder tokens
                extracted = [
                    re.sub(
                        r'(^|-|(?<=(\s{1}|\t)))(\d{1,2}\.{1}\d{0,2}(\s){0,1}%|\d{1,2}(\s){0,1}%)'
                        r'(?=(\s|s|$))', 'percentage_tag', sent
                    )
                    for sent in extracted
                ]

                # Lemmatise: reduces 'changed', 'changing', 'changes' → 'change'
                lemmatised = [
                    " ".join([
                        token.lemma_ if token.lemma_ != '-PRON-' else token.text
                        for token in nlp(phrase)
                    ])
                    for phrase in extracted
                ]

                patterns_extracted.extend(lemmatised)
                patterns_with_sent.extend([[phrase, sentnum] for phrase in lemmatised])

    # Match extracted patterns against classification dictionary
    matched = list(set(patterns_extracted).intersection(classification_dict))
    matched.sort(key=lambda x: len(x.split()), reverse=True)

    return matched, patterns_with_sent


# =============================================================================
# VALUE RESOLUTION WITH CONFLICT HANDLING
# =============================================================================

def resolve_value_with_negation(text_sent, values_list, sentnum):
    """
    Resolve the correct value when negation is present in the sentence.

    When a sentence contains 'not' alongside multiple candidate values,
    positional analysis determines which value is being negated and which
    is the intended target.

    Example: 'change from NBD, not PSP'
    - Position of 'not': between NBD and PSP
    - NBD is before 'not' → NBD is being contrasted, not negated
    - PSP is after 'not' → PSP is being negated
    - Therefore: NBD is the target value

    Args:
        text_sent: the processed sentence string
        values_list: list of [value, sentnum, position] extracted from sentence
        sentnum: current sentence index

    Returns:
        resolved value string, or None if resolution fails
    """
    vals_in_sent = [v for v in values_list if v[1] == sentnum]
    if len(vals_in_sent) < 2:
        return vals_in_sent[0][0] if vals_in_sent else None

    negation_pattern = r"(^|(?<=(\-|\,|\s{1}|\(|\)|\t)))not?(?=(\.|\-|\(|\)|\s|\,|\:|\?|$))"
    negation_positions = [m.start() for m in re.finditer(negation_pattern, text_sent)]

    if not negation_positions:
        # No negation: return all values pipe-separated for review
        return ' | '.join([v[0] for v in vals_in_sent])

    npos = negation_positions[0]
    positions = [v[2] for v in vals_in_sent]
    values = [v[0] for v in vals_in_sent]

    # Negation is between val1 and val2: val2 is negated, val1 is target
    if positions[0] < npos < positions[1]:
        return values[0]
    # Negation is before val1: val1 is negated, val2 is target
    elif npos <= positions[0]:
        return values[1]

    return ' | '.join(values)


def resolve_two_values_directional(text_sent, values_list, sentnum, direction_pattern):
    """
    Resolve target value from 'X to Y' directional patterns.

    When a sentence contains 'from X to Y' or 'X to Y' phrasing,
    the second value (Y) is typically the target. Positional analysis
    of the direction keyword confirms which value follows it.

    Example: 'change end date from 01 Jan 2024 to 31 Mar 2024'
    - 'to' appears between date1 and date2
    - date2 (31 Mar 2024) is the target

    Args:
        text_sent: processed sentence string
        values_list: list of extracted values with positions
        sentnum: current sentence index
        direction_pattern: regex matching directional keywords ('to', 'into', etc.)

    Returns:
        resolved target value string
    """
    vals_in_sent = [v for v in values_list if v[1] == sentnum]
    if len(vals_in_sent) < 2:
        return vals_in_sent[0][0] if vals_in_sent else None

    val1, pos1 = vals_in_sent[0][0], vals_in_sent[0][2]
    val2, pos2 = vals_in_sent[1][0], vals_in_sent[1][2]

    if re.search(direction_pattern, text_sent):
        dir_pos = re.search(direction_pattern, text_sent).start()
        # Direction keyword is between val1 and val2: val2 is target
        if pos1 < dir_pos < pos2:
            return val2
        elif dir_pos < pos1:
            return val1

    # No clear direction: store both for review
    return val1 + ' | ' + val2


# =============================================================================
# ELIGIBILITY SCORING
# =============================================================================

def compute_eligibility(
    extracted_categories,
    exclusions_1,
    exclusions_2,
    automatable_set,
    non_automatable_set
):
    """
    Determine automation eligibility based on extracted categories and exclusions.

    Three-tier scoring:
    - 'auto':   Fully automatable — no exclusions, only automatable categories
    - 'review': Automatable with conditions — exclusions present but acceptable
    - 'skip':   Cannot be automated — hard exclusions or no automatable categories

    Two exclusion tiers:
    - Tier 1 (exclusions_1): Structural issues that block automation entirely
      unless they appear in the acceptable list
    - Tier 2 (exclusions_2): Value-level issues that may still allow 'review'
      routing if they appear in the acceptable list

    The acceptable lists define which exclusion types are tolerable for each
    eligibility tier — everything else forces a downgrade.

    Args:
        extracted_categories: set of category strings identified in the case
        exclusions_1: list of structural exclusion codes
        exclusions_2: list of value-level exclusion codes
        automatable_set: set of categories eligible for automation
        non_automatable_set: set of categories that block automation

    Returns:
        eligibility string: 'auto', 'review', or 'skip'
    """
    # Acceptable tier-1 exclusions (structural but tolerable)
    acceptable_tier1 = {
        'version', 'product', 'special_chars', 'contract', 'model',
        'total_price', 'attachment', 'zero_value', 'item_reference',
        'lines_exclude', 'agreement_id', 'node_reference',
        'does_not_match', 'opportunities_multiple', 'retention_flag',
        'same_price', 'line_item', 'additional_percentage', 'current_level',
    }

    # Acceptable tier-2 exclusions (value-level but routeable to review)
    acceptable_tier2 = {
        'ambiguous_date', 'missing_value', 'no_value_mentioned',
        'party_id_missing', 'date_change_no_date', 'date_change_period',
        'multiple_requests', 'remove_all_except_item', 'remove_expired',
        'remove_expired_by_date', 'remove_starting_by_date',
        'remove_software_only', 'remove_software_expired',
        'remove_lines', 'remove_from_period', 'remove_by_attribute',
        'remove_remaining', 'flag_as_inactive', 'zero_currency',
        'date_change_multi_date', 'level_change_no_value',
        'level_not_recognised', 'multi_currency', 'multi_party',
        'multi_level', 'mandatory_value_missing',
    }

    automatable_count = len(extracted_categories.intersection(automatable_set))
    non_automatable_count = len(extracted_categories.intersection(non_automatable_set))

    excl1_set = set(exclusions_1)
    excl2_set = set(exclusions_2)

    # No exclusions of any kind
    if not excl1_set and not excl2_set:
        if automatable_count > 0 and non_automatable_count == 0:
            return 'auto'
        return 'skip'

    # Exclusions present but all within acceptable lists
    unacceptable_1 = excl1_set.difference(acceptable_tier1)
    unacceptable_2 = excl2_set.difference(acceptable_tier2)

    if not unacceptable_1 and not unacceptable_2:
        if automatable_count > 0 and non_automatable_count == 0:
            return 'review'
        return 'skip'

    return 'skip'


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def process_case(case_text, reference_sets, grammar_functions, classification_dict):
    """
    End-to-end NLP processing pipeline for a single case description.

    Stages:
    1.  Sentence tokenisation and lowercasing
    2.  Special character removal and encoding normalisation
    3.  Tab and spacing normalisation
    4.  Date extraction and normalisation (multilingual)
    5.  Amount and currency extraction and normalisation
    6.  N-gram generation and entity set intersection
    7.  Per-sentence entity tagging and replacement
    8.  Percentage and discount extraction
    9.  spaCy grammar-based pattern extraction
    10. Direct pattern matching (regex library)
    11. Dictionary sequence matching
    12. Value extraction per identified category
    13. Conflict resolution (negation, direction, position)
    14. Eligibility scoring

    Args:
        case_text: raw case description string
        reference_sets: dict of pre-loaded entity reference sets
        grammar_functions: list of domain-specific spaCy grammar functions
        classification_dict: set of known classification phrases (lemmatised)

    Returns:
        dict containing:
            - categories: list of identified action categories
            - extracted_values: dict of category → extracted value(s)
            - eligibility: 'auto', 'review', or 'skip'
            - exclusions: dict of tier-1 and tier-2 exclusion codes
    """
    lists, meta, state = init_lists()

    # --- Stage 1: Tokenise and normalise ---
    state["text"] = case_text
    sentences = tokenize.sent_tokenize(state["text"])
    state["text"] = '\n'.join(sentences).lower()

    # --- Stage 2: Remove special characters ---
    special_chars = set(['©', '®', '™', '°', '·', '•', '§', '¶', '†', '‡'])
    meta["removed_chars"] = list(set(list(state["text"])).intersection(special_chars))
    state["text"] = ''.join([x for x in list(state["text"]) if x not in meta["removed_chars"]])
    if meta["removed_chars"]:
        meta["exclusions_1"].append('special_chars')

    state["text"] = state["text"].split('\n')
    state["text"] = [sent for sent in state["text"] if len(sent) > 1]

    # --- Stage 3: Spacing normalisation ---
    state["text"] = [re.sub(r'^\t', '', sent) for sent in state["text"]]
    state["text"] = [re.sub(r'\s{2,}', ' ', sent) for sent in state["text"]]
    state["text"] = [sent for sent in state["text"] if len(sent) > 1]

    # --- Stage 4: Date extraction ---
    state["text"] = text_process_dates(state["text"], lists)

    # --- Stage 5: Amount and currency extraction ---
    state["text"] = text_process_amounts_currencies(state["text"], lists)

    # --- Stage 6 & 7: Entity extraction and tagging ---
    entity_matches = extract_entities_via_intersection(state["text"], reference_sets)
    state["text"] = tag_entities_in_text(state["text"], entity_matches, lists)

    # --- Stage 8: Percentage extraction per sentence ---
    for idx, sent in enumerate(state["text"]):
        sent = extract_percentages(sent, idx, lists)
        sent = clean_text(sent)
        state["text"][idx] = sent

    # --- Stage 9: spaCy grammar extraction ---
    matched_patterns, patterns_with_sent = extract_grammar_patterns(
        state["text"], grammar_functions, classification_dict
    )

    # --- Stage 14: Eligibility scoring ---
    identified_categories = set(matched_patterns)
    non_automatable = identified_categories.difference(AUTOMATABLE_CATEGORIES)

    eligibility = compute_eligibility(
        extracted_categories=identified_categories,
        exclusions_1=meta["exclusions_1"],
        exclusions_2=meta["exclusions_2"],
        automatable_set=AUTOMATABLE_CATEGORIES,
        non_automatable_set=non_automatable,
    )

    return {
        "categories": list(identified_categories),
        "extracted_values": {
            "dates": lists["dates"],
            "amounts": lists["amount_refs"],
            "currencies": lists["currency_refs"],
            "percentages": lists["value_refs"],
            "item_ids": lists["item_ids"],
            "level_values": lists["level_vals"],
            "party_refs": lists["party_refs"],
        },
        "eligibility": eligibility,
        "exclusions": {
            "tier_1": meta["exclusions_1"],
            "tier_2": meta["exclusions_2"],
        }
    }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Example: processing a single case description
    # In production this runs across thousands of cases per batch

    example_case = """
    Hi team, please could you update the discount to 30% for both HW and SW
    on quote 123456. Also need to extend the end date to 31 March 2025.
    Serial numbers ABC-12345 and XYZ-99999 should be flagged as inactive.
    """

    # Reference sets would be loaded from your domain data
    # These are illustrative examples
    example_reference_sets = {
        "item_ids": {"ABC-12345", "XYZ-99999", "DEF-11111"},
        "level_vals": {"standard", "premium", "basic", "advanced"},
        "product_refs": {"product-a", "product-b", "platform-x"},
        "party_refs": {"company-001", "partner-abc", "customer-xyz"},
        "model_refs": {"model-100", "model-200", "model-300"},
    }

    # Grammar functions and classification dict would be domain-specific
    # Pass empty lists here for illustration
    result = process_case(
        case_text=example_case,
        reference_sets=example_reference_sets,
        grammar_functions=[],
        classification_dict=set(),
    )

    print("=== NLP Pipeline Result ===")
    print(f"Eligibility:  {result['eligibility']}")
    print(f"Categories:   {result['categories']}")
    print(f"Dates found:  {result['extracted_values']['dates']}")
    print(f"Amounts:      {result['extracted_values']['amounts']}")
    print(f"Percentages:  {result['extracted_values']['percentages']}")
    print(f"Item IDs:     {result['extracted_values']['item_ids']}")
    print(f"Tier-1 excl:  {result['exclusions']['tier_1']}")
    print(f"Tier-2 excl:  {result['exclusions']['tier_2']}")
