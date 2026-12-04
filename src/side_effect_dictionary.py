"""
side_effect_dictionary.py
-------------------------
The side-effect dictionary used by step 04 (Spark) and by the dashboard's
live review analyzer (plain Python). It has no Spark import, so both can use it.

Each category has:
  * terms              regular-expression fragments, matched as whole words
                       on the lower-case review text
  * exclude_conditions if the review's CONDITION matches one of these, the
                       category is not counted for that review, because the
                       words describe the illness being treated, not a side
                       effect (e.g. "anxiety" in a review for Anxiety, or
                       "weight loss" in a review for Weight Loss)

Negation rule:
  A negation word (no, not, never, without, didn't, ...) hides the next
  1-4 words of the same sentence, so "no nausea" or "didn't have any weight
  gain" are NOT counted. The window stops at . ! ? ; and at contrast words
  (but, however, ...), so in "no nausea, but bad headaches" only nausea is
  hidden. Phrases that are complaints although they start with a negation
  ("no sex drive", "no energy", "not able to sleep") are kept.

Improvement rule:
  "cleared my acne", "helped with my anxiety", "relieved my headaches" mean
  the drug worked; the words after such verbs are hidden in the same way.
  The reverse order is handled too: "my acne cleared up", "headaches went away".

Limits (also discussed in the report):
  * a dictionary cannot tell "this drug gave me acne" from "this drug cleared
    my acne"; that is why matches are checked by hand on a random sample
    (outputs/side_effect_samples.csv) to estimate precision
  * patients often mention old symptoms or other drugs they took before
"""

import re

# All patterns use only non-capturing groups (?:...) so they can be embedded
# inside other patterns. Apostrophes may be ' or the typographic ’ or missing.
A = "['’]?"

SIDE_EFFECTS = {
    "Weight gain": {
        "terms": [
            r"weight gain(?:ed|ing)?",
            r"gain(?:ed|ing)? (?:(?:so much|a lot of|some|more|too much) )?weight",
            r"gain(?:ed|ing)? (?:about |almost |over |like )?\d+ ?(?:lbs?|pounds|kg|kilos)",
            r"put on (?:(?:so much|a lot of|some|more) )?weight",
            r"put on (?:about |almost |over |like )?\d+ ?(?:lbs?|pounds|kg|kilos)",
            r"weight went up",
        ],
        "exclude_conditions": [],
    },
    "Weight loss": {
        "terms": [
            r"weight loss",
            r"lost (?:(?:so much|a lot of|some|too much) )?weight",
            r"lost (?:about |almost |over |like )?\d+ ?(?:lbs?|pounds|kg|kilos)",
            r"losing weight",
        ],
        "exclude_conditions": ["weight", "obesity"],
    },
    "Nausea / vomiting": {
        "terms": [r"nausea", r"nause(?:ous|ated|ating)", r"vomit(?:ing|ed|s)?",
                  r"throw(?:ing)? up", r"threw up", r"queasy", r"sick to my stomach"],
        "exclude_conditions": ["nausea", "vomiting", "motion sickness", "gastroparesis"],
    },
    "Headache": {
        "terms": [r"headaches?", r"migraines?"],
        "exclude_conditions": ["headache", "migraine"],
    },
    "Fatigue / drowsiness": {
        "terms": [r"tired(?:ness)?", r"fatigue[ds]?", r"drows(?:y|iness)",
                  r"exhaust(?:ed|ion)", r"letharg(?:ic|y)", r"sleepy", r"grogg(?:y|iness)",
                  r"no energy", r"zombie"],
        # for sleep medicines drowsiness is the intended effect
        "exclude_conditions": ["insomnia", "sleep", "narcolepsy", "fatigue"],
    },
    "Insomnia / sleep problems": {
        "terms": [r"insomnia", rf"can{A}t sleep", rf"couldn{A}t sleep", rf"didn{A}t sleep",
                  r"cannot sleep", r"could not sleep", r"not able to sleep", r"unable to sleep",
                  r"trouble (?:falling |staying )?(?:asleep|sleeping)", r"no sleep",
                  r"sleepless(?:ness)?", r"nightmares?",
                  r"(?:vivid|strange|weird|crazy|bad) dreams?"],
        "exclude_conditions": ["insomnia", "sleep", "narcolepsy"],
    },
    "Dizziness": {
        "terms": [r"dizzy", r"dizziness", r"light[- ]?headed(?:ness)?", r"vertigo"],
        "exclude_conditions": ["vertigo", "dizziness", "meniere"],
    },
    "Anxiety / nervousness": {
        "terms": [r"anxiety", r"anxious", r"panic attacks?", r"nervous(?:ness)?",
                  r"jitter(?:y|s|iness)", r"restless(?:ness)?", r"agitat(?:ed|ion)", r"on edge"],
        "exclude_conditions": ["anxiety", "panic", "stress", "agitation", "obsessive",
                               "ptsd", "post traumatic", "restless"],
    },
    "Depression / mood swings": {
        "terms": [r"depressed", r"depression", r"mood swings?", r"mood changes",
                  r"moody", r"irritab(?:le|ility)", r"crying", r"emotional", r"sad(?:ness)?"],
        "exclude_conditions": ["depress", "bipolar", "mood", "dysthymi",
                               "premenstrual dysphoric", "schizoaffective"],
    },
    "Suicidal thoughts": {
        "terms": [r"suicidal", r"suicide", r"kill myself", r"end my life",
                  r"self[- ]harm", r"wanted to die", r"want to die"],
        "exclude_conditions": [],
    },
    "Sexual problems": {
        "terms": [r"sex drive", r"libido", r"erectile", r"impoten(?:t|ce)", r"orgasms?",
                  r"vaginal dryness", r"low desire",
                  r"sexual(?:ly)? (?:side effects?|dysfunction|problems|issues)"],
        "exclude_conditions": ["erectile", "libido", "sexual", "orgasm", "ejaculation"],
    },
    "Rash / itching": {
        "terms": [r"rash(?:es)?", r"hives", r"itch(?:y|ing|iness|es)?"],
        "exclude_conditions": ["rash", "itch", "urticaria", "hives", "dermatitis",
                               "eczema", "psoriasis", "pruritus"],
    },
    "Acne / breakouts": {
        "terms": [r"acne", r"break ?outs?", r"broke out", r"breaking out",
                  r"pimples?", r"zits?", r"cystic"],
        "exclude_conditions": ["acne", "rosacea"],
    },
    "Hair loss": {
        "terms": [r"hair loss",
                  r"(?:losing|lost|lose) (?:my |so much |a lot of )?hair",
                  r"hair (?:is |was |started )?(?:falling|fell) out",
                  r"thinning (?:of my )?hair", r"hair (?:is |was )?thinning", r"hair (?:is|was) gone",
                  r"bald(?:ing)?"],
        "exclude_conditions": ["alopecia", "hair"],
    },
    "Dry mouth": {
        "terms": [r"dry mouth", r"cotton ?mouth",
                  r"mouth (?:is |was |gets |got )?(?:so |very |really )?dry",
                  r"thirsty", r"thirst", r"dehydrated"],
        "exclude_conditions": ["dry mouth", "xerostomia", "sjogren"],
    },
    "Digestive problems": {
        "terms": [r"diarrh(?:ea|oea)", r"constipat(?:ed|ion)",
                  r"stomach (?:aches?|pains?|cramps?|upset|issues|problems)",
                  r"upset stomach", r"stomachaches?", r"bloat(?:ed|ing)",
                  r"gas", r"gassy", r"indigestion", r"heartburn", r"acid reflux"],
        "exclude_conditions": ["constipation", "diarrh", "bowel", "ibs", "crohn", "colitis",
                               "gerd", "reflux", "indigestion", "dyspepsia", "gas", "ulcer",
                               "colonoscopy", "heartburn"],
    },
    "Irregular bleeding / spotting": {
        "terms": [r"spotting", r"breakthrough bleeding", r"bleeding", r"bled",
                  r"heavy periods?", r"irregular (?:periods?|bleeding)"],
        "exclude_conditions": ["bleeding", "menorrhagia", "uterine"],
    },
    "Heart palpitations / chest pain": {
        "terms": [r"palpitations?",
                  r"(?:heart|pulse) (?:was |is |started |kept )?(?:racing|pounding)",
                  r"racing heart", r"(?:rapid|fast|irregular) (?:heart ?(?:beat|rate)|pulse)",
                  r"chest pains?", r"chest tightness", r"tachycardia"],
        "exclude_conditions": ["angina", "tachycardia", "arrhythmia", "fibrillation",
                               "chest pain", "heart"],
    },
    "Memory / concentration problems": {
        "terms": [r"memory loss", r"memory (?:problems|issues)",
                  r"forget(?:ful|fulness|ting things)", r"brain fog", r"foggy",
                  r"confus(?:ed|ion)",
                  rf"(?:can{A}t|couldn{A}t|cannot|trouble|hard to) "
                  r"(?:concentrate|concentrating|focus|focusing|think)"],
        "exclude_conditions": ["adhd", r"add\b", "dementia", "alzheimer", "cognitive"],
    },
    "Sweating / hot flashes": {
        "terms": [r"sweat(?:ing|s|y)?", r"hot flash(?:es)?", r"hot flushes"],
        "exclude_conditions": ["menopaus", "hot flash", "hyperhidrosis", "sweat"],
    },
    "Allergic reaction / swelling": {
        "terms": [r"allergic reactions?", r"swell(?:ing|ed)", r"swollen", r"anaphyla\w*"],
        "exclude_conditions": ["allerg", "urticaria", "angioedema", "anaphyla",
                               "edema", "swelling"],
    },
    "Blood clots": {
        "terms": [r"blood clots?", r"dvt", r"deep vein thrombosis",
                  r"pulmonary embol\w*", r"embolism", r"clots? in my (?:lungs?|legs?)"],
        "exclude_conditions": ["thrombo", "embol", "dvt", "clot", "fibrillation", "stroke"],
    },
    "Muscle / joint pain": {
        "terms": [r"muscle (?:pains?|aches?|cramps?|spasms?|weakness|soreness)",
                  r"(?:joint|leg|back) pains?", r"body aches?", r"achy", r"aching",
                  r"leg cramps?"],
        "exclude_conditions": ["pain", "arthritis", "fibromyalgia", "spasm", "myalgia",
                               "gout", "cramp", "back"],
    },
}

# --- negation ---------------------------------------------------------------
NEGATION_WORDS = (r"no|not|never|without|nor|zero|"
                  rf"(?:did|do|does|have|has|had|was|were|is|are|wo)n{A}t")
# a negation word directly followed by one of these is a complaint, not a denial
NEGATION_EXCEPTIONS = (r"sleep|slept|able|stop|stopped|sex|libido|appetite|energy|"
                       r"desire|interest|motivation|emotions?")
# words that end the negation window early
NEGATION_BREAKS = r"but|however|except|although|though|until|then"

NEGATION_PATTERN = (
    rf"\b(?:{NEGATION_WORDS})\b(?!\s+(?:{NEGATION_EXCEPTIONS})\b)"
    rf"(?:\s+(?!(?:{NEGATION_BREAKS})\b)[^\s.!?;]+){{1,4}}"
)
NEGATION_MASK = " NEG "

# --- improvement phrases ------------------------------------------------------
# "cleared my acne", "helped with my anxiety", "relieved my headaches" describe
# the drug WORKING, not a side effect: the 1-2 words after such a verb (plus
# my/the/all/of) are hidden the same way as a negation.
IMPROVEMENT_PATTERN = (
    r"\b(?:clear(?:ed|s|ing)?(?: up)?|(?:got|get|gets|getting) rid of|"
    r"help(?:ed|s)?(?: with)?|improv(?:ed|es)|reduc(?:ed|es)|reliev(?:ed|es)|"
    r"cur(?:ed|es)|fix(?:ed|es)|eliminat(?:ed|es)|treat(?:ed|s))\b"
    r"(?:\s+(?:my|the|all|of|her|his|me|with))*"
    rf"(?:\s+(?!(?:{NEGATION_BREAKS})\b)[^\s.!?;]+){{1,2}}"
)
# The same idea with the symptom BEFORE the verb: "my acne cleared up",
# "the headaches went away", "anxiety is gone" (hides up to 2 words before the verb).
#  * it runs BEFORE IMPROVEMENT_PATTERN, and skips verbs that are followed by an
#    object ("it cleared my acne"), which IMPROVEMENT_PATTERN handles
#  * "sex drive / libido / hair / energy ... is gone" is a complaint, so those
#    words are never hidden
LOSS_WORDS = r"sex|drive|libido|appetite|energy|desire|interest|motivation|emotions?|hair|memory"
IMPROVEMENT_AFTER_PATTERN = (
    rf"(?:\b(?!(?:{NEGATION_BREAKS}|{LOSS_WORDS})\b)[^\s.!?;]+\s+){{1,2}}"
    r"(?:cleared(?: up)?|clearing up|went away|go(?:es)? away|disappeared|"
    r"(?:is|are|was|were|has|have|had|got) (?:all |completely )?(?:gone|better|improved|cleared(?: up)?)|"
    r"improved|got better|subsided)\b"
    r"(?!\s+(?:my|the|her|his|all|up|me|them|it)\b)"
)
IMPROVEMENT_MASK = " IMP "


def slug(category: str) -> str:
    """'Nausea / vomiting' -> 'se_nausea_vomiting' (safe Spark column name)."""
    return "se_" + re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")


def term_pattern(category: str) -> str:
    """One regex that matches any term of the category as whole words."""
    return r"\b(?:" + "|".join(SIDE_EFFECTS[category]["terms"]) + r")\b"


def exclusion_pattern(category: str):
    """Regex for conditions where the category is not counted (or None)."""
    words = SIDE_EFFECTS[category]["exclude_conditions"]
    return (r"\b(?:" + "|".join(words) + ")") if words else None


def is_excluded(category: str, condition) -> bool:
    pat = exclusion_pattern(category)
    return bool(pat and condition and re.search(pat, str(condition).lower()))


def mask_negations(text: str) -> str:
    """Hide negated and 'improvement' phrases (same order as in step 04)."""
    text = re.sub(NEGATION_PATTERN, NEGATION_MASK, text.lower())
    text = re.sub(IMPROVEMENT_AFTER_PATTERN, IMPROVEMENT_MASK, text)
    return re.sub(IMPROVEMENT_PATTERN, IMPROVEMENT_MASK, text)


def find_side_effects(text: str, condition=None):
    """
    Plain-Python version of the step-04 logic, for the dashboard.
    Returns {category: matched phrase} for every category found.
    """
    masked = mask_negations(text)
    found = {}
    for cat in SIDE_EFFECTS:
        if is_excluded(cat, condition):
            continue
        m = re.search(term_pattern(cat), masked)
        if m:
            found[cat] = m.group(0)
    return found
