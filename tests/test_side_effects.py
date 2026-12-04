"""
Tests for the side-effect rules (dictionary, negation, improvement, condition
exclusion) in src/side_effect_dictionary.py. Step 04 runs the same regular
expressions in Spark.

Run from the project root (no Spark needed):
    python tests/test_side_effects.py        # or: python -m pytest tests
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from side_effect_dictionary import find_side_effects  # noqa: E402

# (review text, condition, expected categories)
CASES = [
    # plain mentions
    ("I got a blood clot in my lung.", "Birth Control", {"Blood clots"}),
    ("Gained 20 lbs in 3 months and my sex drive is gone.", "Depression",
     {"Weight gain", "Sexual problems"}),
    ("My hair is gone in patches.", "Depression", {"Hair loss"}),
    ("Never had spotting. Heart was racing though.", "Birth Control",
     {"Heart palpitations / chest pain"}),
    # negation
    ("I had no nausea at all and no weight gain.", "Birth Control", set()),
    ("No nausea, but terrible headaches every day.", "Birth Control", {"Headache"}),
    ("I didn't have any weight gain but my hair is falling out.", "Depression", {"Hair loss"}),
    # complaints that start with a negation word
    ("I have no sex drive and no energy.", "Birth Control",
     {"Fatigue / drowsiness", "Sexual problems"}),
    ("I could not sleep and had vivid dreams.", "Depression", {"Insomnia / sleep problems"}),
    ("I was not able to sleep and felt suicidal.", "Depression",
     {"Insomnia / sleep problems", "Suicidal thoughts"}),
    # improvement: verb before the symptom
    ("It cleared my acne completely.", "Birth Control", set()),
    ("It cleared up my skin but I gained 15 pounds.", "Birth Control", {"Weight gain"}),
    ("Helped with my anxiety and mood swings, but I had dry mouth.", "Depression", {"Dry mouth"}),
    ("It relieved my headaches. Made me so tired.", "Pain", {"Fatigue / drowsiness"}),
    # improvement: symptom before the verb
    ("My acne cleared up but I gained 15 pounds and my mood swings are terrible.",
     "Birth Control", {"Weight gain", "Depression / mood swings"}),
    ("The headaches went away after a week. Still very dizzy.", "Depression", {"Dizziness"}),
    ("I gained weight but acne cleared up.", "Birth Control", {"Weight gain"}),
    ("Terrible headaches and my anxiety is gone.", "Pain", {"Headache"}),
    ("The nausea went away but the insomnia did not.", "Depression",
     {"Insomnia / sleep problems"}),
    # the condition being treated is not a side effect
    ("My anxiety is much better.", "Anxiety", set()),
    ("This made my anxiety worse.", "Depression", {"Anxiety / nervousness"}),
    ("Lost 30 pounds in two months!", "Weight Loss", set()),
    ("Lost 30 pounds in two months!", "Bipolar Disorder", {"Weight loss"}),
]


def test_cases():
    failures = []
    for text, condition, expected in CASES:
        got = set(find_side_effects(text, condition))
        if got != expected:
            failures.append(f"{text!r} ({condition}): got {sorted(got)}, expected {sorted(expected)}")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    bad = 0
    for text, condition, expected in CASES:
        got = set(find_side_effects(text, condition))
        ok = got == expected
        bad += not ok
        print(("OK  " if ok else "FAIL"), f"[{condition}] {text}  ->  {sorted(got)}"
              + ("" if ok else f"   expected {sorted(expected)}"))
    print(f"\n{len(CASES) - bad} of {len(CASES)} passed")
    sys.exit(1 if bad else 0)
