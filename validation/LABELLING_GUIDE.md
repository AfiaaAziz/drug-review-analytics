# Labelling guide: side-effect validation

Two people label independently. Do not discuss rows until both have finished.

## Who labels what

- `precision_sample.csv`: **both** fill rows 1-30 (agreement check).
  Then person A fills `label_A` for rows 31-153, and person B fills
  `label_B` for rows 154-276.
- `recall_sample.csv`: split the rows in half. Use `true_codes_A` or
  `true_codes_B` for your rows. If there is time, both label rows 1-20.

## What counts as a side effect

A side effect is a symptom that the reviewer says **they (or the patient they write
about) had while taking or after taking THIS drug**. It does not have to be caused by
the drug for certain; the reviewer only has to report it.

These are **not** side effects (label 0, or leave the code out):
- a symptom that is the reason for taking the drug ("I take it for my anxiety")
- a symptom that existed **before** the drug and did not get worse
- a symptom the reviewer did **not** have ("no nausea", "I was afraid of weight gain")
- an improvement ("my acne cleared up")
- a side effect of **another** drug they took earlier
- general statements ("this drug can cause headaches in some people")

## Precision file (`precision_sample.csv`)

Read `snippet` (NEG / IMP mark words hidden by the negation / improvement rules).
Write **1** if the matched words describe a side effect of the category in
`category` as defined above, otherwise **0**. If the snippet is not enough to decide,
write **0** and add a short note in `notes`.

## Recall file (`recall_sample.csv`)

Read the whole `review`. In `true_codes_A` / `true_codes_B`, write the code of
**every** category the reviewer reports as a side effect (codes in
`side_effect_codes.csv`), separated by commas, for example `4, 9`.
Write **0** if the review reports no side effect. Leave the cell **empty**
only if you did not label the row.

Use only the 23 categories. A symptom that fits no category (e.g. "blurred vision")
goes in `notes`, not in the codes.

Save as CSV (UTF-8). In Excel: File > Save As > "CSV UTF-8".
