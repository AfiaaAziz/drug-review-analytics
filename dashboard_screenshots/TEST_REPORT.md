# Black-box test report: MedPulse Analytics dashboard (Drug Review Analytics)

**Date:** 4 December 2026
**App under test:** `app/dashboard.py` + `app/ui_components.py` (Streamlit, redesigned UI), served from the
Ubuntu VM at `http://192.168.182.129:8501`
**Code version:** git commit `8164b84`; result tables from the final pipeline run (commit `e858408`)
**How it was tested:** an automated browser (Playwright driving Google Chrome, 1440x900 desktop and a
390x844 phone screen) used the app like a person would: it opened every page from the sidebar, every
sub-tab, changed every control, downloaded the CSV, and typed many kinds of review text into the live
analyzer. It only looked at what appears on the screen (black-box testing), checked for error boxes and
browser console errors, and took a screenshot at each step.

## Summary

| | |
|---|---|
| Checks run | 94 |
| Passed | 94 |
| Failed | 0 |
| Crashes / Python errors on screen | 0 |
| Browser console errors | 0 |
| Axis labels cut off | 0 (all charts checked) |
| First page load | 6.4s |

## Observations (not bugs, worth knowing for the demo / viva)

- **The "Mixed example" preset is scored NEGATIVE** (P(positive) = 0.34), not "uncertain": the
  negative parts ("gained 15 pounds", "mood swings are terrible") outweigh "acne cleared up". This is
  the model's real output.
- **Model is unsure on mixed sentences.** "My depression is much better now but I get headaches
  sometimes" gets P(positive) = 0.52, shown as UNCERTAIN. The side-effect rule works: only *Headache*
  is found; *depression* is not counted because Depression was chosen as the condition.
- **Sarcasm** ("Oh great, another pill that does absolutely nothing. Just wonderful.") is shown as
  UNCERTAIN (P = 0.45): the model reads "great" and "wonderful" as positive. A known limit of
  word-based models.
- **Repeated text pushes the model to extremes.** One sentence repeated 350 times (about 6,000 words)
  gets P(positive) = 1.00 and rating 10.0, because TF-IDF counts are not normalised for length. The
  Spark model behaves the same way (the dashboard scorer matches Spark).
- **Condition not chosen → the condition can be counted as a side effect.** In the long review about
  back pain with no condition selected, "back pain" is listed under *Muscle / joint pain*. With the
  condition selected the rule removes it (see the Depression case above).
- **Text with no known words** (gibberish, numbers, Urdu, a single word) gives P around 0.47 and the
  app shows a warning that the prediction is not reliable.
- **HTML / script text** is shown as plain text: no script ran and no pop-up opened; the side-effect
  pills are escaped too.
- The Trends condition list accepts at most 4 conditions; removing all of them shows a message instead
  of an empty chart.
- **Times in the live-analyzer rows are test waiting times, not app speed.** The test waits until the
  screen changes; when an input gives exactly the same result as the one before (gibberish, numbers and Urdu all give
  P = 0.47) nothing changes and the test waits its full 12 s, hence 14.3 s in the numbers and Urdu rows.

## All checks

| # | Section | Test | Input | Expected | Actual | Result | Screenshot |
|---|---|---|---|---|---|---|---|
| 1 | General | App loads | http://192.168.182.129:8501 | loads in &lt; 15 s, title set | 6.4s, title 'MedPulse Analytics · Drug Reviews' | **PASS** |  |
| 2 | General | Sidebar: all 8 pages listed | - | 8 navigation items | 8: ['Executive Overview', 'ML Model Benchmarks', 'Condition Topics (LDA)', 'Side-Effect Intelligence', 'Drug Comparison & Risk', 'Temporal Trends (2008–17)', 'Live Review Analyzer', 'Methodology & Ethics'] | **PASS** |  |
| 3 | General | Fonts loaded (Inter + Material Symbols icons) | - | both loaded | Inter=True, icons=True | **PASS** |  |
| 4 | Navigation | Open page from sidebar | Executive Overview | page header shown + item highlighted | header '215k patient reviews at a glance', highlighted 'Executive Overview', errors=[] | **PASS** |  |
| 5 | Navigation | Open page from sidebar | ML Model Benchmarks | page header shown + item highlighted | header 'Predicting the rating from the review text', highlighted 'ML Model Benchmarks', errors=[] | **PASS** |  |
| 6 | Navigation | Open page from sidebar | Condition Topics (LDA) | page header shown + item highlighted | header 'What patients write about, per condition', highlighted 'Condition Topics (LDA)', errors=[] | **PASS** |  |
| 7 | Navigation | Open page from sidebar | Side-Effect Intelligence | page header shown + item highlighted | header 'Side-effect mentions in 128k distinct reviews', highlighted 'Side-Effect Intelligence', errors=[] | **PASS** |  |
| 8 | Navigation | Open page from sidebar | Drug Comparison & Risk | page header shown + item highlighted | header 'Comparing drugs for the same condition', highlighted 'Drug Comparison & Risk', errors=[] | **PASS** |  |
| 9 | Navigation | Open page from sidebar | Temporal Trends (2008–17) | page header shown + item highlighted | header 'How reviews changed over ten years', highlighted 'Temporal Trends (2008–17)', errors=[] | **PASS** |  |
| 10 | Navigation | Open page from sidebar | Live Review Analyzer | page header shown + item highlighted | header 'Score a review in real time', highlighted 'Live Review Analyzer', errors=[] | **PASS** |  |
| 11 | Navigation | Open page from sidebar | Methodology & Ethics | page header shown + item highlighted | header 'How the results were made, and their limits', highlighted 'Methodology & Ethics', errors=[] | **PASS** |  |
| 12 | Overview | Executive Overview page | - | renders without errors, &gt;= 4 charts | 4 charts, 0 errors | **PASS** | [01_overview_full.png](01_overview/01_overview_full.png) |
| 13 | Overview | Executive Overview page - axis labels readable | - | no tick/axis label cut off | 0 of 60 labels cut off | **PASS** | [01_overview_full.png](01_overview/01_overview_full.png) |
| 14 | Overview | KPI cards fully visible | - | 5 cards, nothing cut off | {'RAW REVIEWS': '215,063', 'AFTER CLEANING': '212,698', 'TRAIN SET': '111,167', 'TEST SET': '16,065', 'YEARS COVERED': '10'}, cut off=[] | **PASS** | [01_overview_full.png](01_overview/01_overview_full.png) |
| 15 | Overview | 'Show data' tables open | click every expander | a table under each chart | 4 tables | **PASS** | [02_overview_data_tables.png](01_overview/02_overview_data_tables.png) |
| 16 | Models | Sub-tab 1: Data leakage impact | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [01_leakage.png](02_models/01_leakage.png) |
| 17 | Models | Sub-tab 1: Data leakage impact - axis labels readable | - | no tick/axis label cut off | 0 of 9 labels cut off | **PASS** | [01_leakage.png](02_models/01_leakage.png) |
| 18 | Models | Leakage chart: switch metric | Macro F1 | chart redraws, no error | errors=[] | **PASS** | [02_leakage_macro_f1.png](02_models/02_leakage_macro_f1.png) |
| 19 | Models | Sub-tab 2: Tuned 3-class models | - | renders without errors, &gt;= 2 charts | 3 charts, 0 errors | **PASS** | [03_tuned_models.png](02_models/03_tuned_models.png) |
| 20 | Models | Sub-tab 2: Tuned 3-class models - axis labels readable | - | no tick/axis label cut off | 0 of 26 labels cut off | **PASS** | [03_tuned_models.png](02_models/03_tuned_models.png) |
| 21 | Models | Sub-tab 3: Binary & regression | open expanders | KPI cards + tables, no error | {'BINARY ACCURACY (TEST)': '0.860', 'BINARY ROC-AUC (TEST)': '0.919', 'RATING REGRESSION RMSE (1–10)': '2.45', 'RATING REGRESSION R²': '0.447'}, cut off=[], 3 tables | **PASS** | [05_binary_regression.png](02_models/05_binary_regression.png) |
| 22 | Models | Sub-tab 4: Top predictive words | - | renders without errors, &gt;= 2 charts | 3 charts, 0 errors | **PASS** | [06_top_words.png](02_models/06_top_words.png) |
| 23 | Models | Sub-tab 4: Top predictive words - axis labels readable | - | no tick/axis label cut off | 0 of 47 labels cut off | **PASS** | [06_top_words.png](02_models/06_top_words.png) |
| 24 | Topics | Condition list | - | 8 conditions | 8: ['Birth Control', 'Depression', 'Pain', 'Anxiety', 'Acne', 'Insomnia', 'Bipolar Disorder', 'Weight Loss'] | **PASS** |  |
| 25 | Topics | Topics per condition | Birth Control | topic charts, no error | 3 charts, errors=[] | **PASS** | [01_birth_control.png](03_topics/01_birth_control.png) |
| 26 | Topics | Topics per condition | Depression | topic charts, no error | 3 charts, errors=[] | **PASS** | [02_depression.png](03_topics/02_depression.png) |
| 27 | Topics | Topics per condition | Pain | topic charts, no error | 3 charts, errors=[] | **PASS** | [03_pain.png](03_topics/03_pain.png) |
| 28 | Topics | Topics per condition | Anxiety | topic charts, no error | 3 charts, errors=[] | **PASS** | [04_anxiety.png](03_topics/04_anxiety.png) |
| 29 | Topics | Topics per condition | Acne | topic charts, no error | 3 charts, errors=[] | **PASS** | [05_acne.png](03_topics/05_acne.png) |
| 30 | Topics | Topics per condition | Insomnia | topic charts, no error | 3 charts, errors=[] | **PASS** | [06_insomnia.png](03_topics/06_insomnia.png) |
| 31 | Topics | Topics per condition | Bipolar Disorder | topic charts, no error | 3 charts, errors=[] | **PASS** | [07_bipolar_disorder.png](03_topics/07_bipolar_disorder.png) |
| 32 | Topics | Topics per condition | Weight Loss | topic charts, no error | 3 charts, errors=[] | **PASS** | [08_weight_loss.png](03_topics/08_weight_loss.png) |
| 33 | Topics | k = 5 comparison view | k = 5 | 5 topic charts | 5 charts, errors=[] | **PASS** | [09_k5_comparison.png](03_topics/09_k5_comparison.png) |
| 34 | Topics | Sub-tab: How k was chosen | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [10_how_k_was_chosen.png](03_topics/10_how_k_was_chosen.png) |
| 35 | Topics | Sub-tab: How k was chosen - axis labels readable | - | no tick/axis label cut off | 0 of 10 labels cut off | **PASS** | [10_how_k_was_chosen.png](03_topics/10_how_k_was_chosen.png) |
| 36 | Side effects | Sub-tab: Frequency & rating impact | - | renders without errors, &gt;= 2 charts | 2 charts, 0 errors | **PASS** | [01_frequency.png](04_side_effects/01_frequency.png) |
| 37 | Side effects | Sub-tab: Frequency & rating impact - axis labels readable | - | no tick/axis label cut off | 0 of 53 labels cut off | **PASS** | [01_frequency.png](04_side_effects/01_frequency.png) |
| 38 | Side effects | Sub-tab: By condition (heatmap) | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [02_by_condition.png](04_side_effects/02_by_condition.png) |
| 39 | Side effects | Sub-tab: By condition (heatmap) - axis labels readable | - | no tick/axis label cut off | 0 of 38 labels cut off | **PASS** | [02_by_condition.png](04_side_effects/02_by_condition.png) |
| 40 | Side effects | Sub-tab: Co-occurrence | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [03_cooccurrence.png](04_side_effects/03_cooccurrence.png) |
| 41 | Side effects | Sub-tab: Co-occurrence - axis labels readable | - | no tick/axis label cut off | 0 of 46 labels cut off | **PASS** | [03_cooccurrence.png](04_side_effects/03_cooccurrence.png) |
| 42 | Side effects | Sub-tab: Dictionary & validation | open expanders | tables shown | 2 tables, errors=[] | **PASS** | [04_dictionary_validation.png](04_side_effects/04_dictionary_validation.png) |
| 43 | Drug comparison | Default (CI forest plot) | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [01_default.png](05_drug_comparison/01_default.png) |
| 44 | Drug comparison | Default (CI forest plot) - axis labels readable | - | no tick/axis label cut off | 0 of 22 labels cut off | **PASS** | [01_default.png](05_drug_comparison/01_default.png) |
| 45 | Drug comparison | KPI cards | - | 4 cards, nothing cut off | {'DRUGS COMPARED': '16', 'REVIEWS (CONDITION)': '19,524', 'AVERAGE RATING (CONDITION)': '6.08', 'REVIEWS MENTIONING A SIDE EFFECT': '84.3%'}, cut off=[] | **PASS** |  |
| 46 | Drug comparison | Change condition | Depression | CI chart for that condition | 1 charts, errors=[] | **PASS** | [02_depression.png](05_drug_comparison/02_depression.png) |
| 47 | Drug comparison | Change condition | Pain | CI chart for that condition | 1 charts, errors=[] | **PASS** | [03_pain.png](05_drug_comparison/03_pain.png) |
| 48 | Drug comparison | Change condition | Insomnia | CI chart for that condition | 1 charts, errors=[] | **PASS** | [04_insomnia.png](05_drug_comparison/04_insomnia.png) |
| 49 | Drug comparison | Change condition | Rosacea | CI chart for that condition | 1 charts, errors=[] | **PASS** | [05_rosacea.png](05_drug_comparison/05_rosacea.png) |
| 50 | Drug comparison | Toggle brand/generic listings | Birth Control, toggle ON | more listings shown, no error | KPIs before {'DRUGS COMPARED': '16', 'REVIEWS (CONDITION)': '19,524', 'AVERAGE RATING (CONDITION)': '6.08', 'REVIEWS MENTIONING A SIDE EFFECT': '84.3%'} -&gt; after {'DRUGS COMPARED': '85', 'REVIEWS (CONDITION)': '19,524', 'AVERAGE RATING (CONDITION)': '6.08', 'REVIEWS MENTIONING A SIDE EFFECT': '84.3%'}, errors=[] | **PASS** | [06_listings_separately.png](05_drug_comparison/06_listings_separately.png) |
| 51 | Drug comparison | Slider to maximum (edge case) | min reviews = 500 | few/no drugs, a message instead of an error | 1 charts, errors=[] | **PASS** | [07_slider_max.png](05_drug_comparison/07_slider_max.png) |
| 52 | Drug comparison | Sub-tab: Effectiveness vs risk (quadrant) | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [08_quadrant.png](05_drug_comparison/08_quadrant.png) |
| 53 | Drug comparison | Sub-tab: Effectiveness vs risk (quadrant) - axis labels readable | - | no tick/axis label cut off | 0 of 13 labels cut off | **PASS** | [08_quadrant.png](05_drug_comparison/08_quadrant.png) |
| 54 | Drug comparison | Sub-tab: Side-effect profile | - | renders without errors, &gt;= 1 charts | 1 charts, 0 errors | **PASS** | [09_side_effect_profile.png](05_drug_comparison/09_side_effect_profile.png) |
| 55 | Drug comparison | Sub-tab: Side-effect profile - axis labels readable | - | no tick/axis label cut off | 0 of 39 labels cut off | **PASS** | [09_side_effect_profile.png](05_drug_comparison/09_side_effect_profile.png) |
| 56 | Drug comparison | Download CSV button | click | a CSV file with rows | 'drug_comparison_Birth_Control.csv', header 'condition,drugName,product_group,is_representative,n_reviews...', 16 rows | **PASS** | [10_data_table.png](05_drug_comparison/10_data_table.png) |
| 57 | Trends | Default (By condition) | - | renders without errors, &gt;= 4 charts | 4 charts, 0 errors | **PASS** | [01_default.png](06_trends/01_default.png) |
| 58 | Trends | Default (By condition) - axis labels readable | - | no tick/axis label cut off | 0 of 46 labels cut off | **PASS** | [01_default.png](06_trends/01_default.png) |
| 59 | Trends | Change measure | Average rating | line chart redraws | errors=[] | **PASS** |  |
| 60 | Trends | Change measure | % positive | line chart redraws | errors=[] | **PASS** | [02_measure_2.png](06_trends/02_measure_2.png) |
| 61 | Trends | Change measure | % mentioning a side effect | line chart redraws | errors=[] | **PASS** | [02_measure_3.png](06_trends/02_measure_3.png) |
| 62 | Trends | Change measure | Words per review | line chart redraws | errors=[] | **PASS** |  |
| 63 | Trends | Change measure | Reviews | line chart redraws | errors=[] | **PASS** |  |
| 64 | Trends | Remove ALL conditions (edge case) | empty selection | a clear message instead of an empty chart, no error | 0 selected, message shown=True, errors=[] | **PASS** | [04_no_conditions.png](06_trends/04_no_conditions.png) |
| 65 | Trends | Add 5 conditions one by one (limit is 4) | ['Birth Control', 'Depression', 'Pain', 'Anxiety', 'Acne'] | at most 4 accepted | 4 selected, errors=[] | **PASS** | [05_four_conditions.png](06_trends/05_four_conditions.png) |
| 66 | Trends | Sub-tab: By drug | - | renders without errors, &gt;= 4 charts | 4 charts, 0 errors | **PASS** | [06_by_drug.png](06_trends/06_by_drug.png) |
| 67 | Trends | Sub-tab: By drug - axis labels readable | - | no tick/axis label cut off | 0 of 43 labels cut off | **PASS** | [06_by_drug.png](06_trends/06_by_drug.png) |
| 68 | Trends | By drug: change condition | Depression | drug lines for Depression | 4 charts, errors=[] | **PASS** | [07_by_drug_depression.png](06_trends/07_by_drug_depression.png) |
| 69 | Live analyzer | Default state | - | empty-state hint, no prediction | empty-state shown=True, prediction={} | **PASS** | [01_default.png](07_live_analyzer/01_default.png) |
| 70 | Live analyzer | Preset | Mixed example | diagnosis shown | NEGATIVE, P=0.34, rating=5.2, side-effect pills=2 | **PASS** | [02_preset_1_mixed.png](07_live_analyzer/02_preset_1_mixed.png) |
| 71 | Live analyzer | Preset | Positive example | diagnosis shown | POSITIVE, P=0.67, rating=8.7, side-effect pills=0 | **PASS** | [02_preset_2_positive.png](07_live_analyzer/02_preset_2_positive.png) |
| 72 | Live analyzer | Preset | Negative example | diagnosis shown | NEGATIVE, P=0.24, rating=3.2, side-effect pills=2 | **PASS** | [02_preset_3_negative.png](07_live_analyzer/02_preset_3_negative.png) |
| 73 | Live analyzer | Clear positive | [(not specified)] This medicine worked great, no side effects at all. I feel amazing and my pain is gone. | label Positive, no side effects, no crash | POSITIVE, P=0.76, rating=9.7, side effects=none, warning=False, 2.5s | **PASS** | [05_clear_positive.png](07_live_analyzer/05_clear_positive.png) |
| 74 | Live analyzer | Clear negative + side effects | [(not specified)] Terrible, gave me headaches and nausea, stopped after a week. Worst drug ever. | label Negative, side effects found, no crash | NEGATIVE, P=0.27, rating=3.9, side effects=['Nausea / vomiting · nausea', 'Headache · headaches'], warning=False, 2.5s | **PASS** | [06_clear_negative_side_effects.png](07_live_analyzer/06_clear_negative_side_effects.png) |
| 75 | Live analyzer | Negation: 'no nausea, no headache' | [(not specified)] I had no nausea and no headache with this medicine. | any label, no side effects, no crash | UNCERTAIN, P=0.55, rating=7.6, side effects=none, warning=False, 2.5s | **PASS** | [07_negation_no_nausea_no_headache.png](07_live_analyzer/07_negation_no_nausea_no_headache.png) |
| 76 | Live analyzer | Mixed review | [Anxiety] It helps a bit with my anxiety but I feel tired and dizzy. Not sure if I will continue, it... | any label, side effects found, no crash | NEGATIVE, P=0.41, rating=5.9, side effects=['Fatigue / drowsiness · tired', 'Dizziness · dizzy'], warning=False, 5.5s | **PASS** | [08_mixed_review.png](07_live_analyzer/08_mixed_review.png) |
| 77 | Live analyzer | Condition-aware rule (depression not a side effect here) | [Depression] My depression is much better now but I get headaches sometimes. | any label, side effects found, no crash | UNCERTAIN, P=0.52, rating=6.9, side effects=['Headache · headaches'], warning=False, 5.9s | **PASS** | [09_condition-aware_rule.png](07_live_analyzer/09_condition-aware_rule.png) |
| 78 | Live analyzer | Birth control bleeding | [Birth Control] Constant spotting and bleeding for two months, also gained 10 pounds and moody. | label Negative, side effects found, no crash | NEGATIVE, P=0.30, rating=5.1, side effects=['Weight gain · gained 10 pounds', 'Depression / mood swings · moody', 'Irregular bleeding / spotting · spotting'], warning=False, 5.7s | **PASS** | [10_birth_control_bleeding.png](07_live_analyzer/10_birth_control_bleeding.png) |
| 79 | Live analyzer | Single word | [(not specified)] good | any label, 'unreliable' warning, no crash | UNCERTAIN, P=0.48, rating=6.8, side effects=none, warning=True, 5.6s | **PASS** | [11_single_word.png](07_live_analyzer/11_single_word.png) |
| 80 | Live analyzer | Gibberish | [(not specified)] asdkjh qwezxc zzzzz | any label, no side effects, 'unreliable' warning, no crash | UNCERTAIN, P=0.47, rating=6.7, side effects=none, warning=True, 2.5s | **PASS** | [12_gibberish.png](07_live_analyzer/12_gibberish.png) |
| 81 | Live analyzer | Numbers / symbols only | [(not specified)] !!!! 12345 ??? $$$ %%% | any label, no side effects, 'unreliable' warning, no crash | UNCERTAIN, P=0.47, rating=6.7, side effects=none, warning=True, 14.3s | **PASS** | [13_numbers_symbols_only.png](07_live_analyzer/13_numbers_symbols_only.png) |
| 82 | Live analyzer | Urdu text (non-English) | [(not specified)] یہ دوائی بہت اچھی ہے، مجھے کوئی مسئلہ نہیں ہوا | any label, no side effects, 'unreliable' warning, no crash | UNCERTAIN, P=0.47, rating=6.7, side effects=none, warning=True, 14.3s | **PASS** | [14_urdu_text.png](07_live_analyzer/14_urdu_text.png) |
| 83 | Live analyzer | Emoji + text | [(not specified)] 😀👍 great medicine 💊 works well | label Positive, no crash | POSITIVE, P=0.63, rating=8.0, side effects=none, warning=False, 2.5s | **PASS** | [15_emoji_text.png](07_live_analyzer/15_emoji_text.png) |
| 84 | Live analyzer | HTML / script injection | [(not specified)] &lt;script&gt;alert('hacked')&lt;/script&gt; &lt;b&gt;bold&lt;/b&gt; this drug is bad, gave me nausea | any label, no crash | NEGATIVE, P=0.43, rating=6.5, side effects=['Nausea / vomiting · nausea'], warning=False, 2.6s | **PASS** | [16_html_script_injection.png](07_live_analyzer/16_html_script_injection.png) |
| 85 | Live analyzer | UPPERCASE text | [(not specified)] THIS DRUG IS AMAZING, BEST MEDICINE EVER, NO SIDE EFFECTS | label Positive, no side effects, no crash | POSITIVE, P=0.73, rating=9.6, side effects=none, warning=False, 2.6s | **PASS** | [17_uppercase_text.png](07_live_analyzer/17_uppercase_text.png) |
| 86 | Live analyzer | Sarcasm (known limitation) | [(not specified)] Oh great, another pill that does absolutely nothing. Just wonderful. | any label, no crash | UNCERTAIN, P=0.45, rating=5.8, side effects=none, warning=False, 2.6s | **PASS** | [18_sarcasm.png](07_live_analyzer/18_sarcasm.png) |
| 87 | Live analyzer | Very long review (~6,000 words) | [(not specified)] I started this medication for my back pain and it helped a lot but I had some nausea. I st... | any label, side effects found, no crash | POSITIVE, P=1.00, rating=10.0, side effects=['Nausea / vomiting · nausea', 'Muscle / joint pain · back pain'], warning=False, 2.6s | **PASS** | [19_very_long_review.png](07_live_analyzer/19_very_long_review.png) |
| 88 | Live analyzer | Empty input | '' | nothing predicted, hint shown, no error | prediction={}, hint shown=True, errors=[] | **PASS** | [03_empty_input.png](07_live_analyzer/03_empty_input.png) |
| 89 | Live analyzer | Spaces only | '     ' | nothing predicted, hint shown, no error | prediction={}, hint shown=True, errors=[] | **PASS** | [03_spaces_only.png](07_live_analyzer/03_spaces_only.png) |
| 90 | Methodology & ethics | Privacy + ethics text | - | Privacy, limits, not-medical-advice shown | all present | **PASS** | [01_methodology_ethics.png](08_methodology_ethics/01_methodology_ethics.png) |
| 91 | Layout | Desktop first view (1440x900) | - | sidebar + header + KPI cards | see screenshot | **PASS** | [01_desktop_first_view.png](09_mobile_and_layout/01_desktop_first_view.png) |
| 92 | Layout | Mobile (390x844): sidebar starts closed | - | content visible, menu button shown | menu button visible=True | **PASS** | [02_mobile_overview.png](09_mobile_and_layout/02_mobile_overview.png) |
| 93 | Layout | Mobile: open menu -&gt; Live analyzer -&gt; preset | - | diagnosis shown, no error | diagnosis shown=True, errors=[] | **PASS** | [04_mobile_live_analyzer.png](09_mobile_and_layout/04_mobile_live_analyzer.png) |
| 94 | General | Browser console errors | whole session | none | 0: [] | **PASS** |  |
