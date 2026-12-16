# Plan addendum: GeoTransformer matches on the four locked 3DLoMatch scenes (post hoc, descriptive)

Written 2026-12-14 before any GeoTransformer output existed for a locked scene. The run was approved that evening, on the condition that the three possible outcomes were written down first and the result reported either way.

## What was known when this was written

- `plan.md` kept the locked scenes out of the first GeoTransformer run. This addendum changes that on the user's order.
- Results on the four development-used scenes (876 low-overlap pairs): E06 86.53, GeoTransformer's unrefined pose 81.28, refined HyperGCT 84.70.
- Results of E06 and all other rows on the same 905 locked pairs with FPFH, FCGF and Predator matches: E06 58.34, 74.48, 79.34; smallest margins over the ten correspondence-based rows 20.11, 14.25, 7.07 pp.
- E06 was 2.8 to 6.5 pp lower on the locked scenes than on the used scenes for all three earlier front ends, so a lower value than 86.53 is expected.

This is the second reading of these 905 pairs. It is post hoc and confirms nothing. No parameter, threshold, comparator or criterion can change because of it.

## Run

- Pairs: the 905 3DLoMatch pairs of `final.LOCKED`, in the order and with the pair index of `final.py`. The 778 locked 3DMatch pairs are not run.
- GeoTransformer: commit, weights, configuration, neighbour limits, fragment order and direction handling of `plan.md`, unchanged. The reference pose never enters the model.
- E06 and every control: `v2.Everything` with the frozen V2 rules, at most 5,000 matches with seed 1000 + pair index. `final.permitted()` checks all frozen files first.
- New row, also computed for the used scenes and KITTI: GeoTransformer's own pose after the five-step dense refinement that every other baseline output receives, on the same sampled surfaces. Test before freezing: rebuilding the surfaces and refining the stored baseline poses on 44 used pairs reproduced the stored refined poses (median largest entry difference 0, no label change). No refined GeoTransformer pose had been computed for any pair.
- The same-pool hard threshold (trained on development pairs, as in `gt_report.py`) is included as a descriptive row.
- Success: 15 degrees and 0.30 m. Invalid output counts as failure. One run; if it stops, the same command resumes the missing pairs without changes and the stop is reported.

## Analysis

- Main quantity: E06 minus GeoTransformer's own pose after dense refinement on the 905 pairs. If its unrefined pose has the higher recall, that version is compared instead, so the matcher is always represented by its better version; the sentence gives both values. The interval is the 95% fragment bootstrap (5,000 resamples, seed 2026, as `final_report.py`).
- Second quantity: E06 minus the strongest (highest recall) of the ten correspondence-based rows, same interval. Third quantity: E06 minus the same-pool hard threshold, which was not on the V2 comparator list and is run on these scenes here for the first time.
- Case rule for each: lower bound above 0 = lead; upper bound below 0 = behind; otherwise = zero. The interval covers spread between fragments of these four scenes, not between scenes.
- The share of failures without a correct pose in the pool, per-scene recall, RMSE recall on non-consecutive pairs and the eight-scene total are reported next to them.
- Every row goes into the supplement, locked and development-used scenes in separate columns.

## Sentences fixed in advance

`gt_locked_report.py` fills the placeholders and picks the case by the rule above. The sentences go into the manuscript whatever the case. Later edits may only change grammar or shorten without removing the sign, the number or the case.

@E E06 recall, @G recall of the GeoTransformer version compared, @V @W which version it is and the recall of the other, @D @L @H difference and interval, @x @y @z difference to the hard threshold and interval, @N strongest correspondence-based row, @d @l @h its difference and interval, @F failures, @P failures without a correct pose in the pool, @A eight-scene recall (set beside the published SVC value without a ranking), @m @M smallest and largest margin over the ten rows. @T is "smaller" if @d is below 7.07, else "not smaller". @B is the tail of the second quantity.

**main_1**

> After these runs we read the same 905 pairs once more, post hoc, with GeoTransformer matches \cite{qin2022geotransformer} and unchanged E06 parameters (Supplementary Section~S9).

**main_2**

- lead: E06 reached @E\%, @D\,pp above GeoTransformer's own pose @V (@G\%; $[@L, @H]$; @W).
- zero: E06 reached @E\% and GeoTransformer's own pose @V @G\% (@W); the interval of the difference includes zero ($@D$\,pp, $[@L, @H]$), so E06 shows no reliable gain over this matcher's own registration.
- behind: E06 reached @E\%, @D\,pp below GeoTransformer's own pose @V (@G\%; $[@L, @H]$; @W), so full-scan selection over our candidate pool did worse than this matcher's own registration.

**main_2_version**

- refined: ['after the same dense refinement', '@R\\% without it']
- raw: ['before dense refinement', '@R\\% after it']

**main_3**

- lead: Its margin over the strongest correspondence-based row (@N) was @d\,pp ($[@l, @h]$), against 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator@T.
- zero: Its margin over the strongest correspondence-based row (@N) was $@d$\,pp with an interval that includes zero ($[@l, @h]$), against 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator@T.
- behind: It fell @d\,pp below the strongest correspondence-based row (@N, $[@l, @h]$), after leading by 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator.

**main_3_tail**

- smaller: ; the system gain shrinks as the matches improve
- not smaller: ; the system gain did not keep shrinking

**main_hard**

- lead: The same-pool hard threshold, first run on these scenes here, trailed E06 by @x\,pp ($[@y, @z]$).
- zero: Against the same-pool hard threshold, first run on these scenes here, the interval includes zero ($@x$\,pp, $[@y, @z]$).
- behind: The same-pool hard threshold, first run on these scenes here, exceeded E06 by @x\,pp ($[@y, @z]$ for E06 minus threshold).

**main_4**

> Of the @F remaining failures, @P had no correct pose in the pool.

**main_5**

> Across all eight scenes, four of them used in development, E06 reached @A\% with GeoTransformer matches; SVC reports 82.37\% with its own GeoTransformer correspondences \cite{zhang2024svcpreprint}, which is not directly comparable.

**abstract**

- lead: In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 led that matcher's own pose by @D\,pp ([@L, @H])@B.
- zero: In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 showed no reliable gain over that matcher's own pose (@D\,pp, [@L, @H])@B.
- behind: In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 trailed that matcher's own pose by @D\,pp ([@L, @H])@B.

**abstract_tail**

- lead:  and led the strongest correspondence-based baseline by @d\,pp ([@l, @h])
- zero: , with no reliable gain over the strongest correspondence-based baseline (@d\,pp, [@l, @h])
- behind:  and trailed the strongest correspondence-based baseline by @d\,pp ([@l, @h])

**limitation**

> on locked 3DLoMatch, margins over the ten correspondence-based rows were 20--23\,pp (FPFH), 14--19\,pp (FCGF), 7--12\,pp (Predator, descriptive) and $@m$ to $@M$\,pp (GeoTransformer, post hoc)

**conclusion**

- lead: (no sentence)
- zero: With GeoTransformer matches on those scenes, a post hoc run showed no reliable gain over that matcher's own registration.
- behind: With GeoTransformer matches on those scenes, a post hoc run trailed that matcher's own registration.

## KITTI rows

`gt_refine.py kitti` adds the refined row for the 423 sequence-08 pairs (and KITTI-10m). The archive stores no baseline poses there, so the rebuilt surfaces are checked by recomputing the stored evidence of the reference pose. Table only, never in the abstract.

## Placement

- Main text Section 4.3: `main_1` to `main_5`, replacing the clause that GeoTransformer matches were not run. Abstract, limitations, conclusion, and the abstract sentence in the cover letter.
- The abstract is at its 250-word limit. Words are taken from the background sentences and from general descriptions of the method, not from the V4 numbers, the V2 disclosure or the 5.12% figure.
- Statements this run makes untrue are corrected whatever the result: "until a single final run" and the front-end list in Sections 3 and 4.1, "single evaluation" in 4.3, and in the limitations "a single run", "omitted the hard threshold", "non-3DLoMatch runs use FPFH" and "remain untested".
