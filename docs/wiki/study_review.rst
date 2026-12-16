From the first data production to CR054
========================================

The clearest test of the early programme came from four paired validation
studies. Each arm processed 12,000 collisions. **No arm recovered an exact
retained B tag.** Changing the loss sometimes improved shallow components or
reduced continuum backgrounds. A later model could learn the B source sets on
a small training panel, yet the gain disappeared on other collisions. This
history explains why the programme moved from tuning scores to examining
what the detector inputs, retained targets and decoder could support.

This review covers the migration, named training campaigns, reconstruction
through Phase86 and continuous research through CR054. The
:doc:`dated studies <studies>` and :doc:`metric catalogue <_generated/status/downloads>`
preserve the underlying results. The chronology below separates experiments
from software repairs and uses the terminal evidence where an earlier page
still describes a pending study.

What counted as a successful reconstruction
--------------------------------------------

* **Local recovery** in the later checkpoint-selection studies requires the
  right detector source set and mother particle identity (PID). A wrong
  intermediate decay can still pass. Selection and strict evaluation used
  separate samples except where a defect is identified below.
* **LCAG** scores the predicted generation of the lowest common ancestor
  for a pair of sources. A correct pair, a constructed root, an exact
  nontrivial component and a coherent whole forest are different outcomes.
  A forest can even be correct on an event with no retained mothers.
* **Inclusive B membership** requires one predicted group with exactly the
  retained B sources. **Exact tagging** adds the retained topology and
  reduced PID. Background is measured separately as continuum collisions
  with at least one accepted B candidate. These definitions refer to the
  retained detector representation. Physical tagging efficiency relative
  to the Full Event Interpretation algorithm remains unknown.
* Counts compare the arms **within** a study in the stated order. Changing
  samples, code, training budgets or target policies prevents interpreting
  the sequence as a learning curve. Intervals based on paired collisions
  describe the fitted models and omit variation across training seeds.
  See :doc:`evaluation` for the full definitions.

Migration, production and early training
----------------------------------------

**Software lineage.** The
`migration record <https://github.com/BoyangYu0/HyperTagging/blob/master/docs/historical_migration_provenance.md>`_
covers Toy-MC, Colab, GraFEI, reduced GraFEI and GPT-like code. Phases 1–4
established the package, utilities, fixtures and preprocessing adapters.
Phases 5–9 preserved variant losses, models, dry runs, one-level reconstruction
and link inputs. Phases 10–13 covered event evaluation, verified autoregressive
branches, examples and provenance. The historical padded PID score could
exceed one. Those CPU equivalence checks cannot be used to compare physics
performance with the strict evaluator.

The `historical inventory <https://github.com/BoyangYu0/HyperTagging/blob/master/docs/review_20260928/studies.md>`_
identified 193 tracked files and 29 external study families at its September
cutoff. It found no standalone reconstruction closeouts numbered 14–33.
The intervening work is recorded by campaign name. Curriculum stages and
migration milestones have their own numbering.

**Detector data.** The August
`production card <https://github.com/BoyangYu0/HyperTagging/blob/master/notebooks/production_10m_ri_all_exp/reports/DATASET_CARD.md>`_
records 10,000,000 distinct simulated collisions, 1,526 input files and
2,000 schema-v4 Parquet shards totalling 101.599 GiB. Charged and mixed B
samples, four light/charm continuum flavours and tau pairs comprise seven
categories. The production card records KLM as included. The
`subsequent provenance check <https://github.com/BoyangYu0/HyperTagging/blob/master/docs/provenance_status_20260812.md>`_
could not independently recover the declared producer commit for the reduced
campaign. The card documents a specific production run. It cannot certify
current producer behaviour, complete KLM measurements or the number of events
actually used to train any model.

**Training and transfer.** The historical inventory and the
`pretraining review <https://github.com/BoyangYu0/HyperTagging/blob/master/docs/review_20260928/pretraining.md>`_
distinguish the following outcomes.

* Short GPU runs exercised checkpointing and curriculum views. The 35,000-event
  pretraining attempt stopped at 3,342 of 17,500 updates with a nonfinite
  gradient. Fourteen finite checkpoints survived. Transfer probes therefore
  used a partial training history.
* In 100-step frozen-encoder probes, object/pointer positive weights 8/16
  yielded precision 0.692 but recall 0.0185. The 12/16 midpoint produced edge
  F1 of 0.046875 and query utilisation of 0.3696. Sparse output could improve
  precision while leaving very few candidates for reconstruction.
* In the million-event campaign, the original run hit a weighted PID-to-LCA
  gradient ratio of 22.894 against a ceiling of 20. Recovery preserved the
  finite step-54,064 checkpoint. Later continuations supplied steps 81,096
  and 108,128. Device, batch-size and learning-rate calibration addressed
  resource use. Their short runs and the 2,188-step legacy transfer run
  supply no controlled estimate of the effect of dataset size.
* Stage A compared the baseline with relation bias over 512 updates and
  1,000 rollout validation events. Edge F1 rose from 0.031 to 0.039, short of
  the required increase of 0.010. Only aggregates were available for the
  decision, precluding a paired event analysis.

From local reconstruction to strict decay tests
-----------------------------------------------

**Phases 34–40r1.** The :doc:`Phase41 retrospective <phase41>` records the
early comparisons. The original decision record is
``reconstruction_phase34_comparison_no_promotion_20260904.md``.

* Phase34 obtained best rollout edge F1 of 0.046, 0.042 and 0.030 from
  steps 54,064, 81,096 and 108,128 respectively. Only the later checkpoints
  passed the pretraining criterion. Two separate 1,000-event confirmations
  gave early-minus-middle differences of −0.002 and −0.005 with both 95%
  intervals spanning zero. No checkpoint satisfied both requirements.
* Phase35 repaired masked training with depth-balanced replay and auxiliary
  teacher supervision. Frozen and late-adapted encoders tied at 1.5788% local
  recovery. Phase36 changed weighting and pointer threshold together. One
  root, one correct LCAG pair and one matched mother cleared the old minimum.
* Phase37 varied teacher anchoring. Phases38 and 39 increased positive pointer
  weights from 16 to 24 and then 24 to 32. Local recovery rose from 3.2498%
  to 3.5527% and from 3.3769% to 3.5403% within the respective studies.
  Phase38's single-root outcome was sensitive to the replay environment.
* Phase40/40r1 doubled training from 35,000 to 70,000 events and updates
  from 2,188 to 4,376, with a different validation sample. At the larger
  budget, original versus enlarged query capacity gave 4.5015% versus
  3.4521% local recovery. The control constructed one root in 100 events
  and recovered one of 2,518 LCAG pairs. An exploratory threshold change
  motivated a fresh-cohort test.

**Phases 41–48.** A sequence of controls exposed both sparse useful predictions
and implementation effects. The principal strict samples here had 100 events,
with separate beam diagnostics on subsets.

* :doc:`Phase41 <phase41>` reduced the level-one pointer weight from 32 to
  24. Local recovery fell from 143 to 134 of 3,620 targets. Both arms had
  0/100 full roots and 1/2,769 full LCAG pairs. On 20 events the tested
  rankers and the registered oracle did not improve LCAG over greedy.
  :doc:`Phase42 <phase42>` compared the 81,096 and 108,128 checkpoints
  under this newer decoder. Recovery fell from 141 to 136 of 3,938 and
  full LCAG from two to one of 3,384 pairs.
* :doc:`Phase43 <phase43>` compared late and immediate encoder adaptation
  (136 versus 140 of 3,592). :doc:`Phase44 <phase44>` produced 185 versus
  173 of 3,496 after recovering a stale replay-seed mismatch, limiting the
  replication to a post-hoc diagnostic. :doc:`Phase45 <phase45>` tied at
  148/3,805 when the adaptation learning-rate multiplier doubled.
* The September corrections addressed charge and physics targets, corrupted
  ancestors, source reuse, training statistics and deployment parity.
  :doc:`Phase46 <phase46>` then favoured late adaptation over freezing on
  local counts (120 versus 110 of 3,854) but found six versus nine exact
  components. :doc:`Phase47 <phase47>` repeated the local ordering (139
  versus 133 of 3,738) while both arms found three exact components.
* In :doc:`Phase48 <phase48>`, cached mixed-precision weights suppressed
  the intended PID-head gradients. Both final models were identical, neither
  head had optimizer state, and both scored 115/3,670. This comparison
  cannot establish the effect of training the PID head.

**Phases 49–54.** After the cache repair, :doc:`Phase49 <phase49>` verified
2,188 PID updates. Both arms recovered 270/3,670 local targets. Retained
full LCAG improved from 24 to 28 of 2,529 pairs, with 11 exact components
in each arm. :doc:`Phase50 <phase50>` saw 17 versus 20 of 4,366 pairs
and six exact components in each arm. :doc:`Phase51 <phase51>` lowered the
adaptation rate and gained five local targets (275 to 280 of 3,597) while
losing one exact component (11 to 10).

With PID frozen, :doc:`Phase52 <phase52>` doubled recovery weight from
two to four and gained three local targets (279 to 282 of 3,619) while exact
components fell from ten to nine. Halving the weight from two to one in
:doc:`Phase53 <phase53>` and :doc:`Phase54 <phase54>` moved exact components
from seven to nine and then twelve to eleven. Both Phase53 arms recovered
the same depth-two continuum component. No consistent recursive benefit
supported further changes to this coefficient.

**Phases 55–62.** Parent and leaf-PID supervision changed during pretraining.
Several comparisons lost their control, independence or intended treatment.

* :doc:`Phase55 <phase55>` doubled parent weight. After evaluator recovery,
  local counts were 265 versus 271 of 3,548 and coherent forests one versus
  zero of 100. Cross-host replay changed two of four inspected predictions.
  The :doc:`Phase56 <phase56>` control hit the gradient-balance limit before
  update 1,643. Its missing reconstruction cannot be scored as zero.
* :doc:`Phase57 <phase57>` used all 100 strict events during checkpoint
  selection after an unintended resampling. :doc:`Phase58 <phase58>`
  corrected the selector, but the control stopped before update 1,753.
  Neither provides an independent paired estimate of late PID 0.4 versus 0.2.
* :doc:`Phase59 <phase59>` compared 0.2 with 0.1 on 25 untouched events.
  Both scored 4/813 retained full LCAG and constructed no full roots.
  :doc:`Phase60 <phase60>` expanded validation by 50,000 collisions. Both
  arms stopped after 546 steps, before the late treatment. Their strict
  endpoints are unavailable.
* :doc:`Phase61 <phase61>` lowered the common early PID weight. Retained
  full LCAG was 27 versus 24 of 3,412, with zero coherent forests in 100
  events. The arms had already diverged before the intended contrast.
  :doc:`Phase62 <phase62>` found 23 versus 21 of 3,274 LCAG pairs and
  nine versus eleven of 154 exact components. The two endpoints favoured
  opposite arms.

**Phases 63–69.** Diagnostic repairs made the inputs to the comparison more
interpretable. An audit found two falsely eligible targets among 48 on 16
events. Training had allowed daughters that already had parents. The review
also exposed repeated-event channel retrieval and unsupported parent-ranking
views. Historical pretraining scores must be interpreted with those limits.

* :doc:`Phase63 <phase63>` compared corrected recovery with masking alone.
  Each found 3/155 nontrivial full components, all depth one. Two of 100
  forests passed in each arm, including forests without any mothers.
* :doc:`Phase64 <phase64>` used a train-calibrated projection rescaling.
  On fixed samples, measured saturation of the hyperbolic radius fell
  from 100% to 0%. Retained full LCAG went from 24 to 21 of 2,619 and
  both arms scored 0/100 coherent forests. :doc:`Phase65 <phase65>`
  preserved the repaired geometry with a frozen encoder. Late adaptation
  and freeze each recovered 0/153 exact nontrivial full components.
* :doc:`Phase66 <phase66>` and :doc:`Phase67 <phase67>` compared mixed
  generated/teacher contexts with teacher-only training. Teacher contexts
  kept more supervision available but traded nontrivial precision for recall.
  Exact components were three versus one of 151, then zero versus zero of 129.
* :doc:`Phase68 <phase68>` and :doc:`Phase69 <phase69>` isolated encoder
  refinement while sharing refined PID weights and train normalization.
  Full retained LCAG was 28 versus 27 of 3,944, then 24 versus 25 of 3,561.
  Both encoders had already undergone pretraining. The comparison leaves
  the value of hyperbolic geometry versus Euclidean geometry or no
  pretraining unresolved.

Four category-complete validation comparisons
---------------------------------------------

Each row compares two models on the same reserved sample **within that
row**. Greedy inference processed 2,000 collisions in each of charged, mixed,
ccbar, uubar, ddbar and ssbar per arm. There were 4,000 B-pair collisions
with two B trials each, plus 8,000 continuum collisions. The two scopes and
multiple candidate views reuse those events. The results below use full
scope. Small beam subsets have separate denominators.

.. list-table:: Counts in arm order, each out of 8,000 nominal trials or continuum events
   :header-rows: 1
   :widths: 40 17 20 23

   * - Contrast
     - Exact B tags
     - Inclusive B groups
     - Continuum fake-B events
   * - :doc:`69 supplement <phase69_policy>` — refined vs pre-refinement
     - 0 vs 0
     - 0 vs 1
     - 522 vs 690
   * - :doc:`70 <phase70>` — decoder bias on vs off
     - 0 vs 0
     - 0 vs 1
     - 499 vs 608
   * - :doc:`71 <phase71>` — teacher weight 0.5 vs 1.0
     - 0 vs 0
     - 0 vs 0
     - 293 vs 281
   * - :doc:`72 <phase72>` — set overlap off vs on
     - 0 vs 0
     - 2 vs 1
     - 243 vs 160

For each arm the exact-truth unavailable counts were 16, 24, 13 and 17
respectively. One inclusive trial was unavailable in the Phase69 supplement.
All stay in the nominal denominators, making the observed success fractions
lower bounds. The table sums accepted continuum events across the four
flavours before division. In the Phase69 supplement the refined counts are
180, 105, 95 and 142 in the order above, and the pre-refinement counts are
217, 168, 128 and 177. Equal-category rates do not estimate the physical
event mixture.

The Phase69 supplement reevaluated frozen models. Phase70 removed decoder
bias, improving exact nontrivial components from 315 to 522 of 18,445
while raising fake acceptance by 1.3625 percentage points (paired 95% interval 0.6125 to 2.1375).
Phase71 doubled teacher weight and cut exact components from 308 to 148
of 18,536. Phase72 added a soft Jaccard loss on matched daughters.
It increased exact nontrivial components from 260 to 342 of 18,409 and
reduced fake acceptance by 1.0375 points (paired 95% interval for on minus
off −1.4625 to −0.6000). Its rare inclusive successes were two-source,
depth-one groups. No arm recovered both B groups in a collision. A zero
observed count cannot prove zero population efficiency.

Why the programme turned to source membership
---------------------------------------------

The `assembly diagnosis <https://github.com/BoyangYu0/HyperTagging/blob/master/docs/assembly_diagnosis_20261007.md>`_
reused 60 Phase71 collisions. Five search settings varied width, proposal
budget and thresholds. Generated proposals rose from 6,018 at baseline to
127,206 in the broadest setting. Correct immediate daughter sets at level
one rose from 47 to 71 of 132 and at level two from zero to four of 62.
All five settings still had **0/40 exact and inclusive B successes** both
at model-ranked top one and anywhere in the retained pool. No complete
correct group appeared even before local pruning in the visited states.
A better ordering alone could not have selected a missing candidate.

* **Pilot and Phase73.** A flat two-slot membership head memorized 32/32
  tiny training groups. Four failed charge acceptance. Both the tiny and
  384-event pilot fits recovered 0/40 development memberships. Phase73's
  frozen and adapted encoders recovered two and thirty of 256 training
  groups respectively, but both gave 0/40 in development. Those 60
  development events had already been used for Phase71. Subsequent
  development comparisons excluded them.
* :doc:`Phase74 <phase74>` crossed contextual width 128 or 256 with existing
  or assembly-targeted pretraining, holding hyperbolic width at 32. All
  four fits memorized 32/32 tiny groups. Only width 256 with the assembly
  objective recovered a fresh group (1/400), a three-source example.
  It also accepted 72/400 continuum events, compared with 31, 24 and 52
  in the other arms. This result cannot select a width or objective.
* :doc:`Phase75 <phase75>` removed the opposing component of the relation
  gradient. :doc:`Phase76 <phase76>` removed partial-group context during
  refinement. In each comparison both arms had 0/1,024 main training
  memberships and 0/400 fresh development memberships. Each development
  sample had 100 collisions per category, below the complete quota.
* :doc:`Phase77 <phase77>` traced 9,437 true B source assignments. The
  proposal assigned 3,437 correctly, left 4,172 unassigned and sent 1,828
  to the other B. Combining foreground probabilities added 392 correct
  assignments, 317 swaps and 882 background assignments while leaving
  exact recovery at 0/1,024.
* :doc:`Phase78 <phase78>`, Phase79 and Phase82 tested linear, optimized
  linear and nonlinear probes on training-role embeddings. Assessment
  AUC for same-B versus cross-B pairs was 0.5333, 0.5494 and 0.5349
  against 0.5452 for the native score. The 128 assessment B collisions
  were separate from probe fitting but had been exposed to the encoder.
  The optimized linear difference interval was −0.00671 to 0.01409.
* The :doc:`Phase79–83 review <previous_studies>` also records Phase80's
  smaller optimizer steps, Phase81's explicit pair supervision and
  Phase83's first-moment intervention. All twelve Phase80 comparisons
  worsened assignment. Phase81 raised correct proposal assignments from
  3,437 to 4,304 of 9,437 but also raised background assignments from
  2,981 to 5,362 of 52,590. Both arms stayed at 0/1,024 exact main
  memberships. Zero of twelve Phase83 updates passed the structural test.

**Exposure and transfer.** In :doc:`Phases84–85 <phase84_85>` each fit had
6,000 updates and 48,000 presentations. Accepted training memberships fell
from 52/64 in the 96-event fit to 71/256 in the nested 384-event fit and
1/1,024 in the 1,536-event fit. Exposure per identity, sample composition
and difficulty varied together. Detector features beat embeddings on
same-B versus cross-B AUC (0.5563 versus 0.5309) but lost on balanced
three-class recall (0.4922 versus 0.5494).

Feeding a learned pair message into refinement raised accepted membership
from 89 to 160 of 256 training groups. **On 600 fresh development collisions,
both fixed models recovered 0/400 B groups**, even before acceptance cuts.
Continuum acceptance rose from 48 to 58 of 400, including 20 to 32 of 100
in ccbar. The training improvement did not transfer.

**Structural limits.** :doc:`Phase86 <phase86>` traced 455 eligible mothers
on 96 inspected training collisions. Irreversible wrong merges accounted
for 154 failures and pointer ranking or source selection for 147. Only
35 of 455 had the immediate daughter groups and mother type accepted.
Each proposed intervention had four deep fit targets after checking daughter
height, below the intended five. Even a matching source set can hide the
wrong internal decay.

Continuous research, CR001–CR054
---------------------------------

These studies used training-role data, saved predictions or software
fixtures. Many reused the same 32 B collisions (64 B trials), often with
64 continuum collisions. Repeated assessments, repaired attempts and
counterfactual branches add no independent collisions. Passing a diagnostic
means that its stated mechanism or measurement was supported. Only a
downstream evaluation can show whether a change improved reconstruction.

**CR001–CR009. From feasibility to a native baseline**

* CR001 accounted for 455 eligible targets, with 170 incompatible and 285
  unresolved. CR002 found 2,286 available and 66 unavailable context slots
  out of 2,352. The completed records supersede the interrupted CR001
  snapshot preserved in the Phase86 release.
* CR003's 768-event inventory found deep topology witnesses in 34 events.
  CR004 corrected changes to stopped event states and passed 102 comparison
  checks. CR005 traced the 34 events through threshold support (32),
  cardinality support (27) and exact deep selection (zero). Across the
  sample, none of 1,865 eligible deep targets had an exact selection.
* CR006 checked 70,000 training records and simulated 840,192 sampling slots.
  CR007's native fit recovered 3/64 raw and accepted memberships after
  4,376 updates, with 0/64 exact tags. Of 302 targets available for both
  measurements, CR008 found local support for 167 in teacher contexts and
  committed daughter groups with the right type for 44 during rollout.
  Eligibility and PID settings also differed, limiting causal attribution.
* :doc:`CR009 <cr032>` compared mixed-sample and generic-B training.
  Accepted membership rose from 1 to 3 of 64, while continuum fakes rose
  from 10 to 27 of 64. The paired 95% intervals in percentage points were
  0 to 7.8125 for the membership gain and 14.0625 to 39.0625 for the
  background increase. All successes occurred in charged events.

**CR010–CR022. Early decisions and irreversible merges**

* CR010 penalized cross-B selection and CR011 traced the objective to
  decisions. Both CR010 arms scored 1/64. CR012 improved first-round
  selection at a matched decision boundary but left both arms at 1/64.
  CR013's joint selection matched greedy on all 96 events.
* CR014 found that the native objective labelled the earliest harmful
  proposal positive for 30 versus 31 of 64 units. CR015 trained on exact
  proposal quality, reducing harmful merges but cutting correct local
  groups from 27 to 18 of 135. CR016 conditioned object learning on the
  decision. Both interventions reduced B membership from 1/64 to 0/64.
* CR017 found legal delayed omissions in 14 versus 16 of 64 B units before
  an incompatible root appeared. CR018 supplied 6,581 delayed positives,
  yet membership fell from 1/64 to 0/64. CR019's truth-assisted release
  of conflicting roots restored local legal possibilities for 22 versus
  25 of 64 units, with nine and ten unavailable respectively. CR020 tried
  a model-only single-conflict branch. Both conditions remained at 1/64.
* CR021 replayed 816 contexts and found no additional eligible deep target
  after level retention. CR022 found later-round ranking support for only
  two targets in two collisions, below the five-target, five-event minimum.

**CR023–CR031. Correspondence, PID and gradients**

* CR023 changed recursive correspondence in supervision. Both arms scored
  1/64. CR024 retained the initial model PID decisions and fell to 0/64.
  CR025 found nine auxiliary targets in six collisions by looking through
  unary nodes, all at original height two. The CR026 training comparison
  fell from 1/64 to 0/64.
* CR027 improved PID with synchronized head adaptation but lost the sole
  accepted B group. In CR028, erasing teacher-composite type reduced
  deep local support from 103 to 40 of 179. This establishes dependence
  on teacher information, leaving free-rollout benefit unresolved.
* CR029 and CR031 each checked 48 batches for gradient conflict across
  levels or unrepresentable contexts. Neither met its criterion. CR030's
  earlier encoder adaptation left both arms at 1/64.

**CR032–CR042. Target compatibility and what can be observed**

* :doc:`CR032 <cr032>` showed that 14/64 target groups had immutable
  daughter charge outside the accepted range. **At most 50/64 could pass
  a requirement of 61/64.** This is an upper bound on this fixed panel.
  The remaining groups can still be unreachable. Archived recovery was
  1/64. CR033 and CR034 reconciled arithmetic but could not attribute
  every obstruction using the historical association information.
* CR035 verified a prospective certificate on 40 synthetic evaluations.
  CR036 found all 34,528 tested pairs distinguishable at the input.
  CR037 recorded 33 projections and three rejections on 12 synthetic cases.
  Its full feasibility test failed. CR038 demonstrated capture on one
  software fixture, with ten predicates passing, eight failing and six
  unavailable. CR039 verified recursive obstructions in two of eight
  training-positive composites there. These checks do not estimate
  prevalence in the detector sample.
* CR040 tested a loss mask that preserved assignments on 24 synthetic cases
  and twelve loss probes. CR041 masked supervision on the 14 charge cases.
  CR042 connected global membership gradients. In both training comparisons
  each arm still recovered 1/64 raw and accepted groups.

**CR043–CR054. A training gain that failed to transfer**

* CR043's two flat heads each read out 64/64 raw and 50/64 accepted groups
  from frozen features on the exposed panel. CR044 vetoed 62 proposals
  using the predicted partition but left native membership at 1/64.
  CR045 anchored generation to those predictions and reached 3/64 raw,
  2/64 accepted. CR046 identified eleven additional opportunities to
  combine whole predicted groups, all missing learned pointer and
  cardinality support.
* CR047 substituted complete predicted groups for eligible native daughter
  choices while retaining the physics constraints. Accepted membership
  rose from 2 to 13 of 64, across eleven additional collisions. The gain
  was 17.1875 percentage points (paired 95% interval 9.375 to 25). Exact B
  tagging remained 0/64 and recursive topology with PID remained 17/375.
  CR048 found insufficient support for either proposed subtree explanation.
* CR049 certified internal charge contradictions for 32/375 targets across
  19 collisions. CR050 masked those targets during training. Both arms
  stayed at 1/64 and the background criteria failed.
* CR051 retested the CR047 intervention on 768 previously inspected training
  collisions, 128 per category. Both arms recovered **0/512** raw and
  accepted memberships. All memberships were available. One exact-tag
  trial per arm had unavailable truth. CR052 found transfer ranking support
  for just one of 512 groups.
* CR053 increased distinct B fitting identities from 32 to 128 at matched
  presentations. CR054 switched from adapted to initial features and
  reused the broad CR053 head as the control. On 384 assessment collisions
  per arm, native membership remained 0/256 throughout. CR054 generated
  zero of 992 deep typed proposals in each arm. No additional independent
  validation or claim of improved B reconstruction followed.

Evidence boundary
-----------------

The continuous-research synthesis uses the terminal execution summaries
and retained reports for all 54 study IDs. The 605-record ledger passed
its linked SHA-256 integrity check. Its file digest is
``7b1edd1bba0c334e7dc21ce5b5a61d720eedfdf91b5c7f31df7b7068600bdb56``.
The digest identifies the reviewed snapshot. Event-level records remain
private. Public evidence includes the :doc:`CR009 and CR032 review <cr032>`
and the CR054 aggregates in the :doc:`download catalogue <_generated/status/downloads>`.
The resulting research question was whether prospectively verified
detector provenance and targets could support transferable deep assembly.
The :doc:`Generic B review <generic_b_review>` follows that work.
