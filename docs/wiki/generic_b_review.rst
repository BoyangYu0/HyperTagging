Generic B reconstruction from census to native assessment
==========================================================

The December joint type and daughter model missed its required improvement.
More importantly, **even perfect selection among its four returned forests
would fall short of the target on this panel**. Improving which daughters
survive together deserves priority over another reranker on the same outputs.
No model qualified to replace the reference.

This review covers 17 October through 16 December 2026, ending at scientific
review R6626. The campaign history contains 399 distinct study labels,
including revised designs, diagnoses and preparations. Several experiments
share the GB101 label, and GB037 and GB038 were reviewed together. The
sections below group related comparisons by the question they answer.
Review numbers identify evidence records. Repeated assessments often share
the same underlying collisions.

How to read the comparisons
---------------------------

* A collision from charged or mixed B-pair production supplies two B trials.
  Source F1 measures the overlap of predicted and retained detector sources.
  A partial overlap earns credit even when the candidate has the wrong decay
  tree. Inclusive recovery requires exact source membership. Topology and
  topology plus particle identification (PID) are separate, stricter checks.
* H1 is the first generation of mothers above detector inputs. H2 and higher
  generations depend on earlier daughter construction. Teacher measurements
  use supplied contexts. Native measurements run the model on the states its
  own predictions create. A retained-pool oracle uses truth only after search
  and chooses a coherent forest, never a union of incompatible hypotheses.
* Intervals below are paired 95% collision-resampling intervals unless
  identified as bounds. They describe the recorded panels. Repeated decisions
  on the same collisions, small samples and changing protocols preclude a
  population-level ranking. Background acceptance counts events unless
  explicitly labelled as candidate counts. See :doc:`evaluation` for the
  full metric definitions and :doc:`_generated/status/index` for downloads.

December decision and upper bound
---------------------------------

The joint model continued training for 20 updates on 81 contexts, with 1,620
presentations. It updated 13 membership tensors and two emitted-type tensors.
The matched control kept the type head frozen. A separate parent preserved
the earlier reference. Teacher complete-set negative log likelihood fell from
2.7038 to 2.6883 for charged and from 2.4215 to 2.4096 for mixed. Of 66
supported targets, 65 shared a single type token. This is weak evidence for
learning a general type distribution (R6590, R6604, R6608).

All 32 treatment collisions were scored. The control and parent reused
saved outputs on those same 16 charged and 16 mixed collisions. All three
views have 64 known B slots apiece. These training-role collisions were
excluded from this fit but had been inspected repeatedly. The means give
the two categories equal weight (R6611–R6612).

.. list-table:: Selected B source F1 and coherent oracle
   :header-rows: 1

   * - View
     - Charged
     - Mixed
     - Equal-category mean
   * - Parent
     - 0.197308
     - 0.273962
     - 0.235635
   * - Frozen-type control
     - 0.206084
     - 0.217374
     - 0.211729
   * - Joint model
     - 0.208149
     - 0.217374
     - 0.212761
   * - Joint model, oracle at four
     - 0.221066
     - 0.239863
     - 0.230464

The joint model gained **0.001033** over the control, with interval
[0, 0.003098] from 2,000 shared whole-collision draws. The rule required a
gain of at least 0.020 and a positive lower bound. Relative to the parent,
the change in mixed F1 was **−0.056588** [−0.117002, −0.001292].
Both the gain test and the protection against category losses failed.
No view recovered an exact, topology-only or inclusive B (0/64 for each
endpoint, 0/32 events with either B and 0/32 with both).

Using the unrounded means, the treatment oracle minus the control's
model-selected score is **+0.018736**. This ceiling applies only to
reranking these saved forests with this metric. New proposals, a different
search or another sample could change the ceiling.

.. list-table:: Selected generation source F1, parent to joint model
   :header-rows: 1

   * - Generation
     - Charged
     - Mixed
     - Known collisions, charged / mixed
   * - H1
     - 0.1420 → 0.0263
     - 0.1751 → 0.0313
     - 16 / 16
   * - H2
     - 0.2246 → 0.1618
     - 0.1480 → 0.1709
     - 16 / 16
   * - H3
     - 0.1959 → 0.1865
     - 0.1891 → 0.1474
     - 16 / 16
   * - H4
     - 0.2561 → 0.2271
     - 0.2113 → 0.2019
     - 15 / 16
   * - H5
     - 0.3654 → 0.4065
     - 0.4372 → 0.2512
     - 13 / 9
   * - H6
     - 0 → 0
     - 0 → 0
     - 1 / 2

At H1, the matched control and joint model had identical source F1. The
large loss relative to the parent was already present in the control.
Joint-model H1 membership-sensitive edge F1 was 0.0246 charged and 0.0272
mixed. Selected B precision, recall and intersection over union were
0.2593, 0.2128 and 0.1280 for charged, and 0.3097, 0.2061 and 0.1333 for
mixed. These are averages of per-collision scores. At higher generations
the table conditions on known observations out of 16 per category. A zero
at H6 is supported by only three collisions.

The latest fit and assessment used 6,064 allocated CPU-seconds, 1,211.228
recorded CPU-seconds and 0.0911 allocated GPU-hours, excluding historical
controls and incompletely measured local overhead. Treatment assessment
made 743 model calls and 322,301 beam expansions. Mean and 95th-percentile
latency were 43.81 and 55.61 seconds per collision, versus 43.62 and 54.73
for the saved control. Peak treatment resident memory was 1,861,464 KiB.
Aligned native probabilities were unavailable for proper scoring.

Independent evaluation contributed **0 of 12,000 required collisions** to
this comparison. Each of charged, mixed, charm, up, down and strange requires
2,000. Each continuum flavour had 2,000 unavailable trials. Background
acceptance, calibration and performance on unseen data remain unresolved.

What the earlier studies established
-------------------------------------

From target compatibility to a learned baseline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**GB001–GB004 (R64, R315, R337, R373).** The static census covered 20,000
B-pair and 8,000 continuum collisions. Of 40,000 B trials, 34,819 passed
accepted-membership checks and 6,378 passed recursive topology/PID checks.
These counts establish neither physical completeness nor that the search can
reach the target. An early identity mismatch was repaired and 3,072 rows
were subsequently authenticated, 512 per category. The checkpoint-only
baseline scored all 3,072 development collisions. It recovered zero exact
and zero inclusive B groups among 2,048 nominal trials. Exact PID truth
was available for 2,047 and membership for all 2,048. A threshold selected
on this panel accepted 25 charm, 16 up, 17 down and 22 strange events out
of 512 each. A separate training and inference smoke test assessed 48
collisions and produced no accepted candidates. Its 0/8 acceptance for each background
came from rejecting everything.

**GB005 (R441, R464, R466).** Four paired single-seed arms completed 640
pretraining and 1,280 main updates each. The 3,072-collision development
screen gave zero exact topology plus PID recoveries in 2,048 nominal B
trials per arm, including one unavailable and 15 incompatible trials.
Only the smaller, wider arm recovered one topology-only target and one
inclusive group. Historical confidence scores were missing, so the table
shows uncut counts. The wide range of background acceptance rules out a
simple capacity ranking.

.. list-table:: Development events containing a fake B, each out of 512
   :header-rows: 1

   * - Training collisions / width
     - Charm
     - Up
     - Down
     - Strange
   * - 2,000 / 128
     - 3
     - 7
     - 7
     - 9
   * - 2,000 / 256
     - 7
     - 10
     - 9
     - 12
   * - 20,000 / 128
     - 95
     - 109
     - 103
     - 115
   * - 20,000 / 256
     - 0
     - 1
     - 0
     - 0

**GB005–GB007 (R478, R527, R581).** On a diagnostic panel of 16 development
signal collisions, the retained partial-composite F1 lower bounds for
2,000 training examples at widths 128 and 256 were 0.00405 and 0.01181.
The corresponding 20,000-example values were 0.01030 and 0.01111.
The smaller-sample width gain was confined to H1. Only the 20,000/128
arm produced nonzero final-selected B overlap,
with higher background acceptance. Further fitting lifted the training
lower bound by 0.02080 while the development change was −0.00243
[−0.01024, 0.00590]. More generated-state exposure raised positive rows
from 2,091 to 6,524 but changed development F1 by −0.00106
[−0.01114, 0.00946]. Neither width nor exposure identified a winner.

Where daughter construction failed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**GB008–GB017 (R649, R681, R699, R735, R757, R797).** Of 53 affected
assignments, 21 failed cardinality, 10 charge and 22 both. Earlier rejection
left occupancy unevaluated. In the training diagnosis, 327 of 790 targets
lacked a supported daughter partition, including all 32 focused mixed H4
evaluations. GB012 improved shallow retained F1 by 0.09805 on 32 training
collisions and recovered one inclusive group in 64 B trials against zero for
the control. Exact and topology-only remained 0/64. Neither arm had full child
coverage for any of the 57 H4/H5 targets. Changes to assignment, daughter
losses and exact-child supervision failed to produce a reliable downstream
gain.

**GB018–GB029 (R875, R899, R915, R1029, R1083, R1141, R1178).** A
representation change made 75 of 206 targets newly admissible, but allowing
one daughter instead of two left all 32 paired native forests unchanged.
Restoring teacher prefixes raised supported targets from 234 to 306, while
selected B quality changed by +0.00997 [−0.00282, 0.02393]. In the lifecycle
trace, 148 useful lost transitions had unknown physical eligibility and 51
were invalid. Later replay resolved 148/192 event-height components.
The data could not uniquely attribute loss to a particular filter.

**GB030–GB038 (R1204, R1214, R1222, R1288, R1314, R1332, R1355).**
Daughter-group proposals improved H1–H3 quality by 0.04809 but violated
three background criteria. Penalties and joint type/subset selection did
not preserve that gain. On the reused development panel of 16 B-pair
collisions and eight collisions per continuum flavour, GB037's lower
prefilter threshold gained 0.01563 in selected B F1. GB038's objectness fit
gained 0.09054 [0.03647, 0.14575]. Accepted candidate counts rose from 4
to 6 in charm, 6 to 7 in down and 3 to 5 in up. Both interventions left
exact, topology-only and inclusive recovery at 0/32.

Why stronger local scores did not settle the choice
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**GB039–GB054 (R1379, R1413, R1435, R1443, R1447).** Reweighting,
continuation, retention, overlap, pointer ranking and daughter-count changes
at H3/H4 traded signal quality against background or lost quality downstream.
For example, GB041 raised selected B F1 from 0.16930 to 0.23200 but failed
all four background checks. GB047 improved count accuracy on training
graphs from 0.4844 to 0.7500, while development B F1 fell by 0.01698.
The H4 count and pointer-threshold changes left selected quality unchanged.

**GB055–GB069 (R1493, R1517).** H1 ranking, threshold, count, objectness,
assignment and subset losses addressed a larger observed loss before legal
retention than after it. Subset training restored retained H1 F1 to 0.2857,
close to the parent's 0.2844. Selected B F1 improved by 0.0160 over binary
cross-entropy but fell by 0.0169 against the untouched parent. Down and
strange acceptance increased.

**GB070–GB099 (R1566, R1594, R1610, R1694, R1712).** At H2, broader
labels, matching, attention and preservation losses, more updates and
additional data did not yield a qualifying improvement. Removing the
0.50 pointer cutoff increased retained H2 activity but reduced selected B
F1 from 0.23789 to 0.06980, a change of −0.16809 [−0.23946, −0.09310].
The 128 versus 32 training-collision comparison changed selected B F1 by
−0.00788 [−0.05433, 0.02724] despite lower background counts. These
development comparisons had only 32 signal B trials each.

**GB100–GB101 (R1746, R1752, R1766, R1772, R3260).** H3 adaptation
gained 0.04989 before filtering and lost 0.04901 after retention. Conflict
packing left selected B F1 at 0.22893. The original width-four beam scored
0.02083 on that development comparison. Raising the expansion cap to 256
left top-1 and oracle F1 unchanged while expanded daughter states grew from
102,528 to 163,230. The 80-collision diagnostic included 32 training
collisions and 48 development collisions. Its 64 training and 32 development
B trials remain separate, including for oracle recovery.

The extended GB101 programme
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Search, reranking and learned proposals (R1772–R2574).** Retention gained
0.10192 in pool F1 but only 0.03580 [0, 0.08864] at top-1 (R1772).
Structural ranking improved signal and worsened continuum acceptance
(R1868). In 29/30 processed training collisions, none of the four returned
forests met the joint B, H3 and H4 quality criteria. Two additional
collisions were unavailable (R2294). Exempting incomplete forests from a
completion preference gained 0.10556 on eight scored collisions,
but four of 20 nominal B slots were unavailable. The nominal bounds included
loss. A ten-collision supplement gave +0.05405 [−0.00193, 0.11277] and
worse H3 quality (R2460, R2472).

**Generated states and teacher transfer (R2574–R3684).** Context, support
refresh, replay, gradient isolation, type, cardinality, source and assignment
experiments repeatedly traded one category or depth for another. In R2906,
a fit with one supported mixed teacher target raised selected B F1 from
0.05729 to 0.17507 on four adaptive assessment collisions, while mixed F1
on the 12-collision fit panel fell 0.06296. The assessment used previously exposed training data.
Refreshing assignments improved H3 edge F1 by 0.02476 but reduced selected
B F1 by 0.04279 (R3466). The H4 variant improved teacher probability scores
but missed the gain and depth criteria (R3684).

**Same-checkpoint search and ancestry (R3690–R3700).** On a later
checkpoint and search configuration, width four beat greedy by 0.11654
[0.05554, 0.17232] on 16 signal collisions. Out of eight events per
flavour, charm and down each accepted one additional event and strange
accepted three more. Up was unchanged. All 96 views of 48 collisions were
preserved after aggregation failed and were reduced offline. Ancestry
guidance then gained 0.00103 [−0.03248, 0.03248], with charged H1/H2
losses. Exact, topology-only and inclusive recovery stayed at 0/32 per view.
The November programme closed without a finalist. The earlier and later
beam comparisons used different model and search histories.

What changed after the November programme
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Ancestry, H1 mapping and pairwise supervision (R3715–R4095).** Better
teacher discrimination coincided with a selected B F1 change of −0.02988
[−0.05730, −0.00662]. Most of that change was visible in the returned pool
(R3797–R3799). With certified pairwise supervision, 16 charged and ten mixed
pairs were available from 32 nominal collisions. Six mixed collisions lacked
parent state. The conditional gain was 0.00745 [−0.02211, 0.03704], below
0.020, with mixed upper-generation losses (R4095).

**Broader support and precursor diagnosis (R4095–R4620).** Broader
training, refreshed contexts, query assignment and representation changes
left limited same-state daughter support. At R4460 only 12/58 known H2
targets had that support, out of 68 nominal. The precursor review found
ranking inversions in 10/14 observations across six training collisions and
no unexpected disconnected gradient path. This closed the second programme
without identifying a causal neural repair (R4620).

**Detector features and H2/H3 transfer (R4620–R5154).** Type and projection
fits, partial relations, emission alignment and joint depth losses exposed
two distinct risks. H2 partial relations gained 0.04251 [0.00965, 0.08193]
against a fresh control on 26 of 32 paired collisions. The nominal bounds
[−0.14834, 0.22666] included the six unavailable mixed collisions, and mixed
F1 fell 0.07944 against the core reference (R4844). On another 16 training
collisions, joint H2/H3 supervision gained 0.18552 in H3 proposal F1 and
lost 0.00530 in selected B F1 (R5122).

**Missing children, detector support and coherent survival (R5154–R5730).**
Neutral-cluster, partial-label, rehearsal, refresh and generated-context
tests moved local quality without resolving upper-level survival. Supervision
of omitted children gained 0.04033 in H2 source F1 and 0.03290 in edge F1
but changed selected B F1 by −0.00186 on 32 collisions (R5370).
In a later 32-collision contrast, mixed H3 retained proposal F1 gained
0.03162 while coherent oracle F1 fell 0.05198 (R5596). The trajectories
differed, so these changes do not isolate a causal rejection step.

**H1 representations and loss design (R5730–R6456).** Context substitution,
private projections, query competition, pair residuals, partial labels,
renewed prefixes and quality regression repeatedly improved teacher scores
without sufficient native gains. One quality regressor changed just two of
32 selected forests, gaining 0.00203 [0, 0.00599] (R6332). Additional
training exposure did pass the primary comparison at +0.02182
[0.00371, 0.04300], but the same model lost 0.00744 against its parent and
0.04243 in mixed events (R6456). A matched control alone would have given
the wrong decision.

**Legal daughter sets and type support (R6456–R6626).** Adding positive
support improved H1 considered-proposal F1 by 0.02238. The difference
became −0.00385 among legal proposals and −0.01214 after retention
(R6568). The complete daughter-set objective gained just 0.00068 in
selected B F1 (R6602). Joint type learning then produced the result at
the top of this page. In the subsequent support check, 13 training contexts
and 208 queries yielded no eligible new alternative-type target. Of 16
retained candidates, 12 lacked complete labels. Of the four complete
labels, two failed charge requirements, one failed the object threshold and
one lacked the required type on the shortlist (R6622).

What would change the decision
------------------------------

The prefilter supervision proposal had only one eligible mixed training
target at R6626. Its effect on reconstruction was unmeasured. Preserve
physical constraints and mask unknown labels. Test whether a change brings
correct daughters through the legal, retained and returned stages together.
Measure each stage on matched candidate identities, then compare the final
selection against both the immediate control and the parent. Reopen
reranking only when a coherent pool shows enough attainable improvement.

Before a deployment claim, reserve a disjoint sample, process at least
2,000 collisions in each of the six categories, and report exact, inclusive,
continuous and background measures with availability and uncertainty.
Adaptive screening cannot replace this step.

Evidence trail
--------------

R numbers refer to the dated Generic B scientific review series, with R6611
denoting the underlying assessment. The :doc:`dashboard <_generated/status/index>`
retains the historical status, programme closeout and certified pairwise
downloads. SHA-256 prefixes for the December comparison are
``630530bd834c73a1`` for the assessment, ``ae1664c68957e497`` for R6612 and
``bc070ad1bd018ac7`` for R6622. The public account uses aggregate results.
Event identities, individual predictions and operational receipts stay
outside the published documentation.
