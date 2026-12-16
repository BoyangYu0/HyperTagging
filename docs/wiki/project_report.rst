HyperTagging project report
===========================

Research closeout · 16 December 2026 · Reviewed evidence through 04:25 UTC

Executive summary
-----------------

**Keep the reference model for research. No candidate has earned deployment as
a physical B tagger.** The project can produce detector inputs, train a shared
encoder, reconstruct a source-exclusive forest and evaluate it against retained
simulation truth. Getting the right detector particles into the same B candidate
remains the central difficulty. Even the less restrictive test of exact source
membership rarely succeeds on an independent development sample.

* In :doc:`Phase72 <phase72>`, adding a daughter-overlap objective reduced
  continuum events with a false B from **243 to 160 out of 8,000**. Both arms
  had **0 exact tags in 8,000 nominal B trials**. Seventeen trials lacked exact
  truth. This is evidence for better background rejection on that cohort.
* In :doc:`Phase85 <phase84_85>`, connecting a learned pair representation
  improved accepted source groups from **89 to 160 out of 256** on training
  data. Both arms returned **0/400** on fresh development. The improvement
  did not transfer.
* In the :doc:`December study <generic_b_review>`, jointly learning the mother
  type and daughter set improved selected B source F1 by **0.001033** against
  a matched control. The paired 95% interval was **[0, 0.003098]**, below the
  planned 0.020 gain. The 32 collisions had already informed development.
  Independent coverage for this comparison remains **0/12,000**.

The most useful next experiment would measure where legal, correctly labelled
groups first disappear and whether better supervision there improves the
generated forest. A larger model or another ranking pass needs evidence that
it can recover candidates that the present pipeline misses.

How to use this report
----------------------

The :doc:`study review <study_review>` covers the historical implementations,
training and reconstruction phases and continuous research through CR054.
The :doc:`Generic B review <generic_b_review>` follows the later work through
December, including negative results, incomplete operations and diagnostic
limits. The :doc:`technical guide <pipeline>` traces data production through
training, inference, evaluation and deployment. The
:doc:`dashboard <_generated/status/index>` and
:doc:`download catalogue <_generated/status/downloads>` preserve the measurements.

The cutoff includes scientific reviews through 6626. The November programme
closed without a qualifying finalist. The subsequent research used additional
diagnostic comparisons. A follow-up on prefilter supervision had reached
training preparation at the cutoff. Its effect on reconstruction remains
unknown. This report reviews recorded studies and performs arithmetic checks
on saved aggregates. It introduces no new model fit or test-set measurement.

What counts as success
----------------------

In a simulated B-pair collision the detector records tracks and clusters.
HyperTagging predicts which particles came from which decay, their particle
identities (PID), and the sequence of intermediate mothers. Reconstruction
works upward from detector objects. An early wrong merge can prevent both B
candidates from being recovered, even if the remaining links are correct.

.. list-table::
   :header-rows: 1

   * - Question
     - Measurement and unit
     - What it leaves open
   * - Is the right group present?
     - Source F1 gives partial credit for overlap. Inclusive recovery needs exact detector-source equality per B.
     - A matching group may have the wrong decay tree or PID.
   * - Is the decay correct?
     - Topology requires the recursive structure. Exact tagging also requires the retained PID labels.
     - Reduced truth can omit physical daughters. Efficiency against full generator truth is unestablished.
   * - Would the model select it?
     - Greedy and model-ranked top-1 use detector inputs. An oracle scores the best retained alternative after inference.
     - A pool success is useful only if a deployable score can find it.
   * - What is the background cost?
     - Count continuum collisions with an accepted B, separately by flavour. Score retained component recovery separately.
     - A lower fake rate can also arise from rarely proposing a B.

The two B trials in a collision are correlated. Count a collision once per arm,
keep its two slots together for uncertainty, and never add full and half views.
Distinguish a known miss from unavailable truth. A legal tree with exact
daughter-sum four-momentum can still be physically wrong. See :doc:`evaluation`
for the matching, weighting, eligibility and uncertainty conventions.

Findings that changed the direction of the project
--------------------------------------------------

1. Input quality and structural validity are separate from tagging quality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The unified implementation replaced several incompatible legacy input paths
with a detector-first, versioned event record. Masks, charge, detector-source
identity, retained truth and role assignments now have explicit contracts.
The historical data campaigns demonstrate that the producer can operate at
scale. Reproducing a given run still requires its exact external shards,
selection, normalization and checkpoint lineage. A successful CPU fixture
cannot establish that those external inputs are available or equivalent.

The static GB001 census illustrates the target problem. Among 40,000 nominal
training B predicates, 34,819 met the accepted membership conditions and only
6,378 met the recursive topology and PID conditions. These counts describe the
stored targets. They cannot be used as learned efficiencies or a universal
physical ceiling. In the narrower :doc:`CR032 audit <cr032>`, 14 charge
incompatibilities alone capped accepted membership at 50/64, below the
required 61. The other 50 cases still had to be reconstructed correctly.

2. Better local scores did not reliably improve complete reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :doc:`historical comparisons <study_review>` tested representation,
checkpoint choice, training schedules, generation depth, loss weighting,
proposal search and ranking. Measures such as parent accuracy, pair geometry,
edge F1 and nontrivial component recovery expose different failure modes.
They frequently moved in different directions. In :doc:`Phase71 <phase71>`,
doubling the auxiliary teacher weight reduced false B events from 293 to
281 out of 8,000 but reduced exact nontrivial components from 308 to 148
out of 18,536. Neither arm recovered an inclusive B group.

:doc:`Phase72 <phase72>` gives the clearest positive local result. Both arms
used the same 70,000-event training set, 4,376 updates and matched validation
collisions. With the overlap weight increased from zero to one, nontrivial
components rose from 260 to 342 out of 18,409. The fake-B rate fell from
3.0375% to 2.0000%, a change of **−1.0375 percentage points** with a paired
95% interval of **[−1.4625, −0.6000]**. Inclusive memberships changed from
two to one out of 8,000. Neither scope recovered a coherent pair. The
background result merits replication with signal sensitivity held in view.

3. Exact group production fails before final selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All four :doc:`Phase74 <phase74>` combinations of encoder width and pretraining
objective memorized 32/32 tiny raw groups. Each accepted 27. The 256-wide
assembly variant found the only held-out group, 1/400, while accepting 72/400
continuum collisions. The other three accepted 24 to 52. This single recovery
does not identify a winning architecture. Gradient routing, partition probes
and optimizer interventions are detailed in :doc:`previous_studies`.

The fresh Phase85 failures occurred at raw group production. The correct
groups were already absent before acceptance. In :doc:`Phase86 <phase86>`,
154 of 455 eligible mothers on an inspected training panel suffered an
irreversible wrong merge and 147 suffered a ranking or source-selection
failure. A group with the right source union can still have the wrong daughter
structure. Only four fit witnesses passed a necessary deep-height check,
below the five planned for that contrast.

4. Beam search and generated-state learning depend on what survives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :doc:`Generic B series <generic_b_review>` moved from feasibility to
matched native rollouts. On the 16 development B-pair collisions (32 B trials)
within the original 80-collision diagnostic, a width-four policy scored
0.02083 on selected B source F1 against 0.22893 for greedy. A later policy on its own panel improved F1 by 0.11654
but failed background checks for charm, down and strange continuum. The two
effects belong to different policies and comparisons. Neither justifies a
general preference for one search width.

The later studies varied the training states, assignment, head updates,
mother type, relation losses and supervision of daughter sets. Teacher
improvement sometimes accompanied worse native scores. Training on a fixed
state optimizes decisions conditional on reaching it. Inference also has to
produce the relevant state, keep it in the beam and select its continuation.

.. list-table:: Final H1 diagnostic on the same 32 exposed training-role collisions
   :header-rows: 1

   * - Selected B source F1
     - Parent
     - Frozen type
     - Joint type
     - Joint oracle@4
   * - Charged, 16 collisions
     - 0.197308
     - 0.206084
     - 0.208149
     - 0.221066
   * - Mixed, 16 collisions
     - 0.273962
     - 0.217374
     - 0.217374
     - 0.239863
   * - Equal-category mean
     - 0.235635
     - 0.211729
     - 0.212761
     - 0.230464

Both continuations lost **0.056588** on mixed events relative to the parent
(paired 95% interval for joint minus parent **[−0.117002, −0.001292]**).
The mixed deficit was already present with the type weights frozen. Against the frozen control, even the joint model's
oracle@4 gains only **0.018736** on these saved outputs. Reranking those
outputs alone cannot reach the 0.020 target. This bound is specific to the
returned forests, the fixed comparator and the inspected panel.

The :doc:`December download <_generated/status/index>` records the original
source and checkpoint digests, category and depth measurements, paired
intervals, support counts and costs. Its primary statistic first averages the
two B slots, then 16 collisions within each category, then the two category
means. Intervals use 2,000 saved stratified whole-collision draws. They omit
training-seed variation and cannot correct for repeated inspection.

Future development and decision criteria
-----------------------------------------

**First, test support before changing the model.** Trace a fixed sample from
retained label through legal query, proposed daughter group, accepted group,
surviving forest and selected candidate. Keep charge, cardinality, source
exclusivity and truth separation unchanged. Of 16 alternative-type candidates
in the last support check, 12 lacked complete labels and four had no legal
query. A proposed correction should show how many targets become eligible in
each category and at each depth. One mixed training target can check a
mechanism but cannot establish a population effect.

**Then test one change against a matched control.** If the lost targets
have trustworthy labels before filtering, compare masked supervision there
with zero added weight. Hold the optimizer history, exposure, search budget,
normalization and final checkpoint rule fixed. Evaluate generated trajectories
even if teacher loss worsens. If legal targets are scarce, investigate label
construction and detector coverage before repeating the fit. If legal groups
are generated and dropped, test retention with a fixed proposal budget.
Only invest in final ranking when a measured oracle gap can meet the target.

**Require evidence of transfer.** Freeze an intervention and its practical
margin before drawing a fresh development cohort. Include independent training
seeds. Report category and depth changes, source and edge F1, exact and
inclusive recovery, coherent pairs, PID and background acceptance. Repeat
promising work on the same reserved assessment collisions for each arm,
with at least 2,000 distinct processed collisions in each of charged, mixed,
ccbar, uubar, ddbar and ssbar. Keep the sealed test separate. Report losses,
unavailable denominators and bounds. Do not select a winner from a pooled gain
that conceals a failed category safeguard.

**Validate the physical and deployment claims separately.** Audit a
representative matched mDST sample for lost daughters, unmatched tracks,
shared clusters, particle vocabulary and truth coverage by channel. Compare
against a physical tagging reference only after aligning the event selection,
channel definition, candidate multiplicity and background operating point.
Verify PyTorch, exported level graphs and the basf2 candidate builder on
identical detector inputs. Measure numerical differences, candidate identity,
calibration, wall time and peak memory. A successful export alone cannot
establish end-to-end equivalence.

Evidence and reproducibility
-----------------------------

* :doc:`study_review` and :doc:`studies` give the study inventory, dated
  reports and the distinctions between diagnostics, simulations and validation.
* :doc:`generic_b_review` and :doc:`_generated/status/generic_b_history`
  distinguish the November decision from the subsequent research.
* :doc:`pipeline` describes the public commands and the additional state
  needed to reproduce the research variants. The public aggregates exclude
  detector records, checkpoints and identifying operational information.
* :doc:`_generated/status/downloads` retains earlier measurements in their
  original definitions. The December result appears under
  ``generic-b-joint-typed-set-v1.json``. Recompute means from unrounded
  inputs. Displayed values round independently.
