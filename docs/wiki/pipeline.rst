From mDST to a reconstructed decay
==================================

A reproducible result connects the detector events, the fitted
model, the search policy and the truth population used for scoring. Preserve
their identities together. The public implementation below runs the standard
hierarchical model. The final section explains which later Generic B research
variants require their own source and evidence.

.. list-table::
   :header-rows: 1
   :widths: 23 39 38

   * - Stage
     - What passes to the next stage
     - What to check first
   * - Production
     - V4 event shards, metadata and completion markers
     - Source ranges, counts, hashes, detector masks and retained links
   * - Selection
     - Immutable source roles, index and validation reservations
     - Collision uniqueness, exclusions, training statistics and capacity
   * - Training
     - Pretraining and reconstruction checkpoints, configuration and logs
     - Actual exposures, transfer, validation support and selection reason
   * - Inference
     - Ranked forests, scores, search limits and failure records
     - Detector-only projection, source exclusivity and daughter sums
   * - Assessment
     - Per-event decisions and reduced metrics with denominator counts
     - Fixed cohort, paired uncertainty, coverage and missing truth

Run commands from the Git root. Use :doc:`setup` for the locked project
environment and :doc:`workflows` for two small CPU training checks. Real
inputs, compiled Belle II software, trusted checkpoints and compute allocations
are external. The shell variables below name local inputs and **new**, distinct
output locations on the data volume. Keep the resolved commands, source commit,
environment lock, data and checkpoint digests, seeds and actual exits with
the run. Never write results into an input location.

1. Produce and inspect detector events
--------------------------------------

In a basf2 shell, set ``MDST`` to one simulated input file and ``PILOT`` to a
new Parquet file. The documented preprocessing release is ``release-08-03-00``.
This example reads at most 50 events and uses an inclusive entry range.

.. code-block:: bash

   python3 scripts/preprocess_mdst.py \
     --input "$MDST" --output "$PILOT" \
     --schema-version direct-mdst-tree-v4 --entry-sequence 0:49 \
     --max-events 50 --event-buffer-size 32 --row-group-size 16 \
     --leaf-kinematics-mode raw_track_predicted_pid \
     --track-fit-policy max_p_value_then_pion_fallback-v1

Return to the project Python environment to read the file.

.. code-block:: bash

   python scripts/verify_preprocessing.py --input "$PILOT" \
     --all-events --check-tree --check-p4 --check-charge --check-pid

Check the validated count against the intended range and inspect the PID
summary. The verifier checks links, acyclicity, height ordering, copy
references, charge and four-vector sums. The PID option prints distributions.
A clean tree can still be missing detector objects.

* The producer selects a reconstructed track fit by maximum p-value with a
  pion fallback. The alternative closest-pion fit is a distinct policy.
  Keep measured three-momentum and charge. Raw-track input PID starts unknown.
  Neutral ECL clusters use the photon hypothesis and exclude track matches.
  Preserve KLM availability and associations. A missing measurement has a
  false mask even when the stored number is zero.
* MC associations and the reduced particle vocabulary define the retained
  training forest. Detector leaves have height zero. A mother has height one
  plus the maximum daughter height. Persist the identities of the contributing
  detector objects through copying, pruning and composite construction.
  Retained completeness can coexist with missing physical daughters.
* Each V4 Parquet row contains one ``event_json`` payload. The metadata
  sidecar and final ``.complete`` marker bind counts, provenance, versions
  and digests. For production, give each shard disjoint source ranges, one
  ``--entry-sequence`` per input and worker-generated
  ``--production-provenance-json``. Validate both files against the marker.
  Reject incomplete or mismatched publications. Keep debug MC kinematics
  out of every training input.

See :doc:`dataset` for node fields and :py:mod:`hypertagging.preprocessing.schema_v4`
for the stored specification. The pilot alone cannot supply scientific splits.

2. Freeze roles and build the index
-----------------------------------

Group whole source shards before selecting examples. Keep training, checkpoint
selection, adaptive development, independent assessment and sealed test usage
distinct. Check collisions across sources and against all previous reservations,
including supplemental cohorts. A different file offset can still identify the
same collision. Never choose the assessment sample using target difficulty or
predicted quality.

``scripts/build_training_selection.py`` is specific to the historical reduced
campaign. It checks the source revision, task schedule, categories, KLM policy
and 200 shards of 5,000 events. Its full selection contains 865,000 training
and 50,000 validation events, excluding stress and sealed test. These are
selection sizes, not counts used by every study. For that campaign, validate
the existing manifest set under ``ROLES``. For a different campaign, supply its
own authenticated selection and skip this campaign-specific check.

.. code-block:: bash

   python scripts/build_training_selection.py --output-dir "$ROLES" --validate-only

Set ``SELECTION`` to the approved source-role JSON and ``INDEX`` to a new
index filename. This example uses the retained ``complete_only`` target policy.

.. code-block:: bash

   python scripts/build_dataset_index.py --selection-manifest "$SELECTION" \
     --include-splits train validation --scientific-mode \
     --target-policy complete_only --output "$INDEX"

The full scan must pass event identity and selection-to-sidecar-to-marker
checks with sealed test unopened. Preserve the manifest and index hashes.
A sidecar merge or a prefix of events cannot replace this scan. Inspect
mother counts **per height**, maximum daughter cardinality and node counts
against the decoder and search limits. Resolve overflow before fitting.
Changing the target policy changes the required capacity and denominators.

The loader batches masked variable-length rows. Track and ECL statistics use
available training observations only. The KLM encoder has fixed physical
scales. Common and composite features stay in physical units until the model
applies its runtime transform. Reuse it after PID updates and every new
composite. Slots with no training support use identity scaling. Preserve
feature order, PID vocabulary, masks and normalizer state at every handoff.

3. Pretrain the shared encoder
------------------------------

The following templates use the public ``small_candidate`` architecture,
conditional on a passing capacity scan. Its contextual width is 128, the
hyperbolic width is 32 and it uses four attention heads, four context layers,
a 512-wide feed-forward network, 32 queries and maximum cardinality 16.
``production_baseline`` has widths 256 and 64, eight heads, six layers and a
1,024-wide feed-forward network. If reproducing its per-level design, bind
the resolved query and cardinality overrides explicitly in both trainers,
for example ``--n-queries-by-level 1:32,2:24,3:16`` and
``--max-cardinality-by-level 1:8,2:10,3:12``. These numbers can overflow a
given dataset. Inspect the resolved architecture in the checkpoint.

Use the reviewed protocol for optimizer steps (``PRE_STEPS`` and ``RECO_STEPS``),
batch size (``BATCH``), positive channel memory size (``MEMORY``), validation
counts (``VALID_N`` and ``ROLLOUT_N``), validation cadence (``EVERY``, in
updates) and seed (``SEED``). Set ``PRE_DIR`` and ``RECO_DIR`` to different
new run directories. The GPU commands below run **inside an allocated
HTCondor job** with the corresponding environment. They do not submit jobs.
Consult ``docs/condor.md`` and the GPU guide for site setup.

.. code-block:: bash

   python scripts/train_hyperbolic_pretrain.py \
     --data "$SELECTION" --dataset-index "$INDEX" --scientific-mode \
     --model-preset small_candidate --ablation full_revised \
     --max-steps "$PRE_STEPS" --batch-size "$BATCH" --seed "$SEED" \
     --curriculum-mode progressive --channel-memory-size "$MEMORY" \
     --channel-zero-positive-action fail --validation-events "$VALID_N" \
     --validate-every "$EVERY" --best-metric validation_full_training_objective \
     --best-mode min --num-workers 0 --device cuda --output-dir "$PRE_DIR"

Detector and composite adapters feed shared contextual attention and a
Poincaré representation. The default four phases spend 20%, 25%, 30% and
25% of the schedule on detector topology, exact tree geometry, channel
memory and corrupted composites respectively. Allocate positive time to
each phase. Count actual optimizer updates, event presentations and unique
collisions separately. Keep the hyperbolic and variance/covariance operations
in FP32 under mixed precision.

Inspect the named validation views, parent negative availability, cross-event
channel positives, leaf PID support, effective rank and boundary fraction.
A low loss with absent support is uninformative. Select the configured
validation optimum, set ``PRE`` to its path and record its digest. Verify its step,
phase and objective. The last saved state may be a different model.
:doc:`training` details the terms, masks and reductions.

4. Train and select the reconstruction model
--------------------------------------------

This example keeps the transferred encoder frozen for the whole schedule.
It trains the reconstruction heads and selects by free-rollout edge F1.
Keep the rollout subset within the fixed validation cohort.

.. code-block:: bash

   python scripts/train_level_reconstruction.py \
     --data "$SELECTION" --dataset-index "$INDEX" --scientific-mode \
     --model-preset small_candidate --ablation full_revised \
     --pretrained-encoder "$PRE" --freeze-pretrained-encoder-steps "$RECO_STEPS" \
     --max-steps "$RECO_STEPS" --batch-size "$BATCH" --seed "$SEED" \
     --target-policy complete_only --max-validation-events "$VALID_N" \
     --rollout-validation-events "$ROLLOUT_N" --validate-every "$EVERY" \
     --rollout-validate-every "$EVERY" --best-metric predicted_edge_f1 \
     --best-mode max --rollout-pid-kinematics-mode soft_decision_hard_construction \
     --num-workers 0 --device cuda --output-dir "$RECO_DIR"

Check the encoder transfer report for missing, unexpected and shape-mismatched
keys. Transferring the leaf PID head requires a separate option. At each height
the model first predicts charge-compatible track PID, rebuilds kinematics,
then refines the context and emits an unordered set of mother queries. SciPy
Hungarian matching assigns queries to targets using type and soft daughter-set
overlap. The objective trains object presence, type, cardinality, pointers
and the configured auxiliary terms. Matching cost only chooses assignments.
Scheduled sampling can replace a teacher forest with model-generated state.
Count unreachable targets and record the fallback or masking rule.

Scientific selection maximizes ``predicted_edge_f1`` or
``micro_complete_target_efficiency``. The latter checks source set and
mother type and can pass with incorrect intermediate topology. Require
supported rollout, edge and four-vector counts, tree validity of at least
0.999, complete daughter-sum closure at the recorded tolerance and zero
recursive source conflicts. A missing eligible checkpoint is a failed
selection. Keep teacher-forced loss separate.

Save the selection reason, validation identities, inference thresholds and
trained-confidence flag with the chosen checkpoint ``RECO``. For exact resume,
use ``--resume`` in a fresh directory with zero loader workers and the same
data order, schedules and contracts. Restore optimizer, scheduler, scaler,
RNG, sampling and curriculum state. Loading weights alone starts a new fit.

5. Evaluate the selected pair on CPU
------------------------------------

Set ``PAIR_REPORT`` and ``GREEDY_REPORT`` to separate, unused JSON output
paths in a fresh directory. Set ``COHORT`` to a reserved
``hypertagging-reconstruction-evaluation-cohort-v1`` validation manifest and
``N`` to its exact count of unique ordered event UIDs. The evaluator checks
the count, sequence hash, validation role and sealed-test prohibition. Verify
disjointness from training, selection and adaptive use separately. Automatic
cohort selection can reuse checkpoint validation events.

.. code-block:: bash

   export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
   python scripts/validate_reconstruction_checkpoint_pair.py \
     --pretraining-checkpoint "$PRE" --reconstruction-checkpoint "$RECO" \
     --output "$PAIR_REPORT"
   python scripts/evaluate_full_decay.py \
     --pretraining-checkpoint "$PRE" --reconstruction-checkpoint "$RECO" \
     --data "$SELECTION" --dataset-index "$INDEX" --split validation \
     --event-uid-manifest "$COHORT" --max-events "$N" --scope both \
     --truth-topology-mode checkpoint_direct --threads 2 \
     --deterministic-algorithms --output "$GREEDY_REPORT"

The pair validator checks feature and PID contracts, key coverage, shapes,
dtypes and exact encoder tensors. Only a documented fine-tuning comparison
should use ``--allow-finetuned-encoder`` on both commands. Check parent
digests independently, since compatible tensors alone cannot establish
the intended training history.

Strict inference removes truth PID, ancestry, stored composites, geometry,
completeness and channel labels before any model call. Only pre-existing
parentless roots can become daughters. In this rollout mode, persist hard
PID for raw tracks, sum daughter four-vectors and charges, and rebuild
source masks, PID summaries and features. Enforce one parent and disjoint
recursive detector sources within each hypothesis. For instance, if two candidate mothers share the
same calorimeter cluster through different copies, they may compete but
cannot coexist. Never repair a forest using truth.

* Omitting beam flags gives greedy inference. For a second report with
  full-depth search, use a fresh output and add ``--beam-search --beam-width 4``
  with ``--beam-oracle-k 1 --beam-oracle-k 4``. Record all proposal, pruning and node
  limits. Width alone does not determine the explored population.
* ``--beam-width 4`` alone requests the separate bounded proposal-set ranking
  diagnostic. Its subset and score differ from full-depth search. Report
  model-ranked top-1 separately from truth-assisted pool recall. Inspect
  truth only after generation and ranking finish.

Read :doc:`reconstruction` for search semantics and :doc:`evaluation` for
the metric contract. At closeout, retain these distinctions.

* Compute source F1 as twice the overlap divided by the sum of predicted and
  true set sizes, and IoU as overlap divided by union, on defined support.
  For example, two correct sources in a three-source candidate against four
  true sources give F1 of 4/7 and IoU of 2/5. This candidate fails exact
  membership. Track missed targets, extra proposals, edge quality, topology
  and PID separately. State the matching and aggregation used for each metric.
* Full and half scopes reuse collisions. A B pair supplies two nominal B
  trials and one event trial. Exact tagging requires retained topology and
  PID. Inclusive grouping requires an actual composite with the exact source
  set. Keep continuum fake-B acceptance and retained-component recovery
  separate. Recursive momentum closure checks arithmetic only.
* A complete comparison requires at least 2,000 distinct processed collisions
  per arm in **each** of charged, mixed, ccbar, uubar, ddbar and ssbar. Report
  nominal, processed, failed, incompatible and unavailable counts by category.
  Use the same collisions across arms and resample whole paired collisions
  for uncertainty. Record per-height support, channel coverage, latency,
  memory and compute. Label any smaller beam sample separately.

6. Export and test a compatible deployment
------------------------------------------

In the export environment, inspect the selected reconstruction checkpoint and
the proposed graph dimensions first. ``BUNDLE`` names a new directory.
The six levels and two capacities below are illustrative. Verify coverage
against the intended data before producing the bundle.

.. code-block:: bash

   python scripts/export_full_decay_onnx.py "$RECO" "$BUNDLE" \
     --levels 1 2 3 4 5 6 --max-nodes 128 --max-sources 128 --dry-run

Remove ``--dry-run`` only for the validated export. The v2 manifest binds
each level's query and cardinality shapes, graph hashes, normalizers,
feature order, PID rules, permitted releases and search policy. In basf2,
supply reconstructed, daughterless ParticleLists selected consistently with
training. The module writes at most one selected root to a new list.
Check source deduplication, numerical agreement and valid candidate creation
on matched events. Compare efficiency, purity and calibration separately.
Deployment ranks coherent proposal subsets by summed confidence, so offline
full-depth performance cannot establish deployment performance. See :doc:`basf2`.

How to read the later Generic B studies
---------------------------------------

These variants use research-specific checkpoint loaders, target builders,
observers and controls. The standard CLI examples above cannot recreate them
from the public encoder preset alone. See :doc:`generic_b_review` for the
evidence and :doc:`evaluation` for the December comparison's observer.

* **Generated support.** Capture detector-only native trajectories from the
  specified checkpoint, freeze call order, logits and source identities, then
  join truth offline. Keep teacher-supplied forests separate from states
  the model actually visits. H1, H2 and H3 refer to generation heights.
  Preserve unreached calls and distinguish proposed, retained and selected
  groups. A refreshed checkpoint can change which targets are reachable.
* **Partial labels.** The offline H1 pair study checks unique reconstructed
  associations across aliases and reciprocal immediate-parent links. Equal
  certified parents supply positives and distinct certified parents supply
  negatives. Conflicts and unknown endpoints stay masked. An observed edge
  from an incomplete mother cannot certify all missing siblings. Keep the
  exact raw event identity separate from the Parquet row offset.
* **Fitting and ranking.** Variants change which query receives supervision,
  which head or encoder tensors receive gradients, or whether the loss
  compares individual pointers, pairs or typed daughter sets. A query
  distribution normalized over certified pairs can differ from one competing
  over every legal native pair. Preserve the exact support mask, weights,
  normalization domain, anchor, optimizer moments and frozen reference heads.
  Compare like-for-like search settings and record whether a change affects
  model outputs, local retention or final ranking.
* **Evidence.** Score every valid final checkpoint with the specified native
  observer, including when a teacher report failed. A reused training-role
  assessment measures adaptation. Repeated views do not create independent
  events. Require separate assessment and background coverage before any
  generalization claim.
