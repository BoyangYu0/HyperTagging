# Training and evaluation

Follow the [study loop](study_loop.md) for study sequencing, evaluation cadence
and dashboard publication. This guide defines training commands and contracts.

## Local CPU verification

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
python scripts/train_hyperbolic_pretrain.py \
  --dry-run --tiny --device cpu --max-steps 2 --batch-size 2
python scripts/train_level_reconstruction.py \
  --dry-run --tiny --device cpu --max-steps 2 --batch-size 2
python scripts/execute_notebook_smoke_tests.py \
  --keep-output /tmp/hypertagging-notebooks
```

These commands use synthetic fixtures. They validate software behavior and do
not measure physics performance.

## Reconstruction training

The [end-to-end guide](wiki/pipeline.rst) gives the scientific pretraining,
frozen-transfer, checkpoint validation and evaluation commands in dependency
order. Use the same authenticated selection and index for both trainers.
Scientific pretraining requires positive channel memory,
`--channel-zero-positive-action fail` and time in all four progressive phases.

Select `tiny_cpu`, `gpu_debug`, `small_candidate` or `production_baseline` with
`--model-preset`. The YAML architecture snapshots under `configs/model_presets`
include version metadata outside the CLI schema. Use `--config` only for a
mapping of recognized parser settings. Explicit flags override those settings.
Specify any per-level query and cardinality overrides explicitly and check the
resolved checkpoint architecture against the indexed capacity scan.

For a frozen-encoder comparison inside an allocated HTCondor job, set
`SELECTION`, `INDEX` and `PRE` to the approved manifest, index and matching
pretrained checkpoint. Supply a fresh `RECO_DIR` and the protocol's update
budget, batch size, seed, validation counts and cadence. This example assumes
the indexed targets fit the `small_candidate` capacities.

```bash
python scripts/train_level_reconstruction.py \
  --model-preset small_candidate --data "$SELECTION" --dataset-index "$INDEX" \
  --scientific-mode --pretrained-encoder "$PRE" --target-policy complete_only \
  --max-steps "$RECO_STEPS" --freeze-pretrained-encoder-steps "$RECO_STEPS" \
  --batch-size "$BATCH" --seed "$SEED" --num-workers 0 \
  --max-validation-events "$VALID_N" --rollout-validation-events "$ROLLOUT_N" \
  --validate-every "$EVERY" --rollout-validate-every "$EVERY" \
  --best-metric predicted_edge_f1 --best-mode max \
  --device cuda --output-dir "$RECO_DIR"
```

Scientific mode requires maximizing `predicted_edge_f1` or
`micro_complete_target_efficiency`. The CLI's default teacher-forced loss
and minimization mode are incompatible with scientific selection. Check
encoder key and shape coverage and preserve the transfer report. Exact
mid-epoch resume requires zero loader workers and a fresh output directory.

The real-parquet CPU pilot below is diagnostic and separate from scientific
selection and from the fixture-only dry run:

```bash
python scripts/train_hyperbolic_pretrain.py \
  --data /path/to/tiny.parquet --device cpu --max-steps 2 --batch-size 2 \
  --output-dir /tmp/hypertagging-pretrain
python scripts/train_level_reconstruction.py \
  --data /path/to/tiny.parquet \
  --pretrained-encoder /tmp/hypertagging-pretrain/checkpoint.pt \
  --device cpu --max-steps 2 --batch-size 2 \
  --output-dir /tmp/hypertagging-reconstruction
```

## Data controls

`stable_split_name` hashes stable `event_uid` values and can group by source
file and/or physics category. Duplicate event IDs are rejected before
splitting. `MaskedFeatureNormalizer` fits each feature only from available
training-split values, stores its state with the checkpoint, and leaves missing
positions at masked zero after transformation.

The historical metadata-only bridge from the 15-key `train_035k` selection to
the 16-key loader contract is recorded in the dated
[repromotion package](training_selection_repromotion_20260831.md) and its
[one-use publication boundary](training_selection_repromotion_publication_20260831.md).
Neither record is selection activation or training authorization.

Production loaders should stratify diagnostics by exact channel ID,
multiplicity, depth, source category, and rare/unseen channels. Exact channel
IDs are not the only channel objective.

## Losses and logging

Hyperbolic runs log exact-edge tree-relation loss and accuracy, topology-safe
directed-parent ranking loss/accuracy and its eligible-negative denominator,
radius-depth, pooled-channel, variance, covariance, per-loss gradient norms to
the hyperbolic projection, per-projection gradient norms, and
the collapse diagnostics documented in
`docs/hyperbolic_level_autoregressive_reconstruction.md`.
Validation prefixes the main principal/relation metrics by its named curriculum
view and always emits separate FSP-only and truth-guided-multilevel relation
accuracy/denominator diagnostics, even for a one-batch bounded validation.
Exact structural relation inputs are target-only
by default; `truth_guided_structural_relation_inputs` is a compatibility
ablation and is serialized with the training configuration.

`validate_every` triggers held-out validation over a fixed event cohort.
Scientific mode uses fixed validation-role UIDs selected by stable hash or
restored from the run contract. Set `--validation-events` explicitly in
pretraining. Otherwise the event limit falls back to the product of
`validation_batches` and batch size.
Validation aggregates total/component losses, relation accuracy,
topology-safe parent ranking, tree distance, radius monotonicity,
variance/covariance/effective rank/boundary fraction, channel retrieval, and
leaf PID accuracy/entropy. Pretraining preserves its configured full-objective
`best.pt`; optional diagnostic best tracks cover principal topology, parent
ranking, tree distance, non-collapse, and channel retrieval without replacing
that principal selection rule. `latest.pt` and `checkpoint.pt` remain separate.
`log_every` controls training-log cadence.

Reconstruction runs log object/no-object and mother-type accuracy, Level-1
pointer precision/recall, component losses, Hungarian matches, and both
teacher-forced/free-rollout results. Full evaluation helpers report exact tree
match, edge precision/recall/F1, validity, p4 closure, node count, and maximum
depth. Production reporting should additionally group reconstruction
efficiency by channel, multiplicity, and depth.

The rollout `micro_complete_target_efficiency` counts eligible mothers whose
recursive detector-source set and mother PID are recovered. It does not compare
their internal daughter topology and is not a teacher-forced accuracy or a
full-tree success rate. A mother with the correct leaf set and type can pass
this metric while its intermediate hierarchy fails strict LCAG. The legacy
`root_reconstruction_success` accepts any matching root signature, including
an isolated input leaf; `canonical_subtree_exact_match` also includes leaves.
Use the strict full-decay metrics for hierarchical reconstruction claims.

Reconstruction has independent `best_teacher_forced.pt`,
`best_rollout_edge_f1.pt`, `best_rollout_complete_target_efficiency.pt`,
`best_rollout_depth_fraction.pt` and `best_rollout_tree_validity.pt` tracks,
plus `latest.pt` and `checkpoint.pt`. A rollout track can update only on a validation
step that actually ran rollout. The configurable `best.pt` compatibility alias
records its metric, mode, denominator, validation event UIDs, rollout/constraint
policy, PID mode, thresholds, and selection reason. Resume rejects changed
checkpoint-selection semantics. A rollout checkpoint can become primary only
when its rollout denominator and edge/p4 denominators are nonzero, tree
validity is at least 0.999, p4 closure is complete at the serialized tolerance,
and recursive-source conflicts are zero. Teacher-forced loss remains an
independent diagnostic track.

Source-bound frozen-encoder transfer contracts retain the original
`hypertagging-reconstruction-transfer-probe-v1` 100-step profile. The versioned
`hypertagging-reconstruction-transfer-probe-v2-headwarmup-200` profile is
restricted to the step-3282 calibration and differs only by setting the
optimizer/LR horizon, encoder-freeze horizon, and transferred-leaf-head freeze
horizon to 200. It retains the v1 seed, batches, fixed validation/rollout
cohorts and cadences, architecture, target policy, scientific primary-selection
gates, source immutability, and sealed-test prohibition. Rendering emits an
explicit `sbatch` command but never submits it; the terminal receipt validates
the result's optimizer-step count against the selected version rather than a
hard-coded horizon.

The follow-up
`hypertagging-reconstruction-transfer-probe-v3-query-activation-balance`
profile is restricted to step 3282 and the original 100-step horizon. A
read-only saved-checkpoint diagnostic on restored fixed-validation UIDs found
that every level-1 query was below the unchanged 0.5 object threshold at both
steps 100 and 200; no query also supplied the two pointer probabilities above
0.5 required by its predicted cardinality. The v3 arm therefore changes only
the matched-positive focal weights for the two binary decoder decisions from
2/4 (object/pointer) to 16/16. The value 16 is fixed from the registered
32-query capacity and median two level-1 mothers. It does not change the
encoder, checkpoint, horizon, data roles/cohorts, seed, inference thresholds,
rollout denominators, or primary eligibility gates.

`scripts/diagnose_reconstruction_query_activation.py` is a fail-closed,
read-only validation diagnostic. It restores saved validation UIDs, rejects any
data module with test rows, checks checkpoint hashes before and after use, and
emits schema-versioned finite query/null probabilities, exact inference-stage
counts, Hungarian costs and class margins, derived continue/stop probabilities
(the architecture has no separate depth head), pre-/post-pruning node depth,
representability/loss slices, and gradient reachability.

The first v3 optimization rollout exposed a runtime-normalization support bug:
the data-fitted composite normalizer has zero training observations for the
runtime-only pointer-confidence mean/minimum slots, so its numerical 1e-6
fallback scale mapped an ordinary 0.51 confidence to 510,000 and overflowed
FP16 on the next scheduled-sampling pass. Runtime normalization now uses
fitted statistics only for slots with positive training support and identity
scaling for unsupported runtime-only slots. Available non-finite values still
fail closed. This changes no query gate, threshold, cohort, denominator,
schedule, focal weight, or PID decision.

The preregistered v4 positive-weight calibration retains the successful v3
100-step profile and changes exactly one matched-positive focal weight per arm.
`object8_pointer16` changes object positive weight from 16 to 8 while retaining
pointer positive weight 16; `object16_pointer8` retains object positive weight
16 and changes pointer positive weight from 16 to 8. Both profiles are limited
to checkpoint step 3282, bind a hashed two-arm preregistration, preserve the v3
seed, frozen encoder and leaf PID head, data roles/cohorts, complete-only policy,
architecture, cardinalities, validation cadence and denominators, 0.5 inference
thresholds, eligibility gates, source immutability, and sealed-test prohibition.

`configs/hyperbolic_pretrain_pilot.yaml` requires bounded objective-gradient
preflight evidence. It reports raw and weighted magnitudes, active denominators,
projection-specific norms, and pairwise cosines, and checks zero/non-finite or
grossly dominant objectives. The four `pretrain_stage*` configurations are
campaign ablations, not a replacement production default.

JSONL logging is available through `hypertagging.training.logging`.
Checkpoints contain model, optimizer, scheduler, step, epoch, config, metrics,
an explicit normalization-state payload, and preprocessing schema. Loading
defaults to CPU and `--resume PATH` restores model and optimizer state. Schema
v1 inputs are adapted before normalization/model execution.

## Ablations

The CPU-testable names and matching configs under `configs/ablations/` are:

```text
flat_baseline
heterogeneous_only
contextual_euclidean
contextual_hyperbolic_parent_lca
plus_radius_depth
plus_variance_covariance
plus_cross_event_channel
plus_hyperbolic_relation_attention
plus_leaf_pid
plus_scheduled_sampling
full_revised
```

Example fixture check:

```bash
python scripts/train_level_reconstruction.py \
  --dry-run --tiny --device cpu --max-steps 1 \
  --ablation heterogeneous_only
```

Do not infer scientific improvement from these fixtures.

The same `--ablation` value is applied by the real pretrainer and
reconstruction trainer. It controls contextual encoding, physical and
hyperbolic relation stages, the pretraining loss weights, leaf-PID loss,
scheduled sampling, and encoder-transfer eligibility; the selected value is
stored in the checkpoint config.

## uv environments and activation

Use the tracked project lock with Python 3.11 in a new checkout.

```bash
uv sync --frozen --all-extras --python 3.11
source scripts/activate_env.sh project
uv pip check
python scripts/check_uv_lock_direct_dependencies.py
```

The activation helper uses the checkout's `.venv` in project mode and a
site-specific path in GPU mode. See [GPU setup](../environment/gpu/README.md)
for the separately frozen CUDA environment. For an external environment,
activate its own `bin/activate` directly.

## GPU and production boundary

Real training uses guarded batch execution. The pretraining CLI accepts
`--gpu-execution-mode scientific_slurm` with the allocated GPU resource
type, or detects HTCondor automatically. The generic reconstruction CLI
uses the HTCondor guard for CUDA. For Slurm reconstruction use the
corresponding reviewed site launcher. Local pretraining microtests require
the dedicated admission receipt and watchdog. The tiny-test flag alone
cannot authorize CUDA. Neither trainer submits a job.

See [batch commands](condor.md) and the [shared-GPU rules](../environment/gpu/README.md#shared-gpu-rules).
Overlap training with CPU full-reconstruction evaluation of completed checkpoints
and other independent registered studies; isolate outputs and budget total resources.

## Real trainer state and transfer

The parquet data module accepts a file, directory, shards, or JSON/JSONL
manifest; it checks global event UIDs, creates a stable source-aware split,
fits masked normalization on training only, and raises rather than silently
dropping node overflow. Pretraining progresses once through four checkpointed
phases: 20% FSP-only, 25% truth-guided distance/radius, 30% multilevel channel
memory, and 25% corrupted composites/hard negatives. Explicit step or event
durations and the phase cursor are part of the resume contract; the old cycling
behavior exists only as `legacy_alternating_ablation`. Reconstruction defaults
to all target levels in each batch. Record any other level sampling mode.
Teacher-forced validation is batched. Seeded scheduled/free checks use
the bounded `evaluation_reference_rollout`. `batched_free_rollout` performs
multi-event, multi-level padded decoding and append with per-event stopping and
CPU reference equivalence. It is not production-ready until the guarded CUDA
smoke and representative memory/throughput profile have run.

Atomic checkpoints include full and encoder-only states, optimizer, scheduler,
AMP scaler, epoch/step/config, git commit, schema/PID/feature specification,
split hash, normalization, metrics, confidence-training state, and RNG states.
`--pretrained-encoder` loads only compatible shared-encoder keys and reports
loaded, missing, unexpected, and shape-mismatched keys. Use
`--freeze-pretrained-encoder-steps` and `--encoder-lr-multiplier` for transfer.

Both real trainers use a versioned optimizer-step schedule with linear warmup
(5% by scientific default, with an explicit cap/override) followed by cosine
decay. The resolved total, warmup, floor, base learning rates, scheduler state,
and current step are serialized. Resume refuses legacy checkpoints without the
new schedule contract instead of silently assigning them a different curve.
Hyperbolic exp/log maps, Poincare distances/radii, and VIC variance/covariance/
effective-rank calculations run in FP32 with AMP disabled around those kernels.

SciPy is a declared production dependency for Hungarian matching. Brute-force
matching is available only to explicitly bounded tiny CPU pilots; there is no
production greedy fallback.

## Streaming, scheduling, and exact state

Training accepts one Parquet file, a directory, JSON, or production JSONL
manifest (`output_file`, `output`, `path`, and `parquet` are recognized).
Event-row v4 shards are iterated lazily with deterministic shard order,
worker partitioning, bounded shuffle, and configurable prefetch. Masked,
mergeable Welford statistics are fit in a first pass over training only.
`--allow-legacy-conflated` is required for v1-v3 diagnostic runs.

Scheduled sampling participates in optimization. At each level a deterministic
truth/predicted context choice follows the configured constant, linear, cosine,
or inverse-sigmoid schedule. Predicted contexts are aligned to targets by
recursive leaf-source overlap; unrepresentable targets are counted and logged.
The implementation uses per-event reference micro-rollouts for predicted
contexts, which keeps alignment explicit at the cost of lower throughput than
a fully padded variable-state rollout. Weighted set packing and beam search are
bounded evaluation comparators, never training or production defaults.

The default target policy is `complete_only`; `reconstructable_partial` and
`diagnostic_all` are explicit alternatives. A versioned static reduced-PID
mother ontology always rejects unknown and species that occur only as leaves;
K_L and electron tokens remain eligible when the retained truth node is a
complete composite target. Eligible training-target frequencies add hard,
soft, or off empirical level priors.
Pointer decoding applies target-level
and node masks, recursive-source conflicts, charge/type compatibility where
configured, and a minimum pointer probability in addition to cardinality.

`complete_only` requires valid retained mothers and recursive reconstructed
support within the retained forest. It does not require full-truth completeness:
the native producer drops absent truth leaves before computing this retained
completeness, so `partial_missing_daughters=True` can coexist with recursive
completeness. The two policies can therefore select the same native targets
even when physical daughters are missing. Full physical completeness and strict
root representability need separate denominators. Explicit policy configs live under
`configs/target_policies/`; their metric namespaces and denominators must never
be merged. Run `scripts/report_reconstruction_capacity.py` against the exact
policy-specific dataset index before production training. It reports every
retained level, distributions, configured limits, overflow, and margin and
refuses any overflow. Source/event/neutral multiplicity slices are exact;
channel-frequency slices are exact up to the explicit tracked-signature cap and
publish an overflow/coverage field rather than growing without bound.

Resume restores model/encoder/leaf-PID head, optimizer, scheduler, AMP scaler,
Python/NumPy/Torch/CUDA RNG, step/epoch, scheduling state, channel memory bank,
normalization, and split hash. Schema, PID vocabulary, feature specification,
and split mismatches are rejected unless an explicit supported override is
used. YAML precedence is defaults, then YAML, then explicitly supplied CLI
arguments.

## Runtime transform, index, and exact cursor

The streaming data module normalizes static detector-specific track/ECL blocks;
the optional KLM adapter applies its versioned fixed unit scales and masks.
Common and composite values stay in physical units until the model-owned
runtime transform. The same checkpointed buffers normalize the initial context
and every PID/composite-rebuilt context. Categorical compatibility slots are
masked and dedicated embeddings carry their meaning. Pretraining uses this
same transform before contextual encoding.

`scripts/build_dataset_index.py` writes
`hypertagging-dataset-index-v2`: source-safe split inputs, Welford
count/mean/M2, allowed types, bounded capacity/cardinality histograms,
depth/completeness/category counts, and schema/PID/feature contracts.
`--dataset-index` initializes training from those sufficient statistics;
`--rescan-dataset` is explicit.

For `num_workers=0`, checkpoints persist epoch, batch index, events consumed,
and logical shard/row-group/offset cursor fields. Resume deterministically
replays the bounded shuffle to the saved cursor, prioritizing exactness over
restart latency. Exact mid-epoch resume with prefetched workers is rejected.

Scheduled sampling chooses one primary truth or predicted context for each
event and target level. Predicted targets are aligned by recursive leaf sources
and unrepresentable targets are counted. `--auxiliary-teacher-weight` defaults
to zero, so predicted events are not counted a second time.

Validation reports per-level object, pointer, type, and cardinality metrics
with numerator/denominator counts, plus source-aligned rollout, confidence,
p4-closure, and validity metrics over the configured event samples.

## Optional matched-daughter set objective

`pointer_set_overlap_weight` defaults to zero, preserving the historical loss
and data-order identity. A positive value adds FP32 soft Jaccard loss on the
existing Hungarian-matched daughter vectors: one minus soft intersection over
union. It penalizes omitted and foreign daughters jointly and is averaged with
the existing event-level/context reductions. It does not alter assignments,
target eligibility, inference, ranking, persistent composites or source guards.
The enabled objective and coefficient are checkpointed and resume-bound. Native
training and teacher validation report the unweighted component separately;
weighted totals from different objective definitions are not comparable quality.
This local set surrogate does not establish recursive or physical B efficiency.
