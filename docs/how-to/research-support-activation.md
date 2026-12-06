# Research support that participates in execution

Enhanced modules keep their frozen `off`, `shadow` and `active` settings. An active
setting enables a method; its input and execution state are visible separately:

```python
lab.taste("extension_status")
```

The built-in worker uses `scientific_record("modules", {})`. The Worker and Director
briefs include compact status for OED, novelty and value feedback. A missing input
is accompanied by a concrete next action, rather than being reported as completed
work. The scientific acceptance rules remain the same.

## Recoverable decisions and learning

`lab.explore("select", ...)`, other native clients and built-in tools all register
the same immutable decision. The host binds eligible experience precommits before
the first experiment. A selection recovered after execution is labelled as such;
it cannot manufacture a prospective choice retrospectively.

Completed decisions enter a durable settlement queue even when the Worker times
out or disconnects. At the next built-in Worker turn, up to two pending decisions
receive a bounded allowance: at most 120 seconds or a quarter of the available
turn time. Persistent failures are recorded per decision; other decisions continue.
The existing deadline remains authoritative. A single queued primary-source page
is then extracted when time remains, so previously read sources do not stay idle.

Source identity, contribution scope and reflection references
are checked before a structured model response becomes reusable. Old cached
responses receive the same checks. A rejected response is retained in the journal
with its error and receives at most two new model attempts per invocation.
Already committed experience, repair and context phases replay with stable keys.
Supporting passages may be paraphrased. Extracted values carry actual source
context and an unreviewed semantic status; matching a quotation never proves a
number, unit or interpretation correct. See [Scientific data reading](research-data-reading.md).

## OED from actual calibration

Use `lab.taste("extension_schema", {"module": "oed"})` to inspect `calibrate`,
`rank` and `observe`. The built-in worker can use:

```python
scientific_record("oed", {"action": "schema"})
scientific_record("oed", {"action": "calibrate", "inputs": calibration_request})
```

Register 2–4 real prospective candidate experiments in the ordinary search first.
`calibrate` consumes qualified scalar or vector samples from retained receipts.
One receipt can contain multiple samples or multiple candidate/mechanism cells;
receipt count does not establish sampling independence. Each cell supplies
`experiments`, `metric_path`, `conditions`, and a description of `independence`.
Noise can come from `noise_path` or a nonnegative scalar/vector `noise` with
`noise_source`. With multiple samples, empirical variance can be used without
a separately reported noise term. The request also supplies a model prior
and its source, model-space limitations, common cost unit and budget. It cannot
derive a model prior from heuristic preference scores.

The host fits a Gaussian predictive approximation for each cell. Its mean is the
sample mean; variance is the sample variance multiplied by `1 + 1/n`, plus any
documented noise variance. This retains finite-sample uncertainty of the
estimated mean. The predictive approximation and the transport of calibration
conditions to the proposed experiment still require scientific justification.
There is no claim that two replicates establish Gaussian adequacy.

The information integral, numerical error estimate and candidate costs determine
the OED recommendation. Ordinary selection uses that recommendation and preserves
the worker's ability to choose another eligible design. Calibration receipt hashes
and qualified artifacts are revalidated at commit, selection and observation.
Changed scientific evidence requires a fresh prospective design; a changed
display label does not. New calibrations bind a projection of the actual inputs,
outputs, method and execution, rather than the whole mutable display record.

For automatic registration before a native tree selection, place the request in
`research/predictive_calibration.json`, with `designs` keyed by direction ID rather
than candidate ID. A prepared portfolio supplies the exact candidate IDs. The host
checks this file again at selection, including when it was written after `prepare`.
Existing `predictive_designs.json` analytic laws and direct `oed/rank` calls remain
supported. Actual matched feedback updates the model posterior at host checkpoints;
repeated checkpoints do not count a receipt twice. Posterior updates remain
conditional on the declared model space and do not accept a scientific claim.

When calibrated or analytic laws are unavailable, the status is
`awaiting_predictive_inputs`, with the specific search and candidate identities.
The worker can then plan the missing calibration within its existing budget. The
host does not invent noise, identify a mechanism from a filename, or turn a scalar
simulation result into a calibrated probability.
One sample with unknown noise, or zero spread under a continuous Gaussian model,
returns `needs_predictive_model`. Supply a justified predictive law or explicit
deterministic bin probabilities; ordinary research can continue meanwhile.

## Feedback from reviewed use

When an independently reviewed experience actually informs a choice, cite it in
`memory_refs` on `lab.explore("select", ...)`. A structured planning portfolio can
cite IDs from its supplied recall results in the same field. Alternatively, before
the decision's first experiment:

```python
lab.taste("extension", {
    "module": "value_feedback", "action": "use",
    "inputs": {
        "decision": decision_id,
        "memories": [reviewed_memory_id],
        "reason": "Apply the reviewed matched-control procedure"
    }
})
```

The built-in worker has the shorter `scientific_record("use_memory", inputs)`
entry point. Retrieval alone does not count as adoption. The host freezes the
adopted content identities, rationale, conditions and plan before execution.
Held-out, inapplicable and unsupported memories are ineligible.

The host derives usefulness from the existing independent claim review or explicit
scoped contribution assessment after the actual new receipt is complete. It gives
a bounded `+0.05` or `-0.05` local retrieval adjustment for reviewed success or
revision. A numerical process failure alone supplies no scientific credit or
penalty. Content/evidence combinations vote once; evidence changes withdraw the
adjustment. Recall applies this adjustment only inside its semantic shortlist.

These are observations about reviewed use, not estimates of causal research
benefit. The separate owner-registered, paired evaluation still estimates that
effect. Its held-out partitions, content hashes and overlap controls remain
authoritative. Paired and observed adjustments have separate provenance, and their
combined retrieval adjustment stays bounded to `[-0.25, 0.25]`.

Use `value_feedback/status` to see actual adoptions, reviewed observations and
paired reports. A bad evaluation report is recorded separately and cannot stop
unrelated experience or research settlement.

## Other event-driven methods

Novelty remains attached to an actual new scientific idea through
`prepare(novelty=true)`. The state distinguishes a native literature-search receipt
from a completed SciMON session. A ready experiment does not repeat novelty work.
ACE and ExpeL learn from the repaired settlement path, while conditional
reactivation uses changed observed conditions and retained historical experience.
Existing experiments and independent reviews remain the source of scientific
authority throughout.
