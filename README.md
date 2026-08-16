# Transformer Research

A long-term experimental study of how information is represented, transformed,
and propagated through Transformer models.

The goal is not to assume a particular mechanistic explanation beforehand,
but to build experimental evidence and progressively develop better ways to
characterize Transformer computation.

## Current Model

- GPT-style decoder-only Transformer
- 6 Transformer blocks
- Embedding dimension: 384
- Context length: 256
- 6 attention heads
- PyTorch

## Research Direction

The long-term question is:

> Can we identify recurring computational transformations inside
> Transformers, determine what information those transformations act on,
> and eventually determine whether independently trained models implement
> similar computations using different internal structures?

A particular interest is whether computationally equivalent behavior can be
distributed differently across layers or components.

For example:

    Model A:  Layer 1 + Layer 2
                    ↓
              computation X

    Model B:  Layer 2 + Layer 5
                    ↓
              computation X

The correspondence should ideally be discovered from experimental evidence
rather than assumed from layer position.

## Experiments

### Experiment 001 — Residual Stream Displacement

Measured the magnitude of representation changes across Transformer blocks:

    ||h_(l+1) - h_l||

using a fixed set of 32 probe batches.

Initial observation:

- Representation displacement is not monotonic with depth.
- Different layers exhibit different magnitudes of change.

### Experiment 002 — Attention / FFN Decomposition

For a Transformer block:

    h_(l+1) = h_l + a_l + f_l

where:

- `h_l` = representation entering the block
- `a_l` = attention residual update
- `f_l` = FFN residual update

The attention and FFN updates were captured using forward hooks without
modifying the model implementation.

The decomposition was numerically validated using tensors from the same
forward pass.

Maximum reconstruction error observed was approximately:

    3 × 10^-4

relative to tensor norms on the order of thousands.

### Experiment 003 — Relative Update Magnitudes

Measured:

    ||a_l|| / ||h_l||

and

    ||f_l|| / ||h_l + a_l||

Initial observation from a probe batch:

- Relative attention update generally decreased with depth.
- Relative FFN update showed a different depth profile.
- Raw update magnitude and relative update magnitude produced different
  pictures of the model.

These observations are descriptive only and are not yet interpreted as
evidence that one component is "more important" than another.

### Experiment 004 — Attention / FFN Directional Relationship

Measured:

    cos(a_l, f_l)

to determine whether attention and FFN updates reinforce or oppose each
other.

Observed cosine similarities for one probe batch:

    Layer 1: 0.359745
    Layer 2: 0.128110
    Layer 3: 0.087071
    Layer 4: 0.041654
    Layer 5: 0.076332
    Layer 6: 0.201481

The updates are generally positively aligned but far from parallel.

The vector identity

    ||a_l + f_l||² = ||a_l||² + ||f_l||² + 2||a_l||||f_l||cos(theta)

was numerically verified.

## Experimental Lessons

- Use fixed probe inputs when comparing experiments.
- Measurements being compared must originate from the same forward pass.
- Distinguish raw magnitude from relative magnitude.
- Do not interpret a single scalar as "importance."
- Validate mathematical identities numerically before drawing conclusions.
- Treat observations as observations until additional experiments support
  an explanation.

## Current Status

The initial block-level geometry experiments are complete.

Next direction:

1. Move from measuring representation magnitude to measuring information
   transformation.
2. Study semantic trajectories across layers.
3. Investigate local transformation geometry and Jacobians.
4. Search for recurring computational signatures.
5. Investigate whether computational groups can be identified without
   assuming contiguous layers.
6. Eventually compare independently trained models.

## Research Log

Experiments and conclusions will be added here as the project develops.

Important rule:

> Failed experiments and debugging discoveries are part of the research
> record and should not be deleted merely because they did not produce an
> interesting result.

## Status

Long-term research project — ongoing.
