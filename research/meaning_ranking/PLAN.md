# S93. Prefer natural realizations in a local edit

The first S90 manual development screen accepted only 23/94 sentence-level
permutations overall. An off-the-shelf Russian acceptability model gave
development AUROC .564 for absolute probability, .682 for the change in
probability. We test a different training signal before incorporating any
ranker into the tool. A related idea is [ELECTRA](https://arxiv.org/abs/2003.10555)
and the broader literature on noise contrastive estimation and word ordering.

Train a *relative* score from corpus sentences, with one counterfactual per
sentence. Either exchange adjacent word groups, respecting sentence-initial
case and leaving punctuation out, or use a word substitution observed in the
aligned NMT corpus in a **different context**. Score the same highlighted
region for both the intact and changed sentence, with encoder layers shared
and separate heads by transformation type. A classifier trained on these
minimal pairs might notice topicality and idiom missed by overall
grammaticality judgement. It does not test semantic equivalence, and some
synthetic negatives are expected to be good alternatives. No human judgement
is used for training or epoch choice.

Use only public Leipzig sentences, a fixed RuBERT-tiny2 revision, and the
S87 mining output. Check the synthetic held-out preference accuracy merely
as a sanity check. Require an increase of 0.05 AUROC over the RuCoLA
difference score on the fixed 94 S90 items or disallow this as the only
naturalness score. Measure false endorsement of meaning changes separately
on real edits. Count available edits **after** filtering. Subsequent
threshold tuning is exploratory and requires another test. Retain the five
hour GPU reserve. Model scores are not probabilities of factuality.
