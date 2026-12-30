# S87. Convey information inside intact prose

The task has changed. The writer may vary linguistic form. It must keep **every**
proposition, qualification, referent, number and negation. No abstract, hidden
Unicode, formatting, appendix, list requirement or reader-side document index.
The only input to the deployed reader is the resulting text. The message field
is output-only on extraction. All API timing and capacity figures must refer to
the running implementation. The five-hour GPU reserve remains off limits.

## Pilot P. Order and local rephrasing

Closest work includes lexical substitution with syntactic transformations
[ICITCS 2016](https://doi.org/10.1109/ICITCS.2016.7740349), the
work on post-hoc
[neural text watermarking](https://arxiv.org/abs/2412.03123). No novelty claim.
Unlike summary selection we test how much variation survives a conservative
content gate. A natural way to represent bits is to choose among alternative
wordings of the same clause, using their combined capacity, with redundancy to
detect unsupported texts and correct errors. A signal in a choice of words can
survive transcription, but paraphrase or translation can collapse such choices.
These attacks must be evaluated directly.

Development data are the first six Russian and first three English full reports
from the frozen S84 Wikinews corpus. We reuse the existing pinned Qwen3 4B
editor in deterministic batches, with two instructions for order and one for
local paraphrase. No message is sent to the model. Compare a free rewrite with
exact word multiset on the *same* lines. This is a feasibility pilot, not test
data. For sentence i let v_i be 1 plus the number of unique word sequences
passing a gate. Sum log2(v_i) is an *optimistic* ceiling, before coding costs.
Require at least 18 bits on half the development articles (roughly one byte
with a short check) and no major change to meaning on manual review before
considering this as the only source of variation. If insufficient, investigate
combining shorter changes within sentences. Human judgement remains necessary
even after exact token multiset equality (roles and scope can change).

## Pilot L. Mining phrases

Independently, test evidence from aligned translations of the same statement
(Leipzig via cointegrated and fyaronskiy, filtered NMT pairs) for extracting
candidate short spans, rather than writing a topic dictionary. Cluster repeated
alignment differences in distinct contexts and reject names, numbers, polarity
and incompatible parts of speech. Same 18-bit target. Reject the approach as a
standalone writer if unacceptable semantic or grammatical changes survive or
if capacity alone misses that target. Check effects per original document.
No machine-translated pair is used as a statement of truth.

## Pilot T. Local decoding under a frozen paraphraser

A 4-beam free paraphrase from S61 often changed the facts. Teacher-force each
original sentence, propose an alternative only where the model gives that
choice non-negligible probability, restore the remaining context, and rescore
the counterfactual pair both ways. Frozen cointegrated/ruT5-base-paraphraser
is the same model as in S61. The difference is localized candidate search,
not the use of likelihood ratios. The intent is to reduce compounding errors
and speed up inference. Inspect the remaining errors for scope, specificity
and register. Compare against L on the same six Russian reports. No acceptance
based on self-likelihood alone. Stop if the alternatives routinely alter the
meaning or if too few remain to carry one byte. References and model digests
are in research/rewriting/weights.json and research/counterfactual_s61/.

## S88. Sentence-local checks and a constrained writer

This is a coding experiment, independent from the validity of candidate edits.
A failure to make enough safe changes is a failure of the full system. A
synthetic lattice is only a unit test. Pre-existing tools include wet paper
codes, error correcting matrix embedding, and our own S79 word-colour scheme.
Their use is not itself a novelty claim. We test a combination of the following
ideas on real unsegmented prose.

* The visible signal is the parity of adjacent word transitions, normalized
  for case, spaces and punctuation inside a sentence. Edits with disjoint
  transition supports compose by XOR. Enumerate conflicting local alternatives
  as branches, not as pre-defined binary synonym classes.
* Each sentence contributes a small vector, rotated by its text position.
  Use an optional extra check to localize any change inside **one sentence**,
  and undo that vector difference at the receiver. This is a promise about
  sentence boundaries, not general paraphrase or translation robustness.
* Try a protected record, then a short record if protection cannot fit. Never
  require the user to know the format or message length. The reader does not
  use a candidate generator. Reader rejection of unrelated texts is measured
  separately from recovery. For a fixed unrelated text and independent random
  projection offsets, reserve at most 0.1% total type-I error across profiles.
  The public reproducible offset is not a secret or a forgery protection.

First require exact extraction for all accepted writes. Check every possible
one-symbol mutation for protected packets in unit tests. Include independent
negative prose and mutations, forced false positives under random keys, and
test deliberately invalid edits. Reject any apparent success due to access to
the initial string, special typography, app state, or changing the message.
On real text, report all attempted documents, coverage by requested payload,
clean and edited read rates, naturalness and faithfulness separately. Aim for
one Latin or Russian letter in ordinary multi-paragraph text first. Do not
extrapolate capacity from artificial examples or count the detector as data.

## S90B. Multiple beams and grammatical acceptability

Compare small local edits extracted from the top six beams from int8
ruT5 via CTranslate2, and the same edits after a contextual classifier
[RuModernBERT-small-RuCoLA](https://huggingface.co/d0rj/RuModernBERT-small-rucola).
The model card reports MCC 0.25, so uncertain accuracy is a limitation.
For order variants from pilot P check whether the classifier penalizes
awkward fronting or incorrect modifiers. Compare proposals and false
permissions on manually inspected samples. Do not equate acceptability
with preservation of meaning. The same six Russian reports are development
data, and the S87 criteria on capacity and factual errors still apply.

## S91. Independent signals for filtering local edits

A list of alternatives derived from bilingual alignments, a dictionary or a
neural beam is *not* an equivalence oracle. Test whether a frozen Qwen3 4B
model conditioned on the entire sentence can give better precision than
repeated occurrences, morphology or a grammaticality classifier alone. Compare
two separate judgements (equivalence and naturalness), plus change in causal
log likelihood. The judge never sees the message. As in S87 use only public
development sentences. Include the originals as normalizers. This pilot is
for diagnosing feasible density before using expensive local inference or
training a smaller model. Inspect accepted and rejected examples, especially
changes to names, attribution and degree. Thresholds on this sample are
exploratory. No training or final evaluation on user-supplied text.

Conservative target: per document with 220–600 words, at least 21 bits from
adequate edits and no factual errors in an independent review of the final
selections. Keep reporting failures. If judging cannot distinguish unsafe
changes, restrict the underlying proposals. Compare to S80, S81 and the
[comparison with masked-LM embedding](../meaning_prior/RESULTS.md).
