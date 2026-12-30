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
