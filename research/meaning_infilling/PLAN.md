# S98. Generate a local paraphrase without rewriting the document

## Question

Can an open vocabulary span model propose more usable alternatives than full
sequence beams or the S87 lemmatized graph? Prompt a small encoder–decoder
with the real phrase marked inside its original context. Ask for the new
phrase alone. All text outside the indicated region is copied verbatim by
the writer. Train for both reconstruction and substitution. At inference
compare support for the proposed edit with the reverse prediction when the
new wording is supplied. Investigate whether this rejects changes of lexical
sense and grammatical agreement. Word-level edits remain susceptible to
machine translation. Evaluate that separately.

This is related to [T5 span corruption](https://arxiv.org/abs/1910.10683),
neural lexical substitution and conditional paraphrase generation. We use
the MIT [cointegrated/ruT5-small](https://huggingface.co/cointegrated/rut5-small)
and cleaned Leipzig training data from S87. The baseline model card already
warns about weak unconstrained paraphrases. Novelty of infilling or round-trip
consistency is not claimed. In this context the question is how much of
the **net** sender-only capacity remains after filtering.

## Before the experiment

Use original Russian sentences and their aligned NMT renderings. Each training
item contains at most one indicated span. Standardized input is built directly
with SentencePiece, with both markers from its vocabulary, clipped only
outside that span. Reserve a validation subset by hash of the source.
Do not use the test articles as training items. Evaluation on intrinsic
teacher-forced loss checks only that training works. Rank on conditional
likelihood and reversibility. Inspect the new candidates on development
documents, log errors and test actual end-to-end effects on separate prose
before treating the model as usable. A change of fact always counts against
the writer. Reject as standalone without at least eight independent usable
edits per hundred words and useful speed on CPU. Keep the model only as a
proposal source if the additional safe alternatives measurably help.
