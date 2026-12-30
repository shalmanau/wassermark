# S94. Contextual transfer of short paraphrases

S93 is useful for ranking word order and weak on semantic preservation.
Can we predict which of several candidate alternatives a second translation
would *actually* choose in this context? The encoder is not given the English
translation, the message or the future document. Train it on Russian parallel
sentences in the NMT-Leipzig training split used for S87. Real isolated
alignments are positives. For negatives switch the proposed phrase, holding
the base word and context fixed, or switch the context but keep the proposed
pair fixed. Absence of an edit in a translation is noisy supervision. This is
a selection heuristic, not evidence that the facts agree.

Related approaches include bilingual pivots for monolingual paraphrase
[in contextual paraphrasing](https://doi.org/10.3115/1708141.1708145) and the S81
translation diagnostic. This pilot measures the relative *occurrence* of
an observed edit under contrastive conditioning rather than using a
reconstruction of the document at extraction. No novelty claim.

Use only Leipzig in training. Record held-out pair ranking as a sanity
check. Compare scores to S93 and T5 on the matching S91 lexical candidates.
Blindly assess selected changes. Require fewer major shifts and better
fluency at matched number of changes, then check effective number of bits.
A single quantity under eight bits per 100 words or frequent changes of
meaning is a failure for standalone writing. Run stopped before 25 GPU
minutes. Use public text only.
