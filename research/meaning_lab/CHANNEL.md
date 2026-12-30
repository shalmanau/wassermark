# S88. Blind, sentence-local error correction

Let an editor return a set of possible replacements in a *particular*
document. The reader does not know which of them were available. Associate
each ordered pair of adjacent normalized words with a reproducible random
bit string. Use boundary symbols and XOR the contributions. Lowercasing,
folding Russian ё and ignoring formatting means that this measurement cannot
send information by changes in typography alone. For a replacement at token
indices [a,b), the only affected transitions are from a-1 up to and including
b-1. Thus disjoint intervals [a,b+1) permit exact XOR composition, including
length-changing substitutions. Overlapping alternatives are allowed in the
editor's output but cannot be used together. Check the actual final wording
again after rendering.

## Two fixed formats

In compact mode the reader measures the entire word chain. In protected mode
use separate chains at visible sentence stops (the regular expression is an
approximation to sentence boundaries). Reduce each chain to a six-bit symbol
sᵢ. Each symbol contributes a linear column map. Its low bits are the pair

    (sᵢ, sᵢ · i)

where the product uses binary polynomials without reduction. Hence a change
to ANY one group, including an entire new wording, contributes a difference
(d, d · i). If d=0 the received record already matches. Otherwise the quotient
identifies i because nonzero polynomials over F₂ cancel. The reader XORs
away the corresponding column difference, including the high bits. No location
index or original is supplied by the caller. This reasoning does not cover
changes to multiple groups or to their boundaries. It is an adaptation of
single-error syndrome decoding, not a claim that the principle is new.

Use a separate fixed shift per format. A writer solves for zero check bits
followed by a self-delimiting canonical message. Any unused higher bits are
ignored. Check the protected format first. In a scan of n groups the number
of accepted correction labels is at most 1+63n. Requiring
11+ceil(log₂(1+63n)) check bits thus bounds random-shift acceptance on a
fixed unrelated input by 2⁻¹¹. The compact format has 11 check bits. The union
bound for both is 1/1024, or 0.0977%. This calculation assumes a uniform
independent shift, *not* an empirical FPR for the public fixed seed and not
security against intentional forgeries. The record is public and unencrypted.
The high bits of the protected map use independent linear projections. This
is a code for reading information, not for preventing others from reading it.
There is no network, server session or lookup table in the reader.

The number of possible distinct outputs bounds the reliable rate before
semantic or statistical checks. E.g. eight binary choices cannot in general
transmit any byte while also reliably rejecting unmarked text. The capacity
shown by the writer is a ceiling. Final verification, clustering of edits
and rank deficiencies can lower it further. Constant reads, null records,
invalid UTF-8, control bytes and noncanonical prefixes are rejected.

## Relevant precedents

[Wet paper codes](https://doi.org/10.1145/1022431.1022435) motivate
sender-only knowledge of editable locations. See also the independent
[error-correcting binary implementation](../meaning_code/) and the
[earlier S79 word channel](../word_code_s79/) in this repository. This
implementation focuses on changes in *ordered transitions* and independent
sentence-local corruption in readable prose.
