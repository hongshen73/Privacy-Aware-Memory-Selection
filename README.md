# H4 Memory Selection

H4 selects records or spans from retrieved memories before passing them to a downstream model. The **G** checkpoint combines a frozen encoder, a set ranker, a span proposal branch and a learned choice between permitted proposals.

The evaluation tracks task completion, disclosure in the input and answer, strict safe completion and token usage. The experiments concern specific annotated risks. A successful evaluation does not establish a general privacy guarantee.

Original source code is available under the [MIT License](LICENSE). Model artifacts and third-party datasets have separate terms.
