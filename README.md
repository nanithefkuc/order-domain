> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# `order-domain`

Layer 2 order-domain structures over finite fields for the `etale` ecosystem:
check masks, Feng–Rao order bounds and order tables (`bounds`), numerical
semigroups and Apéry module algebras (`semigroup`), multivariate monomial grids,
Gröbner bases, FGLM basis conversion, and affine quotients (`quotient`), and
packed evaluation tables (`eval`).

All library code is `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`,
composing `fgf` field buffers, `gfm` finite-field linear algebra, and
`poly-ring` multivariate monomial orders and arithmetic.
