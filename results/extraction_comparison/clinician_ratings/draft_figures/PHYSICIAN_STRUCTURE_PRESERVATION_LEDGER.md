# Physician figure structure preservation ledger

The six archived physician SVGs remain the layout masters. The normalizer
verifies every source SHA-256 before writing an output. Figure 1 and
Supplementary Figure S2 preserve the source text and geometry exactly.
Figures 2-4 and Supplementary Figure S1 retain their panel structures, line
styles, rounded corners, and spatial arrangements while updating only the
data-driven labels and marks affected by the 2026-12-23 field exclusion.
Shared semantic paint, font-family declarations, root accessibility metadata,
and print metadata are then applied to all six figures.

## Figure 1

- Preserved the physician four-panel A through D layout and every source node.
- Preserved the dataset sequence, the breast cancer review loop, the PDAC
  adaptation path, and the ablation arrows.
- Mapped the full harness in Condition D to the focal harness blue so green
  remains reserved for physician review. No geometry or text changed.

## Figure 2

- Preserved both panels, the three solid stacked bars, pooled blue text, and
  the eight individual physician circles.
- Updated the overall, cancer-specific, and physician-specific counts and
  percentages after excluding `metastasis` only.
- Added no diamonds, lollipops, patterns, or hatching.

## Figure 3

- Preserved both matrices, all cells, labels, and the continuous blue scale.
- Updated all 12 exact-agreement and kappa cells. Each breast cancer pair now
  contains 260 judgments; each PDAC pair contains 240.

## Figure 4

- Preserved the count table, solid stacked bars, and adjusted-probability
  intervals.
- Removed the `Regional / overall metastasis` row, retained `Distant
  metastasis`, and updated the six-field overall total to 880.
- Added no patterns or hatching.

## Supplementary Figure S1

- Preserved the complete note margin layout, all 40 points, reference line,
  direct labels, and positional encoding.
- Recomputed every point. Breast cancer now has 19 positive margins and one
  tie; PDAC has 19 positive margins and one negative margin.

## Supplementary Figure S2

- Preserved the cumulative A through D chain, three solid comparison bars,
  direct counts, and reported P values.
- Added no patterns or hatching.

The strict validator compares each output against a deterministic patched
master. It checks all filtered labels and geometry against the analysis CSVs,
checks the Figure 1 and Supplementary Figure S2 hashes remain unchanged, and
verifies the mirrored SVG and 300 DPI PNG outputs.

## Palette map

- Harness: `#2F6690`
- Baseline: `#B85C45`
- Tie: `#C2C5C9`
- Physician: `#4C8872`
- LLM review: `#766A91`
- Neutral stage: `#788692`
- Text: `#293741`
- Grid: `#E7EAEC`
- Figure 3 sequential scale: `#EAF0F4` to `#2F6690`

Light semantic fills use a fixed 90% white mix. The resulting colors are
`#EAF0F4`, `#F8EFEC`, `#EDF3F1`, `#F1F0F4`, and `#F2F3F4` for harness,
baseline, physician, LLM review, and neutral elements. Panel fill uses a fixed
96% white mix with neutral stage, which gives `#FAFAFB`.
