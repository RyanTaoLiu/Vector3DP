# Staged contact growth

Create Curved Support Tree now defaults to:

1. **0–3 mm:** follow a fixed downhill gradient measured at the sampled model
   contact. This produces a straight neck. No merge attraction or downward bias
   can change its direction.
2. **3–6 mm:** smoothly rotate the guide toward the current local downhill
   gradient and open the steering cone from zero to the configured angle.
   Downward preference gradually activates. Merging remains disabled.
3. **After 6 mm:** normal field-constrained steering, merging, and downward
   preference. A merged trunk does not restart its contact stages.

The two lengths are editable as **Fixed contact gradient length** and
**Contact transition length**. Both zero restores the previous unstaged routing.
Lengths measure accumulated branch travel from the offset contact seed,
not distance from the model surface. Steps are shortened at stage boundaries.
An accepted model/platform landing may terminate a branch before these lengths.

The separate **Near-model direction band** still controls where the queried
direction field transitions toward vertical. It does not define neck length.
The native scalar-descent check retains its original 1 mm band (or the
direction band when that is smaller). Widening direction guidance does not
widen this scalar check: off-surface nearest-boundary Taylor scalar values can
jump between patches even where the guidance direction remains usable.

Centerline clearance, descending build rank, native near-model scalar descent,
and the local field cone remain active throughout. A fixed contact ray that
conflicts with those checks stops explicitly. Stalled recovery cannot rewind
inside either protected stage or redirect a blocked neck.

The saved graph includes `contact_path_length` and
`contact_downhill_direction`; the report records both lengths, merge-start
length, and `stalled_in_contact_stage` node IDs. These are centerline planning
checks, not a branch-volume or printability certificate. This does not add an
angle limit between consecutive segments after the contact stages.

Existing trees are unchanged. Restart the application and generate a new tree
to use these settings.
