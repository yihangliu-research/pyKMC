# Examples

Each subdirectory contains an input template and the outputs of a reference run in `expected_outputs/` (`pykmc.out`, `pykmc.events`, `pykmc.info`, `pykmc.log`). See `pykmc.log` for the commit used for each run. The archived examples predate the refinement diagnostics. `compare_outputs.py` checks the entire `pykmc.info` document for each step, including any new fields.

## How to run an example

1. Copy the template input file. `input.in` is not tracked, so `input.in.template` stays untouched.
   ```bash
   cp input.in.template input.in
   ```
2. Edit `input.in` if needed.
3. Run the simulation. The templates are set up for at least 8 MPI ranks.
   ```bash
   mpirun -n 8 python -m pykmc -in input.in
   ```

## Inspecting failed refinements

In a fresh copy of `Cu_fcc_2047at_monovacancy`, set `n_steps = 1` in
`[Control]` and add `r_nevalf_max = 60` and `r_max_attempts = 1` under
`[pARTn]` in `input.in`. These low limits deliberately stop the refinements
early. Leave the template unchanged.

In one run all 12 submissions failed. The first entry in
`refinements_info.failures` in `pykmc.info` was

```yaml
- type: EVENT_NOT_FOUND
  ref_event: 0
  central_atom: 883
  sym: 0
  dE_reference: 0.6755890770309634
  partn_code: -10
  partn_message: NUMBER OF STEPS EXCEEDS THE LIMIT
```

The corresponding line in `pykmc.log` was

```text
:=> Refinements accepted: 0/12 (0.0%), 0 PSR rejections, 0 generic events
```

See [Output files](../docs/output_files.md#pykmcinfo) for the counters and optional fields.

## Nickel

Nickel has weak elastic effects and is the simplest case.

- `Ni_fcc_2047at_monovacancy`: one vacancy. The simplest example.
- `Ni_fcc_4001at_sia`: one self-interstitial, for interstitial handling and symmetries.

## Copper

Stronger elastic effects than nickel.

- `Cu_fcc_2047at_monovacancy`: one vacancy.
- `Cu_fcc_2049at_sia`: one self-interstitial.

## Iron

- `Fe_bcc_1999at_monovacancy`: one vacancy in BCC iron.
- `Fe_bcc_1950at_50vac`: 50 vacancies in BCC iron.

## Silicon

- `cSi_511at_monovacancy`: one vacancy in diamond silicon, with a Stillinger-Weber potential.
- `cSi_8000at_vac+sia`: vacancies and SIA in diamond silicon, with a Stillinger-Weber potential. For recombination.
