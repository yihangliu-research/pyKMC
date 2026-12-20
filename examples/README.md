# Examples

Each subdirectory contains an input template and reference outputs in `expected_outputs/` (`pykmc.out`, `pykmc.events`, `pykmc.info`, `pykmc.log`). The original runs used the `v1.0.0` simulation code. Each `pykmc.log` identifies the original run's revision. See `compare_outputs.py` to compare a run.

For `cSi_511at_monovacancy`, `pykmc.info` was regenerated with refinement diagnostics. The other three reference files are unchanged.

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

For per-candidate failures and the refinement counts, see [Output files](../docs/output_files.md#pykmcinfo).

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
