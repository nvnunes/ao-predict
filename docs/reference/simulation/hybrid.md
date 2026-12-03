# Hybrid Simulation

`HybridSimulation` runs a Hybrid AO PSF configuration for each dataset row.
Supply `config_path` in the [simulation configuration](../../api.md#hybrid-model-configuration).
Hybrid resolves and validates model inputs and declares the scientific diagnostics for the selected level.
The execution contract is version 0.0.3. Completed older results remain available through the analysis API.

AO Predict passes each row’s selected atmospheric profile, effective Fried
parameter, reference wavelength and observation to the bound MASTSEL model. Hybrid constructs
the effective native INI for the row. Instrument adapters can override
`_resolve_atmosphere()` to supply a different physical atmosphere.

The precomputed path uses the atmosphere represented by its fitted products.
The analytical path uses the atmospheric profile in its INI. Dataset initialization
rejects explicit `setup.atm_profiles`, `r0`, `seeing` and `atm_profile_id` for
both paths, even for a single row. An explicit `setup.atm_wavelength`
must match the fixed INI atmosphere. Each selector accepts a per-row
`zenith_angle`.

During preparation the parent records the INI text and its resolved path.
Hybrid records the model selected by `simulation.name` in `/simulation/lo_model`.
Use `hybrid[analytical]` to calculate the low-order inputs during prediction,
`hybrid[precomputed]` to use fitted inputs, or `hybrid` for the MASTSEL default.
The same suffix works on a fully qualified simulation class path.
Preparation also records `/simulation/prediction_inputs_checksum`. Execution
checks the saved adapter version and compares the current inputs with that
checksum before running a pending or failed row.
Loading uses the embedded INI to resolve the model settings and library
paths. `load_model()` opens and validates the PSF libraries and constructs
the model at the dataset precision. Relative fitted inputs resolve against the original
INI directory even when the INI itself has been removed.

An instrument adapter can override `_customize_model(model, simulation_payload)`
to wrap the model’s science source or attach a `HybridCtotCorrection`. Return
the model at the dataset precision. MASTSEL uses its INI zeropoint for prediction and
the setup zeropoint for generating default magnitudes. The analytical path uses
its configured zeropoint for both. Rows in a bound setup reuse the model.
The adapter resolves each row's observation inputs and asks the model to build
the requests together. An invalid row stops batch preparation. Each row runs
with the request the model returned for it.

Hybrid accepts `name`, `base_path`, `config_path`, `precision` and
`diagnostics_level` in the simulation request. An instrument adapter consumes
its additional settings before calling the parent `prepare_simulation_payload()`
and appends the resulting metadata to the returned payload. After that method
returns, the runner calls
`prepare_diagnostic_fields(payload)` for enabled diagnostics. Override
`_extend_hybrid_diagnostic_field_specs(level)` and
`_extend_hybrid_diagnostics(context)` together to declare and populate
additional fields. See Hybrid AO PSF for the correction callback's wavefront
units and return contract.

AO Predict divides the blurred PSFs by their full-plane flux before
storing the pixels and measuring statistics. It uses the same scale for
saved debug science HO images. A denominator of 1.0 skips the division.

AO Predict passes the requested diagnostic level to Hybrid AO PSF and saves
the fields that Hybrid declares. The full angular covariance is
`/diagnostics/covariance/ctot`. MASTSEL diagnostics use
`/diagnostics/mastsel`, with one `frame_rate` per observation.
Per-star values follow the batch's NGS slot order and have `NaN` in inactive
slots. AO Predict reads the mask from the option row during alignment and
saves it as `/diagnostics/hybrid/ngs_used`. Debug adds
`/diagnostics/psfs_ho` and the model's detailed fields. The precomputed path
stores reconstructor matrices in per-star, two-axis blocks so the same
NGS slot mask applies to the matrix fields.

Hybrid declares debug fields before any row runs. Analytical physical
diagnostics retain float64 at either PSF precision. In numerical mode a mixed
batch stores the retained displacement samples first and fills the unused
frames of shorter histories with NaNs.

::: ao_predict.simulation.hybrid.HybridSimulation
