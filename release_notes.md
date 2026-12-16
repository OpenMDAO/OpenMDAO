***********************************

Dec 16, 2026

OpenMDAO 3.46.0 adds a HessianAutoscaler for Hessian-based design variable scaling, support for the Egor
optimizer in pyOptSparseDriver, and a number of bug fixes in solvers, BalanceComp, assembled Jacobians,
and check_partials. It also includes security improvements in the pixi environment based on recently disovered
vulnerabilities in the python ecosystem. The documentation is now published to GitHub Pages, with a version
switcher for moving between the latest docs and recent releases.

Thank you to [Idrishab](https://github.com/Idrishab) for the HessianAutoscaler, [relf](https://github.com/relf)
for adding Egor to pyOptSparseDriver, [inayatku](https://github.com/inayatku) for the sparse factorization
of the Lagrange multiplier solve, [CAOShurong](https://github.com/CAOShurong) for compiling the JAX
`compute_primal` ahead of derivative requests, and [ewu63](https://github.com/ewu63) for fixing fixed total
coloring with approx_totals.

## New Features

- Add HessianAutoscaler for Hessian-based design-variable scaling, with support in pyOptSparseDriver [#3853](https://github.com/OpenMDAO/OpenMDAO/pull/3853)
- Add Egor to pyOptSparseDriver [#3854](https://github.com/OpenMDAO/OpenMDAO/pull/3854)
- Solve for the Lagrange multipliers with a sparse factorization [#3860](https://github.com/OpenMDAO/OpenMDAO/pull/3860)
- Compile JAX compute_primal before derivatives are requested [#3850](https://github.com/OpenMDAO/OpenMDAO/pull/3850)

## Bug Fixes

- Fix multidimensional normalization derivatives in BalanceComp [#3843](https://github.com/OpenMDAO/OpenMDAO/pull/3843)
- Fix assembled Jacobian mapping for negative source indices [#3848](https://github.com/OpenMDAO/OpenMDAO/pull/3848)
- Detect duplicate manual connections through promoted names [#3831](https://github.com/OpenMDAO/OpenMDAO/pull/3831)
- Place outputs exactly on their bounds in BoundsEnforceLS [#3832](https://github.com/OpenMDAO/OpenMDAO/pull/3832)
- check_partials: do not write finite difference values into the component's partials [#3835](https://github.com/OpenMDAO/OpenMDAO/pull/3835)
- Fix ArmijoGoldsteinLS scalar bound enforcement after a large overshoot [#3862](https://github.com/OpenMDAO/OpenMDAO/pull/3862)
- Fix openmdao summary crash under MPI with NumPy 2.5 [#3852](https://github.com/OpenMDAO/OpenMDAO/pull/3852)
- Fix max tree depth formatting in config summary [#3865](https://github.com/OpenMDAO/OpenMDAO/pull/3865)
- Fix the sigma and V0 units [#3868](https://github.com/OpenMDAO/OpenMDAO/pull/3868)
- Fix tooltips in the generated inputs report [#3866](https://github.com/OpenMDAO/OpenMDAO/pull/3866)
- Small fix for viewing kriging metamodels [#3873](https://github.com/OpenMDAO/OpenMDAO/pull/3873)
- Fix fixed total coloring when using approx_totals [#3876](https://github.com/OpenMDAO/OpenMDAO/pull/3876)

## Miscellaneous

- Update pixi lock to secure against eMudhra CA compromise [#3846](https://github.com/OpenMDAO/OpenMDAO/pull/3846)
- Add setup_mpi_ci composite action with retrying MPI test [#3855](https://github.com/OpenMDAO/OpenMDAO/pull/3855)
- Add a regression test for check_partials with a sparse matrix val [#3833](https://github.com/OpenMDAO/OpenMDAO/pull/3833)
- Name documented parameters as the signatures define them [#3856](https://github.com/OpenMDAO/OpenMDAO/pull/3856)
- Attach a compressed docs tarball to each GitHub release automatically [#3864](https://github.com/OpenMDAO/OpenMDAO/pull/3864)
- Publish versioned docs to GitHub Pages with a version switcher [#3878](https://github.com/OpenMDAO/OpenMDAO/pull/3878)
- Update GitHub Actions, fix Dependabot configuration, remove external download [#3871](https://github.com/OpenMDAO/OpenMDAO/pull/3871)
- Remove unopy version pin and exclude pyoptsparse versions incompatible with unopy 0.4.15+ [#3872](https://github.com/OpenMDAO/OpenMDAO/pull/3872)
- Add a pixi audit workflow that reports known vulnerabilities in pixi.lock [#3870](https://github.com/OpenMDAO/OpenMDAO/pull/3870)

***********************************

Oct 27, 2026

OpenMDAO 3.45.2 continues to add some bug fixes and performance improvemnts. It contains a number of
community contributions.

Thank you to [Monstertov](https://github.com/Monstertov), [machismo0311](https://github.com/machismo0311),
and [vera-rubin](https://github.com/vera-rubin) for their contributions to this release.

Note this includes a backwards incompatibility due to the assumption that the default residual naming
in JAX. Residuals from the implicit components `compute_primal` method are now assumed to be name `res_{name}` unless explicitly overridden. See [#3821](https://github.com/OpenMDAO/OpenMDAO/pull/3821) for more information.

## New Features

- warn when rows/cols are declared on an fd or cs partial [#3823](https://github.com/OpenMDAO/OpenMDAO/pull/3823)
- Support residual primal naming and default res_ convention for implicit components [#3821](https://github.com/OpenMDAO/OpenMDAO/pull/3821)


## Bug Fixes

- Fixed a bug where using pre_opt_post without coloring in some drivers would lead to components that didn't execute. [#3822](https://github.com/OpenMDAO/OpenMDAO/pull/3822)
- Preserve DirectSolver factorization path when computing approximated totals [#3817](https://github.com/OpenMDAO/OpenMDAO/pull/3817)
- Fix incorrect linear constraint bounds in pyOptSparseDriver when hotstart_file option is set. [#3820](https://github.com/OpenMDAO/OpenMDAO/pull/3820)
- Fixed BalanceComp constructor passing lhs_kwargs instead of rhs_kwargs when adding a balance. [#3830](https://github.com/OpenMDAO/OpenMDAO/pull/3830)
- Add back removed error raise missing petsc with PETScDirectSolver. [#3845](https://github.com/OpenMDAO/OpenMDAO/pull/3845)

## Miscellaneous

- Fix release_workflow github action [#3815](https://github.com/OpenMDAO/OpenMDAO/pull/3815)
- Pin unopy to <=0.4.14 for testing [#3829](https://github.com/OpenMDAO/OpenMDAO/pull/3829)
- Fixed issue where optimizer variables obtained from Case weren't scaled when requested. [#3827](https://github.com/OpenMDAO/OpenMDAO/pull/3827)
- Preserve approximated subgroup derivatives in ancestor assembled Jacobians [#3825](https://github.com/OpenMDAO/OpenMDAO/pull/3825)

## Backwards incompatible API changes

Residuals from JaxImplicitComponent's compute_primal function are now assumed to be name `res_{name}` unless explicitly overridden.
See [#3821](https://github.com/OpenMDAO/OpenMDAO/pull/3821) for more information. This is a safety
measure to avoid name collisions between outputs and residuals. In a future version of OpenMDAO, we will use the more standard OpenMDAO `inputs, outputs, residuals` set of dict-like arguments, rendering this unnecessary in the future.

***********************************

Sept 10, 2026

OpenMDAO 3.45.1 contains bug fixes and performance improvements.

Thanks to @johnjasa for some improvments to the way our Jax components handle unneeded partials can caching of matrix-free forward mode derivatives.

OpenMDAO had been using a large finite sentinel to represent infinity (INF_BOUND), as was expected by many optimization drivers. Some newer optimizers prefer an actual IEEE floating point "infinity" value. Now `lower=None` and `upper=None` is kept internally until each given driver converts it to the form needed for its optimization backend. Use of INF_BOUND is deprecated.

## New Features

- Adding jax non-dependent partials logic [#3805](https://github.com/OpenMDAO/OpenMDAO/pull/3805)
- Adding matrix-free forward mode caching [#3806](https://github.com/OpenMDAO/OpenMDAO/pull/3806)
- Deprecate INF_BOUND, use `lower=None` or `upper=None` internally to represent unbounded variables. [#3808](https://github.com/OpenMDAO/OpenMDAO/pull/3808)

## Bug Fixes

- Fix edge case bug with "_TotalJacInfo.compute_totals" [#3803](https://github.com/OpenMDAO/OpenMDAO/pull/3803)
- Raise when approximated subgroup totals target internal source variables [#3799](https://github.com/OpenMDAO/OpenMDAO/pull/3799)
- Fix reports directory race during Problem.setup [#3798](https://github.com/OpenMDAO/OpenMDAO/pull/3798)
- Preserve independent outputs during NonlinearBlockGS complex step reconvergence [#3809](https://github.com/OpenMDAO/OpenMDAO/pull/3809)
- Fixed bug where val metadata wasn't being copied during dynamic shape resolution [#3813](https://github.com/OpenMDAO/OpenMDAO/pull/3813)
- Preserve independent outputs during Broyden complex step reconvergence [#3811](https://github.com/OpenMDAO/OpenMDAO/pull/3811)

## Miscellaneous

- Turn off driver scaling in the optimizer report [#3796](https://github.com/OpenMDAO/OpenMDAO/pull/3796)
- Speedup jax gathering of partials [#3801](https://github.com/OpenMDAO/OpenMDAO/pull/3801)
- Migrate optional DOE dependency from pyDOE3 to pydoe [#3797](https://github.com/OpenMDAO/OpenMDAO/pull/3797)
- Update pixi lockfile [#3804](https://github.com/OpenMDAO/OpenMDAO/pull/3804)
- Installer for OpenMDAO specific skills for AI coding assistants [#3783](https://github.com/OpenMDAO/OpenMDAO/pull/3783)

***********************************
# Release Notes for OpenMDAO 3.45.0

July 17, 2026

OpenMDAO 3.45.0 contains several improvements that users may find useful.

### Optimization updates

On the optimization front, `Uno` is now available as an optimizer via pyOptSparseDriver. 
Uno is an optimization solver that is configurable such that it supports both interior point (IPOPT-like) and SQP (SNOPT-like) approaches.
Uno requires pyOptSparse 2.16.0 or later, which is now included in our pixi environments.
Users will need to install unopy (`python -m pip install unopy`)

Users can now use the `Egor` optimizer from the EGOBox library via the `modoptDriver`.
Egor is a surrogate-based optimizer that works well with expensive black-box functions.
Thank you [relf](https://github.com/relf) for the contribution.
Users will need to install egobox (`python -m pip install egobox`)

A new Bounds-Based autoscaler is implemented. This autoscaler requires all design variables have defined-bounds, and then scales them onto [0, 1]. This is particularly useful for COBYLA under ScipyOptimizeDriver.
Thank you [johnjasa](https://github.com/johnjasa) for the contribution.

### Memory Usage

A refactor of our matrix handling has been implemented that can considerably reduce (~15%) memory footprint on some larger problems.

### Functional Interface

OpenMDAO Problems can now provide a [functional interface](https://openmdao.org/newdocs/versions/latest/features/experimental/functional_interface.html), making models callable from outside tools that don't have a driver-interface.

### Other Updates

Internally, we've switched to sphinx-first documentation approach whereby the source documentation notebooks are executed in parallel and the resulting output notebooks are assembled into the documentation using sphinx and mystnb. This has significantly sped up the doc building process.

---

## New Features

- Functional interface for `Problem` [#3690](https://github.com/OpenMDAO/OpenMDAO/pull/3690)
- Make Egor optimizer available through the modOptDriver [#3778](https://github.com/OpenMDAO/OpenMDAO/pull/3778)
- Add ability to use Uno with pyOptSparseDriver [#3784](https://github.com/OpenMDAO/OpenMDAO/pull/3784)
- Add a bounds-based autoscaler, minor driver clean-up [#3781](https://github.com/OpenMDAO/OpenMDAO/pull/3781)

## Bug Fixes

- Fix intermittent MPI test timeouts on macOS runners [#3788](https://github.com/OpenMDAO/OpenMDAO/pull/3788)
- Fix for a key-error for input-input connections that are created in subgroups. [#3790](https://github.com/OpenMDAO/OpenMDAO/pull/3790)
- Fix for a double unit conversion on design variables with different units than the model variable. [#3787](https://github.com/OpenMDAO/OpenMDAO/pull/3787)
- Fix a bug where the list_options was printing options multiple times. [#3785](https://github.com/OpenMDAO/OpenMDAO/pull/3785)

## Miscellaneous

- Bump to version to 3.44.1-dev [#3771](https://github.com/OpenMDAO/OpenMDAO/pull/3771)
- CI workflow and doc updates [#3775](https://github.com/OpenMDAO/OpenMDAO/pull/3775)
- Change doc landing pages from using main.ipynb to index.ipynb [#3779](https://github.com/OpenMDAO/OpenMDAO/pull/3779)
- Small documentation fixes [#3774](https://github.com/OpenMDAO/OpenMDAO/pull/3774)
- Refactor matrices [#3760](https://github.com/OpenMDAO/OpenMDAO/pull/3760)

***********************************
# Release Notes for OpenMDAO 3.44.0

June 01, 2026

OpenMDAO 3.44.0 introduces several powerful new options for optimization drivers, nonlinear solvers, and environment security.

### Driver Enhancements
* `pymooDriver` integrates the [pymoo](https://pymoo.org/) suite of multi-objective optimization algorithms into OpenMDAO. This provides significantly more capable gradient-free optimization implementations than the existing `SimpleGADriver` or `DifferentialEvolutionDriver` components.
* `modoptDriver` adds support for [modopt](https://github.com/LSDOlab/modopt), enabling modular usage of various gradient-based optimization algorithms.

### Advanced Scaling Architecture
The scaling of design variables, objectives, and constraints is now managed centrally by an `Autoscaler`. By default, the autoscaler maintains backward compatibility with OpenMDAO's existing scaling behavior using `scaler/adder` or `ref0/ref`. 

However, while the legacy scaling was strictly limited to **element-wise (diagonal matrix) scaling**, the new architecture grants access to entire design variables, constraints, and objectives as contiguous vectors. This enables **generalized linear scaling**, allowing for more advanced autoscaling techniques.

### New Solvers
This version introduces the `BrentSolver` nonlinear solver. Brent's method provides a highly reliable, *univariate* solver capability that guarantees convergence, provided the state variable has lower and upper bounds that properly bracket the root.

### Environment & Security
On the environment management side, our Pixi configuration now enforces a dependency cooldown period. When resolving environment dependencies, Pixi will restrict package installation to versions that are at least 14 days old. This is a proactive measure to mitigate the risk of zero-day supply chain attacks.

---

## New Features

- OpenMDAO now issues a warning if a constraint is added without specifying a lower, upper, or equals bound. [#3740](https://github.com/OpenMDAO/OpenMDAO/pull/3740)
- Implemented `pymooDriver`. [#3749](https://github.com/OpenMDAO/OpenMDAO/pull/3749)
- Added `BrentSolver` to the available nonlinear solvers. [#3748](https://github.com/OpenMDAO/OpenMDAO/pull/3748)
- Introduced the `Autoscaler` framework. [#3719](https://github.com/OpenMDAO/OpenMDAO/pull/3719)
- Added `modoptDriver`. [#3724](https://github.com/OpenMDAO/OpenMDAO/pull/3724)

## Bug Fixes

- Fixed a bug involving the handling of variable names containing brackets in real-time plots. [#3733](https://github.com/OpenMDAO/OpenMDAO/pull/3733)
- Fixed an issue where the `rel_element` calculation step failed to behave correctly in the presence of multiple inputs. [#3741](https://github.com/OpenMDAO/OpenMDAO/pull/3741)
- Fixed a bug preventing the N2 diagram from fully executing Phase II of setup. [#3745](https://github.com/OpenMDAO/OpenMDAO/pull/3745)
- Updated `System._call_user_function` to properly handle `OutOfBoundsError`. [#3751](https://github.com/OpenMDAO/OpenMDAO/pull/3751)
- Resolved an MPI hang occurring during autoscaler setup. [#3755](https://github.com/OpenMDAO/OpenMDAO/pull/3755)
- Fixed a bug in unit scaling logic when scaling was separately applied to responses. [#3756](https://github.com/OpenMDAO/OpenMDAO/pull/3756)
- Fixed a path resolution issue in the `setup_openmdao_pixi` GitHub Action. [#3763](https://github.com/OpenMDAO/OpenMDAO/pull/3763)
- Fixed docs search box on left side that wasn't taking any input. [#3769](https://github.com/OpenMDAO/OpenMDAO/pull/3769)

## Miscellaneous

- Updated GitHub Actions for automatic Pixi lockfile updates and improved testing of the PyPI release. [#3731](https://github.com/OpenMDAO/OpenMDAO/pull/3731)
- Added documentation demonstrating how to use CSDL (Computational System Design Language) alongside OpenMDAO. [#3707](https://github.com/OpenMDAO/OpenMDAO/pull/3707)
- Added a dedicated automated workflow for lockfile updates. [#3758](https://github.com/OpenMDAO/OpenMDAO/pull/3758)
- Updated `pixi.lock` and resolved bugs within the lockfile update workflow. [#3762](https://github.com/OpenMDAO/OpenMDAO/pull/3762)
- Renamed `Driver.set_design_var` to its private counterpart `Driver._set_design_var`. [#3753](https://github.com/OpenMDAO/OpenMDAO/pull/3753)

***********************************
# Release Notes for OpenMDAO 3.43.0

March 11, 2026

OpenMDAO 3.43.0 cleans up the way connections are managed under the hood.
There's now a `python -m openmdao conn_graph` command that will graphically show connections/promotions for a system.
This more strict connection graph implementation has revealed some bugs in some of our more complex internal models that needed to be addressed.

One of the pain points in OpenMDAO has been tying two inputs together.
In some more dynamic models, a variable may be created as an output in some cases, and an input in others, requiring two different ways of dealing with it (`promotes` vs `connect`).
Forcing users to use promotion also forced them to change the namespace of a variable.
Since OpenMDAO now has a robust connection graph, we can allow input-to-input connections, at least syntactically.
If a user calls `connect('input_a', 'input_b')`, then under the hood OpenMDAO will traverse the graph and until it finds the output that is ultimately connected to `input_a`, and also connect it to `input_b`.

OpenMDAO 3.43.0 addresses a bug that was preventing sparse optimizers from getting the sparsity pattern from OpenMDAO's coloring.
Users who utilize sparsity in their optimization should see performance improvements.

On the pixi environment side, the "default" environment now includes MPI and is essentially equivalent to py313.
We will no longer test the py313 environment but it remains in place for dependent workflows, users should switch
to using "default" if possible.
Also, we now have a py314 environment with Python 3.14. However, on OS X there is currently a conflict between
mumps-mpi and mumps-seq that prevents us from installing both MPI and pyoptsparse.
For now, installing py314 on OS X will provide pyoptsparse but not MPI.
On other operating systems, everything is functioning as expected.

Users of PETSc KSP solver can now set the solver's diverence tolerance - thank you @A-CGray.

## New Features

- Created a connection graph to manage manual, implicit, and promotion connections. [#3671](https://github.com/OpenMDAO/OpenMDAO/pull/3671)
- Allow setting of PETSc KSP solver's divergence tolerance [#3686](https://github.com/OpenMDAO/OpenMDAO/pull/3686)
- Added back the ability to exclude/include source docs from searching the docs [#3693](https://github.com/OpenMDAO/OpenMDAO/pull/3693)
- Allow re-promotion of a variable to an alias if it was previously promoted without an alias. [#3692](https://github.com/OpenMDAO/OpenMDAO/pull/3692)
- Pixi update for Python 3.14 support, default environment with MPI, and build-snopt task [#3726](https://github.com/OpenMDAO/OpenMDAO/pull/3726)

## Bug Fixes

- Fixes to "list_pre_post" when called from CLI [#3681](https://github.com/OpenMDAO/OpenMDAO/pull/3681)
- Fixed erroneous shape mismatch error for some zero size distributed variables. [#3706](https://github.com/OpenMDAO/OpenMDAO/pull/3706)
- Fixed search on OpenMDAO docs [#3689](https://github.com/OpenMDAO/OpenMDAO/pull/3689)
- Fix for units error when target has units and source doesn't [#3710](https://github.com/OpenMDAO/OpenMDAO/pull/3710)
- Fixed inputs report so that it provides the global shape of a variabl… [#3716](https://github.com/OpenMDAO/OpenMDAO/pull/3716)
- Fixed missing return to `get_subjac_sparsity` [#3718](https://github.com/OpenMDAO/OpenMDAO/pull/3718)

## Miscellaneous

- Fix typo in Pixi environment documentation [#3676](https://github.com/OpenMDAO/OpenMDAO/pull/3676)
- Use SNOPT with pixi-based tests. [#3680](https://github.com/OpenMDAO/OpenMDAO/pull/3680)
- Correctly skip SNOPT testing when PR is submitted from a fork. [#3683](https://github.com/OpenMDAO/OpenMDAO/pull/3683)
- Add reference to Julia docs in features/experimental/main [#3684](https://github.com/OpenMDAO/OpenMDAO/pull/3684)
- Add test for PETSc KSP divtol behaviour [#3687](https://github.com/OpenMDAO/OpenMDAO/pull/3687)
- Cleaned up coverage exception and massive error log on CI [#3688](https://github.com/OpenMDAO/OpenMDAO/pull/3688)
- Add `[julia]` extra, and Julia docs [#3678](https://github.com/OpenMDAO/OpenMDAO/pull/3678)
- Restore coverage testing on CI. [#3705](https://github.com/OpenMDAO/OpenMDAO/pull/3705)
- Add CLAUDE.md [#3709](https://github.com/OpenMDAO/OpenMDAO/pull/3709)
- Changed CI to only test oldest on ubuntu [#3721](https://github.com/OpenMDAO/OpenMDAO/pull/3721)
- Fixed bad import in vscode launch file generator [#3722](https://github.com/OpenMDAO/OpenMDAO/pull/3722)

***********************************
# Release Notes for OpenMDAO 3.42.0

January 07, 2026

OpenMDAO 3.42.0 is our first release for 2026. Happy New Year!

The OpenMDAO repository now defines environments in files for use with [pixi](https://pixi.sh).
These define the environments within which our github continuous integration tests are run.  These are optional, but should provide users a starting point for a functional OpenMDAO environment.
For more information, check out our [Using Pixi for reproducible environments](https://openmdao.org/newdocs/versions/latest/getting_started/pixi_environment.html).
OpenMDAO-dependent projects can now also use [our github action](https://openmdao.org/newdocs/versions/latest/getting_started/pixi_environment.html#using-openmdao-s-environments-for-github-actions-in-dependent-projects) to install these environments on github Actions.

Units were added for `inHg60` (inches of mercury at 60 degrees Fahrenheit) and `inHg32`(inches of mercury at 32 degrees Fahrenheit).

We've worked to delay some of the more expensive imports to OpenMDAO until they are actually needed. As a result, `import openmdao.api as om` should be significantly faster than before. In future versions we plan to do the same with the OpenMDAO command-line interface.

## New Features

- Added validation method to semistructured metamodel to warn about internal extrapolation. [#3641](https://github.com/OpenMDAO/OpenMDAO/pull/3641)
- Handle Jacobians of type dict in addition to BLOBs in CaseReader [#3651](https://github.com/OpenMDAO/OpenMDAO/pull/3651)
- Import speedup [#3650](https://github.com/OpenMDAO/OpenMDAO/pull/3650)
- Added inHg60 and inHg32 to unit conversion.  [#3659](https://github.com/OpenMDAO/OpenMDAO/pull/3659)
- Added pixi environments [#3656](https://github.com/OpenMDAO/OpenMDAO/pull/3656)
- Added `override_method` for explicit and implicit components [#3660](https://github.com/OpenMDAO/OpenMDAO/pull/3660)

## Bug Fixes

- Simple fix for scalar vars in Group/AutoIVC. [#3626](https://github.com/OpenMDAO/OpenMDAO/pull/3626)
- UI fixes for realtime plot optimization [#3643](https://github.com/OpenMDAO/OpenMDAO/pull/3643)
- Fixed some broken cmdline tests [#3633](https://github.com/OpenMDAO/OpenMDAO/pull/3633)
- Fix behaviour of `LinearRHSChecker.get_solution` for parallel systems [#3639](https://github.com/OpenMDAO/OpenMDAO/pull/3639)
- Fixed a bug that prevented add_unit from referencing prefixed-units. [#3644](https://github.com/OpenMDAO/OpenMDAO/pull/3644)
- Fixed constraint logic in simpleGAdriver [#3648](https://github.com/OpenMDAO/OpenMDAO/pull/3648)
- Fixed error message when shape_by_conn is unresolved and compute_shape is set. [#3657](https://github.com/OpenMDAO/OpenMDAO/pull/3657)
- Changes to make kriging tests work on windows: [#3664](https://github.com/OpenMDAO/OpenMDAO/pull/3664)

## Miscellaneous

- Added dev-tool used to make release notes. [#3661](https://github.com/OpenMDAO/OpenMDAO/pull/3661)
- Remove linting tests, replace with ruff [#3662](https://github.com/OpenMDAO/OpenMDAO/pull/3662)
- Some updates to the `setup_openmdao_pixi` GitHub action to make it usable by others. [#3665](https://github.com/OpenMDAO/OpenMDAO/pull/3665)
- Changed CSS to allow the docs to make full use of the width of the browser [#3669](https://github.com/OpenMDAO/OpenMDAO/pull/3669)

***********************************
# Release Notes for OpenMDAO 3.41.0

September 30, 2025

OpenMDAO 3.41.0 features several bug fixes and a few new features.

The automatic detection of systems involved in optimization is now turned on by default.  This will automatically categorize models in your
system into those that need to be run before optimization (pre), during optimization (opt), and after optimization (post). By only executing these systems when necessary, it can save considerable time.  This has a been an experimental feature for a while but we're now confident enough to turn it on by default.

Real time plotting has gotten several upgrades, including being more performant.

Its now easier to turn on debug printing using the `Problem.set_solver_print` interface. In addition, debug printing will now work regardless of the value of the `err_on_non_converge` option.

## New Features

- Turn on pre-opt-post default. Move warning about redundant adjoint solves into optional checks. Remove warning about overwriting recorder files. [#3604](https://github.com/OpenMDAO/OpenMDAO/pull/3604)
- Added ability to set solver debug_print option via set_solver_print. [#3608](https://github.com/OpenMDAO/OpenMDAO/pull/3608)
- Problem.compute_jacvec_product can now accept promoted or absolute names. [#3614](https://github.com/OpenMDAO/OpenMDAO/pull/3614)
- Several improvements in the real-time plot  [#3597](https://github.com/OpenMDAO/OpenMDAO/pull/3597)

## Bug Fixes

- Fix for an earlier change to ExplicitComponent.add_output that caused a regression in pyCycle [#3600](https://github.com/OpenMDAO/OpenMDAO/pull/3600)
- Fixed a bug that prevented CaseReader from handling array constraints with indices. [#3609](https://github.com/OpenMDAO/OpenMDAO/pull/3609)
- Fixed an OpenMDAO Jacobian bug that raised a KeyError when accessing irrelevant subjacs [#3612](https://github.com/OpenMDAO/OpenMDAO/pull/3612)
- Fix `Vector.items()` for [#3623](https://github.com/OpenMDAO/OpenMDAO/pull/3623)
- Allow AnalysisError to be specified with `inspect.currentframe()` per the documentation. [#3620](https://github.com/OpenMDAO/OpenMDAO/pull/3620)

## Miscellaneous

- Expanded the documentation of the 'find_feasible' feature. [#3622](https://github.com/OpenMDAO/OpenMDAO/pull/3622)
- Fixed deprecation warnings in jax when using jacobian functions in func_comp_common.py [#3624](https://github.com/OpenMDAO/OpenMDAO/pull/3624)

***********************************
# Release Notes for OpenMDAO 3.40.0

August 19, 2025

OpenMDAO 3.40.0 adds several significant features

- We've added a real time visualization tool for both optimization and analysis driver results via `python -m openmdao rtplot <script.py>`.
- OpenMDAO systems now support a validation method `{system}.run_validation` (for instance, `problem.model.run_validation()`), which can be run after run_driver/run_model. This will execute the `validate` method of any constituent systems. The method `{system}.validate` can be used by the component author to perform any validation on the component's outputs including detecting invalid results. [POEM 105](https://github.com/OpenMDAO/POEMs/blob/master/POEM_105.md)
- Dynamic shaping of inputs now works in the presence of `src_indices` in connections (though only when tracing from outputs to inputs). Units of inputs and outputs may also be computed dynamically. See [POEM 102](https://github.com/OpenMDAO/POEMs/blob/master/POEM_102.md) for more information.
- Problem now has a `find_feasible` method which uses a least-squares solver to minimize constraint violations. This was originally suggested in [POEM 096](https://github.com/OpenMDAO/POEMs/blob/master/POEM_096.md), though the implementation is somewhat changed. If a feasible solution is possible, this should drive the L2 norm (by default) of the constraint violation to zero. This feature also allows users to optionally exclude design variables from the feasibility search.
- Users with the PETSc suite installed can use PETSc's implementation of direct solver (`openmdao.api.PETScDirectSolver`) as a linear solver in their systems. In some use cases this has demonstrated to be significantly faster than the SuperLU implementation in scipy used by `openmdao.api.DirectSolver`. See [POEM 105](https://github.com/OpenMDAO/POEMs/blob/master/POEM_105.md) for more information.
- The DOE analysis generators for DOEDriver now work with AnalysisDriver.

## New Features
- Added print_mean to variable list methods [#3546](https://github.com/OpenMDAO/OpenMDAO/pull/3546)
- Added PETScDirectSolver to available linear solver classes [#3549](https://github.com/OpenMDAO/OpenMDAO/pull/3549)
- BalanceComp now allows all keyword arguments for add_input and add_output to be provided. [#3559](https://github.com/OpenMDAO/OpenMDAO/pull/3559)
- Added a `--format` option to the `openmdao find_repos` command [#3563](https://github.com/OpenMDAO/OpenMDAO/pull/3563)
- Added COBYQA as an option to the ScipyOptimizeDriver [#3570](https://github.com/OpenMDAO/OpenMDAO/pull/3570)
- Allow MetaModelSemiStructuredComp to accept "val" as argument to "add_output" [#3569](https://github.com/OpenMDAO/OpenMDAO/pull/3569)
- Added DOE analysis generators for use with AnalysisDriver [#3575](https://github.com/OpenMDAO/OpenMDAO/pull/3575)
- Add drag count as a valid unit [#3577](https://github.com/OpenMDAO/OpenMDAO/pull/3577)
- Changed default behavior of `list_driver_vars` to be verbose  [#3583](https://github.com/OpenMDAO/OpenMDAO/pull/3583)
- Add a "validate" method and "run_validation" method to System [#3582](https://github.com/OpenMDAO/OpenMDAO/pull/3582)
- Added real time plot for analysis driver runs [#3553](https://github.com/OpenMDAO/OpenMDAO/pull/3553)
- Added automated MPI debugging for VS Code / Cursor [#3586](https://github.com/OpenMDAO/OpenMDAO/pull/3586)
- Added  dynamic units and allow src_indices with dynamic shapes #3587](https://github.com/OpenMDAO/OpenMDAO/pull/3587
- Added implementation of `find_feasible` for POEM 096 [#3593](https://github.com/OpenMDAO/OpenMDAO/pull/3593)

## Bug Fixes
- Restored the get_source method on System. [#3541](https://github.com/OpenMDAO/OpenMDAO/pull/3541)
- Fixed a bug where connections within the same group were being flagged as invalid if issued from above. [#3543](https://github.com/OpenMDAO/OpenMDAO/pull/3543)
- Fixed issue with set_val when setting an input where the source is local but the input isn't. [#3547](https://github.com/OpenMDAO/OpenMDAO/pull/3547)
- Fixed a bug in scaling if total_adder was not None but total_scaler was None. [#3556](https://github.com/OpenMDAO/OpenMDAO/pull/3556)
- added check to prevent 'val' from being returned if shape is None in get_io_metadata [#3561](https://github.com/OpenMDAO/OpenMDAO/pull/3561)
- fix for bug in check_totals for directional derivs - Issue #3565 [#3566](https://github.com/OpenMDAO/OpenMDAO/pull/3566)
- Fix for a performance regression in jacobians [#3572](https://github.com/OpenMDAO/OpenMDAO/pull/3572)
- Fixed N2 Diagram HTML Failing for Custom Solvers [#3581](https://github.com/OpenMDAO/OpenMDAO/pull/3581)

## Miscellaneous

- Update minimum required python and scipy versions (and test workflow) [#3538](https://github.com/OpenMDAO/OpenMDAO/pull/3538)
- Updated GitHub workflows [#3550](https://github.com/OpenMDAO/OpenMDAO/pull/3550)
- Updated test workflow to use newer PETSc for oldest job [#3557](https://github.com/OpenMDAO/OpenMDAO/pull/3557)
- Added require_pyoptsparse to MPISetvalBug test case [#3554](https://github.com/OpenMDAO/OpenMDAO/pull/3554)
- Refactor of Jacobian class internals [#3552](https://github.com/OpenMDAO/OpenMDAO/pull/3552)
- Removed numpy type information from output of singular jac check. [#3580](https://github.com/OpenMDAO/OpenMDAO/pull/3580)
- Fixed a minor typo in the documentation of the Sellar example. [#3585](https://github.com/OpenMDAO/OpenMDAO/pull/3585)
- Addressed compatibility issues with Scipy 1.16.0 [#3567](https://github.com/OpenMDAO/OpenMDAO/pull/3567)
- Archive Built Docs on CI Job [#3589](https://github.com/OpenMDAO/OpenMDAO/pull/3589)
- Made auto_ivc connection ambiguity message simpler. [#3591](https://github.com/OpenMDAO/OpenMDAO/pull/3591)

***********************************
# Release Notes for OpenMDAO 3.39.0

May 23, 2025

OpenMDAO 3.39.0 introduces an app for real-time monitoring of optimization process. Use `python -m openmdao realtime_opt_plot {recorder file}` to get a visualization of the change of the optimziation variables over the course of the optimization in real time.

Continuing with the trend of adding tools to introspect models, System now provides a `list_options` method quickly see all options supported by a system and its children.

Optimization drivers can now provide Lagrange multipliers using the `driver.compute_lagrange_multipliers` method.
This method assumes the optimization has successfully converged. It then determines which design variable bounds and constraints are active, and provides the corresponding Lagrange multiplers by solving the first order KKT conditions. The multipliers provide the sensitivty of the objective value to changes in the active bounds.

## Backwards Incompatible API Changes

- Hybrid-promoted names are no longer supported for accessing variables at a higher level.

  For example, consider a variable with the absolute name: `traj.phases.climb.states.altitude`

  This variable is promoted in states and phases to give the promoted name: `traj.climb.altitude`

  Previously, the hybrid-promoted name was also valid: `traj.phases.climb.altitude`

  This name is formed from the relative promoted name in the climb group, and appending the remaining absolute path to the left. These names required some additional complexity to maintain a cross-reference, and didn't provide any benefit aside from allowing the user to be less precise with variables. In this release, all hybrid-promoted names have been removed. They should be replaced with valid promoted or absolute names in calls to openmdao API methods.
- `pyOptSparseDriver` will now raise an `ImportError` instead of a `RuntimeError` if `pyoptsparse` is not installed. [#3516](https://github.com/OpenMDAO/OpenMDAO/pull/3516)
- Renamed `openmdao.utils.concurrent` to `openmdao.utils.concurrent_utils` [#3518](https://github.com/OpenMDAO/OpenMDAO/pull/3518)

## New Features

- Modified name2abs_names so that set_val and get_val make suggestions … [#3488](https://github.com/OpenMDAO/OpenMDAO/pull/3488)
- Updated the jax docs and updated JaxImplicitComponent to be consistent with JaxExplicitComponent [#3489](https://github.com/OpenMDAO/OpenMDAO/pull/3489)

- Added colorized printout to check_totals(compact_print=False) [#3493](https://github.com/OpenMDAO/OpenMDAO/pull/3493)
- Added real-time plotting of optimization progress [#3494](https://github.com/OpenMDAO/OpenMDAO/pull/3494)
- Improved how the expansion of colored jacobians works for jax components. [#3503](https://github.com/OpenMDAO/OpenMDAO/pull/3503)
- Some internal refactoring of Vector classes and name resolution functionality in Systems [#3512](https://github.com/OpenMDAO/OpenMDAO/pull/3512)
- Added a simple method to output a list of options on a system. [#3519](https://github.com/OpenMDAO/OpenMDAO/pull/3519)
- Added ability to return a copy with get_val [#3522](https://github.com/OpenMDAO/OpenMDAO/pull/3522)
- Added MMBtu as a valid physical unit for our imperial-using HVAC users. [#3529](https://github.com/OpenMDAO/OpenMDAO/pull/3529)
- Added compute_lagrange_multipliers method to Driver. [#3530](https://github.com/OpenMDAO/OpenMDAO/pull/3530)

## Bug Fixes

- Updated some tests to use consistent printoptions across numpy versions [#3492](https://github.com/OpenMDAO/OpenMDAO/pull/3492)
- Fixed an issue with check_partials reports not being generated correctly without rich. [#3502](https://github.com/OpenMDAO/OpenMDAO/pull/3502)
- Fixed a bug that caused openmdao to do output/residual scaling when not necessary. [#3506](https://github.com/OpenMDAO/OpenMDAO/pull/3506)
- Fixed bugs with src_indices and promotion [#3514](https://github.com/OpenMDAO/OpenMDAO/pull/3514)


## Miscellaneous

- Publish docs to openmdao.org on release event [#3504](https://github.com/OpenMDAO/OpenMDAO/pull/3504)
- Fixed typo in docs [#3500](https://github.com/OpenMDAO/OpenMDAO/pull/3500)
- Updated min version for bokeh [#3508](https://github.com/OpenMDAO/OpenMDAO/pull/3508)
- Added a workflow to publish to PyPi when a release is made on GitHub [#3509](https://github.com/OpenMDAO/OpenMDAO/pull/3509)
- Fixed a PEP issue [#3523](https://github.com/OpenMDAO/OpenMDAO/pull/3523)
- Updated some tests to use assert_warning [#3525](https://github.com/OpenMDAO/OpenMDAO/pull/3525)
- Replaced view[0] with view.item() in Vector to get true scalars instead of numpy scalar arrays [#3524](https://github.com/OpenMDAO/OpenMDAO/pull/3524)
- Added an option to the GitHub tests workflow to test the PyPI release [#3527](https://github.com/OpenMDAO/OpenMDAO/pull/3527)


***********************************
# Release Notes for OpenMDAO 3.38.0

Mar 14, 2025

OpenMDAO introduces a few new features that users may find valuable, as well as fixing some bugs related to the new JaxExplicitComponent.

Derivatives checks now use a criteria like `numpy.allclose` to combine absolute and relative tolerances when checking derivative accuracy.
This may change the behavior of some derivative checks that were previously passing but near the tolerance.
See [#3465](https://github.com/OpenMDAO/OpenMDAO/pull/3465) for more information.

In an ongoing effort to reduce the amount of boilerplate code required, OpenMDAO now provides:

- Dynamically shaped variables are no longer required to be connected to an explicit shape at any point.

This shape can be determined after setup using set_val. Note that the shape of inputs (changes in the number of dimensions)
can affect the sparsity pattern, so the use of the `setup_partials` method is necessary here. This feature also pairs well
with JaxExplicitComponent, since the component will use Jax's automatic differentiation to determine its partials.

- JaxExplicitComponent now automatically declares the necessary partials.

In the previous release, user's could rely on AD but still had to explicitly declare which partials existed within the component.
This is no longer necessary. Jax components can also use `declare_coloring(method='jax')` to compute their internal derivatives with
a smaller number of jacobian-vector-products or vector-jacobian-products, but in practice we find that this usually doesn't reduce
execution speed.

See the Bug Fixes section below for various other improvements in this release.

## New Features

- Added work_dir as an option to problem, [#3455](https://github.com/OpenMDAO/OpenMDAO/pull/3455)
- Calling set_val can now set shapes of dynamically shaped variables (shape_by_conn) [#3458](https://github.com/OpenMDAO/OpenMDAO/pull/3458)
- Derivative checks are now like numpy.allclose [#3465](https://github.com/OpenMDAO/OpenMDAO/pull/3465)
- Improved handling of scalar Component inputs and outputs. [#3482](https://github.com/OpenMDAO/OpenMDAO/pull/3482)

## Bug Fixes

- Fixed an issue where Case._get_units was not retrieving units of aliases [#3463](https://github.com/OpenMDAO/OpenMDAO/pull/3463)
- Fixed issue with attempting to assign .shape attribute of np.generic objects during `get_val`. [#3471](https://github.com/OpenMDAO/OpenMDAO/pull/3471)
- `openmdao` commands now correctly use the script name to name the output directory [#3469](https://github.com/OpenMDAO/OpenMDAO/pull/3469)
- Modifying ImplicitComponent to respect run_root_only option for solve_linear [#3475](https://github.com/OpenMDAO/OpenMDAO/pull/3475)
- Fixed an issue where backtracking line searches were not respecting bounds added during configure. [#3477](https://github.com/OpenMDAO/OpenMDAO/pull/3477)
- Fix for OpenMDAO jax related ordering bug found when running a dymos model that was causing total derivatives to be incorrect in some cases. [#3478](https://github.com/OpenMDAO/OpenMDAO/pull/3478)

## Miscellaneous

- When running under testflo, sets OPENMDAO_WORKDIR to a temp dir if it's not already set [#3466](https://github.com/OpenMDAO/OpenMDAO/pull/3466)
- Updated the `latest` GitHub workflow to just test with NumPy 2.x and latest pyOptSparse [#3474](https://github.com/OpenMDAO/OpenMDAO/pull/3474)
- Added numba as optional dependency for some performance-sensitive areas. [#3479](https://github.com/OpenMDAO/OpenMDAO/pull/3479)
- Added an ARM image [#3481](https://github.com/OpenMDAO/OpenMDAO/pull/3481)

***********************************
# Release Notes for OpenMDAO 3.37.0

Feb 21, 2025

OpenMDAO 3.37.0 introduces a new AnalysisDriver, which is intended to eventually replace DOEDriver, but allow for users to more easily specify what variables they wish to change when evaluating a model.
See the documentation for more explanation of how to use it.

In JaxExplicitComponent and JaxImplicitComponent, the user now has the ability to specify the name of the argument corresponding to the OpenMDAO input name using the `primal_name` option.  This is necessary in cases where the OpenMDAO input/output name is not a legal Python variable name.

When using JaxExplicitComponent, users no longer are required to explicitly declare the partials.
The component will determine the appropriate derivatives itself. In addition, `declare_coloring`
can now be used in JaxExplicitComponent to compute the derivatives more quickly. Note that this
feature is still in development and may not give a significant improvement over uncolored derivative calculation.

From a performance perspective, an unnecessary nonlinear solve was removed when performing a hot start.

## New Features

- Added AnalysisDriver [#3365](https://github.com/OpenMDAO/OpenMDAO/pull/3365)
- Added `is_undefined` function for MPI-safe and array-compatible checks. [#3423](https://github.com/OpenMDAO/OpenMDAO/pull/3423)
- Updated check_partials and check_totals to measure absolute and relative err in the same way that np.assert_allclose does [#3442](https://github.com/OpenMDAO/OpenMDAO/pull/3442)
- Make printout of sparsity summary subject to the 'show_summary' flag. [#3427](https://github.com/OpenMDAO/OpenMDAO/pull/3427)
- Implemented automatic sparsity detection and coloring for Jax explicit components [#3451](https://github.com/OpenMDAO/OpenMDAO/pull/3451)
- Added a smooth_round function to om.jax [#3457](https://github.com/OpenMDAO/OpenMDAO/pull/3457)

## Bug Fixes

- Fixed an issue with the dependency check for parallel derivative coloring [#3419](https://github.com/OpenMDAO/OpenMDAO/pull/3419)
- Modified assert_check_partials to use numpy.assert_allclose [#3424](https://github.com/OpenMDAO/OpenMDAO/pull/3424)
- Fixed a NumPy 2.x compatibility issue in FiniteDifference [#3429](https://github.com/OpenMDAO/OpenMDAO/pull/3429)
- Addressed change in `numpy.testing.allclose` error message in NumPy 2.x [#3438](https://github.com/OpenMDAO/OpenMDAO/pull/3438)
- Fix for computed sparsity when some subjacs are zero. [#3430](https://github.com/OpenMDAO/OpenMDAO/pull/3430)
- Removed unnecessary NL solve when performing a hot start. [#3432](https://github.com/OpenMDAO/OpenMDAO/pull/3432)
- Added name mapping from component names to valid python names for use in compute_primal method [#3444](https://github.com/OpenMDAO/OpenMDAO/pull/3444)
- _CheckingJacobian no longer raises if the sparsity pattern is bad [#3450](https://github.com/OpenMDAO/OpenMDAO/pull/3450)
- Updated the list of disallowed variable names for ExecComp [#3456](https://github.com/OpenMDAO/OpenMDAO/pull/3456)
- Fix bug in list_driver_vars where the bounds are wrong if it is called twice with driver_scaling=False. [#3461](https://github.com/OpenMDAO/OpenMDAO/pull/3461)

## Miscellaneous

- Updated Ubuntu images used by GitHub test workflows [#3425](https://github.com/OpenMDAO/OpenMDAO/pull/3425)
- Updated latest GitHub workflow to use a known working version of PETSc [#3446](https://github.com/OpenMDAO/OpenMDAO/pull/3446)
- Added an image definition and GitHub workflow to publish an image [#3454](https://github.com/OpenMDAO/OpenMDAO/pull/3454)


***********************************
# Release Notes for OpenMDAO 3.36.0

Dec 13, 2024

OpenMDAO 3.36.0 introduces `JaxExplicitComponent` and `JaxImplicitComponent`, which make working with Jax and using
its algorithmic differentiation capability far easier than before. While Jax is not yet a mandatory dependency for
OpenMDAO, we strongly urge users to start experimenting with it because it can dramatically speed up development time.

The jacobian coloring algorithm, used to more efficiently compute total derivatives for models with sparse
total jacobians, was overhauled in a way that should be more consistent and more performant than before.

OpenMDAO now provides a dashboard utility for examining the contents of recording database files.

In another significant change, AutoIVC outputs can now be recorded more easily. Recording items by the promoted name
will always record the _output_, while specifying an input by absolute name will result in it being recorded as an input.
Since OpenMDAO no longer has "dangling" inputs, recording by absolute name is only really necessary when debugging the
input values as seen by a component.

## New Features

- Added JaxExplicitComponent and JaxImplicitComponent [#3359](https://github.com/OpenMDAO/OpenMDAO/pull/3359)
- Added timing to output from Problem checks [#3371](https://github.com/OpenMDAO/OpenMDAO/pull/3371)
- Added 'recordable_only' option to OptionsDictionary items method. [#3379](https://github.com/OpenMDAO/OpenMDAO/pull/3379)
- Updated code & test workflow for Python 3.13 compatibility [#3388](https://github.com/OpenMDAO/OpenMDAO/pull/3388)
- Added a command line tool to display a dashboard of the contents of case recorder files [#3400](https://github.com/OpenMDAO/OpenMDAO/pull/3400)
- Updated `list_driver_vars` to scale upper and lower bounds when `driver_scaling` is False [#3406](https://github.com/OpenMDAO/OpenMDAO/pull/3406)
- Fixed bug that occurred when recording inputs by absolute name. [#3410](https://github.com/OpenMDAO/OpenMDAO/pull/3410)

## Bug Fixes

- Removed unnecessary shape correction of jacobian when doing bidirectional coloring and fixed bidirectional coloring bug [#3369](https://github.com/OpenMDAO/OpenMDAO/pull/3369)
- Fix for index typo in System._abs_get_val method and removed redundant code [#3375](https://github.com/OpenMDAO/OpenMDAO/pull/3375)
- Updated PSQP exit criteria for pyOptSparseDriver [#3383](https://github.com/OpenMDAO/OpenMDAO/pull/3383)
- BugFix: OpenMDAO Summary Report with discrete inputs [#3384](https://github.com/OpenMDAO/OpenMDAO/pull/3384)
- Fixed an option serialization test [#3386](https://github.com/OpenMDAO/OpenMDAO/pull/3386)
- Fixed error when using set_input_defaults with a different but acceptable default value shape. [#3391](https://github.com/OpenMDAO/OpenMDAO/pull/3391)

## Miscellaneous

- Update pyOptSparse citation [#3380](https://github.com/OpenMDAO/OpenMDAO/pull/3380)
- InputResidsComp cleanup [#3382](https://github.com/OpenMDAO/OpenMDAO/pull/3382)
- Added additional documentation for the `set_input_defaults` function [#3387](https://github.com/OpenMDAO/OpenMDAO/pull/3387)
- Fixed docstring for InterpND extrapolate option [#3398](https://github.com/OpenMDAO/OpenMDAO/pull/3398)
- A couple of performance fixes. [#3401](https://github.com/OpenMDAO/OpenMDAO/pull/3401)
- Cleaned up documentation to clarify that commands like "pip install" are meant to be run at the command prompt. [#3404](https://github.com/OpenMDAO/OpenMDAO/pull/3404)
- Fixed the search function in the documentation [#3405](https://github.com/OpenMDAO/OpenMDAO/pull/3405)
-  Changed language in the 'check unconnected inputs' config check to avoid confusion [#3407](https://github.com/OpenMDAO/OpenMDAO/pull/3407)
- Suppress an annoying warning when recorder setup happens multiple times. [#3408](https://github.com/OpenMDAO/OpenMDAO/pull/3408)
- Fixed link in first_analysis.ipynb [#3414](https://github.com/OpenMDAO/OpenMDAO/pull/3414)
- Fixed link in models_with_solvers_implicit.ipynb [#3415](https://github.com/OpenMDAO/OpenMDAO/pull/3415)

***********************************
# Release Notes for OpenMDAO 3.35.0

Oct 1, 2024

OpenMDAO 3.35.0 includes a significant change in the way outputs from a particular OpenMDAO execution are handled. These changes are summarized in [POEM 097](https://github.com/OpenMDAO/POEMs/pull/198). Previously, outputs from a run were stored in various locations, including the current working directory, and a reports directory. Derivative coloring files were stored in a coloring_dir folder in the current working directory, and all of these could be overridden by running different OpenMDAO scripts in the same directory on the user's computer.

- OpenMDAO now puts all output files and coloring files associated with a given execution in a folder named after the problem. One can control the name of this folder by setting a name for a given problem.
- Subproblems are stored in folders under the parent problem.
- The user may specify a coloring directory that contains "input" coloring files, to be loaded. The coloring algorithm will always save coloring files for the current problem in the problems output folder.
- The top-level directory under which these run directories are placed is controlled with the `OPENMDAO_WORKDIR` environment variable, which defaults to the current working directory.

** Note that these changes can cause a huge number of output directories to be placed into the users hard drive when running many OpenMDAO problems, such as when running tests **

We recommend users run tests using temporary directories (see our @use_tempdirs decorator for tests).

Additionally, we now provide an `openmdao.api.clean_outputs()` method as well as a command line form `openmdao clean` or `python -m openmdao clean`.  See the help for these commands for more information, but they'll make your life a bit less chaotic.

In other highlights...

- We now support numpy 2.0.
- A new implicit component, `InputResidsComp` has been added. This is probably the simplest possible use case for an implicit component, where the residuals are given as inputs.
- We've added a new `setup_residuals` method in `ImplicitComponent`, which like `setup_partials`, delays the addition of residuals until the shape of inputs and outputs are known.
- The OpenMDAO command-line tools are accessible via the more pythonic `python -m openmdao` command. We also added a `--view_reports` option to the `openmdao` command to quickly bring up the reports associated with the given script.
- The `add_input` method now allows the user to specify `require_connection=True`, which will result in an error if the input is left unconnected.
- Python 3.8 reaches end-of-life this month (October 2024), and our minimum supported Python version is increased to 3.9.

## New Features

- POEM 097 Implementation, Part 1 [#3287](https://github.com/OpenMDAO/OpenMDAO/pull/3287)
- Added the 'list_vars' method to the Case  object [#3293](https://github.com/OpenMDAO/OpenMDAO/pull/3293)
- Added InputResidsComp to the list of components. Added `setup_residuals` method for compatibility with dynamic shaping. [#3295](https://github.com/OpenMDAO/OpenMDAO/pull/3295)
- POEM 097 Implementation - Part 2 [#3298](https://github.com/OpenMDAO/OpenMDAO/pull/3298)
- POEM 097 - Part 3 [#3314](https://github.com/OpenMDAO/OpenMDAO/pull/3314)
- Added `openmdao clean` command line utility and `openmdao.api.clean_outputs` function. [#3318](https://github.com/OpenMDAO/OpenMDAO/pull/3318) [#3329](https://github.com/OpenMDAO/OpenMDAO/pull/3329)
- Added better error msg when a distributed variable is part of an invalid connection or is unconnected [#3321](https://github.com/OpenMDAO/OpenMDAO/pull/3321)
- Duplicate problem names are now a warning, not an error [#3340](https://github.com/OpenMDAO/OpenMDAO/pull/3340)
- Removed outdated checks and warnings regarding changes to distributed components [#3348](https://github.com/OpenMDAO/OpenMDAO/pull/3348)
- Added a `--view_reports` option to the `openmdao` command [#3349](https://github.com/OpenMDAO/OpenMDAO/pull/3349)
- Added a `require_connection` argument to `add_input` [#3353](https://github.com/OpenMDAO/OpenMDAO/pull/3353)
- Added access to the OpenMDAO command-line tools through `python -m openmdao` [#3356](https://github.com/OpenMDAO/OpenMDAO/pull/3356)
- Updated oldest supported python version to 3.9 [#3358](https://github.com/OpenMDAO/OpenMDAO/pull/3358)
- Removed deprecation warning for non-pythonic option names [#3362](https://github.com/OpenMDAO/OpenMDAO/pull/3362)

## Bug Fixes

- Prob.load_case discrete input fix [#3289](https://github.com/OpenMDAO/OpenMDAO/pull/3289)
- Scaling report was causing an extra call to compute totals if there were linear constraints [#3296](https://github.com/OpenMDAO/OpenMDAO/pull/3296)
- Fixed path to SNOPT output file in analysis error documentation [#3301](https://github.com/OpenMDAO/OpenMDAO/pull/3301)
- Fixed issue with ScipyOptimizeDriver introduced in the scaling report PR [#3307](https://github.com/OpenMDAO/OpenMDAO/pull/3307)
- Fix for case when no objective is declared and all constraints are linear [#3311](https://github.com/OpenMDAO/OpenMDAO/pull/3311)
- Fix a bug in NLGBS where aitken relaxation was not applied on the first iteration. [#3315](https://github.com/OpenMDAO/OpenMDAO/pull/3315)
- Updated Case list methods to handle missing residuals data [#3334](https://github.com/OpenMDAO/OpenMDAO/pull/3334)
- Fixed a bug in testing utils [#3335](https://github.com/OpenMDAO/OpenMDAO/pull/3335)
- Fix transformation of b-splines onto [0, 1] in InterpND. [#3338](https://github.com/OpenMDAO/OpenMDAO/pull/3338)
- Fix for bug in code for linear only desvars in pyoptsparse driver that turned off coloring in some cases. [#3343](https://github.com/OpenMDAO/OpenMDAO/pull/3343)
- Fix confusing warning during prob.setup(check=True) when recorder is attached to problem. [#3368](https://github.com/OpenMDAO/OpenMDAO/pull/3368)
- Fix for bug when using array ref/ref0 values on a connected input with src_indices. [#3370](https://github.com/OpenMDAO/OpenMDAO/pull/3370)
- Fix for index typo in System._abs_get_val method and removed redundant code. [#3375](https://github.com/OpenMDAO/OpenMDAO/pull/3375)

## Miscellaneous

- Updated a couple of tests to pass the NumPy 2.x compatibility check [#3291](https://github.com/OpenMDAO/OpenMDAO/pull/3291)
- Addressed a couple of issues that were causing the 'latest' test workflow to fail [#3319](https://github.com/OpenMDAO/OpenMDAO/pull/3319)
- Added code linting with Ruff to the test workflow [#3323](https://github.com/OpenMDAO/OpenMDAO/pull/3323)
- Addressed a NumPy 2.1 deprecated keyword argument [#3325](https://github.com/OpenMDAO/OpenMDAO/pull/3325)
- Added a pre-commit configuration to enable automatic linting with ruff [#3326](https://github.com/OpenMDAO/OpenMDAO/pull/3326) [#3333](https://github.com/OpenMDAO/OpenMDAO/pull/3333)
- Updated test workflow to trigger pycycle tests [#3328](https://github.com/OpenMDAO/OpenMDAO/pull/3328)
- Remove references to conda in the docs [#3330](https://github.com/OpenMDAO/OpenMDAO/pull/3330)
- Added sub-cycle information to the 'solvers' config check and fixed 'openmdao view_reports' command line tool. [#3331](https://github.com/OpenMDAO/OpenMDAO/pull/3331)
- A couple of things to cut down on the number of outfiles directories left lying around after running tests [#3332](https://github.com/OpenMDAO/OpenMDAO/pull/3332)
- Cleanup of the earlier outfiles PR and added some stuff to support debugging [#3336](https://github.com/OpenMDAO/OpenMDAO/pull/3336)
- Fixed the update_poem workflow [#3341](https://github.com/OpenMDAO/OpenMDAO/pull/3341)
- Changed the N2 to display "Jacobian" when hovering over an input-to-output "connection" within a component, instead of "Connections" [#3345](https://github.com/OpenMDAO/OpenMDAO/pull/3345)
- Changed 'SNOPT' to 'SLSQP' for pyoptsparse driver tests when debugging and forgot to put it back [#3346](https://github.com/OpenMDAO/OpenMDAO/pull/3346)
- Changed header text from white to black in optimization report [#3350](https://github.com/OpenMDAO/OpenMDAO/pull/3350)
- Added promoted name to error message when distributed input is not connected [#3351](https://github.com/OpenMDAO/OpenMDAO/pull/3351)
- Added docs for OPENMDAO_WORKDIR environment variable. [#3352](https://github.com/OpenMDAO/OpenMDAO/pull/3352)
- Remove --with-deps argument from playwright install [#3354](https://github.com/OpenMDAO/OpenMDAO/pull/3354)
- Updated GitHub workflows [#3361](https://github.com/OpenMDAO/OpenMDAO/pull/3361)
- Added logic to prevent calling some unsafe functions in SqliteCaseReader [#3363](https://github.com/OpenMDAO/OpenMDAO/pull/3363)
- Re-enabled a test that was previously unreliable on CI [#3367](https://github.com/OpenMDAO/OpenMDAO/pull/3367)

***********************************
# Release Notes for OpenMDAO 3.34.2

July 25, 2024

OpenMDAO 3.34.2 is a patch release to fix an issue with ScipyOptimizeDriver introduced in the scaling report PR.

## Bug Fixes

- Fixed issue with ScipyOptimizeDriver introduced in the scaling report PR.  [#3307](https://github.com/OpenMDAO/OpenMDAO/pull/3307)

***********************************
# Release Notes for OpenMDAO 3.34.1

July 23, 2024

OpenMDAO 3.34.1 is a patch release to fix a bug with the scaling report when there are linear-only design variables.

## Bug Fixes

- Fixed issue with scaling report when there are linear-only design variables.  [#3302](https://github.com/OpenMDAO/OpenMDAO/pull/3302)

***********************************
# Release Notes for OpenMDAO 3.34.0

July 19, 2024

OpenMDAO 3.34.0 provides a new implicit component, and adds the `list_vars` method to Case objects for a consistent API between cases and Problems/models. The dependency check for discrete variables was made more performant, since it was being slow when many discrete variables were present, and some bugs with `load_case` were fixed for cases when discrete variables were present.

## New Features

- Optimizers now keep track of design vars that impact linear constraints and nonlinear responses separately. [#3275](https://github.com/OpenMDAO/OpenMDAO/pull/3275)
- Updated the hook system to allow args and/or return value to be passed to hook functions [#3276](https://github.com/OpenMDAO/OpenMDAO/pull/3276)
- Added the `list_vars` method to the Case object. [#3293](https://github.com/OpenMDAO/OpenMDAO/pull/3293)
- Added InputResidsComp to the list of components. Added `setup_residuals method` for compatibility with dynamic shaping. [#3295](https://github.com/OpenMDAO/OpenMDAO/pull/3295)

## Bug Fixes

- Implemented a speed up for the discrete variable dependency check. [#3277](https://github.com/OpenMDAO/OpenMDAO/pull/3277)
- Fixed test_scaffold test that didn't clean up site-packages installs on some machines [#3279](https://github.com/OpenMDAO/OpenMDAO/pull/3279)
- Added Try Except for Report Dir removal [#3281](https://github.com/OpenMDAO/OpenMDAO/pull/3281)
- Fixed Problem.load_case for discrete variables [#3284](https://github.com/OpenMDAO/OpenMDAO/pull/3284) [#3289](https://github.com/OpenMDAO/OpenMDAO/pull/3289)
- Fixed an issue where the scaling report was causing an extra call to compute totals if there were linear constraints [#3296](https://github.com/OpenMDAO/OpenMDAO/pull/3296)

## Miscellaneous

- Removed 2.0.0 pin from pydocstyle dependency requirement [#3286](https://github.com/OpenMDAO/OpenMDAO/pull/3286)
- Updated a couple of tests to pass the NumPy 2.x compatibility check [#3291](https://github.com/OpenMDAO/OpenMDAO/pull/3291)

***********************************
# Release Notes for OpenMDAO 3.33.0

June 07, 2024

OpenMDAO 3.33.0 adds a new DriverResult object which is returned by the drivers. This replaces the previous "failed" flag that users often found confusing because a value of False indicated successful optimization. This object contains a `success` attribute for tracking whether the optimization was successful.

Pyoptsparse print_results can be set to `minimal` to show only violated constraints. This requires a recent version of pyoptsparse to function, but will not cause errors in its absense.

Users on FIPS-enabled sytems reported that OpenMDAO could not be used due to the use of `hashlib.md5` for non-security related purposes. We now pass the `usedforsecurity=False` argument that allows this behavior.

Finally, a `list_vars` method has been added that lists all variables in component execution order, regardless of whether they are inputs or outputs.

## New Features

- Changed return of `prob.run_driver()` from a bool to an object containing information about the Driver execution. [#3214](https://github.com/OpenMDAO/OpenMDAO/pull/3214)
- Added ability to set pyoptsparse driver print_results to "minimal" [#3216](https://github.com/OpenMDAO/OpenMDAO/pull/3216)
- Moved get_free_port function to utils directory file [#3224](https://github.com/OpenMDAO/OpenMDAO/pull/3224)
- Added `minimum` option to KSComp. [#3229](https://github.com/OpenMDAO/OpenMDAO/pull/3229)
- Added `usedforsecurity=False` flag to hashlib.md5 uses for FIPS-enabled systems. [#3237](https://github.com/OpenMDAO/OpenMDAO/pull/3237)
- Add a new `list_vars` method to list all variables by component in execution order. [#3233](https://github.com/OpenMDAO/OpenMDAO/pull/3233)

## Bug Fixes

- Updated `pyoptsparse_driver` to address change in `pyoptsparse v2.11.0` [#3218](https://github.com/OpenMDAO/OpenMDAO/pull/3218)
- Added ability to handle reading case recorder files with class instances when the associated class cannot be imported [#3228](https://github.com/OpenMDAO/OpenMDAO/pull/3228)
- A couple of fixes for 'om total_coloring' and 'om partial_coloring' [#3234](https://github.com/OpenMDAO/OpenMDAO/pull/3234)
- Fix Cut&Paste error in docstring for `list_vars`. [#3238](https://github.com/OpenMDAO/OpenMDAO/pull/3238)
- Fix for SubmodelComp indexing bug. [#3239](https://github.com/OpenMDAO/OpenMDAO/pull/3239)
- Removed the 'distributed' option from ExecComp [#3245](https://github.com/OpenMDAO/OpenMDAO/pull/3245)
- Fix for group set_val when using set_input_defaults [#3248](https://github.com/OpenMDAO/OpenMDAO/pull/3248)
- Fixed error message when a component has an inconsistent set of variables across ranks. [#3254](https://github.com/OpenMDAO/OpenMDAO/pull/3254)
- Fix for incorrect warning about response size vs. dv size [#3255](https://github.com/OpenMDAO/OpenMDAO/pull/3255)
- Fixed a bug in Case when a VOI is not recorded [#3256](https://github.com/OpenMDAO/OpenMDAO/pull/3256)
- Fix the sparkline plots in the optimization report - height was too small [#3258](https://github.com/OpenMDAO/OpenMDAO/pull/3258)
- Added a wrapper for lambda functions to allow pickling. [#3259](https://github.com/OpenMDAO/OpenMDAO/pull/3259)
- Fixed relevance check for empty groups. [#3265](https://github.com/OpenMDAO/OpenMDAO/pull/3265)

## Miscellaneous

- Added minimum version requirements to address vulnerable dependencies [#3227](https://github.com/OpenMDAO/OpenMDAO/pull/3227)
- Updated tests for constrained differential evolution [#3232](https://github.com/OpenMDAO/OpenMDAO/pull/3232)
- Updates for NumPy 2.0 compatibility and testing [#3241](https://github.com/OpenMDAO/OpenMDAO/pull/3241)
- Fixed a NumPy 2.0 compatibility issue in the test suite [#3251](https://github.com/OpenMDAO/OpenMDAO/pull/3251)
- Adjusted the CS step size in an approx_totals test for compatibility with SciPy 1.13 [#3257](https://github.com/OpenMDAO/OpenMDAO/pull/3257)
- Updated the test workflow to fail if a security issue is found [#3261](https://github.com/OpenMDAO/OpenMDAO/pull/3261)
- Removed unnecessary setup() from doc page [#3263](https://github.com/OpenMDAO/OpenMDAO/pull/3263)


***********************************
# Release Notes for OpenMDAO 3.32.0

May 03, 2024

OpenMDAO 3.32.0 is a regular update with a few new features and several bug fixes. We're continuing to refine our submodel implementation, and now we give the user explicit access to the subproblem so that they can interact with it using the `Problem` API.

POEM 093 is implemented, which allows caching of the linear solution which can improve performance in some situations.

The `assert_near_equal` utility for testing can now be set to only enforce absolute error, in cases where the nominal value is small and relative error isn't meaningful.

We now support scipy's differential evolution optimizer's ability to enforce constraints.

From a Python development perspective we've upgraded from using `setup.py` to using `pyproject.toml`, which should hep users who want to manage OpenMDAO installation with non-pip tools, like `poetry`.

The `openmdao graph` command has been added as a quick way to visualize the call graph in OpenMDAO. This is mostly for debugging purposes as it can get very complex with any sizable model.

## New Features

- Added an 'openmdao graph' command to visualize OpenMDAO's computational graph. [#3163](https://github.com/OpenMDAO/OpenMDAO/pull/3163)
- Added capability for IVCs to be instantiated with a list of variables [#3204](https://github.com/OpenMDAO/OpenMDAO/pull/3204)
- Gave user explicit access to the subproblem in SubModelComp [#3191](https://github.com/OpenMDAO/OpenMDAO/pull/3191)
- Warning in AddSubtractComp for duplicate input names [#3190](https://github.com/OpenMDAO/OpenMDAO/pull/3190)
- Added ability to force `assert_near_equal` to use absolute error. [#3188](https://github.com/OpenMDAO/OpenMDAO/pull/3188)
- Added support for constraints when using the SciPy differential evolution optimizer [#3187](https://github.com/OpenMDAO/OpenMDAO/pull/3187)
- Implementation branch for POEM93 (Linear solution caching) [#3185](https://github.com/OpenMDAO/OpenMDAO/pull/3185)

## Bug Fixes

- Fix pyOptSparse `hotstart_file` `@property` method [#3202](https://github.com/OpenMDAO/OpenMDAO/pull/3202)
- Fix for a SubmodelComp indexing issue that was preventing data from being copied properly from the outer model to the inner model. [#3192](https://github.com/OpenMDAO/OpenMDAO/pull/3192)
- Fixed bugs pertaining to the use of aliases in set_constraint_options and set_objective_options. [#3184](https://github.com/OpenMDAO/OpenMDAO/pull/3184)
- Updated ExternalCodeComp to handle a period in the executable pathname [#3178](https://github.com/OpenMDAO/OpenMDAO/pull/3178)
- Quick fix for colormap on partials plot [#3175](https://github.com/OpenMDAO/OpenMDAO/pull/3175)
- Updated ExternalCodeComp to handle path separators in the executable name [#3173](https://github.com/OpenMDAO/OpenMDAO/pull/3173)
- Fixes a relevance related bug in the krylov solvers that was introduced in a recent relevance PR [#3165](https://github.com/OpenMDAO/OpenMDAO/pull/3165)
- Fix for bug when 'val' is passed as part of metadata to declare_partials involving residuals. [#3157](https://github.com/OpenMDAO/OpenMDAO/pull/3157)
- Updated pyoptsparse_driver to address change in pyoptsparse v2.11.0 [#3218](https://github.com/OpenMDAO/OpenMDAO/pull/3218)

## Miscellaneous

- Updated Audit and Test workflows to use `setup-miniconda@v3` [#3210](https://github.com/OpenMDAO/OpenMDAO/pull/3210)
- Updated dependencies and tests for NumPy/SciPy compatibility [#3198](https://github.com/OpenMDAO/OpenMDAO/pull/3198)
- Addressed vulnerability in dependency [#3194](https://github.com/OpenMDAO/OpenMDAO/pull/3194)
- Fixed the temporarily broken search functionality in the docs [#3170](https://github.com/OpenMDAO/OpenMDAO/pull/3170)
- Added inputs to OpenMDAO Tests workflow_dispatch trigger [#3168](https://github.com/OpenMDAO/OpenMDAO/pull/3168)
- Replaced `setup.py` with `pyproject.toml` using `hatchling` backend [#3152](https://github.com/OpenMDAO/OpenMDAO/pull/3152)


***********************************
# Release Notes for OpenMDAO 3.31.1

March 15, 2024

OpenMDAO 3.31.1 is a patch release to fix a bug in the newly deprecated `list_problem_vars` function, which was no longer returning the expected data.

## Bug Fixes

- Fixed bug in deprecated list_problem_vars() function. [#3149](https://github.com/OpenMDAO/OpenMDAO/pull/3149)

***********************************
# Release Notes for OpenMDAO 3.31.0

March 15, 2024

This release includes a significant refactor that affects the calculation of relevance.
Derivatives are no longer inherently coupled to drivers.  This makes it possible to compute derivatives of a system
without having to add a "dummy" driver with the appropriate constraints and design variables. The SubmodelComp has been
refactored to reflect these changes. Relevance and 'pre/opt/post' driver logic has also been refactored for more uniformity.

Previously, the stalling of nonlinear solvers was detected using relative tolerance. If any subsolves had already been converged, solvers can see little-to-no improvement in the relative error, despite the absolute tolerance being fine. OpenMDAO now allows `stall_tol_type` to be `'abs'` or `'rel'` so that the user
has more control over the detection of stalling solvers.

Attempting to a assign a linesearch to a solver that doesn't support it will now result in an error.

We no longer test against Python 3.7, as the python foundation no longer supports that version and some of our dependencies no longer work with it.

Previously, there was no way of changing the top-level reports directory in the public API, and setting the corresponding environment variable had
no effect after OpenMDAO was imported. The `set_reports_dir` has now been added to `openmdao.api`.

Given some of the significant internal changes in this release, we tested it as thoroughly as we could. If you find
any changes that break your models, please submit an issue so we can resolve them quickly.

## New Deprecations

- Renamed `list_problem_vars` to `list_driver_vars` [#3132](https://github.com/OpenMDAO/OpenMDAO/pull/3132)

## Backwards Incompatible API Changes

The jacobian as returned by compute_totals is now keyed with the 'user facing' names given to the design variables and responses, rather than the absolute names that were used previously. OpenMDAO's general rule of thumb is that users see "promoted names" or aliases for variables. [#3113](https://github.com/OpenMDAO/OpenMDAO/pull/3113)

The automatic determination of derivative 'mode' is now done separately for the driver vs. a direct call to `compute_totals` or `check_totals` with a set of 'of' and 'wrt' variables that may differ from the driver responses and design variables. This can modify the keys in the dictionary return value of `check_totals`, where for example the dict used to contain a 'J_fwd' key because it ran in fwd mode, it might now contain a 'J_rev' key instead because the best derivative mode was determined to be 'rev' based on the relative sizes of the 'of' and 'wrt' variables passed to `check_totals`. [#3142](https://github.com/OpenMDAO/OpenMDAO/pull/3142)

## Backwards Incompatible Non-API Changes

- Changed `find_plugins` to `find_repos` and changed it to use tabulator.js [#3144](https://github.com/OpenMDAO/OpenMDAO/pull/3144)

## New Features

- Changed the error when attempting to `set_val` on a remote connected input to a warning. [#3099](https://github.com/OpenMDAO/OpenMDAO/pull/3099)
- Added option `stall_tol_type` to Nonlinear solvers. [#3112](https://github.com/OpenMDAO/OpenMDAO/pull/3112)
- Refactored relevance and removed driver dependency for coloring. [#3113](https://github.com/OpenMDAO/OpenMDAO/pull/3113)
- Updated ScipyKrylov for SciPy 1.12.0, updated 'latest' workflow. [#3114](https://github.com/OpenMDAO/OpenMDAO/pull/3114)
- Moved two functions from the n2 code to the utils part of the code. (`convert_ndarray_to_support_nans_in_json` and `convert_nans_in_nested_list`) so other libraries can use them. [#3116](https://github.com/OpenMDAO/OpenMDAO/pull/3116)
- Assigning a `linesearch` to a solver that does not support one will result in an error. [#3131](https://github.com/OpenMDAO/OpenMDAO/pull/3131)
- Added `set_reports_dir` to `openmdao.api`. [#3137](https://github.com/OpenMDAO/OpenMDAO/pull/3137)
- Moved pre/opt/post logic into the Relevance class. [#3142](https://github.com/OpenMDAO/OpenMDAO/pull/3142)

## Bug Fixes

- In the Custom report example, made sure the entry point doesn't collide with our default names. [#3092](https://github.com/OpenMDAO/OpenMDAO/pull/3092)
- Fixed an error in the coefficient calculation for 2D slinear interp. [#3094](https://github.com/OpenMDAO/OpenMDAO/pull/3094)
- Fixed MPI hang and singular matrix due to mismatched mpi collective calls. [#3097](https://github.com/OpenMDAO/OpenMDAO/pull/3097)
- Fixed a bug that caused bounds to not be respected by Nelder-Mead optimizer through ScipyOptimizeDriver. [#3098](https://github.com/OpenMDAO/OpenMDAO/pull/3098)
- Fixed bug: `list_problem_vars` was writing to the incorrect `out_stream`. [#3102](https://github.com/OpenMDAO/OpenMDAO/pull/3102)
- ScipyKrylov will no longer return an invalid solution if the solver did not converge. [#3107](https://github.com/OpenMDAO/OpenMDAO/pull/3107)
- Skip any relevance/singular_jac checks when `approx_totals` is used. [#3117](https://github.com/OpenMDAO/OpenMDAO/pull/3117)
- Fixed a bug in the hook system. [#3125](https://github.com/OpenMDAO/OpenMDAO/pull/3125)
- Updated `check_partials` to account for scaling when using the matrix-free API. [#3126](https://github.com/OpenMDAO/OpenMDAO/pull/3126)
- Fixed bugs related to Serialization (thank you @andrewellis55). [#3133](https://github.com/OpenMDAO/OpenMDAO/pull/3133)
- Fixed jax config calls for compatibility with jax 0.4.25. [#3136](https://github.com/OpenMDAO/OpenMDAO/pull/3136)
- Removed setting of distributed metadata to False if nprocs==1. [#3122](https://github.com/OpenMDAO/OpenMDAO/pull/3122)
- Fixed an MPI hang caused when one proc needs a complex linear vector and the others don't. [#3140](https://github.com/OpenMDAO/OpenMDAO/pull/3140)
- Fixed deprecated assertEquals. [#3141](https://github.com/OpenMDAO/OpenMDAO/pull/3141)

## Miscellaneous

- Removed extraneous code; updated CI to use conda-forge only [#3101](https://github.com/OpenMDAO/OpenMDAO/pull/3101)
- Disabled tests that use the `MissingImports` decorator [#3111](https://github.com/OpenMDAO/OpenMDAO/pull/3111)
- Corrected documentation about use of compute_partials and compute_jacvec_product [#3110](https://github.com/OpenMDAO/OpenMDAO/pull/3110)
- Converted markdown pages to notebooks in openmdao documentation [#3119](https://github.com/OpenMDAO/OpenMDAO/pull/3119)
- Added some comments and documentation to clarify driver scaling. [#3127](https://github.com/OpenMDAO/OpenMDAO/pull/3127)
- Updated docs regarding sphinx autodoc use with decorated functions. [#3128](https://github.com/OpenMDAO/OpenMDAO/pull/3128)
- Changed the minimum required version of Python from 3.7 to 3.8 [#3130](https://github.com/OpenMDAO/OpenMDAO/pull/3130)

***********************************
# Release Notes for OpenMDAO 3.30.0

December 07, 2023

This release continues some improvements for MPI and various bug fixes.

Reverse mode transfers were refactored to address some bugs that manifested in certain situations under MPI.
In an effort to put all output files in a single location by default, output files generated by optimizers will now be sent to the reports directory.

Since users interact with promoted variable names rather than absolute, pyOptSparseDriver and Coloring now use promoted names on outputs.

The optional dependency pyDOE2 is seemingly unsupported.
New changes in its dependencies required updates which are now being maintained at https://github.com/relf/pyDOE3

As usual, the full list of pull requests follows:

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- Replaced pyDOE2 dependency with pyDOE3 [#3057](https://github.com/OpenMDAO/OpenMDAO/pull/3057)

## New Features

- Updated pyOptSparseDriver and Coloring to use promoted names. [#3066](https://github.com/OpenMDAO/OpenMDAO/pull/3066)
- Added statement to constraint report when constraint bounds are None. [#3068](https://github.com/OpenMDAO/OpenMDAO/pull/3068)
- Allow creation of N2 diagrams for problems that don't exist on global root proc. [#3078](https://github.com/OpenMDAO/OpenMDAO/pull/3078)
- Put optimizer generated output files into the reports directory. [#3073](https://github.com/OpenMDAO/OpenMDAO/pull/3073)

## Bug Fixes
- Fixed deprecation and a doc build warning. [#3059](https://github.com/OpenMDAO/OpenMDAO/pull/3059)
- Fix for a pre/iter/post bug found in Aviary that caused a component to have invalid inputs. [#3063](https://github.com/OpenMDAO/OpenMDAO/pull/3063)
- Fixed a bug where non-scalar scalers and adders caused exceptions due to any/all ambiguity in Driver. [#3084](https://github.com/OpenMDAO/OpenMDAO/pull/3084)

## Miscellaneous
- Changed memleak test to be skipped if coverage is running. [#3055](https://github.com/OpenMDAO/OpenMDAO/pull/3055)
- Cleaned up warnings and exit codes in GitHub workflows. [#3071](https://github.com/OpenMDAO/OpenMDAO/pull/3071)
- Added a workflow that will transition a POEM to integrated when a PR is merged. [#3079](https://github.com/OpenMDAO/OpenMDAO/pull/3079)
- Changed the update_poem workflow to use a Python script. [#3082](https://github.com/OpenMDAO/OpenMDAO/pull/3082)

***********************************
# Release Notes for OpenMDAO 3.29.0

October 20, 2023

Key improvements in this release include the implementation of POEM 092, which allows users to define
a pre-processor function for options. This can be used to facilitate processing of options, such as
handling unit conversions.

POEM 091 forces a component to use _either_ jacobian-based partials or the matrix-free API. Using both
is no longer allowed.

Finally, POEM 038 is implemented which currently raises a deprecation error if a user
declares a partial whose value is exactly zero. In the future this will be an error,
since the "correct" behavior is to not declare such partials at all.

The coloring report has been reimplemented in bokeh and is more interactive. Users with problems
whose systems exhibit significant sparsity may find this useful.

Key bug fixes include a fix for a problem where Submodel components weren't working properly in complex-step mode.
Also, the relatively new `add_residual` feature wasn't able to be called during configure. This has been fixed.

## New Deprecations

- Declaring partials with values equal to exactly zero will now result in a deprecation warning, and in the future will result in an error. [#3050](https://github.com/OpenMDAO/OpenMDAO/pull/3050)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Updated the coloring report to use bokeh for visualization. [#3013](https://github.com/OpenMDAO/OpenMDAO/pull/3013)
- Implemented POEM 092: Allow users to define a preprocessor function for option sets. [#3040](https://github.com/OpenMDAO/OpenMDAO/pull/3040)
- Added a warning when an excludes or includes recording option has no matches [#3039](https://github.com/OpenMDAO/OpenMDAO/pull/3039)
- Added the option to not include values in the N2 diagram [#3022](https://github.com/OpenMDAO/OpenMDAO/pull/3022)
- Implemented POEM 038: `declare_partials` now warns if val == 0. [#3050](https://github.com/OpenMDAO/OpenMDAO/pull/3050)
- Implemented POEM 091: Each Component must now be either matrix free or jacobian based. [#3020](https://github.com/OpenMDAO/OpenMDAO/pull/3020)

## Bug Fixes

- Fixed a bug where the SubModel was never set to complex step mode. [#3042](https://github.com/OpenMDAO/OpenMDAO/pull/3042)
- Fixed issue that was preventing `add_residual` from being called during configure. [#3031](https://github.com/OpenMDAO/OpenMDAO/pull/3031)
- Fixed the `openmdao n2` command to work properly with subproblems [#3029](https://github.com/OpenMDAO/OpenMDAO/pull/3029)
- Fixed an issue where the desvars and responses are sorted in a different order if the number of procs is less than the number of subsystems in a parallel group. [#3028](https://github.com/OpenMDAO/OpenMDAO/pull/3028)
- Fixed doc error describing 'openmdao timing' [#3015](https://github.com/OpenMDAO/OpenMDAO/pull/3015)
- Fixed an uncaught TypeError in the Dymos Linkage report [#3011](https://github.com/OpenMDAO/OpenMDAO/pull/3011)

## Miscellaneous

- Updated baseline dependency versions for Windows testing [#3051](https://github.com/OpenMDAO/OpenMDAO/pull/3051)
- Updated 'latest' workflow for Python 3.12 compatibility [#3044](https://github.com/OpenMDAO/OpenMDAO/pull/3044)
- Fixed a broken link in the documentation [#3036](https://github.com/OpenMDAO/OpenMDAO/pull/3036)
- Cleaned up some deprecations in the OpenMDAO code base [#3035](https://github.com/OpenMDAO/OpenMDAO/pull/3035)
- Changed bug report template so that entire example section isn't rendered as python. [#3021](https://github.com/OpenMDAO/OpenMDAO/pull/3021)

***********************************
# Release Notes for OpenMDAO 3.28.0

August 30, 2023

This release adds an improvement to dynamic shaping of inputs and outputs that
allows the user to specify a function which computes shapes based on the shapes of other inputs and outputs.

It also adds an auto_order option to Group which will automatically sort the components not
involved in cycles to eliminate unnecessary feedback.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Raise exception when calling add_input on an IndepVarComp [#2966](https://github.com/OpenMDAO/OpenMDAO/pull/2966)
- Added argument to show_options_table to allow the attribute name of the options table to be passed. [#2970](https://github.com/OpenMDAO/OpenMDAO/pull/2970)
- Changed the 'hist_file' and 'hotstart_file' attributes on pyOptSparseDriver to options [#2989](https://github.com/OpenMDAO/OpenMDAO/pull/2989)
- Added a relevance check for constraints to the `run_driver` function [#2997](https://github.com/OpenMDAO/OpenMDAO/pull/2997)
- Implemented POEM 87: Expand Functionality of Dynamic Shaping [#3000](https://github.com/OpenMDAO/OpenMDAO/pull/3000)
- Disabled guess_nonlinear when the solver option restart_from_successful is activated [#3003](https://github.com/OpenMDAO/OpenMDAO/pull/3003)
- Implemented POEM 090: Added 'auto_order' option to Group. [#2963](https://github.com/OpenMDAO/OpenMDAO/pull/2963)
- Implemented POEM 088: Enabled custom load_case methods for System. [#2937](https://github.com/OpenMDAO/OpenMDAO/pull/2937)

## Bug Fixes

- Added check for valid 'return_format' argument to list_inputs/list_outputs [#2965](https://github.com/OpenMDAO/OpenMDAO/pull/2965)
- Fixed regression introduced in pre_opt_post PR [#2973](https://github.com/OpenMDAO/OpenMDAO/pull/2973)
- Fixed issue where show_options_table failed when given an OptionsDictionary [#2982](https://github.com/OpenMDAO/OpenMDAO/pull/2982)
- MPI fixes for Aviary issues [#2983](https://github.com/OpenMDAO/OpenMDAO/pull/2983)
- Parallel derivatives bug was caused by treating AutoIVC vars as distributed when connected to remote vars [#2998](https://github.com/OpenMDAO/OpenMDAO/pull/2998)
- Some SubmodelComp MPI fixes for Aviary plus a few misc. fixes [#2999](https://github.com/OpenMDAO/OpenMDAO/pull/2999)

## Miscellaneous

- Updated some GUI tests to be skipped if playwright is not installed [#2959](https://github.com/OpenMDAO/OpenMDAO/pull/2959)
- Updated Note for doc pages that require MPI and may not work with Colab/Binder [#2975](https://github.com/OpenMDAO/OpenMDAO/pull/2975)
- Added "how we do testing" document to the developer docs. [#2977](https://github.com/OpenMDAO/OpenMDAO/pull/2977)
- Added information about installing MPI/PETSc to the "Getting Started" doc [#2979](https://github.com/OpenMDAO/OpenMDAO/pull/2979)
- Updated documentation to highlight case where matrix-free derivatives are required [#2981](https://github.com/OpenMDAO/OpenMDAO/pull/2981)
- Improved relevance graph [#2984](https://github.com/OpenMDAO/OpenMDAO/pull/2984)
- Updated support for `jax` to require Python 3.8 and jax>=0.4.0 [#2991](https://github.com/OpenMDAO/OpenMDAO/pull/2991)
- Updated logic in the documentation upload utility to handle valid version tags. [#2994](https://github.com/OpenMDAO/OpenMDAO/pull/2994)

***********************************
# Release Notes for OpenMDAO 3.27.0

June 26, 2023

The release of OpenMDAO 3.27.0 implements several new features implemented based on proposals
submitted as [POEMS](https://github.com/OpenMDAO/POEMs).
Highlights of newly implemented features are:

### POEM_077: Derivative checks with multiple step sizes.

The user may now specify the step as a sequence of step sizes to test the impact of step size on finite difference accuracy.

### POEM_081: Submodel component.

SubmodelComp provides a way to evaluate an OpenMDAO Problem within a Component. When using a SubmodelComp, the subproblem
exposes only a limited number of inputs and outputs of the underlying model to the parent system. This may be beneficial
from a performance standpoint when there are many inputs and outputs of the internal model that aren’t needed in the top-level model.

### POEM_084: OpenMDAO jax subpackage.

In an effort to remove the need for users to find analytic derivatives for their components, we initially
started down the path of providing common mathematical operations and their derivatives. It soon
became apparent that leveraging automatic differentiation was the way to go. We've added the
OpenMDAO jax subpackage which adds a few functions built on top of jax's already extensive `jax.numpy`
subpackage and added examples of how to use jax for automatic differentiation of partials. This will
allow users to compose more complex component compute methods without breaking them up for the sake
of easier differentiation. Going forward, we're going to advocate jax more and more as a way
to reduce the time required to develop working models.

### POEM_085: View connections can now save to CSV format.

Users found applying a diff to CSV representations of connections to be a useful way of determining differences between two models.
This POEM allows view_connections to output a CSV file instead of HTML.

### POEM_086: Model options

Users have requested an easier way to set options recursively on deep models, and model options are designed to satisfy this need.
`Problem.model_options` is now a dictionary keyed by a string. If the path of a given system in the model is a glob-match of the key, then it looks at the
corresponding option/value pairs in the model_options dictionary and attempts to set the value of any options that exist for that System.
This is a generic implementation and by using a standard dictionary, users may specify this common options in their run script or use various serialization formats as configuration files for their particular model.

### POEM_089: The automatic grouping of systems into "pre", "opt", and "post" sets.

When the user sets the Problem option `'group_by_pre_opt_post'`, OpenMDAO will attempt to determine how components
impact outputs needed for optimization.
If components are not dependent upon the design variables they will be grouped into the "pre" set which is evaluated once prior to the optimization iteration.
If components are functions of the design variables of the optimization, they are grouped into the "opt" set which is evaluated during each iteration of the driver.
Components that are identified as "post-processing" components that only need to be run after the optimization is complete are grouped into the "post" set.

This grouping can significantly speed up optimization in some cases by eliminated unnecessary computation.
It is currently turned off by default. Users will need to set the Problem option `'group_by_pre_opt_post'` to test this behavior.
If a user desires to have a Component's compute always run during optimziation iterations, they can set the new component option `'always_opt'` to force it to be a member of the "opt" set.
Note that using this may add other components to the opt set depending on the flow of data in the model.

## New Deprecations

- None

## Backwards Incompatible API Changes

- Changed the default value of the 'prom_name' argument on the list_inputs/list_outputs functions to True [#2900](https://github.com/OpenMDAO/OpenMDAO/pull/2900)
- Removed deprecated 'value' argument from Problem.set_val() [#2892](https://github.com/OpenMDAO/OpenMDAO/pull/2892)

## Backwards Incompatible Non-API Changes

- None

## New Features

- POEM 089: Added 'group_by_pre_opt_post' option to Problem. [#2942](https://github.com/OpenMDAO/OpenMDAO/pull/2942)
- POEM 081: Implement Submodel Component [#2817](https://github.com/OpenMDAO/OpenMDAO/pull/2817)
- Documented use of JAX for the Sellar model [#2933](https://github.com/OpenMDAO/OpenMDAO/pull/2933)
- POEM_086 Implementation: model_options [#2931](https://github.com/OpenMDAO/OpenMDAO/pull/2931)
- Implemented POEM_077: Derivative checks with multiple step sizes. [#2927](https://github.com/OpenMDAO/OpenMDAO/pull/2927)
- Implemented POEM_085: Added capability for view_connections to export csv instead of html. [#2925](https://github.com/OpenMDAO/OpenMDAO/pull/2925)
- Added variable  description to the information popup when hovering over a variable in the N2 viewer. [#2920](https://github.com/OpenMDAO/OpenMDAO/pull/2920)
- Added 'path' argument to the N2 function [#2918](https://github.com/OpenMDAO/OpenMDAO/pull/2918)
- Implemented POEM_084: Added openmdao.jax subpackage [#2913](https://github.com/OpenMDAO/OpenMDAO/pull/2913)
- Made `list_indep_vars` return only one var per source [#2906](https://github.com/OpenMDAO/OpenMDAO/pull/2906)
- Updated `set_input_defaults` method to ensure compatibility between 'val' and 'src_shape' arguments [#2904](https://github.com/OpenMDAO/OpenMDAO/pull/2904)
- Changed the default value of the 'prom_name' argument on the list_inputs/list_outputs functions to True [#2900](https://github.com/OpenMDAO/OpenMDAO/pull/2900)
- Removed promotion warning if either old or new is '*'. [#2889](https://github.com/OpenMDAO/OpenMDAO/pull/2889)

## Bug Fixes

- Fixed bug where multi-level promotion aliasing could result in an unrecognized connection. [#2897](https://github.com/OpenMDAO/OpenMDAO/pull/2897)
- Fixed issue where `list_indep_vars` would sometimes return duplicates. [#2902](https://github.com/OpenMDAO/OpenMDAO/pull/2902)
- Fixed issue with promotion in config when the promoted parent group is more than one level below the current group. [#2916](https://github.com/OpenMDAO/OpenMDAO/pull/2916)
- Fixed several failing tests where an exception was raised from pyOptSparseDriver _gradfunc and _objfunc [#2922](https://github.com/OpenMDAO/OpenMDAO/pull/2922)
- Fixed interplay between scaling report and ScipyOptimizeDriver that can result in an exception. [#2935](https://github.com/OpenMDAO/OpenMDAO/pull/2935)
- Fixed view_connections to show the viewer even in cases where setup errors occur [#2940](https://github.com/OpenMDAO/OpenMDAO/pull/2940)
- Fixed bug in n2 causing load failure if a Broyden solver is in the model. [#2890](https://github.com/OpenMDAO/OpenMDAO/pull/2890)
- Fixed a hang in check_totals under MPI [#2888](https://github.com/OpenMDAO/OpenMDAO/pull/2888)
- Fixed bug in 'list_pre_post' command [#2951](https://github.com/OpenMDAO/OpenMDAO/pull/2951)

## Miscellaneous

- Resolved a Numpy 1.25 deprecation by replacing occurrences of 'product' with 'prod' [#2947](https://github.com/OpenMDAO/OpenMDAO/pull/2947)
- Updated documentation of guess_nonlinear method to use run_apply_nonlinear. [#2899](https://github.com/OpenMDAO/OpenMDAO/pull/2899)
- Cleaned up internal handling of response names/aliases/source_names. [#2917](https://github.com/OpenMDAO/OpenMDAO/pull/2917)
- Updated `Latest` workflow; fixed some tests and docs [#2941](https://github.com/OpenMDAO/OpenMDAO/pull/2941)
- Added -W flag to doc build in test workflow [#2943](https://github.com/OpenMDAO/OpenMDAO/pull/2943)
- Removed code from MultiFiCoKriging docstring and added it as a test [#2944](https://github.com/OpenMDAO/OpenMDAO/pull/2944)
- Moved various System methods to Group since Problem.model must now be a Group. [#2896](https://github.com/OpenMDAO/OpenMDAO/pull/2896)
- Removed deprecated value argument from Problem.set_val() [#2892](https://github.com/OpenMDAO/OpenMDAO/pull/2892)

***********************************
# Release Notes for OpenMDAO 3.26.0

April 14, 2023

The release of OpenMDAO 3.26.0 primarily removes a lengthy list of long-standing deprecations that we will no longer
be carrying forward. There's a reasonable chance that this release will break existing models, so find any deprecation
warnings that may exist in your current case and address them. Highlights among these are
- The ability to use a component as a problem's model is removed (OpenMDAO expects a Group so that an AutoIVC component can be added)
- `assert_rel_error` removed in favor of `assert_near_equal`
- OpenMDAO now expects the keyword `val` rather than `value` in many functions and methods.
- Deprecated names for some interpolants (Akima1D and trilinear) are no longer supported.
- src_indices may no longer be used as an argument to add_input (use it during connect or promotes instead).

A few POEM's have been implemented. POEM 078 changes system methods `list_inputs` and `list_outputs` to now support
keyword arguments `is_indep_var` and `is_design_var` to help users filter inputs.
POEM 082 adds a similar method, `Problem.get_indep_vars` which will allow the user to find all variables in the problem
that are provided by IndepVarComps (or systems that mimic them).

OptionsDictionary now supports a `set` method to allow users to set multiple options in a single line.


## New Deprecations

- None

## Backwards Incompatible API Changes

- Changed DOEDriver to record unscaled derivatives [#2811](https://github.com/OpenMDAO/OpenMDAO/pull/2811)
- Removed deprecation that allowed use of `value` in place of `val` [#2835](https://github.com/OpenMDAO/OpenMDAO/pull/2835)
- Removed deprecated simple_warning() function [#2837](https://github.com/OpenMDAO/OpenMDAO/pull/2837)
- Removed deprecated DemuxComp [#2841](https://github.com/OpenMDAO/OpenMDAO/pull/2841)
- Removed deprecated 'factorial' support in ExecComp [#2842](https://github.com/OpenMDAO/OpenMDAO/pull/2842)
- Changed step_calc 'rel' to act the same as 'rel_avg' and removed deprecation [#2846](https://github.com/OpenMDAO/OpenMDAO/pull/2846)
- Removed deprecated OPENMDAO_REQUIRE_MPI check [#2848](https://github.com/OpenMDAO/OpenMDAO/pull/2848)
- Removed deprecated assert_rel_error() function [#2849](https://github.com/OpenMDAO/OpenMDAO/pull/2849)
- Removed deprecated get_conversion() utility function [#2850](https://github.com/OpenMDAO/OpenMDAO/pull/2850)
- Removed deprecated CaseReader attributes [#2851](https://github.com/OpenMDAO/OpenMDAO/pull/2851)
- Removed deprecated `indep_var` tag [#2854](https://github.com/OpenMDAO/OpenMDAO/pull/2854)
- Removed deprecated names for Akima1D and trilinear interpolants [#2855](https://github.com/OpenMDAO/OpenMDAO/pull/2855)
- Removed deprecated ability to specify src_indices as an argument to add_input() [#2864](https://github.com/OpenMDAO/OpenMDAO/pull/2864)
- Removed ability to use a Component as Problem.model [#2869](https://github.com/OpenMDAO/OpenMDAO/pull/2869)

## Backwards Incompatible Non-API Changes

- None

## New Features

- POEM 78: Add is_indep_var and is_design_var filters to list_inputs/list_outputs [#2813](https://github.com/OpenMDAO/OpenMDAO/pull/2813)
- During CS derivatives check, display Jcs instead of Jfd to let the user know the method used. [#2812](https://github.com/OpenMDAO/OpenMDAO/pull/2812)
- Added ability to show/hide the promotion tree for each promoted input/output in the connection viewer [#2826](https://github.com/OpenMDAO/OpenMDAO/pull/2826)
- Added capability to `list_problem_vars` to return problem var data and suppress `out_stream` [#2834](https://github.com/OpenMDAO/OpenMDAO/pull/2834)
- Refactored how complex-step was performed around a Newton solver to address an accuracy problem. [#2839](https://github.com/OpenMDAO/OpenMDAO/pull/2839)
- Changed 'class' member of model data tree to be the full class path. [#2861](https://github.com/OpenMDAO/OpenMDAO/pull/2861)
- POEM 082: Implemented a way of getting all independent variables from a Problem (get_indep_vars). [#2871](https://github.com/OpenMDAO/OpenMDAO/pull/2871)
- OptionsDictionary update: Added context manager for temporary options values and a set method for setting multiple values at once. [#2865](https://github.com/OpenMDAO/OpenMDAO/pull/2865)

## Bug Fixes

- Got rid of KeyError so that a better, previously collected error could be displayed. [#2797](https://github.com/OpenMDAO/OpenMDAO/pull/2797)
- Fixed N2 cycle arrows for very large models [#2799](https://github.com/OpenMDAO/OpenMDAO/pull/2799)
- Fixed a bug in the optimization report when an output had aliased constraints and a regular constraint. [#2801](https://github.com/OpenMDAO/OpenMDAO/pull/2801)
- Removed broken checking for dynamic overrides of matrix free methods [#2802](https://github.com/OpenMDAO/OpenMDAO/pull/2802)
- Fixed bug to display derivative method in _assemble_derivative_data() [#2803](https://github.com/OpenMDAO/OpenMDAO/pull/2803)
- Prevented copy/deepcopy from making a copy of _ReprClass objects [#2810](https://github.com/OpenMDAO/OpenMDAO/pull/2810)
- Fixed bug when encountering invalid file handles in use_proc_files() [#2825](https://github.com/OpenMDAO/OpenMDAO/pull/2825)
- Fixed MPI bug when total jacobian is singular and model has dist vars [#2828](https://github.com/OpenMDAO/OpenMDAO/pull/2828)
- Fixed an exception when non-uniformly distributed arrays appeared in an inputs report [#2832](https://github.com/OpenMDAO/OpenMDAO/pull/2832)
- Fixed Out of Bounds Error in Serial Derivative Consistency Check [#2838](https://github.com/OpenMDAO/OpenMDAO/pull/2838)
- Fixed a bug in MetaModelUnStructuredComp where the derivatives were wrong when vec_size > 1 and using complex step. [#2860](https://github.com/OpenMDAO/OpenMDAO/pull/2860)

## Miscellaneous

- Removed broken caching scheme for initial values [#2792](https://github.com/OpenMDAO/OpenMDAO/pull/2792)
- Handle matplotlib cm deprecation in recent versions of matplotlib [#2800](https://github.com/OpenMDAO/OpenMDAO/pull/2800)
- Added conditional to check os.environ to determine use of `use_tempdirs` [#2805](https://github.com/OpenMDAO/OpenMDAO/pull/2805)
- Added GitHub workflow to test with latest/pre-release dependencies [#2806](https://github.com/OpenMDAO/OpenMDAO/pull/2806)
- Updated doc build to work with jupyter-book==0.14 [#2831](https://github.com/OpenMDAO/OpenMDAO/pull/2831)
- Addressed two new potential vulnerabilities as reported by bandit [#2844](https://github.com/OpenMDAO/OpenMDAO/pull/2844)
- Updated GitHub workflow to install openssl=3.0 for uploading the docs [#2853](https://github.com/OpenMDAO/OpenMDAO/pull/2853)
- Changed the behavior of the flags and environment variables that are used to remove core openmdao components from "check_partials". [#2860](https://github.com/OpenMDAO/OpenMDAO/pull/2860)
- Updated ExplicitFuncComp Docs to demonstrate `compute_partials` capability [#2866](https://github.com/OpenMDAO/OpenMDAO/pull/2866)
- Show warning about list_inputs values situationally [#2862](https://github.com/OpenMDAO/OpenMDAO/pull/2862)
- Made some minor updates to README.md [#2867](https://github.com/OpenMDAO/OpenMDAO/pull/2867)
- Remove note that invalid_desvar_behavior will change to "raise". [#2870](https://github.com/OpenMDAO/OpenMDAO/pull/2870)
- Removed dead code that handled a non-Group model. [#2875](https://github.com/OpenMDAO/OpenMDAO/pull/2875)
- Some cleanup of deprecations [#2877](https://github.com/OpenMDAO/OpenMDAO/pull/2877)
- Updated PETSc install in audit workflow. [#2879](https://github.com/OpenMDAO/OpenMDAO/pull/2879)


***********************************
# Release Notes for OpenMDAO 3.25.0

January 27, 2023

OpenMDAO 3.25.0 includes only one change, which is the convention OpenMDAO uses when transferring data between distributed and non-distributed variables. The underlying principle is that serial variables and their derivatives must have consistent values across all ranks where those variables exist.

This is a backwards incompatible change that could break some matrix-free components with a mix of distributed and non-distributed variables.  Users developing components involving distributed inputs should consult [POEM 075](https://github.com/OpenMDAO/POEMs/blob/master/POEM_075.md).

## New Deprecations

- None

## Backwards Incompatible API Changes

- **POEM 75** implementation: changes the convention OpenMDAO uses when transferring data between distributed and non-distributed variables. [#2751](https://github.com/OpenMDAO/OpenMDAO/pull/2751)

## Backwards Incompatible Non-API Changes

- None

## New Features

- None

## Bug Fixes

- None

## Miscellaneous

- None


***********************************
# Release Notes for OpenMDAO 3.24.0

January 25, 2023

OpenMDAO 3.24.0 serves as a transitional release that marks a change in the way distributed I/O is handled.
Moving forward from 3.25.0 onward, users developing components involving distributed inputs should consult
[POEM 075](https://github.com/OpenMDAO/POEMs/blob/master/POEM_075.md), as OpenMDAO is changing this convention
and the switch will not be backwards compatible.

For the N2 diagram, we've added information about connections between systems when a connection node is highlighted in
NodeInfo mode.

## New Deprecations

- **POEM 75** implementation: Problems involving systems with distributed inputs will raise a deprecation regarding upcoming changes to their behavior. [#2784](https://github.com/OpenMDAO/OpenMDAO/pull/2784)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- N2: Connections displayed during mouseover of a connection node when in NodeInfo mode [#2778](https://github.com/OpenMDAO/OpenMDAO/pull/2778)
- Added set_val as a method of System. [#2785](https://github.com/OpenMDAO/OpenMDAO/pull/2785)

## Bug Fixes

- Fixed a bug in the handling of design variable bounds conditions when using COBYLA. [#2770](https://github.com/OpenMDAO/OpenMDAO/pull/2770)
- Fixed a bug in System.get_io_metadata() that caused the `discrete` property to always be shown as `True`. [#2771](https://github.com/OpenMDAO/OpenMDAO/pull/2771)
- Fixed a bug that prevented `Problem.set_solver_print` from impacting output in multi-run scenarios [#2773](https://github.com/OpenMDAO/OpenMDAO/pull/2773)
- Fixed a bug in `set_output_solver_options`, `set_design_var_options`, and `set_constraint_options` that prevented them from working when given vector values. [#2782](https://github.com/OpenMDAO/OpenMDAO/pull/2782)

## Miscellaneous

- Fixed a bug in our docstring linting so that now we can detect class attributes that aren't created in __init__. [#2780](https://github.com/OpenMDAO/OpenMDAO/pull/2780)


***********************************
# Release Notes for OpenMDAO 3.23.0

January 10, 2023

OpenMDAO 3.23.0 fixes a few bugs and and provides functionality with numpy 1.24, which removed several previously deprecated features.

POEM 79 is implemented. This will cause a warning to be issued if the initial value of a design variable is outside of the bounds it was given.
Previously, this behavior was handled differently by different optimizers, with `IPOPT` clipping the values to lay within the bounds, while other optimizers just silently proceeded starting from an invalid design point.
More often than not, setting design variables to invalid values is an oversight by the user and so they will receive a warning in the current release if such a condition is found.
This warning will be changed to an exception in OpenMDAO 3.25, but the user will continue to have the ability to choose whether OpenMDAO warns, raises, or ignores the condition.

We've also addressed several bugs that were found by users, so please continue to submit those issues.

## New Deprecations

- **POEM 79** implementation: Warning issued for design variables whose initial value exceeds their bounds. This will become an exception in OpenMDAO 3.25. [#2747](https://github.com/OpenMDAO/OpenMDAO/pull/2747)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- **POEM 79** implementation: Warning issued for design variables whose initial value exceeds their bounds. This will become an exception in OpenMDAO 3.25. [#2747](https://github.com/OpenMDAO/OpenMDAO/pull/2747)
- Updates for numpy 1.24 removed features. [#2738](https://github.com/OpenMDAO/OpenMDAO/pull/2738)

## Bug Fixes

- Fixed a bug with units check when design variable is specified in a Component. [#2742](https://github.com/OpenMDAO/OpenMDAO/pull/2742)
- Fixed a bug regarding size 0 arrays in inputs report. [#2743](https://github.com/OpenMDAO/OpenMDAO/pull/2743)
- Fixed an errant warning when regarding non-existent report hooks. [#2744](https://github.com/OpenMDAO/OpenMDAO/pull/2744)
- The optimization report should now correctly compute the min/max value for discrete desvars. [#2746](https://github.com/OpenMDAO/OpenMDAO/pull/2746)

## Miscellaneous

- Added skipUnless to a couple distributed recording tests that need pyDOE2 [#2733](https://github.com/OpenMDAO/OpenMDAO/pull/2733)
- Temporarily ignored GitPython vulnerability in audit [#2734](https://github.com/OpenMDAO/OpenMDAO/pull/2734)

***********************************
# Release Notes for OpenMDAO 3.22.0

December 14, 2022

OpenMDAO 3.22.0 contains a variety of new user-facing capabilities and bug fixes.
Here are some of the highlights:

We've removed our dependency on the tabulate package.
The dependencies on pyDOE2 and pyparsing are no longer required unless the user
attempts to use an OpenMDAO feature that requires them. In this case, that means
the DOEDriver or the external code file-wrapping capabilities, respectively.

OpenMDAO will now raise an exception if a single solver instance is attached to multiple systems.

We've implemented several [POEMs](https://github.com/OpenMDAO/POEMs) in this release.
POEM 74 is implemented, and OpenMDAO will suggest closely-matching connection targets if you happen to misspell it during the `connect` call.
POEM 70 adds a new _inputs report_ (`inputs.html`) that allows the user to quickly view the available inputs in a model, see which are ultimately connected to IndepVarComps, and to see which are design variables controlled by the Driver.
POEM 69 allows users to provide more clear names for the residuals associated with implicit outputs, rather than assigning them the same name.
Users were sometimes confused that the existing implementation seemed to associate some residuals specifically with some outputs, when in reality it often just matters that a solver be given `N` implicit outputs and `N` corresponding residuals.

## New Deprecations

- Setting `prob.model` to a component is now deprecated, as the technical burden of supporting this corner case has outweighed its usefulness. The `model` assigned to a Problem should now always be a Group.

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- **POEM 70** implementation: Added the inputs report, and a generate_table function to eliminate dependency on the tabulate package. [#2655](https://github.com/OpenMDAO/OpenMDAO/pull/2655)
- Added a command line test for the scaling report. [#2657](https://github.com/OpenMDAO/OpenMDAO/pull/2657)
- Changed ImplicitComponent.apply_nonlinear() to raise NotImplementedError [#2664](https://github.com/OpenMDAO/OpenMDAO/pull/2664)
- Changed check_partials to skip components with no outputs or no inputs [#2667](https://github.com/OpenMDAO/OpenMDAO/pull/2667)
- OpenMDAO will now consider relevance information when running _linearize. As a result of this change, a component with finite differenced or complex stepped partials will not compute them for inputs that do not contribute to the model relevancy (as measured from the model's objectives and constraints to the design variables.) [#2675](https://github.com/OpenMDAO/OpenMDAO/pull/2675)
- **POEM 74** implementation: Suggest variables for failed connection [#2681](https://github.com/OpenMDAO/OpenMDAO/pull/2681)
- Made pyDOE2 an optional dependency. [#2689](https://github.com/OpenMDAO/OpenMDAO/pull/2689)
- Added support for constraint alias in the case reader. [#2698](https://github.com/OpenMDAO/OpenMDAO/pull/2698)
- **POEM 69** implementation: Allow residual names to be different from the corresponding implicit output names. [#2709](https://github.com/OpenMDAO/OpenMDAO/pull/2709)
- Changed default for Driver supports['optimization'] to False [#2715](https://github.com/OpenMDAO/OpenMDAO/pull/2715)
- Deprecated Component as a model, handle gracefully. [#2716](https://github.com/OpenMDAO/OpenMDAO/pull/2716)
- Added pyoptsparse to windows build on GitHub Actions. [#2718](https://github.com/OpenMDAO/OpenMDAO/pull/2718)
- Removed pyparsing as an explicit OpenMDAO dependency. [#2723](https://github.com/OpenMDAO/OpenMDAO/pull/2723)
- OpenMDAO will now raise an exception if a solver is assigned to more than one System [#2724](https://github.com/OpenMDAO/OpenMDAO/pull/2724)
- Cached setup errors so they can be raised at one time. [#2726](https://github.com/OpenMDAO/OpenMDAO/pull/2726)

## Bug Fixes

- Added `indep_var` tag to work with inputs report for backward compatibility. [#2683](https://github.com/OpenMDAO/OpenMDAO/pull/2683)
- Fixed an issue with embedded newlines in tables and added some '*grid' formats. [#2679](https://github.com/OpenMDAO/OpenMDAO/pull/2679)
- Fixed doc for linking [#2680](https://github.com/OpenMDAO/OpenMDAO/pull/2680)
- Fixed an issue with hang in guess_nonlinear in ParallelGroup [#2671](https://github.com/OpenMDAO/OpenMDAO/pull/2671)
- Fixed various numpy deprecation warnings. [#2708](https://github.com/OpenMDAO/OpenMDAO/pull/2708)

## Miscellaneous

- Moved filterwarnings into catch_warnings context. [#2677](https://github.com/OpenMDAO/OpenMDAO/pull/2677)
- Dropped required Python version back to 3.7. [#2662](https://github.com/OpenMDAO/OpenMDAO/pull/2662)
- Changed map test to use weighted interpolant. [#2658](https://github.com/OpenMDAO/OpenMDAO/pull/2658)
- Incremented version in issue template. [#2661](https://github.com/OpenMDAO/OpenMDAO/pull/2661)
- Added document describing how to contribute to OpenMDAO via issues, POEMS and pull requests. [#2663](https://github.com/OpenMDAO/OpenMDAO/pull/2663)
- Added "Debugging your Optimizations" document. [#2672](https://github.com/OpenMDAO/OpenMDAO/pull/2672)
- Updated CI to use conda vs mamba due to Python 3.11 release [#2687](https://github.com/OpenMDAO/OpenMDAO/pull/2687)
- Updated GitHub workflow to work properly with Python 3.11 [#2699](https://github.com/OpenMDAO/OpenMDAO/pull/2699)
- Separated vulnerabilities check from the CI build process [#2703](https://github.com/OpenMDAO/OpenMDAO/pull/2703)
- Updated GitHub test workflow [#2704](https://github.com/OpenMDAO/OpenMDAO/pull/2704)
- Updated version of JAX used in GitHub workflow [#2705](https://github.com/OpenMDAO/OpenMDAO/pull/2705)
- Removed audit step from Windows job in GitHub workflow [#2707](https://github.com/OpenMDAO/OpenMDAO/pull/2707)
- Fixed description of ExternalCodeComp 'command' option. [#2719](https://github.com/OpenMDAO/OpenMDAO/pull/2719)


***********************************
# Release Notes for OpenMDAO 3.21.0

September 28, 2022

OpenMDAO 3.21.0 implements several bug fixes and a few new capabilities. DOEDriver can now compute and record
derivatives, which can be useful for testing. AnalysisError will now correctly feed back to IPOPT when using
pyoptsparse. This feature previously worked only with SNOPT. The behavior with other optimizers varies as not all
are capable of dealing with failed analyses. Finally, `assert_no_approx_partials`, from `openmdao.utils.assert_utils`,
can now be used to separately test models and their children for the presence of partials approximated with
complex-step, finite-difference, or both.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added --dependency_versions option to command line interface to show versions of OpenMDAO dependencies. [#2628](https://github.com/OpenMDAO/OpenMDAO/pull/2628)
- Handle AnalysisError within pyoptsparse_driver using optimizers other than SNOPT. [#2646](https://github.com/OpenMDAO/OpenMDAO/pull/2646)
- **POEM_073**: Allow DOEDriver to record derivatives to allow user to check derivatives across model. [#2648](https://github.com/OpenMDAO/OpenMDAO/pull/2648)
- Added optional arguments `method` and `excludes` to `assert_no_approx_partials` [#2652](https://github.com/OpenMDAO/OpenMDAO/pull/2652)

## Bug Fixes

- Accounted for y-intercept on bounds in linear constraints given to pyoptsparse. [#2605](https://github.com/OpenMDAO/OpenMDAO/pull/2605)
- Fixed bug where models with discrete connections were reconfigured between setup calls. [#2610](https://github.com/OpenMDAO/OpenMDAO/pull/2610)
- Added a better error message when DirectSolver fails and broadened conditions to check for rank deficiency. [#2614](https://github.com/OpenMDAO/OpenMDAO/pull/2614)
- Sorted information for N2 generation to ensure consistency in created diagrams and fixed an error when drawing cycle arrows. [#2616](https://github.com/OpenMDAO/OpenMDAO/pull/2616)
- Fixed file save dialogs for the N2 diagram. [#2619](https://github.com/OpenMDAO/OpenMDAO/pull/2619)
- Fixed a bug in check_totals when an aliased constraint is defined in a child system. [#2621](https://github.com/OpenMDAO/OpenMDAO/pull/2621)
- Fixed the error message to be more helpful when a user calls `Problem.list_problem_vars()` before `final_setup`. [#2624](https://github.com/OpenMDAO/OpenMDAO/pull/2624)
- Removed deprecation warnings under python 3.10 when entry points are used. [#2625](https://github.com/OpenMDAO/OpenMDAO/pull/2625)
- Fixed failure in load_case when variable is distributed. [#2627](https://github.com/OpenMDAO/OpenMDAO/pull/2627)
- Updated check for when coloring doesn't meet minimum improvement percentage to prevent errant messages. [#2630](https://github.com/OpenMDAO/OpenMDAO/pull/2630)
- Fixed to allow a shape mismatch in AutoIVC if all promoted inputs have different shapes but unambiguous storage orders. [#2632](https://github.com/OpenMDAO/OpenMDAO/pull/2632)
- Fixed a bug in `AddSubtractComp` when reusing an input defined in a previous equation. [#2636](https://github.com/OpenMDAO/OpenMDAO/pull/2636)
- Include myst_nb with optional [notebooks] dependencies to support Google Colab. [#2638](https://github.com/OpenMDAO/OpenMDAO/pull/2638)
- Fix for CaseViewer issue caused by matplotlib change. [#2640](https://github.com/OpenMDAO/OpenMDAO/pull/2640)
- Fix to allow "OPENMDAO_REPORTS=none" to disable reports, per the docs. [#2649](https://github.com/OpenMDAO/OpenMDAO/pull/2649)

## Miscellaneous

- Added `long_description_content_type` to setup.py for rendering on pypi. [#2604](https://github.com/OpenMDAO/OpenMDAO/pull/2604)
- Updated `Sellar` model used for testing and documentation.. [#2613](https://github.com/OpenMDAO/OpenMDAO/pull/2613)
- Added coverage improvements. [#2615](https://github.com/OpenMDAO/OpenMDAO/pull/2615)
- Due to issues with conda, switch github workflow to use mamba and pre-install some jupyter dependencies. [#2618](https://github.com/OpenMDAO/OpenMDAO/pull/2618)
- Added MacOS build to CI. [#2623](https://github.com/OpenMDAO/OpenMDAO/pull/2623)
- Replaced all calls to time.time() with time.perf_counter(). [#2643](https://github.com/OpenMDAO/OpenMDAO/pull/2643)
- Fixed some out-of-date documentation dealing with fixed-size interpolants. [#2644](https://github.com/OpenMDAO/OpenMDAO/pull/2644)

***********************************
# Release Notes for OpenMDAO 3.20.0

August 10, 2022

OpenMDAO 3.20.0 adds an optimization summary to our reports, adds a new "restart from last successful" capability to
solvers, adds the ability to only show incorrect totals in `check_totals`, and fixes several issues in the code and documentation.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added optimization summary report. [#2561](https://github.com/OpenMDAO/OpenMDAO/pull/2561)
- Added 'restart_from_successful' option to solvers to allow restarting from the last known good state. See [POEM 068](https://github.com/OpenMDAO/POEMs/blob/master/POEM_068.md) for more information. [#2590](https://github.com/OpenMDAO/OpenMDAO/pull/2590)
- Added 'show_only_incorrect' option to `Problem.check_totals`. [#2595](https://github.com/OpenMDAO/OpenMDAO/pull/2595)

## Bug Fixes

- Specified utf-8 encoding when reading certain files. [#2563](https://github.com/OpenMDAO/OpenMDAO/pull/2563)
- Added code to close coloring plot to prevent matplotlib warnings. [#2569](https://github.com/OpenMDAO/OpenMDAO/pull/2569)
- Fixed a bug in our petsc vector get_norm method. [#2572](https://github.com/OpenMDAO/OpenMDAO/pull/2572)
- Fixed some issues with reports dirs and the index page displayed by 'openmdao view_reports' [#2578](https://github.com/OpenMDAO/OpenMDAO/pull/2578)
- Fixed N2 diagram NL-solver toolbar button. [#2579](https://github.com/OpenMDAO/OpenMDAO/pull/2579)
- Changed to wipeFilters() in Diagram and ModelData classes [#2584](https://github.com/OpenMDAO/OpenMDAO/pull/2584)
- Fixed several minor N2 bugs [#2592](https://github.com/OpenMDAO/OpenMDAO/pull/2592)
- Fixed a hang in opt_report when using MPI. [#2596](https://github.com/OpenMDAO/OpenMDAO/pull/2596)

## Miscellaneous

- Updated setup.py to reflect requirement of Python >= 3.8 plus some changes to the readme. [#2560](https://github.com/OpenMDAO/OpenMDAO/pull/2560)
- Changed CI workflow to use mamba instead of conda due to conda issues. [#2565](https://github.com/OpenMDAO/OpenMDAO/pull/2565)
- Fixed link to citing in readme.md [#2567](https://github.com/OpenMDAO/OpenMDAO/pull/2567)
- Updated issue templates to use github forms and make submitting issues a bit easier. [#2576](https://github.com/OpenMDAO/OpenMDAO/pull/2576)
- Update GitHub workflow [#2582](https://github.com/OpenMDAO/OpenMDAO/pull/2582)
- Fixed pep issues from pycodestyle 2.9.0 [#2586](https://github.com/OpenMDAO/OpenMDAO/pull/2586)
- Fixed docs for NonlinearBlockJac [#2587](https://github.com/OpenMDAO/OpenMDAO/pull/2587)
- Cleaned up some documentation. [#2588](https://github.com/OpenMDAO/OpenMDAO/pull/2588)

***********************************
# Release Notes for OpenMDAO 3.19.0

June 29, 2022

OpenMDAO 3.19.0 removes some long-standing deprecations, continues the addition of faster interpolants, fixes a few bugs, and includes various code cleanup tasks.

## New Deprecations

- None

## Backwards Incompatible API Changes

- Various two-word OptionsDictionary entries, which cannot be provided as arguments because they are not valid python names, have been removed. A number of other existing deprecations have been removed. See [#2551](https://github.com/OpenMDAO/OpenMDAO/pull/2551)

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added 1D and 2D Lagrange2 and Lagrange3 methods [#2527](https://github.com/OpenMDAO/OpenMDAO/pull/2527)
- Added ability to let users specify constants in ExecComp expressions [#2547](https://github.com/OpenMDAO/OpenMDAO/pull/2547)
- Added various reporting system updates [#2548](https://github.com/OpenMDAO/OpenMDAO/pull/2548)
- Various deprecation changes [#2551](https://github.com/OpenMDAO/OpenMDAO/pull/2551)

## Bug Fixes

- Cleanup of test_scaling_report_mpi.py because importing TestScalingReport causes testflo to run both the non-mpi and the MPI versions of the TestCase when processing this file. [#2525](https://github.com/OpenMDAO/OpenMDAO/pull/2525)
- Fixed a bug in which reverse-mode derivatives were not computed correctly for models that contained both unit conversion and solver scaling. [#2526](https://github.com/OpenMDAO/OpenMDAO/pull/2526)
- Handle unavailable attributes in Case.list_outputs (allows discrete variables). [#2529](https://github.com/OpenMDAO/OpenMDAO/pull/2529)
- Update GA & DE drivers to handle INF_BOUND on constraints [#2533](https://github.com/OpenMDAO/OpenMDAO/pull/2533)
- Added exception when user attempts to add a solver to ExplicitComponent [#2538](https://github.com/OpenMDAO/OpenMDAO/pull/2538)
- Made minor fixes to generic model diagram code [#2549](https://github.com/OpenMDAO/OpenMDAO/pull/2549)
- Made dynamic sizing use info from group input defaults [#2550](https://github.com/OpenMDAO/OpenMDAO/pull/2550)
- Fixed a bug when pyoptsparse was used with coloring and scaling report [#2553](https://github.com/OpenMDAO/OpenMDAO/pull/2553)

## Miscellaneous

- Replace distutils.LooseVersion with packaging Version [#2532](https://github.com/OpenMDAO/OpenMDAO/pull/2532)
- Refactor of _apply_linear/_solve_linear and block linear solvers [#2534](https://github.com/OpenMDAO/OpenMDAO/pull/2534)
- Added pip-audit to github workflow [#2536](https://github.com/OpenMDAO/OpenMDAO/pull/2536)
- Updated dependency versions in the GitHub workflow [#2546](https://github.com/OpenMDAO/OpenMDAO/pull/2546)
- Updated Numpy and pyOptSparse versions in GitHub workflow [#2554](https://github.com/OpenMDAO/OpenMDAO/pull/2554)
- Remove use of deprecated 'asscalar' in unit test [#2556](https://github.com/OpenMDAO/OpenMDAO/pull/2556)

***********************************
# Release Notes for OpenMDAO 3.18.0

May 05, 2022

OpenMDAO 3.18.0 adds some enhanced MPI capability to OpenMDAO, and includes several bug fixes and internal cleanup.

The implementation of [POEM 065](https://github.com/OpenMDAO/POEMs/blob/master/POEM_065.md) allows users to specify
`proc_group` for subsystems in ParallelGroups. This enables the grouping of less computationally expensive subsystems onto
fewer processors to achieve better balancing.

We also recently discovered that `math.prod` in the standard Python library as of 3.8 is over an order of magnitude
faster than `numpy.prod` for reasonably small arrays. Since this function is frequently used to determine sizes given
the shape of a variable in OpenMDAO-related tools, we've updated the `shape_to_len` function to take advantage of it
and encourage users to use this implementation over `numpy.prod`.

The generalization of the N2 diagram also continues in this release, with a goal of allowing its use in other contexts.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Implemented [POEM 065](https://github.com/OpenMDAO/POEMs/blob/master/POEM_065.md), allowing user to specify `proc_group` and `proc_weight` for subsystems. [#2487](https://github.com/OpenMDAO/OpenMDAO/pull/2487)
- Allow pyoptsparse `opt_prob` to be printed before optimization with `print_opt_prob` option. [#2492](https://github.com/OpenMDAO/OpenMDAO/pull/2492)
- Updated `shape_to_len` and made it call `math.prod` if Python >= 3.8. [#2512](https://github.com/OpenMDAO/OpenMDAO/pull/2512)

## Bug Fixes

- Fixed a bug in ExecComp where the value was not saved as a Numpy array, causing issues with the N2 diagram. [#2482](https://github.com/OpenMDAO/OpenMDAO/pull/2482)
- Fixed formatting of options table in notebooks. [#2485](https://github.com/OpenMDAO/OpenMDAO/pull/2485)
- Fixed indexer.py such that sizes created using numpy.prod are always integers. [#2485](https://github.com/OpenMDAO/OpenMDAO/pull/2486)
- Fixed a few bugs related to discrete variables. [#2495](https://github.com/OpenMDAO/OpenMDAO/pull/2495)
- Aligned the population initialization of the SimpleGA and DifferentialEvolution drivers. [#2499](https://github.com/OpenMDAO/OpenMDAO/pull/2499)
- Fixed an issue where an exception was being raised when dynamic sizing was used with distributed arrays having a local size of zero. [#2503](https://github.com/OpenMDAO/OpenMDAO/pull/2503)
- Fixed an issue where reverse slicing for `src_indices` (`om.slicer[::-1]`) was not working. [#2505](https://github.com/OpenMDAO/OpenMDAO/pull/2505)
- Added a fix to handle more than just `ImportError` in pyOptSparseDriver. [#2508](https://github.com/OpenMDAO/OpenMDAO/pull/2508)
- Added a missing comma to test dependencies in setup.py. [#2513](https://github.com/OpenMDAO/OpenMDAO/pull/2513)
- Fixed infinite recursion when running `openmdao scaling` when coloring is active. [#2515](https://github.com/OpenMDAO/OpenMDAO/pull/2515)
- Added a fix for a bug where complex step around an implicit component containing a Newton solver would discard the imaginary part. [#2517](https://github.com/OpenMDAO/OpenMDAO/pull/2517)
- Fixed a bug in which calling run_model from within run_driver would cause the case_prefix to be lost. [#2520](https://github.com/OpenMDAO/OpenMDAO/pull/2520)

## Miscellaneous

- Added generalized versions of Diagram, Layout classes for the N2 and updated to D3 v7.3. [#2484](https://github.com/OpenMDAO/OpenMDAO/pull/2484)
- Moved MPI scaling report test to its own file to address CI issues. [#2489](https://github.com/OpenMDAO/OpenMDAO/pull/2489)
- Enable triggering of Dymos tests after a successful push to OpenMDAO. [#2490](https://github.com/OpenMDAO/OpenMDAO/pull/2490)
- Added generalized Style, Arrow, Window, Search, Toolbar, SymbolType and UserInterface classes for N2. [#2493](https://github.com/OpenMDAO/OpenMDAO/pull/2493)
- Added 2022 Development Roadmap [#2496](https://github.com/OpenMDAO/OpenMDAO/pull/2496)
- Added generalized Matrix and Legend classes for N2. [#2500](https://github.com/OpenMDAO/OpenMDAO/pull/2500)
- Changed a few test tolerances to avoid sporadic failures on Python 3.7 test environment. [#2501](https://github.com/OpenMDAO/OpenMDAO/pull/2501)
- Cleaned up dependencies. [#2502](https://github.com/OpenMDAO/OpenMDAO/pull/2502)
- Added scripts to create and test a generic N2 model and to build an N2 screenshot for the help screen. [#2510](https://github.com/OpenMDAO/OpenMDAO/pull/2510)
- Fixed text formatting in notebook describing parallel groups. [#2519](https://github.com/OpenMDAO/OpenMDAO/pull/2519)

***********************************
# Release Notes for OpenMDAO 3.17.0

March 21, 2022

OpenMDAO 3.17.0 adds a few significant capabilities, as well as several bugfixes and performance improvements.

The first major capability is the addition of a reports system.  OpenMDAO has provided various feedback through
standard output, either automatically or at the users request.  The new report capability will allow OpenMDAO to provide
richer feedback via html and other outputs.  In addition, reports that are useful and cheap to generate, such as the N2
diagram and the scaling report, will be generated automatically and placed in a reports directory.  The location of
this reports directory is user-configurable, and options exists for disabling reports when they are unwanted.  Finally,
the reports system is intended to be extensible, so developers of tools which use OpenMDAO will be able to generate
their own reports.

OpenMDAO will now also allow aliases for constraints.  This feature will enable users to apply multiple constraints
to the same variable - such as imposing a equality constraint on one array element and lower/upper bounds on other
elements.  In the past, users would typically create new "pass-thru" components that would accept different portions
of these array outputs.  Using the OpenMDAO model hierarchy to "namespace" constraints is also no longer necessary,
since aliases can be used to give a more human-readable description of the constraint.

We're continuing to add visualization tools. This release features OptionsWidget and CaseViewer.  OptionsWidget provides
a simple GUI to change options of a model in a Jupyter notebook.  CaseViewer provides a GUI for rapidly plotting
variables across case iterations from a case record file.  CaseViewer currently only works in a Jupyter notebook,
but we plan on allowing it to be used as a standalone tool in the future.

## New Deprecations

- Added deprecation if options names are not valid python names. [#2378](https://github.com/OpenMDAO/OpenMDAO/pull/2378)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added several updates to the hooks system. [#2404](https://github.com/OpenMDAO/OpenMDAO/pull/2404)
- N2 toolbar buttons added to access collapse/expand and variable filter modes [#2407](https://github.com/OpenMDAO/OpenMDAO/pull/2407)
- Represent filtered variables in the N2 as collapsed instead of hidden [#2422](https://github.com/OpenMDAO/OpenMDAO/pull/2422)
- Allow complex numbers in InterpND, more fixed-size interpolants for 1D and 2D slinear, and some slinear performance improvements. [#2436](https://github.com/OpenMDAO/OpenMDAO/pull/2436)
- Implementation of the reports system, per POEM 060. [#2448](https://github.com/OpenMDAO/OpenMDAO/pull/2448)
- Added a widget to modify options in a Jupyter notebook environment before setup. [#2456](https://github.com/OpenMDAO/OpenMDAO/pull/2456)
- Added a CaseViewer tool for quick visualization of case data in a Jupyter notebook. [#2470](https://github.com/OpenMDAO/OpenMDAO/pull/2470)
- Implementation of POEM 063, constraint aliases and allowing multiple constraints on different indices of array variables. [#2473](https://github.com/OpenMDAO/OpenMDAO/pull/2473)

## Bug Fixes

- When generating the scaling report, run the model if it hasn't been run. [#2413](https://github.com/OpenMDAO/OpenMDAO/pull/2413)
- Allow leading underscore in valid options names. [#2418](https://github.com/OpenMDAO/OpenMDAO/pull/2418)
- Removed exception when get_io_metadata called on dyn shaped variable before shape is known [#2424](https://github.com/OpenMDAO/OpenMDAO/pull/2424)
- Fixed Iterable deprecation and a couple tests for Python 3.10 [#2426](https://github.com/OpenMDAO/OpenMDAO/pull/2426)
- DOE driver no longer generates redundant recordings when not running in parallel [#2430](https://github.com/OpenMDAO/OpenMDAO/pull/2430)
- Fixed a bug when a flat slice is specified as the src_indices for a non-flat source, and added usage of slicer to connection documentation. [#2443](https://github.com/OpenMDAO/OpenMDAO/pull/2443)
- Fixed a bug and some changes to recording under MPI [#2445](https://github.com/OpenMDAO/OpenMDAO/pull/2445)
- Fixed a bug in CaseReader's parsing of iteration coordinates. [#2454](https://github.com/OpenMDAO/OpenMDAO/pull/2454)
- Fixed some issues with src indices under promotion and some MPI issues. [#2455](https://github.com/OpenMDAO/OpenMDAO/pull/2455)
- Fixed an MPI hang when running the scaling report. [#2457](https://github.com/OpenMDAO/OpenMDAO/pull/2457)
- Fixed a broken usage message for cmd line tools. [#2458](https://github.com/OpenMDAO/OpenMDAO/pull/2458)
- Finished fixing logic to parse system from iteration coordinate. [#2459](https://github.com/OpenMDAO/OpenMDAO/pull/2459)
- Added a check for discrete outputs that are not design vars in Driver._get_voi_val. [#2464](https://github.com/OpenMDAO/OpenMDAO/pull/2464)
- Added a test for solver recording when Broyden is the solver and also eliminate double recording of Broyden solver iterations. [#2465](https://github.com/OpenMDAO/OpenMDAO/pull/2465)
- Added handling of discrete variables to the scaling report. [#2466](https://github.com/OpenMDAO/OpenMDAO/pull/2466)
- Fixed some issues with indexing values for plots in the CaseViewer [#2477](https://github.com/OpenMDAO/OpenMDAO/pull/2477)

## Miscellaneous

- Removed 'remove-output' tag on metamodel notebooks with options tables [#2403](https://github.com/OpenMDAO/OpenMDAO/pull/2403)
- Updated docstrings for numpydoc 1.2 compatibility [#2421](https://github.com/OpenMDAO/OpenMDAO/pull/2421)
- Refactored the HTML preprocessor implementation for the N2. [#2452](https://github.com/OpenMDAO/OpenMDAO/pull/2452)
- Added installation of `libscotch` to the oldest workflow. [#2467](https://github.com/OpenMDAO/OpenMDAO/pull/2467)
- Continued N2 refactor by adding generic classes for ModelData, TreeNode, and others. [#2468](https://github.com/OpenMDAO/OpenMDAO/pull/2468)

***********************************
# Release Notes for OpenMDAO 3.16.0

January 06, 2022

OpenMDAO 3.16.0 fixes the definition of the "Kelvin as energy" unit, improves documentation and exception handling, adds verification that options names are valid python names, and adds improvements to the N2 visualization.

We've also adjusted our nomenclature with respect to parallel processing.
Instead of inputs and outputs either being "distributed" or "serial", we now refer to them as "distributed" or "non-distributed."

Finally, the minimum supported version of Python is now 3.7, since 3.6 has reached the end of its life.  While OpenMDAO may still work with prior versions of Python, we recommend users upgrade to supported versions.


## New Deprecations

- Added deprecation if options names are not valid python names. [#2378](https://github.com/OpenMDAO/OpenMDAO/pull/2378)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- If no explicit name given to a Problem, assign one automatically. [#2368](https://github.com/OpenMDAO/OpenMDAO/pull/2368)
- Added fwd/rev coloring support for function comps (using jax). [#2370](https://github.com/OpenMDAO/OpenMDAO/pull/2370)
- Added deprecation if options names are not valid python names. [#2378](https://github.com/OpenMDAO/OpenMDAO/pull/2378)
- Added traceback information in a few places where OpenMDAO handles then re-raises exceptions. [#2384](https://github.com/OpenMDAO/OpenMDAO/pull/2384)

## Bug Fixes

- Replaced np.bool with bool to silence numpy deprecation. [#2375](https://github.com/OpenMDAO/OpenMDAO/pull/2375)
- Fixed 'Ken' (kelvin-as-energy-unit) definition based on 2018 standard. [#2386](https://github.com/OpenMDAO/OpenMDAO/pull/2386)

## Miscellaneous

- Added a search box to the N2 variable selection dialog. [#2361](https://github.com/OpenMDAO/OpenMDAO/pull/2361)
- Removed Deprecation Warning For Serial to Distributed IO Connections. [#2363](https://github.com/OpenMDAO/OpenMDAO/pull/2363)
- Added a complex step summary notebook. [#2376](https://github.com/OpenMDAO/OpenMDAO/pull/2376)
- Removed old 'experimental docs' directory. [#2382](https://github.com/OpenMDAO/OpenMDAO/pull/2382)
- Updated ISSUE_TEMPLATE to remove redundant summary section.  [#2388](https://github.com/OpenMDAO/OpenMDAO/pull/2388)
- Overhaul documentation for matrix-free derivatives on components with distributed variables. [#2390](https://github.com/OpenMDAO/OpenMDAO/pull/2390)
- Made a few changes to improve coverage. [#2394](https://github.com/OpenMDAO/OpenMDAO/pull/2394)
- Changed minimum Python version to 3.7 since 3.6 has reached end-of-life. [#2395](https://github.com/OpenMDAO/OpenMDAO/pull/2395)
- Made a small fix to make distributed example more complex-safe. [#2398](https://github.com/OpenMDAO/OpenMDAO/pull/2398)

***********************************
# Release Notes for OpenMDAO 3.15.0

November 24, 2021

OpenMDAO 3.15.0 is released to address a derivative bug in the new 1D-akima interpolant.

Calling `set_val` on a variable that is ultimately sourced from 'AutoIVC' was causing a poorly worded error when the given value was not compatible.
This has ben fixed.

It also adds a new explicitly `'unitless'` unit.
Currently the standard practice is to use `None` as the units for dimensionless quantities.
Variables with units `None` are allowed to be connected to variables of other units, and no conversion is performed.
Using `'unitless'` will all users more rigorous checking when connecting a dimensionless unit to another variable.

The new unit `'percent'`, is also added, which is defined as `unitless/100`.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added 'unitless' and 'percent' quantities, from [POEM 059](https://github.com/OpenMDAO/POEMs/blob/master/POEM_059.md) [#2340](https://github.com/OpenMDAO/OpenMDAO/pull/2340)

## Bug Fixes

- Fix for deriv calc on vectorized 1D-akima [#2352](https://github.com/OpenMDAO/OpenMDAO/pull/2352)
- Provide a better error message when setting an invalid value to an auto_ivc output. [#2355](https://github.com/OpenMDAO/OpenMDAO/pull/2355)

## Miscellaneous

- None

***********************************
# Release Notes for OpenMDAO 3.14.0

November 18, 2021

OpenMDAO 3.14.0 features new function wrapping capability that makes it easier to tie existing code into OpenMDAO,
and significantly increased interpolation performance when the training data is fixed.

## New Deprecations

- Renamed fixed interp methods to follow convention in [POEM 058](https://github.com/OpenMDAO/POEMs/blob/master/POEM_058.md), 'trilinear' and 'akima1D' are now deprecated and changed to '3D-slinear' and '1D-akima', respectively. [#2329](https://github.com/OpenMDAO/OpenMDAO/pull/2329) [#2332](https://github.com/OpenMDAO/OpenMDAO/pull/2332)

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- Added implementation of ExplicitFuncComp, the explicit function wrapping capability described in [POEM 056](https://github.com/OpenMDAO/POEMs/blob/master/POEM_056.md) and [POEM 057](https://github.com/OpenMDAO/POEMs/blob/master/POEM_057.md). [#2309](https://github.com/OpenMDAO/OpenMDAO/pull/2309)
- Added a new method '3D-lagrange3' for interpolation on a fixed 3D grid. This method is vectorized and caches the coefficients for each cell, which results in a much more efficient execution. [#2314](https://github.com/OpenMDAO/OpenMDAO/pull/2314)
- Added implementation of ImplicitFuncComp for implicit function wrapping capability described in [POEM 056](https://github.com/OpenMDAO/POEMs/blob/master/POEM_056.md) and [POEM 057](https://github.com/OpenMDAO/POEMs/blob/master/POEM_057.md). [#2321](https://github.com/OpenMDAO/OpenMDAO/pull/2321)
- Added a fixed '3D-lagrange2' interpolant, and implemented some other performance improvements. [#2337](https://github.com/OpenMDAO/OpenMDAO/pull/2337)
- Added a variable selection dialog added to N2 diagram, use Alt+Right Click to access it. [#2339](https://github.com/OpenMDAO/OpenMDAO/pull/2339)
- Added warning when user calls list_inputs before final_setup [#2341](https://github.com/OpenMDAO/OpenMDAO/pull/2341)

## Bug Fixes

- Fixed output of reverse mode partials in check_partials if they were divided by comm size. [#2310](https://github.com/OpenMDAO/OpenMDAO/pull/2310)
- Handle recording of constraints that use input names, which is how bounds are implemented when using COBYLA. [#2323](https://github.com/OpenMDAO/OpenMDAO/pull/2323)
- Fixed documentation pages that use automethod but were missing eval-rst. [#2331](https://github.com/OpenMDAO/OpenMDAO/pull/2331)

## Miscellaneous

- Pinned playwight version to <1.15 so GUI testing still works on RHEL/CentOS. [#2311](https://github.com/OpenMDAO/OpenMDAO/pull/2311)
- Changed GitHub actions to use Python <3.9. [#2313](https://github.com/OpenMDAO/OpenMDAO/pull/2313)
- Added step to GitHub workflow to check for security vulnerabilities. [#2317](https://github.com/OpenMDAO/OpenMDAO/pull/2317)
- Fixed an issue with documentation upload. [#2318](https://github.com/OpenMDAO/OpenMDAO/pull/2318)
- Updated advanced recording documentation page. [#2322](https://github.com/OpenMDAO/OpenMDAO/pull/2322)
- Additional speed improvements for interpolation. [#2325](https://github.com/OpenMDAO/OpenMDAO/pull/2325)
- Improved performance for setting jacobian elements. [#2335](https://github.com/OpenMDAO/OpenMDAO/pull/2335)

***********************************
# Release Notes for OpenMDAO 3.13.1

October 13, 2021

OpenMDAO 3.13.1 is a patch release to fix a minor bug in the new trilinear interpolant.

## New Deprecations

- None

## Backwards Incompatible API Changes

- None

## Backwards Incompatible Non-API Changes

- None

## New Features

- The implementations for Trilinear and akima1D are now vectorized with coefficient caching. [#2300](https://github.com/OpenMDAO/OpenMDAO/pull/2300)

## Bug Fixes

- Fixed a bug where extrapolation was mistakenly not handled in the Trilinear method. [#2300](https://github.com/OpenMDAO/OpenMDAO/pull/2300)
- Prevent mpi4py & petsc4py from importing when they're not wanted [#2290](https://github.com/OpenMDAO/OpenMDAO/pull/2290)

## Miscellaneous

- Remove reference to since-deleted code regarding 2-3 compatibility [#2299](https://github.com/OpenMDAO/OpenMDAO/pull/2299)

***********************************
# Release Notes for OpenMDAO 3.13.0

October 06, 2021

OpenMDAO 3.13.0 implements a change in the way indices are handled.
See [POEM 053](https://github.com/OpenMDAO/POEMs/blob/master/POEM_053.md) and [POEM 054](https://github.com/OpenMDAO/POEMs/blob/master/POEM_054.md)
for more information.

We've also added some security to the OpenMDAO repository by requiring GPG-signed commits when accepting pull requests.
This is an extra layer of security that helps prevent nefarious pull-requests from being made to the code-base.
See the documentation [here](http://openmdao.org/twodocs/versions/latest/other_useful_docs/developer_docs/signing_commits.html) for more information.

## New Deprecations

- Behavior of `'rel'` step_calc for finite difference is changed and issues a deprecation warning if used, see [#2209](https://github.com/OpenMDAO/OpenMDAO/pull/2209) for more information.

## Backwards Incompatible API Changes

- When indexing into multi-dimensional arrays while connecting or adding design variables, constraints, or objectives, the indices will now behave like numpy indices.  Flattened behavior can be achieved using `flat_src_indices` (in connections) or `flat_indices` (in other methods).

## Backwards Incompatible Non-API Changes

- None

## New Features

- Completed the transition to numpy style indexing described in POEM_054. [#2279](https://github.com/OpenMDAO/OpenMDAO/pull/2279)
- Added information on min and max values of array variables in our list methods per [POEM 055](https://github.com/OpenMDAO/POEMs/blob/master/POEM_055.md).  Thank you @andrewellis55 for the contribution. [#2280](https://github.com/OpenMDAO/OpenMDAO/pull/2280)
- Added an implementation of the function metadata API per [POEM 056](https://github.com/OpenMDAO/POEMs/blob/master/POEM_056.md) [#2281](https://github.com/OpenMDAO/OpenMDAO/pull/2281)
- Improved performance of cubic metamodel interpolation, and added interpolants `akima1d` and `trilinear` that are limited to fixed dimensions and no derivatives wrt the training data, but are significantly faster. These interpolants are currently under development so some changes to the API may occur. [#2285](https://github.com/OpenMDAO/OpenMDAO/pull/2285)

## Bug Fixes

- None

## Miscellaneous

- Added docs for signing/verifying commits [#2273](https://github.com/OpenMDAO/OpenMDAO/pull/2273)
- remove unused travis CI files [#2274](https://github.com/OpenMDAO/OpenMDAO/pull/2274)
- Fix test that was failing due to varying precision in warning message. [#2287](https://github.com/OpenMDAO/OpenMDAO/pull/2287)

***********************************
# Release Notes for OpenMDAO 3.12.0

September 15, 2021

OpenMDAO 3.12.0 provides a transitional release as we change the way the specification of indices are handled.
In the future, specification of indices will be similar to the way it is done in Numpy, as opposed to an OpenMDAO-specific method.
See [POEM 053](https://github.com/OpenMDAO/POEMs/blob/master/POEM_053.md) and [POEM 054](https://github.com/OpenMDAO/POEMs/blob/master/POEM_054.md)
for more information.

## New Deprecations

- Behavior of `'rel'` step_calc for finite difference is changed and issues a deprecation warning if used, see [#2209](https://github.com/OpenMDAO/OpenMDAO/pull/2209) for more information.

## Backwards Incompatible API Changes

- Disabled the option to use coloring on approximated semi-total derivatives. [#2245](https://github.com/OpenMDAO/OpenMDAO/pull/2245)

## Backwards Incompatible Non-API Changes

## New Features

- Improved behavior of relative step_calc for finite difference in accordance with [POEM 051](https://github.com/OpenMDAO/POEMs/blob/master/POEM_051.md). [#2209](https://github.com/OpenMDAO/OpenMDAO/pull/2209)
- Add a check to openmdao check to report any options in the model that are not serializable. [#2225](https://github.com/OpenMDAO/OpenMDAO/pull/2225)
- Shift-click can now close all persistent Node Info windows in the N2 viewer. [#2226](https://github.com/OpenMDAO/OpenMDAO/pull/2226)
- Update to src_indices indexing to behave like numpy indexing (old indexing is still there but deprecated) [#2235](https://github.com/OpenMDAO/OpenMDAO/pull/2235)
- Added code to issue warnings in cases where apparently flat indices index into non-flat source arrays when the flat_src_indices or flat_indices flags have not been set to True. [#2248](https://github.com/OpenMDAO/OpenMDAO/pull/2248)
- Added a converter from old OpenMDAO indexing format to the new numpy-like one. [#2267](https://github.com/OpenMDAO/OpenMDAO/pull/2267)

## Bug Fixes

- Fixed the hang described in [#2191](https://github.com/OpenMDAO/OpenMDAO/pull/2191) so all procs will call multi_proc_exception_check()  [#2208](https://github.com/OpenMDAO/OpenMDAO/pull/2208)
- Added support for multidimensional shapes in EQConstraintComp and BalanceComp. [#2210](https://github.com/OpenMDAO/OpenMDAO/pull/2210)
- Fixed bug where an exception was raised if you tried to get a value for an input that was connected to a source with a src_indices slice. [#2217](https://github.com/OpenMDAO/OpenMDAO/pull/2217)
- Fixed a bug in the interpolation bracketing algorithm that caused a hysteresis in the analytic derivative when interpolating on one of the table's gridpoints. [#2230](https://github.com/OpenMDAO/OpenMDAO/pull/2230)
- Fixed a bug that caused an IndexError to be raised when using a directional derivative during check_partials on an MPI model. [#2233](https://github.com/OpenMDAO/OpenMDAO/pull/2233)
- Fixed a bug where an exception was raised if a directional derivative was used to check a sparsely declared subjacobian. [#2241](https://github.com/OpenMDAO/OpenMDAO/pull/2241)
- Fixed for IndexError raised in the lagrange3 semi-structured interpolation. [#2243](https://github.com/OpenMDAO/OpenMDAO/pull/2243)
- Disabled the option to use coloring on approximated semi-total derivatives. [#2245](https://github.com/OpenMDAO/OpenMDAO/pull/2245)
- Fixed case where openmdao check for deprecated indexing was calling len(self.shape) on an indexer with a shape that wasn't a tuple. [#2264](https://github.com/OpenMDAO/OpenMDAO/pull/2264)

## Miscellaneous

- Updates to github workflow. [#2211](https://github.com/OpenMDAO/OpenMDAO/pull/2211)
- The documentation for distributed variables has been rewritten to demonstrate how to use them after recent refactors. [#2218](https://github.com/OpenMDAO/OpenMDAO/pull/2218)
- Refactor playwright code to enable re-use with other GUI testing [#2228](https://github.com/OpenMDAO/OpenMDAO/pull/2228)
- Replaced custom linting with Numpydoc.validate linting [#2231](https://github.com/OpenMDAO/OpenMDAO/pull/2231)
- Some improvements to MetaModelStructuredComp documentation for dynamically generated training values. [#2236](https://github.com/OpenMDAO/OpenMDAO/pull/2236)
- Provide a way for users to exclude search results from source docs [#2237](https://github.com/OpenMDAO/OpenMDAO/pull/2237)
- Modified the code that uploads documentation to be able to handle extra arguments (e.g. port number). [#2244](https://github.com/OpenMDAO/OpenMDAO/pull/2244)

***********************************
# Release Notes for OpenMDAO 3.11.0

August 03, 2021

OpenMDAO 3.11.0 introduces SemiStructuredMetaModelComp as well as some bug fixes and performance improvements.
It fixes the known issue from 3.10.0 in which the derivatives of serial outputs wrt distributed inputs were broken.

## New Deprecations

- None

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- New MetaModelSemiStructuredComp component that can interpolate on "semi-structured" data. [#2185](https://github.com/OpenMDAO/OpenMDAO/pull/2185)

## Bug Fixes:

- Fixed deprecation of 'value' in get_io_metadata(). [#2191](https://github.com/OpenMDAO/OpenMDAO/pull/2191)
- Improved error message for global shape errors. [#2192](https://github.com/OpenMDAO/OpenMDAO/pull/2192)
- Changed handling of seeds when computing total derivatives - distributed to serial derivatives now working. [#2197](https://github.com/OpenMDAO/OpenMDAO/pull/2197)
- The "includes" and "excludes" arguments for list_outputs and list_inputs on case objects now support strings. [#2198](https://github.com/OpenMDAO/OpenMDAO/pull/2198)

## Miscellaneous:

- Fixed errors in multifi_cokriging documentation. [#2183](https://github.com/OpenMDAO/OpenMDAO/pull/2183)
- Introduced some speed improvements to final_setup when recorders are present. [#2184](https://github.com/OpenMDAO/OpenMDAO/pull/2184)
- Switched from Pyppeteer to Playwright for N2 GUI tests. [#2187](https://github.com/OpenMDAO/OpenMDAO/pull/2187)
- The MetaModelStructuredComp now uses backward difference for fd checks when the method is 'slinear' so that the finite difference step direction aligns with the bin bracketing. [#2195](https://github.com/OpenMDAO/OpenMDAO/pull/2195)
- Fixed the inputs of the Hohmann transfer example in the docs. [#2202](https://github.com/OpenMDAO/OpenMDAO/pull/2202)


***********************************
# Release Notes for OpenMDAO 3.10.0

July 14, 2021

OpenMDAO 3.10.0 features a few API changes and a migration of documentation to JupyterBook.

## Known Issues

Currently total derivatives of serial outputs with respect to distributed inputs do not work.
This corner case did not exist in prior releases, but was created by the new distributed variable API from [POEM_046](https://github.com/OpenMDAO/POEMs/blob/master/POEM_046.md). We will fix this in the next release.

## New Deprecations

- Component option `distributed` is now replaced with `distributed=True` on `add_input` and `add_output`. [#2073](https://github.com/OpenMDAO/OpenMDAO/pull/2073)
- Removed an inconsistency where various options/arguments used different forms of `val`/`value`/`values`.  All have been changed to `val`. [#2112](https://github.com/OpenMDAO/OpenMDAO/pull/2112)
- We've switched our documentation to JupyterBook, which allows our documentation examples to be run online through Google Colab.

## Backwards Incompatible API Changes:

- Option `vectorize_derivs` has been removed from optimization variables. [#2116](https://github.com/OpenMDAO/OpenMDAO/pull/2116)

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- Replaced options['distributed'] usages with distributed=True in add_input/add_output [#2073](https://github.com/OpenMDAO/OpenMDAO/pull/2073)
- New documentation using Jupyter-Notebooks. [#2076](https://github.com/OpenMDAO/OpenMDAO/pull/2076)
- Added flag to System to tell when under finite difference. [#2089](https://github.com/OpenMDAO/OpenMDAO/pull/2089)
- Added code to handle the case where the sql_meta file already exists in case recording. [#2099](https://github.com/OpenMDAO/OpenMDAO/pull/2099)
- 'indices' for design vars and constraints can now be slices or 'fancy' indices. [#2102](https://github.com/OpenMDAO/OpenMDAO/pull/2102)
- Refactor of parallel derivative coloring and removal of vectorize_derivs [#2116](https://github.com/OpenMDAO/OpenMDAO/pull/2116)
- Users who add a recorder after setup is called get improved error messages [#2125](https://github.com/OpenMDAO/OpenMDAO/pull/2125)
- OpenMDAO now checks that derivative settings are different for computing derivatives and checking derivatives. [#2166](https://github.com/OpenMDAO/OpenMDAO/pull/2166)

## Bug Fixes:

- Added rank check to only print driver summary to single rank. [#2077](https://github.com/OpenMDAO/OpenMDAO/pull/2077)
- Updated the norm calculation to account for None and zero length array. [#2084](https://github.com/OpenMDAO/OpenMDAO/pull/2084)
- Fixed Return Value Type of add_output for IndepVarComp. [#2104](https://github.com/OpenMDAO/OpenMDAO/pull/2104)
- Whenever get_io_metadata is called, update metadata and promoted names to account for any new i/o that was added. [#2106](https://github.com/OpenMDAO/OpenMDAO/pull/2106)
- Fixed a couple of bugs in the scaling report viewer. [#2109](https://github.com/OpenMDAO/OpenMDAO/pull/2109)
- Fixed invalid value in QuadraticComp for docs. [#2112](https://github.com/OpenMDAO/OpenMDAO/pull/2112)
- Fixed inconsistency of val vs value in OpenMDAO [#2118](https://github.com/OpenMDAO/OpenMDAO/pull/2118)
- Fixed a bug in ExecComp when expressions were added with missing value/shape info [#2121](https://github.com/OpenMDAO/OpenMDAO/pull/2121)
- Fixed an issue where ExecComp was required to have at least one expression before configure is called. [#2123](https://github.com/OpenMDAO/OpenMDAO/pull/2123)
- Generalized distributed vector check in Problem.setup() [#2126](https://github.com/OpenMDAO/OpenMDAO/pull/2126)
- Fixed bug in scaling/unscaling the linear vector during reverse mode in model with solver scaling defined on an output. via 'ref'. [#2131](https://github.com/OpenMDAO/OpenMDAO/pull/2131)
- Fixed deprecation warning; remove extraneous 'value' from metadata [#2146](https://github.com/OpenMDAO/OpenMDAO/pull/2146)
- Fix for exception when adding src_indices with self.promotes on a previously promoted input. [#2149](https://github.com/OpenMDAO/OpenMDAO/pull/2149)
- Now all metadata for COBYLA design variable bounds is copied to constraints. [#2156](https://github.com/OpenMDAO/OpenMDAO/pull/2156)
- Fixed broken docs scaling link [#2160](https://github.com/OpenMDAO/OpenMDAO/pull/2160)
- Moved and renamed the openmdao warnings module to utils.om_warnings and fixed a few issues with it.  [#2162](https://github.com/OpenMDAO/OpenMDAO/pull/2162)
- Fixed invalid keyword arg in issue_warning call [#2167](https://github.com/OpenMDAO/OpenMDAO/pull/2167)
- Refactored DOEDriver to eliminate recorder pointer copies. [#2174](https://github.com/OpenMDAO/OpenMDAO/pull/2174)
- Fixed for multiple issues with computing analytic and approx derivatives for components with a mix of serial and distributed variables. [#2177](https://github.com/OpenMDAO/OpenMDAO/pull/2177)
- Fixed some issues so now OpenMDAO works with networkx==2.6 [#2178](https://github.com/OpenMDAO/OpenMDAO/pull/2178)

## Miscellaneous:

- Fixed doc links in README; change coveralls base_dir arg. [#2081](https://github.com/OpenMDAO/OpenMDAO/pull/2081)
- Added a doc for load_cases. [#2082](https://github.com/OpenMDAO/OpenMDAO/pull/2082)
- Cleaned up notebooks and made reset_notebook a console script. [#2086](https://github.com/OpenMDAO/OpenMDAO/pull/2086)
- Updated workflow for docs. [#2087](https://github.com/OpenMDAO/OpenMDAO/pull/2087)
- Moved asserts in a notebook into hidden cells. [#2092](https://github.com/OpenMDAO/OpenMDAO/pull/2092)
- Some minor clean up of the former doc tests. [#2093](https://github.com/OpenMDAO/OpenMDAO/pull/2093)
- Added conditional doc build reports to github workflow. [#2094](https://github.com/OpenMDAO/OpenMDAO/pull/2094)
- Updated show_options_table func for Dymos documentation. [#2095](https://github.com/OpenMDAO/OpenMDAO/pull/2095)
- Fixed a couple of lingering doc issues. [#2097](https://github.com/OpenMDAO/OpenMDAO/pull/2097)
- Sourced coveralls from pypi in actions workflow [#2101](https://github.com/OpenMDAO/OpenMDAO/pull/2101)
- Added tests for return values from add_input and add_output [#2105](https://github.com/OpenMDAO/OpenMDAO/pull/2105)
- Update readme with new instructions for building docs [#2108](https://github.com/OpenMDAO/OpenMDAO/pull/2108)
- Fixed github repo information for JupyterBook docs [#2115](https://github.com/OpenMDAO/OpenMDAO/pull/2115)
- Fixed Keplers equation example in docs to show better ordering [#2117](https://github.com/OpenMDAO/OpenMDAO/pull/2117)
- Removed deprecated usage of src_indices from docs [#2124](https://github.com/OpenMDAO/OpenMDAO/pull/2124)
- Added sphinx_sitemap to docs; tweak CI & badges [#2129](https://github.com/OpenMDAO/OpenMDAO/pull/2129)
- Replaced 'value' with 'val' in ExecComp across the documentation [#2130](https://github.com/OpenMDAO/OpenMDAO/pull/2130)
- Minor documentation tweaks. [#2135](https://github.com/OpenMDAO/OpenMDAO/pull/2135)
- Remove a bunch of warnings from the notebooks in the docs. [#2145](https://github.com/OpenMDAO/OpenMDAO/pull/2145)
- Updated distributed parab component to remove deprecation warnings from the documentation. [#2143](https://github.com/OpenMDAO/OpenMDAO/pull/2143)
- Added deprecation column to options table in documentation. [#2151](https://github.com/OpenMDAO/OpenMDAO/pull/2151)
- Added full test_suite examples with display_source to allow users to see the underlying code examples being imported from test_suite. [#2159](https://github.com/OpenMDAO/OpenMDAO/pull/2159)
- Docs now explicitly import the om namespace so they can be more easily reproduced outside of the notebook. [#2165](https://github.com/OpenMDAO/OpenMDAO/pull/2165)
- Added min/max example to ks_comp feature doc [#2170](https://github.com/OpenMDAO/OpenMDAO/pull/2170)
- Addressed some issues with CI until changes to networkx are accounted for. [#2172](https://github.com/OpenMDAO/OpenMDAO/pull/2172)
- Fixed broken links in documentation to papers at the MDO lab. [#2173](https://github.com/OpenMDAO/OpenMDAO/pull/2173)

**********************************
# Release Notes for OpenMDAO 3.9.2

May 14, 2021

OpenMDAO 3.9.2 is a patch release that fixes some bugs found in 3.9.1.

## New Deprecations

- None

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- Added `require_pyoptsparse` decorator for skipping tests when the necessary optimizers are not available. [#2064](https://github.com/OpenMDAO/OpenMDAO/pull/2064)

## Bug Fixes:

- Changed thread.isAlive to thread.is_alive for Python 3.9 compatibility in the profiler. [#2045](https://github.com/OpenMDAO/OpenMDAO/pull/2045)
- Updated pyOptSparseDriver to handle an API change in pyOptSparse in version 2.5.1 [#2051](https://github.com/OpenMDAO/OpenMDAO/pull/2051)
- Fixed DemuxComp issue not handling 3D arrays [#2052](https://github.com/OpenMDAO/OpenMDAO/pull/2052)
- Fixed KeyError during recording setup when running under MPI when design variable was an input [#2053](https://github.com/OpenMDAO/OpenMDAO/pull/2053)
- Require Sphinx < 4.0 for building docs for Python 3.6 compatibility. [#2055](https://github.com/OpenMDAO/OpenMDAO/pull/2055)
- Added a small fix to MetaModelUnStructuredComp for multiple nD array training inputs [#2058](https://github.com/OpenMDAO/OpenMDAO/pull/2058)
- Fixed _linearize was being called on linear solver unnecessarily during check_partials and partial sparsity computation [#2060](https://github.com/OpenMDAO/OpenMDAO/pull/2060)
- Make sure variables to record are sorted so they are in sync across multiple procs. [#2065](https://github.com/OpenMDAO/OpenMDAO/pull/2065)
- Fixed a bug in set_val when src_indices reference into a flat array but are not in a flat array themselves. [#2067](https://github.com/OpenMDAO/OpenMDAO/pull/2067)
- Improved error message when there are zero rows or cols in the total Jacobian [#2069](https://github.com/OpenMDAO/OpenMDAO/pull/2069)

## Miscellaneous:

- Updated GitHub Workflow to include repo details when submitting coverage statistics. [#2043](https://github.com/OpenMDAO/OpenMDAO/pull/2043), [#2044](https://github.com/OpenMDAO/OpenMDAO/pull/2044)
- Privatize some filewrap classes to solve problem with new doc build. [#2063](https://github.com/OpenMDAO/OpenMDAO/pull/2063)

**********************************
# Release Notes for OpenMDAO 3.9.1

May 04, 2021

OpenMDAO 3.9.1 is a patch release that fixes a bug in check_totals as well
as resolving an issue that prevents systems from being repickled without
being run.

## New Deprecations

- None

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- None

## Bug Fixes:

- Fixed a bug that prevented systems from being repickled without running them. [#2034](https://github.com/OpenMDAO/OpenMDAO/pull/2034)
- Fixed a bug in check_totals that was causing an IndexError. [#2038](https://github.com/OpenMDAO/OpenMDAO/pull/2038)

## Miscellaneous:

- Refactored the github workflow to make it more modular. [#2036](https://github.com/OpenMDAO/OpenMDAO/pull/2036)

**********************************
# Release Notes for OpenMDAO 3.9.0

April 28, 2021

OpenMDAO 3.9.0 features an API change to the serial/parallel implementation
in OpenMDAO, a significant performance increase in approximated partials,
and several other improvements.

Most OpenMDAO components allow inputs and outputs to be added after the
component is instantiated.  This now applies to ExecComp as well.  New
expressions can be added to ExecComp using the `add_expr` method.

OpenMDAO can sometimes produce numerous verbose warnings during setup.
We now implement our own Warning classes so that the verbosity of these
warnings can be changed through the use of Python's warning filtering
functionality.

See the following sections for a complete list of changes.

## New Deprecations

- Environment variable OPENMDAO_REQUIRE_MPI is now OPENMDAO_USE_MPI. [#1968](https://github.com/OpenMDAO/OpenMDAO/pull/1968)

## Backwards Incompatible API Changes:

- dynamically shaped connection between distributed outputs and serial inputs are no longer allowed. [#2013](https://github.com/OpenMDAO/OpenMDAO/pull/2013)
- dynamically shaped connections now by default assume local data transfer to distributed inputs, i.e., size/shape and src_indices in the input correspond to the local part of the output. [#2013](https://github.com/OpenMDAO/OpenMDAO/pull/2013)
- old behavior of connecting distributed outputs to serial inputs was to have the serial input in each proc contain the full distributed size of the output. To achieve this same behavior, user must now specify src_indices for the input of om.slicer[:] (recommended) or an index array matching the full distrib size of the output. [#2013](https://github.com/OpenMDAO/OpenMDAO/pull/2013)

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- The unit 'as' for attoseconds now works. [#1963](https://github.com/OpenMDAO/OpenMDAO/pull/1963)
- Warnings for MPI/PETSc failed import are now suppressed. [#1968](https://github.com/OpenMDAO/OpenMDAO/pull/1968)
- Added OpenMDAO version to case recorder file [#1971](https://github.com/OpenMDAO/OpenMDAO/pull/1971)
- Added `_setup_check()` hook that is called immediately after setup. [#1976](https://github.com/OpenMDAO/OpenMDAO/pull/1976)
- User can now add expressions to ExecComp using "add_expr". [#1977](https://github.com/OpenMDAO/OpenMDAO/pull/1977)
- Added argument to list_problem_vars to optionally return unscaled values. [#1980](https://github.com/OpenMDAO/OpenMDAO/pull/1980)
- Added OpenMDAO-specific warnings. [#1982](https://github.com/OpenMDAO/OpenMDAO/pull/1982)
- Added notebook utils for upcoming documentation built in Jupyter Book [#1984](https://github.com/OpenMDAO/OpenMDAO/pull/1984)
- Reduced the size of the case database files by compressing JSON & BLOBs in case db, and create separate metadata db for parallel runs [#1989](https://github.com/OpenMDAO/OpenMDAO/pull/1989)
- Decreased memory required for partial coloring by changing the way the sparsity matrix is computed. [#2000](https://github.com/OpenMDAO/OpenMDAO/pull/2000)
- Added a change to get_val such that, when `from_src` is false, the data is obtained locally rather than from the source. [#2005](https://github.com/OpenMDAO/OpenMDAO/pull/2005)
- Changed default behavior when computing src_indices between variables when one side is distributed. [#2013](https://github.com/OpenMDAO/OpenMDAO/pull/2013)


## Bug Fixes:
- Fixed a bug where the global_size was incorrect for a design variable that is specified with indices on an IVC output declared as a distributed component. [#1986](https://github.com/OpenMDAO/OpenMDAO/pull/1986)
- Generate more informative error message if a src_indices containing slicing operators was incorrectly set. [#1988](https://github.com/OpenMDAO/OpenMDAO/pull/1988)
- Fix to allow showing N2 diagrams in Jupyter notebook when the file path is absolute. [#1998](https://github.com/OpenMDAO/OpenMDAO/pull/1998)
- Disable USE_PROC_FILES when MPI is used in a notebook. [#2001](https://github.com/OpenMDAO/OpenMDAO/pull/2001)
- Fixed a bug so that order doesn't matter when promoting wildcards and aliased names on add_subsystem. [#2002](https://github.com/OpenMDAO/OpenMDAO/pull/2002)
- Covered ipython imports for imports without [all] import [#2006](https://github.com/OpenMDAO/OpenMDAO/pull/2006)
- Fixed bug in handling of response from github query when looking for plugins [#2010](https://github.com/OpenMDAO/OpenMDAO/pull/2010)
- Fixed bug where the rel_err on a case was actually the abs_err. [#2012](https://github.com/OpenMDAO/OpenMDAO/pull/2012)
- Fixed a bug with multidimensional inputs in DOE driver [#2016](https://github.com/OpenMDAO/OpenMDAO/pull/2016)
- Fixed scaffold test warnings and a KrigingSurrogate test failure [#2018](https://github.com/OpenMDAO/OpenMDAO/pull/2018)

## Miscellaneous:

- Added support for sparse FD, setting of jacobian columns, and using sparse arrays in coloring algorithms. [#1967](https://github.com/OpenMDAO/OpenMDAO/pull/1967)
- Moved CI to Github Actions. [#1974](https://github.com/OpenMDAO/OpenMDAO/pull/1974)
- Updated warning logic for pull requests. [#1979](https://github.com/OpenMDAO/OpenMDAO/pull/1979)
- Github CI now checks coverage. [#1995](https://github.com/OpenMDAO/OpenMDAO/pull/1995)
- Added IPython to notebook and doc dependencies. [#2004](https://github.com/OpenMDAO/OpenMDAO/pull/2004)
- Added CI testing without optional dependencies. [#2008](https://github.com/OpenMDAO/OpenMDAO/pull/2008)
- Implemented a workaround for a github actions issue. [#2015](https://github.com/OpenMDAO/OpenMDAO/pull/2015)
- Docs are now uploaded from github action instead of travis. [#2020](https://github.com/OpenMDAO/OpenMDAO/pull/2020)
- Removed Travis CI badge from README [#2022](https://github.com/OpenMDAO/OpenMDAO/pull/2022)

**********************************
# Release Notes for OpenMDAO 3.8.0

March 16, 2021

OpenMDAO 3.8.0 includes some memory usage reductions for large problems,
and some user-configurable feedback from drivers when problems are not
well formulated.

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None


## New Features:

- Added debug printing for totals for approx_totals [#1902](https://github.com/OpenMDAO/OpenMDAO/pull/1902)
- New N2 capability to save and load views. [#1904](https://github.com/OpenMDAO/OpenMDAO/pull/1904)
- `user_terminate_signal` now defaults to None [#1906](https://github.com/OpenMDAO/OpenMDAO/pull/1906)
- Added check for Google Colab environment in notebook_mode [#1921](https://github.com/OpenMDAO/OpenMDAO/pull/1921)
- Cleaned up pyoptSparseDriver error handling so that unhandled exceptions are re-raised in place of the cryptic pyoptsparse one. [#1923](https://github.com/OpenMDAO/OpenMDAO/pull/1923)
- Added `to_table` method to OptionsDictionary to provide `embed_options` replacement capability in Jupyter. [#1924](https://github.com/OpenMDAO/OpenMDAO/pull/1924)
- In pyoptsparse and scipyoptimizer drivers, raise a warning during first full derivative calculation if a row or column of the total derivatives matrix is all zero. [#1938](https://github.com/OpenMDAO/OpenMDAO/pull/1938)
- Overhaul internal storage of scaling vectors. [#1947](https://github.com/OpenMDAO/OpenMDAO/pull/1947)
- Added code to show view_connections in notebook/colab/docs [#1948](https://github.com/OpenMDAO/OpenMDAO/pull/1948)
- Add N2 search terms to forward/back history [#1952](https://github.com/OpenMDAO/OpenMDAO/pull/1952)

## Bug Fixes:

- Fixed problem where `has_diag_partials` was ignored when `shape_by_conn` or `copy_shape` were used. [#1907](https://github.com/OpenMDAO/OpenMDAO/pull/1907)
- Fixed `shape_by_conn` bug for distributed input to serial output. [#1914](https://github.com/OpenMDAO/OpenMDAO/pull/1914)
- Fixed bugs in `list_outputs` `residuals_tol` filtering. [#1937](https://github.com/OpenMDAO/OpenMDAO/pull/1937)
- Fixed bug when using InterpND to interpolate on 1D data. [#1941](https://github.com/OpenMDAO/OpenMDAO/pull/1941)
- Fixed NaNs that may still show up in the N2 diagram [#1945](https://github.com/OpenMDAO/OpenMDAO/pull/1945)
- Fixed text mistake when a linesearch prints its violations. [#1949](https://github.com/OpenMDAO/OpenMDAO/pull/1949)
- Replaced unsafe chars when creating HTML element ids in N2 [#1950](https://github.com/OpenMDAO/OpenMDAO/pull/1950)
- Fixed a couple of small debug print bugs. [#1954](https://github.com/OpenMDAO/OpenMDAO/pull/1954)

## Miscellaneous:

- Updated screen grabs for scaling report [#1900](https://github.com/OpenMDAO/OpenMDAO/pull/1900)
- Updated docstrings for check argument in Problem methods setup and check_config [#1919](https://github.com/OpenMDAO/OpenMDAO/pull/1919)
- Updated various case reader and notebook/tabulate related code, tests and docs [#1927](https://github.com/OpenMDAO/OpenMDAO/pull/1927)
- Automated N2 toolbar font generation and toolbar help screen generation [#1942](https://github.com/OpenMDAO/OpenMDAO/pull/1942)
- Exclude new icon script from linting tests because it terminates the tests. [#1946](https://github.com/OpenMDAO/OpenMDAO/pull/1946)

**********************************
# Release Notes for OpenMDAO 3.7.0

February 11, 2021

OpenMDAO 3.7.0 adds the ability for users to use their own Python functions
from within ExecComp.  It also adds to OpenMDAO's utility in a Jupyter notebook environment
by formatting output of the informative methods (list_outputs, view_connections, etc)
in a notebook-friendly table format.  Other changes include performance improvements
when using partial derivative coloring, continued improvements to the N2 viewer,
and removal of the mock dependency

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- If case recorder outputs are returned scaled, this no longer (erroneously) remains true on subsequent calls. [#1850](https://github.com/OpenMDAO/OpenMDAO/pull/1850)

## New Features:

- ExecComp expressions are visible in the N2 Node Info Panel [#1888](https://github.com/OpenMDAO/OpenMDAO/pull/1888)
- [POEM 036](https://github.com/OpenMDAO/POEMs/blob/master/POEM_039.md): User created functions can now be used with ExecComp. ExecComp now allows `shape_by_conn` and `copy_shape` options for IO. [#1852](https://github.com/OpenMDAO/OpenMDAO/pull/1852)
- Options for all solvers are always recorded [#1845](https://github.com/OpenMDAO/OpenMDAO/pull/1845)
- Added detection of a Jupyter notebook environment, table formatting and in cell HTML output [#1844](https://github.com/OpenMDAO/OpenMDAO/pull/1844)
- Added a display to the N2 so that if an error occurs the user has some idea of what happened [#1838](https://github.com/OpenMDAO/OpenMDAO/pull/1838)

## Bug Fixes:

- Fixed N2 connections toolbar show/hide buttons [#1890](https://github.com/OpenMDAO/OpenMDAO/pull/1890)
- Fixed a bug in nonlinear and linear solvers when running under MPI so that AnalysisErrors for non-convergence are raised on all processors instead of just root. [#1878](https://github.com/OpenMDAO/OpenMDAO/pull/1878)
- Fixed a bug in doe when design variables have indices defined. [#1873](https://github.com/OpenMDAO/OpenMDAO/pull/1873)
- Added a fix to ensure that IPython is an optional import in the N2 viewer and connection viewer [#1869](https://github.com/OpenMDAO/OpenMDAO/pull/1869)
- Fixed a small bug to give better error message when promoting an input with units together with an input without units. [#1867](https://github.com/OpenMDAO/OpenMDAO/pull/1867)
- Fixed a bug where declaring partials wrt '*' caused extra subjacs for outputs wrt other outputs to be added to the subjacs. This resulted in total derivative colorings that were less efficient than they should be. [#1862](https://github.com/OpenMDAO/OpenMDAO/pull/1862)
- Fixed a bug that prevented the jacobian heatmap legend from displaying in firefox [#1859](https://github.com/OpenMDAO/OpenMDAO/pull/1859)
- openmdao CLI now reports an error if there is a dashed arg other than -h or --version before the command or filename [#1858](https://github.com/OpenMDAO/OpenMDAO/pull/1858)
- Case recorder now returns a copy of data when getting variables [#1850](https://github.com/OpenMDAO/OpenMDAO/pull/1850)
- Fixed bug that made a Gatherv call fail when calling list outputs on a distributed model [#1847](https://github.com/OpenMDAO/OpenMDAO/pull/1847)


## Miscellaneous:

- Cleanup of N2 window code to remove duplication [#1871](https://github.com/OpenMDAO/OpenMDAO/pull/1871)
- Got rid of memory allocation for -identity subjacs for matrix free ExplicitComponents [#1863](https://github.com/OpenMDAO/OpenMDAO/pull/1863)
- Switch from mock to the stdlib unittest.mock [#1860](https://github.com/OpenMDAO/OpenMDAO/pull/1860)
- Switched Favicon to SVG instead of ICO for dynamic switching of website icon based on theme. [#1848](https://github.com/OpenMDAO/OpenMDAO/pull/1848)
- Added clarification to the documentation that one must be running under MPI to use DOEDriver in parallel [#1837](https://github.com/OpenMDAO/OpenMDAO/pull/1837)

**********************************
# Release Notes for OpenMDAO 3.6.0

January 14, 2021

OpenMDAO 3.6.0 provides new features, several bug fixes, as well as
documentation and visualization updates.

Thank you to users @Dakror and @cfe316 for contributing to this release.

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- (POEM_032) Implemented a new scaling report feature that is intended to provide the user with some information as to how well their problem is scaled. [#1820](https://github.com/OpenMDAO/OpenMDAO/pull/1820)
- (POEM_036) Implemented caching of the Kriging training weights by serializing them and saving them to a file so they can be used in later runs to save computation time. [#1830](https://github.com/OpenMDAO/OpenMDAO/pull/1830)
- Added button to n2 to show or hide desvars, constraints, and objectives [#1793](https://github.com/OpenMDAO/OpenMDAO/pull/1793)
- Units are now simplified upon creation. [#1796](https://github.com/OpenMDAO/OpenMDAO/pull/1796)
- Added info about surrogate in n2 [#1800](https://github.com/OpenMDAO/OpenMDAO/pull/1800)
- Added note to N2 NodeInfo when displaying initial value [#1805](https://github.com/OpenMDAO/OpenMDAO/pull/1805)
- Added the ability to hide the solver hierarchy in the N2 [#1807](https://github.com/OpenMDAO/OpenMDAO/pull/1807)
- Added warning when nonlinear solver stalls three times [#1818](https://github.com/OpenMDAO/OpenMDAO/pull/1818)

## Bug Fixes:

- Fixed a bug related to show_progress in check_totals [#1794](https://github.com/OpenMDAO/OpenMDAO/pull/1794)
- A few fixes for the standalone InterpND [#1797](https://github.com/OpenMDAO/OpenMDAO/pull/1797)
- Fix for an undefined variable in error msg related to shape_by_conn [#1799](https://github.com/OpenMDAO/OpenMDAO/pull/1799)
- Fixed issue where resid_tol failed with vectorized resids [#1804](https://github.com/OpenMDAO/OpenMDAO/pull/1804)
- Only raise distributed variable errors when MPI comm size > 1 [#1814](https://github.com/OpenMDAO/OpenMDAO/pull/1814)
- Fixed shape bug in DVs when indices were used [#1815](https://github.com/OpenMDAO/OpenMDAO/pull/1815)
- Make get_var_meta private, and fix a test failure introduced from the latest scipy. [#1819](https://github.com/OpenMDAO/OpenMDAO/pull/1819)

## Miscellaneous:

- Added new logos to docs [#1806](https://github.com/OpenMDAO/OpenMDAO/pull/1806)
- Fixed dead link in NonlinearBlockGS docs [#1810](https://github.com/OpenMDAO/OpenMDAO/pull/1810)
- Correct the very short "input + output" example to have both an input and an output. [#1812](https://github.com/OpenMDAO/OpenMDAO/pull/1812)
- Fixed flag for pip --upgrade in the README. [#1826](https://github.com/OpenMDAO/OpenMDAO/pull/1826)
- fix for change in sphinx-doc v3.4.0 (PR 8445) [#1827](https://github.com/OpenMDAO/OpenMDAO/pull/1827)

**********************************
# Release Notes for OpenMDAO 3.5.0

December 04, 2020

OpenMDAO 3.5.0 adds the ability for users to complex-step across an OpenMDAO model externally,
as well as a few performance tweaks.

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- Allow user to complex step across a Problem. [#1777](https://github.com/OpenMDAO/OpenMDAO/pull/1777)
- Internal refactor of vector to have real and complex step modes share memory. [#1778](https://github.com/OpenMDAO/OpenMDAO/pull/1778)
- Fixed deprecation warning when user passed a pandas dataframe to discrete input [#1780](https://github.com/OpenMDAO/OpenMDAO/pull/1780)
- Added a 'get_remote' arg to compute_totals [#1783](https://github.com/OpenMDAO/OpenMDAO/pull/1783)

## Bug Fixes:

- Fixed setup() memory leak [#1782](https://github.com/OpenMDAO/OpenMDAO/pull/1782)
- Fixed an indexing bug dealing with src_indices in view_connections [#1788](https://github.com/OpenMDAO/OpenMDAO/pull/1788)

## Miscellaneous:
- Rearranged an mpi test and added fwd test [#1781](https://github.com/OpenMDAO/OpenMDAO/pull/1781)

**********************************
# Release Notes for OpenMDAO 3.4.1

November 13, 2020

OpenMDAO 3.4.1 contains mostly bug fixes, and adds a complex-compatible
two-argument arctangent function.

PR #1760 allows multiple sets of src_indices to be given to connections.
Previously, if an input was promoted using some set of src_indices, one could not connect an output to it using another set of src_indices.
This difference in behavior has been fixed.

## Backwards Incompatible API Changes:

- None

## Backwards Incompatible NON-API Changes:

- None

## New Features:

- src_indices can now be applied at multiple levels. #1760
- Added complex safe arctan2 to utils.cs_safe and to the functions available in ExecComp. #1759
- Current value appears in N2 node info panel instead of initial value. #1755
- Implemented non-modal, multi-capable node info panels in the N2 for viewing multiple data values at once. #1744

## Bug Fixes:

- Fix for bug in parallel setup in version 3.4  #1765
- Added residuals_tol logic to filter out by residual tolerance specified by the user in list_outputs. #1757

## Miscellaneous:
- None

**********************************
# Release Notes for OpenMDAO 3.4.0

October 01, 2020

OpenMDAO 3.4.0 adds an experimental feature that allows inputs to be
shaped based upon their source.  We're still testing this feature but we
encourage users to try it out and see if it works for their use cases.

## Backwards Incompatible API Changes:

- list_outputs will now return the system-relative promoted path of outputs
- list_inputs will now return the system-relative absolute path of inputs

## Backwards Incompatible NON-API Changes:

- Refactor of internal data structures and some cleanups. #1693

## New Features:

- Implementation for POEM_022 - Determining variable shape at runtime based on connections #1671
- AnalysisErrors reached during optimization now produce noisy warnings in pyOptSparseDriver. #1672
- Added check to optionally hide noisy AutoIVC warnings #1680
- Errors in user-defined methods (e.g. compute, apply_linear, etc.) now report the class and pathname where the error occurred. #1697
- Auto-ivc component visible again in N2, and connections sourced from it are now highlighted #1698

## Bug Fixes:

- Added support for distributed design variables in get_design_vars #1659
- Fixed a bug in pyoptsparse where, on certain Windows setups, the signal package may not have SIGUSR1 defined and the user gets an AttributeError when instantiating the Driver. #1675
- Fix bug where the N2 was gathering options that are not recordable. #1676
- Add support for Nan values in the N2 diagram #1677
- Fixed N2 testing code to detect console errors and added regression test for nan value bug in N2 #1679
- Fixed issue with case recording on a DOEDriver with a parallel model where it did not record all remote variables. #1689
- Fixed a bug where equivalent units promoted to the same name were requiring set_input_defaults unnecessarily. #1690
- Added some improvements in the sparsity of derivatives for ExecComps with multiple expressions #1699
- Connection of unitless variables is more reliable for automatically generated units #1704

## Miscellaneous:
- Added declaration for distributed design variables to the `supports` dictionary. #1678
- Added miscellaneous speedups for models with large numbers of inputs. #1686
- Change calls to super to use Python3 syntax. #1695



**********************************
# Release Notes for OpenMDAO 3.3.0

September 04, 2020

OpenMDAO 3.3.0 features some changes to the setup/configure stack that
are intended to make it easier to implement complex models in OpenMDAO.

The new group method `get_io_metadata` is available from the `configure`
method of Groups.  During setup, a Group's configure method is run
after the setup methods of all children have been run.
The `get_io_metadata` method allows one to inquire about the inputs and outputs
within the Group and its descendents.  For instance, it can be used to find the names,
units, and shapes of inputs and outputs in the descendent components of a Group.

A new Differential Evolution driver has been added.
This driver is for use on problems with continuous design variables,
and is roughly 3x faster than the existing Simple GA Driver.

## Backwards Incompatible API Changes:

- list_outputs will now return the system-relative promoted path of outputs
- list_inputs will now return the system-relative absolute path of inputs

## Backwards Incompatible NON-API Changes:

None

## New Features:

- Added more information to the node info window in the n2. #1610
- Removed warning when recording deprecated options in viewer data. #1613
- <POEM 029> Adds get_io_metadata method to retrieve metadata of underlying inputs and outputs. #1618
- Internal definition of undefined inputs is now managed with an _UNDEFINED constant in openmdao.core.constants. #1622
- N2 code getting tree dict updated to use _UNDEFINED constant. #1623
- When encountering an AnalysisError, drivers will now indicate which component raised the error. #1650
- Differential Evolution driver added. #1662
- <POEM 031> Added Aitken Relaxation to the Linear Block Gauss-Seidel solver. #1663
- Tagging capability added to AddSubtractComp #1664

## Bug Fixes:

- Fix for a bug where design variables declared in a subsystem are not set up correctly. #1604
- Fix for Keyerror when debug printing pyoptsparse derivatives with auto_ivc design vars. #1605
- Fix for a bug in add_objective/add_constraint when adding using an input variable name #1616
- Fixed pyoptsparse sparse specification for auto_ivc #1619
- Fixed a bug where setting value with units on a simple component model would fail #1626
- Fix for problem with view_connections when model has discrete variables #1627
- Case recorders now save model options correctly if run_driver is called more than once. #1635
- Added logic to stop error being raised if promotes '*' is used and no matches are found. #1636
- Fixed mistake in error message: set_input_defaults expects keyword val not value. #1638
- Fix for unserializable object failure when running n2. #1639
- Fix for typo in handling of flat_src_indices. #1642
- Fix for problem with src_indices applied during promotes called from parent when multiple subsystem inputs are promoted to the same name. #1645
- Fix for issue with calling promotes on descendants that are not direct children. #1647
- Clarified deprecation warnings for IndepVarComp args. #1649
- Fix to avoid building ParOpt on travis without MPI #1652
- Fixed a bug in the accuracy of SimpleGA Driver that was causing issues on CI. #
- Added a new iteration counter for apply_nonlinear to address an issue with counting iterations. #1656

## Miscellaneous:

- Added some knobs to the N2 pre-collapsing functionality. #1614
- Rewrote the unconnected input check to work as originally intended in the auto_ivc environment. #1658
- Added error checks for a couple of get_val corner cases, plus some cleanups. #1660


**********************************
# Release Notes for OpenMDAO 3.2.1

August 07, 2020

OpenMDAO 3.2.1 is a minor update intended to address issues introduced in 3.2.0.

On the user-facing side, there are continuing improvements to the N2 visualization tool.
Version 3.2.0 introduced the ability to use `om.slicer` to specify indices and src_indices via slices.  This update now allows the Ellipsis (`...`) in the specification of slices, which should make connecting subsets of multidimensional outputs much simpler.
Nonlinear solvers also now have the ability to detect stalls.

## Backwards Incompatible API Changes:

- Removed unused args from IndepVarComp.add_output #1576

## Backwards Incompatible NON-API Changes:


## New Features:

- Pinned N2 arrows are now transitioned between updates #1563
- Update vector API to eliminate the need to access internal vector data structures directly. This is a good idea in general but is mandatory for nocopy transfers, where the internal '_data' array in input vectors no longer contains storage for all of the variables. #1567
- Support for ellipsis objects in om.Slicer #1564
- Added Stall Detection to the nonlinear solvers. #1574

## Bug Fixes:

- Reworked error/warning behavior for set_input_defaults so that ambiguities resolved at a higher level trigger a warning instead of an error. #1568
- The N2 code and several areas of the docs still referenced param/unknown terms instead of input/output. These were updated, and a few other areas of N2 code were cleaned up as well. #1570
- An error message is now raised if set_val is called before setup. #1578
- Calls made to set_input_defaults inside of the configure method are no longer ignored. #1583
- When multiple inputs promoted to the same name were explicitly connected to an output, a units ambiguity error was generated even if all of the inputs had the same units. #1587
- Fixed bug in directional derivatives of implicit states when checking partials on a matrix-free component. #1589
- Allow BalanceComp I/O to be sized from rhs_val if val is unavailable #1591
- Fixed bug in group promotes with input src_indices being ignored. #1595

## Miscellaneous:

- Multiple versions of the TLDR Paraboloid example were consolidated #1555
- Fix for test failure on AppVeyor. Compare against Numpy integer datatype. #1586

**********************************
# Release Notes for OpenMDAO 3.2.0

July 21, 2020

OpenMDAO 3.2.0 introduces significant changes in the way OpenMDAO works.
The primary change is that the manual creation of IndepVarComp outputs is no longer required because OpenMDAO will create them for you in the background.
This was done in a backwards compatible way so that old models will still run and you can still use IndepVarComps if you want to.
However, in the vast majority of cases, you don't need to manually create either the IndepVarComp component or add outputs to it anymore.

This feature aids in creating modular systems. Previously, there was always debate as to whether a system should "own" its own IndepVarComp.
Doing so, however, meant that the outputs of that IVC couldn't be passed in externally without changing the system.
This is no longer the case.
Now any inputs that remain unconnected at the end of the problem setup sequence will be connected to special automatic IndepVarComp outputs that are addressable using the pathname of the inputs.
We have updated the docs to use the new style where IndepVarComps are not manually created. We now consider it best practice not to manually create IndepVarComps in the vast majority of cases.

Another new feature is the openmdao.api.slicer which helps specify src_indices for connections or indices for design variables, objectives, and constraints.
This is intended to allow the user to easily connect portions of an output to an input (such as selecting an individual column from a matrix, for instance).
The old method of providing an explicit list of indices should still work. However, the new slicer gives greater functionality since it allows for the use of general slicing syntax such as `om.slicer[0:10:1, :]`.
Using the slicer object is now considered the new best coding practice for giving src_indices or indices arguments.

We hope these changes will reduce the development burden on our users.
As this is a significant change, some issues may have slipped through our testing, and any feedback is always welcomed via issues on the GitHub repository.

## Backwards Incompatible API Changes:

- Fix a typo in user_terminate_signal option, deprecated the old. #1469
- Remove support for factorial function in ExecComp. #1483

## Backwards Incompatible NON-API Changes:

- _all_subsystem_iter has been removed.  Users should use the systems_iter method instead.

## New Features:

- N2 viewer changes to improve performance. #1475
- Local table of contents (navigation) added to docs sidebar. #1477
- N2 now uses coloring info by default to show dependence in each component. #1478
- Added test to capture error message when running in parallel with non distributed components. #1484
- N2 adds a spinner to give the user an indication when it isn't finished rendering. #1485
- All case recorder files now always contain system options information about all systems in the model. #1486
- Model data now compressed when saved in N2 HTML file. #1490
- Added support for om.slicer as a way to pass in slices to src_indices/indices arguments in add_design_var, add_response, add_constraint, promotes, and connect. #1491
- Added flag for `under_approx` to let the user know when a system is operating under any derivative approximation scheme, and a new counter `iter_count_without_approx`. #1492
- Allow the linear algebra components (DotProductComp, CrossProductComp, MatrixVectorProductComp, VectorMagnitudeComp) to each perform multiple calculations. #1503
- Automatically add a single, user-hidden, top-level IndepVarComp to provide outputs for every unconnected input in the model. #1539

## Bug Fixes:

- Fix bug where exception was raised while printing bounds violations via "print_bound_enforce" option on linesearch if one side of an output was unbounded. #1466
- Fixed an exception when using AddSubtractComp constructor instead of its add_equation method. #1474
- Minor fixes for Appveyor CI. #1495
- IndepVarComp did not use the options mechanism like other Components, which was an issue for a user that wanted to subclass it with additional options. #1536
- Problem.record() provides a useful error message if called before final_setup. #1545
- Fixed a bug that was obliterating options passed to BalanceComp, and added tests for better coverage. #1546
- Added quotes to install command in docs to prevent problems in some shell environments. #1547

**********************************
# Release Notes for OpenMDAO 3.1.1

June 12, 2020

OpenMDAO 3.1.1 is a periodic release of OpenMDAO.

This update addresses several issues with distributed models (thanks to @bbrelje) and more improvements to the N2 diagram.

## Backwards Incompatible API Changes:

None

## Backwards Incompatible NON-API Changes:

- Renamed `_post_configure` to `_config_check`, and will no longer support adding inputs/outputs after configure. Any code which previously cached inputs/outputs to be added after configure should now do so directly. #1385

## New Features:

- An error is now raised if a component has a 0-length array #1391
- BoundsEnforceLS linesearch no longer warns if bounds are not set #1393
- Added SVG icons for the N2 toolbar. #1394
- Added method signature for add_equation to the AddSubtractComp feature doc #1395
- Added recording of the top level solver abs_err and rel_err to the case recording of Problem #1398
- Added support for group approximation across distributed components in certain cases. #1402
- The `Group.promotes` method now supports specification of `src_indices`. #1408
- OpenMDAO now warns the user about out of order parallel components and recommends the use of a NonlinearBlockJac to converge the components in a parallel group. #1412
- Updated docs for options dictionary to include example for `check_valid` argument. #1417
- Added support for response indices on distributed variables. #1426
- Raise a RuntimeError rather than excluding pyOptSparseDriver from the API when pyoptsparse is not installed or not installed properly. #1427
- Added Problem source to list_cases #1428
- Integrated IPOPT into CI testing #1431
- Added CI Support for SNOPT 7.7 and PyoptSparse 2.1.0 #1435
- Also control importing of petsc4py with the use of OPENMDAO_REQUIRE_MPI #1445
- Added `out_stream` option to CaseReader list_* methods #1446
- Added tests using DOE and GA driver with distributed driver responses . #1450
- `guess_nonlinear` now works with NonlinearBlockGS #1452
- User can specify units for KSComp inputs and outputs #1455

## Bug Fixes:

- Improved several N2 resizing issues #1386
- Fixed a bug when approximating totals on a group that caused derivatives to be incorrect if a component under the group had partials declared with the 'val' argument. #1392
- Fixed N2 search autocomplete appending '.' to results #1399
- Allow partials on distributed components with zero-length inputs/outputs on some processors #1400
- Approximated totals now work for objectives in parallel groups #1404
- Distributed outputs as driver responses are now supported #1402
- The N2 home button now restores the diagram to its original state #1409
- Redundant calls no longer made to the matrix-free API when running under parallel derivative coloring (for fan-out parallel problems). #1413
- Fix for distributed components over-allocating processors #1416
- Fixed N2 toolbar icons overlapping when resized; compacted toolbar #1423
- Fixed collapsing the zoomed element's parent, as well as other collapse/search bugs #1430
- Fixed bug during (second) setup. #1447
- Fixed an out-of-order warning that should not have raised a warning #1451

**********************************
# Release Notes for OpenMDAO 3.1.0

May 01, 2020

OpenMDAO 3.1.0 is a periodic release of OpenMDAO.
This release features more uniformity in recording options of Problem, Driver, System, and Solver.
It adds more capability to the Problem recorder for when users only wish to record the final state of the model rather than iteration-by-iteration.
There have been numerous updates relating to the N2 viewer and distributed components.

## Backwards Incompatible API Changes:

- <POEM001> Updates the definition of light year (ly) to the IAU definition and adds units for astronomical units (au) and parsec (pc).  #1204
- <POEM014> Built-in XDSM viewer removed from OpenMDAO and is now supported as an external plugin. #1240
- assert_rel_error deprecated replaced with assert_near_equal. #1260 #1264
- <POEM017> Adds ability to specify units on design variables, constraints, and objectives. #1265
- <POEM013> convert_units and unit_conversion added to openmdao.api. #1267
- <POEM019> Fixed various issues with directional derivatives. #1314
- Renamed Problem.record_iteration to Problem.record. #1355
- Case reader `system_metadata` deprecated and replaced by `system_options`. #1271 #1273

## Backwards Incompatible NON-API Changes:

- N2 viewer no longer treats colons in variable names as special separators. #1275

## New Features:

- Enabled certain command-line debugging functions to work with problems embedded in tests. #1222
- Added default opt_settings for IPOPT and added a demonstration of the sellar problem using IPOPT via pyoptsparse. #1234
- compute_total_coloring can now be called with `of` and `wrt` lists rather than just on desvars and responses. #1241
- Added ability to deprecate options in OptionsDictionary. #1253
- Improved reporting of ill-conditioned Jacobians in DirectSolver. #1192
- We can use the directional derivative for check_partials derivative calculation of a matrix-free subjacobian. #1274
- DOEDriver now supports discrete variables. #1293
- Added an option 'record_derivatives' to Problem and then provided a way to access this information via a case reader. #1281
- Added --version command to the command line interface. #1300
- Added recording of inputs, outputs, and residuals to Problem. Add recording of outputs and residuals to Driver. #1311
- Raise error if DirectSolver or BroydenSolver are above a parallel group or distributed component. #1321
- Added option to KSComp to automatically add a corresponding constraint to the optimization. #1323
- set_solver_print is now a public method on System. #1325
- Added/updated docs for Group promotes() method. #1326
- Users are now prevented from adding objective or constraints on distributed components.  This is a temporary fix until a more comprehensive solution is implemented. #1333
- Bounds arrays are now only allocated when required by the linesearch, saving signficant memory for very large models. #1345
- The N2 info panel now displays both the absolute and promoted names of variables. #1309

## Bug Fixes:

- Fixed a bug where dynamic coloring was not updated when doing subsequent setup calls. #1233
- Fixed some output formatting issues in check_totals. #1258 #1259
- Fixed a bug that occurred when a jacobian was filled with an incorrect shape. #1261
- Fixed a bug in the Akima spline that resulted when using 4 points to define the spline. #1263
- Fixed a bug where a driver's response indices were being changed during total derivative computation. #1288
- Skip decorators are now correctly handled when running doc tests. #1310
- Cleaned up the feature documentation for MatrixVectorProductComp. #1320
- Fixed an MPI hang when using DirectSolver on a serial model run on multiple procs. #1329
- Fixed FD derivatives on distributed components. #1337
- Fixed bug in options passing for BSplineComp which was causing hangs. #1338
- Fixed a bug for case where src_indices are declared for a 1D source, and are given as a flat list with flat_src_indices set to False. If any entry beyond the first were out-of-bounds, no exception was being raised. #1347
- Correctly raise connection error in mpi when src_indices are out-of-bounds. #1353
- Fix for a hang when setting up a distributed comp with flat_src_indices. #1353
- Fixed a bug where driver `supports` options could be overridden by the user. #1358
- Fixed a bug in CaseRecorder that was causing an error if a variable name contained a comma. #1380
- Fixed sizing issues for the N2 diagram.
- Fixed a bug that was preventing the N2 diagram from displaying in the event of a connection error. #1194
- Fixed a missing image in the N2 diagram and updated the legend. #1324
- Fixed a bug in rendering when a selected connection contained a variable out of the current scope. #1335
- Fixed differences in rendering an N2 from a recorded file vs an in-memory model. #1299

**********************************
# Release Notes for OpenMDAO 3.0.0

March 05, 2020

OpenMDAO 3.0.0 is the first version of OpenMDAO to drop support for Python 2.7.  Going forward,
we will support Python >= 3.6.  Functionally, 3.0.0 is identical to 2.10.1 with the exception
that long-standing deprecations have been removed and will now result in errors.

When upgrading to OpenMDAO 3.0.0, users should
1. Get their models working with version 2.10.1
2. Make necessary changes to remove any OpenMDAO-specific deprecation warnings
3. Upgrade to OpenMDAO 3.0.0 and verify that their models are working as expected.


## Backwards Incompatible API Changes:

The following are deprecated functionality since 2.0 that has been officially removed as of version 3.0.0:

- <POEM 004> AkimaSplineComp and BsplineComp have been **removed**, replaced with SplineComp.

- <POEM 008> The user is now **required** to set a value for the solver option `solve_subsystems`
    on Newton and Broyden solvers. Previously the default was `False`, but you would get
    a deprecation warning if this value was not explicitly set.

- The class for the PETSc linear solver `PetscKSP` is renamed `PetscKrylov`.

- The class for the Scipy linear solver `ScipyIterativeSolver` is renamed `ScipyKrylov`.

- The `NonLinearRunOnce` solver is now `NonlinearRunOnce`.

- The `FloatKrigingSurrogate` is now `KrigingSurrogate`.

- Optimizer `ScipyOptimizer` is now `ScipyOptimizeDriver`.

- API function and CLI command `view_model` are renamed `n2`.

- Component `ExternalCode` is renamed `ExternalCodeComp`.

- Component `KSComponent` is renamed `KSComp`.

- Component `MetaModelStructured` is renamed `MetaModelStructuredComp`.

- Component `MetaModel` is renamed `MetaModelUnStructuredComp`.

- Component `MultiFiMetaModel` is renamed `MultiFiMetaModelUnStructuredComp`.

- Case attribute `iteration_coordinate` is renamed `name`.

- Solver option `err_on_maxiter` is renamed `err_on_non_converge`.

- Solver attribute `preconditioner` is renamed `precon`.

- Nonlinear solver option `reraise_child_analysiserror` now defaults to False.

- BroydenSolver and NewtonSolver linesearch now defaults to BoundsEnforceLS.

- OptionsDictionary option argument `_type` is renamed `types`.

- Component attribute `distributed` has been changed to an option.

- The attribute `root` of Problem is renamed `model`.

- Group attribute `nl_solver` is renamed `nonlinear_solver`.

- Group attribute `ln_solver` is renamed `linear_solver`.

- System attribute `metadata` is renamed `options`.

- `units = 'unitless'` is removed.  Use `units = None` instead.

- NewtonSolver attribute `line_search` is now `linesearch`.

- Multi-variable specification via list or tuple to IndepVarComp is now invalid. Use add_output for each variable instead.

- Driver method `set_simul_deriv_color` is removed. Use `use_fixed_coloring` instead.

- Problem setup method argument `vector_class` removed. Use `distributed_vector_class` instead.

- pyOptSparseDriver method `dynamic_simul_derivs` removed. Use `declare_coloring` instead.

## Backwards Incompatible NON-API Changes:

Note: These changes are not technically API related, but
still may cause your results to differ when upgrading.

- <POEM 012> The old implementation of KrigingSurrogate was hard coded to the
  `gesdd` method for inverses. The method is now an option, but we've changed
  the default to `gesvd` because its more numerically stable.
  This might introduce slight numerical changes to the Kriging fits.

## New Features:

- None


## Bug Fixes:
- None

***********************************
# Release Notes for OpenMDAO 2.10.1

March 03, 2020

## Backwards Incompatible API Changes:

None

## Backwards Incompatible NON-API Changes:

None

## New Features:

None

## Bug Fixes:
- Fixed a bug that caused errors in jacobian values in certain models when computing derivatives in reverse mode under MPI.

***********************************
# Release Notes for OpenMDAO 2.10.0

February 27, 2020

Note: This is the last release of OpenMDAO 2.X. Updating to this release will be a
critical step in preparing for the OpenMDAO 3.X releases


## Backwards Incompatible API Changes:

- <POEM 004> AkimaSplineComp and BsplineComp have been deprecated, replaced with SplineComp

- <POEM 008>
  - The user is now required to set a value for the solver option `solve_subsystems`
    on Newton and Broyden solvers. Previously the default was `False`, but you will now get
    a deprecation warning if this value is not explicitly set.

- Specification of `includes` and `excludes` for solver case recording options
  has been changed to use promoted names relative to the location of that solver in the model.

## Backwards Incompatible NON-API Changes:

Note: These changes are not technically API related, but
still may cause your results to differ when upgrading.

- <POEM 012> The old implementation of KrigingSurrogate was hard coded to the
  `gesdd` method for inverses. The method is now an option, but we've changed
  the default to `gesvd` because its more numerically stable.
  This might introduce slight numerical changes to the Kriging fits.

- Refactor of how reverse mode derivative solves work for parallel components
  that may require the removal of reduce calls in some components that were
  needed previously

- Change to the way SimpleGA does crossover to be more correct (was basically just mutuation before)


## New Features:

- <POEM 002> users can now manually terminate an optimization using operating system signals

- <POEM 003>
  - users can now add I/O, connections, and promotions in configure
  - new API method added to groups to allow promotions after a subsystem has already been added

- <POEM 004> SplineComp was added to the standard component library,
  and you can also import the interpolation algorithms to use in your own components

- <POEM 005> OpenMDAO plugin system has been defined, so users can now publish their own plugins on github.
  several utilities added to openmdao command line tools related to plugins

- <POEM 007> ExternalCodeComp and ExternalCodeImplicitComp can now accept strings
  (previously a lists of strings was required) for `command`, `command_apply`, and `command_solve`.

- <POEM 010> User can now mark some options as `recordable=False` as an alternative to
  using `system.recording_options['options_exclude']`

- <POEM 012> KrigingSurrogate now has a new option `lapack_driver` to determine how an inverse is computed
  The original implementation used a default `gesdd` method, but we've changed to `gesvd`.

- Slight improvements to the metamodel viewer output

- Improvement to the bidirectional Jacobian coloring so it will fall back to
  pure forward or reverse if thats faster

- Users can now set the shape for outputs of `BalanceComp` and `EqConstraintsComp`

- Improvements to `debug_print` for driver related to reporting which derivatives
  are being computed when coloring is active

- The N2 viewer now works for models that are run in parallel (i.e. if you're using mpi to call python)

- `list_inputs` and `list_outputs` both have arguments for including local_size and
  global_size of distributed outputs in their reports


## Bug Fixes:
- Fixed a hang in SimpleGA driver related to mpi calls
- Fixed a bug in SimpleGA related to setting a vector of constraints
- Various bug-fixes to allow running with Python 3.8
- Fixed a bug in ScipyOptimizer/Cobyla related to objective and dv scaling
- Corrected bug preventing the user from passing a list to `set_val` when the variable is an array

***********************************
# Release Notes for OpenMDAO 2.9.1

October 8, 2019

2.9.1 is a quick patch release to correct a couple of issues:

## Bug Fixes:
- The previous release inadvertantly changed the default "bounds_enforce" option on the BoundsEnforce
  line search to "vector".  This release restores the default to the originally intended "scalar".
- The entry point for the `web_view` utility function was fixed. (Thank you Nicholas Bollweg)
- Fixed a bug that prevented model reconfigurability in certain situations.
- Fixed a missing `sqrt` in the documentation for the Hohmann example.
- Fixed a bug that prevented proper fallback from bidirectional coloring to unidirectional coloring
  in certain cases where the bidirectional coloring was worse than the unidirectional coloring.

## New Features:
- Small improvements were made to the MetaModel viewer, along with some additional testing.


***********************************
# Release Notes for OpenMDAO 2.9.0

October 1, 2019

## New Features:

- better detection of when you're running under MPI, and new environment variable to forcibly disable MPI
- users can now issue connections from within the `configure` method on group
  (this is useful if you wanted to be able to interrogate your children before issuing connections)
- significant overhead reduction due to switching from 'np.add.at' to 'np.bincount' for some matrix-vector
  products and data transfers.

- `openmdao` command line tool:
    - new `openmdao scaffold` command line tool to quickly bootstrap component and group files
    - `openmdao summary` command gives more data including number of constraints
    - `openmdao tree` command now uses different colors for implicit and explicit components and
      includes sizes of inputs and outputs
    - the `openmdao --help` tool gives better formatted help now

- CaseRecording:
    - Case objects now have a `name` attribute to make identifying them simpler
    - Case objects now support __getitem__ (i.e. <case>[<some_var>]) and the
      get_val/set_val methods to directly mimic the problem interface
    - list_inputs and list_outputs methods on Case objects now support optional includes and excludes patterns

- Documentation:
    - added documentation for the list_inputs and list_outputs method on the Case object
    - added example use of implicit component for add_discrete_input docs
    - some minor cleanup to the cantilever beam optimization example to remove some unused code

- Derivatives:
    - slightly different method of computing the total derivative sparsity pattern has been implemented
      that should be a bit more robust (but YMMV)
    - the partials object passed into `linearize` and `compute_partials` methods on implicit
      and explicit component respectively can now be iterated on like a true dictionary

- Solvers:
    - a true Goldstein condition was added to the ArmijoGoldstein line search
      (you can now choose if you want Armijo or Goldstein) *** Peter Onodi ***
    - DirectSolver now works under MPI
      (but be warned that it might be very slow to use it this way, because it does a lot of MPI communication!!!)
    - BroydenSolver now works in parallel
    - improved error message when you have a nonconverged solver
    - improved error message when solver failure is due to Nan or Inf

- Components:
    - list_inputs and list_outputs methods on System objects now support optional includes and excludes patterns
    - variables can now have tags added as additional meta-data when they are declared,
      which can then be used to filter the output from list_inputs and list_ouputs
    - significant speed improvements and increased surrogate options for StructuredMetaModel
    - improved error message when required options are not provided to a component during instantiation
    - user gets a clear error msg if they try to use `np.` or `numpy.` namespaces inside ExecComp strings
    - in the declare_coloring method, a threshold can now be set such that the generated coloring must improve
      things at least as much as the given percentage or the coloring will not be used. This can happen in cases
      where multiple instances of the same component class appear in a given model and each instance can potentially
      generate a different sparsity which results in a different coloring.

- Problem
    - user can set specific slices of variables using the set_val method on problem
    - added problem.compute_jacvec_prod function for matrix-free total derivative products.
      Useful for wrapping for loops around an OpenMDAO problem and propagating derivatives through it.

- Visualization
    - minor reformatting of the N2 menu to make better use of vertical screen space
    - new visualziation tool for examining the surrogates in StructuredMetaModelComp and UnstructuredMetaModelComp
    - improved `openmdao view_connections` functionality for better filtering and toggling between
      promoted and absolute names
    - component names can now optionally be shown on the diagonal for XDSM diagrams *** Peter Onodi ***

## Backwards Incompatible API Changes:
- `openmdao view_model` has been deprecated, use `openmdao n2` instead
- `vectorize` argument to ExecComp has been deprecated, use `has_diag_partials` instead
- changed NewtonSolver option from `err_on_maxiter` to `err_on_non_converge` (old option deprecated)
- in StructuredMetamodel, original methods 'slinear', 'cubic', 'quintic' renamed to 'scipy_linear', 'scipy_cubic', 'scipy_quintic';
  new methods 'linear' and 'cubic' have been added that are faster python implementations. 'quintic' is no longer used.

## Bug Fixes:
- `prom_name=True` now works with list_outputs on CaseReader (it was broken before)
- fixed a corner case where N2 diagram wasn't listing certain variables as connected, even though they were
- fixed a bug in check_totals when the FD-norm is zero
- fixed corner case bug where assembled jacobians for implicit components were not working correctly
- fixed a problem with Aitken acceleration in parallel for NonlinearBlockGaussSeidel solver
- fixed DOE driver bug where vars were recorded in driver_scaled form.
- discrete variables are now recorded
- list_outputs/list_inputs on a Case now lists in Execution order, similarly to the System methods
- fixed a bug where the derivatives calculated with complex step around a model with a BroydenSolver were wrong.
- fixed a bug in the coloring config check

***********************************
# Release Notes for OpenMDAO 2.8.0

June 27, 2019

## Bug Fixes:
- Fixed a bug in PETScVector norm calculation, which was totally wrong for serial models combined
  with distributed ones
- Fixed a bug with the solver debug_print option when output file already existed
- Fixed the incorrect Shockley diode equation in the Circuit example
- Fixed a few small bugs in group level FD

## New Features:
- Stopped reporting a warning for a corner case regarding promoted inputs that are connected inside
  their owning group, because everyone hated it!
- Optional normalization of input variables to multifi_cokriging
- New matplotlib based sparsity matrix viewer for coloring of partial and total derivatives
- Preferred import style now changed to `import openmdao.api as om`
- Discrete variables now show up when calling the list_input/list_output functions
- Discrete variables now show up in view_model
- ScipyOptimizeDriver now raises an exception when the objective is missing
- A legend can be optionally added to the XDSM diagram. Not shown by default.
  *** contributed by Peter Onodi ***

***********************************
# Release Notes for OpenMDAO 2.7.1

May 30, 2019

2.7.1 is a quick patch release to correct/update the 2.7.0 release notes.

***********************************
# Release Notes for OpenMDAO 2.7.0

May 28, 2019

## New Features:

- You can now define guess_nonlinear method at the group level
- New documentation added about the N2 diagram usage
- Significant improvement to documentation search functionality
  (by default, only searches the feature docs and user guide now)

- Derivatives:
    - Improved support for full-model complex-step when models have guess_nonlinear methods defined
    - **Experimental** FD and CS based coloring methods for partial derivative approximation
      Valuable for efficiently using FD/CS on vectorized (or very sparse) components

- Solvers:
    - `Solver failed to converge` message now includes solver path name to make it more clear what failed
    - Improved pathname information in the singular matrix error from DirectSolver
    - Directsolver has an improved error message when it detects identical rows or columns in Jacobian
    - NonlinearGaussSeidel solver now accounts for residual scaling in its convergence criterion
    - New naming scheme for solver debug print files (the old scheme was making names so long it caused OSErrors)

- Components:
    - ExecComp now allows unit=<something> and shape=<something> arguments that apply to all variables in the expression
    - New AkimaSpline component with derivatives with respect to training data inputs

- Visualization
    - Several improvements for the N2 diagram for large models
    - N2 diagram html files have been reduced in size significantly
    - `openmdao view_model` command line utility now supports case record database files

- (Experimental) Automatic XDSM generator (using either Latex with pyXDSM or html with XDSMjs)
  *** contributed by Peter Onodi ***
  *** uses XDSMjs v0.6.0 by Rémi Lafage (https://github.com/OneraHub/XDSMjs) ***

## Backwards Incompatible API Changes:
- New APIs for total derivative coloring that are more consistent with partial derivative coloring
  (previous APIs are deprecated and coloring files generated with the previous API will not work)
- The API for providing a guess function to the BalanceComp has changed.
  guess_function is now passed into BalanceComp as an init argument
- Changed the N2 diagram json data formatting to make the file size smaller
  You can't use older case record databases to generate an N2 diagram with latest version
- All component methods related to execution now include `discrete_inputs` and `discrete_outputs` arguments
  when a component is defined with discrete i/o. (if no discrete i/o is defined, the API remains unchanged)
  (includes `solve_nonlinear`, `apply_nonlinear`, `linearize`, `apply_linear`, `compute`, `compute_jac_vec_product`, `guess_nonlinear`)
- The internal Driver API has changed, a driver should execute the model with `run_solve_nonlinear` to ensure that proper scaling operations occur

## Bug Fixes:
- CaseRecorder was reporting incorrect values of scaled variables (analysis was correct, only case record output was wrong)
- the problem level `record_iteration` method was not properly respecting the `includes` specification
- ExecComp problem when vectorize=True, but only shape was defined.
- Incorrect memory allocation in parallel components when local size of output went to 0
- Multidimensional `src_indices` were not working correctly with assembled Jacobians
- Fixed problem with genetic algorithm not working with vector design variables *** contributed by jennirinker ***
- Fixed incompatibility with mpich mpi library causing "PMPI_Allgather(945).: Buffers must not be aliased" error *** fzhale and nbons ***

***********************************
# Release Notes for OpenMDAO 2.6.0

February 22, 2018

## New Features:
- MetaModelStructured will detect NaN in requested sample and print a readable message.
- ScipyOptimizeDriver now supports Hessian calculation option for optimizers that use it.
- User can specify src_indices that have duplicates or have two inputs on a single component connected to the same output, and still have CSC Jacobian work.
- User can get/set problem values in a straightforward manner: prob['var'] = 2., etc. even when running in parallel.
    - Problem 'get' access to distributed variables will raise an exception since it isn't clear what behavior is expected,
      i.e. should prob['comp.x'] return the full distributed variable or just the local part.
- Directsolver has an improved error message when it detects identical rows or columns in Jacobian.
- The NonlinearBlockGS solver has been updated with a less expensive implementation that does not call the compute method of Explicit components as many times.
- User can request a directional-derivative check (similar to SNOPTs built-in level 0 check) for check_partials.
- check_partials with compact_print will now always show all check pairs.
- The N^2 diagram (from `openmdao view_model`) now shows the solver hierarchy.
- KSComp has an improved, vectorized implementation.
- list_inputs now includes a 'shape' argument.
- User can generate an XDSM from a model (`openmdao xdsm`).
- User can set `units=<something>` for an execcomp, when all variables have the same units.

## Backwards Incompatible API Changes:
- The default bounds enforcement for BoundsEnforceLS is now 'scalar' (was 'vector')
- Direct solver will now use 'assemble_jac=True' by default
- Recording options 'includes' and 'excludes' now use promoted names for outputs (absolute path names are still used for inputs)
- FloatKrigingSurrogate has been deprecated since it does not provide any unique functionality.
- FloatMultifiKrigingSurrogate has been deleted because it was never used, was incorrectly implemented, and provides no new functionality.

##  Bug Fixes:
- Complex-step around Newton+DirectSolver now works with assembled Jacobians.
- Armijolinesearch implementation was incorrect when used with solve_subsystems. The implementation is now correct.

***********************************
# Release Notes for OpenMDAO 2.5.0

October 31, 2018

## New Features:
- list_outputs() method now includes a `prom_name` argument to include the promoted name in the printed output (Thanks John Jasa!).
- N2 viewer now includes tool tip (hover over) showing the promoted name of any variable.
- Improved error msg when building sparse partials with duplicate col/row entries.
- You can now build the docs without MPI/PETSc installed (you will get warnings, but no longer errors).
- Major internal refactor to reduce overhead on compute_totals calls (very noticeable on large design spaces but still cheap problems).
- Components now have a `under_complex_step` attribute you can check to see if complex-step is currently active.
- Components `distributed` attribute has been moved to an option (old attribute has been deprecated).
- MetaModelUnstructured will now use FD for partial derivatives of surrogates that don't provide analytic derivatives (user can override the default settings if they wish to use CS or different FD config).
- Improvements to SimpleGA to make it more stable, and added support constraints via penalty functions (Thanks madsmpedersen and onodip).
- Parallel FD and CS at the component and group level is now supported.
- Can turn off the analytic derivative sub-system if it is not needed via an argument to setup().
- Derivative coloring now works for problems that run under MPI.

- New Components in the standard library:
    - Mux and Demux components.

- New CaseRecording/CaseReading Features:
    - DesVar AND output variable bounds are both reordered now.
    - Improved error msg if you try to load a non-existent file with CaseReader.

- **Experimental Feature**: Discrete data passing is now supported as an experimental feature... we're still testing it, and may change the API!

## Backwards Incompatible API Changes:
-- `get_objectives` method on CaseReader now returns a dict-like object.
- Output vector is now locked (read-only) when inside the `apply_nonlinear` method (you shouldn't have been changing it then anyway!).
- default step size for complex-step has been changed to 1e-40.
- Moderate refactor of the CaseReader API. It is now self-consistent.

***********************************
# Release Notes for OpenMDAO 2.4.0

August 1, 2018

## New Features:
- Better error message when upper and lower have the wrong shape for add_design_var and add_constraint methods.
- pyOptSparseDriver now runs the initial condition for ALPSO and NSGA-II optimizers.
- Normalization in EQConstraintComp and BalanceComp is now optional.

- New Components in the standard library:
    - VectorMagnitudeComp

- New Solvers in the standard library:
    - BroydenSolver

- New CaseRecording/CaseReading Features:
    - <Problem>.load_case() method lets you pull values from a case back into the problem.
    - Updated the Case recording format for better performance.
    - User can call <Problem>.record_iteration() to save specific cases.
      Recording options for this method are separate from driver/solver options.
      This is so you can record one (or more) cases manually with *ALL* the variables in it if you want to.

## Backwards Incompatible API Changes:
- The input and output vectors are now put into read-only modes within certain component methods.
  NOTE: This REALLY REALLY should not break anyone's models, but it is technically a backwards-incompatible change...
        If you were changing values in these arrays when you shouldn't have been, you're going to get an error now.
        Fix it... the new error is enforcing correct behavior.
        If it was working before, you got lucky.

## Bug Fixes:
- Various small bug fixes to check_partials and check_totals.
- ArmijoGoldstein linesearch iteration counter works correctly now.
- the record_derivatives recorder_option now actually does something!

***********************************
# Release Notes for OpenMDAO 2.3.1

June 20, 2018


2.3.1 is a quick patch release to correct/update a few release-supporting documents such as the 2.3.0 release notes.
However, a few new features did manage to sneak in:


## New Features:
- Support for simultaneous derivatives in reverse mode.
- Added a '-m' option (possible values 'fwd' and 'rev') to the 'openmdao simul_coloring' command to allow coloring in either direction.
- Users are now warned during 'check_config' if no recorders are defined.

***********************************
# Release Notes for OpenMDAO 2.3.0

June 12, 2018

## New Features:
- Drivers have new `debug_print` option that writes design vars, objective, and constraints to stdout for each iteration.

- Added a DOEDriver for serial and parallel cases to the standard library.
    (For people who had adopted DOEDriver early, via github, the following things have changed since initial implementation:)
    - The option that controls the parallel behavior for DOEDriver was changed to `procs_per_model` from `parallel`.
    - User can provide a CSV file to the DOEDriver to run an arbitrary set of cases.

- Solvers have new `debug_print` option that will report the initial condition of the solver if it fails to converge.

- SimpleGADriver changes:
    - Will now compute a population size based on 4*sum(bits) + 1 if pop_size=0.
    - Can support models that need more than one processor.

- Problem changes:
    - New Problem methods `<problem>.get_val()` and `<problem>.set_val()` allow the user to specify a unit, and we'll convert to the correct unit (or throw an error if the unit is not compatible).
    - `list_problem_vars()` method will report all design vars, objectives, and constraints.

- OpenMDAO command line utility now works under MPI.
- ExternalCodeComp has new option, `allowed_return_codes` to specify valid return codes.
- Components that request complex-step for partial derivative checks will now fall back to finite-difference if `force_alloc_complex=False`.
- You can now pass a case_prefix argument to run_model or run_driver to name the cases for case recording.
- Beam example problem now runs 20x faster.

- New Analytic Derivatives Features
    - Major re-write of the Feature documentation on the Core Feature, "Working with Analytic Derivatives."
    - User can now set AssembledJacobians for linear solvers. (Big speedup for a lot of lower-order or serial problems).
    - Automatic calculation of total Jacobian sparsity for fwd derivatives for optimizers that support it (lower compute cost when using SNOPT).
    - Automatic simultaneous coloring algorithm for separable problems to speed up derivatives calculations.
    - Option for caching of linear solution vectors to speed up linear solves when using iterative solvers.
    - check_partials now allows you to use `includes` and `excludes` to limit which components get checked.

- New Components in the standard library:
    - CrossProductComp
    - DotProductComp
    - MatrixVectorProductComp
    - ExternalCodeImplicitComp
    - EQConstraintComp

- Updates to existing Components in standard library:
    - LinearSystemComp has been vectorized.
    - KSComp has been vectorized.
    - BsplineComp has been vectorized.

- New CaseRecording/CaseReading Features:
    - CaseRecorder now saves metadata/options from all groups and components.
    - CaseReader now supports `list_inputs` and `list_outputs` methods.
    - User can iterate over cases from a CaseReader in either flat or hierarchical modes.
    - User can re-load a case back into a model via the `load_case()` method.


## Backwards-Compatible API Changes:
- Changed all instances of `metadata` to `options`. `<system>.metadata` has now been deprecated.

- Class name changes to Components, so all end in "Comp" (old class names have been deprecated):
    - MetaModelStructured -> MetaModelStructuredComp
    - MetaModelUnStructured -> MetaModelUnStructuredComp
    - MultiFiMetaModelUnStructured -> MultiFiMetaModelUnStructuredComp
    - ExternalCode -> ExternalCodeComp

- Driver metadata/options can now be set via init args (can still be set as options as well).
- User no longer needs to specify PETSCvector for parallel cases (the framework figures it out now).

- check_totals and check_partials no longer support the `supress_output` argument. Use `out_stream=None` instead.


## Backwards-Incompatible API Changes:
- `comps` argument in check_partials was replaced with `includes` and `excludes` arguments.
- Re-design of the CaseReader API. Unification of all cases, and simpler iteration over case hierarchies.
- `partial_type` argument for LinearSystemComponent has been removed
- `maxiter` option from BoundsEnforceLS has been removed

## Bug Fixes:
- Fixed bug in component-level FD that caused it to call the model too many times.
- Added proper error check for situation when user creates a variable name containing illegal characters.
- Better error msg when adding objectives or constraints with variables that don't exist under MPI execution.
- Vectorization for MetaModelUnStructuredComp was super-duper broken. It's fixed now.


***********************************
# Release Notes for OpenMDAO 2.2.1

April 2, 2018

## New Features:
- check_partials() improvements to formatting and clarity. Report of potentially-bad derivatives summarized at bottom of output.
- check_partials() only compares fwd analytic to FD for any components that provide derivatives directly through the Jacobian
    argument to compute_partials or linearize. (significantly less output to view now).
- Docs for UnstructuredMetaModel improved.
- pyoptsparse wrapper only calls run_model before optimization if LinearConstraints are included.
- ScipyOptimizerDriver is now smarter about how it handles linear constraints. It caches the derivatives and doesn't recompute them anymore.
- Docs for ExternalCode improved to show how to handle derivatives.
- cache_linear_solution argument to add_design_var, add_constraint, add_objective, allows iterative linear solves to use previous solution as initial guess.
- New solver debugging tool via the `debug_print` option: writes out initial state values, so failed cases can be more easily replicated.
- Added generic KS component.
- Added generic Bspline component.
- Improved error msg when class is passed into add_subsystem.
- Automated Jacobian coloring algorithm now works across all variables (previously, it was just local within a variable).
- Major refactor of the `compute_totals` method to clean up and simplify.

## Backwards-Compatible API Changes:
N/A

## Backwards-Incompatible API changes:
N/A

## Bug Fixes:
- compute_totals works without any arguments now (just uses the default set of des_vars, objectives, and constraints)
- UnstructuredMetaModel can now be sub-classed
- Deprecated ScipyOptimizer class wasn't working correctly, but can now actually be used.

***********************************
# Release Notes for OpenMDAO 2.2.0

February 9, 2018

## New Features:
- `DirectSolver` now tells you which row or column is singular when it gets a singluar matrix error.
- `ScipyOptimizeDriver` now handles linear constraints more efficiently by only computing them one time.
- Added the `openmdao` command line script to allow for model checking, visualization, and profiling without making modifications to the run script.
- Added a `SimpleGADriver` with a basic genetic algorithm implementation.
- Added a `MetaModelStructured` component with a interpolative method.
- New option for derivative calculations: Simultaneous derivatives, useful when you have totally disjoint Jacobians (e.g. diagonal Jacobians).
- Automatic coloring algorithm added to compute the valid coloring scheme for simultaneous derivatives.
- `list_outputs` method updated with new display options, ability to filter variables by residual value, ability to change sorting scheme, and ability to display unit details.
- openmdao citation helper added to the `openmdao` command line script, making it easy to generate the correct bibtex citations based on which classes are being used.
- `NewtonSolver` modified so that maxiter=0 case now will compute residuals, but not do a linear solve (useful for debugging nonlinear errors).

## Backwards-Compatible API Changes:
- Changed `ScipyOptimizer` to `ScipyOptimizeDriver` for consistency (deprecated older class).
- Renamed `MetaModel` to `MetaModelUnstructured` to allow for new structured interpolant (deprecated old class).
- Renamed `PetscKSP` to `PETScKrylov` for consistency. (deprecated old class).
- Renamed `ScipyIterativeSolver` to `ScipyKrylov` for consistency. (deprecated old class).


## Backwards-Incompatible API changes:
- CaseRecorder now uses variables' promoted names for storing and accessing data.
- Removed `DeprecatedComp` from codebase.
- `list_residuals` method on Groups and Components removed.

## Bug Fixes:
- Fixed error check for duplicate connections to a single input from multiple levels of the hierarchy

***********************************
# Release Notes for OpenMDAO 2.1.0

December 7, 2017

## New Features:
- Configure setup hook allowing changing of solver settings after hierarchy tree is instantiated
- Component metadata system for specifying init_args with error checking
- Parallel Groups
- Units Reference added to the Docs
- Case recording now records all variables by default
- `openmdao` console script that can activate useful debugging features
  (e.g. view_model) without editing the run script
- Scipy COBYLA optimizer converts des var bounds to constraints (the algorithm doesn't natively handle bounds)
- StructuredMetaModel component offers a simple spline interpolation routine for structured data

## Backwards Compatible API Changes:
- `NonlinearRunOnce` changed `NonLinearRunOnce` for consistency (old class deprecated)
- `types_` argument to `self.metadata.declare` changed to `types`. (old argument deprecated)
- `types` and `values` arguments to `self.metadata.declare`
-  `BalanceComp` has a `use_mult` argument to control if it has a `mult` input, defaulting to false
   (the mult input isn't used most of the time)
- Renamed `MetaModel` to `UnstructuredMetaModel` and `MultiFiMetaModel` to `UnStructuredMultiFiMetaModel`


## Backwards Incompatible API Changes:
- Case Recording options API updated with `.recording_options` attribute on Driver, Solver, and System classes
- `get_subsystem` changed to a private method, removed from public API of System
- `check_partials` now has a `method` argument that controls which type of check

## Bug Fixes:
- Improved error msg on a corner case for when user doesn't declare a partial derivative
- Fixed docs embedding bug when `<>` included in the output text


***********************************
# Release Notes for OpenMDAO 2.0.2
October 19, 2017

- Fixing further packaging errors by updating packaging information.
- Added tutorials for derivatives of explicit and implicit components.


***********************************
# Release Notes for OpenMDAO 2.0.1
October 19, 2017

- Attempting to fix test errors that were happening by updating the packaging information.


***********************************
# Release Notes for OpenMDAO 2.0.0
October 19, 2017

First public release of 2.0.0.


## New Features:
(first release... so EVERYTHING!)
- Drivers:
    - ScipyOptimizer
    - PyoptSparseOptimizer
- Solvers:
    - Nonlinear:
        - NonlinearBlockGS
        - NonlinearBlockJac
        - NonlinearRunOnce
        - NewtonSolver
    - Linear:
        - LinearBlockGS
        - LinearBlockJac
        - LinearRunOnce
        - DirectSolver
        - PetscKSP
        - ScipyIterativeSolver
        - LinearUserDefined
    - LineSearch
        - AmijoGoldsetinLS
        - BoundsEnforceLS
- Components:
    - MetaModel
    - ExecComp
    - BalanceComp
    - LinearSystemComp

- General Capability:
    - Implicit and Explicit Components
    - Serial and Parallel Groups
    - Parallel distributed components (components that need an MPI comm)
    - Unit conversions
    - Variable scaling
    - Specifying component metadata
    - Analytic derivatives


##  Currently Missing Features that existed in 1.7.3:
- Pass-by-object variables (anything that is not a float)
- File Variables
- automatic ordering of groups/components based on connections
- Design of Experiments Driver (DOE)
- Parallel Finite Difference
- File-Wrapping utility library & External Code Component
- Approximate active set constraint calculation skipping
- Brent Solver
- CaseRecorders for CSV, HDF5, and Dump formats

##  Bug Fixes
N/A
