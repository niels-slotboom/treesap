# Example 03 - Hooks {#example-03-hooks}
This example demonstrates the hook dispatch mechanism of the `treesap::Integrator` class. The relevant code is found under `examples/03-hooks/` relative to the repository root.

## What is a Post-Step Hook?

A post-step hook is a piece of user-defined code that is executed according to a predefined schedule, following the completion of initialisation and integration steps. This provides a mechanism for tasks that should be performed periodically during a simulation, such as exporting data to disk, post-processing the simulation state, or extracting diagnostics (e.g. energy integrals or constraint violations).

Although users do not need to interact directly with the `treesap::HookManager` class which is used internally by the integrators, it is instructive to understand its basic working principles. At its core, a `HookManager` maintains a `std::vector` of `HookManager::Hook` instances. New hooks can be registered with the manager, and are subsequently considered for execution in their order of registration. Each hook determines whether its associated callable should be executed based on the schedule with which it was constructed.

Currently, two schedule types are available: `treesap::HookManager::StepSchedule` and `treesap::HookManager::TimeSchedule`. Both accept up to three construction parameters: an execution interval, a starting step/time, and an exclusive ending step/time. For a `StepSchedule`, all parameters are integers, and execution occurs at the steps

$$
    n = n_{\mathrm{start}} + k\,\Delta n,
    \qquad k = 0,1,2,\ldots,
$$

subject to \f$n < n_{\mathrm{end}}\f$. Consequently, step-based scheduling is exact: hooks are executed at precisely the specified integration steps.

A `TimeSchedule` follows an analogous pattern, but bases its execution on simulation time rather than the integration step count. Since integration steps need not coincide with the scheduled execution times, a hook is dispatched after the first integration step for which the simulation time reaches or exceeds its next scheduled execution time. Thus, time-based scheduling is subject to the temporal resolution of the integration.

A `Hook` accepts any callable with a `void()` signature. In practice, the intended usage is typically to provide a lambda that captures the context required for its execution, such as a reference to the integrator itself. If a hook requires additional memory, for instance in the form of `amrex::MultiFab` instances, it is generally preferable to allocate this memory outside the lambda and capture it by reference. This avoids repeated allocation and deallocation whenever the hook is executed.

## The Code Example
To showcase the hook dispatch interface, we implement a simulation of the pseudo-wave equation
$$
    \partial_t^2 \mathbf{u} = \nabla(\nabla\cdot\mathbf{u}).
$$
It is easy to see that in the continuum, an initial configuration with \f$\nabla\cdot\mathbf{u}|_{t=0} = 0\f$ and \f$\partial_t \mathbf{u}|_{t=0}=0\f$ leads to a constant-in-time solution, \f$\mathbf{u}(t,\mathbf{x}) = \mathbf{u}(0,\mathbf{x})\f$. 

Due to discretisation errors, the continuum condition that \f$\nabla\cdot\mathbf{u} = 0\f$ holds only approximately, causing the simulation to drift away from its initial state. Hence, it is interesting to observe the quantities
$$
    \lVert\mathbf{u}(t,\,\cdot\,)-\mathbf{u}_0(\,\cdot\,)\big\rVert_{L^2} \quad\text{and}\quad \lVert\nabla\cdot\mathbf{u}(t,\,\cdot\,)\big\rVert_{L^2}
$$
as the simulation evolves. We will compute these inside of post-step hooks.

To make the evolution system first order in time, we introduce the auxiliary variable \f$\mathbf{v} = \partial_t \mathbf{u}\f$, which turns it into
$$
    \begin{aligned}
        \partial_t \mathbf{u} &= \mathbf{v}, \newline
        \partial_t \mathbf{v} &= \nabla(\nabla\cdot\mathbf{u}).
    \end{aligned}
$$
The corresponding tensor aliases are defined within the namespace `sim` in `aliases.hpp`, as
```cpp
using UAliasType = treesap::tensor::VectorAlias<>;
using VAliasType = treesap::tensor::VectorAlias<UAliasType::next>;
inline constexpr int ncomp = VAliasType::next;
```
These aliases are defined in a separate file because they are used both in the RHS implementation as well as the hook lambda. The RHS is implemented by the struct `PseudoWaveEqnRHS` inside of the file `PseudoWaveEqnRHS.hpp`; for the general structure of how to implement an RHS, the reader should refer to @subpage example-01-wave-equation and @subpage example-02-temporaries.

We can now turn to the implementation of `main`. It follows the standard AMReX setup:
```cpp
int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        // to be implemented...
    }
    amrex::Finalize();
}
```
As in the previous examples, we first set up the domain as well as basic simulation parameters and types:
```cpp
// set up domain geometry
amrex::Box dom_index({0, 0, 0}, {256, 256, 256});
amrex::RealBox dom_coord({-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0});
int is_per[] = {1, 1, 1};
amrex::Geometry geom(dom_index, &dom_coord, amrex::CoordSys::cartesian, is_per);

// timestep CFL bound parameters
amrex::Real cfl_factor = 4.0 / 3.0;
cfl_factor *= 0.7;    // safety factor
int cfl_exponent = 1; // hyperbolic PDE
constexpr int ngrow = 1;

// set up types for PDE model
using RHSType = sim::PseudoWaveEqnRHS<ngrow>;
using InitType = treesap::FunctionInit<RHSType::ncomp>;
using ModelType = treesap::PDEModel<RHSType, InitType>;
```
To initialise the PDE model, we first need to specify the initial data. We choose
$$
    \mathbf{u}_0 (\mathbf{x}) = \begin{pmatrix}y \newline -x \newline 0\end{pmatrix} \exp(-r^2/\sigma^2), \quad r^2 = x^2 + y^2 + z^2
$$
and \f$\mathbf{v}_0 = 0\f$, which gives rise to a stationary solution to the continuum equations. For \f$\sigma = 0.3\f$, this initial condition can be expressed in code as follows:

```cpp
// set up functors and model instances
RHSType rhs;
InitType init({
    // divergence-free initial data
    " y * exp(-(x*x + y*y + z*z) / 0.3^2)", // u_x
    "-x * exp(-(x*x + y*y + z*z) / 0.3^2)", // u_y
    "0.0",                                  // u_z
    "0.0",                                  // v_x
    "0.0",                                  // v_y
    "0.0"                                   // v_z
});
ModelType model({"u_x", "u_y", "u_z", "v_x", "v_y", "v_z"}, geom, cfl_factor, cfl_exponent, std::move(rhs),
                std::move(init));

// --- set up integrator ---
treesap::SingleLevelRK4Integrator<ModelType> integrator(model, {64, 64, 64});
```

The final step is to instantiate the integrator, here using the fourth-order Runge–Kutta scheme with a maximum box size of \f$64^3\f$ .

Before initialising and running the integration loop, we must register a hook which computes and outputs our desired diagnostics during the simulation. Since we will need two intermediate grid values for spatial integration&mdash;\f$|\mathbf{u}-\mathbf{u}_0|^2\f$ and \f$|\nabla\cdot\mathbf{u}|^2\f$&mdash;we need an `amrex::MultiFab` to store them. The `treesap::SingleLevelIntegrator` base class provides us with the `make_scratch_multifab(ncomp, ngrow)` member function which allows us to instantiate new `MultiFab`s with memory layouts matching that of the internal state. We may specify the number of components (in our case, two) and an `ngrow` parameter for halo width (which we let default to the simulation's `ngrow`). Concretely, we add the line
```cpp
amrex::MultiFab scratch = integrator.make_scratch_multifab(2);
```
We then register the hook, where we provide an inline definition of the hook code:
```cpp
integrator.registerHook(treesap::HookManager::TimeSchedule{0.2}, [&]() {
    // to be implemented...
});
```
We opt for a `TimeSchedule` with an interval of \f$0.2\f$, letting the start time default to \f$0\f$ and the end time to \f$\infty\f$. This means that the passed lambda will be executed roughly at \f$t = 0,0.2,0.4,...\f$, until the simulation has completed. Here it is worth noting that we default-capture by _reference_, which allows us to access the current simulation state as well as the `scratch` memory to store our intermediate grid values.

Inside the lambda, we set up the basic context needed for our computations: this includes the grid geometry, a `const` reference to the current state `MultiFab`, as well as the initialisation functor to evaluate the initial state \f$\mathbf{u}_0\f$. In code, this reads
```cpp
// set up context
auto geom = model.get_geometry();
auto geom_data = geom.data();
const auto& state = integrator.get_state(true);

amrex::GpuArray<amrex::Real, 3> dx = geom.CellSizeArray();
amrex::GpuArray<amrex::Real, 3> lo = geom.ProbLoArray();

auto init = model.get_init();
```
The argument `true` in the `integrator.get_state()` call causes the integrator to update the ghost cells of the state `MultiFab`. Here, this is necessary because we will evaluate finite difference stencils to compute \f$\nabla\cdot\mathbf{u}\f$&mdash;however, we should note that not all diagnostics require this. 

To compute the grid quantities \f$|\mathbf{u}-\mathbf{u}_0|^2\f$ and \f$|\nabla\cdot\mathbf{u}|^2\f$ we set up a standard `amrex::MFIter` and `amrex::ParallelFor` loop:
```cpp
for (amrex::MFIter mfi(scratch); mfi.isValid(); ++mfi) {
    auto box = mfi.validbox();
    const amrex::Array4<const amrex::Real>& state_arr = state.array(mfi);
    const amrex::Array4<amrex::Real>& scratch_arr = scratch.array(mfi);
    amrex::ParallelFor(box, [=](int i, int j, int k) {
        using namespace treesap;
        using namespace tensor;
        using namespace stencil;

        amrex::IntVect idx{i, j, k};

        // to be implemented...
    });
}
```
Here, `state_arr` provides a view of the current simulation state, while `scratch_arr` provides a view of the corresponding scratch array into which we store the computed quantities. The `ParallelFor` body also already includes relevant namespace imports and a shorthand `idx` for the grid cell indices \f$(i,j,k)\f$.

With the `UAliasType` from `aliases.hpp`, we instantiate an alias for \f$\mathbf{u}\f$ and load its grid value at the current `idx` into a temporary:
```cpp
// create aliases and load
sim::UAliasType u_alias{{state_arr}};
sim::UAliasType::Temporary u = u_alias.load(idx);
```
To evaluate the expression \f$|\mathbf{u}-\mathbf{u}_0|^2\f$, we compute the coordinates \f$(x,y,z)\f$ from the grid indices \f$(i,j,k)\f$ and subsequently the difference \f$\mathtt{diff} = \mathbf{u}-\mathbf{u}_0\f$. Finally, we store its square&mdash;its contraction with itself&mdash;in the first component of the `scratch` array:
```cpp
// compute cell center coordinates
auto domain = geom_data.Domain();
amrex::Real x = lo[0] + (i - domain.smallEnd(0) + 0.5) * dx[0];
amrex::Real y = lo[1] + (j - domain.smallEnd(1) + 0.5) * dx[1];
amrex::Real z = lo[2] + (k - domain.smallEnd(2) + 0.5) * dx[2];

// evaluate difference to initial data and store its square to scratch_arr(0)
sim::UAliasType::Temporary diff{};
static_for<3>([&]<int a>() {
    diff({a}) = u({a}) - init.template operator()<u_alias.restore_absolute(a)[0]>(x, y, z);
});
scratch_arr(idx, 0) = contract([&]<int a>() { return diff({a}) * diff({a}); });
```
Similarly, we evaluate the divergence \f$\nabla\cdot\mathbf{u} = \partial_a u_a\f$, and store its square in the second component of `scratch_arr`:
```cpp
// compute divergence and store its square to scratch_arr(1)
amrex::Real temp =
    contract([&]<int a>() { return derivative<1, {a}, ngrow>(u_alias, {a}, idx, geom_data); });
scratch_arr(idx, 1) = temp * temp;
```
After computing the relevant grid quantities, we follow up the `MFIter`/`ParallelFor` loop with the evaluation of the integrals and printing the results:
```cpp
// integrate grid quantities over domain and evaluate norms
amrex::Real cell_volume = geom.CellSize(0) * geom.CellSize(1) * geom.CellSize(2);
amrex::Real norm_l2_diff = std::sqrt(scratch.sum(0) * cell_volume);
amrex::Real norm_l2_divergence = std::sqrt(scratch.sum(1) * cell_volume);

// print diagnostics
amrex::Print() << "step = " << integrator.get_steps() << ", t = " << integrator.get_time()
                << ", ||u-u0||_L² = " << norm_l2_diff << ", ||div(u)||_L² = " << norm_l2_divergence
                << std::endl;
```
This completes the hook implementation. Finally, we initialise the integrator and run the simulation, optionally printing a profiling overview:
```cpp
// --- initialise, and run simulation loop ---
integrator.initialise();
while (integrator.get_time() < 4.0) {
    integrator.step();
}

treesap::ScopedTimer::printOverview();
```
### Simulation Output
Running the simulation at different spatial resolutions and with different values of `ngrow` while keeping the computational domain fixed allows us to investigate the accuracy of the finite-difference stencils:

![Example 03 - Error Comparison](example-03-comparison.png)

The upper panel shows the \f$L^2\f$ norm of the deviation from the initial data, while the lower panel shows the \f$L^2\f$ norm of the divergence. We observe a clear improvement in accuracy with both increasing spatial resolution and increasing `ngrow`.

The deviation from the initial data grows throughout the simulation, which reflects the accumulation of discretisation errors during the evolution. Nevertheless, its magnitude is substantially reduced at higher resolutions and with wider stencils. In contrast, the divergence constraint violation remains approximately constant in time, with its magnitude determined primarily by the spatial resolution and stencil order.

These results illustrate the expected accuracy improvements associated with the finite-difference stencils. In particular, `treesap::stencil::derivative` has a spatial truncation error of \f$\mathcal{O}(\Delta x^{2\cdot\mathtt{ngrow}})\f$, assuming sufficient smoothness of the underlying function.