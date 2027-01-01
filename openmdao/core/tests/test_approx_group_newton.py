"""A group that approximates its own derivatives and also owns a Newton or Broyden solver."""
import unittest

import numpy as np

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.mpi import MPI

try:
    from openmdao.vectors.petsc_vector import PETScVector
except ImportError:
    PETScVector = None


class _Lin(om.ExplicitComponent):
    """out = sum(c * in) with constant partials."""

    def initialize(self):
        self.options.declare('coefs')

    def setup(self):
        for name in self.options['coefs']:
            self.add_input(name, 1.0)
        self.add_output('out', 1.0)
        for name, c in self.options['coefs'].items():
            self.declare_partials('out', name, val=c)

    def compute(self, inputs, outputs):
        outputs['out'] = sum(c * inputs[n] for n, c in self.options['coefs'].items())


class _State(om.ImplicitComponent):
    """R(w) = 4*w - sum(c * in), which does not solve itself."""

    def initialize(self):
        self.options.declare('coefs')

    def setup(self):
        self.add_output('w', 1.0)
        for name in self.options['coefs']:
            self.add_input(name, 1.0)
        self.declare_partials('w', 'w', val=4.0)
        for name, c in self.options['coefs'].items():
            self.declare_partials('w', name, val=-c)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = 4.0 * outputs['w'] - sum(c * inputs[n]
                                                  for n, c in self.options['coefs'].items())

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['w'] = d_residuals['w'] / 4.0
        else:
            d_residuals['w'] = d_outputs['w'] / 4.0


class _LinearizedState(_State):
    """_State that computes its partials in linearize, so every linearization rewrites them."""

    def setup(self):
        self.add_output('w', 1.0)
        for name in self.options['coefs']:
            self.add_input(name, 1.0)
        self.declare_partials('w', ['w'] + list(self.options['coefs']))

    def linearize(self, inputs, outputs, partials):
        partials['w', 'w'] = 4.0
        for name, c in self.options['coefs'].items():
            partials['w', name] = -c


class _Poly(om.ExplicitComponent):
    """out = x + c * x**k, with partials computed in compute_partials."""

    def initialize(self):
        self.options.declare('c')
        self.options.declare('k')

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('out', 1.0)
        self.declare_partials('out', 'x')

    def compute(self, inputs, outputs):
        c, k = self.options['c'], self.options['k']
        outputs['out'] = inputs['x'] + c * inputs['x'] ** k

    def compute_partials(self, inputs, partials):
        c, k = self.options['c'], self.options['k']
        partials['out', 'x'] = 1.0 + k * c * inputs['x'] ** (k - 1)


class _CubicState(om.ImplicitComponent):
    """R(w) = w + 0.3*w**3 - y, which does not solve itself."""

    def setup(self):
        self.add_input('y', 1.0)
        self.add_output('w', 1.0)
        self.declare_partials('w', ['w', 'y'])

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = outputs['w'] + 0.3 * outputs['w'] ** 3 - inputs['y']

    def linearize(self, inputs, outputs, partials):
        partials['w', 'w'] = 1.0 + 0.9 * outputs['w'] ** 2
        partials['w', 'y'] = -1.0


class _SizedSource(om.IndepVarComp):

    def initialize(self):
        super().initialize()
        self.options.declare('n', default=1)

    def setup(self):
        self.add_output('x', np.ones(self.options['n']))
        super().setup()


class _SizedState(om.ImplicitComponent):
    """R = 4w - 3x elementwise, partials computed in linearize."""

    def initialize(self):
        self.options.declare('n', default=1)

    def setup(self):
        n = self.options['n']
        self.add_input('x', np.ones(n))
        self.add_output('w', np.ones(n))
        self.declare_partials('w', ['w', 'x'])

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = 4.0 * outputs['w'] - 3.0 * inputs['x']

    def linearize(self, inputs, outputs, partials):
        n = self.options['n']
        partials['w', 'w'] = 4.0 * np.eye(n)
        partials['w', 'x'] = -3.0 * np.eye(n)


class _SizedGroup(om.Group):

    def initialize(self):
        self.options.declare('n', default=1)

    def setup(self):
        self.add_subsystem('state', _SizedState(n=self.options['n']), promotes=['*'])


_LINEAR = {
    'direct': lambda: om.DirectSolver(assemble_jac=False),
    'direct_asm': lambda: om.DirectSolver(assemble_jac=True),
    'krylov': lambda: om.ScipyKrylov(atol=1e-12, rtol=1e-12, maxiter=100),
    'lnbgs': lambda: om.LinearBlockGS(atol=1e-12, rtol=1e-12, maxiter=100),
    'lnbj': lambda: om.LinearBlockJac(atol=1e-12, rtol=1e-12, maxiter=200),
}


def _chain(linear, method, maxiter=20):
    """Chain model: ivc -> G[c1 (y = 2x) -> state (4w = y)].  Newton needs one iteration."""
    p = om.Problem()
    p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
    G = p.model.add_subsystem('G', om.Group())
    G.add_subsystem('c1', _Lin(coefs={'x': 2.0}))
    G.add_subsystem('state', _State(coefs={'y': 1.0}))
    G.connect('c1.out', 'state.y')
    p.model.connect('ivc.x', 'G.c1.x')
    G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-12, rtol=1e-12,
                                         maxiter=maxiter, iprint=-1, err_on_non_converge=True)
    G.linear_solver = _LINEAR[linear]()
    if method is not None:
        G.approx_totals(method=method)
    return p, G


def _coupled(linear, method, nonlinear='newton'):
    """Coupled model: ivc -> G[c1 (y1 = x + y2/2) <-> c2 (y2 = y1/4)].  Exact y1 = 8x/7."""
    p = om.Problem()
    p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
    G = p.model.add_subsystem('G', om.Group())
    G.add_subsystem('c1', _Lin(coefs={'x': 1.0, 'y2': 0.5}))
    G.add_subsystem('c2', _Lin(coefs={'y1': 0.25}))
    G.connect('c1.out', 'c2.y1')
    G.connect('c2.out', 'c1.y2')
    p.model.connect('ivc.x', 'G.c1.x')
    if nonlinear == 'newton':
        G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-12, rtol=1e-12,
                                             maxiter=10, iprint=-1, err_on_non_converge=True)
    elif nonlinear == 'newton_ss':
        G.nonlinear_solver = om.NewtonSolver(solve_subsystems=True, atol=1e-12, rtol=1e-12,
                                             maxiter=10, iprint=-1, err_on_non_converge=True)
    else:
        G.nonlinear_solver = om.BroydenSolver(atol=1e-12, rtol=1e-12, maxiter=20, iprint=-1,
                                              compute_jacobian=True, max_jacobians=20,
                                              err_on_non_converge=True)
    G.linear_solver = _LINEAR[linear]()
    if method is not None:
        G.approx_totals(method=method)
    return p, G


class _CountApplies(object):

    def __init__(self, cls):
        self.cls = cls
        self.n = 0

    def __enter__(self):
        orig = self.orig = self.cls.apply_nonlinear

        def apply_nonlinear(comp, inputs, outputs, residuals):
            self.n += 1
            return orig(comp, inputs, outputs, residuals)

        self.cls.apply_nonlinear = apply_nonlinear
        return self

    def __exit__(self, *args):
        self.cls.apply_nonlinear = self.orig


class TestApproxGroupWithNewton(unittest.TestCase):

    def test_first_newton_iteration_uses_the_residual_jacobian(self):
        # Setting up the approximation during Newton's first linearization must not switch the
        # approximation back on: the first Newton step would then be taken with the wrong
        # operator, and the group would compute its finite differences in the middle of it.
        for linear in _LINEAR:
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p, G = _chain(linear, method, maxiter=1)
                    p.setup(force_alloc_complex=True)
                    with _CountApplies(_State) as count:
                        p.run_model()
                    self.assertEqual(G.nonlinear_solver._iter_count, 1)
                    assert_near_equal(p.get_val('G.state.w'), 0.75, 1e-12)
                    # same number of residual evaluations as without approx_totals()
                    pc, _ = _chain(linear, None, maxiter=1)
                    pc.setup()
                    with _CountApplies(_State) as control:
                        pc.run_model()
                    self.assertEqual(count.n, control.n)

    def test_coupled_group_newton_converges(self):
        # While Newton has switched the approximation off, the group must apply its residual
        # jacobian, not the approximation's semi-totals.
        for nonlinear in ('newton', 'newton_ss'):
            for linear in ('direct', 'direct_asm', 'krylov', 'lnbgs'):
                for method in ('fd', 'cs'):
                    with self.subTest(nonlinear=nonlinear, linear=linear, method=method):
                        p, G = _coupled(linear, method, nonlinear)
                        p.setup(force_alloc_complex=True)
                        p.run_model()
                        assert_near_equal(p.get_val('G.c1.out'), 8.0 / 7.0, 1e-12)
                        self.assertEqual(G.nonlinear_solver._iter_count, 1)

    def test_newton_after_linearize(self):
        # The approximation's jacobian, once it exists, must not be used by a later Newton solve.
        for linear in ('direct', 'krylov', 'lnbgs'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p, G = _coupled(linear, method)
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    p.model.run_linearize()
                    p.set_val('ivc.x', 2.0)
                    p.run_model()
                    assert_near_equal(p.get_val('G.c1.out'), 16.0 / 7.0, 1e-12)
                    self.assertEqual(G.nonlinear_solver._iter_count, 1)

    def test_newton_with_approximation_declared_after_final_setup(self):
        # Until the approximation first runs, the group's own Newton solve does not depend on
        # when approx_totals was called.
        for linear in ('direct', 'direct_asm', 'krylov'):
            with self.subTest(linear=linear):
                p, G = _chain(linear, None, maxiter=1)
                p.setup()
                p.final_setup()
                G.approx_totals(method='fd')
                p.set_val('ivc.x', 2.0)
                p.run_model()
                assert_near_equal(p.get_val('G.state.w'), 1.0, 1e-12)
                self.assertEqual(G.nonlinear_solver._iter_count, 1)

    def test_broyden_inverse_jacobian(self):
        for linear in ('direct', 'direct_asm'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    pc, Gc = _coupled(linear, None, 'broyden')
                    pc.setup()
                    pc.run_model()
                    p, G = _coupled(linear, method, 'broyden')
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    assert_near_equal(p.get_val('G.c1.out'), 8.0 / 7.0, 1e-12)
                    self.assertEqual(G.nonlinear_solver._iter_count,
                                     Gc.nonlinear_solver._iter_count)

    def test_broyden_repeated_totals(self):
        # The inverse of a sparse assembled jacobian is a sparse matrix.  Broyden must keep an
        # array, or it cannot go from complex step back to real and to complex step again.
        # The model is rerun at the same point, so the real solve between the two complex step
        # totals is already converged and keeps the inverse it was given.
        for linear in ('direct', 'direct_asm'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p, G = _coupled(linear, method, 'broyden')
                    p.setup(force_alloc_complex=True)
                    for _ in range(3):
                        p.run_model()
                        assert_near_equal(p.get_val('G.c1.out'), 8.0 / 7.0, 1e-12)
                        J = p.compute_totals(of=['G.c1.out'], wrt=['ivc.x'])
                        assert_near_equal(J['G.c1.out', 'ivc.x'], [[8.0 / 7.0]], 1e-6)
                        self.assertIsInstance(G.nonlinear_solver.Gm, np.ndarray)

    def test_totals_through_block_solver_parent(self):
        # The approximation's jacobian must survive the Newton solves that its own finite
        # differences run, or a parent block solver skips the group's semi-totals.
        for linear in ('lnbgs', 'lnbj', 'direct', 'krylov'):
            for parent in ('runonce', 'lnbgs'):
                for mode in ('fwd', 'rev'):
                    with self.subTest(linear=linear, parent=parent, mode=mode):
                        p, G = _chain(linear, 'fd')
                        p.model.linear_solver = (
                            om.LinearRunOnce() if parent == 'runonce' else
                            om.LinearBlockGS(atol=1e-12, rtol=1e-12, maxiter=50))
                        p.setup(mode=mode)
                        p.run_model()
                        J = p.compute_totals(of=['G.state.w'], wrt=['ivc.x'])
                        assert_near_equal(J['G.state.w', 'ivc.x'], [[0.5]], 1e-6)
                        J = p.compute_totals(of=['G.state.w'], wrt=['ivc.x'])
                        assert_near_equal(J['G.state.w', 'ivc.x'], [[0.5]], 1e-6)

    def test_complex_step_with_assembled_solver(self):
        # Under complex step the group's Newton updates its assembled jacobian with complex
        # values; the subjacs it shares with the approximation must be real again afterwards.
        # Complex step and finite differences must agree, on the first and on a later call.
        for parent in ('direct', 'runonce'):
            with self.subTest(parent=parent):
                results = {}
                for method in ('fd', 'cs'):
                    p, G = _coupled('direct_asm', method)
                    p.model.linear_solver = (om.DirectSolver(assemble_jac=False)
                                             if parent == 'direct' else om.LinearRunOnce())
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    first = p.compute_totals(of=['G.c1.out'], wrt=['ivc.x'])['G.c1.out', 'ivc.x']
                    p.set_val('ivc.x', 2.0)
                    p.run_model()
                    second = p.compute_totals(of=['G.c1.out'], wrt=['ivc.x'])['G.c1.out', 'ivc.x']
                    results[method] = (first.item(), second.item())
                assert_near_equal(results['cs'], results['fd'], 1e-6)

    def test_assembled_jacobian_when_totals_come_first(self):
        # The approximation's jacobian may exist before the first suspension (totals computed
        # before any run_model).  The group's assembled jacobian must still be built for Newton.
        for method in ('fd', 'cs'):
            with self.subTest(method=method):
                p, G = _coupled('direct_asm', method)
                p.setup(force_alloc_complex=True)
                # start from the converged state, so the finite differences have a valid base
                p.set_val('G.c1.out', 8.0 / 7.0)
                p.set_val('G.c2.out', 2.0 / 7.0)
                J = p.compute_totals(of=['G.c1.out'], wrt=['ivc.x'])
                assert_near_equal(J['G.c1.out', 'ivc.x'], [[8.0 / 7.0]], 1e-6)
                self.assertIsNotNone(G._assembled_jac)
                self.assertIsNot(G._jacobian, G._assembled_jac)
                p.set_val('ivc.x', 2.0)
                p.run_model()
                assert_near_equal(p.get_val('G.c1.out'), 16.0 / 7.0, 1e-12)
                self.assertTrue(G.linear_solver._factored_assembled_jac)

    def test_resetup_after_changing_sizes(self):
        # The approximation's private metadata is rebuilt when the same group is set up again.
        for method in ('fd', 'cs'):
            with self.subTest(method=method):
                p = om.Problem()
                p.model.add_subsystem('ivc', _SizedSource(n=1), promotes=['*'])
                G = p.model.add_subsystem('G', _SizedGroup(n=1), promotes=['*'])
                G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, iprint=-1)
                G.linear_solver = om.DirectSolver(assemble_jac=False)
                G.approx_totals(method=method)
                p.setup(force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['w'], wrt=['x'])
                assert_near_equal(J['w', 'x'], [[0.75]], 1e-6)
                p.model.ivc.options['n'] = 2
                G.options['n'] = 2
                p.setup(force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['w'], wrt=['x'])
                assert_near_equal(J['w', 'x'], 0.75 * np.eye(2), 1e-6)

    def test_relevance_change_with_assembled_parent(self):
        # A group that does not approximate keeps rebuilding its assembled jacobian when the
        # relevance changes, as before.
        for method in ('fd', 'cs'):
            with self.subTest(method=method):
                p = om.Problem()
                p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
                p.model.add_subsystem('ivc2', om.IndepVarComp('x2', 0.5))
                P = p.model.add_subsystem('P', om.Group())
                P.add_subsystem('a', _Lin(coefs={'x': 2.0}))
                P.add_subsystem('b', _Lin(coefs={'x2': 3.0, 'y': 1.0}))
                P.connect('a.out', 'b.y')
                G = p.model.add_subsystem('G', om.Group())
                G.add_subsystem('c1', _Lin(coefs={'x': 1.0}))
                G.approx_totals(method=method)
                p.model.connect('ivc.x', ['P.a.x', 'G.c1.x'])
                p.model.connect('ivc2.x2', 'P.b.x2')
                P.linear_solver = om.ScipyKrylov(assemble_jac=True, atol=1e-12, rtol=1e-12)
                p.setup(force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['P.a.out'], wrt=['ivc.x'])
                assert_near_equal(J['P.a.out', 'ivc.x'], [[2.0]], 1e-10)
                J = p.compute_totals(of=['P.b.out'], wrt=['ivc2.x2'])
                assert_near_equal(J['P.b.out', 'ivc2.x2'], [[3.0]], 1e-10)
                J = p.compute_totals(of=['P.b.out'], wrt=['ivc.x'])
                assert_near_equal(J['P.b.out', 'ivc.x'], [[2.0]], 1e-10)

    def test_apply_linear_before_the_first_linearize(self):
        # run_apply_linear reaches an approximating group before its first linearize, so its
        # jacobian exists before the approximation has registered its keys.  The totals
        # afterwards must still use the approximation.
        for mode in ('fwd', 'rev'):
            for method in ('fd', 'cs'):
                with self.subTest(mode=mode, method=method):
                    p = om.Problem()
                    p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
                    G = p.model.add_subsystem('G', om.Group())
                    G.add_subsystem('c1', _Lin(coefs={'x': 2.0}))
                    G.add_subsystem('c2', _Lin(coefs={'y': 0.25}))
                    G.connect('c1.out', 'c2.y')
                    p.model.connect('ivc.x', 'G.c1.x')
                    G.approx_totals(method=method)
                    p.model.linear_solver = om.DirectSolver(assemble_jac=False)
                    p.setup(mode=mode, force_alloc_complex=True)
                    p.run_model()
                    G.run_apply_linear(mode)
                    J = p.compute_totals(of=['G.c2.out'], wrt=['ivc.x'])
                    assert_near_equal(J['G.c2.out', 'ivc.x'], [[0.5]], 1e-6)


class TestApproxGroupPartialsStorage(unittest.TestCase):

    def test_component_partials_survive_the_approximation(self):
        # The group stores semi-totals under keys that are also the component's own partials
        # (both inputs of the state are group inputs).  The component's partials must not change.
        for newton in (True, False):
            for method in ('fd', 'cs'):
                with self.subTest(newton=newton, method=method):
                    p = om.Problem()
                    p.model.add_subsystem('ivca', om.IndepVarComp('a', 1.0))
                    p.model.add_subsystem('ivcb', om.IndepVarComp('b', 2.0))
                    G = p.model.add_subsystem('G', om.Group())
                    state = G.add_subsystem('state', _State(coefs={'u': 1.0, 'v': 2.0}))
                    if not newton:
                        state.solve_nonlinear = lambda inputs, outputs: outputs.set_val(
                            (inputs['u'] + 2.0 * inputs['v']) / 4.0, 'w')
                    p.model.connect('ivca.a', 'G.state.u')
                    p.model.connect('ivcb.b', 'G.state.v')
                    if newton:
                        G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False,
                                                             atol=1e-12, rtol=1e-12, iprint=-1)
                        G.linear_solver = om.DirectSolver(assemble_jac=False)
                    G.approx_totals(method=method)
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    p.compute_totals(of=['G.state.w'], wrt=['ivca.a', 'ivcb.b'])
                    data = p.check_partials(includes=['G.state'], method='fd', out_stream=None)
                    for (of, wrt), exact in ((('w', 'u'), -1.0), (('w', 'v'), -2.0)):
                        assert_near_equal(np.ravel(data['G.state'][of, wrt]['J_fwd']), [exact],
                                          1e-15)

    def test_ancestor_assembled_jacobian_reads_the_semitotals(self):
        # An ancestor's assembled jacobian represents the group by its semi-totals.  When the
        # group's Newton relinearizes the component, the component's partial must not replace
        # the semi-total stored under the same key.
        for mode in ('fwd', 'rev'):
            for method in ('fd', 'cs'):
                with self.subTest(mode=mode, method=method):
                    p = om.Problem()
                    p.model.add_subsystem('ivca', om.IndepVarComp('a', 1.0))
                    p.model.add_subsystem('ivcb', om.IndepVarComp('b', 2.0))
                    G = p.model.add_subsystem('G', om.Group())
                    G.add_subsystem('state', _LinearizedState(coefs={'u': 1.0, 'v': 2.0}))
                    p.model.add_subsystem('d', _Lin(coefs={'w': 3.0}))
                    p.model.connect('ivca.a', 'G.state.u')
                    p.model.connect('ivcb.b', 'G.state.v')
                    p.model.connect('G.state.w', 'd.w')
                    G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-12,
                                                         rtol=1e-12, iprint=-1)
                    G.linear_solver = om.DirectSolver(assemble_jac=False)
                    G.approx_totals(method=method)
                    p.model.linear_solver = om.DirectSolver(assemble_jac=True)
                    p.setup(mode=mode, force_alloc_complex=True)
                    p.run_model()
                    J = p.compute_totals(of=['G.state.w', 'd.out'], wrt=['ivca.a', 'ivcb.b'])
                    assert_near_equal(J['G.state.w', 'ivca.a'], [[0.25]], 1e-6)
                    assert_near_equal(J['G.state.w', 'ivcb.b'], [[0.5]], 1e-6)
                    assert_near_equal(J['d.out', 'ivca.a'], [[0.75]], 1e-6)
                    assert_near_equal(J['d.out', 'ivcb.b'], [[1.5]], 1e-6)

    def test_newton_matches_the_group_without_approximation(self):
        # Subjacs that only the approximation uses must stay out of the jacobian that the group's
        # own Newton assembles, so that after the approximation has run the Newton solves exactly
        # as it would in the same group without approx_totals.  Here d(imp.w)/d(H.c2.x) is such a
        # subjac: H.c2.x is connected inside the child group H, so its approximated value lands in
        # the dr/do part of an assembled jacobian.  Newton stops after 2 iterations, so the
        # approximation starts from a point that is not converged and that value is not zero.
        def build(linear, method):
            p = om.Problem()
            p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
            G = p.model.add_subsystem('G', om.Group())
            H = G.add_subsystem('H', om.Group())
            H.add_subsystem('c1', _Poly(c=0.1, k=3))
            H.add_subsystem('c2', _Poly(c=0.2, k=2))
            H.connect('c1.out', 'c2.x')
            G.add_subsystem('imp', _CubicState())
            G.connect('H.c2.out', 'imp.y')
            p.model.connect('ivc.x', 'G.H.c1.x')
            G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-30, rtol=1e-30,
                                                 maxiter=2, iprint=-1, err_on_non_converge=False)
            G.linear_solver = _LINEAR[linear]()
            if method is not None:
                G.approx_totals(method=method)
            p.setup(force_alloc_complex=True)
            return p

        for linear in ('direct_asm', 'direct'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p, control = build(linear, method), build(linear, None)
                    for i, x in enumerate((1.0, 1.3, 1.7, 2.0)):
                        for prob in (p, control):
                            prob.set_val('ivc.x', x)
                            prob.run_model()
                        if i == 0:
                            p.compute_totals(of=['G.imp.w'], wrt=['ivc.x'])
                        for name in ('G.H.c1.out', 'G.H.c2.out', 'G.imp.w'):
                            assert_near_equal(p.get_val(name), control.get_val(name), 1e-12)

    def test_child_group_partials_survive_the_approximation(self):
        # The approximation also differentiates with respect to inputs that are connected inside a
        # child group (here H.c2.x).  A component's own partial with respect to such an input is
        # then also an approximation key, and it must not be overwritten by the approximated
        # value: neither check_partials nor the group's own Newton may see anything but the
        # declared partial.  Newton stops after 2 iterations, so the comparison with the same
        # group without approx_totals shows the jacobian that Newton used.
        def build(linear, method):
            p = om.Problem()
            p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
            G = p.model.add_subsystem('G', om.Group())
            H = G.add_subsystem('H', om.Group())
            H.add_subsystem('c1', _Poly(c=0.1, k=3))
            H.add_subsystem('c2', _Lin(coefs={'x': 3.0}))
            H.connect('c1.out', 'c2.x')
            G.add_subsystem('imp', _CubicState())
            G.connect('H.c2.out', 'imp.y')
            p.model.connect('ivc.x', 'G.H.c1.x')
            G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-30, rtol=1e-30,
                                                 maxiter=2, iprint=-1, err_on_non_converge=False)
            G.linear_solver = _LINEAR[linear]()
            if method is not None:
                G.approx_totals(method=method)
            p.setup(force_alloc_complex=True)
            return p

        for linear in ('direct_asm', 'direct'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p, control = build(linear, method), build(linear, None)
                    for i, x in enumerate((1.0, 1.3, 1.7)):
                        for prob in (p, control):
                            prob.set_val('ivc.x', x)
                            prob.run_model()
                        if i == 0:
                            p.compute_totals(of=['G.imp.w'], wrt=['ivc.x'])
                            data = p.check_partials(includes=['G.H.c2'], method='fd',
                                                    out_stream=None)
                            assert_near_equal(np.ravel(data['G.H.c2']['out', 'x']['J_fwd']),
                                              [3.0], 1e-15)
                        for name in ('G.H.c1.out', 'G.H.c2.out', 'G.imp.w'):
                            assert_near_equal(p.get_val(name), control.get_val(name), 1e-12)


class _Triple(om.ExplicitComponent):
    """w = 3x, with the partial declared as a constant or computed in compute_partials."""

    def initialize(self):
        self.options.declare('constant', default=True)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('w', 1.0)
        if self.options['constant']:
            self.declare_partials('w', 'x', val=3.0)
        else:
            self.declare_partials('w', 'x')

    def compute(self, inputs, outputs):
        outputs['w'] = 3.0 * inputs['x']

    def compute_partials(self, inputs, partials):
        if not self.options['constant']:
            partials['w', 'x'] = 3.0


class TestApproxGroupRelevanceChange(unittest.TestCase):
    """The approximation's wrt list follows the relevance of each compute_totals call."""

    def _build(self, constant, method, linear, mode):
        p = om.Problem()
        model = p.model
        ivc = model.add_subsystem('ivc', om.IndepVarComp())
        ivc.add_output('x1', 2.0)
        ivc.add_output('x2', 5.0)
        G = model.add_subsystem('G', om.Group())
        G.add_subsystem('s1', _Triple(constant=constant))
        G.add_subsystem('s2', _Triple(constant=constant))
        G.approx_totals(method=method)
        model.connect('ivc.x1', 'G.s1.x')
        model.connect('ivc.x2', 'G.s2.x')
        if linear != 'runonce':
            model.linear_solver = _LINEAR[linear]()
        p.setup(mode=mode, force_alloc_complex=True)
        p.run_model()
        return p

    def test_totals_with_a_different_of_and_wrt(self):
        # The second call asks for a response and a variable that were not relevant in the
        # first one.  The approximation used to keep the wrt list of its first linearize, so
        # the second total was 0, with no error.
        for constant in (True, False):
            for method in ('fd', 'cs'):
                for linear in ('runonce', 'direct', 'direct_asm', 'krylov'):
                    for mode in ('fwd', 'rev'):
                        with self.subTest(constant=constant, method=method, linear=linear,
                                          mode=mode):
                            p = self._build(constant, method, linear, mode)
                            for i in (1, 2, 1, 2):
                                J = p.compute_totals(of=[f'G.s{i}.w'], wrt=[f'ivc.x{i}'],
                                                     return_format='array')
                                assert_near_equal(J, [[3.0]], 1e-6)

    def test_totals_that_grow_and_shrink(self):
        # one variable, then both, then the other one, then a pair that is not connected
        for constant in (True, False):
            for linear in ('runonce', 'direct_asm'):
                with self.subTest(constant=constant, linear=linear):
                    p = self._build(constant, 'cs', linear, 'fwd')
                    J = p.compute_totals(of=['G.s1.w'], wrt=['ivc.x1'], return_format='array')
                    assert_near_equal(J, [[3.0]], 1e-10)
                    J = p.compute_totals(of=['G.s1.w', 'G.s2.w'], wrt=['ivc.x1', 'ivc.x2'],
                                         return_format='array')
                    assert_near_equal(J, 3.0 * np.eye(2), 1e-10)
                    J = p.compute_totals(of=['G.s2.w'], wrt=['ivc.x2'], return_format='array')
                    assert_near_equal(J, [[3.0]], 1e-10)
                    J = p.compute_totals(of=['G.s1.w'], wrt=['ivc.x2'], return_format='array')
                    assert_near_equal(J, [[0.0]], 1e-10)
                    J = p.compute_totals(of=['G.s1.w'], wrt=['ivc.x1'], return_format='array')
                    assert_near_equal(J, [[3.0]], 1e-10)

    def test_subjac_owners_follow_the_keys(self):
        # Under MPI the owning rank of each of the approximation's keys is cached.  The cache
        # is built from the list of keys, so it must be dropped when that list is rebuilt.
        p = self._build(True, 'cs', 'runonce', 'fwd')
        G = p.model.G
        p.compute_totals(of=['G.s1.w'], wrt=['ivc.x1'])
        self.assertEqual(G._get_subjac_owners(), {})
        G._key_owner = stale = {('G.old.w', 'G.old.x'): 1}  # a key that nothing looks up
        p.compute_totals(of=['G.s1.w'], wrt=['ivc.x1'])
        self.assertIs(G._get_subjac_owners(), stale)  # same relevance, same keys
        J = p.compute_totals(of=['G.s2.w'], wrt=['ivc.x2'], return_format='array')
        assert_near_equal(J, [[3.0]], 1e-10)
        self.assertEqual(G._get_subjac_owners(), {})

    def test_new_point_after_the_relevance_changed(self):
        # The approximation that was set up again must also be evaluated at the current point.
        p = om.Problem()
        model = p.model
        ivc = model.add_subsystem('ivc', om.IndepVarComp())
        ivc.add_output('x1', 2.0)
        ivc.add_output('x2', 5.0)
        G = model.add_subsystem('G', om.Group())
        G.add_subsystem('s1', _Poly(c=1.0, k=2))
        G.add_subsystem('s2', _Poly(c=1.0, k=3))
        G.approx_totals(method='cs')
        model.connect('ivc.x1', 'G.s1.x')
        model.connect('ivc.x2', 'G.s2.x')
        p.setup(force_alloc_complex=True)
        for x1, x2 in ((2.0, 5.0), (3.0, 7.0)):
            p.set_val('ivc.x1', x1)
            p.set_val('ivc.x2', x2)
            p.run_model()
            J = p.compute_totals(of=['G.s1.out'], wrt=['ivc.x1'], return_format='array')
            assert_near_equal(J, [[1.0 + 2.0 * x1]], 1e-10)
            J = p.compute_totals(of=['G.s2.out'], wrt=['ivc.x2'], return_format='array')
            assert_near_equal(J, [[1.0 + 3.0 * x2 ** 2]], 1e-10)

    def test_linear_constraint_then_nonlinear_totals(self):
        # A driver computes the totals of its linear constraints once, with their own of and
        # wrt, and then the totals of the objective.  This is the pattern that stopped SLSQP at
        # a point that was not the optimum.
        p = om.Problem()
        model = p.model
        ivc = model.add_subsystem('ivc', om.IndepVarComp())
        ivc.add_output('x1', 2.0)
        ivc.add_output('x2', 5.0)
        G = model.add_subsystem('G', om.Group())
        G.add_subsystem('s1', _Triple())
        G.add_subsystem('s2', _Triple())
        G.approx_totals(method='cs')
        model.add_subsystem('obj', om.ExecComp('f = w1 ** 2 + w2 ** 2'))
        model.connect('ivc.x1', 'G.s1.x')
        model.connect('ivc.x2', 'G.s2.x')
        model.connect('G.s1.w', 'obj.w1')
        model.connect('G.s2.w', 'obj.w2')
        model.add_design_var('ivc.x1', lower=-10.0, upper=10.0)
        model.add_design_var('ivc.x2', lower=-10.0, upper=10.0)
        model.add_objective('obj.f')
        model.add_constraint('G.s1.w', upper=30.0, linear=True)
        p.driver = om.ScipyOptimizeDriver(optimizer='SLSQP', tol=1e-10, disp=False)
        p.setup(force_alloc_complex=True)
        p.run_driver()
        assert_near_equal(p.get_val('obj.f'), [0.0], 1e-8)


def _assert_broadcasts_matched(test, comm):
    """
    Check that no proc is left with a broadcast that the others did not take part in.

    A broadcast that was sent but not received is delivered to the next receive from that root.
    """
    for root in range(comm.size):
        sent = f'from {root}'
        test.assertEqual(comm.bcast(sent if comm.rank == root else None, root=root), sent)


@unittest.skipUnless(MPI and PETScVector, 'MPI and PETSc are required.')
class TestApproxGroupRelevanceChangeMPI(unittest.TestCase):
    """
    The relevance rebuild of an approximating group whose keys are not local on every proc.

    G.par.s1 runs on rank 0 and G.par.s2 on rank 1, while G.c1 and G.c2 are on both.  So each
    of G's keys has an owning rank, which broadcasts its part of every product to the other
    one.  The keys, and with them the owners, change when compute_totals is called with a
    different of and wrt.
    """

    N_PROCS = 2

    def _build(self, method, linear, mode):
        p = om.Problem(reports=False)
        model = p.model
        ivc = model.add_subsystem('ivc', om.IndepVarComp())
        ivc.add_output('x1', 2.0)
        ivc.add_output('x2', 5.0)
        G = model.add_subsystem('G', om.Group())
        par = G.add_subsystem('par', om.ParallelGroup())
        par.add_subsystem('s1', _Triple())
        par.add_subsystem('s2', _Triple())
        G.add_subsystem('c1', om.ExecComp('y = 2.0 * w'))
        G.add_subsystem('c2', om.ExecComp('y = 2.0 * w'))
        G.connect('par.s1.w', 'c1.w')
        G.connect('par.s2.w', 'c2.w')
        G.approx_totals(method=method)
        model.connect('ivc.x1', 'G.par.s1.x')
        model.connect('ivc.x2', 'G.par.s2.x')
        if linear == 'lnbgs':
            model.linear_solver = om.LinearBlockGS(atol=1e-12, rtol=1e-12, maxiter=100,
                                                   iprint=-1)
        elif linear == 'petsc':
            model.linear_solver = om.PETScKrylov(atol=1e-12, rtol=1e-12, iprint=-1)
        p.setup(mode=mode, force_alloc_complex=True)
        p.run_model()
        return p

    def _owners(self, *nums):
        # the keys of branch i are owned by the rank that s{i} runs on
        owners = {}
        for i in nums:
            owners['G.par.s%d.w' % i, 'G.par.s%d.x' % i] = i - 1
            owners['G.c%d.y' % i, 'G.par.s%d.x' % i] = i - 1
        return owners

    def test_totals_with_a_different_of_and_wrt(self):
        # Every proc must compute the same total, with the owners of the current keys.  With
        # the owners of the first call's keys, the rank that does not run s2 missed the
        # broadcast of the second call and returned 0.
        for method in ('fd', 'cs'):
            for linear in ('runonce', 'lnbgs', 'petsc'):
                for mode in ('fwd', 'rev'):
                    with self.subTest(method=method, linear=linear, mode=mode):
                        p = self._build(method, linear, mode)
                        G = p.model.G
                        for i in (1, 2, 1, 2):
                            J = p.compute_totals(of=[f'G.c{i}.y'], wrt=[f'ivc.x{i}'],
                                                 return_format='array')
                            assert_near_equal(J, [[6.0]], 1e-6)
                            if linear != 'petsc':  # which does not use relevance
                                self.assertEqual(G._get_subjac_owners(), self._owners(i))
                        _assert_broadcasts_matched(self, p.comm)

    def test_totals_that_grow_and_shrink(self):
        for linear in ('runonce', 'lnbgs'):
            for mode in ('fwd', 'rev'):
                with self.subTest(linear=linear, mode=mode):
                    p = self._build('cs', linear, mode)
                    G = p.model.G
                    J = p.compute_totals(of=['G.c1.y'], wrt=['ivc.x1'], return_format='array')
                    assert_near_equal(J, [[6.0]], 1e-10)
                    self.assertEqual(G._get_subjac_owners(), self._owners(1))
                    J = p.compute_totals(of=['G.c1.y', 'G.c2.y'], wrt=['ivc.x1', 'ivc.x2'],
                                         return_format='array')
                    assert_near_equal(J, 6.0 * np.eye(2), 1e-10)
                    self.assertEqual(G._get_subjac_owners(), self._owners(1, 2))
                    J = p.compute_totals(of=['G.c2.y'], wrt=['ivc.x2'], return_format='array')
                    assert_near_equal(J, [[6.0]], 1e-10)
                    self.assertEqual(G._get_subjac_owners(), self._owners(2))
                    J = p.compute_totals(of=['G.c1.y'], wrt=['ivc.x2'], return_format='array')
                    assert_near_equal(J, [[0.0]], 1e-10)
                    J = p.compute_totals(of=['G.c1.y'], wrt=['ivc.x1'], return_format='array')
                    assert_near_equal(J, [[6.0]], 1e-10)
                    self.assertEqual(G._get_subjac_owners(), self._owners(1))
                    _assert_broadcasts_matched(self, p.comm)

    def test_new_point_after_the_relevance_changed(self):
        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                ivc = model.add_subsystem('ivc', om.IndepVarComp())
                ivc.add_output('x1', 2.0)
                ivc.add_output('x2', 5.0)
                G = model.add_subsystem('G', om.Group())
                par = G.add_subsystem('par', om.ParallelGroup())
                par.add_subsystem('s1', om.ExecComp('w = x ** 2'))
                par.add_subsystem('s2', om.ExecComp('w = x ** 3'))
                G.add_subsystem('c1', om.ExecComp('y = 2.0 * w'))
                G.add_subsystem('c2', om.ExecComp('y = 2.0 * w'))
                G.connect('par.s1.w', 'c1.w')
                G.connect('par.s2.w', 'c2.w')
                G.approx_totals(method='cs')
                model.connect('ivc.x1', 'G.par.s1.x')
                model.connect('ivc.x2', 'G.par.s2.x')
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c1.y'], wrt=['ivc.x1'], return_format='array')
                assert_near_equal(J, [[8.0]], 1e-10)
                p.set_val('ivc.x1', 3.0)
                p.set_val('ivc.x2', 4.0)
                p.run_model()
                J = p.compute_totals(of=['G.c2.y'], wrt=['ivc.x2'], return_format='array')
                assert_near_equal(J, [[96.0]], 1e-10)
                J = p.compute_totals(of=['G.c1.y'], wrt=['ivc.x1'], return_format='array')
                assert_near_equal(J, [[12.0]], 1e-10)
                _assert_broadcasts_matched(self, p.comm)


if __name__ == '__main__':
    unittest.main()
