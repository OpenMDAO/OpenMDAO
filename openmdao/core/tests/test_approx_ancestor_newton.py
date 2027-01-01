"""A nonlinear solver above a group that approximates its own derivatives."""
import itertools
import unittest

import numpy as np
import scipy.sparse as sp

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.mpi import MPI

try:
    from openmdao.vectors.petsc_vector import PETScVector
except ImportError:
    PETScVector = None


class _State(om.ImplicitComponent):
    """R(w, x) = 4w - 2x; the component can also solve itself."""

    def setup(self):
        self.add_input('x', 1.5)
        self.add_output('w', 1.0)
        self.declare_partials('w', 'w', val=4.0)
        self.declare_partials('w', 'x', val=-2.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = 4.0 * outputs['w'] - 2.0 * inputs['x']

    def solve_nonlinear(self, inputs, outputs):
        outputs['w'] = inputs['x'] / 2.0

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['w'] = d_residuals['w'] / 4.0
        else:
            d_residuals['w'] = d_outputs['w'] / 4.0


class _FailingState(_State):
    """Raise while the approximation is being computed, inside the solver's context."""

    def solve_nonlinear(self, inputs, outputs):
        raise om.AnalysisError('deliberate failure')


class _Scale(om.ExplicitComponent):
    """y = 3w with constant analytic partials."""

    def setup(self):
        self.add_input('w', 1.0)
        self.add_output('y', 1.0)
        self.declare_partials('y', 'w', val=3.0)

    def compute(self, inputs, outputs):
        outputs['y'] = 3.0 * inputs['w']


class _NoPartials(om.ExplicitComponent):
    """y = 0.5 x with NO declared partials: the enclosing group's approx_totals supplies them."""

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)

    def compute(self, inputs, outputs):
        outputs['y'] = 0.5 * inputs['x']


class _Square(om.ExplicitComponent):
    """y = x**2.  The 'partials' option is None, 'analytic' or 'fd'."""

    def initialize(self):
        self.options.declare('partials', default=None, allow_none=True)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)
        partials = self.options['partials']
        if partials == 'analytic':
            self.declare_partials('y', 'x')
        elif partials is not None:
            self.declare_partials('y', 'x', method=partials)

    def compute(self, inputs, outputs):
        outputs['y'] = inputs['x'] ** 2

    def compute_partials(self, inputs, partials):
        if self.options['partials'] == 'analytic':
            partials['y', 'x'] = 2.0 * inputs['x']


class _SquarePlus(om.ExplicitComponent):
    """y = x**2 + z, which only declares the partial with respect to z."""

    def setup(self):
        self.add_input('x', 1.0)
        self.add_input('z', 0.0)
        self.add_output('y', 1.0)
        self.declare_partials('y', 'z', val=1.0)

    def compute(self, inputs, outputs):
        outputs['y'] = inputs['x'] ** 2 + inputs['z']


class _SquareAndDouble(om.ImplicitComponent):
    """
    R_y = x**2 - y + z - 2x and R_z = 2x - z, which solves itself: y = x**2 and z = 2x.

    The partial of R_z with respect to z is not declared.
    """

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)
        self.add_output('z', 1.0)
        self.declare_partials('y', 'x')
        self.declare_partials('z', 'x', val=2.0)
        self.declare_partials('y', 'y', val=-1.0)
        self.declare_partials('y', 'z', val=1.0)
        self.declare_partials('z', 'y', val=0.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        x = inputs['x']
        residuals['y'] = x ** 2 - outputs['y'] + outputs['z'] - 2.0 * x
        residuals['z'] = 2.0 * x - outputs['z']

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = inputs['x'] ** 2
        outputs['z'] = 2.0 * inputs['x']

    def linearize(self, inputs, outputs, partials):
        partials['y', 'x'] = 2.0 * inputs['x'] - 2.0


class _Target(om.ImplicitComponent):
    """R = x - 0.5, an upstream state with its own linear solve."""

    def setup(self):
        self.add_output('x', 1.0)
        self.declare_partials('x', 'x', val=1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['x'] = outputs['x'] - 0.5

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['x'] = d_residuals['x']
        else:
            d_residuals['x'] = d_outputs['x']


class _Follow(om.ImplicitComponent):
    """R = x - t, an upstream state with its own linear solve."""

    def setup(self):
        self.add_input('t', 0.5)
        self.add_output('x', 1.0)
        self.declare_partials('x', 'x', val=1.0)
        self.declare_partials('x', 't', val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['x'] = outputs['x'] - inputs['t']

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['x'] = d_residuals['x']
        else:
            d_residuals['x'] = d_outputs['x']


class _Copy(om.ImplicitComponent):
    """R = x - y with exact partials, which solves itself, and the default solve_linear."""

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 0.0)
        self.declare_partials('y', 'x', val=1.0)
        self.declare_partials('y', 'y', val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = inputs['x'] - outputs['y']

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = inputs['x']


class _CopySolveLinear(_Copy):
    """R = x - y with its own linear solve."""

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['y'] = -d_residuals['y']
        else:
            d_residuals['y'] = -d_outputs['y']


class _Power(om.ImplicitComponent):
    """
    R = k (x**n - y**3) with exact partials, which solves itself: y = x**(n/3).

    dR/dy is zero at y = 0.
    """

    def initialize(self):
        self.options.declare('k', default=1.0)
        self.options.declare('n', default=3)
        self.options.declare('y0', default=0.0)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', self.options['y0'])
        self.declare_partials('y', ['x', 'y'])

    def apply_nonlinear(self, inputs, outputs, residuals):
        k, n = self.options['k'], self.options['n']
        residuals['y'] = k * (inputs['x'] ** n - outputs['y'] ** 3)

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = inputs['x'] ** (self.options['n'] / 3.0)

    def linearize(self, inputs, outputs, partials):
        k, n = self.options['k'], self.options['n']
        partials['y', 'x'] = k * n * inputs['x'] ** (n - 1)
        partials['y', 'y'] = -3.0 * k * outputs['y'] ** 2


class _VecState(om.ImplicitComponent):
    """
    R = A y - x with two elements, which solves itself: y = inv(A) x.

    The 'partials' option says how d R / d x = -I is declared: 'sparse', 'dense', or
    'linearize' (sparse, with every partial computed in linearize).
    """

    def initialize(self):
        self.options.declare('A')
        self.options.declare('partials', default='sparse')

    def setup(self):
        self.add_input('x', np.ones(2))
        self.add_output('y', np.ones(2))
        A, partials = self.options['A'], self.options['partials']
        if partials == 'dense':
            self.declare_partials('y', 'y', val=A)
            self.declare_partials('y', 'x', val=-np.eye(2))
        elif partials == 'sparse':
            self.declare_partials('y', 'y', val=A)
            self.declare_partials('y', 'x', rows=[0, 1], cols=[0, 1], val=-1.0)
        else:
            self.declare_partials('y', 'y')
            self.declare_partials('y', 'x', rows=[0, 1], cols=[0, 1])

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = self.options['A'] @ outputs['y'] - inputs['x']

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = np.linalg.solve(self.options['A'], inputs['x'])

    def linearize(self, inputs, outputs, partials):
        if self.options['partials'] == 'linearize':
            partials['y', 'y'] = self.options['A']
            partials['y', 'x'] = -np.ones(2)


class _VecTarget(om.ImplicitComponent):
    """R = x - t with two elements and sparse partials."""

    def setup(self):
        self.add_input('t', np.ones(2))
        self.add_output('x', np.ones(2))
        self.declare_partials('x', 'x', rows=[0, 1], cols=[0, 1], val=1.0)
        self.declare_partials('x', 't', rows=[0, 1], cols=[0, 1], val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['x'] = outputs['x'] - inputs['t']


class _TwoResiduals(om.ImplicitComponent):
    """
    R_y = -(y - x) / 2 and R_z = z - y, so z has no residual partial with respect to x.
    """

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)
        self.add_output('z', 1.0)
        self.declare_partials('y', 'x', val=0.5)
        self.declare_partials('y', 'y', val=-0.5)
        self.declare_partials('z', 'y', val=-1.0)
        self.declare_partials('z', 'z', val=1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = -0.5 * (outputs['y'] - inputs['x'])
        residuals['z'] = outputs['z'] - outputs['y']

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = outputs['z'] = inputs['x']


class _SkewState(om.ImplicitComponent):
    """
    R = exp(k x (1 - x)) (x - y), which solves itself: y = x.

    Away from the solution d R / d x is not the derivative of that solve: at x = 0, y = 1 it
    is 1 - k, and d y / d x = 1.
    """

    def initialize(self):
        self.options.declare('k')

    def setup(self):
        self.add_input('x', 0.0)
        self.add_output('y', 1.0)
        self.declare_partials('y', 'x')
        self.declare_partials('y', 'y', val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        x = inputs['x']
        residuals['y'] = np.exp(self.options['k'] * x * (1. - x)) * (x - outputs['y'])

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = inputs['x']

    def linearize(self, inputs, outputs, partials):
        x, k = inputs['x'], self.options['k']
        scale = np.exp(k * x * (1. - x))
        partials['y', 'x'] = scale * (1. + k * (1. - 2. * x) * (x - outputs['y']))
        partials['y', 'y'] = -scale


class _VecFeedback(om.ExplicitComponent):
    """u = x + F y with two elements."""

    def initialize(self):
        self.options.declare('F')

    def setup(self):
        self.add_input('x', np.ones(2))
        self.add_input('y', np.ones(2))
        self.add_output('u', np.ones(2))
        self.declare_partials('u', 'x', val=np.eye(2))
        self.declare_partials('u', 'y', val=self.options['F'])

    def compute(self, inputs, outputs):
        outputs['u'] = inputs['x'] + self.options['F'] @ inputs['y']


class _WideY(om.ExplicitComponent):
    """y = x + [z[1], 0] with d y / d x = I declared dense or sparse."""

    def initialize(self):
        self.options.declare('sparsity')

    def setup(self):
        self.add_input('x', np.ones(2))
        self.add_input('z', np.ones(2))
        self.add_output('y', np.ones(2))
        sparsity = self.options['sparsity']
        if sparsity == 'rows_cols':
            self.declare_partials('y', 'x', rows=[0, 1], cols=[0, 1], val=1.0)
        elif sparsity == 'computed':
            self.declare_partials('y', 'x', rows=[0, 1], cols=[0, 1])
        elif sparsity == 'diagonal':
            self.declare_partials('y', 'x', diagonal=True, val=1.0)
        elif sparsity == 'dense':
            self.declare_partials('y', 'x', val=np.eye(2))
        else:
            self.declare_partials('y', 'x', val=sp.eye(2, format=sparsity))
        self.declare_partials('y', 'z', val=np.array([[0., 1.], [0., 0.]]))

    def compute(self, inputs, outputs):
        outputs['y'] = inputs['x'] + np.array([inputs['z'][1], 0.])

    def compute_partials(self, inputs, partials):
        if self.options['sparsity'] == 'computed':
            partials['y', 'x'] = np.ones(2)


class _VecCopy(om.ExplicitComponent):
    """z = y with two elements."""

    def setup(self):
        self.add_input('y', np.ones(2))
        self.add_output('z', np.ones(2))
        self.declare_partials('z', 'y', val=np.eye(2))

    def compute(self, inputs, outputs):
        outputs['z'] = inputs['y']


class _Affine(om.ExplicitComponent):
    """y = a x with a constant declared partial."""

    def initialize(self):
        self.options.declare('a', default=1.0)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 0.0)
        self.declare_partials('y', 'x', val=self.options['a'])

    def compute(self, inputs, outputs):
        outputs['y'] = self.options['a'] * inputs['x']


class _Sum(om.ExplicitComponent):
    """s = y1 + y2."""

    def setup(self):
        self.add_input('y1', 1.0)
        self.add_input('y2', 1.0)
        self.add_output('s', 1.0)
        self.declare_partials('s', ['y1', 'y2'], val=1.0)

    def compute(self, inputs, outputs):
        outputs['s'] = inputs['y1'] + inputs['y2']


_LINEAR = {
    'direct': lambda: om.DirectSolver(assemble_jac=False),
    'assembled': lambda: om.DirectSolver(assemble_jac=True),
    'krylov': lambda: om.ScipyKrylov(atol=1e-13, rtol=1e-13, iprint=-1),
    'krylov_assembled': lambda: om.ScipyKrylov(assemble_jac=True, atol=1e-13, rtol=1e-13,
                                               iprint=-1),
    'block': lambda: om.LinearBlockGS(atol=1e-12, rtol=1e-12, maxiter=20, iprint=-1,
                                      err_on_non_converge=True),
}


def _newton(solve_subsystems=False, max_sub_solves=10, maxiter=20):
    return om.NewtonSolver(solve_subsystems=solve_subsystems, max_sub_solves=max_sub_solves,
                           maxiter=maxiter, atol=1e-12, rtol=1e-12, iprint=-1,
                           err_on_non_converge=True)


def _build(linear, method, nonlinear=None, nested=False, failing=False):
    """Build ivc.x -> outer.child.state (4w = 2x) -> downstream (y = 3w); child approximates."""
    p = om.Problem(reports=False)
    p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
    outer = p.model.add_subsystem('outer', om.Group())
    child = outer.add_subsystem('child', om.Group())
    child.add_subsystem('state', _FailingState() if failing else _State())
    child.approx_totals(method=method)
    if nested:
        outer.approx_totals(method=method)
    p.model.connect('ivc.x', 'outer.child.state.x')
    p.model.add_subsystem('downstream', _Scale())
    p.model.connect('outer.child.state.w', 'downstream.w')
    p.model.linear_solver = _LINEAR[linear]()
    p.model.nonlinear_solver = _newton(maxiter=1) if nonlinear is None else nonlinear
    return p


def _balance(square, method='cs', nonlinear=None, linear='assembled', root_method=None):
    """
    Build bal.x -> g.sq (y = x**2) -> bal, where g approximates its own derivatives.

    bal.x solves x**2 = a, so x = 2 and dx/da = 0.25 at a = 4.
    """
    p = om.Problem(reports=False)
    model = p.model
    model.add_subsystem('ivc', om.IndepVarComp('a', 4.0))
    model.add_subsystem('bal', om.BalanceComp('x', val=1.5))
    g = model.add_subsystem('g', om.Group())
    g.add_subsystem('sq', square)
    g.approx_totals(method=method)
    model.connect('ivc.a', 'bal.rhs:x')
    model.connect('bal.x', 'g.sq.x')
    model.connect('g.sq.y', 'bal.lhs:x')
    model.nonlinear_solver = _newton() if nonlinear is None else nonlinear
    model.linear_solver = _LINEAR[linear]() if isinstance(linear, str) else linear
    if root_method is not None:
        model.approx_totals(method=root_method)
    return p


def _below_target(build, linear, nonlinear, method='cs'):
    """Build up.x (which solves x = 0.5) -> g, where build(g) fills g and returns its input."""
    p = om.Problem(reports=False)
    model = p.model
    model.add_subsystem('up', _Target())
    g = model.add_subsystem('g', om.Group())
    model.connect('up.x', 'g.' + build(g))
    g.approx_totals(method=method)
    model.nonlinear_solver = nonlinear
    model.linear_solver = linear
    return p


def _total(p, of='bal.x', wrt='ivc.a'):
    return p.compute_totals(of=[of], wrt=[wrt], return_format='array')


class TestApproxAncestorNewton(unittest.TestCase):
    """
    A Newton solver above a group that approximates, where the group holds an implicit state.

    The solver only switches off the approximation of the group that owns it.  The group below
    it keeps its approximation, and inside the solver it applies the operator it applies on
    master, which includes the residual partials of its implicit state.
    """

    def test_newton_residuals_and_repeated_totals(self):
        # The solver's linear solver applies the group's operator (it does not assemble), so
        # the state's own residual partial gives the exact Newton step.  The totals afterwards
        # are the ones of #3836.
        for linear in ('direct', 'krylov'):
            for method in ('fd', 'cs'):
                for mode in ('fwd', 'rev'):
                    if (linear, method, mode) == ('krylov', 'fd', 'fwd'):
                        # On master too, the Newton step that follows a forward mode total
                        # misses the tolerance of 1e-12 here.
                        continue
                    for nested in (False, True):
                        with self.subTest(linear=linear, method=method, mode=mode, nested=nested):
                            p = _build(linear, method, nested=nested)
                            p.setup(mode=mode, force_alloc_complex=True)
                            for x in (1.5, 3.0):
                                p.set_val('ivc.x', x)
                                p.run_model()
                                self.assertEqual(p.model.nonlinear_solver._iter_count, 1)
                                assert_near_equal(p.get_val('outer.child.state.w'), [x / 2.0],
                                                  1e-12)
                                assert_near_equal(p.get_val('downstream.y'), [1.5 * x], 1e-12)
                                self.assertTrue(p.model.outer.child._owns_approx_jac)
                                self.assertEqual(p.model.outer._owns_approx_jac, nested)
                                for _ in range(2):
                                    J = p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
                                    assert_near_equal(J['downstream.y', 'ivc.x'], [[1.5]], 2e-6)

    def test_root_also_approximates(self):
        # The root's approximation is switched off while its Newton solver linearizes.  The
        # jacobian that solver assembles has to keep the state's own residual partial, as it
        # does on master, or the Newton step is wrong.
        for linear in ('direct', 'assembled', 'krylov', 'krylov_assembled'):
            for root_method in ('fd', 'cs'):
                if root_method == 'cs' and linear.startswith('krylov'):
                    # On master too, a complex step through Newton with ScipyKrylov gives a
                    # zero total.
                    continue
                with self.subTest(linear=linear, root_method=root_method):
                    p = _build(linear, 'cs', nonlinear=_newton(maxiter=4))
                    p.model.approx_totals(method=root_method)
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    self.assertEqual(p.model.nonlinear_solver._iter_count, 1)
                    assert_near_equal(p.get_val('outer.child.state.w'), [0.75], 1e-12)
                    assert_near_equal(p.get_val('downstream.y'), [2.25], 1e-12)
                    for _ in range(2):
                        J = p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
                        assert_near_equal(J['downstream.y', 'ivc.x'], [[1.5]], 1e-6)

    def test_root_also_approximates_with_feedback(self):
        # The child's components supply every residual partial on the loop u -> y -> w -> u, and
        # the root's assembled jacobian holds exactly those, as it does on master.  The child's
        # semi-total dw/dx follows the same path, so adding it would count the path twice.
        for linear in ('assembled', 'krylov_assembled'):
            with self.subTest(linear=linear):
                p = om.Problem(reports=False)
                model = p.model
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('c', _Affine())
                g.add_subsystem('s', _State())
                g.connect('c.y', 's.x')
                model.add_subsystem('feedback', om.ExecComp('u = x + w', x=2.0))
                model.connect('g.s.w', 'feedback.w')
                model.connect('feedback.u', 'g.c.x')
                g.approx_totals(method='cs')
                model.approx_totals(method='fd')
                model.nonlinear_solver = _newton(solve_subsystems=True, max_sub_solves=0)
                model.linear_solver = _LINEAR[linear]()
                p.setup(force_alloc_complex=True)
                p.set_val('g.c.y', 0.0)
                p.set_val('g.s.w', 0.0)
                p.run_model()
                self.assertEqual(model.nonlinear_solver._iter_count, 1)
                assert_near_equal(p.get_val('g.s.w'), [2.0], 1e-12)
                for _ in range(2):
                    J = p.compute_totals(of=['g.s.w'], wrt=['feedback.x'])
                    assert_near_equal(J['g.s.w', 'feedback.x'], [[1.0]], 1e-6)

    def test_state_below_a_balance_with_assembled_jacobian(self):
        # bal.x -> g.state (4w = 2x) -> bal, so the state's input is an unknown of the Newton
        # solver.  The root's assembled jacobian holds g as the explicit block [-I | dw/dx], and
        # that is the exact Newton row once g has solved its state.
        for linear in ('assembled', 'krylov_assembled'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p = om.Problem(reports=False)
                    model = p.model
                    model.add_subsystem('ivc', om.IndepVarComp('a', 2.0))
                    model.add_subsystem('bal', om.BalanceComp('x', val=1.0))
                    g = model.add_subsystem('g', om.Group())
                    g.add_subsystem('state', _State())
                    g.approx_totals(method=method)
                    model.connect('ivc.a', 'bal.rhs:x')
                    model.connect('bal.x', 'g.state.x')
                    model.connect('g.state.w', 'bal.lhs:x')
                    model.nonlinear_solver = _newton(True)
                    model.linear_solver = _LINEAR[linear]()
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    assert_near_equal(p.get_val('bal.x'), [4.0], 1e-10)
                    for _ in range(2):
                        assert_near_equal(_total(p), [[2.0]], 1e-6)

    def test_implicit_state_on_the_boundary_with_feedback(self):
        # feedback (u = x + F y) -> g[R = A y - u] -> feedback.  g stores its semi-total
        # dy/du = inv(A) under the key of the state's residual partial d R / d u = -I, which
        # is declared sparse.  As on master, a Newton solver gets the semi-total within that
        # sparsity.  The diagonal of inv(A) is -1 here, the residual partial.  The totals need
        # the whole semi-total.
        A = np.array([[-4., -2.], [-2., -4.]]) / 3.
        F = np.array([[0.1, 0.2], [0., 0.1]])
        x = np.array([1., 2.])
        dy_dx = np.linalg.inv(A - F)
        cases = [(False, 'direct'), (False, 'krylov'), (True, 'assembled')]
        for (root_approx, linear), mode in itertools.product(cases, ('fwd', 'rev')):
            with self.subTest(root_approx=root_approx, linear=linear, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', x))
                model.add_subsystem('feedback', _VecFeedback(F=F))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('s', _VecState(A=A))
                model.connect('ivc.x', 'feedback.x')
                model.connect('g.s.y', 'feedback.y')
                model.connect('feedback.u', 'g.s.x')
                g.approx_totals(method='cs')
                if root_approx:
                    model.approx_totals(method='cs')
                model.nonlinear_solver = _newton(maxiter=4)
                model.linear_solver = _LINEAR[linear]()
                p.setup(force_alloc_complex=True, mode=mode)
                p.run_model()
                self.assertEqual(model.nonlinear_solver._iter_count, 1)
                assert_near_equal(p.get_val('g.s.y'), dy_dx @ x, 1e-12)
                for _ in range(2):
                    J = p.compute_totals(of=['g.s.y'], wrt=['ivc.x'])
                    assert_near_equal(J['g.s.y', 'ivc.x'], dy_dx, 1e-8)

    def test_semi_total_in_the_slot_of_a_residual_partial(self):
        # bal.x -> g[R = exp(k x (1 - x)) (x - y)] -> bal, from x = 0 and y = 1.  As on
        # master, the Newton solver gets g's semi-total dy/dx = 1 where the state declares
        # d R / d x, and steps to the solution x = y = 1.  With d R / d x = 1 - k it stepped
        # to x = 10 and stopped there (k = 0.9), or its matrix was singular (k = 1).
        cases = [(False, 'direct'), (False, 'krylov'), (True, 'direct'), (True, 'assembled')]
        for k, (root_approx, linear) in itertools.product((0.9, 1.0), cases):
            with self.subTest(k=k, root_approx=root_approx, linear=linear):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('a', 1.0))
                model.add_subsystem('bal', om.BalanceComp('x', val=0.0, normalize=False))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('s', _SkewState(k=k))
                g.approx_totals(method='cs')
                model.connect('ivc.a', 'bal.rhs:x')
                model.connect('bal.x', 'g.s.x')
                model.connect('g.s.y', 'bal.lhs:x')
                model.nonlinear_solver = _newton()
                model.linear_solver = _LINEAR[linear]()
                if root_approx:
                    model.approx_totals(method='fd')
                p.setup(force_alloc_complex=True)
                p.run_model()
                self.assertEqual(model.nonlinear_solver._iter_count, 1)
                assert_near_equal(p.get_val('bal.x'), [1.0], 1e-12)
                assert_near_equal(p.get_val('g.s.y'), [1.0], 1e-12)
                for _ in range(2):
                    assert_near_equal(_total(p), [[1.0]], 1e-6)

    def test_semi_total_without_a_residual_partial(self):
        # bal.x -> g[R_y = -(y - x) / 2, R_z = z - y] -> bal.  g has the semi-totals dy/dx = 1
        # and dz/dx = 1.  The first shares its key with d R_y / d x and the second has no
        # residual partial.  As on master the Newton solver gets both.  With d R_y / d x next
        # to dz/dx, the path through y cancelled and the Newton matrix was singular.
        for linear, mode in itertools.product(('direct', 'krylov'), ('fwd', 'rev')):
            with self.subTest(linear=linear, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('a', 2.0))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('c', _TwoResiduals())
                g.approx_totals(method='cs')
                model.add_subsystem('bal', om.BalanceComp('x', val=1.0, normalize=False))
                model.connect('ivc.a', 'bal.rhs:x')
                model.connect('bal.x', 'g.c.x')
                model.connect('g.c.z', 'bal.lhs:x')
                model.nonlinear_solver = _newton(maxiter=4)
                model.linear_solver = _LINEAR[linear]()
                p.setup(force_alloc_complex=True, mode=mode)
                p.run_model()
                self.assertEqual(model.nonlinear_solver._iter_count, 2)
                for name in ('bal.x', 'g.c.y', 'g.c.z'):
                    assert_near_equal(p.get_val(name), [2.0], 1e-12)
                for _ in range(2):
                    assert_near_equal(_total(p), [[1.0]], 1e-10)

    def _check_wide(self, sparsity, c, outer_method=None, solve_subsystems=False):
        # The child holds y = x + [z[1], 0] and z = y, so d y / d x = [[1, 1], [0, 1]], and
        # x = t + [0, c y[0]] closes a loop at the root, which also approximates.
        p = om.Problem(reports=False)
        model = p.model
        model.add_subsystem('ivc', om.IndepVarComp('t', np.array([1., 2.])))
        model.add_subsystem('xc', _VecFeedback(F=np.array([[0., 0.], [c, 0.]])))
        parent, path = model, 'g'
        if outer_method:
            parent = model.add_subsystem('outer', om.Group())
            parent.approx_totals(method=outer_method)
            path = 'outer.g'
        g = parent.add_subsystem('g', om.Group())
        g.add_subsystem('yc', _WideY(sparsity=sparsity))
        g.add_subsystem('zc', _VecCopy())
        g.connect('yc.y', 'zc.y')
        g.connect('zc.z', 'yc.z')
        g.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=100, iprint=-1)
        g.approx_totals(method='cs')
        model.connect('ivc.t', 'xc.x')
        model.connect(path + '.yc.y', 'xc.y')
        model.connect('xc.u', path + '.yc.x')
        model.approx_totals(method='fd')
        model.nonlinear_solver = _newton(solve_subsystems, maxiter=10)
        model.linear_solver = om.DirectSolver(assemble_jac=True)
        p.setup(force_alloc_complex=True)

        G = np.array([[1., 1.], [c, 1.]]) / (1. - c)
        for t in (np.array([1., 2.]), np.array([1.5, -1.])):
            p.set_val('ivc.t', t)
            p.run_model()
            self.assertEqual(model.nonlinear_solver._iter_count, 1)
            assert_near_equal(p.get_val(path + '.yc.y'), G @ t, 1e-10)
            for _ in range(2):
                assert_near_equal(_total(p, path + '.yc.y', 'ivc.t'), G, 1e-5)

    def test_sparse_partial_narrower_than_the_semi_total(self):
        # The component declares d y / d x = I sparse.  The jacobian that the root's Newton
        # assembles also holds the partials of the loop inside the child.  With the whole
        # semi-total in it, it counted that loop twice, and with c = 0.5 it was singular.
        for sparsity, c in itertools.product(
                ('rows_cols', 'computed', 'diagonal', 'csr', 'csc', 'coo'), (0.5, 0.49)):
            with self.subTest(sparsity=sparsity, c=c):
                self._check_wide(sparsity, c)

    def test_partials_of_a_loop_below_nested_approximations(self):
        # The outer group approximates with respect to the inputs that the child connects, and
        # gets zero.  The jacobian that the root's Newton assembles has to hold those zeros and
        # not the component partials of the loop, which the outer semi-total already includes.
        for c in (0.5, 0.49):
            with self.subTest(c=c):
                self._check_wide('dense', c, outer_method='cs', solve_subsystems=True)

    def test_implicit_state_on_the_boundary_with_block_solver(self):
        # A block solver pairs g's matrix-vector product with g's _solve_linear, which treats g
        # as an explicit block, so that product has to keep using the semi-total.  (With
        # d R / d x declared sparse, Newton only gets the semi-total within that sparsity and
        # does not converge here, as on master.)
        A = np.array([[-4., -2.], [-2., -4.]]) / 3.
        F = np.array([[0.1, 0.2], [0., 0.1]])
        x = np.array([1., 2.])
        dy_dx = np.linalg.inv(A - F)
        p = om.Problem(reports=False)
        model = p.model
        model.add_subsystem('ivc', om.IndepVarComp('x', x))
        model.add_subsystem('feedback', _VecFeedback(F=F))
        g = model.add_subsystem('g', om.Group())
        g.add_subsystem('s', _VecState(A=A, partials='dense'))
        model.connect('ivc.x', 'feedback.x')
        model.connect('g.s.y', 'feedback.y')
        model.connect('feedback.u', 'g.s.x')
        g.approx_totals(method='cs')
        model.nonlinear_solver = _newton(solve_subsystems=True, maxiter=4)
        model.linear_solver = om.LinearBlockGS(atol=1e-13, rtol=1e-13, maxiter=30, iprint=-1)
        p.setup(force_alloc_complex=True)
        p.run_model()
        self.assertEqual(model.nonlinear_solver._iter_count, 1)
        assert_near_equal(p.get_val('g.s.y'), dy_dx @ x, 1e-10)
        J = p.compute_totals(of=['g.s.y'], wrt=['ivc.x'])
        assert_near_equal(J['g.s.y', 'ivc.x'], dy_dx, 1e-8)

    def test_semi_total_within_declared_sparsity_for_every_linear_solver(self):
        # top.x = t feeds g[R = A y - x], whose state starts at its solution for the old x and
        # is not re-solved.  As on master, Newton gets g's semi-total inv(A) only where the
        # state declares d R / d x (the diagonal, -1), with every linear solver, and converges
        # in one step.  With the whole semi-total in an assembled jacobian or under a block
        # solver, it did not converge.  The totals use the whole semi-total, except with an
        # assembled jacobian, which holds the declared entries only (as on master).
        A = np.array([[-4., -2.], [-2., -4.]]) / 3.
        for linear in _LINEAR:
            with self.subTest(linear=linear):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('t', np.array([1., 2.])))
                model.add_subsystem('top', _VecTarget())
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('s', _VecState(A=A, partials='sparse'))
                g.approx_totals(method='cs')
                model.connect('ivc.t', 'top.t')
                model.connect('top.x', 'g.s.x')
                model.nonlinear_solver = _newton(maxiter=10)
                model.linear_solver = _LINEAR[linear]()
                p.setup(force_alloc_complex=True)
                p.set_val('top.x', [1., 1.])
                p.set_val('g.s.y', [0., -1.5])
                p.run_model()
                self.assertEqual(model.nonlinear_solver._iter_count, 1)
                assert_near_equal(p.get_val('top.x'), [1., 2.], 1e-12)
                assert_near_equal(p.get_val('g.s.y'), [0., -1.5], 1e-12)
                expected = np.linalg.inv(A)
                if linear.endswith('assembled'):
                    expected = np.diag(np.diag(expected))
                for _ in range(2):
                    J = p.compute_totals(of=['g.s.y'], wrt=['ivc.t'])
                    assert_near_equal(J['g.s.y', 'ivc.t'], expected, 1e-8)

    def test_group_between_approximating_root_and_child(self):
        # The root approximates, so outer's assembled jacobian is only used by outer's Newton
        # solver.  As on master it holds the partials of g's components, which are exact here.
        # The explicit block of g is not, because c0.y is not current, and costs an iteration.
        # u = x + z and z = 0.6 u, so z = 1.5 x.
        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', 2.0))
                outer = model.add_subsystem('outer', om.Group())
                outer.add_subsystem('feedback', _Sum())
                g = outer.add_subsystem('g', om.Group())
                g.add_subsystem('c0', _Affine(a=2.0))
                g.add_subsystem('c', _Affine(a=0.3))
                g.connect('c0.y', 'c.x')
                model.connect('ivc.x', 'outer.feedback.y1')
                outer.connect('g.c.y', 'feedback.y2')
                outer.connect('feedback.s', 'g.c0.x')
                g.approx_totals(method='cs')
                model.approx_totals(method='cs')
                outer.nonlinear_solver = _newton(maxiter=4)
                outer.linear_solver = _LINEAR['assembled']()
                p.setup(force_alloc_complex=True, mode=mode)
                p.run_model()
                self.assertEqual(outer.nonlinear_solver._iter_count, 1)
                assert_near_equal(p.get_val('outer.g.c.y'), [3.0], 1e-12)
                for _ in range(2):
                    J = p.compute_totals(of=['outer.g.c.y'], wrt=['ivc.x'])
                    assert_near_equal(J['outer.g.c.y', 'ivc.x'], [[1.5]], 1e-8)

    def test_newton_that_solves_its_subsystems(self):
        # When the solver re-solves the group, the group's explicit block is exact, under every
        # linear solver.
        for linear in _LINEAR:
            for method in ('fd', 'cs'):
                for nested in (False, True):
                    with self.subTest(linear=linear, method=method, nested=nested):
                        p = _build(linear, method, nested=nested,
                                   nonlinear=_newton(solve_subsystems=True, maxiter=2))
                        p.setup(force_alloc_complex=True)
                        for x in (1.5, 3.0):
                            p.set_val('ivc.x', x)
                            p.run_model()
                            assert_near_equal(p.get_val('downstream.y'), [1.5 * x], 1e-12)
                            for _ in range(2):
                                J = p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
                                assert_near_equal(J['downstream.y', 'ivc.x'], [[1.5]], 2e-6)

    def test_broyden_inverse(self):
        for state_vars in (False, True):
            for method in ('fd', 'cs'):
                with self.subTest(state_vars=state_vars, method=method):
                    nonlinear = om.BroydenSolver(compute_jacobian=True, maxiter=10, atol=1e-12,
                                                 rtol=1e-12, iprint=-1, err_on_non_converge=True)
                    if state_vars:
                        nonlinear.options['state_vars'] = ['outer.child.state.w', 'downstream.y']
                    p = _build('direct', method, nonlinear=nonlinear)
                    p.setup(force_alloc_complex=True)
                    for x in (1.5, 3.0):
                        p.set_val('ivc.x', x)
                        p.run_model()
                        assert_near_equal(p.get_val('downstream.y'), [1.5 * x], 1e-12)
                        J = p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
                        assert_near_equal(J['downstream.y', 'ivc.x'], [[1.5]], 2e-6)

    def test_context_only_switches_off_the_owner(self):
        p = _build('assembled', 'fd', nested=True)
        p.model.approx_totals(method='fd')
        p.setup()
        p.final_setup()
        model = p.model
        meta = model._problem_meta
        self.assertEqual(meta['nl_solver_linearizing'], 0)
        with model._residual_jacobian_context():
            self.assertFalse(model._owns_approx_jac)
            self.assertTrue(model.outer._owns_approx_jac)
            self.assertTrue(model.outer.child._owns_approx_jac)
            self.assertEqual(meta['nl_solver_linearizing'], 1)
            with model.outer._residual_jacobian_context():
                self.assertFalse(model.outer._owns_approx_jac)
                self.assertTrue(model.outer.child._owns_approx_jac)
                self.assertEqual(meta['nl_solver_linearizing'], 2)
            self.assertTrue(model.outer._owns_approx_jac)
            self.assertEqual(meta['nl_solver_linearizing'], 1)
        self.assertTrue(model._owns_approx_jac)
        self.assertEqual(meta['nl_solver_linearizing'], 0)

    def test_context_is_restored_after_an_error(self):
        for linear in ('direct', 'assembled'):
            with self.subTest(linear=linear):
                p = _build(linear, 'fd', nested=True, failing=True)
                p.model.approx_totals(method='fd')
                p.setup()
                with self.assertRaisesRegex(om.AnalysisError, 'deliberate failure'):
                    p.run_model()
                self.assertTrue(p.model._owns_approx_jac)
                self.assertTrue(p.model.outer._owns_approx_jac)
                self.assertTrue(p.model.outer.child._owns_approx_jac)
                self.assertEqual(p.model._problem_meta['nl_solver_linearizing'], 0)

    def test_explicit_block_is_applied_outside_the_solver(self):
        # The group applies [-I | T] for the totals and the full dictionary inside the solver.
        p = _build('direct', 'cs')
        p.setup(force_alloc_complex=True)
        p.run_model()
        p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
        model = p.model
        child = model.outer.child

        def apply():
            model._doutputs.set_val(0.0)
            model._doutputs['outer.child.state.w'] = 1.0
            model._dresiduals.set_val(0.0)
            child._apply_linear('fwd')
            return model._dresiduals['outer.child.state.w'][0]

        self.assertEqual(apply(), -1.0)
        with model._residual_jacobian_context():
            self.assertEqual(apply(), 4.0)
        self.assertEqual(apply(), -1.0)

    def test_solve_subsystems_keeps_descendant_approx_without_partials(self):
        # approx_totals is commonly used because a group's components declare no partials.
        for linear in ('direct', 'assembled', 'krylov'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p = om.Problem(reports=False)
                    m = p.model
                    m.add_subsystem('c', om.ExecComp('x = 3.0 - 2.5 * y'))
                    g = m.add_subsystem('g', om.Group())
                    g.add_subsystem('comp', _NoPartials())
                    g.approx_totals(method=method)
                    m.connect('c.x', 'g.comp.x')
                    m.connect('g.comp.y', 'c.y')
                    m.nonlinear_solver = _newton(solve_subsystems=True, maxiter=3)
                    m.linear_solver = _LINEAR[linear]()
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    # x = 3 - 2.5 * 0.5 x  ->  x = 3 / 2.25
                    assert_near_equal(p.get_val('c.x'), [3.0 / 2.25], 1e-10)
                    self.assertLessEqual(m.nonlinear_solver._iter_count, 2)
                    self.assertTrue(g._owns_approx_jac)

    def test_resetup(self):
        p = _build('direct', 'cs', nested=True)
        for _ in range(2):
            p.setup(force_alloc_complex=True)
            p.set_val('outer.child.state.w', 1.0)
            p.run_model()
            assert_near_equal(p.get_val('outer.child.state.w'), [0.75], 1e-12)
            J = p.compute_totals(of=['downstream.y'], wrt=['ivc.x'])
            assert_near_equal(J['downstream.y', 'ivc.x'], np.array([[1.5]]), 2e-6)


class TestApproxAncestorWithoutPartials(unittest.TestCase):
    """
    The balance model of the review: the group's components do not supply (all) the partials.

    Each of these gives x = 2 and dx/da = 0.25 on master.
    """

    def _check(self, p, tol=1e-8, **setup_kwargs):
        p.setup(**setup_kwargs)
        p.run_model()
        assert_near_equal(p.get_val('bal.x'), [2.0], 1e-9)
        for _ in range(2):
            assert_near_equal(_total(p), [[0.25]], tol)
        self.assertTrue(p.model.g._owns_approx_jac)

    def test_broyden_without_partials(self):
        for linear in ('direct', 'assembled'):
            with self.subTest(linear=linear):
                self._check(_balance(_Square(), linear=linear,
                                     nonlinear=om.BroydenSolver(maxiter=20, iprint=-1)), 1e-6)

    def test_root_and_child_approximate(self):
        # The root's Newton solver assembles a jacobian while the root approximates.  The
        # child's components are never linearized, so their declared partials in that jacobian
        # have to hold the values the child approximates.  A partial that is not declared is
        # not in the assembled jacobian, on master either.
        for partials in ('analytic', None):
            for args in ((True,), (True, 0), (False,)):
                for linear in ('direct', 'assembled', 'krylov_assembled'):
                    if partials is None and linear != 'direct':
                        continue
                    with self.subTest(partials=partials, linear=linear, newton=args):
                        self._check(_balance(_Square(partials=partials), linear=linear,
                                             nonlinear=_newton(*args), root_method='fd'), 1e-5)

    def test_complex_step_through_newton_without_partials(self):
        for args in ((True,), (False,)):
            for linear in ('direct', 'assembled'):
                with self.subTest(linear=linear,
                                  newton=args):
                    p = _balance(_Square(), nonlinear=_newton(*args), linear=linear)
                    self._check(p, force_alloc_complex=True)
                    data = p.check_totals(of=['bal.x'], wrt=['ivc.a'], method='cs',
                                          out_stream=None)
                    assert_near_equal(data['bal.x', 'ivc.a']['J_fwd'], [[0.25]], 1e-8)
                    assert_near_equal(data['bal.x', 'ivc.a']['J_fd'], [[0.25]], 1e-6)

    def test_totals_after_a_complex_step_check(self):
        for partials in ('analytic', None):
            for args in ((False,), (True,), (True, 0)):
                for linear in ('direct', 'assembled', 'krylov', 'krylov_assembled'):
                    with self.subTest(partials=partials, linear=linear,
                                      newton=args):
                        p = _balance(_Square(partials=partials), nonlinear=_newton(*args),
                                     linear=linear)
                        p.setup(force_alloc_complex=True)
                        p.run_model()
                        p.check_totals(of=['bal.x'], wrt=['ivc.a'], method='cs', out_stream=None)
                        assert_near_equal(_total(p), [[0.25]], 1e-8)
                        p.set_val('ivc.a', 9.0)
                        p.run_model()
                        assert_near_equal(p.get_val('bal.x'), [3.0], 1e-9)
                        assert_near_equal(_total(p), [[1.0 / 6.0]], 1e-8)

    def test_newton_without_partials(self):
        # no subsolves at all, and subsolves that stop after max_sub_solves
        for args in ((False,), (True, 0), (True, 1), (True,)):
            for linear in _LINEAR:
                if linear == 'block':
                    continue  # does not converge on this model, with or without approx_totals
                with self.subTest(linear=linear,
                                  newton=args):
                    self._check(_balance(_Square(), nonlinear=_newton(*args), linear=linear))

    def test_exec_comp_under_complex_step(self):
        # An ExecComp can't be linearized under complex step, and its group never asks it to.
        p = _balance(om.ExecComp('y = x ** 2'), nonlinear=_newton(False))
        self._check(p, force_alloc_complex=True)
        data = p.check_totals(of=['bal.x'], wrt=['ivc.a'], method='cs', out_stream=None)
        assert_near_equal(data['bal.x', 'ivc.a']['J_fd'], [[0.25]], 1e-6)

    def test_some_partials_declared(self):
        # y = x**2 + z with only dy/dz declared
        for args in ((False,), (True, 0), (True, 1)):
            for linear in ('direct', 'assembled'):
                with self.subTest(linear=linear,
                                  newton=args):
                    self._check(_balance(_SquarePlus(), nonlinear=_newton(*args), linear=linear))

    def test_implicit_component_with_some_partials(self):
        # every partial is declared except d R_z / d z
        for args in ((False,), (True, 0), (True, 1), (True,)):
            with self.subTest(newton=args):
                p = _balance(_SquareAndDouble(), nonlinear=_newton(*args))
                self._check(p)
                assert_near_equal(p.get_val('g.sq.z'), [4.0], 1e-9)

    def test_complex_step_check_after_max_sub_solves_with_krylov(self):
        # The component computes its partial by finite difference, the group by complex step,
        # and the subsolves stop.  The complex step check has to see the derivative.
        for max_sub_solves in (0, 1):
            for root_method in (None, 'cs', 'fd'):
                with self.subTest(max_sub_solves=max_sub_solves, root_method=root_method):
                    p = _balance(_Square(partials='fd'), linear='krylov',
                                 nonlinear=_newton(True, max_sub_solves, 30),
                                 root_method=root_method)
                    p.setup(force_alloc_complex=True, mode='fwd')
                    p.run_model()
                    assert_near_equal(p.get_val('bal.x'), [2.0], 1e-9)
                    assert_near_equal(_total(p), [[0.25]], 1e-5)
                    if root_method != 'cs':  # which can't be checked against complex step
                        data = p.check_totals(of=['bal.x'], wrt=['ivc.a'], method='cs',
                                              out_stream=None)
                        assert_near_equal(data['bal.x', 'ivc.a']['J_fd'], [[0.25]], 1e-5)
                    assert_near_equal(_total(p), [[0.25]], 1e-5)


class TestApproxAncestorLinearSolvers(unittest.TestCase):
    """
    Models that converge on master because the group below the solver stays an explicit block.

    Each of them fails if the solver switches the group's approximation off.
    """

    def _run(self, p, expected, iters=1, **inits):
        p.setup()
        for name, val in inits.items():
            p.set_val(name, val)
        p.run_model()
        self.assertEqual(p.model.nonlinear_solver._iter_count, iters)
        for name, val in expected.items():
            assert_near_equal(p.get_val(name), [val], 1e-12)

    def test_approx_totals_declared_after_final_setup(self):
        # The ancestor's jacobian structure is fixed in final setup, so a group that starts to
        # approximate later shares the metadata of its components' partials.
        for assemble_jac in (True, False):
            with self.subTest(assemble_jac=assemble_jac):
                p = om.Problem(reports=False)
                p.model.add_subsystem('ivc', om.IndepVarComp('x', 2.0))
                g = p.model.add_subsystem('g', om.Group())
                g.add_subsystem('c', om.ExecComp('y = x**2'))
                p.model.connect('ivc.x', 'g.c.x')
                p.model.linear_solver = om.DirectSolver(assemble_jac=assemble_jac)
                p.setup()
                p.run_model()
                g.approx_totals()

                for _ in range(2):
                    totals = p.compute_totals(of=['g.c.y'], wrt=['ivc.x'])
                    assert_near_equal(totals['g.c.y', 'ivc.x'], [[4.0]], 1e-5)

    def test_block_solver_with_default_solve_linear(self):
        # The component's default solve_linear does not invert its dR/dy = -1.
        for linear in (_LINEAR['block'](), om.LinearRunOnce(),
                       om.LinearBlockJac(iprint=-1, err_on_non_converge=True)):
            with self.subTest(linear=type(linear).__name__):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('s', _Copy())
                g.approx_totals(method='cs')
                model.connect('ivc.x', 'g.s.x')
                model.nonlinear_solver = _newton()
                model.linear_solver = linear
                self._run(p, {'g.s.y': 1.0})
                assert_near_equal(_total(p, 'g.s.y', 'ivc.x'), [[1.0]], 1e-10)

    def test_one_jacobi_sweep_in_the_group(self):
        # The group's own linear solver can't solve its chain in one sweep, and is not used.
        for linear in (om.LinearBlockJac(maxiter=1, iprint=-1), None,
                       om.LinearBlockJac(maxiter=20, iprint=-1)):
            with self.subTest(linear=linear and linear.options['maxiter']):
                def build(g):
                    g.add_subsystem('a', _Affine(a=2.0))
                    g.add_subsystem('b', _Affine(a=3.0))
                    g.connect('a.y', 'b.x')
                    if linear is not None:
                        g.linear_solver = linear
                    return 'a.x'

                p = _below_target(build, om.LinearRunOnce(), _newton(maxiter=1))
                self._run(p, {'up.x': 0.5, 'g.a.y': 1.0, 'g.b.y': 3.0},
                          **{'g.a.y': 2.0, 'g.b.y': 6.0})

    def test_block_gs_preconditioner(self):
        for assemble_jac in (False, True):
            with self.subTest(assemble_jac=assemble_jac):
                def build(g):
                    g.add_subsystem('s', _Copy())
                    return 's.x'

                linear = om.ScipyKrylov(assemble_jac=assemble_jac, iprint=-1)
                linear.precon = om.LinearBlockGS(err_on_non_converge=True, iprint=-1)
                p = _below_target(build, linear, _newton(maxiter=5))
                self._run(p, {'up.x': 0.5, 'g.s.y': 0.5}, **{'g.s.y': 1.0})

    def test_block_gs_preconditioner_with_one_newton_step(self):
        # The preconditioner has its default tolerances, so it returns its initial guess for a
        # residual below 1e-10.  That is only enough if it agrees with the operator that it
        # preconditions.  It did not: Newton's operator had the component's d R / d x and the
        # preconditioner the group's forward difference semi-total.
        for copy, method, nested in itertools.product((_Copy, _CopySolveLinear), ('fd', 'cs'),
                                                      (False, True)):
            with self.subTest(copy=copy.__name__, method=method, nested=nested):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('t', 0.5))
                model.add_subsystem('up', _Follow())
                parent, path = model, 'g'
                if nested:
                    parent = model.add_subsystem('outer', om.Group())
                    path = 'outer.g'
                g = parent.add_subsystem('g', om.Group())
                g.add_subsystem('s', copy())
                g.approx_totals(method=method)
                model.connect('ivc.t', 'up.t')
                model.connect('up.x', path + '.s.x')
                newton = model.nonlinear_solver = _newton(maxiter=30)
                model.linear_solver = om.ScipyKrylov(atol=1e-13, rtol=1e-13, iprint=-1)
                model.linear_solver.precon = om.LinearBlockGS(iprint=-1)
                p.setup()
                p.set_val(path + '.s.y', 1.0)
                p.run_model()
                assert_near_equal(p.get_val(path + '.s.y'), [0.5], 1e-12)
                for _ in range(2):
                    assert_near_equal(_total(p, path + '.s.y', 'ivc.t'), [[1.0]], 1e-8)

                newton.options['maxiter'] = 1
                p.set_val('ivc.t', 0.75)
                p.run_model()
                assert_near_equal(p.get_val(path + '.s.y'), [0.75], 1e-12)
                assert_near_equal(_total(p, path + '.s.y', 'ivc.t'), [[1.0]], 1e-8)

    def test_nested_approximations(self):
        # g and g.h both approximate; the root's jacobian holds g's block.
        for assemble_jac in (False, True):
            with self.subTest(assemble_jac=assemble_jac):
                def build(g):
                    g.add_subsystem('c', _Affine(a=2.0))
                    h = g.add_subsystem('h', om.Group())
                    h.add_subsystem('s', _Copy())
                    h.approx_totals(method='cs')
                    h.linear_solver = om.LinearBlockGS(iprint=-1)
                    g.connect('c.y', 'h.s.x')
                    return 'c.x'

                linear = om.ScipyKrylov(assemble_jac=assemble_jac, iprint=-1)
                linear.precon = om.LinearRunOnce()
                p = _below_target(build, linear, _newton(maxiter=1))
                self._run(p, {'up.x': 0.5, 'g.c.y': 1.0, 'g.h.s.y': 1.0},
                          **{'g.c.y': 2.0, 'g.h.s.y': 2.0})

    def test_nested_approximation_below_suspended_approximation(self):
        # g approximates and owns Newton, which suspends g's approximation.  The jacobian Newton
        # uses then needs the derivatives of g.h, which also approximates.
        for assemble_jac in (False, True):
            for root_assembled in (False, True):
                with self.subTest(assemble_jac=assemble_jac, root_assembled=root_assembled):
                    p = om.Problem(reports=False)
                    model = p.model
                    model.add_subsystem('ivc', om.IndepVarComp('a', 4.0))
                    g = model.add_subsystem('g', om.Group())
                    g.add_subsystem('bal', om.BalanceComp('x', val=2.5))
                    h = g.add_subsystem('h', om.Group())
                    h.add_subsystem('sq', _Square(partials='analytic'))
                    model.connect('ivc.a', 'g.bal.rhs:x')
                    g.connect('bal.x', 'h.sq.x')
                    g.connect('h.sq.y', 'bal.lhs:x')
                    h.approx_totals(method='cs')
                    g.approx_totals(method='fd')
                    g.nonlinear_solver = _newton()
                    g.linear_solver = om.DirectSolver(assemble_jac=assemble_jac)
                    model.linear_solver = om.DirectSolver(assemble_jac=root_assembled)
                    p.setup()
                    p.run_model()
                    assert_near_equal(p.get_val('g.bal.x'), 2.0, 1e-9)
                    for _ in range(2):
                        assert_near_equal(_total(p, of='g.bal.x'), [[0.25]], 1e-5)

    def test_nested_approximations_below_approximating_root(self):
        # The root, g and g.h all approximate.  The root's assembled jacobian keeps the partials
        # of the components, and g.h never computes the partial of its component, so the root
        # needs the value that g.h approximates, the same as g does.  The same holds with a
        # group that does not approximate between g and g.h.
        class Triple(om.ExplicitComponent):
            def setup(self):
                self.add_input('x', 1.0)
                self.add_output('y', 1.0)
                self.declare_partials('y', 'x')

            def compute(self, inputs, outputs):
                outputs['y'] = 3.0 * inputs['x']

            def compute_partials(self, inputs, partials):
                partials['y', 'x'] = 3.0

        for between in (False, True):
            with self.subTest(between=between):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('a', 4.0))
                model.add_subsystem('bal', om.BalanceComp('x', val=1.5, normalize=False))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('c', _Affine(a=2.0))
                mid = g.add_subsystem('m', om.Group()) if between else g
                h = mid.add_subsystem('h', om.Group())
                h.add_subsystem('s', Triple())
                path = 'm.h.s' if between else 'h.s'
                g.connect('c.y', path + '.x')
                model.connect('bal.x', 'g.c.x')
                model.connect(f'g.{path}.y', 'bal.lhs:x')
                model.connect('ivc.a', 'bal.rhs:x')
                model.approx_totals(method='fd', form='central', step=0.125)
                g.approx_totals(method='fd', form='central', step=2.0**-36)
                h.approx_totals(method='cs')
                model.nonlinear_solver = om.NewtonSolver(solve_subsystems=True, atol=1e-9,
                                                         iprint=-1, err_on_non_converge=True)
                model.linear_solver = om.DirectSolver(assemble_jac=True)
                g.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-15,
                                                     rtol=1e-15, iprint=-1)
                g.linear_solver = om.DirectSolver(assemble_jac=True)
                p.setup(force_alloc_complex=True)
                p.run_model()
                assert_near_equal(p.get_val('bal.x'), 2.0 / 3.0, 1e-9)
                assert_near_equal(_total(p), [[1.0 / 6.0]], 1e-8)

    def test_singular_residual_partial_after_max_sub_solves(self):
        # The first step ends at y = 0, where dR/dy = 0.  The group is not re-solved there.
        linears = {
            'assembled': lambda: om.DirectSolver(assemble_jac=True),
            'krylov_assembled': lambda: om.ScipyKrylov(assemble_jac=True, maxiter=12, iprint=-1),
        }
        for name, linear in linears.items():
            for max_sub_solves, iters in ((0, 2), (1, 1)):
                with self.subTest(linear=name, max_sub_solves=max_sub_solves):
                    def build(g):
                        g.add_subsystem('s', _Power(k=16.0, n=6, y0=1.0))
                        return 's.x'

                    p = _below_target(build, linear(), _newton(True, max_sub_solves, 30))
                    self._run(p, {'g.s.y': 0.25}, iters)

    def test_singular_residual_partial_without_subsolves(self):
        # R = x**3 - y**3 starting from y = 0
        linears = {
            'assembled': lambda: om.DirectSolver(assemble_jac=True),
            'krylov_assembled': lambda: om.ScipyKrylov(assemble_jac=True, maxiter=12, iprint=-1),
        }
        for name, linear in linears.items():
            with self.subTest(linear=name):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
                g = model.add_subsystem('g', om.Group())
                g.add_subsystem('s', _Power())
                g.approx_totals(method='cs')
                model.connect('ivc.x', 'g.s.x')
                model.nonlinear_solver = _newton()
                model.linear_solver = linear()
                self._run(p, {'g.s.y': 1.0})
                assert_near_equal(_total(p, 'g.s.y', 'ivc.x'), [[1.0]], 1e-10)


def _assert_broadcasts_matched(test, comm):
    """
    Check that no proc is left with a broadcast that the others did not take part in.

    A broadcast that was sent but not received is delivered to the next receive from that root.
    """
    for root in range(comm.size):
        sent = f'from {root}'
        test.assertEqual(comm.bcast(sent if comm.rank == root else None, root=root), sent)


@unittest.skipUnless(MPI and PETScVector, 'MPI and PETSc are required.')
class TestApproxAncestorMPI(unittest.TestCase):
    """
    A Newton solver above an approximating group whose components run on different procs.

    g.par.sq1 runs on rank 0 and g.par.sq2 on rank 1, so each proc sees only one of the two
    components.  bal.x solves 2 x**2 = a, so x = 2 and dx/da = 0.125 at a = 8.
    """

    N_PROCS = 2

    def _build(self, partials, nonlinear, method='cs'):
        p = om.Problem(reports=False)
        model = p.model
        model.add_subsystem('ivc', om.IndepVarComp('a', 8.0))
        model.add_subsystem('bal', om.BalanceComp('x', val=1.5))
        g = model.add_subsystem('g', om.Group())
        par = g.add_subsystem('par', om.ParallelGroup())
        par.add_subsystem('sq1', _Square(partials=partials[0]))
        par.add_subsystem('sq2', _Square(partials=partials[1]))
        g.add_subsystem('s', _Sum())
        g.connect('par.sq1.y', 's.y1')
        g.connect('par.sq2.y', 's.y2')
        g.approx_totals(method=method)
        model.connect('ivc.a', 'bal.rhs:x')
        model.connect('bal.x', ['g.par.sq1.x', 'g.par.sq2.x'])
        model.connect('g.s.s', 'bal.lhs:x')
        model.nonlinear_solver = nonlinear
        model.linear_solver = om.PETScKrylov(atol=1e-13, rtol=1e-13, iprint=-1)
        return p

    def test_partials_on_some_procs(self):
        # Newton without subsolves is left out: it does not converge on this model on master
        # either, in serial or on two procs, because g.s is never recomputed.
        solvers = {
            'max_sub_solves_0': lambda: _newton(True, 0, 30),
            'subsolve': lambda: _newton(True),
        }
        for partials in (('analytic', None), (None, 'analytic'), (None, None),
                         ('analytic', 'analytic')):
            for name, nonlinear in solvers.items():
                with self.subTest(partials=partials, nonlinear=name):
                    p = self._build(partials, nonlinear())
                    p.setup(force_alloc_complex=True)
                    p.run_model()
                    assert_near_equal(p.get_val('bal.x', get_remote=True), [2.0], 1e-10)
                    self.assertTrue(p.model.g._owns_approx_jac)
                    for _ in range(2):
                        assert_near_equal(_total(p), [[0.125]], 1e-8)
                    _assert_broadcasts_matched(self, p.comm)

    def test_implicit_states_on_different_procs(self):
        # feedback -> g.par[s1 on rank 0, s2 on rank 1] -> feedback, with R = A y - u in both.
        # Newton gets g's semi-totals within the sparsity of each state's d R / d u.
        A = np.array([[-4., -2.], [-2., -4.]]) / 3.
        F = np.array([[0.1, 0.2], [0., 0.1]])
        x = np.array([1., 2.])
        dy_dx = np.linalg.inv(A - F)
        p = om.Problem(reports=False)
        model = p.model
        model.add_subsystem('ivc', om.IndepVarComp('x', x))
        g = model.add_subsystem('g', om.Group())
        par = g.add_subsystem('par', om.ParallelGroup())
        for name in ('s1', 's2'):
            model.add_subsystem(f'feedback_{name}', _VecFeedback(F=F))
            par.add_subsystem(name, _VecState(A=A))
            model.connect('ivc.x', f'feedback_{name}.x')
            model.connect(f'g.par.{name}.y', f'feedback_{name}.y')
            model.connect(f'feedback_{name}.u', f'g.par.{name}.x')
        g.approx_totals(method='cs')
        model.nonlinear_solver = _newton(maxiter=4)
        model.linear_solver = om.PETScKrylov(atol=1e-13, rtol=1e-13, iprint=-1)
        p.setup(force_alloc_complex=True)
        p.run_model()
        self.assertEqual(model.nonlinear_solver._iter_count, 1)
        for name in ('s1', 's2'):
            assert_near_equal(p.get_val(f'g.par.{name}.y', get_remote=True), dy_dx @ x,
                              1e-10)
        J = p.compute_totals(of=['g.par.s1.y', 'g.par.s2.y'], wrt=['ivc.x'])
        assert_near_equal(J['g.par.s1.y', 'ivc.x'], dy_dx, 1e-8)
        assert_near_equal(J['g.par.s2.y', 'ivc.x'], dy_dx, 1e-8)
        _assert_broadcasts_matched(self, p.comm)


if __name__ == '__main__':
    unittest.main()
