"""Totals through a group that approximates its own derivatives and contains implicit states."""
import contextlib
import io
import itertools
import os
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


class _Scale(om.ExplicitComponent):
    """y = a*x."""

    def initialize(self):
        self.options.declare('a', default=2.0)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)
        self.declare_partials('y', 'x', val=self.options['a'])

    def compute(self, inputs, outputs):
        outputs['y'] = self.options['a'] * inputs['x']


class _State(om.ImplicitComponent):
    """R(w, u) = p*w + q*u, so w = -q*u/p."""

    def initialize(self):
        self.options.declare('p', default=4.0)
        self.options.declare('q', default=-1.0)
        self.options.declare('partials', default='linearize', values=('linearize', 'val'))
        self.options.declare('solve', default=True)
        self.options.declare('ref', default=1.0)
        self.options.declare('res_ref', default=None)

    def setup(self):
        self.add_input('u', 1.0)
        self.add_output('w', 1.0, ref=self.options['ref'], res_ref=self.options['res_ref'])
        if self.options['partials'] == 'val':
            self.declare_partials('w', 'w', val=self.options['p'])
            self.declare_partials('w', 'u', val=self.options['q'])
        else:
            self.declare_partials('w', ['w', 'u'])

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = self.options['p'] * outputs['w'] + self.options['q'] * inputs['u']

    def solve_nonlinear(self, inputs, outputs):
        if self.options['solve']:
            outputs['w'] = -self.options['q'] * inputs['u'] / self.options['p']

    def linearize(self, inputs, outputs, partials):
        if self.options['partials'] == 'linearize':
            partials['w', 'w'] = self.options['p']
            partials['w', 'u'] = self.options['q']


class _StateWithSolveLinear(_State):
    """_State that can also be inverted by a block linear solver."""

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == 'fwd':
            d_outputs['w'] = d_residuals['w'] / self.options['p']
        else:
            d_residuals['w'] = d_outputs['w'] / self.options['p']


class _MatrixFreeScale(om.ExplicitComponent):
    """y = a*x with compute_jacvec_product, so it declares no partials."""

    def initialize(self):
        self.options.declare('a', default=0.25)

    def setup(self):
        self.add_input('x', 1.0)
        self.add_output('y', 1.0)

    def compute(self, inputs, outputs):
        outputs['y'] = self.options['a'] * inputs['x']

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        if 'x' in d_inputs and 'y' in d_outputs:
            if mode == 'fwd':
                d_outputs['y'] += self.options['a'] * d_inputs['x']
            else:
                d_inputs['x'] += self.options['a'] * d_outputs['y']


class _Coupled(om.ImplicitComponent):
    """2a + b - u = 0 and a + 3b - 2u = 0, so a = u/5 and b = 3u/5."""

    def setup(self):
        self.add_input('u', 1.0)
        self.add_output('a', 1.0)
        self.add_output('b', 1.0)
        self.declare_partials('a', 'a', val=2.0)
        self.declare_partials('a', 'b', val=1.0)
        self.declare_partials('a', 'u', val=-1.0)
        self.declare_partials('b', 'a', val=1.0)
        self.declare_partials('b', 'b', val=3.0)
        self.declare_partials('b', 'u', val=-2.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['a'] = 2.0 * outputs['a'] + outputs['b'] - inputs['u']
        residuals['b'] = outputs['a'] + 3.0 * outputs['b'] - 2.0 * inputs['u']

    def solve_nonlinear(self, inputs, outputs):
        outputs['a'] = inputs['u'] / 5.0
        outputs['b'] = 3.0 * inputs['u'] / 5.0


class _VecState(om.ImplicitComponent):
    """R = A y - x with two elements, so y = inv(A) x.  d R / d x = -I is declared sparse."""

    def initialize(self):
        self.options.declare('A')

    def setup(self):
        self.add_input('x', np.ones(2))
        self.add_output('y', np.ones(2))
        self.declare_partials('y', 'y', val=self.options['A'])
        self.declare_partials('y', 'x', rows=[0, 1], cols=[0, 1], val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = self.options['A'] @ outputs['y'] - inputs['x']

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = np.linalg.solve(self.options['A'], inputs['x'])


class _CoupledStates(om.ImplicitComponent):
    """
    R_y = x[:n] + 2 z - y and R_z = x[n:] - z, solved by the component.

    d R_y / d x is declared as [I, 0], but dy/dx = [I, 2 I] through the state z.
    """

    def initialize(self):
        self.options.declare('n', default=1)
        self.options.declare('decl', default='rows_cols')

    def setup(self):
        n = self.options['n']
        idx = np.arange(n)
        self.add_input('x', np.ones(2 * n))
        self.add_output('y', np.ones(n))
        self.add_output('z', np.ones(n))
        if self.options['decl'] == 'rows_cols':
            self.declare_partials('y', 'x', rows=idx, cols=idx, val=1.0)
            self.declare_partials('z', 'x', rows=idx, cols=idx + n, val=1.0)
        else:
            eye, zero = sp.eye(n, format='csr'), sp.csr_matrix((n, n))
            self.declare_partials('y', 'x', val=sp.hstack([eye, zero], format='csr'))
            self.declare_partials('z', 'x', val=sp.hstack([zero, eye], format='csr'))
        self.declare_partials('y', 'y', diagonal=True, val=-1.0)
        self.declare_partials('z', 'z', diagonal=True, val=-1.0)
        self.declare_partials('y', 'z', rows=idx, cols=idx, val=2.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        n = self.options['n']
        residuals['y'] = inputs['x'][:n] + 2.0 * outputs['z'] - outputs['y']
        residuals['z'] = inputs['x'][n:] - outputs['z']

    def solve_nonlinear(self, inputs, outputs):
        n = self.options['n']
        outputs['z'] = inputs['x'][n:]
        outputs['y'] = inputs['x'][:n] + 2.0 * outputs['z']


class _UndeclaredDependence(om.ImplicitComponent):
    """
    R_y = x[0] + 2 z + 3 w - y, R_z = x[1] - z and R_w = x[2] - w, solved by the component.

    d R_y / d x is declared for x[0] only, and d R_w / d x is not declared.
    """

    def setup(self):
        self.add_input('x', np.ones(3))
        for name in ('y', 'z', 'w'):
            self.add_output(name, 1.0)
            self.declare_partials(name, name, val=-1.0)
        self.declare_partials('y', 'x', rows=[0], cols=[0], val=1.0)
        self.declare_partials('z', 'x', rows=[0], cols=[1], val=1.0)
        self.declare_partials('y', 'z', val=2.0)
        self.declare_partials('y', 'w', val=3.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        x = inputs['x']
        residuals['y'] = x[0] + 2.0 * outputs['z'] + 3.0 * outputs['w'] - outputs['y']
        residuals['z'] = x[1] - outputs['z']
        residuals['w'] = x[2] - outputs['w']

    def solve_nonlinear(self, inputs, outputs):
        x = inputs['x']
        outputs['z'] = x[1]
        outputs['w'] = x[2]
        outputs['y'] = x[0] + 2.0 * x[1] + 3.0 * x[2]


class _UndeclaredElement(om.ImplicitComponent):
    """
    States u = x[0] + x[1], v = x[0], z = u - v and y = x[0] + 2 z.

    The partials with respect to x are declared for x[0] only, which leaves out the dependence
    of u on x[1], and none is declared for z.
    """

    def setup(self):
        self.add_input('x', np.ones(2))
        for name in 'uvzy':
            self.add_output(name, 1.0)
        for name in 'uvy':
            self.declare_partials(name, 'x', rows=[0], cols=[0], val=1.0)
            self.declare_partials(name, name, val=-1.0)
        self.declare_partials('z', 'u', val=1.0)
        self.declare_partials('z', ['v', 'z'], val=-1.0)
        self.declare_partials('y', 'z', val=2.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        x = inputs['x']
        residuals['u'] = x[0] + x[1] - outputs['u']
        residuals['v'] = x[0] - outputs['v']
        residuals['z'] = outputs['u'] - outputs['v'] - outputs['z']
        residuals['y'] = x[0] + 2.0 * outputs['z'] - outputs['y']

    def solve_nonlinear(self, inputs, outputs):
        x = inputs['x']
        outputs['u'] = x[0] + x[1]
        outputs['v'] = x[0]
        outputs['z'] = outputs['u'] - outputs['v']
        outputs['y'] = x[0] + 2.0 * outputs['z']


class _UndeclaredChain(om.ImplicitComponent):
    """
    R_y = 2 x + [z, 0] - y and R_z = 0.5 y[1] - z, solved by the component as z = x[1].

    d R_y / d x is declared as its diagonal and d R_z / d y is not declared, so no declared
    partial leads from x to z.
    """

    def setup(self):
        idx = np.arange(2)
        self.add_input('x', np.ones(2))
        self.add_output('y', np.ones(2))
        self.add_output('z', 1.0)
        self.declare_partials('y', 'x', rows=idx, cols=idx, val=2.0)
        self.declare_partials('y', 'y', rows=idx, cols=idx, val=-1.0)
        self.declare_partials('y', 'z', rows=[0], cols=[0], val=1.0)
        self.declare_partials('z', 'z', val=-1.0)

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = 2.0 * inputs['x'] - outputs['y']
        residuals['y'][0] += outputs['z'][0]
        residuals['z'] = 0.5 * outputs['y'][1] - outputs['z']

    def solve_nonlinear(self, inputs, outputs):
        outputs['z'] = inputs['x'][1]
        outputs['y'] = 2.0 * inputs['x']
        outputs['y'][0] += outputs['z'][0]


class _Elementwise(om.ExplicitComponent):
    """y = 2 x with d y / d x declared as its diagonal."""

    def initialize(self):
        self.options.declare('n')

    def setup(self):
        n = self.options['n']
        self.add_input('x', np.ones(n))
        self.add_output('y', np.ones(n))
        self.declare_partials('y', 'x', rows=np.arange(n), cols=np.arange(n), val=2.0)

    def compute(self, inputs, outputs):
        outputs['y'] = 2.0 * inputs['x']


class _ElementwiseState(om.ImplicitComponent):
    """R = y - 2 x with both partials declared as their diagonals."""

    def initialize(self):
        self.options.declare('n')
        self.options.declare('state_partial', default='diagonal')

    def setup(self):
        n = self.options['n']
        self.add_input('x', np.ones(n))
        self.add_output('y', np.ones(n))
        self.declare_partials('y', 'x', rows=np.arange(n), cols=np.arange(n), val=-2.0)
        how = self.options['state_partial']
        if how == 'follower':
            # a second state follows y[0] and does not feed back into y
            self.add_output('z', 1.0)
            self.declare_partials('z', 'y', rows=[0], cols=[0], val=-1.0)
            self.declare_partials('z', 'z', val=1.0)
            how = 'diagonal'
        if how == 'diagonal':
            self.declare_partials('y', 'y', diagonal=True, val=1.0)
        elif how == 'rows_cols':
            self.declare_partials('y', 'y', rows=np.arange(n), cols=np.arange(n), val=1.0)
        else:
            self.declare_partials('y', 'y', val=sp.eye(n, format=how))

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['y'] = outputs['y'] - 2.0 * inputs['x']
        if 'z' in outputs:
            residuals['z'] = outputs['z'] - outputs['y'][0]

    def solve_nonlinear(self, inputs, outputs):
        outputs['y'] = 2.0 * inputs['x']
        if 'z' in outputs:
            outputs['z'] = outputs['y'][0]


class _BroadcastFeedback(om.ExplicitComponent):
    """y = 2 x + z, with a diagonal partial with respect to x and a scalar z."""

    def initialize(self):
        self.options.declare('n')

    def setup(self):
        n = self.options['n']
        self.add_input('x', np.ones(n))
        self.add_input('z', 0.0)
        self.add_output('y', np.ones(n))
        self.declare_partials('y', 'x', rows=np.arange(n), cols=np.arange(n), val=2.0)
        self.declare_partials('y', 'z', val=np.ones((n, 1)))

    def compute(self, inputs, outputs):
        outputs['y'] = 2.0 * inputs['x'] + inputs['z']


def _broadcast_feedback_model(n, tol, method):
    """
    Return a problem with y = 2 x + z and z = 0.25 y[0] in an approximating group, and the group.

    The group is converged by NonlinearBlockGS to the given tolerance, and its linear solver is
    LinearBlockGS with its default tolerance.
    """
    p = om.Problem(reports=False)
    model = p.model
    model.add_subsystem('ivc', om.IndepVarComp('x', np.ones(n)))
    G = model.add_subsystem('G', om.Group())
    G.add_subsystem('yc', _BroadcastFeedback(n=n), promotes_inputs=['x'])
    G.add_subsystem('zc', om.ExecComp('z = 0.25 * y0', z=0.0, y0=0.0))
    model.connect('ivc.x', 'G.x')
    G.connect('yc.y', 'zc.y0', src_indices=[0])
    G.connect('zc.z', 'yc.z')
    G.nonlinear_solver = om.NonlinearBlockGS(atol=tol, rtol=tol, maxiter=200, iprint=-1)
    G.linear_solver = om.LinearBlockGS(iprint=-1)
    model.linear_solver = om.LinearRunOnce()
    G.approx_totals(method=method)
    return p, G


def _linear_solver(name):
    if name == 'direct':
        return om.DirectSolver(assemble_jac=False)
    if name == 'krylov':
        return om.ScipyKrylov(atol=1e-12, rtol=1e-12, err_on_non_converge=True)
    if name == 'lnbgs':
        return om.LinearBlockGS(atol=1e-12, rtol=1e-12, maxiter=20, err_on_non_converge=True)
    return om.LinearRunOnce()


# The solvers that see the approximating group only through its _apply_linear/_solve_linear.
_LINEAR = ('direct', 'krylov', 'lnbgs', 'runonce')


def _model(fill, linear, nesting=0, method='fd'):
    """Return (problem, path of G) with x -> G, where fill(G) adds G's contents."""
    p = om.Problem()
    p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
    parent = p.model
    for i in range(nesting):
        parent = parent.add_subsystem(f'P{i}', om.Group())
    G = parent.add_subsystem('G', om.Group())
    path = '.'.join([f'P{i}' for i in range(nesting)] + ['G'])
    boundary = fill(G)
    p.model.connect('ivc.x', [f'{path}.{b}' for b in boundary])
    G.approx_totals(method=method)
    p.model.linear_solver = _linear_solver(linear)
    return p, path


def _explicit_then_state(**state_opts):
    def fill(G):
        G.add_subsystem('c1', _Scale(a=2.0))
        G.add_subsystem('imp', _State(**state_opts))
        G.connect('c1.y', 'imp.u')
        return ['c1.x']
    return fill


class TestApproxGroupImplicitStates(unittest.TestCase):

    def check(self, fill, expected, nesting=0, method='fd', linear=_LINEAR,
              modes=('fwd', 'rev'), before_totals=None, tol=2e-6):
        for lin in linear:
            for mode in modes:
                with self.subTest(linear=lin, mode=mode):
                    p, path = _model(fill, lin, nesting, method)
                    p.setup(mode=mode, force_alloc_complex=True)
                    p.run_model()
                    if before_totals is not None:
                        before_totals(p)
                    of = [f'{path}.{name}' for name in expected]
                    J = p.compute_totals(of=of, wrt=['ivc.x'])
                    for name, val in expected.items():
                        assert_near_equal(J[f'{path}.{name}', 'ivc.x'], np.atleast_2d(val), tol)

    def test_state_after_explicit_component(self):
        # x -> y = 2x -> 4w - y = 0, so dw/dx = 0.5.
        for partials in ('linearize', 'val'):
            with self.subTest(partials=partials):
                self.check(_explicit_then_state(partials=partials), {'imp.w': 0.5})

    def test_state_on_group_boundary_signs(self):
        # p*w + q*x = 0, so dw/dx = -q/p, for each sign combination.
        for p_, q_ in ((4.0, -1.0), (4.0, 1.0), (1.0, -3.0), (-2.0, 5.0)):
            def fill(G, p_=p_, q_=q_):
                G.add_subsystem('imp', _State(p=p_, q=q_, partials='val'))
                return ['imp.u']
            with self.subTest(p=p_, q=q_):
                self.check(fill, {'imp.w': -q_ / p_}, method='cs')

    def test_matrix_free_explicit_component(self):
        # A matrix-free component has no diagonal subjac either.
        def fill(G):
            G.add_subsystem('c1', _Scale(a=2.0))
            G.add_subsystem('mf', _MatrixFreeScale(a=0.25))
            G.connect('c1.y', 'mf.x')
            return ['c1.x']
        self.check(fill, {'mf.y': 0.5}, method='cs')

    def test_coupled_states(self):
        def fill(G):
            G.add_subsystem('imp', _Coupled())
            return ['imp.u']
        self.check(fill, {'imp.a': 0.2, 'imp.b': 0.6}, method='cs')

    def test_sparse_boundary_partial_with_dense_semitotal(self):
        # The state's residual partial with respect to the boundary input is diagonal, but the
        # group's semi-total dy/dx = inv(A) is dense.  The group applies all of it in a
        # derivative solve.  An assembled jacobian above the group holds the declared entries
        # only, as on master.  The diagonal of inv(A) is -1 for the first matrix, the same as
        # the declared partial.
        solvers = {name: (lambda name=name: _linear_solver(name)) for name in _LINEAR}
        solvers['direct_assembled'] = lambda: om.DirectSolver(assemble_jac=True)
        solvers['krylov_assembled'] = lambda: om.ScipyKrylov(assemble_jac=True, atol=1e-12,
                                                             rtol=1e-12)
        for A in (np.array([[-4., -2.], [-2., -4.]]) / 3., np.array([[2., 1.], [1., 3.]])):
            for linear, mode in itertools.product(solvers, ('fwd', 'rev')):
                with self.subTest(A=A.tolist(), linear=linear, mode=mode):
                    p = om.Problem()
                    model = p.model
                    model.add_subsystem('ivc', om.IndepVarComp('x', np.array([1., 2.])))
                    G = model.add_subsystem('G', om.Group())
                    G.add_subsystem('imp', _VecState(A=A))
                    model.connect('ivc.x', 'G.imp.x')
                    G.approx_totals(method='cs')
                    model.linear_solver = solvers[linear]()
                    p.setup(mode=mode, force_alloc_complex=True)
                    p.run_model()
                    expected = np.linalg.inv(A)
                    if linear.endswith('assembled'):
                        expected = np.diag(np.diag(expected))
                    for _ in range(2):
                        J = p.compute_totals(of=['G.imp.y'], wrt=['ivc.x'])
                        assert_near_equal(J['G.imp.y', 'ivc.x'], expected, 1e-10)
                    meta = G._get_approx_subjacs_info()['G.imp.y', 'G.imp.x']
                    self.assertEqual(meta['val'].size, 2)

    def test_undeclared_dependence_in_semitotal_with_extra_entries(self):
        # Whether a semi-total can have entries outside its declared sparsity is decided once
        # per key.  dy/dx has one through z, and w depends on x through no declared partial,
        # so every nonzero entry found there is kept.
        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem()
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.ones(3)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('imp', _UndeclaredDependence())
                model.connect('ivc.x', 'G.imp.x')
                G.approx_totals(method='cs')
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                self.assertEqual(G._approx_extra_keys, {('G.imp.y', 'G.imp.x')})
                J = p.compute_totals(of=['G.imp.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.imp.y', 'ivc.x'], np.array([[1., 2., 3.]]), 1e-10)

    def test_undeclared_chain_to_state_in_semitotal(self):
        # No declared partial leads from x to z, so dz/dx is stored dense and holds what the
        # approximation finds.  y depends on z, so dy/dx keeps its entry outside the diagonal
        # that the component declares.
        for method, mode in itertools.product(('cs', 'fd'), ('fwd', 'rev')):
            with self.subTest(method=method, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.array([2., 3.])))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('imp', _UndeclaredChain())
                model.connect('ivc.x', 'G.imp.x')
                G.approx_totals(method=method)
                model.linear_solver = om.DirectSolver(assemble_jac=False)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                assert_near_equal(p.get_val('G.imp.y'), np.array([7., 6.]), 1e-12)
                self.assertEqual(G._approx_extra_keys, {('G.imp.y', 'G.imp.x')})
                J = p.compute_totals(of=['G.imp.y', 'G.imp.z'], wrt=['ivc.x'])
                assert_near_equal(J['G.imp.y', 'ivc.x'], np.array([[2., 1.], [0., 2.]]), 1e-6)
                assert_near_equal(J['G.imp.z', 'ivc.x'], np.array([[0., 1.]]), 1e-6)

    def test_state_without_boundary_partial_in_declared_chain(self):
        # Declared partials lead from x[0] to z, but z has no partial with respect to x, so
        # dz/dx is stored dense and holds dz/dx[1], which the approximation finds.  y depends
        # on z, so dy/dx keeps its entry for x[1].
        for method, mode in itertools.product(('cs', 'fd'), ('fwd', 'rev')):
            with self.subTest(method=method, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.array([1., 2.])))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('imp', _UndeclaredElement())
                model.connect('ivc.x', 'G.imp.x')
                G.approx_totals(method=method)
                model.linear_solver = om.DirectSolver(assemble_jac=False)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                assert_near_equal(p.get_val('G.imp.y'), 5.0, 1e-12)
                self.assertEqual(G._approx_extra_keys, {('G.imp.y', 'G.imp.x')})
                J = p.compute_totals(of=['G.imp.y', 'G.imp.z'], wrt=['ivc.x'])
                assert_near_equal(J['G.imp.y', 'ivc.x'], np.array([[1., 2.]]), 1e-6)
                assert_near_equal(J['G.imp.z', 'ivc.x'], np.array([[0., 1.]]), 1e-6)

    def test_sparse_boundary_partial_stays_sparse(self):
        # The semi-total of an explicit component, or of a state whose residual depends on
        # its own output elementwise, has the sparsity of the component's partial.  The group
        # keeps it in that sparsity, so a large sparse partial is never stored dense.
        n = 20
        comps = {'explicit': lambda: _Elementwise(n=n)}
        for how in ('diagonal', 'rows_cols', 'csr', 'csc', 'coo', 'follower'):
            comps[how] = lambda how=how: _ElementwiseState(n=n, state_partial=how)
        for comp, mode in itertools.product(comps, ('fwd', 'rev')):
            with self.subTest(comp=comp, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', comps[comp]())
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = om.DirectSolver(assemble_jac=True)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], 2.0 * np.eye(n), 1e-10)
                if comp == 'follower':
                    J = p.compute_totals(of=['G.c.z'], wrt=['ivc.x'])
                    assert_near_equal(J['G.c.z', 'ivc.x'], 2.0 * np.eye(n)[:1], 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                self.assertIsNot(meta, G.c._subjacs_info['G.c.y', 'G.c.x'])
                self.assertEqual(G._approx_extra_keys, set())

    def test_loop_inside_group_keeps_sparsity(self):
        # y = 2 x + [z, 0, ...] and z = 0.5 y[0] is a loop inside the group through one element
        # of y.  The semi-total d y / d x is still diagonal, and the group keeps it in the
        # sparsity of the component's partial.
        n = 20

        class _LoopOnFirst(om.ExplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_input('z', 0.0)
                self.add_output('y', np.ones(n))
                self.declare_partials('y', 'x', rows=np.arange(n), cols=np.arange(n), val=2.0)
                self.declare_partials('y', 'z', rows=[0], cols=[0], val=1.0)

            def compute(self, inputs, outputs):
                outputs['y'] = 2.0 * inputs['x']
                outputs['y'][0] += inputs['z'][0]

        expected = 2.0 * np.eye(n)
        expected[0, 0] = 4.0
        for method, mode in itertools.product(('cs', 'fd'), ('fwd', 'rev')):
            with self.subTest(method=method, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnFirst())
                G.add_subsystem('h', om.ExecComp('z = 0.5 * y0', z=0.0, y0=0.0))
                G.connect('c.y', 'h.y0', src_indices=[0])
                G.connect('h.z', 'c.z')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=100,
                                                         iprint=-1)
                G.linear_solver = om.LinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=100,
                                                   iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method=method)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], expected, 1e-6)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                # z depends on y[0] through declared partials, and so on x[0] only.  No entry
                # outside the diagonal is possible, so the noise that the solver leaves there
                # with fd is not kept.
                self.assertEqual(G._approx_extra_keys, set())
                self.assertEqual(G._jacobian._approx_extra, {})

    def test_solver_noise_outside_semitotal_pattern_is_not_kept(self):
        # y = 2 x + z and z = 0.25 y[0], converged by a nonlinear solver inside the group.
        # Every element of y depends on z, and z on x[0] only, so the pattern of dy/dx is its
        # diagonal and its first column.  The finite difference of any other column holds the
        # noise of the solver in every row, which is not a derivative and is not kept.
        n = 4
        for tol, method, mode in itertools.product((1e-6, 1e-10), ('fd', 'cs'), ('fwd', 'rev')):
            with self.subTest(tol=tol, method=method, mode=mode):
                p, G = _broadcast_feedback_model(n, tol, method)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                key = ('G.yc.y', 'G.yc.x')
                self.assertEqual(G._approx_extra_keys, {key})
                J = p.compute_totals(of=['G.yc.y'], wrt=['ivc.x'])['G.yc.y', 'ivc.x']
                off = ~np.eye(n, dtype=bool)
                off[:, 0] = False
                self.assertTrue(np.all(J[off] == 0.0), msg=str(J))
                self.assertEqual(list(G._jacobian._approx_extra[key].columns), [0])
                if tol < 1e-8:
                    # the entries of the pattern are kept (the complex step of the group does
                    # not go around the loop until it converges)
                    assert_near_equal(np.diag(J)[1:], 2.0 * np.ones(n - 1), 1e-5)
                    assert_near_equal(J[1:, 0], np.full(n - 1, 2.0 / 3.0), 0.02)

    def test_undeclared_partial_of_another_component_in_semitotal(self):
        # y = 2 x + [z, 0, 0] with a diagonal dy/dx, and z = 0.5 i[1] in another component that
        # declares no partial, with i = y.  z has no partial that says which elements of i it
        # depends on, so it counts as depending on all of them, and dy[0]/dx[1] = 1 is kept.
        n = 3

        class _Undeclared(om.ExplicitComponent):
            def setup(self):
                self.add_input('i', np.ones(n))
                self.add_output('z', 0.0)

            def compute(self, inputs, outputs):
                outputs['z'] = 0.5 * inputs['i'][1]

        expected = 2.0 * np.eye(n)
        expected[0, 1] = 1.0
        for method, mode in itertools.product(('cs', 'fd'), ('fwd', 'rev')):
            with self.subTest(method=method, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.ones(n)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnSecond(n=n))
                G.add_subsystem('h', _Undeclared())
                G.connect('c.y', 'h.i')
                G.connect('h.z', 'c.z')
                model.connect('ivc.x', 'G.c.x')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-12, rtol=1e-12, iprint=-1)
                G.linear_solver = om.LinearBlockGS(iprint=-1)
                G.approx_totals(method=method)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                self.assertEqual(G._approx_extra_keys, {('G.c.y', 'G.c.x')})
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], expected, 1e-6)

    def test_solver_noise_is_not_stored_for_large_semitotal(self):
        # The same with 3000 elements.  The noise of the solver in the 8,997,000 entries
        # outside the pattern must not be stored: with 220 MiB more than the model uses after
        # run_model, building a matrix from them fails.
        try:
            import resource
        except ImportError:
            raise unittest.SkipTest('the resource module is required')
        if not os.path.exists('/proc/self/status'):
            raise unittest.SkipTest('/proc is required')

        n = 3000
        p, G = _broadcast_feedback_model(n, 1e-10, 'fd')
        p.setup()
        p.run_model()
        with open('/proc/self/status') as f:
            vmsize = [int(line.split()[1]) * 1024 for line in f if line.startswith('VmSize')][0]
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (vmsize + 220 * 1024 * 1024, hard))
        try:
            J = p.compute_totals(of=['G.yc.y'], wrt=['ivc.x'])['G.yc.y', 'ivc.x']
            dy1_dx1 = J[1, 1]
            dy2_dx1 = J[2, 1]
            del J
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
        assert_near_equal(dy1_dx1, 2.0, 1e-5)
        self.assertEqual(dy2_dx1, 0.0)
        columns = G._jacobian._approx_extra['G.yc.y', 'G.yc.x'].columns
        self.assertEqual(list(columns), [0])

    def test_state_with_diagonal_partial_and_other_states_keeps_sparsity(self):
        # R_y = y - 2 x - s, with scalar states R_s = s - 2 and R_t = t - 3 x[0].  y depends
        # on s, but s does not depend on x, and nothing depends on t.  So dy/dx = 2 I, and the
        # group keeps it in the sparsity of d R_y / d x.  No declared partial says how s
        # depends on x, so entries outside that sparsity would be kept, but none is found.
        n = 20

        class _WithOtherStates(om.ImplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_output('y', np.ones(n))
                self.add_output('s', 1.0)
                self.add_output('t', 1.0)
                self.declare_partials('y', 'x', diagonal=True, val=-2.0)
                self.declare_partials('y', 'y', diagonal=True, val=1.0)
                self.declare_partials('y', 's', val=-np.ones((n, 1)))
                self.declare_partials('s', 's', val=1.0)
                self.declare_partials('t', 't', val=1.0)
                self.declare_partials('t', 'x', rows=[0], cols=[0], val=-3.0)

            def apply_nonlinear(self, inputs, outputs, residuals):
                residuals['y'] = outputs['y'] - 2.0 * inputs['x'] - outputs['s']
                residuals['s'] = outputs['s'] - 2.0
                residuals['t'] = outputs['t'] - 3.0 * inputs['x'][0]

            def solve_nonlinear(self, inputs, outputs):
                outputs['s'] = 2.0
                outputs['t'] = 3.0 * inputs['x'][0]
                outputs['y'] = 2.0 * inputs['x'] + outputs['s']

        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _WithOtherStates())
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = om.DirectSolver(assemble_jac=True)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], 2.0 * np.eye(n), 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                self.assertEqual(G._approx_extra_keys, {('G.c.y', 'G.c.x')})
                self.assertEqual(G._jacobian._approx_extra['G.c.y', 'G.c.x'].columns, {})

    def test_loop_on_independent_output_keeps_sparsity(self):
        # y = 2 x and z = v are independent outputs of one component, and z is in a loop
        # inside the group (v = 0.5 z).  The loop does not reach y, so dy/dx stays diagonal.
        n = 20

        class _TwoOutputs(om.ExplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_input('v', 0.0)
                self.add_output('y', np.ones(n))
                self.add_output('z', 0.0)
                self.declare_partials('y', 'x', diagonal=True, val=2.0)
                self.declare_partials('z', 'v', val=1.0)

            def compute(self, inputs, outputs):
                outputs['y'] = 2.0 * inputs['x']
                outputs['z'] = inputs['v']

        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _TwoOutputs())
                G.add_subsystem('h', om.ExecComp('v = 0.5 * z', v=0.0, z=0.0))
                G.connect('c.z', 'h.z')
                G.connect('h.v', 'c.v')
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], 2.0 * np.eye(n), 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                self.assertEqual(G._approx_extra_keys, set())

    def test_large_diagonal_partial_is_never_stored_dense(self):
        # With 10,000 entries a dense semi-total would take 800 MB, during setup or later.
        n = 10000
        p = om.Problem(reports=False)
        G = p.model.add_subsystem('G', om.Group())
        G.add_subsystem('c', _Elementwise(n=n))
        G.approx_totals(method='cs')
        p.model.linear_solver = om.DirectSolver()
        p.setup(force_alloc_complex=True)
        p.final_setup()
        p.run_model()
        assert_near_equal(p.get_val('G.c.y'), np.full(n, 2.0))
        for info in (G._get_approx_subjacs_info(), p.model._subjacs_info):
            for key, meta in info.items():
                with self.subTest(key=key):
                    self.assertIsNotNone(meta['val'])
                    self.assertLessEqual(np.size(meta['val']), n)

    def test_coupled_state_widens_semitotal(self):
        # R_y = x[:n] + 2 z - y and R_z = x[n:] - z, so dy/dx = [I, 2 I].  The component
        # declares d R_y / d x = [I, 0], and the second half reaches y only through the state
        # z.  The group stores dy/dx in the declared sparsity and keeps the other entries it
        # finds apart, for derivative solves.  An assembled jacobian above the group holds the
        # declared entries only, as on master.
        solvers = {name: (lambda name=name: _linear_solver(name)) for name in _LINEAR}
        solvers['direct_assembled'] = lambda: om.DirectSolver(assemble_jac=True)
        solvers['krylov_assembled'] = lambda: om.ScipyKrylov(assemble_jac=True, atol=1e-12,
                                                             rtol=1e-12)
        for n, decl, linear, mode in itertools.product((1, 4), ('rows_cols', 'csr'), solvers,
                                                       ('fwd', 'rev')):
            with self.subTest(n=n, decl=decl, linear=linear, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(3., 3. + 2 * n)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _CoupledStates(n=n, decl=decl))
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = solvers[linear]()
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                eye = np.eye(n)
                dy_dx = np.hstack([eye, (0.0 if linear.endswith('assembled') else 2.0) * eye])
                for _ in range(2):
                    J = p.compute_totals(of=['G.c.y', 'G.c.z'], wrt=['ivc.x'])
                    assert_near_equal(J['G.c.y', 'ivc.x'], dy_dx, 1e-10)
                    assert_near_equal(J['G.c.z', 'ivc.x'], np.hstack([0.0 * eye, eye]), 1e-10)
                # y alone still depends on x through z
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], dy_dx, 1e-10)

                info = G._get_approx_subjacs_info()
                # d z / d x needs no more than the declared sparsity
                key = ('G.c.y', 'G.c.x')
                self.assertEqual(G._approx_extra_keys, {key})
                for of in ('G.c.y', 'G.c.z'):
                    val = info[of, 'G.c.x']['val']
                    self.assertEqual(val.data.size if decl == 'csr' else val.size, n)
                # one entry outside the declared sparsity in each column of the second half
                columns = G._jacobian._approx_extra[key].columns
                self.assertEqual(sorted(columns), list(range(n, 2 * n)))
                for icol, (rows, vals) in columns.items():
                    assert_near_equal(rows, [icol - n])
                    assert_near_equal(vals, [2.0], 1e-12)
                meta = info[key]
                # the component's own partial is untouched
                comp_meta = G.c._subjacs_info['G.c.y', 'G.c.x']
                self.assertIsNot(meta, comp_meta)
                val = comp_meta['val']
                assert_near_equal(val.toarray() if decl == 'csr' else val,
                                  np.hstack([eye, 0.0 * eye]) if decl == 'csr' else np.ones(n))

    def test_loop_through_src_indices_widens_semitotal(self):
        # y = 2 x + [z, 0, ...] with z = 0.5 y[1]: element 1 of x reaches y[0] through the
        # loop, and nothing else does.  The semi-total has that one entry more than the
        # declared diagonal, which an assembled jacobian above the group does not hold.
        n = 6

        expected = 2.0 * np.eye(n)
        expected[0, 1] = 1.0
        for asm, mode in itertools.product((True, False), ('fwd', 'rev')):
            with self.subTest(assemble_jac=asm, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnSecond(n=n))
                G.add_subsystem('h', om.ExecComp('z = 0.5 * y1', z=0.0, y1=0.0))
                G.connect('c.y', 'h.y1', src_indices=[-n + 1])
                G.connect('h.z', 'c.z')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = om.DirectSolver(assemble_jac=asm)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], 2.0 * np.eye(n) if asm else expected,
                                  1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                columns = G._jacobian._approx_extra['G.c.y', 'G.c.x'].columns
                self.assertEqual(list(columns), [1])
                assert_near_equal(columns[1][0], [0])

    def test_loop_through_multidim_src_indices(self):
        # y = x + [[z, 0, ...], ...] with z = 0.25 * (one element of y), which is selected
        # with multidimensional src_indices.  A slicer on the connection followed by another
        # on the promotion of the input gives src_indices that keep the shape of the input.
        # Each case is the slicer of the connection, the slicer of the promotion, the shape
        # of the input, the element of the input and the flat index of that element in y.
        cases = {
            # z = 0.25 y[0, 0], a loop on one element, which the complex step of the group
            # does not go around until it converges
            'chained': ((2, 2), om.slicer[:, :1], om.slicer[:1, :], (1, 1), 0, 0, 1e-5),
            # z = 0.25 y[1, 1]
            'chained last': ((2, 2), om.slicer[:, -1:], om.slicer[-1:, :], (1, 1), 0, 3, 1e-10),
            # z = 0.25 y[2, 1]
            'several elements': ((3, 3), om.slicer[-2:, -2:], None, (2, 2), 2, 7, 1e-10),
        }
        for (name, case), asm, mode in itertools.product(cases.items(), (True, False),
                                                         ('fwd', 'rev')):
            shape, conn_inds, prom_inds, in_shape, k, src, tol = case
            n = int(np.prod(shape))
            expected = np.eye(n)
            if src == 0:
                expected[0, 0] = 4.0 / 3.0
            elif not asm:
                # an assembled jacobian above the group does not hold this entry
                expected[0, src] = 0.25
            with self.subTest(case=name, assemble_jac=asm, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)
                                                           .reshape(shape)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnFirst2D(shape=shape))
                relay = G.add_subsystem('relay', om.Group())
                relay.add_subsystem('r', _PickOne(shape=in_shape, k=k))
                if prom_inds is None:
                    G.connect('c.y', 'relay.r.i', src_indices=conn_inds)
                else:
                    relay.promotes('r', inputs=['i'], src_indices=prom_inds,
                                   src_shape=(shape[0], 1))
                    G.connect('c.y', 'relay.i', src_indices=conn_inds)
                G.connect('relay.r.z', 'c.z')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = om.DirectSolver(assemble_jac=asm)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], expected, tol)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                extra = G._jacobian._approx_extra
                # the loop on y[0, 0] stays inside the declared diagonal
                self.assertEqual({key: list(e.columns) for key, e in extra.items()},
                                 {} if src == 0 else {('G.c.y', 'G.c.x'): [src]})

    def test_newton_above_widened_semitotal(self):
        # A Newton solver above the group gets the semi-total within the declared sparsity,
        # and a matrix-free derivative solve after it gets the whole semi-total.
        n = 3
        eye = np.eye(n)
        for asm, mode in itertools.product((True, False), ('fwd', 'rev')):
            with self.subTest(assemble_jac=asm, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(3., 3. + 2 * n)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _CoupledStates(n=n))
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.nonlinear_solver = om.NewtonSolver(solve_subsystems=True, iprint=-1,
                                                         atol=1e-12, rtol=1e-12,
                                                         err_on_non_converge=True)
                model.linear_solver = om.DirectSolver(assemble_jac=asm)
                p.setup(mode=mode, force_alloc_complex=True)
                for _ in range(2):
                    p.run_model()
                    assert_near_equal(p.get_val('G.c.y'), np.array([15., 18., 21.]), 1e-12)
                    J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                    assert_near_equal(J['G.c.y', 'ivc.x'],
                                      np.hstack([eye, (0.0 if asm else 2.0) * eye]), 1e-10)

    def test_complex_step_newton_above_widened_semitotal(self):
        # The semi-total keeps the storage of the declared partial.  With diagonal and dense
        # partials, a matrix-free linear solve under a complex step of the root applies them to
        # complex vectors (with rows and cols that raises, as on master).  Only the diagonal of the
        # total is checked: Newton is converged before the step and does not iterate under it,
        # so the step does not go around the loop.
        n = 4
        expected = 2.0 * np.eye(n)
        expected[0, 1] = 1.0
        for diagonal, asm in ((True, True), (True, False), (False, True)):
            with self.subTest(diagonal=diagonal, assemble_jac=asm):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnSecond(n=n, diagonal=diagonal))
                G.add_subsystem('h', om.ExecComp('z = 0.5 * y1', z=0.0, y1=0.0))
                G.connect('c.y', 'h.y1', src_indices=[1])
                G.connect('h.z', 'c.z')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.approx_totals(method='cs')
                model.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, iprint=-1)
                model.linear_solver = om.DirectSolver(assemble_jac=asm)
                p.setup(force_alloc_complex=True)
                p.run_model()
                x = np.arange(1., n + 1.)
                assert_near_equal(p.get_val('G.c.y'), expected @ x, 1e-12)
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(np.diag(J['G.c.y', 'ivc.x']), np.full(n, 2.0), 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)

    def test_full_semitotal_pattern_is_not_built(self):
        # y = x + sum(z), where z holds the mean of x or the means of its two halves, so
        # dy/dx is full where the declared partial is diagonal.  Finding that out must not
        # take the memory of the full pattern (n * n entries).
        import tracemalloc
        n = 4000
        h = n // 2
        idx = np.arange(n)

        class Comp(om.ImplicitComponent):
            def initialize(self):
                self.options.declare('nz')

            def setup(self):
                nz = self.options['nz']
                self.add_input('x', np.ones(n))
                self.add_output('y', np.ones(n))
                self.add_output('z', np.ones(nz))
                self.declare_partials('y', 'y', rows=idx, cols=idx, val=1.0)
                self.declare_partials('y', 'x', rows=idx, cols=idx, val=-1.0)
                self.declare_partials('y', 'z', val=-1.0)
                self.declare_partials('z', 'z', val=np.eye(nz))
                if nz == 1:
                    self.declare_partials('z', 'x', val=-1.0 / n)
                else:
                    self.declare_partials('z', 'x', rows=np.repeat([0, 1], h), cols=idx,
                                          val=-1.0 / h)

            def means(self, x):
                return x.reshape((self.options['nz'], -1)).mean(axis=1)

            def apply_nonlinear(self, inputs, outputs, residuals):
                residuals['y'] = outputs['y'] - inputs['x'] - np.sum(outputs['z'])
                residuals['z'] = outputs['z'] - self.means(inputs['x'])

            def solve_nonlinear(self, inputs, outputs):
                outputs['z'] = self.means(inputs['x'])
                outputs['y'] = inputs['x'] + np.sum(outputs['z'])

        for nz in (1, 2):
            with self.subTest(nz=nz):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.full(n, 2.0)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', Comp(nz=nz))
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                p.setup(force_alloc_complex=True)
                tracemalloc.start()
                try:
                    p.run_model()
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                assert_near_equal(p.get_val('G.c.y'), np.full(n, 2.0 * (nz + 1)), 1e-12)
                self.assertEqual(G._get_approx_subjacs_info()['G.c.y', 'G.c.x']['val'].size, n)
                # with the dense d R_z / d z, each z can depend on all of x
                self.assertEqual(G._approx_extra_keys,
                                 {(of, 'G.c.x') for of in ('G.c.y', 'G.c.z')[:nz]})
                self.assertLess(peak, n * n)

    def test_pattern_storage_does_not_grow_with_columns(self):
        # z = sum(x) and m scalar outputs y_i = x[i] + z, so each dy_i/dx is full where the
        # declared partial has one entry.  The pattern of each is one row that every column
        # reaches, and holding it must not take memory for each of the n columns of x.
        import tracemalloc
        n = 20000
        m = 64

        class Comp(om.ImplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_output('z', 1.0)
                self.declare_partials('z', 'x', val=-np.ones((1, n)))
                self.declare_partials('z', 'z', val=1.0)
                for i in range(m):
                    self.add_output(f'y{i}', 1.0)
                    self.declare_partials(f'y{i}', 'x', rows=[0], cols=[i], val=-1.0)
                    self.declare_partials(f'y{i}', 'z', val=-1.0)
                    self.declare_partials(f'y{i}', f'y{i}', val=1.0)

            def apply_nonlinear(self, inputs, outputs, residuals):
                residuals['z'] = outputs['z'] - inputs['x'].sum()
                for i in range(m):
                    residuals[f'y{i}'] = outputs[f'y{i}'] - inputs['x'][i] - outputs['z']

            def solve_nonlinear(self, inputs, outputs):
                outputs['z'] = inputs['x'].sum()
                for i in range(m):
                    outputs[f'y{i}'] = inputs['x'][i] + outputs['z']

        p = om.Problem(reports=False)
        G = p.model.add_subsystem('G', om.Group())
        G.add_subsystem('c', Comp())
        G.approx_totals(method='cs')
        p.setup(force_alloc_complex=True)
        tracemalloc.start()
        try:
            p.run_model()
            current = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        assert_near_equal(p.get_val('G.c.y0'), [n + 1.0], 1e-12)
        self.assertEqual(G._approx_extra_keys, {(f'G.c.y{i}', 'G.c.x') for i in range(m)})
        for pattern in G._approx_extra_patterns.values():
            self.assertEqual(sum(rows.size + entries.size for _, _, rows, entries in pattern), 1)
        # an index for each column of each pattern would take 4 * n * m bytes more
        self.assertLess(current, 4 * n * m)

    def test_dense_partial_is_not_expanded_for_pattern(self):
        # R_z = z - 0.5 * mean(z) - x has a dense partial with respect to z, and y = x + z, so
        # dy/dx is full where the declared partial is diagonal.  Finding that out must not
        # list the entries of the dense partial (n * n indices of 8 bytes), which the
        # component itself allocates once.
        import tracemalloc
        n = 3000
        idx = np.arange(n)

        class Comp(om.ImplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_output('y', np.ones(n))
                self.add_output('z', np.ones(n))
                self.declare_partials('y', 'y', rows=idx, cols=idx, val=1.0)
                self.declare_partials('y', 'z', rows=idx, cols=idx, val=-1.0)
                self.declare_partials('y', 'x', rows=idx, cols=idx, val=-1.0)
                self.declare_partials('z', 'x', rows=idx, cols=idx, val=-1.0)
                self.declare_partials('z', 'z')

            def apply_nonlinear(self, inputs, outputs, residuals):
                z = outputs['z']
                residuals['y'] = outputs['y'] - z - inputs['x']
                residuals['z'] = z - 0.5 * np.mean(z) - inputs['x']

            def solve_nonlinear(self, inputs, outputs):
                outputs['z'] = inputs['x'] + np.mean(inputs['x'])
                outputs['y'] = inputs['x'] + outputs['z']

        p = om.Problem(reports=False)
        model = p.model
        model.add_subsystem('ivc', om.IndepVarComp('x', np.ones(n)))
        G = model.add_subsystem('G', om.Group())
        G.add_subsystem('c', Comp())
        model.connect('ivc.x', 'G.c.x')
        G.approx_totals(method='cs')
        p.setup(force_alloc_complex=True)
        tracemalloc.start()
        try:
            p.run_model()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert_near_equal(p.get_val('G.c.y'), np.full(n, 3.0), 1e-12)
        info = G._get_approx_subjacs_info()
        self.assertEqual(info['G.c.y', 'G.c.x']['val'].size, n)
        self.assertEqual(info['G.c.z', 'G.c.x']['val'].size, n)
        self.assertEqual(G._approx_extra_keys, {('G.c.y', 'G.c.x'), ('G.c.z', 'G.c.x')})
        self.assertLess(peak, 12 * n * n)

    def test_dense_boundary_partial_is_not_copied_during_setup(self):
        # y = 2 * sum(x) with a dense declared partial, which already holds the semi-total.
        # The group's own storage for it must not be allocated before a jacobian uses it, and
        # must not be the component's array.
        import tracemalloc
        n = 600

        class Comp(om.ExplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_output('y', np.ones(n))
                self.declare_partials('y', 'x', val=2.0)

            def compute(self, inputs, outputs):
                outputs['y'] = 2.0 * np.sum(inputs['x'])

        p = om.Problem(reports=False)
        G = p.model.add_subsystem('G', om.Group())
        comp = G.add_subsystem('c', Comp())
        G.approx_totals(method='cs')
        p.setup(force_alloc_complex=True)
        tracemalloc.start()
        try:
            p.run_model()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert_near_equal(p.get_val('G.c.y'), np.full(n, 2.0 * n), 1e-12)
        meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
        self.assertIsNone(meta['val'])
        # the component allocates its own partial (8 * n * n bytes) in final setup
        self.assertLess(peak, 12 * n * n)

        totals = p.compute_totals(of=['G.c.y'], wrt=['G.c.x'])
        assert_near_equal(totals['G.c.y', 'G.c.x'], np.full((n, n), 2.0), 1e-12)
        self.assertEqual(meta['val'].shape, (n, n))
        self.assertIsNot(meta['val'], comp._subjacs_info['G.c.y', 'G.c.x']['val'])

    def test_full_pattern_with_sparse_values_is_not_stored_dense(self):
        # R = A (y - x - t e0), where the first row and column of A are full, so the pattern of
        # dy/dx is full where the declared partial has the sparsity of A.  Its value is the
        # identity, which the declared sparsity holds.  Neither a total with respect to t alone
        # nor one that uses dy/dx may take the memory of a dense dy/dx (8 * n * n bytes),
        # whether the jacobian above the group is assembled or not.
        import tracemalloc
        from scipy.sparse.linalg import splu
        n = 2000
        A = sp.lil_matrix((n, n))
        A[0, :] = 0.001
        A[:, 0] = 0.001
        A.setdiag(1.0)
        A = A.tocsc()
        coo = A.tocoo()
        lu = splu(A)
        e0 = np.zeros(n)
        e0[0] = 1.0

        class Comp(om.ImplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(n))
                self.add_input('t', 1.0)
                self.add_output('y', np.ones(n))
                self.declare_partials('y', 'y', rows=coo.row, cols=coo.col, val=coo.data)
                self.declare_partials('y', 'x', rows=coo.row, cols=coo.col, val=-coo.data)
                self.declare_partials('y', 't', val=-A[:, [0]].toarray())

            def apply_nonlinear(self, inputs, outputs, residuals):
                residuals['y'] = A @ (outputs['y'] - inputs['x'] - inputs['t'] * e0)

            def solve_nonlinear(self, inputs, outputs):
                outputs['y'] = inputs['x'] + inputs['t'] * e0

            def solve_linear(self, d_outputs, d_residuals, mode):
                if mode == 'fwd':
                    d_outputs['y'] = lu.solve(d_residuals['y'])
                else:
                    d_residuals['y'] = lu.solve(d_outputs['y'], trans='T')

        solvers = {'runonce': om.LinearRunOnce, 'krylov': om.ScipyKrylov,
                   'direct_assembled': om.DirectSolver,
                   'krylov_assembled': lambda: om.ScipyKrylov(assemble_jac=True)}
        for lin, mode in itertools.product(solvers, ('fwd', 'rev')):
            with self.subTest(lin=lin, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('t', 1.0))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', Comp())
                model.connect('ivc.t', 'G.c.t')
                G.approx_totals(method='cs')
                model.linear_solver = solvers[lin]()
                model.add_design_var('ivc.t')
                model.add_constraint('G.c.y', indices=[0], upper=10.0)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                key = ('G.c.y', 'G.c.x')
                self.assertEqual(G._approx_extra_keys, {key})
                tracemalloc.start()
                try:
                    totals = p.compute_totals(return_format='array')
                    assert_near_equal(totals, [[1.0]], 1e-10)
                    totals = p.compute_totals(of=['G.c.y'], wrt=['G.c.x'], return_format='array')
                    assert_near_equal(totals, e0.reshape((1, n)), 1e-10)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertEqual(G._get_approx_subjacs_info()[key]['val'].size, coo.nnz)
                self.assertEqual(G._jacobian._approx_extra[key].columns, {})
                self.assertLess(peak, 4 * n * n)

    def test_dense_semitotal_allocated_when_ancestor_newton_linearizes(self):
        # Dense storage is deferred past final setup, not past run_model: a Newton solver
        # above the group linearizes it, and that is the first use of the semi-total.
        p = om.Problem(reports=False)
        p.model.add_subsystem('ivc', om.IndepVarComp('x', 3.0))
        G = p.model.add_subsystem('g', om.Group())
        G.add_subsystem('state', _State(q=-2.0, partials='val'))
        G.approx_totals(method='cs')
        p.model.connect('ivc.x', 'g.state.u')
        p.model.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, iprint=-1)
        p.model.linear_solver = om.DirectSolver(assemble_jac=False)
        p.setup(force_alloc_complex=True)
        p.final_setup()
        meta = G._get_approx_subjacs_info()['g.state.w', 'g.state.u']
        self.assertIsNone(meta['val'])

        p.run_model()
        assert_near_equal(p.get_val('g.state.w'), 1.5, 1e-12)
        assert_near_equal(meta['val'], [[0.5]], 1e-12)

    def test_semitotal_pattern_through_dense_partial(self):
        # z[0] = x[0], z[1] = x[1], w = A z with a dense partial, y = x + [w[0], 0, 0]:
        # dy/dx has the declared diagonal plus the entry the dense partial leads to, which an
        # assembled jacobian above the group does not hold.
        class Comp(om.ExplicitComponent):
            def setup(self):
                self.add_input('x', np.ones(3))
                self.add_input('w', np.ones(2))
                self.add_output('z', np.ones(2))
                self.add_output('y', np.ones(3))
                self.declare_partials('z', 'x', rows=[0, 1], cols=[0, 1], val=1.0)
                self.declare_partials('y', 'x', rows=[0, 1, 2], cols=[0, 1, 2], val=1.0)
                self.declare_partials('y', 'w', rows=[0], cols=[0], val=1.0)

            def compute(self, inputs, outputs):
                outputs['z'] = inputs['x'][:2]
                outputs['y'] = inputs['x']
                outputs['y'][0] += inputs['w'][0]

        A = np.array([[2., 3.], [5., 7.]])
        for asm in (True, False):
            with self.subTest(assemble_jac=asm):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.array([1., 2., 3.])))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', Comp())
                G.add_subsystem('m', om.ExecComp('w = A @ z', w=np.ones(2), z=np.ones(2),
                                                 A={'val': A, 'constant': True}))
                G.connect('c.z', 'm.z')
                G.connect('m.w', 'c.w')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                model.linear_solver = om.DirectSolver(assemble_jac=asm)
                p.setup(force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'],
                                  np.array([[3., 0. if asm else 3., 0.], [0., 1., 0.],
                                            [0., 0., 1.]]), 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, 3)
                self.assertEqual(G._approx_extra_keys, {('G.c.y', 'G.c.x')})

    def test_state_with_downstream_explicit_output(self):
        def fill(G):
            G.add_subsystem('c1', _Scale(a=2.0))
            G.add_subsystem('imp', _State(partials='val'))
            G.add_subsystem('c2', _Scale(a=3.0))
            G.connect('c1.y', 'imp.u')
            G.connect('imp.w', 'c2.x')
            return ['c1.x']
        self.check(fill, {'imp.w': 0.5, 'c2.y': 1.5}, method='cs')

    def test_newton_inside_group(self):
        # The group's own Newton solve linearizes the implicit component, so its residual
        # partials hold real values while the group approximates.
        def fill(G):
            G.add_subsystem('c1', _Scale(a=2.0))
            G.add_subsystem('imp', _State(solve=False))
            G.connect('c1.y', 'imp.u')
            G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-14, rtol=1e-14,
                                                 iprint=-1)
            G.linear_solver = om.DirectSolver()
            return ['c1.x']
        self.check(fill, {'imp.w': 0.5}, method='fd')

    def test_newton_with_block_solver_inside_group(self):
        # A block linear solver used by the group's own Newton leaves values in the d_inputs of
        # inputs connected inside the group.  Partials with respect to those inputs are not part
        # of the group's approximated block and must not be applied with them.
        def fill(G):
            G.add_subsystem('c1', _Scale(a=2.0))
            G.add_subsystem('imp', _StateWithSolveLinear(partials='val', solve=False))
            G.add_subsystem('c2', _Scale(a=3.0))
            G.connect('c1.y', 'imp.u')
            G.connect('imp.w', 'c2.x')
            G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-14, rtol=1e-14,
                                                 maxiter=50, iprint=-1)
            G.linear_solver = om.LinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=50)
            return ['c1.x']
        self.check(fill, {'imp.w': 0.5, 'c2.y': 1.5}, method='fd', linear=('direct', 'krylov'),
                   tol=1e-8)

    def test_nested_approximating_group(self):
        for nesting in (1, 2):
            with self.subTest(nesting=nesting):
                self.check(_explicit_then_state(partials='val'), {'imp.w': 0.5}, nesting=nesting,
                           method='cs')

    def test_residual_scaling(self):
        self.check(_explicit_then_state(partials='val', res_ref=7.0), {'imp.w': 0.5},
                   method='cs')

    def test_output_and_residual_scaling(self):
        # Matrix-free solve only: the non-assembled DirectSolver in rev mode is not exercised
        # here with output scaling.
        self.check(_explicit_then_state(partials='val', ref=10.0, res_ref=10.0), {'imp.w': 0.5},
                   method='cs', linear=('krylov',))

    def test_output_scaling_without_residual_scaling(self):
        # Two approximating groups in series, each with a state that has a ref and no res_ref.
        # The group's _solve_linear has to invert the same block that its _apply_linear
        # applies, or a block linear solver above them does not converge.
        for refs in ((2.0, 0.5), (2.0, 3.0)):
            for lin in (om.LinearBlockGS, om.LinearBlockJac, om.ScipyKrylov):
                for mode in ('fwd', 'rev'):
                    with self.subTest(refs=refs, linear=lin.__name__, mode=mode):
                        p = om.Problem()
                        p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
                        src = 'ivc.x'
                        for i, ref in enumerate(refs):
                            G = p.model.add_subsystem(f'G{i}', om.Group())
                            # R = (2u - w)/ref
                            G.add_subsystem('imp', _State(p=-1.0 / ref, q=2.0 / ref, ref=ref,
                                                          partials='val'))
                            G.approx_totals(method='cs')
                            p.model.connect(src, f'G{i}.imp.u')
                            src = f'G{i}.imp.w'
                        p.model.linear_solver = lin(maxiter=30, err_on_non_converge=True)
                        p.setup(mode=mode, force_alloc_complex=True)
                        p.set_solver_print(-1)
                        p.run_model()
                        assert_near_equal(p.get_val(src), [4.0], 1e-12)
                        J = p.compute_totals(of=[src], wrt=['ivc.x'])
                        assert_near_equal(J[src, 'ivc.x'], [[4.0]], 1e-10)

    def test_output_scaling_under_ancestor_newton(self):
        # R = u - w/2 with a ref and no res_ref.  While the root's Newton solver linearizes,
        # the group applies its components' partials, so its _solve_linear has to stay the
        # scaled copy that inverts them here.
        for lin in (om.LinearBlockGS, om.LinearBlockJac):
            with self.subTest(linear=lin.__name__):
                p = om.Problem()
                p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
                G = p.model.add_subsystem('G', om.Group())
                G.add_subsystem('imp', _StateWithSolveLinear(p=-0.5, q=1.0, ref=2.0,
                                                             partials='val', solve=False))
                G.approx_totals(method='cs')
                p.model.connect('ivc.x', 'G.imp.u')
                p.model.nonlinear_solver = om.NewtonSolver(solve_subsystems=False)
                p.model.linear_solver = lin(maxiter=8, err_on_non_converge=True)
                p.setup(force_alloc_complex=True)
                p.set_solver_print(-1)
                p.run_model()
                assert_near_equal(p.get_val('G.imp.w'), [2.0], 1e-12)

    def test_output_scaling_approx_declared_after_final_setup(self):
        # As test_output_scaling_without_residual_scaling, but the approximations are declared
        # after the model has run, so the groups apply the full dictionary jacobian.
        for lin in (om.LinearBlockGS, om.LinearBlockJac):
            with self.subTest(linear=lin.__name__):
                p = om.Problem()
                p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.0))
                src = 'ivc.x'
                groups = []
                for i, ref in enumerate((2.0, 0.5)):
                    G = p.model.add_subsystem(f'G{i}', om.Group())
                    G.add_subsystem('imp', _State(p=-1.0 / ref, q=2.0 / ref, ref=ref,
                                                  partials='val'))
                    groups.append(G)
                    p.model.connect(src, f'G{i}.imp.u')
                    src = f'G{i}.imp.w'
                p.model.linear_solver = lin(maxiter=8, err_on_non_converge=True)
                p.setup(mode='fwd', force_alloc_complex=True)
                p.set_solver_print(-1)
                p.run_model()
                for G in groups:
                    G.approx_totals(method='cs')
                assert_near_equal(p.get_val(src), [4.0], 1e-12)
                J = p.compute_totals(of=[src], wrt=['ivc.x'])
                assert_near_equal(J[src, 'ivc.x'], [[4.0]], 1e-10)

    def test_coupling_through_parent(self):
        # G <-> c3 is a cycle, so the parent's LinearBlockGS iterates with nonzero group
        # d_outputs.  y = 2x + v, 4w - y = 0, v = w/2, so w = 2x/3.5.
        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem()
                p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
                G = p.model.add_subsystem('G', om.Group())
                G.add_subsystem('c1', om.ExecComp('y = 2.0*x + v'))
                G.add_subsystem('imp', _State(partials='val'))
                G.connect('c1.y', 'imp.u')
                p.model.add_subsystem('c3', _Scale(a=0.5))
                p.model.connect('ivc.x', 'G.c1.x')
                p.model.connect('G.imp.w', 'c3.x')
                p.model.connect('c3.y', 'G.c1.v')
                p.model.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14,
                                                               maxiter=200, iprint=-1)
                p.model.linear_solver = om.LinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=200,
                                                         err_on_non_converge=True)
                G.approx_totals(method='cs')
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.imp.w'], wrt=['ivc.x'])
                assert_near_equal(J['G.imp.w', 'ivc.x'], [[2.0 / 3.5]], 1e-9)

    def test_check_partials_then_repeated_totals(self):
        def before_totals(p):
            p.check_partials(method='cs', out_stream=None)
            p.compute_totals(of=[f'G.imp.w'], wrt=['ivc.x'])
            p.set_val('ivc.x', 3.0)
            p.run_model()
        self.check(_explicit_then_state(), {'imp.w': 0.5}, method='cs',
                   before_totals=before_totals)



class _State2(om.ImplicitComponent):
    """R = w**3 + w - u - 2v."""

    def setup(self):
        self.add_input('u', 1.0)
        self.add_input('v', 1.0)
        self.add_output('w', 1.0)
        self.declare_partials('w', ['w', 'u', 'v'])

    def apply_nonlinear(self, inputs, outputs, residuals):
        residuals['w'] = outputs['w'] ** 3 + outputs['w'] - inputs['u'] - 2 * inputs['v']

    def linearize(self, inputs, outputs, partials):
        partials['w', 'w'] = 3 * outputs['w'] ** 2 + 1
        partials['w', 'u'] = -1.0
        partials['w', 'v'] = -2.0


class _Square(om.ExplicitComponent):
    """z = w**2."""

    def setup(self):
        self.add_input('w', 1.0)
        self.add_output('z', 1.0)
        self.declare_partials('z', 'w')

    def compute(self, inputs, outputs):
        outputs['z'] = inputs['w'] ** 2

    def compute_partials(self, inputs, partials):
        partials['z', 'w'] = 2.0 * inputs['w']


class TestApproxGroupImplicitStatesUnderGroupNewton(unittest.TestCase):
    """Cases that also need the group's own Newton to see its residual jacobian."""

    def test_block_solver_under_group_newton(self):
        for g_lin in ('lnbgs', 'lnbj'):
            for method in ('fd', 'cs'):
                for mode in ('fwd', 'rev'):
                    with self.subTest(g_lin=g_lin, method=method, mode=mode):
                        p = om.Problem()
                        p.model.add_subsystem('ivc', om.IndepVarComp('x', 1.5))
                        G = p.model.add_subsystem('G', om.Group())
                        G.add_subsystem('c1', _Scale(a=2.0))
                        G.add_subsystem('imp', _StateWithSolveLinear(partials='val', solve=False))
                        G.add_subsystem('c2', _Scale(a=3.0))
                        G.connect('c1.y', 'imp.u')
                        G.connect('imp.w', 'c2.x')
                        p.model.connect('ivc.x', 'G.c1.x')
                        G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-14,
                                                             rtol=1e-14, maxiter=50, iprint=-1)
                        cls = om.LinearBlockGS if g_lin == 'lnbgs' else om.LinearBlockJac
                        G.linear_solver = cls(atol=1e-14, rtol=1e-14, maxiter=50,
                                              err_on_non_converge=True)
                        G.approx_totals(method=method)
                        p.model.linear_solver = om.DirectSolver(assemble_jac=False)
                        p.setup(mode=mode, force_alloc_complex=True)
                        with contextlib.redirect_stdout(io.StringIO()):
                            p.run_model()
                        assert_near_equal(p.get_val('G.imp.w'), [0.75], 1e-12)

    def test_two_boundary_inputs_under_group_newton(self):
        for mode in ('fwd', 'rev'):
            with self.subTest(mode=mode):
                p = om.Problem()
                ivc = p.model.add_subsystem('ivc', om.IndepVarComp())
                ivc.add_output('a', 1.5)
                ivc.add_output('b', 0.5)
                G = p.model.add_subsystem('G', om.Group())
                G.add_subsystem('imp', _State2())
                p.model.connect('ivc.a', 'G.imp.u')
                p.model.connect('ivc.b', 'G.imp.v')
                G.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-14,
                                                     rtol=1e-14, maxiter=50, iprint=-1)
                G.linear_solver = om.DirectSolver()
                G.approx_totals(method='fd')
                p.model.linear_solver = om.DirectSolver(assemble_jac=False)
                p.setup(mode=mode)
                with contextlib.redirect_stdout(io.StringIO()):
                    p.run_model()
                    J = p.compute_totals(of=['G.imp.w'], wrt=['ivc.a', 'ivc.b'])
                w = p.get_val('G.imp.w').item()
                d = 3 * w * w + 1
                assert_near_equal(np.array([J['G.imp.w', 'ivc.a'].item(),
                                            J['G.imp.w', 'ivc.b'].item()]),
                                  np.array([1 / d, 2 / d]), 1e-5)

    def test_balance_in_child_group_under_approximation(self):
        # A BalanceComp and its own Newton in a child group H of the approximating group G.  The
        # inputs connected inside H are also differentiated by G's approximation, so the
        # components' own partials with respect to them are approximation keys as well.  The
        # approximation must keep its own values for them (0), not the components' partials.
        for linear in ('direct', 'direct_asm'):
            for method in ('fd', 'cs'):
                with self.subTest(linear=linear, method=method):
                    p = om.Problem()
                    p.model.add_subsystem('ivc', om.IndepVarComp('y', 4.0))
                    G = p.model.add_subsystem('G', om.Group())
                    H = G.add_subsystem('H', om.Group())
                    H.add_subsystem('c', _Square())
                    bal = H.add_subsystem('bal', om.BalanceComp())
                    bal.add_balance('w', lhs_name='z', rhs_name='y', val=1.0)
                    H.connect('bal.w', 'c.w')
                    H.connect('c.z', 'bal.z')
                    p.model.connect('ivc.y', 'G.H.bal.y')
                    H.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, atol=1e-12,
                                                         rtol=1e-12, maxiter=30, iprint=-1,
                                                         err_on_non_converge=True)
                    H.linear_solver = om.DirectSolver(assemble_jac=(linear == 'direct_asm'))
                    G.approx_totals(method=method)
                    p.model.linear_solver = om.DirectSolver(assemble_jac=False)
                    p.setup(force_alloc_complex=True)
                    for y in (4.0, 9.0):
                        p.set_val('ivc.y', y)
                        with contextlib.redirect_stdout(io.StringIO()):
                            p.run_model()
                            J = p.compute_totals(of=['G.H.bal.w'], wrt=['ivc.y'])
                        assert_near_equal(p.get_val('G.H.bal.w'), [np.sqrt(y)], 1e-10)
                        assert_near_equal(J['G.H.bal.w', 'ivc.y'], [[0.5 / np.sqrt(y)]], 1e-5)


class _LoopOnSecond(om.ExplicitComponent):
    """y = 2 x + [z, 0, ...], with d y / d x declared as its diagonal."""

    def initialize(self):
        self.options.declare('n')
        self.options.declare('diagonal', default=False)

    def setup(self):
        n = self.options['n']
        self.add_input('x', np.ones(n))
        self.add_input('z', 0.0)
        self.add_output('y', np.ones(n))
        if self.options['diagonal']:
            self.declare_partials('y', 'x', diagonal=True, val=2.0)
            self.declare_partials('y', 'z', val=np.eye(n)[:, :1])
        else:
            self.declare_partials('y', 'x', rows=np.arange(n), cols=np.arange(n), val=2.0)
            self.declare_partials('y', 'z', rows=[0], cols=[0], val=1.0)

    def compute(self, inputs, outputs):
        outputs['y'] = 2.0 * inputs['x']
        outputs['y'][0] += inputs['z'][0]


class _LoopOnFirst2D(om.ExplicitComponent):
    """y = x with z added to y[0, 0], for an array x."""

    def initialize(self):
        self.options.declare('shape')

    def setup(self):
        shape = self.options['shape']
        idx = np.arange(np.prod(shape))
        self.add_input('x', np.ones(shape))
        self.add_input('z', 0.0)
        self.add_output('y', np.ones(shape))
        self.declare_partials('y', 'x', rows=idx, cols=idx, val=1.0)
        self.declare_partials('y', 'z', rows=[0], cols=[0], val=1.0)

    def compute(self, inputs, outputs):
        outputs['y'] = inputs['x']
        outputs['y'][0, 0] += inputs['z'][0]


class _PickOne(om.ExplicitComponent):
    """z = 0.25 * i.flat[k], for an array i."""

    def initialize(self):
        self.options.declare('shape')
        self.options.declare('k')

    def setup(self):
        self.add_input('i', np.ones(self.options['shape']))
        self.add_output('z', 0.0)
        self.declare_partials('z', 'i', rows=[0], cols=[self.options['k']], val=0.25)

    def compute(self, inputs, outputs):
        outputs['z'] = 0.25 * inputs['i'].flat[self.options['k']]


@unittest.skipUnless(MPI and PETScVector, 'MPI and PETSc are required.')
class TestApproxGroupSemitotalPatternMPI(unittest.TestCase):
    """The sparsity pattern of a semi-total when the group's components are on different procs."""

    N_PROCS = 2

    def test_coupled_states_in_parallel_branches(self):
        # Each branch has its component on one proc, where its pattern is computed.
        n = 3
        eye = np.eye(n)
        for linear, mode in itertools.product(('runonce', 'petsc'), ('fwd', 'rev')):
            with self.subTest(linear=linear, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                ivc = model.add_subsystem('ivc', om.IndepVarComp())
                G = model.add_subsystem('G', om.Group())
                par = G.add_subsystem('par', om.ParallelGroup())
                for i in (1, 2):
                    ivc.add_output(f'x{i}', np.arange(3., 3. + 2 * n))
                    par.add_subsystem(f'c{i}', _CoupledStates(n=n))
                    model.connect(f'ivc.x{i}', f'G.par.c{i}.x')
                G.approx_totals(method='cs')
                if linear == 'petsc':
                    model.linear_solver = om.PETScKrylov(atol=1e-12, rtol=1e-12, iprint=-1)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                for i in (1, 2):
                    J = p.compute_totals(of=[f'G.par.c{i}.y'], wrt=[f'ivc.x{i}'],
                                         return_format='array')
                    assert_near_equal(J, np.hstack([eye, 2.0 * eye]), 1e-10)
                    key = (f'G.par.c{i}.y', f'G.par.c{i}.x')
                    if key[0] in G._var_abs2meta['output']:  # the proc that runs this branch
                        self.assertEqual(G._get_approx_subjacs_info()[key]['val'].size, n)
                        self.assertEqual(G._approx_extra_keys, {key})

    def test_loop_through_another_proc(self):
        # y = 2 x + [z, 0, ...] is on both procs and z = 0.5 y[1] on one of them.  The other
        # proc does not have the partial of z, so both take it that any entry of the
        # semi-total can be nonzero.
        n = 4
        expected = 2.0 * np.eye(n)
        expected[0, 1] = 1.0
        for linear, mode in itertools.product(('runonce', 'petsc'), ('fwd', 'rev')):
            with self.subTest(linear=linear, mode=mode):
                p = om.Problem(reports=False)
                model = p.model
                model.add_subsystem('ivc', om.IndepVarComp('x', np.arange(1., n + 1.)))
                G = model.add_subsystem('G', om.Group())
                G.add_subsystem('c', _LoopOnSecond(n=n))
                par = G.add_subsystem('par', om.ParallelGroup())
                par.add_subsystem('h', om.ExecComp('z = 0.5 * y1', z=0.0, y1=0.0))
                par.add_subsystem('k', om.ExecComp('q = 3.0 * y0', q=0.0, y0=0.0))
                G.connect('c.y', 'par.h.y1', src_indices=[1])
                G.connect('c.y', 'par.k.y0', src_indices=[0])
                G.connect('par.h.z', 'c.z')
                G.nonlinear_solver = om.NonlinearBlockGS(atol=1e-14, rtol=1e-14, maxiter=100,
                                                         iprint=-1)
                model.connect('ivc.x', 'G.c.x')
                G.approx_totals(method='cs')
                if linear == 'petsc':
                    model.linear_solver = om.PETScKrylov(atol=1e-12, rtol=1e-12, iprint=-1)
                p.setup(mode=mode, force_alloc_complex=True)
                p.run_model()
                J = p.compute_totals(of=['G.c.y', 'G.par.k.q'], wrt=['ivc.x'])
                assert_near_equal(J['G.c.y', 'ivc.x'], expected, 1e-10)
                assert_near_equal(J['G.par.k.q', 'ivc.x'], 3.0 * expected[:1], 1e-10)
                meta = G._get_approx_subjacs_info()['G.c.y', 'G.c.x']
                self.assertEqual(meta['val'].size, n)
                self.assertEqual(G._approx_extra_keys, {('G.c.y', 'G.c.x')})


if __name__ == '__main__':
    unittest.main()
