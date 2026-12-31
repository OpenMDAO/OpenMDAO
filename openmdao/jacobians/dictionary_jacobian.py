"""Define the DictionaryJacobian class."""
from bisect import bisect_right

import numpy as np
from scipy.sparse import issparse, coo_matrix

from openmdao.jacobians.jacobian import Jacobian
from openmdao.jacobians.subjac import SUBJAC_META_DEFAULTS


class DictionaryJacobian(Jacobian):
    """
    A Jacobian that stores nonzero subjacobians in a dictionary.

    Parameters
    ----------
    system : System
        Parent system to this jacobian.
    subjacs_info : dict or None
        Sub-Jacobian metadata to use instead of the system's own _subjacs_info.

    Attributes
    ----------
    _has_children : bool
        True if the system has children, False otherwise.
    _approx_block_keys : list or None
        Ordered subjac keys making up the explicit block of a group that approximates its own
        derivatives.  Computed on first use.
    _approx_extra : dict
        The _ExtraEntries of each semi-total of an approximating group that can have entries
        outside the sparsity its subjac is stored in.
    """

    def __init__(self, system, subjacs_info=None):
        """
        Initialize all attributes.
        """
        super().__init__(system, subjacs_info)
        self._has_children = bool(system._subsystems_allprocs)
        self._approx_block_keys = None
        self._approx_extra = {}
        self._setup(system)

    def _setup(self, system):
        self._subjacs = self._get_subjacs(system)

    def _apply(self, system, d_inputs, d_outputs, d_residuals, mode, keys=None):
        """
        Compute matrix-vector product.

        Parameters
        ----------
        system : System
            System that is updating this jacobian.
        d_inputs : Vector
            inputs linear vector.
        d_outputs : Vector
            outputs linear vector.
        d_residuals : Vector
            residuals linear vector.
        mode : str
            'fwd' or 'rev'.
        keys : list or None
            If not None, only these subjac keys are applied.
        """
        fwd = mode == 'fwd'
        d_out_names = d_outputs._names
        d_res_names = d_residuals._names
        d_inp_names = d_inputs._names

        if not d_out_names and not d_inp_names:
            return

        abs_resids = d_residuals._abs_get_val
        abs_outs = d_outputs._abs_get_val
        abs_ins = d_inputs._abs_get_val
        subjacs = self._get_subjacs(system)
        randgen = self._randgen

        key_owners = system._get_subjac_owners()

        with system._unscaled_context(outputs=[d_outputs], residuals=[d_residuals]):
            if keys is None:
                keys = self._get_ordered_subjac_keys(system)

            for abs_key in keys:
                res_name, other_name = abs_key

                ofvec = abs_resids(res_name) if res_name in d_res_names else None

                if other_name in d_out_names:
                    wrtvec = abs_outs(other_name)
                elif other_name in d_inp_names:
                    wrtvec = abs_ins(other_name)
                else:
                    wrtvec = None

                if self._has_children and abs_key in system._cross_keys and abs_key in key_owners:
                    wrtowner = key_owners[abs_key]
                    if system.comm.rank == wrtowner:
                        system.comm.bcast(wrtvec, root=wrtowner)
                    else:
                        wrtvec = system.comm.bcast(None, root=wrtowner)

                if fwd:
                    left_vec = ofvec
                    right_vec = wrtvec
                    if left_vec is not None and right_vec is not None:
                        subjacs[abs_key].apply_fwd(d_inputs, d_outputs, d_residuals, randgen)
                else:  # rev
                    left_vec = wrtvec
                    right_vec = ofvec
                    if left_vec is not None and right_vec is not None:
                        subjacs[abs_key].apply_rev(d_inputs, d_outputs, d_residuals, randgen)

                if abs_key in key_owners:
                    owner = key_owners[abs_key]
                    if owner == system.comm.rank:
                        system.comm.bcast(left_vec, root=owner)
                    elif owner is not None:
                        left_vec = system.comm.bcast(None, root=owner)
                        if left_vec is not None:
                            if fwd:
                                if res_name in d_res_names:
                                    d_residuals._abs_set_val(res_name, left_vec)
                            else:  # rev
                                if other_name in d_out_names:
                                    d_outputs._abs_set_val(other_name, left_vec)
                                elif other_name in d_inp_names:
                                    d_inputs._abs_set_val(other_name, left_vec)

    def set_col(self, system, icol, column):
        """
        Set a column of the jacobian.

        The subjacs keep the entries inside their sparsity patterns.  For the semi-totals in
        _approx_extra, the nonzero entries outside the pattern are kept too where the semi-total
        can have one, so the memory used follows the values found and not a pattern that may be
        much wider.  A nonlinear solver above the group does not use them, so they are not kept
        while one is linearizing.

        Parameters
        ----------
        system : System
            The system that owns this jacobian.
        icol : int
            Column index.
        column : ndarray
            Column value.
        """
        super().set_col(system, icol, column)

        if self._approx_extra and not self._problem_meta['nl_solver_linearizing']:
            wrt, loc_idx = self._col_mapper.index2key_rel(icol)
            for of, start, end, _, _ in system._get_jac_ofs():
                if (of, wrt) in self._approx_extra and (of, wrt) in self._subjacs:
                    self._approx_extra[of, wrt].set_col(loc_idx, column[start:end])

    def _apply_approx_block(self, system, d_inputs, d_outputs, d_residuals, mode):
        """
        Compute matrix-vector product for a group that approximates its own derivatives.

        The group is an explicit block: the approximated d(output)/d(wrt) subjacs plus -1 on the
        output diagonal, the same convention its _solve_linear uses.  Partials declared by
        components inside the group (for example the residual partials of an implicit component,
        or partials with respect to inputs connected inside the group) are not part of that
        block.

        Parameters
        ----------
        system : System
            System that is updating this jacobian.
        d_inputs : Vector
            inputs linear vector.
        d_outputs : Vector
            outputs linear vector.
        d_residuals : Vector
            residuals linear vector.
        mode : str
            'fwd' or 'rev'.
        """
        if self._approx_block_keys is None:
            wrts = system._owns_approx_wrt
            self._approx_block_keys = [key for key in self._get_ordered_subjac_keys(system)
                                       if key[1] in wrts]

        self._apply(system, d_inputs, d_outputs, d_residuals, mode, self._approx_block_keys)

        d_res_names = d_residuals._names
        with system._unscaled_context(outputs=[d_outputs], residuals=[d_residuals]):
            outs = d_outputs.asarray()
            resids = d_residuals.asarray()
            for name in d_outputs._names:
                if name in d_res_names:
                    slc = self._output_slices[name]
                    if mode == 'fwd':
                        resids[slc] -= outs[slc]
                    else:
                        outs[slc] -= resids[slc]

            for (of, wrt), extra in self._approx_extra.items():
                if extra.columns and of in d_res_names and wrt in d_inputs._names:
                    res = d_residuals._abs_get_val(of)
                    inp = d_inputs._abs_get_val(wrt)
                    if mode == 'fwd':
                        res += extra.get_matrix() @ inp
                    else:
                        inp += extra.get_matrix().T @ res


class _ExtraEntries(object):
    """
    The entries of a semi-total that lie outside the sparsity its subjac is stored in.

    Only the nonzero entries found when a column is approximated are kept, and only where the
    pattern of the semi-total allows one.  So the memory used follows the values and not a
    pattern that may be much wider, and a value that the approximation leaves where the
    semi-total is structurally zero, like the noise of a solver, is not kept.  Nothing held
    here grows with the number of columns alone.

    Parameters
    ----------
    shape : tuple
        Shape of the subjac.
    declared : ndarray
        Sorted flat (row major) indices of the sparsity that the subjac is stored in.
    pattern : list or None
        The pattern of the semi-total as (first column, end column, rows that all of these
        columns have, sorted flat indices of their other entries) in the order of the columns,
        or None if any entry is allowed.

    Attributes
    ----------
    shape : tuple
        Shape of the subjac.
    declared : ndarray
        Sorted flat (row major) indices of the sparsity that the subjac is stored in.
    pattern : list or None
        The pattern of the semi-total, or None if any entry is allowed.
    columns : dict
        For each column that has such entries, their (rows, values).
    _starts : list
        First column of each block of the pattern.
    _matrix : coo_matrix or None
        The entries as a matrix, built when it is first applied after a column is set.
    """

    def __init__(self, shape, declared, pattern=None):
        """
        Initialize all attributes.
        """
        self.shape = shape
        self.declared = declared
        self.pattern = pattern
        self.columns = {}
        self._starts = [] if pattern is None else [block[0] for block in pattern]
        self._matrix = None

    def _in_pattern(self, icol, rows):
        """
        Return which of the given rows of a column are in the pattern.

        Parameters
        ----------
        icol : int
            Column index.
        rows : ndarray
            Row indices.

        Returns
        -------
        ndarray
            Boolean array that is True for the rows in the pattern.
        """
        iblock = bisect_right(self._starts, icol) - 1
        if iblock < 0 or icol >= self.pattern[iblock][1]:
            return np.zeros(rows.size, dtype=bool)
        _, _, full_rows, entries = self.pattern[iblock]
        return _in_sorted(rows, full_rows) | _in_sorted(rows * self.shape[1] + icol, entries)

    def set_col(self, icol, column):
        """
        Keep the nonzero entries of a column that are outside the declared sparsity.

        Parameters
        ----------
        icol : int
            Column index.
        column : ndarray
            Column value.
        """
        rows = np.flatnonzero(column)
        if rows.size > 0:
            rows = rows[~_in_sorted(rows * self.shape[1] + icol, self.declared)]
        if rows.size > 0 and self.pattern is not None:
            rows = rows[self._in_pattern(icol, rows)]
        if rows.size > 0:
            self.columns[icol] = (rows, column[rows])
            self._matrix = None
        elif self.columns.pop(icol, None) is not None:
            self._matrix = None

    def get_matrix(self):
        """
        Return the entries as a matrix.

        Returns
        -------
        coo_matrix
            Matrix of the shape of the subjac.
        """
        if self._matrix is None:
            icols = sorted(self.columns)
            rows = [self.columns[icol][0] for icol in icols]
            data = np.concatenate([self.columns[icol][1] for icol in icols])
            cols = np.repeat(icols, [r.size for r in rows])
            self._matrix = coo_matrix((data, (np.concatenate(rows), cols)), shape=self.shape)
        return self._matrix


def _in_sorted(values, allowed):
    """
    Return which of the given values are in a sorted array.

    Parameters
    ----------
    values : ndarray
        Values to look up.
    allowed : ndarray
        Sorted array.

    Returns
    -------
    ndarray
        Boolean array that is True for the values found.
    """
    if allowed.size == 0:
        return np.zeros(values.size, dtype=bool)
    idxs = np.minimum(np.searchsorted(allowed, values), allowed.size - 1)
    return allowed[idxs] == values


def _meta_with_zero_val(meta):
    """
    Return a copy of subjac metadata whose 'val' is a new zero array of the same shape and format.

    Parameters
    ----------
    meta : dict
        Metadata for the subjacobian.

    Returns
    -------
    dict
        The copied metadata.
    """
    meta = meta.copy()
    val = meta['val']
    if issparse(val):
        val = val.copy()
        val.data = np.zeros_like(val.data)
        meta['val'] = val
    elif val is not None:
        meta['val'] = np.zeros_like(val)
    return meta


class _CheckingJacobian(DictionaryJacobian):
    """
    A special type of Jacobian that we use only inside of check_partials.

    It checks during set_col to make sure that any user specified rows/cols don't mask any
    nonzero values found in the column being set.
    """

    def __init__(self, system, uncovered_threshold=1.0E-16):
        self._uncovered_threshold = uncovered_threshold
        super().__init__(system)

    def _setup(self, system):
        # The approximated values are written into arrays owned by this jacobian, which is
        # discarded after check_partials, so the subjacs of the system are left unchanged.
        self._subjacs_info = {key: _meta_with_zero_val(meta)
                              for key, meta in self._subjacs_info.items()}

        self._setup_index_maps(system)
        self._subjacs = self._get_subjacs(system)

    def __iter__(self):
        for key, _ in self.items():
            yield key

    def items(self):
        for key, subjac in self._subjacs.items():
            if self._is_explicitcomp and key[0] == key[1]:
                continue
            yield key, subjac.todense()

    def _setup_index_maps(self, system):
        super()._setup_index_maps(system)
        from openmdao.core.component import Component

        if isinstance(system, Component):
            local_opts = system._get_check_partial_options()
        else:
            local_opts = None

        for of, start, end, _, _ in system._get_jac_ofs():
            nrows = end - start
            for wrt, wstart, wend, vec, _, _ in system._get_jac_wrts():
                if local_opts:
                    loc_wrt = wrt.rsplit('.', 1)[-1]
                    directional = (loc_wrt in local_opts and
                                   local_opts[loc_wrt]['directional'])
                else:
                    directional = False
                key = (of, wrt)
                if vec is not None and key not in self._subjacs_info:
                    ncols = wend - wstart
                    # create subjacs_info objects for matrix_free systems that don't have them.
                    # Note that this is our own copy of _subjacs_info so when this instance is
                    # destroyed, any extra allocated subjacs will be garbage collected.
                    self._subjacs_info[key] = subjac = SUBJAC_META_DEFAULTS.copy()
                    subjac['val'] = np.zeros((nrows, 1 if directional else ncols))
                    subjac['shape'] = subjac['val'].shape

                elif directional:
                    # A directional derivative is a single column. It is stored densely,
                    # whatever the declared sparsity, so that set_col keeps all of its entries.
                    meta = self._subjacs_info[key]
                    meta['rows'] = meta['cols'] = None
                    meta['diagonal'] = False
                    if issparse(meta['val']) or meta['val'].shape != (nrows, 1):
                        meta['val'] = np.zeros((nrows, 1))

    def set_col(self, system, icol, column):
        """
        Set a column of the jacobian.

        The column is assumed to be the same size as a column of the jacobian.

        If the column has any nonzero values that are outside of specified sparsity patterns for
        any of the subjacs, the information will be saved in subjacs_info so we can report it
        during the derivative test.

        Parameters
        ----------
        system : System
            The system that owns this jacobian.
        icol : int
            Column index.
        column : ndarray
            Column value.
        """
        if self._col_mapper is None:
            self._setup_index_maps(system)

        wrt, loc_idx = self._col_mapper.index2key_rel(icol)  # local col index into subjacs

        # The subjacs of directional derivatives are dense (see _setup_index_maps), so their
        # columns are not checked against a sparsity pattern.
        subjacs = self._get_subjacs(system)

        for of, start, end, _, _ in system._get_jac_ofs():
            key = (of, wrt)
            if key in subjacs:
                subjacs[key].set_col(loc_idx, column[start:end], self._uncovered_threshold)


class ExplicitDictionaryJacobian(Jacobian):
    """
    A DictionaryJacobian that is a collection of sub-Jacobians.

    It is intended to be used with ExplicitComponents only because dr/do is assumed to be -I.

    Parameters
    ----------
    system : System
        System that is updating this jacobian.  Must be an ExplicitComponent.
    """

    def __init__(self, system):
        """
        Initialize all attributes.
        """
        super().__init__(system)
        self._subjacs = self._get_subjacs(system)

    def _get_subjacs(self, system=None):
        """
        Get the subjacs for the current system, creating them if necessary based on _subjacs_info.

        Parameters
        ----------
        system : System
            System that is updating this jacobian.

        Returns
        -------
        dict
            Dictionary of subjacs keyed by absolute names.
        """
        if not self._initialized:
            if not self._is_explicitcomp:
                msginfo = system.msginfo if system else ''
                raise RuntimeError(f"{msginfo}: ExplicitDictionaryJacobian is only intended to be "
                                   "used with ExplicitComponents.")

            rel_subjacs, irrelevant_subjacs = self._get_relevant_subjacs_info(system)
            self._subjacs = {}
            self._irrelevant_subjacs = {}
            for key, meta, dtype in rel_subjacs:
                # only keep dr/di subjacs.  dr/do matrix is always -I
                if key[1] in self._input_slices:
                    self._subjacs[key] = self.create_subjac(key, meta, dtype)
            for key, meta, dtype in irrelevant_subjacs:
                self._irrelevant_subjacs[key] = self.create_subjac(key, meta, dtype)

            self._initialized = True

        return self._subjacs

    def _apply(self, system, d_inputs, d_outputs, d_residuals, mode):
        """
        Compute matrix-vector product.

        Parameters
        ----------
        system : System
            System that is updating this jacobian.
        d_inputs : Vector
            inputs linear vector.
        d_outputs : Vector
            outputs linear vector.
        d_residuals : Vector
            residuals linear vector.
        mode : str
            'fwd' or 'rev'.
        """
        randgen = self._randgen

        d_inp_names = d_inputs._names

        with system._unscaled_context(outputs=(d_outputs,), residuals=(d_residuals,)):
            dresids = d_residuals.asarray()

            if mode == 'fwd':
                if d_outputs._names:
                    # apply dr/do of -I
                    dresids -= d_outputs.asarray()

                if d_inp_names:
                    for key, subjac in self._get_subjacs(system).items():
                        if key[1] in d_inp_names:
                            subjac.apply_fwd(d_inputs, d_outputs, d_residuals, randgen)
            else:  # rev
                if d_outputs._names:
                    # apply dr/do of -I
                    doutarr = d_outputs.asarray()
                    doutarr -= dresids

                if d_inp_names:
                    for key, subjac in self._get_subjacs(system).items():
                        if key[1] in d_inp_names:
                            subjac.apply_rev(d_inputs, d_outputs, d_residuals, randgen)

    def todense(self):
        """
        Return a dense version of the jacobian.

        Returns
        -------
        ndarray
            Dense version of the jacobian.
        """
        if self._subjacs:
            lst = [-np.eye(self.shape[0])]
            drdi_shape = (self.shape[0], self.shape[1] - self.shape[0])
            J_dr_di = np.zeros(drdi_shape)
            lst.append(J_dr_di)

            for subjac in self._subjacs.values():
                J_dr_di[subjac.row_slice, subjac.col_slice] = subjac.todense()

            return np.hstack(lst)

        return -np.eye(self.shape[0])
