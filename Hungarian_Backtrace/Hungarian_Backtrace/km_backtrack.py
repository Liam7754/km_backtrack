# Hungarian algorithm (Kuhn-Munkres) for solving the linear sum assignment
# problem. Taken from scikit-learn. Based on original code by Brian Clapper,
# adapted to NumPy by Gael Varoquaux.
# Further improvements by Ben Root, Vlad Niculae and Lars Buitinck.
# Adaptation to Kuhn-Munkres with Backtracking by Taylor Smith
#
# Copyright (c) 2008 Brian M. Clapper <bmc@clapper.org>, Gael Varoquaux
# Author: Brian M. Clapper, Gael Varoquaux
# License: 3-clause BSD
import numpy as np

def _ccd_feasible(task_vector, ability_vector):
    """
    Cardinality Constraint Detection (CCD) — Theorem 6, Zhu et al. (2016), 5.2.
    """
    
    remaining_capacity = [int(cap) for cap in ability_vector]

    for agents_needed in (int(demand) for demand in task_vector):
        if agents_needed <= 0:
            continue  

        available_agents = sum(1 for cap in remaining_capacity if cap > 0)
        if agents_needed > available_agents:
            return False  

        idlest_first = sorted(
            range(len(remaining_capacity)),
            key=lambda agent: remaining_capacity[agent],
            reverse=True,
        )
        for agent in idlest_first[:agents_needed]:
            remaining_capacity[agent] -= 1

    return True


def kmb(cost_matrix, ability_vector, task_vector):
    """Solves the many-to-many assignment problem.

    The method used is the Hungarian algorithm, also known as the Munkres or
    Kuhn-Munkres algorithm that has been modified to allow backtracking to 
    solve the many-to-many problem.  See:

    Solving the Many to Many assignment problem by improving the Kuhn�Munkres algorithm with backtracking
    Haibin Zhub, Dongning Liua, , , Siqin Zhanga, Yu Zhuc, Luyao Tengd, Shaohua Tenga
    http://dx.doi.org/10.1016/j.tcs.2016.01.002

    Parameters
    ----------
    cost_matrix : array
        The cost matrix of the bipartite graph.

    ability_vector : list
        An ability limit vector of m agents is La, where La[i] denotes that how many tasks can be 
        assigned to agent i at most (0?i<m)

    task_vector : list
        A task range vector L is a vector of n tasks, where L[j] denotes that quantity of task j   
        must be assigned (0?j<n).

    Returns
    -------
    row_ind, col_ind : array
        An array of row indices and one of corresponding column indices giving
        the optimal assignment. The cost of the assignment can be computed
        as ``cost_matrix[row_ind, col_ind].sum()``. The row indices will be
        sorted.

    Notes
    -----
    .. versionadded:: 0.1.0

    Examples
    --------
    >>> c = np.array([[3,0,1,2],[2,3,0,1],[3,0,1,2],[1,0,2,3]])
    >>> La = [2,2,2,2]
    >>> L = [2,2,2,2]
    >>> agents,tasks = kmb(c,La,L)
    >>> zip(agents,tasks)
    array([(0, 3), (0, 0), (1, 2), (1, 3), (2, 1), (2, 2), (3, 0), (3, 1)])
    >>> c[agents,tasks].sum()
    8

    References
    ----------
    1. http://csclab.murraystate.edu/bob.pilgrim/445/munkres.html

    2. Harold W. Kuhn. The Hungarian Method for the assignment problem.
        *Naval Research Logistics Quarterly*, 2:83-97, 1955.

    3. Harold W. Kuhn. Variants of the Hungarian method for assignment
        problems. *Naval Research Logistics Quarterly*, 3: 253-258, 1956.

    4. Munkres, J. Algorithms for the Assignment and Transportation Problems.
        *J. SIAM*, 5(1):32-38, March, 1957.

    5. https://en.wikipedia.org/wiki/Hungarian_algorithm
    """
    cost_matrix = np.asarray(c)
    ability_vector = np.asarray(ability_vector)
    task_vector = np.asarray(task_vector)

    # check dimensions
    if len(cost_matrix.shape) != 2:
        raise ValueError("expected a matrix (2-d array), got a %r array"
                            % (cost_matrix.shape,))
    
    # check that the ability_vector and task_vector have the correct lengths
    if ability_vector.shape[0] != cost_matrix.shape[0]:
        raise ValueError("ability_vector should have length %d, but has length %d"
                            % (cost_matrix.shape[0], ability_vector.shape[0]))
    
    # check that the task_vector has the correct length
    if task_vector.shape[0]  != cost_matrix.shape[1]:
        raise ValueError("task_vector should have length %d, but has length %d"
                            % (cost_matrix.shape[1], task_vector.shape[0]))
    
    # check that all values are non-negative
    if np.any(ability_vector < 0):
        raise ValueError("ability_vector should have non-negative values")
    if np.any(task_vector < 0):
        raise ValueError("task_vector should have non-negative values")
    if np.any(cost_matrix < 0):
        raise ValueError("cost_matrix should have non-negative values")
    
    # Cardinality Constraint Detection (CCD) — dieu kien CAN va DU (Theorem 6).
    if not _ccd_feasible(task_vector, ability_vector):
        raise ValueError(
            "no feasible solution exists"
        )

    # Degenerate case: no demand at all (sum(L) == 0) means there is nothing to
    # assign. This is feasible (CCD returns True), but the expanded matrix would
    # be 0x0 and Step 6's min() would fail on an empty array, so short-circuit
    # with an empty assignment (cost 0), matching the MCMF solver's behaviour.
    if task_vector.sum() == 0:
        empty = np.array([], dtype=int)
        return (empty, empty)

    # initialize the state of the algorithm
    state = _HungaryBacktrack(cost_matrix, task_vector, ability_vector)
    step = _step1and2(state)

    while step:
        step = step(state)
    
    marked = state.marked
    assignments = np.where(marked == 1)

    # Filter out dummy column assignments (columns >= task_vector.sum())
    valid = assignments[1] < task_vector.sum()
    agents = state.agent_row_lookup[assignments[0][valid]]
    tasks = state.task_column_lookup[assignments[1][valid]]

    return (agents, tasks)

# Individual steps of the algorithm follow, as a state machine: they return
# the next step to be taken (function to be called), if any.

def _step1and2(state):
    """Steps 1 and 2 in the Wikipedia page."""

    # Step 1: For each row of the matrix, find the smallest element and
    # subtract it from every element in its row and column.
    state.C -= state.C.min(axis=1, keepdims=True)
    state.C -= state.C.min(axis=0, keepdims=True)

    # Step 2: Find a zero (Z) in the resulting matrix. If there is no
    # starred zero in its row or column, star Z and mark related zeros as unavailable. 
    # Repeat for each element in the matrix.
    for i, j in zip(*np.where(state.C == 0)):
        if state.col_uncovered[j] and state.row_uncovered[i] and state.available[i,j]:
            state._star(i, j)
            state.col_uncovered[j] = False
            state.row_uncovered[i] = False

    state._clear_covers()
    return _step3


def _step3(state):
    """
    Cover each column containing a starred zero. If n columns are covered,
    the starred zeros describe a complete set of unique assignments.
    In this case, Go to DONE, otherwise, Go to Step 4.
    """
    marked = (state.marked == 1)
    state.col_uncovered[np.any(marked, axis=0)] = False

    if marked.sum() < state.C.shape[0]:
        return _step4
    else:
        return None


def _step4(state):
    """
    Find a noncovered zero and prime it. If there is no starred zero
    in the row containing this primed zero, Go to Step 5. Otherwise,
    cover this row and uncover the column containing the starred
    zero. Continue in this manner until there are no uncovered zeros
    left. Save the smallest uncovered value and Go to Step 6.
    """
    # We convert to int as numpy operations are faster on int
    C = (state.C == 0).astype(int)
    covered_C = C * state.row_uncovered[:, np.newaxis]
    covered_C *= np.asarray(state.col_uncovered, dtype=int)
    covered_C *= (state.available).astype(int)
    n = state.C.shape[0]
    m = state.C.shape[1]

    while True:
        # Find an uncovered, available zero
        row, col = np.unravel_index(np.argmax(covered_C), (n, m))
        if covered_C[row, col] == 0:
            return _step6
        else:
            state._prime(row, col)
            # Find the first starred element in the row
            star_col = np.argmax(state.marked[row] == 1)
            if state.marked[row, star_col] != 1:
                # Could not find one
                state.Z0_r = row
                state.Z0_c = col
                return _step5
            else:
                col = star_col
                state.row_uncovered[row] = False
                state.col_uncovered[col] = True
                covered_C[:, col] = C[:, col] * (
                    np.asarray(state.row_uncovered, dtype=int)) * (
                    state.available[:, col])
                covered_C[row] = 0


def _step5(state):
    """
    Construct a series of alternating primed and starred zeros as follows.
    Let Z0 represent the uncovered primed zero found in Step 4.
    Let Z1 denote the starred zero in the column of Z0 (if any).
    Let Z2 denote the primed zero in the row of Z1 (there will always be one).
    Continue until the series terminates at a primed zero that has no starred
    zero in its column. Unstar each starred zero of the series, star each
    primed zero of the series, erase all primes and uncover every line in the
    matrix. Return to Step 3
    """
    count = 0
    path = state.path
    path[count, 0] = state.Z0_r
    path[count, 1] = state.Z0_c

    while True:
        # Find the first starred element in the col defined by
        # the path.
        row = np.argmax(state.marked[:, path[count, 1]] == 1)
        if state.marked[row, path[count, 1]] != 1:
            # Could not find one
            break
        else:
            count += 1
            path[count, 0] = row
            path[count, 1] = path[count - 1, 1]

        # Find the first prime element in the row defined by the
        # first path step
        col = np.argmax(state.marked[path[count, 0]] == 2)
        if state.marked[row, col] != 2:
            col = -1
        count += 1
        path[count, 0] = path[count - 1, 0]
        path[count, 1] = col

    # Convert paths
    for i in range(count + 1):
        if state.marked[path[i, 0], path[i, 1]] == 1:
            state._unstar(path[i, 0], path[i, 1])
        else:
            state._star(path[i, 0], path[i, 1])

    state._clear_covers()
    # Erase all prime markings
    state.marked[state.marked == 2] = 0
    
    # Rebuild full availability based on current stars
    state._make_all_available()
    for i, j in zip(*np.where(state.marked == 1)):
        state._set_related_availability(i, j, False)

    return _step3


def _step6(state):
    """
    Add the value found in Step 4 to every element of each covered row,
    and subtract it from every element of each uncovered column.
    Return to Step 4 without altering any stars, primes, or covered lines.
    """
    # the smallest uncovered value in the matrix
    if np.any(state.row_uncovered) and np.any(state.col_uncovered):
        M = state.C.copy()
        maxval = np.max(M)
        M[np.where(state.available==0)] = maxval
        minval = np.min(M[state.row_uncovered], axis=0)
        minval = np.min(minval[state.col_uncovered]) #selects the smallest value that is greater than zero
        state.C[~state.row_uncovered] += minval
        state.C[:, state.col_uncovered] -= minval
        
        # NOTE: Do NOT clamp negative values to 0 here. Negative elements that
        # appear after backtracking are valid and do not affect KMB (Zhu et al.,
        # 2016, Section 5.1, Theorems 4 & 5). Clamping them creates spurious
        # zeros that get starred, yielding a feasible but non-optimal assignment.
    return _step4

class _HungaryBacktrack(object):
        """State of the Hungarian algorithm.

        Parameters
        ----------
        cost_matrix : 2D matrix
            The cost matrix. Must have shape[1] >= shape[0].
        """

        def __init__(self, cost_matrix, L, La):
            self.C = cost_matrix.copy()
            self.L = L.copy()
            self.La = La.copy()
            self.n, self.m = self.C.shape

            self._expand_cost_matrix()

            self.k = self.C.shape[0]
            
            self.available = np.ones((self.k,self.k), dtype=bool)            
            self.row_uncovered = np.ones(self.k, dtype=bool)
            self.col_uncovered = np.ones(self.k, dtype=bool)
            self.Z0_r = 0
            self.Z0_c = 0
            self.path = np.zeros((2*self.k, 2), dtype=int)
            self.marked = np.zeros((self.k, self.k), dtype=int)

        def __repr__(self):
            M = self.C.astype(np.string_)
            M[np.where(self.marked==1)] = np.char.add( M[np.where(self.marked==1)],'*')
            M[np.where(self.marked==2)] = np.char.add( M[np.where(self.marked==2)],"'")
            M[np.where(self.available==0)] = np.char.add( M[np.where(self.available==0)],'x')
            z = np.zeros((self.k,1),dtype=np.string_)
            M = np.hstack((z,M))
            z = np.zeros((1,self.k+1),dtype=np.string_)
            M = np.vstack((z,M))
            M[0,:] = ''
            M[:,0] = ''
            for i,uc in enumerate(self.row_uncovered):
                if uc == 0:
                    M[i+1,0] = 'c'
            for j,uc in enumerate(self.col_uncovered):
                if uc == 0:
                    M[0,j+1] = 'c'

            return str(M)

        def _clear_covers(self):
            """Clear all covered matrix cells"""
            self.row_uncovered[:] = True
            self.col_uncovered[:] = True

        def _expand_cost_matrix(self):
            """
            Expands matrix C into a KxK matrix where K is the sum of availble agent slots 
            for tasks (the sum of the elements of La).  It does this in 3 steps:
            1. Expand each row by repeating the columns of each task
            2. Expand each column by repeating the rows of each agent
            3. Filling in with columns of zeros to make the matrix KxK

            Example
            --------------
            L = [1,3]
            La = [1,2,2]
            C = [[2,1],
                 [2,1],
                 [1,2]]

            After Step 1 (first column is repeated once, 2nd column is repeated 3x)
            C = [[2,1,1,1],
                 [2,1,1,1],
                 [1,2,2,2]]

            After Step 2 (1st row is repeated once, 2nd and 3rd rows are repeated twice):
            C = [[2,1,1,1],
                 [2,1,1,1],
                 [2,1,1,1],
                 [1,2,2,2],
                 [1,2,2,2]]

            After Step 3 (a column of zeros is added to make the shape 5x5):
            C = [[2,1,1,1,0],
                 [2,1,1,1,0],
                 [2,1,1,1,0],
                 [1,2,2,2,0],
                 [1,2,2,2,0]]
            """
            self.C = np.repeat(self.C, self.L, axis=1)  #step 1
            self.C = np.repeat(self.C, self.La, axis=0)  #step 2
            
            zero_cols = np.zeros((self.C.shape[0], abs(self.C.shape[0] - self.C.shape[1])),dtype=int)
            self.C = np.hstack((self.C,zero_cols)) #step 3

            self.agent_row_lookup = range(self.m)
            self.task_column_lookup = range(self.n)
            self.agent_row_lookup = np.repeat(self.agent_row_lookup,self.La)
            self.task_column_lookup = np.repeat(self.task_column_lookup,self.L)
            
            self.task_columns = {}
            self.agent_rows = {}

            # Create lookup tables for which rows correspond to which agents and which columns correspond to which tasks
            # This allows us to easily mark related cells as unavailable when we star or prime a cell, so that the same agent can't be assigned to the same task more than once.
            # For example, if agent 0 can be assigned to 2 tasks, then rows 0 and 1 of the expanded cost matrix correspond to agent 0. 
            # If we star a cell in row 0 and column 3 (which corresponds to task 1), then we want to mark row 1 and column 3 as unavailable so that we don't assign agent 0 to task 1 again.
            for i,_ in enumerate(self.La): 
                self.agent_rows[i]=np.where(self.agent_row_lookup==i)

            for j,_ in enumerate(self.L):
                self.task_columns[j]=np.where(self.task_column_lookup==j)


        def _set_related_availability(self, row, col, is_available):
            """Sets 'related' cells (same agent, same task, just on different columns and rows) to 
            unavailable so that the same agent can't be assigned to the same task more than once.

            Parameters:
            row - row of agent
            col - column of task
            """
            if col < len(self.task_column_lookup):  #only run for actual tasks (not the extra zero padded columns)
                agent = self.agent_row_lookup[row]
                task = self.task_column_lookup[col]
                related_rows = self.agent_rows[agent]
                related_cols = self.task_columns[task]
                self.available[related_rows[0][0]:related_rows[0][-1]+1, related_cols[0][0]:related_cols[0][-1]+1] = is_available

        def _make_all_available(self):
            self.available[:,:] = True

        def _star(self,i,j):
            self.marked[i,j]=1
            self._set_related_availability(i, j, False)

        def _unstar(self,i,j):
            self.marked[i, j] = 0
            self._set_related_availability(i, j, True)

        def _prime(self,i,j):
            self.marked[i,j]=2
            self._set_related_availability(i, j, False)


if __name__ == "__main__":
    c = np.array([[3,0,1,2],[2,3,0,1],[3,0,1,2],[1,0,2,3]])
    La = [2,2,2,2]
    L = [2,2,2,2]
    c = np.power(c,1)

    agents,tasks = kmb(c,La,L)
    cost = c[agents,tasks].sum()
    #for agent, task in zip(agents,tasks):
    #    if task < 0:
    #        cost += np.max(c)
    #    else:
    #        cost += c[agent,task]
    print("Cost:", cost)
    print(list(zip(agents,tasks)))

