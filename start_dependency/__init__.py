"""
start_dependency
----------------
Josephine Eboh's study of how the **starting position of the ligand** controls the outcome of
a RosettaLigand docking run (Paper 1, section 6).

Six complexes, two ways of generating the 1 000 candidate starting points, 157 selected starts,
and 150 docking trajectories from each start with and without the ``initial_perturb="5.0"``
option of the ``Transform`` mover.

The package holds the protocols she ran (:mod:`start_dependency.protocols`), the reader that
reduces her project folder to tidy tables (:mod:`start_dependency.import_source`), the loaders
and the success-rate definition (:mod:`start_dependency.data`), and the tables and figures
(:mod:`start_dependency.report`).
"""
