"""mutsig-env: a verifiers environment for naming mutational processes in tumor genomes.

The Taskset is imported lazily, so the data, reward and baseline modules can be used
without importing verifiers (which needs a Unix-like OS for its runtimes).
"""

__all__ = ["MutSigTaskset"]


def __getattr__(name):
    if name == "MutSigTaskset":
        from mutsig_env.taskset import MutSigTaskset

        return MutSigTaskset
    raise AttributeError(name)
