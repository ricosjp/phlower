from pathlib import Path

from asv.plugins.git import Git


class LocalGit(Git):
    """
    This is a custom Git plugin for ASV
    to clone submodules locally during benchmarking runs.
    """

    dvcs = "phlower"

    def _run_git(self, args, **kwargs):  # noqa
        root = Path(self._path)
        submodule = root / "libs/phlower_tensor"

        return super()._run_git(
            [
                "-c",
                f"submodule.libs/phlower_tensor.url={submodule}",
                "-c",
                "protocol.file.allow=always",
                *args,
            ],
            **kwargs,
        )
