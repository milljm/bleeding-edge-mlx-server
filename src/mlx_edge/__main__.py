"""Allow `python -m mlx_edge` to run the CLI."""

from mlx_edge.cli import main

raise SystemExit(main())
