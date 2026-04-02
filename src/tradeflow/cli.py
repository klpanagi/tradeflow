"""tradeflow CLI — backtest, compile, run, validate strategies."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated, Optional

try:
    import typer
    from rich.console import Console
    from rich.table import Table
    _CLI_AVAILABLE = True
except ImportError:
    _CLI_AVAILABLE = False

from tradeflow.errors import ParseError, ValidationError

if _CLI_AVAILABLE:
    app = typer.Typer(
        name="tradeflow",
        help="Declarative trading strategy DSL — backtest, compile, and run strategies.",
        no_args_is_help=True,
    )
    console = Console()

    @app.command()
    def validate(
        strategy_file: Annotated[Path, typer.Argument(help="Path to .onyx strategy file")],
    ) -> None:
        """Validate a strategy file for syntax and semantic errors."""
        from tradeflow.grammar.parser import parse_file
        from tradeflow.validation.semantic import validate_strategy as sem_validate

        try:
            sf = parse_file(str(strategy_file))
            for s in sf.strategies:
                sem_validate(s)
            console.print(
                f"[green]✓ Valid:[/green] {strategy_file.name} ({len(sf.strategies)} strategies)"
            )
        except (ParseError, ValidationError) as exc:
            console.print(f"[red]✗ Error:[/red] {exc}")
            raise typer.Exit(code=1)

    @app.command()
    def backtest(
        strategy_file: Annotated[Path, typer.Argument(help="Path to .onyx strategy file")],
        data: Annotated[
            Optional[Path], typer.Option("--data", "-d", help="CSV/Parquet data file")
        ] = None,
        exchange: Annotated[
            Optional[str], typer.Option("--exchange", "-e", help="CCXT exchange ID")
        ] = None,
        symbol: Annotated[
            Optional[str], typer.Option("--symbol", "-s", help="Trading symbol e.g. BTC/USDT")
        ] = None,
        timeframe: Annotated[
            Optional[str], typer.Option("--timeframe", "-t", help="Timeframe e.g. 1h")
        ] = None,
        limit: Annotated[int, typer.Option("--limit", help="Number of candles")] = 500,
        equity: Annotated[float, typer.Option("--equity", help="Initial equity")] = 10_000.0,
        strategy_index: Annotated[
            int, typer.Option("--strategy", help="Strategy index (0-based)")
        ] = 0,
    ) -> None:
        """Backtest a strategy against historical data."""
        from tradeflow.grammar.parser import parse_file
        from tradeflow.interpreter.engine import StrategyInterpreter
        from tradeflow.validation.semantic import validate_strategy as sem_validate

        try:
            sf = parse_file(str(strategy_file))
        except ParseError as exc:
            console.print(f"[red]Parse error:[/red] {exc}")
            raise typer.Exit(code=1)

        if strategy_index >= len(sf.strategies):
            console.print(
                f"[red]Error:[/red] strategy index {strategy_index} out of range "
                f"(file has {len(sf.strategies)})"
            )
            raise typer.Exit(code=1)

        strategy = sf.strategies[strategy_index]

        try:
            sem_validate(strategy)
        except ValidationError as exc:
            console.print(f"[red]Validation error:[/red] {exc}")
            raise typer.Exit(code=1)

        import pandas as pd

        ohlcv: pd.DataFrame

        if data is not None:
            from tradeflow.backends.data.csv import CsvDataBackend
            backend = CsvDataBackend(data)
            ohlcv = asyncio.run(
                backend.fetch_ohlcv(
                    symbol=symbol or strategy.coin,
                    timeframe=timeframe or strategy.timeframe,
                    limit=limit,
                )
            )
        elif exchange is not None:
            from tradeflow.backends.data.ccxt import CcxtDataBackend
            sym = symbol or f"{strategy.coin}/USDT"
            tf = timeframe or strategy.timeframe
            ccxt_backend = CcxtDataBackend(exchange)
            ohlcv = asyncio.run(_fetch_and_close(ccxt_backend, sym, tf, limit))
        else:
            console.print("[red]Error:[/red] Provide --data <file> or --exchange <exchange-id>")
            raise typer.Exit(code=1)

        if ohlcv.empty:
            console.print("[red]Error:[/red] No data loaded.")
            raise typer.Exit(code=1)

        interp = StrategyInterpreter(strategy)
        result = interp.run(ohlcv, initial_equity=equity)

        m = result.metrics
        table = Table(title=f"Backtest: {strategy.name}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        for k, v in m.to_dict().items():
            table.add_row(k.replace("_", " ").title(), str(v))
        console.print(table)
        console.print(f"\nTotal trades: {m.total_trades}")
        console.print(f"Win rate:     {m.win_rate:.1%}")
        console.print(f"Total return: {m.total_return_pct:.2f}%")
        console.print(f"Sharpe ratio: {m.sharpe_ratio:.3f}")

    async def _fetch_and_close(
        backend: object, sym: str, tf: str, limit: int
    ) -> "pd.DataFrame":
        import pandas as pd
        async with backend:  # type: ignore[attr-defined]
            return await backend.fetch_ohlcv(sym, tf, limit=limit)  # type: ignore[attr-defined]

    @app.command()
    def compile(
        strategy_file: Annotated[Path, typer.Argument(help="Path to .onyx strategy file")],
        target: Annotated[
            str, typer.Option("--target", "-t", help="Compilation target: backtest|ccxt")
        ] = "backtest",
        output: Annotated[
            Optional[Path], typer.Option("--output", "-o", help="Output .py file")
        ] = None,
        strategy_index: Annotated[
            int, typer.Option("--strategy", help="Strategy index (0-based)")
        ] = 0,
    ) -> None:
        """Compile a strategy to a standalone Python script."""
        from tradeflow.grammar.parser import parse_file
        from tradeflow.compiler.python import compile_to_python

        try:
            sf = parse_file(str(strategy_file))
        except ParseError as exc:
            console.print(f"[red]Parse error:[/red] {exc}")
            raise typer.Exit(code=1)

        strategy = sf.strategies[strategy_index]

        if target == "ccxt":
            from tradeflow.compiler.python import compile_to_ccxt
            code = compile_to_ccxt(strategy, output_path=str(output) if output else None)
        else:
            code = compile_to_python(strategy)
            if output is not None:
                output.write_text(code)

        if output is not None:
            console.print(f"[green]✓ Compiled to:[/green] {output}")
        else:
            console.print(code)

    @app.command()
    def run(
        strategy_file: Annotated[Path, typer.Argument(help="Path to .onyx strategy file")],
        exchange: Annotated[
            str, typer.Option("--exchange", "-e", help="CCXT exchange ID")
        ] = "binance",
        symbol: Annotated[Optional[str], typer.Option("--symbol", "-s")] = None,
        paper: Annotated[bool, typer.Option("--paper/--live")] = True,
        interval: Annotated[
            int, typer.Option("--interval", help="Poll interval seconds")
        ] = 60,
        position_size: Annotated[
            float, typer.Option("--size", help="Position size % of balance")
        ] = 10.0,
        api_key: Annotated[
            Optional[str], typer.Option("--api-key", envvar="EXCHANGE_API_KEY")
        ] = None,
        api_secret: Annotated[
            Optional[str], typer.Option("--api-secret", envvar="EXCHANGE_API_SECRET")
        ] = None,
    ) -> None:
        """Run a strategy live (paper or real trading)."""
        from tradeflow.grammar.parser import parse_file
        from tradeflow.interpreter.engine import StrategyInterpreter
        from tradeflow.backends.data.ccxt import CcxtDataBackend
        from tradeflow.runner.live import LiveRunner, RunnerConfig

        try:
            sf = parse_file(str(strategy_file))
        except ParseError as exc:
            console.print(f"[red]Parse error:[/red] {exc}")
            raise typer.Exit(code=1)

        strategy = sf.strategies[0]
        interp = StrategyInterpreter(strategy)
        sym = symbol or f"{strategy.coin}/USDT"
        tf = strategy.timeframe

        cfg = RunnerConfig(
            poll_interval_seconds=interval,
            position_size_pct=position_size,
            dry_run=paper,
        )

        async def _run() -> None:
            data_backend = CcxtDataBackend(exchange)
            if paper:
                from tradeflow.backends.execution.paper import PaperExecutionBackend
                exec_backend: object = PaperExecutionBackend()
            else:
                if not api_key or not api_secret:
                    console.print(
                        "[red]Error:[/red] --api-key and --api-secret required for live trading"
                    )
                    raise typer.Exit(code=1)
                from tradeflow.backends.execution.ccxt import CcxtExecutionBackend
                exec_backend = CcxtExecutionBackend(exchange, api_key, api_secret)

            runner = LiveRunner(
                strategy, interp, data_backend, exec_backend, cfg  # type: ignore[arg-type]
            )
            mode = "[yellow]PAPER[/yellow]" if paper else "[red]LIVE[/red]"
            console.print(f"Starting {mode} runner: {sym} {tf} on {exchange}")
            async with data_backend, exec_backend:  # type: ignore[attr-defined]
                await runner.run()

        asyncio.run(_run())

else:
    class _StubApp:
        def __call__(self, *args: object, **kwargs: object) -> None:
            print("CLI requires: pip install tradeflow[cli]", file=sys.stderr)
            sys.exit(1)

    app = _StubApp()  # type: ignore[assignment]
