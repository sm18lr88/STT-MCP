"""STT-MCP command-line interface."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import anyio
import typer

from stt_mcp.contracts import ArtifactFormat
from stt_mcp.engine_factory import create_configured_engine
from stt_mcp.errors import SttMcpError
from stt_mcp.registration import (
    RegistrationClient,
    default_config_path,
    register_client,
    unregister_client,
)
from stt_mcp.server import main as run_server
from stt_mcp.service import TranscriptionRequest, TranscriptionResult, TranscriptionService
from stt_mcp.setup_cli import setup_app

app = typer.Typer(no_args_is_help=True)
app.add_typer(setup_app, name="setup")


@app.command()
def transcribe(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    output_directory: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    formats: Annotated[list[ArtifactFormat] | None, typer.Option("--format", "-f")] = None,
    *,
    word_timestamps: Annotated[
        bool,
        typer.Option("--word-timestamps"),
    ] = False,
) -> None:
    """Transcribe one local audio or video file.

    --word-timestamps adds forced-aligned word timings (Granite backend with aligner weights).
    """
    source_path = source.resolve()
    request = TranscriptionRequest(
        source_path=source_path,
        output_directory=(output_directory or source_path.parent).resolve(),
        formats=tuple(formats or ArtifactFormat),
        word_timestamps=word_timestamps,
    )
    result = anyio.run(_transcribe, request)
    typer.echo(result.document.text)
    for artifact in result.artifacts:
        typer.echo(f"{artifact.format.value}: {artifact.path}")


async def _transcribe(request: TranscriptionRequest) -> TranscriptionResult:
    engine = create_configured_engine()
    try:
        return await TranscriptionService(engine).transcribe(request)
    finally:
        await engine.aclose()


@app.command("register")
def register_command(
    client: Annotated[RegistrationClient, typer.Argument()],
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Register STT-MCP with a supported MCP client."""
    config_path = config.resolve() if config is not None else default_config_path(client)
    register_client(client=client, config_path=config_path, executable=Path(sys.executable))
    typer.echo(f"Registered STT-MCP with {client.value}: {config_path}")


@app.command("unregister")
def unregister_command(
    client: Annotated[RegistrationClient, typer.Argument()],
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Remove STT-MCP's entry from a supported MCP client."""
    config_path = config.resolve() if config is not None else default_config_path(client)
    removed = unregister_client(client=client, config_path=config_path)
    outcome = "Removed" if removed else "No registration found for"
    typer.echo(f"{outcome} STT-MCP in {client.value}: {config_path}")


@app.command()
def serve() -> None:
    """Run STT-MCP over the standard MCP stdio transport."""
    run_server()


def main() -> None:
    """Run the command-line application, reporting anticipated failures without a traceback."""
    try:
        app()
    except SttMcpError as error:
        typer.echo(f"error: {error}", err=True)
        sys.exit(1)
