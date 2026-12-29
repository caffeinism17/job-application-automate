from __future__ import annotations

import logging
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from job_agent.config import AppSettings
from job_agent.pipeline import build_embedder, build_store, run_job_hunter, run_vector_db_action
from job_agent.rag.retriever import HybridRetriever

app = typer.Typer(
    name="job-agent",
    help="Singapore AI Job Application Automation Agent (Hybrid RAG + Gemini + GitHub Actions).",
    no_args_is_help=True,
)
vectordb_app = typer.Typer(
    name="vectordb",
    help="Manage the Pinecone / SQLite vector database (resume + public GitHub repos).",
    no_args_is_help=True,
)
app.add_typer(vectordb_app, name="vectordb")

console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_stats_table(backend: str, namespaces: dict[str, int], total: int) -> None:
    table = Table(title=f"Vector DB Stats ({backend})")
    table.add_column("Namespace", style="cyan")
    table.add_column("Vectors", justify="right", style="green")
    for ns, count in namespaces.items():
        table.add_row(ns, str(count))
    table.add_row("TOTAL", str(total), style="bold")
    console.print(table)


@vectordb_app.command("sync")
def vectordb_sync(
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Wipe resume & github_repos namespaces before re-indexing."),
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Incrementally sync Google Drive folder (resume, cover letter, portfolio PDFs) and public GitHub repos into Vector DB."""
    _configure_logging(verbose)
    settings = AppSettings()
    action = "rebuild" if rebuild else "sync"
    stats, results = run_vector_db_action(settings, action)

    res_table = Table(title=f"Ingestion Summary ({action})")
    res_table.add_column("Namespace")
    res_table.add_column("Scanned", justify="right")
    res_table.add_column("Indexed", justify="right")
    res_table.add_column("Skipped", justify="right")
    res_table.add_column("Deleted", justify="right")
    res_table.add_column("Chunks", justify="right")
    res_table.add_column("Errors", justify="right")
    for r in results:
        res_table.add_row(
            r.namespace,
            str(r.scanned),
            str(r.indexed),
            str(r.skipped_unchanged),
            str(r.deleted),
            str(r.chunks_upserted),
            str(len(r.errors)),
        )
    console.print(res_table)
    _print_stats_table(stats.backend, stats.namespaces, stats.total_vectors)

    for r in results:
        for err in r.errors:
            console.print(f"[yellow]Warning ({r.namespace}):[/yellow] {err}")


@vectordb_app.command("stats")
def vectordb_stats(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Show vector database namespace statistics."""
    _configure_logging(verbose)
    settings = AppSettings()
    stats, _ = run_vector_db_action(settings, "stats")
    _print_stats_table(stats.backend, stats.namespaces, stats.total_vectors)


@vectordb_app.command("reset-seen-jobs")
def vectordb_reset_seen_jobs(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Clear the seen_jobs namespace so recent postings can be re-evaluated."""
    _configure_logging(verbose)
    settings = AppSettings()
    stats, _ = run_vector_db_action(settings, "reset_seen_jobs")
    console.print("[green]Cleared seen_jobs namespace.[/green]")
    _print_stats_table(stats.backend, stats.namespaces, stats.total_vectors)


@app.command("run")
def run_cmd(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Save Markdown packets locally without opening GitHub Issues."
        ),
    ] = False,
    max_issues: Annotated[
        int | None,
        typer.Option("--max-issues", help="Override max issues published per run."),
    ] = None,
    min_score: Annotated[
        int | None,
        typer.Option("--min-score", help="Override minimum match score (0-100)."),
    ] = None,
    skip_jobspy: Annotated[
        bool,
        typer.Option("--skip-jobspy", help="Skip best-effort LinkedIn/Indeed JobSpy scraping."),
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the daily Singapore job discovery, RAG ranking, and packet publishing pipeline."""
    _configure_logging(verbose)
    settings = AppSettings()
    stats = run_job_hunter(
        settings,
        dry_run=dry_run,
        max_issues=max_issues,
        min_score=min_score,
        skip_jobspy=skip_jobspy,
    )

    table = Table(title="Job Hunter Run Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Fetched Total", str(stats.fetched_total))
    table.add_row("Skipped (Seen)", str(stats.skipped_seen))
    table.add_row("Filtered Out (Stage 1)", str(stats.filtered_out))
    table.add_row("Below RAG Threshold", str(stats.rag_below_threshold))
    table.add_row("Gemini Evaluated", str(stats.llm_evaluated))
    table.add_row("Shortlisted", str(stats.shortlisted))
    table.add_row("Published", str(stats.published))
    console.print(table)

    for match in stats.matches:
        target = match.issue_url or match.dry_run_path or ""
        console.print(
            f"  [bold]{match.evaluation.overall_score}/100[/bold] "
            f"{match.job.company} — {match.job.title} -> {target}"
        )


@app.command("query")
def query_cmd(
    text: Annotated[str, typer.Argument(help="Query text (e.g., job title or tech stack).")],
    top_k: Annotated[int, typer.Option("--top-k", help="Results per namespace.")] = 5,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Test Hybrid RAG retrieval against the indexed resume & GitHub repositories."""
    _configure_logging(verbose)
    settings = AppSettings()
    prefs = settings.load_preferences()
    store = build_store(settings)
    store.ensure_ready()
    embedder = build_embedder(settings)
    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        fetch_k=prefs.scoring.pinecone_fetch_k,
        top_k_resume=top_k,
        top_k_github=top_k,
    )
    hits, avg_sim, _ = retriever.retrieve_for_text(text)
    console.print(f"Top-5 avg dense similarity: [bold]{avg_sim:.3f}[/bold]")
    for hit in hits:
        console.print(
            f"\n[cyan]{hit.citation_tag}[/cyan] "
            f"(dense={hit.dense_score:.3f}, bm25={hit.bm25_score:.2f}, rrf={hit.rrf_score:.4f})"
        )
        console.print(hit.content[:400].strip() + ("..." if len(hit.content) > 400 else ""))
