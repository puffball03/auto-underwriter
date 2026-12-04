"""Build the submission PDF: rendered screenshots of the repo's evidence, in deliverable order.

Usage:
    uv run --with reportlab --with pillow python scripts/build_submission.py

Code and documents are rendered from the working tree with line numbers (Pygments' image
formatter); terminal output comes from the saved traces, the evidence files, git and gh.
Writes submission/auto-underwriter-submission.pdf.
"""

import ast
import json
import subprocess
import textwrap
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import (
    MarkdownLexer,
    PythonLexer,
    TextLexer,
    YamlLexer,
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

ROOT = Path(__file__).parents[1]
OUT = ROOT / "submission" / "auto-underwriter-submission.pdf"
REPO_URL = "https://github.com/puffball03/auto-underwriter"
WIDTH = letter[0] - 1.4 * inch
MAX_HEIGHT = letter[1] - 2.6 * inch
CHUNK = 58  # lines per image, so one image fits on a page with its caption
WRAP = 104

styles = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=17, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10)
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
CAPTION = ParagraphStyle(
    "caption", parent=BODY, fontSize=8.5, textColor=colors.HexColor("#555555"), spaceAfter=10
)
TITLE = ParagraphStyle("title", parent=styles["Title"], fontSize=24, alignment=TA_CENTER)


# ---------- sources ----------
def read(path: str) -> str:
    return (ROOT / path).read_text()


def sh(*command: str) -> str:
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def node_lines(path: str, *names: str) -> tuple[int, int]:
    """1-based first and last line of a top-level def/class (decorators included)."""
    tree = ast.parse(read(path))
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    if len(nodes) != len(names):
        raise SystemExit(f"{path}: not all of {names} found")
    first = min(min([n.lineno, *(d.lineno for d in n.decorator_list)]) for n in nodes)  # type: ignore[attr-defined]
    last = max(n.end_lineno or n.lineno for n in nodes)
    return first, last


@dataclass
class Shot:
    text: str
    lexer: object
    start: int | None = 1  # first line number, or None for no numbers
    title: str = ""


def code(path: str, first: int = 1, last: int | None = None) -> Shot:
    lines = read(path).splitlines()
    last = last or len(lines)
    lexer = YamlLexer() if path.endswith((".yaml", ".yml")) else PythonLexer()
    return Shot("\n".join(lines[first - 1 : last]), lexer, first, f"{path}:{first}-{last}")


def defs(path: str, *names: str) -> Shot:
    return code(path, *node_lines(path, *names))


def heading_lines(path: str, start: str | None, stop: str | None) -> tuple[int, int | None]:
    """1-based lines from the heading ``start`` (None: file start) up to, not including, ``stop``.

    Ranges are found by heading, not hard-coded, so editing a doc never cuts a screenshot short.
    """
    lines = read(path).splitlines()

    def find(heading: str) -> int:
        for number, line in enumerate(lines, 1):
            if line.strip() == heading:
                return number
        raise SystemExit(f"{path}: heading {heading!r} not found")

    first = find(start) if start else 1
    last = find(stop) - 1 if stop else None
    while last is not None and not lines[last - 1].strip():
        last -= 1  # drop trailing blank lines
    return first, last


def section_doc(path: str, start: str | None, stop: str | None) -> Shot:
    return doc(path, *heading_lines(path, start, stop))


def doc(path: str, first: int = 1, last: int | None = None) -> Shot:
    lines = read(path).splitlines()[first - 1 : last]
    wrapped = []
    for line in lines:
        wrapped += textwrap.wrap(line, WRAP, subsequent_indent="    ") or [""]
    return Shot("\n".join(wrapped), MarkdownLexer(), None, path)


def terminal(text: str, title: str = "") -> Shot:
    lines = []
    for line in text.rstrip().splitlines():
        lines += textwrap.wrap(line, WRAP, subsequent_indent="  ", drop_whitespace=False) or [""]
    return Shot("\n".join(lines), TextLexer(), None, title)


# ---------- rendering ----------
def _image(text: str, lexer: object, start: int | None, terminal_style: bool) -> Image:
    formatter = ImageFormatter(
        font_name="Menlo",
        font_size=26,
        line_numbers=start is not None,
        line_number_start=start or 1,
        style="monokai" if terminal_style else "friendly",
        line_number_bg="#272822" if terminal_style else "#eeeeee",
        line_number_fg="#888888",
        image_pad=18,
        line_pad=4,
    )
    png = highlight(text, lexer, formatter)  # type: ignore[arg-type]
    width, height = PILImage.open(BytesIO(png)).size
    scale = min(WIDTH / width, 1.0 * MAX_HEIGHT / height, 0.42)
    return Image(BytesIO(png), width=width * scale, height=height * scale)


def shot(item: Shot, caption: str, first_chunk: int = CHUNK) -> list[object]:
    """One or more images (long sources are split), each kept with its caption.

    ``first_chunk`` shortens the first image so it fits under whatever precedes it on the page.
    """
    lines = item.text.splitlines()
    head, rest = lines[:first_chunk], lines[first_chunk:]
    parts = [head, *(rest[i : i + CHUNK] for i in range(0, len(rest), CHUNK))] if lines else [[""]]
    flow: list[object] = []
    is_terminal = isinstance(item.lexer, TextLexer)
    for index, part in enumerate(parts):
        offset = 0 if index == 0 else first_chunk + (index - 1) * CHUNK
        start = None if item.start is None else item.start + offset
        label = item.title + (f" (part {index + 1} of {len(parts)})" if len(parts) > 1 else "")
        text = f"<b>{label}</b> · {caption}" if label else caption
        flow.append(
            KeepTogether(
                [_image("\n".join(part), item.lexer, start, is_terminal), Paragraph(text, CAPTION)]
            )
        )
    return flow


def section(number: int, title: str, intro: str) -> list[object]:
    return [PageBreak(), Paragraph(f"{number}. {title}", H1), Paragraph(intro, BODY), Spacer(1, 6)]


# ---------- content ----------
BEHAVIOUR = (
    (
        "intake",
        (
            "test_intake_missing_vin_returns_null_not_guess",
            "test_intake_missing_required_field_produces_the_reason_code",
            "test_intake_canonicalizes_a_lowercase_spaced_vin",
        ),
        "A missing value is flagged, never guessed; normalization is checked in code.",
    ),
    (
        "enrichment",
        (
            "test_enrichment_undisclosed_mvr_event_is_a_material_discrepancy",
            "test_enrichment_claims_exhausted_continues_with_claims_unavailable",
            "test_enrichment_with_nothing_to_map_never_calls_the_llm",
        ),
        "Discrepancies are computed in code; a partial outage degrades instead of failing.",
    ),
    (
        "risk_scoring",
        (
            "test_risk_scoring_base_score_ignores_the_models_adjustment",
            "test_risk_scoring_out_of_bounds_after_repair_clamps_to_the_bound",
            "test_risk_scoring_out_of_bounds_twice_never_escalates",
        ),
        "Code owns the base score; the model's adjustment is bounded and clamped.",
    ),
    (
        "recommendation",
        (
            "test_recommendation_conflicting_model_cannot_overturn_a_deny",
            "test_recommendation_runs_on_a_deny_with_no_risk_input",
            "test_recommendation_refer_attaches_the_code_built_checklist",
        ),
        "The policy decides the outcome; the model only explains it.",
    ),
)


def tests_shot(path: str, names: tuple[str, ...]) -> Shot:
    """Several test functions from one file, each headed by its location."""
    lines = read(path).splitlines()
    parts = []
    for name in names:
        first, last = node_lines(path, name)
        parts += [f"# {path}:{first}", *lines[first - 1 : last], ""]
    return Shot("\n".join(parts).rstrip(), PythonLexer(), None, path)


def _noise(line: str) -> bool:
    """Blank lines and pytest banners, except the final "N passed" line."""
    banner = line.startswith(("collecting", "=====")) and "passed" not in line
    return banner or not line.strip()


def agent_test_run() -> str:
    out = sh(
        "uv",
        "run",
        "pytest",
        "tests/unit/agents",
        "-v",
        "-m",
        "not slow",
        "-p",
        "no:randomly",
        "--no-header",
        "-W",
        "ignore",
    )
    rows = []
    for line in out.splitlines():
        if "::" in line:
            line = line.split(" [", 1)[0].replace("tests/unit/agents/", "")
        elif _noise(line):
            continue
        rows.append(line)
    return "\n".join(rows)


def git_timeline() -> str:
    log = sh("git", "log", "--reverse", "--date=format:%Y-%m-%d %H:%M", "--format=%h  %ad  %s")
    keep = [
        line
        for line in log.splitlines()
        if any(k in line for k in ("design doc", "UW-01", "UW-04", "UW-16", "UW-17", "Initial"))
        or "repository structure" in line
    ]
    added = sh(
        "git",
        "log",
        "--reverse",
        "--diff-filter=A",
        "--date=format:%Y-%m-%d %H:%M",
        "--format=%h  %ad  %s",
        "--",
        "docs/design.md",
        "src/underwriting/agents/",
    )
    return (
        "$ git log --reverse --format='%h  %ad  %s'   (milestones)\n"
        + "\n".join(keep)
        + "\n\n$ git log --diff-filter=A -- docs/design.md src/underwriting/agents/\n"
        + added.strip()
    )


def full_trace(path: str) -> str:
    """Every record of a case's trace, every step, input and output in full (compact JSON)."""
    rows: list[str] = []
    for line in read(path).splitlines():
        r = json.loads(line)
        cost = f"${r['cost_usd']:.6f}" if r.get("cost_usd") is not None else "no LLM cost"
        model = f" · {r['model']} · {r['prompt_version']}" if r.get("model") else ""
        rows += [
            f"── {r['step']} · {r['agent']}"
            f" · attempt {r['attempt']}/{r['attempts_total']} · {r['status']}"
            f" · {r['duration_ms']:.1f} ms · {r['tokens_used']} tokens"
            f" ({r.get('tokens_in') or 0} in / {r.get('tokens_out') or 0} out) · {cost}{model}",
            f"   {r['timestamp']} · trace {r['trace_id'][:12]}… · span {r['span_id']}",
        ]
        for key in ("input", "output"):
            body = json.dumps(r[key], separators=(", ", ": "))
            wrapped = textwrap.wrap(body, WRAP - 9) or [""]
            rows += [f"{key + ':':<8} {wrapped[0]}", *(f"         {part}" for part in wrapped[1:])]
        rows.append("")
    return "\n".join(rows).rstrip()


def story() -> list[object]:
    head = sh("git", "rev-parse", "--short", "HEAD").strip()
    flow: list[object] = [
        Spacer(1, 1.6 * inch),
        Paragraph("NJ Auto Underwriting Pipeline", TITLE),
        Spacer(1, 10),
        Paragraph("Multi-agent underwriting with LangGraph, Claude on Microsoft Foundry", BODY),
        Spacer(1, 4),
        Paragraph("Week 8 lab submission · Natalie King · 2026-12-04", BODY),
        Spacer(1, 4),
        Paragraph(f"Repository: {REPO_URL} (commit {head})", BODY),
        Spacer(1, 18),
        Paragraph("Contents", H2),
        *[
            Paragraph(line, BODY)
            for line in (
                "1. State and memory decision",
                "2. Agent unit tests: real-model twins first, then fake-backed tests",
                "3. Pipeline code: graph state, nodes, build, repository upsert",
                "4. Tracing implementation",
                "5. Three full live traces: APP-0001 (approve), APP-0003 (deny), APP-0005 (refer)",
                "6. Cost and latency analysis and verdict",
                "7. Simulated failure: fault config, retry, escalation, APP-0007 and APP-0008",
                "8. Green GitHub Actions run",
            )
        ],
        Spacer(1, 12),
        Paragraph(
            "Every screenshot is rendered from the repository at the commit above: source files "
            "with their real line numbers, and terminal output from the saved traces, the evidence "
            "files, git and the GitHub CLI. The five traces in sections 5 and 7 and the real-model "
            "test run were rerun live at this commit on 2026-12-04, so applicant PII in them is "
            "hashed. Section 6 analyses 24 earlier live runs; their saved traces were redacted "
            "afterwards with the same Redactor, which changes no timing, token count or table.",
            CAPTION,
        ),
    ]

    # 1
    flow += section(
        1,
        "State and memory decision",
        "The shared state store (one SQLite <font face='Courier'>cases</font> row per case, "
        "upserted after every node, with LangGraph state as the runtime copy) was decided and "
        "committed on Dec 2, the day before the first agent was written.",
    )
    flow += shot(
        section_doc("docs/design.md", None, "## The case record"),
        "The decision, the three reasons and the read/write contract for every agent.",
    )
    flow += shot(
        terminal(git_timeline()),
        "The design doc commit (Dec 2, 12:56) predates the first agent code (Dec 3).",
    )

    # 2
    flow += section(
        2,
        "Agent unit tests",
        "Each agent has one live twin (marked <font face='Courier'>slow</font> and "
        "<font face='Courier'>eval</font>) that calls Claude on Foundry with a known input, "
        "shown first; then the fast, fake-backed tests that pin every behaviour without a network.",
    )
    flow += shot(
        terminal(
            _without_warnings(read("docs/evidence/real_model_tests.txt")),
            "docs/evidence/real_model_tests.txt",
        ),
        "Real-model twins run live against Foundry: 5 passed "
        "(one per agent plus the full pipeline).",
    )
    for path, name, what in (
        (
            "tests/unit/agents/test_intake.py",
            "test_real_intake_extracts_the_vin",
            "Intake (Haiku) extracts the VIN from a raw form.",
        ),
        (
            "tests/unit/agents/test_enrichment.py",
            "test_real_enrichment_maps_an_undisclosed_mvr_speeding_ticket_to_a_discrepancy",
            "Enrichment (Haiku) maps an undisclosed ticket to a discrepancy.",
        ),
        (
            "tests/unit/agents/test_risk_scoring.py",
            "test_real_risk_scoring_keeps_its_adjustment_within_the_bound",
            "Risk scoring (Sonnet) stays within the +/-0.05 adjustment bound.",
        ),
        (
            "tests/unit/agents/test_recommendation.py",
            "test_real_recommendation_rationale_names_the_facts_behind_each_reason_code",
            "Recommendation (Sonnet) explains the guard outcome.",
        ),
    ):
        flow += shot(defs(path, name), f"Real twin. {what}")
    flow += [Paragraph("Fake-backed tests", H2)]
    for agent, names, what in BEHAVIOUR:
        flow += shot(
            tests_shot(f"tests/unit/agents/test_{agent}.py", names),
            f"Fake-backed {agent.replace('_', ' ')} tests. {what}",
        )
    flow += shot(
        terminal(agent_test_run(), "uv run pytest tests/unit/agents -v -m 'not slow'"),
        "Every fake-backed agent test passing; the names read as the agents' specification.",
    )

    # 3
    flow += section(
        3,
        "Pipeline code",
        "LangGraph wires the agents in a line with conditional edges: risk scoring is skipped on "
        "a deny and any failed agent routes to human escalation. Every node is a thin adapter that "
        "calls its agent through the retry layer and upserts the case row.",
    )
    flow += shot(
        code("src/underwriting/graph/state.py"),
        "Graph state: the case record every node upserts, plus the raw form, the case budget's "
        "start and the driver histories enrichment hands to eligibility.",
    )
    flow += shot(
        code("src/underwriting/graph/build.py", 38),
        "Graph build: nodes, conditional edges and the deny skip.",
    )
    flow += shot(
        defs("src/underwriting/graph/nodes.py", "intake_node", "route_after_intake"),
        "A node adapter: state slice in, agent through with_retry inside an agent span, "
        "upsert out.",
    )
    flow += shot(
        defs("src/underwriting/graph/nodes.py", "route_after_eligibility"),
        "The conditional edge that skips risk scoring on a deny.",
    )
    flow += shot(
        code("src/underwriting/adapters/sqlite_repository.py", 1, 89),
        "Repository upsert: one cases row per case, replaced after every node.",
    )

    # 4
    flow += section(
        4,
        "Tracing implementation",
        "LangGraph's built-in tracing (the langsmith SDK in OTel-only mode, nothing leaves the "
        "machine) records graph, node and router spans; agent, attempt and LLM spans are added "
        "with <font face='Courier'>@traceable</font>. A custom exporter turns the spans into the "
        "course trace format, with tokens and cost per step. PII is hashed before export.",
    )
    flow += shot(
        code("src/underwriting/tracing/setup.py"), "One tracing setup for the CLI and tests."
    )
    flow += shot(
        code("src/underwriting/tracing/spans.py"), "The agent span the course record is built from."
    )
    flow += shot(
        code(
            "src/underwriting/tracing/exporter.py",
            *_method_lines(
                "src/underwriting/tracing/exporter.py", "CourseFormatSpanExporter", "_record"
            ),
        ),
        "The exporter builds one course-format record per agent: "
        "input, output, duration, tokens, cost.",
    )
    flow += shot(
        defs("src/underwriting/tracing/redaction.py", "Redactor"),
        "PII redaction: langsmith runs this over every span's inputs and outputs before export.",
    )
    flow += shot(
        code(
            "src/underwriting/adapters/litellm_client.py",
            *_method_lines(
                "src/underwriting/adapters/litellm_client.py", "LiteLLMClient", "complete"
            ),
        ),
        "The LLM span: model, token usage and LiteLLM's cost recorded on every call.",
    )

    # 5
    flow += section(
        5,
        "Three full live traces",
        "Each case ran live against Claude on Foundry with <font face='Courier'>underwrite run "
        "--live</font>. For each case: the summary table the terminal printed, then the full "
        "JSONL trace, one course-format record per step with its input and output in full. "
        "Applicant PII (names, dates of birth, licence numbers, street, VIN, phone, email) appears "
        "as <font face='Courier'>sha256:…</font> hashes. Enrichment calls the model only when "
        "there is something to map: APP-0001's records are clean, so its enrichment step uses "
        "0 tokens, while APP-0003 and APP-0005 show its Haiku call.",
    )
    for case, label in (
        ("APP-0001", "approve"),
        ("APP-0003", "deny, risk scoring skipped"),
        ("APP-0005", "refer"),
    ):
        flow += [CondPageBreak(3 * inch), Paragraph(f"{case}: {label}", H2)]
        flow += shot(
            terminal(read(f"traces/{case}.summary.txt"), f"traces/{case}.summary.txt"),
            f"{case}: summary.",
        )
        flow += shot(
            terminal(full_trace(f"traces/{case}.jsonl"), f"traces/{case}.jsonl"),
            f"{case}: full trace, every step.",
            first_chunk=28,
        )

    # 6
    flow += section(
        6,
        "Cost and latency analysis",
        "24 live runs (the 8 non-fault paths, 3 rounds each). Every table is generated from the "
        "saved traces by <font face='Courier'>scripts/cost_latency.py</font>.",
    )
    cost_doc = "docs/cost_latency.md"
    flow += shot(
        section_doc(cost_doc, None, "## Method"),
        "The verdict and the budgets it is judged against.",
    )
    flow += shot(
        section_doc(cost_doc, "## Latency", "### Critical path (approve cases)"),
        "Latency: end to end and per agent, p50/p95/max by path.",
    )
    flow += shot(
        section_doc(cost_doc, "## Cost", "### Cost comparison: ours vs LiteLLM"),
        "Cost per case and the retry cost.",
    )
    flow += shot(
        section_doc(cost_doc, "### Cost comparison: ours vs LiteLLM", "## Verdicts"),
        "Ours vs LiteLLM.",
    )
    flow += shot(
        section_doc(cost_doc, "## Verdicts", None),
        "The real-time and batch verdicts, and what the numbers do not cover.",
    )

    # 7
    flow += section(
        7,
        "Simulated failure",
        "Fault injection makes risk scoring time out on chosen cases. APP-0007 times out every "
        "time: three attempts, then a clearly flagged refer to a human. APP-0008 times out once: "
        "the retry recovers and the case is approved. Nothing crashes and no answer is "
        "silently wrong.",
    )
    flow += shot(
        code("src/underwriting/adapters/fault_injection.py", 1, 10),
        "Fault config: the FAULT_INJECTION spec.",
    )
    flow += shot(
        defs("src/underwriting/adapters/fault_injection.py", "FaultInjectingLLMClient"),
        "The wrapper raises before the real call.",
    )
    flow += shot(
        defs("src/underwriting/reliability/retry.py", "with_retry"),
        "The single retry layer: transient errors only, 3 attempts, jittered backoff, case budget.",
    )
    flow += shot(
        defs("src/underwriting/graph/nodes.py", "_escalation_rationale", "escalation_node"),
        "The escalation node: refer with ESCALATED_&lt;AGENT&gt;_&lt;ERROR&gt; "
        "and a reviewer rationale.",
    )
    flow += shot(
        terminal(read("traces/APP-0007.summary.txt"), "traces/APP-0007.summary.txt"),
        "APP-0007: 3 failed attempts, escalated, refer.",
    )
    flow += shot(
        terminal(read("traces/APP-0008.summary.txt"), "traces/APP-0008.summary.txt"),
        "APP-0008: attempt 1 fails, attempt 2 recovers, approve.",
    )

    # 8
    flow += section(
        8,
        "Green GitHub Actions run",
        f"CI on main after the last merge: quality (ruff, pyright), fast-tests (1,371 tests, 98% "
        f"coverage, then the nine-case demo) and the non-blocking live slow-tests job. "
        f"Run: {REPO_URL}/actions/runs/{CI_RUN}",
    )
    flow += shot(terminal(_ci_text(), f"gh run view {CI_RUN}"), "All three jobs green.")
    return flow


def _without_warnings(text: str) -> str:
    """The pytest run without its third-party warnings summary (kept in the evidence file)."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if "warnings summary" in line), len(lines))
    return "\n".join(
        [*lines[:start], "[warnings summary omitted: third-party pydantic warnings]", lines[-1]]
    )


def _method_lines(path: str, cls: str, method: str) -> tuple[int, int]:
    tree = ast.parse(read(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return item.lineno, item.end_lineno or item.lineno
    raise SystemExit(f"{cls}.{method} not found")


def _ci_run() -> str:
    """The CI run for the commit being documented: the latest run on HEAD, which must be green."""
    head = sh("git", "rev-parse", "HEAD").strip()
    runs = json.loads(
        sh(
            "gh",
            "run",
            "list",
            "--workflow",
            "ci.yml",
            "--commit",
            head,
            "--json",
            "databaseId,conclusion",
            "-L",
            "1",
        )
    )
    if not runs or runs[0]["conclusion"] != "success":
        raise SystemExit(f"no green CI run for {head[:7]} yet: merge to main and let CI finish")
    return str(runs[0]["databaseId"])


CI_RUN = _ci_run()


def _ci_text() -> str:
    view = sh("gh", "run", "view", CI_RUN)
    jobs = json.loads(sh("gh", "run", "view", CI_RUN, "--json", "jobs"))["jobs"]
    lines = [
        f"$ gh run view {CI_RUN}",
        *[
            line
            for line in view.splitlines()
            if not any(k in line for k in ("Node.js", ".github#", "ANNOTATIONS"))
        ],
    ]
    for job in jobs:
        if job["name"] in ("fast-tests", "slow-tests (live, non-blocking)"):
            log = sh("gh", "run", "view", "--job", str(job["databaseId"]), "--log")
            tail = [
                row.split("\t")[-1][29:]
                for row in log.splitlines()
                if " passed" in row or "TOTAL" in row or "All 9 cases" in row
            ]
            lines += ["", f"$ gh run view --job {job['databaseId']} --log   ({job['name']})", *tail]
    return "\n".join(lines)


def _page(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawRightString(letter[0] - 0.7 * inch, 0.5 * inch, f"{document.page}")
    canvas.drawString(0.7 * inch, 0.5 * inch, "NJ Auto Underwriting Pipeline · Week 8 submission")
    canvas.restoreState()


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    document = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.8 * inch,
        title="NJ Auto Underwriting Pipeline - Week 8 submission",
        author="Natalie King",
    )
    document.build(story(), onFirstPage=_page, onLaterPages=_page)
    print(OUT)


if __name__ == "__main__":
    main()
