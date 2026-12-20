"""The whole pipeline: verify(report) and check_claim(claim, citation).

    from claim_verifier import verify
    result = verify("report.md", out_dir="reports/")
    print(result.score, result.md_path)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .cache import Cache
from .config import Config, load_config
from .evidence import rank
from .extract import Extraction, extract
from .http import Http
from .ingest import read_report
from .judge import judge, precheck, second_opinion
from .llm import LLM
from .models import Citation, Claim, ClaimResult, Source, Verdict
from .resolve import Resolver
from .retrieve import Retriever, SourceText


class Context:
    """Shared clients plus per-run memo of resolved sources and texts."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cache = Cache(cfg.cache_path)
        self.http = Http(self.cache, cfg.http_timeout, cfg.http_retries, cfg.http_min_interval, cfg.refresh)
        self.resolver = Resolver(self.http, cfg)
        self.retriever = Retriever(self.http)
        self._llm: LLM | None = None
        self._llm_checked = False
        self.sources: dict[str, Source] = {}
        self.texts: dict[str, SourceText] = {}

    @property
    def llm(self) -> LLM | None:
        """The LM Studio client, or None if the server isn't reachable."""
        if not self._llm_checked:
            candidate = LLM(self.cfg, self.cache)
            self._llm = candidate if candidate.available() else None
            self._llm_checked = True
        return self._llm

    def source(self, c: Citation) -> Source:
        if c.key not in self.sources:
            self.sources[c.key] = self.resolver.resolve(c)
        return self.sources[c.key]

    def text(self, key: str, src: Source) -> SourceText:
        if key not in self.texts:
            self.texts[key] = self.retriever.retrieve(src)
        return self.texts[key]


def judge_pair(ctx: Context, claim: Claim, citation: Citation) -> ClaimResult:
    """Steps 3-6 for one (claim, citation) pair."""
    src = ctx.source(citation)
    text = ctx.text(citation.key, src)
    result = ClaimResult(claim=claim, citation_key=citation.key, source=src, text_kind=text.kind)
    result.flags += [f"{m.severity} {m.field} mismatch: cited {m.cited}, found {m.found}" for m in src.mismatches]

    pre = precheck(src, text.kind)
    if pre is None:
        result.passages = rank(claim.text, text.text)
        if ctx.llm is None:
            result.flags.append(f"not judged: LM Studio not reachable at {ctx.cfg.llm_base_url}")
            return result
        decide = second_opinion if ctx.cfg.llm_second_opinion else judge
        pre = decide(ctx.llm, claim, citation.key, src, text.kind, result.passages, text.text)
    result.verdict, result.reason, result.quote = pre.verdict, pre.reason, pre.quote
    result.flags += pre.flags
    return result


def check_claim(claim_text: str, citation: Citation, cfg: Config | Context,
                sentence: str | None = None) -> ClaimResult:
    """Verify one claim against one citation (used by the eval)."""
    ctx = cfg if isinstance(cfg, Context) else Context(cfg)
    claim = Claim(id=1, text=claim_text, sentence=sentence or f"{claim_text} [{citation.key}]",
                  citation_keys=[citation.key])
    return judge_pair(ctx, claim, citation)


# --- whole reports -------------------------------------------------------------------
VERDICT_RANK = [Verdict.SUPPORTED, Verdict.PARTIAL, Verdict.CONTRADICTED, Verdict.UNSUPPORTED,
                Verdict.UNVERIFIABLE, Verdict.FABRICATED]


@dataclass
class VerificationResult:
    report_path: Path
    extraction: Extraction
    results: list[ClaimResult]                      # one per (claim, citation) pair
    sources: dict[str, Source]
    texts: dict[str, SourceText]
    warnings: list[str] = field(default_factory=list)
    model: str = ""                                 # judge model, "" if nothing was judged
    generated: datetime | None = None
    md_path: Path | None = None
    html_path: Path | None = None

    @property
    def claims(self) -> list[Claim]:
        return self.extraction.claims

    def claim_verdict(self, claim: Claim) -> Verdict | None:
        """A claim with several citations counts as supported if any source supports it."""
        verdicts = [r.verdict for r in self.results if r.claim.id == claim.id and r.verdict]
        return min(verdicts, key=VERDICT_RANK.index) if verdicts else None

    @property
    def score(self) -> float | None:
        """% of judged claims whose verdict is SUPPORTED."""
        verdicts = [self.claim_verdict(c) for c in self.claims]
        judged = [v for v in verdicts if v is not None]
        return round(100 * sum(v == Verdict.SUPPORTED for v in judged) / len(judged), 1) if judged else None


def verify(report_path, out_dir=None, config: Config | str | None = None, use_llm: bool | None = None,
           progress=None) -> VerificationResult:
    """Verify every cited claim in a .md/.txt/.pdf report.

    out_dir: write Markdown and HTML reports there (None: don't write files).
    use_llm: False forces deterministic extraction and skips judging.
    progress: optional callable(str) for status lines.
    """
    cfg = config if isinstance(config, Config) else load_config(config)
    if use_llm is False:
        cfg.extract_use_llm = "never"
    say = progress or (lambda _msg: None)
    ctx = Context(cfg)

    doc = read_report(report_path)
    llm = None if cfg.extract_use_llm == "never" else ctx.llm
    if cfg.extract_use_llm == "always" and llm is None:
        raise RuntimeError(f"LM Studio is not reachable at {cfg.llm_base_url}")
    ex = extract(doc, llm=llm)
    say(f"extracted {len(ex.claims)} claims ({'LLM' if ex.used_llm else 'deterministic'})")

    if use_llm is False:
        ctx._llm, ctx._llm_checked = None, True
    results = []
    for claim in ex.claims:
        for key in claim.citation_keys:
            results.append(judge_pair(ctx, claim, ex.citations[key]))
            r = results[-1]
            say(f"claim {claim.id} [{key}]: {r.verdict.value if r.verdict else 'not judged'}")

    out = VerificationResult(Path(report_path), ex, results, ctx.sources, ctx.texts, list(ex.warnings),
                             model=ctx.llm.model if ctx.llm and any(r.verdict for r in results) else "",
                             generated=datetime.now())
    unjudged = sum(out.claim_verdict(c) is None for c in out.claims)
    if unjudged:
        out.warnings.insert(0, f"{unjudged} of {len(out.claims)} claims were not judged because the LLM "
                               f"was not used or not reachable; the score covers only the other "
                               f"{len(out.claims) - unjudged}.")
    if out_dir is not None:
        from .report import write_reports
        out.md_path, out.html_path = write_reports(out, Path(out_dir))
    return out
