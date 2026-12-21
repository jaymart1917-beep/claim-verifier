# claim-verifier

Checks whether the claims in an AI-written research report are supported by the sources it cites.

It runs locally and costs nothing. The LLM runs in LM Studio on your own machine, and every source lookup uses a free scholarly API.

![The HTML report for the sample report: a one-line answer, then the facts grouped as wrong, look closer and matches](docs/report-screenshot.jpg)

*The HTML report for [examples/sample_report.md](examples/sample_report.md). It leads with a plain answer and groups the facts; **Why?** on each one opens the reasoning, the verified quote and the passages the judge read.*

## The problem

AI research agents write reports with citations that look right. Existing tools check that each cited source exists. That catches invented papers, but it misses the more common failure: the paper is real, but it doesn't say what the report says it does.

These are the errors I wanted to catch:

- A number that changed on the way into the report (20x deeper instead of 8x).
- A finding credited to the wrong paper.
- A claim stretched past what the paper found ("every NLP task" when the paper tested eleven).
- A source that doesn't exist at all.

claim-verifier finds each cited source, reads its open full text and checks every claim against it. It quotes the sentence that decides each verdict, and the quote has to appear word for word in the source.

## Verdicts

| Verdict | Meaning | Decided by |
|---|---|---|
| SUPPORTED | The source says what the claim says. | LLM, with a verified quote |
| PARTIAL | The source supports part of it. The claim is broader or adds something. | LLM, with a verified quote |
| UNSUPPORTED | The source does not say this. | LLM |
| CONTRADICTED | The source says something different, such as another number. | LLM, with a verified quote |
| FABRICATED | The cited source could not be found. | Code |
| UNVERIFIABLE | The source exists, but its text could not be checked. | Code |

## How it works

```mermaid
flowchart LR
    A["Report<br/>.md .txt .pdf"] --> B["1. Ingest"]
    B --> C["2. Extract claims<br/>and citations"]
    C --> D["3. Resolve:<br/>does the source exist?"]
    D -- not found --> F(["FABRICATED"])
    D --> E["4. Retrieve open<br/>full text or abstract"]
    E -- no text --> U(["UNVERIFIABLE"])
    E --> G["5. Rank passages<br/>(BM25)"]
    G --> H["6. LLM judge +<br/>verbatim quote check"]
    H --> R["7. Markdown and<br/>HTML report"]
    APIs[("Crossref · OpenAlex<br/>Semantic Scholar · arXiv<br/>Unpaywall")] -.-> D
    APIs -.-> E
    LM[("LM Studio<br/>local LLM")] -.-> C
    LM -.-> H
    Cache[("SQLite cache")] -.- D
    Cache -.- E
    Cache -.- H
```

The rule throughout is to use plain code wherever it can do the job. The LLM does two things only: it splits compound sentences into single claims, and it makes the final judgment.

1. **Ingest.** Reads Markdown, text or PDF and finds the reference list.
2. **Extract.** Parses each reference and links every sentence to its citations: `[3]`, `[1, 2]`, `(Smith et al., 2020)`, DOIs and URLs. Each claim keeps the report's original sentence, so the judge rules on what the report actually said.
3. **Resolve.** Looks each source up by DOI, by arXiv id, then by fuzzy title match. It flags metadata that doesn't match, such as a wrong year or wrong authors. If the APIs fail, the source is marked UNVERIFIABLE. A lookup error never gets a source called FABRICATED.
4. **Retrieve.** Fetches open full text: arXiv PDFs, open-access PDFs from Unpaywall and OpenAlex, then landing pages. It accepts a text only if the paper's title appears in it. If there is no full text, it uses the abstract and marks the result "abstract only".
5. **Locate evidence.** Splits the text into overlapping 4-sentence passages and ranks them with BM25. Passages that give a number for the same thing as the claim ("billion tokens", "parameters") get a boost, so a passage with a different number for that quantity still ranks high. A similar number of the same thing (within a factor of 1.5, such as "1202-layer" for "1000 layers") gets a further boost. Each passage the judge sees runs two sentences past its window, because a result often follows its setup, and a passage whose sentences are mostly shown already (a repeated abstract) is skipped.
6. **Judge.** The LLM gets the claim, the report's sentence and the top 3 passages, and returns JSON with a quote, a reason and a verdict. Code then checks the answer:
   - The quote must appear word for word in the source. A near copy (at least 90% similar, with the same numbers) is replaced by the real source text. Otherwise the model gets one retry. If that fails too, it is shown the passages' sentences numbered and picks one by number, which can't be miscopied. Only if it picks none does the verdict become UNVERIFIABLE.
   - SUPPORTED needs the claim's numbers in the quote, or in the rest of the sentence the quote comes from. A more precise figure that rounds to the claim's counts ("1.97%" for "roughly 2%"). Without them the verdict becomes PARTIAL, or CONTRADICTED if the quote gives a different number for the same counted thing ("340M parameters" for "110 million parameters"). A figure one digit away also counts as different ("0.999" for "0.99"), even when the quote names the thing differently. Roundings, years and single digits are left out of that rule.
   - A CONTRADICTED verdict without a number mismatch is flagged for a manual check.
   - If only the abstract was available and it doesn't mention the claim, the verdict is UNVERIFIABLE. The full paper might still say it.
   - **Second opinion.** A PARTIAL or UNSUPPORTED verdict is judged again, independently, with the passages in reverse order. If the two disagree, a third review breaks the tie and the middle verdict wins. A CONTRADICTED vote without a differing figure counts as UNSUPPORTED. The report says which verdicts were re-judged and flags any that stayed unsettled. Turn it off with `--no-second-opinion`, the app's toggle, or `second_opinion = false` in the config.
7. **Report.** Writes Markdown and a single HTML file. Each has the score, a colour-coded table, the quote highlighted in its passage, metadata mismatches and links to each source.

Every successful HTTP response, extracted text and LLM answer is cached in SQLite, so a second run on the same report takes seconds.

## Running it

You need Python 3.11+ and [LM Studio](https://lmstudio.ai) with a model loaded and the local server started (default port 1234). I used `qwen/qwen3-8b`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Unpaywall needs an email address, and Crossref and OpenAlex give faster service with one. Put yours in `config.local.toml`, which is gitignored:

```toml
[general]
contact_email = "you@example.com"
```

Set the model and other options in [config.toml](config.toml).

If LM Studio is slow on your GPU, set `load_args` in `config.local.toml`, for example `"--gpu off --parallel 1"`. When the model isn't loaded, claim-verifier loads it with those settings before the first LLM call. On my RX 6600 LE the CPU was faster than the GPU: a full check of the sample report took 11.6 minutes on the CPU and 18.9 on the GPU.

Check a report:

```powershell
python -m claim_verifier check examples/sample_report.md --out reports/
```

That prints one line per claim and the score, and writes `reports/sample_report-verification.md` and `.html`. Other options:

| Option | What it does |
|---|---|
| `--stage extract` | Stop after a stage and print its output. Stages: `ingest`, `extract`, `resolve`, `retrieve`, `evidence`, `judge`, `full`. |
| `--no-llm` | Skip the LLM. Claims are extracted by rules, and only the verdicts code decides (FABRICATED, UNVERIFIABLE) are given. |
| `--refresh` | Ignore the cache and fetch everything again. |
| `--config path` | Use another config file. |

From Python, for example from another project after `pip install -e ../claim-verifier`:

```python
from claim_verifier import verify

result = verify("report.md", out_dir="reports/")
print(result.score, result.html_path)
for r in result.results:
    print(r.claim.text, r.verdict, r.quote)
```

Run the tests and the eval:

```powershell
pip install -r requirements-dev.txt
python -m pytest
python tests/eval/run_eval.py --stage full
python tests/eval/run_eval.py --stage full --cases tests/eval/heldout.jsonl
python tests/eval/run_eval.py --stage full --cases tests/eval/fresh.jsonl
```

The eval also has `--stage resolve` (does each source exist) and `--stage evidence` (is the right passage in the top 3).

## Desktop app

The same checks also run in a desktop app, in their own window with no terminal left open.

![The desktop app showing the report for the sample report](docs/desktop-app.png)

Set it up once, from the activated venv:

```powershell
pip install -r requirements-app.txt
powershell -ExecutionPolicy Bypass -File scripts\install_shortcuts.ps1
```

That adds a **Claim Verifier** shortcut to the Desktop and the Start menu. Run the script with `-Remove` to take them away. You can also start the app with `.venv\Scripts\pythonw.exe app_gui.py`.

- **Check a report.** Drop a .md, .txt or .pdf file on the window, browse for one, or paste the text, then click **Check this report**. The defaults suit most checks, so the switches sit under **Options**: turning off **Remember sources from earlier checks** is the same as `--refresh`, **Use the AI to judge each fact** is `--no-llm`, and **Double-check unsure answers** is `--no-second-opinion`.
- **Progress.** Four plain steps (reading the report, finding the papers, checking each fact, writing the results), the fact it's on and an estimate of the time left. **Show details** has the pipeline's own stages. **Stop** ends the check at once.
- **Results.** The report opens inside the app. It starts with a one-line answer ("Most facts check out: 17 of 19 match their sources") and groups the facts into 🚩 Wrong, 👀 Look closer and ✅ Matches, each with a plain sentence. **Why?** opens the reasoning, the verified quote, the passages and the checker's notes. The score, the full claims table, the sources and the verdict legend are under **More details**. Buttons save a copy as a web page (.html) or as text (.md), or open the report's folder.
- **History.** Past checks are listed with the date and score. Click one to reopen its report.
- **LM Studio status.** When the app opens it starts LM Studio's server and loads the model by itself, with the same `load_args` as the command line, if the `lms` command is installed. It only loads the model when no other model is loaded, since two may not fit in memory. The light in the corner is green when the model is loaded, amber when no model or a different one is loaded, and red when LM Studio isn't running. If it can't start LM Studio, the app shows how to, with a **Start server** button. You can still check reports without the LLM.
- **Settings.** Model, contact email and cache location, saved to `config.local.toml`.

Everything the app saves goes in `app-data/`, which is gitignored: pasted text, copies of the files you check, the reports, the history and an error log.

The window uses [pywebview](https://pywebview.flowrl.com) with Windows' built-in WebView2, so the report looks the same as in a browser. Each check runs in a separate Python process ([worker.py](claim_verifier/desktop/worker.py)) that reports progress line by line, and Cancel ends that process. The shortcut script is for Windows.

## Eval results

There are three labelled sets. Every case has a claim, a citation, the expected verdict, and, where it applies, the source sentence that decides it, checked against the paper's text.

**[cases.jsonl](tests/eval/cases.jsonl)**: 15 cases. Four are supported, three are misattributed, three have distorted numbers, three are fabricated, one is overgeneralised, and one has the wrong year.

| Verdict | Score |
|---|---|
| SUPPORTED | 5/5 |
| PARTIAL | 1/1 |
| UNSUPPORTED | 3/3 |
| CONTRADICTED | 3/3 |
| FABRICATED | 3/3 |
| **Overall** | **15/15** |

The first full run scored 11/15. I fixed the judge until it reached 15/15, so this set shows the fixes work on these cases. It says nothing about new ones. The resolver gets 15/15 on existence and 12/12 on metadata flags. The right evidence passage is in the top 3 for 9/9 cases.

**[heldout.jsonl](tests/eval/heldout.jsonl)**: 10 cases written after the judge was built. They use paraphrased claims and new papers, and four of them state a different number than their source.

| Run | Score | Number mismatches caught |
|---|---|---|
| First run, before any change | **5/10** | 0/4 |
| After fixes based on that run | 9/10 | 3/4 |
| CPU run with second opinions | 8/10 | 2/4 |
| After the CIFAR ranking fix | 9/10 | 3/4 |
| After the one-digit figure rule | 10/10 | 4/4 |

The 5/10 is the only clean held-out number. Once I changed the code based on these failures, the set became a development set. Its file header says so. The 9/10 vs 8/10 rows differ in the GPU or CPU run as well as the code. The last two fixes were tuned on this set's HN4 and HN3, so those rows are not held out either.

**[fresh.jsonl](tests/eval/fresh.jsonl)**: 16 cases on seven papers the tool had never been tested on, written after all the tuning on the other two sets. Five claims are supported, three give a wrong number, one gets a ratio wrong in words ("four times as many" for "doubled"), two overstate the paper, two cite a paper for something it never says, two cite invented papers, and one has the wrong year. Every label was checked against the paper's text, and the invented titles against OpenAlex and Crossref, before the first run.

| Run | Score | Existence | Right passage in the top 3 |
|---|---|---|---|
| First run, before any change | **9/16 (56%)** | 16/16 | 12/12 |
| After three general fixes | 12/16 (75%) | 16/16 | 12/12 |

**The 9/16 is this tool's honest accuracy on new claims.** Finding papers, catching invented ones and finding the deciding passage were perfect. Judging was the weak step: SUPPORTED 3/6, PARTIAL 1/2, UNSUPPORTED 1/2, CONTRADICTED 2/4. The first run showed three bugs, each fixed in a general way, not for one case:

- **Rounding was read as a conflict.** "Roughly 2%" against the paper's "1.97%" became CONTRADICTED.
- **A number outside the quote counted as missing.** The judge quoted the second half of "Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce…", so the claim's "175B" looked absent and the quote's "3 times" was taken as a different figure.
- **Twice the judge couldn't copy a sentence exactly,** even on its retry, so two verdicts became UNVERIFIABLE. It now picks the sentence by number as a last step.

The four misses left are the 8B model's own reading, which no rule here fixes. It called the 14%-about-colleagues claim PARTIAL instead of CONTRADICTED, accepted "four times as many tokens" for "doubled" as PARTIAL, called a claim about image diffusion models PARTIAL when the paper never mentions them, and missed that one claim added "and GRUs too". Like the other two sets, this one is now a development set; its file header says so.

**[sample_report.md](examples/sample_report.md)**: 19 claims with 8 citations, including one invented paper and one wrong year. The result is 17 SUPPORTED, 1 PARTIAL and 1 FABRICATED (89.5%). The invented paper is caught and the wrong year is flagged. Claim 16 is false, but it gets PARTIAL instead of CONTRADICTED (see known limits). Before the CIFAR ranking fix it was 14 SUPPORTED, 4 PARTIAL (73.7%). Of the three claims that changed, two are summary claims the quotes do back, and the third is "Only 36% of replications...", which the source states exactly. With second opinions on, the run took 8.8 minutes on the CPU.

**Speed.** On the machine I built this on, the sample report takes a few minutes on a cold cache with qwen3-8b, and about 3 seconds cached.

### What the eval changed

- **Quotes are checked word for word.** The first run caught the model making up a quote that looked real: "Adam has little memory..." where the paper says "The method has little memory...".
- **An exact-number boost made ranking worse.** I first boosted passages that contained the claim's numbers. When the source states a different number, the deciding passage doesn't contain the claim's number, so the boost pushed it from 5th to 20th. Boosting the counted quantity instead fixed that.
- **The verdict comes last.** The JSON schema now asks for the quote and the reason before the verdict. With the verdict first, the model picked an answer and then justified it.
- **A second LLM check was removed.** I added a narrow follow-up question to confirm each CONTRADICTED verdict. On the eval its answers often disagreed with its own explanation, and it did worse than no check at all.
- **The deciding sentence came after the matching ones.** In the ResNet paper, "We explore an aggressively deep model of over 1000 layers" matches a 1000-layer claim, and the result, "The testing result of this 1202-layer network is worse than that of our 110-layer network", comes four sentences later. Showing two more sentences after each passage and boosting similar numbers took that sentence from 23rd to 3rd for HN4, and HN4 went from UNSUPPORTED to CONTRADICTED. The first-place hits stayed at 13 of 17 labelled cases.
- **A misstated figure hid behind a different name.** For HN3 the judge quoted the right sentence ("β1 = 0.9, β2 = 0.999") but the number check called it PARTIAL: the paper says "β2" where the claim says "decay rate for the second-moment estimate", so the two share only one of the claim's words. A figure one digit away from the claim's now counts as a conflict on its own.
- **The judge quoted the report.** Once it saw the report's sentence, it sometimes quoted that sentence instead of the source. The prompt now keeps "what the report says" and "what the source says" in separate sections.

## What didn't work

**Embedding rerank.** I tested fusing BM25 with a local embedding model (nomic-embed-text-v1.5 in LM Studio) to find evidence phrased differently from the claim. It cut first-place evidence hits from 13 to 9 of the 17 labelled cases. The CIFAR passage it was meant to find only rose to 13th, still outside the top 3 the judge sees. Passage-level and best-sentence versions did worse. It was not merged.

**Second opinion, as a vote.** With the 8B model it changed no verdict in either eval set (15/15 and 8/10, the same as one opinion) or in the sample report. (The CIFAR ranking fix later brought the second set to 9/10.) It also didn't settle the two summary claims that flip between CPU and GPU runs: each run's second opinion agreed with its own first. Its re-reviews leaned towards CONTRADICTED and were mostly wrong when they did, so an unbacked CONTRADICTED now only counts as UNSUPPORTED. It stays on because it marks shaky verdicts for a person to check. On the CPU it added about 5 minutes to the sample report's 11.6, so turn it off when speed matters.

## Known limits

- **BM25 only matches words.** If the deciding sentence is phrased differently from the claim, it may not reach the top 3. The CIFAR-10 claim in the sample report still fails this way. It says "outperform shallower networks", the paper says "worse than our 110-layer network", and that passage ranks 8th (38th before the ranking fix). A shared token for comparison words ("outperform", "worse", "better than") didn't move it, and neither did an embedding rerank (see [What didn't work](#what-didnt-work)).
- **The eval is small.** It has 41 cases and one 8B model, and all three sets have now been used for fixes. The only clean measures of accuracy on new claims are each set's first run: 5/10 on the second set and 9/16 on the third. Treat the numbers as a sanity check.
- **PARTIAL vs SUPPORTED is a judgment call.** Loosely worded summary claims sometimes get PARTIAL where a person would say SUPPORTED.
- **Open access only.** Paywalled papers are checked against their abstract, which often gives UNVERIFIABLE.
- **PDF text is imperfect.** Some hyphenation survives ("Im-ageNet") and symbols without Unicode equivalents are dropped. The quote check normalises text, so this doesn't cause false rejections.
- **Semantic Scholar rate limits.** Without a free API key it often returns HTTP 429. The tool then skips it for the rest of the run and relies on the other APIs.
- **Citation styles.** It handles numbered references and author-year citations. Other styles may not parse.
- **English only.**

Verdicts come from a local LLM and can be wrong. Every report says so and shows the quote and the passages, so a person can check any verdict in a few seconds.

## Project layout

```
claim_verifier/
  ingest.py      read .md/.txt/.pdf, clean PDF text, find the reference list
  extract.py     parse references, link sentences to citations, split claims
  resolve.py     find each source, flag metadata mismatches
  sources/       Crossref, OpenAlex, Semantic Scholar, arXiv, Unpaywall clients
  retrieve.py    fetch open full text or the abstract
  evidence.py    passages and BM25 ranking
  verbatim.py    quote checking and snapping
  judge.py       LLM verdict and the rules around it
  pipeline.py    verify() and check_claim()
  report.py      Markdown and HTML output
  http.py, cache.py, llm.py, config.py
  desktop/       the desktop app: service.py (runs, history, settings, LM Studio),
                 worker.py (one check, with progress), ui/ (the window's page)
app_gui.py       starts the desktop app
scripts/         install_shortcuts.ps1, make_icon.py
tests/           pytest tests (no network or LLM needed)
tests/eval/      labelled cases and run_eval.py
examples/        a sample report with known problems
```

## License

MIT
