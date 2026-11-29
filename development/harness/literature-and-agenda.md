# Literature access and research agenda handoff

Scientific planning needs the original methods and a view of the remaining agenda.
Two observed failures motivated these changes. Workers guessed paper download URLs
despite an existing public metadata client. A separate study delivered early after
pausing its remaining candidates, bypassing the Director that had just suggested a
feasible experiment.

## Sources read before implementation

- SciMON, ACL 2024, sections 2 and 3, retrieves literature inspirations during idea
  formulation and compares generated ideas with prior work. The search tool gives
  the existing implementation a usable public-source entry point. It does not
  reproduce the complete SciMON corpus, graph retrieval, or novelty optimization.
  https://aclanthology.org/2024.acl-long.18/
- The AI Scientist-v2, sections 3.1 and 3.2, integrates literature review in idea
  generation and uses an experiment progress manager to select and advance a
  research agenda. Its core research stage uses the assigned stage budget.
  https://arxiv.org/abs/2504.08066
- ACE, sections 3.1 and 3.2, retains structured entries through localized updates.
  Original PDFs, full page-labelled extractions, and search records are retained
  here as inspectable sources. This change adds no new summary-based memory policy.
  https://arxiv.org/abs/2510.04618

## Implementation and scope

Workers can call `search_literature(query, purpose, max_results=5)` or the native
`lab.search_literature(...)`. Both reuse the existing OpenAlex, Crossref and public
web metadata client. Records include source identities, available full-text links,
provider failures and retrieval time. Public repository PDFs take precedence over
OpenAlex's content service. `fetch_page` recognizes a PDF, saves the complete
original, and extracts page-labelled text with its URL and content hash. Search
results and downloaded documents retain their reference status.

An early exploration handoff now uses the enabled Director even when the Worker
has left no eligible candidates. The Director can accept a useful bounded result
or identify an attainable test worth doing. Existing immutable request identities
and rejection handling prevent repeated identical requests. Compute cutoff and an
explicitly disabled Director retain their supported behaviors.

That exact handoff policy is a project-specific engineering design informed by
experiment agenda management. It is not an algorithm published in the cited
papers. It does not prescribe a node count, require spending the entire budget,
or grant scientific acceptance. Its scientific benefit requires execution evidence.

## Local advisor runtime

The Windows server and WSL bridge now use separate ports, defaulting to 18766 and
18765. A stopped Windows server must not route the bridge back into its own WSL
listener. The default local context capacity is 65536 for the existing step16
four-bit model. Larger contexts remain subject to the actual server limit.
These are runtime engineering fixes. Advice continues through the strong model's
adopt, revise, or reject decision.

## Displaying experiments during a retry

A direction's last assessment can remain blocked after a failed experiment while
a repaired experiment runs. The tree now projects current queued or running
receipts onto that direction and displays their count and identifiers separately.
This live operational label does not change the direction assessment or imply
scientific progress. This is a UI correction observed during the local campaign,
not a literature-derived research algorithm.

## Native dependencies in independent review

The campaign's reviewer could not retrieve a bound C problem file or its `.in`
deck: method and claim packets selected only certain filename suffixes. Review
views now retain every declared local input by its original hash, with short
UTF-8 content inline and larger or binary inputs available by immutable reference.
This applies to method proposals, their validation experiments, and claim packets.
Cached remote C sources and input decks use the same views. Evidence qualification
and the independent review decision are unchanged.

A real C compilation regression checks that its source, input deck and opaque
binary dependency reach all three review paths. This is an evidence-delivery fix,
not a new scientific review algorithm. Existing runs can expose already recorded
files without repeating their simulations.
