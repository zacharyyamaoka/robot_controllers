# robot_controllers: for agents

## Docs: rendered view first, the real source one click away

When a docs page renders something that is defined in code (a dataclass's fields as a table, a model's equation, a
contract's port diagram), show it in MkDocs Material content tabs:

- **First tab: the rendered view** (`=== "Table"`, `=== "Equation"`, `=== "Diagram"`). **Then `=== "Source"`** with the
  exact lines of the file, pulled in at build time by `pymdownx.snippets` (`--8<-- "src/pkg/file.py:FIRST:LAST"`
  inside a fenced block with `title=` and `linenums=`). Never a hand-typed or reformatted copy of the code.
- Turn on `pymdownx.tabbed` (`alternate_style: true`) and the theme feature `content.tabs.link`. Then choosing Source
  once switches every block on every page, and the choice is remembered.
- Never put a heading inside a tab, because Material's table of contents cannot see it. Tabs wrap blocks that sit
  under a heading.
- Where it helps, give each table row a link to the line that defines it on GitHub
  (`…/blob/main/<path>#L<n>`), for example a `source` column holding `L42`.
- Pages written by a generator compute these line ranges from the code (`ast` / `inspect`), so the
  generated-docs-are-current test catches drift.

WHY (Zach, 2026-12-10): picked from five options ("lets do the tabs and where appropriate and helpful you can also add
source link on the rows"). Reference implementation: robot_models `tools/make_type_docs.py` (`tabs`, `snippet`,
`source_links`), live at https://zacharyyamaoka.github.io/robot_models/reference/types/bldc_motor/.
