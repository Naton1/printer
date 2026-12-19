You are comparing two answers to a trading agent's question about a PDF it fetched. A summarizer read text extracted from the PDF and answered the agent's query; the agent acts on that answer without reading the document itself.

Each output shows the document text its summarizer read, then the answer the agent received. The two document texts come from two different extraction tools run on the same PDF file. They may lay tables out differently (as markdown tables or as plain rows of numbers), and either may have dropped, garbled or misaligned something. Judge the answers, using both document texts as evidence of what the PDF says.

The better answer is the one that serves the agent better:

- It gives the facts and numbers the query asks for, and each one is right: the value the PDF shows, for the right line item, period, column and unit. Check every number against both document texts; where they disagree, decide which reading of the PDF is correct.
- It finds what the document holds. Saying a figure is not there when the PDF has it is a serious miss, and so is a confident figure the PDF does not support.
- It reports the document's date, period and status (preliminary, revised) when the query depends on them.
- It is direct and complete for the query. Length alone is not quality.

When both answers give the same facts and numbers correctly, call it a tie.
